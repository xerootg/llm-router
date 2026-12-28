// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"time"

	"github.com/xerootg/llm-router/internal/config"
)

type slotInfo struct {
	ID           int  `json:"id"`
	NCtx         int  `json:"n_ctx"`
	IsProcessing bool `json:"is_processing"`
	// Prompt tokens of the sequence the slot currently holds (the cached
	// prompt included). Zero while the slot has never seen a request.
	NPromptTokens int `json:"n_prompt_tokens"`
}

type snapshot struct {
	sentAt, gotAt time.Time
	slots         []slotInfo
}

// backend is the runtime state of one upstream. Fields below cfg are guarded
// by Balancer.mu.
type backend struct {
	cfg config.Backend
	idx int

	hyst         Hysteresis
	lastCheck    time.Time
	lastCheckErr string
	snap         *snapshot
	pollErr      string
	leases       map[uint64]*Lease
	// signalsAt is when the backend's signals body was last stored; zero
	// while no fresh body is held (never polled, poll failing). Guarded by
	// the balancer lock.
	signalsAt time.Time
	// maint is the backend's maintenance lease, nil while it serves normally.
	maint *maintRecord
	// passthrough counts the in-flight requests that take no slot (they are
	// not in leases) so a drain waits for them too.
	passthrough int

	poke       chan struct{}
	healthPoke chan struct{}
	// signalsPoke wakes the scheduler-signals poll loop early, so a slot a
	// release just freed can be pinned again without waiting out the poll
	// interval. Capacity 1: a pending wake covers any number of releases.
	signalsPoke chan struct{}
}

func newBackend(cfg config.Backend, idx int) *backend {
	return &backend{
		cfg:         cfg,
		idx:         idx,
		hyst:        Hysteresis{Fall: cfg.Health.Fall, Rise: cfg.Health.Rise, Healthy: cfg.Health.Initial == "up"},
		leases:      map[uint64]*Lease{},
		poke:        make(chan struct{}, 1),
		healthPoke:  make(chan struct{}, 1),
		signalsPoke: make(chan struct{}, 1),
	}
}

func (b *backend) slotsFresh(now time.Time) bool {
	return b.snap != nil && len(b.snap.slots) > 0 && now.Sub(b.snap.gotAt) <= b.cfg.Capacity.StaleAfter.D()
}

// routable reports whether the router may send this backend new requests:
// healthy and not held out by a maintenance lease. Caller holds the balancer
// lock.
func (b *backend) routable() bool {
	return b.hyst.Healthy && b.maint == nil
}

// view computes what Decide sees. Caller holds the balancer lock.
func (b *backend) view(now time.Time) View {
	v := View{Name: b.cfg.Name, Healthy: b.routable(), Reserve: b.cfg.ReserveSlots, FastPrefill: b.cfg.FastPrefill, MaxBusySlots: b.cfg.MaxBusySlots}
	c := b.cfg.Capacity
	if c.MaxInflight > 0 && len(b.leases) >= c.MaxInflight {
		v.AtCap = true
	}
	// The context size and the busy count are reported even when the backend is out of rotation,
	// so requests are still judged too large for the fleet as a whole, and /status still says
	// what runs there.
	fresh := b.slotsFresh(now)
	// Requests this router sent that the snapshot cannot show yet take a free slot each: the
	// smallest that holds them (best fit), else the largest; they count as busy until it can.
	var unseen []int
	if fresh {
		for _, s := range b.snap.slots {
			v.MaxCtx = max(v.MaxCtx, s.NCtx)
			if s.IsProcessing {
				v.BusySlots++
			}
		}
		for _, l := range b.leases {
			if b.unseen(l, now) {
				unseen = append(unseen, l.need)
			}
		}
		v.BusySlots += len(unseen)
	} else {
		v.MaxCtx = c.FallbackSlotCtx
		v.BusySlots = len(b.leases)
	}
	if !v.Healthy {
		// Unhealthy or leased out: no slot is usable now.
		return v
	}
	if !fresh {
		n := c.FallbackSlots - len(b.leases)
		for range max(n, 0) {
			v.Free = append(v.Free, c.FallbackSlotCtx)
		}
		return v
	}
	for _, s := range b.snap.slots {
		if !s.IsProcessing {
			v.Free = append(v.Free, s.NCtx)
		}
	}
	sort.Sort(sort.Reverse(sort.IntSlice(unseen)))
	sort.Ints(v.Free)
	for _, need := range unseen {
		if len(v.Free) == 0 {
			break
		}
		pick := len(v.Free) - 1
		for i, f := range v.Free {
			if f >= need {
				pick = i
				break
			}
		}
		v.Free = append(v.Free[:pick], v.Free[pick+1:]...)
	}
	return v
}

func (s *snapshot) busy() int {
	n := 0
	for _, sl := range s.slots {
		if sl.IsProcessing {
			n++
		}
	}
	return n
}

// ctxInUse is the deepest prompt any slot of the snapshot currently holds.
// Generated tokens are not visible on /slots, so this undercounts a long
// decode by its output so far.
func (s *snapshot) ctxInUse() int {
	n := 0
	for _, sl := range s.slots {
		n = max(n, sl.NPromptTokens)
	}
	return n
}

// ctxCapacity is the largest window any slot of the snapshot offers.
func (s *snapshot) ctxCapacity() int {
	n := 0
	for _, sl := range s.slots {
		n = max(n, sl.NCtx)
	}
	return n
}

// unseen reports whether lease l is not yet visible in /slots. A lease stays
// unseen until a snapshot taken after it started shows as many busy slots as
// the backend should have with it running (see expectedBusy), or until
// observe_timeout passes. llama-server tokenizes a prompt before the request
// takes a slot, so a large prompt can be invisible for seconds; a time window
// alone would hand its slot out twice. Caller holds the balancer lock.
func (b *backend) unseen(l *Lease, now time.Time) bool {
	return !l.seen && now.Sub(l.start) < b.cfg.Capacity.ObserveTimeout.D()
}

// expectedBusy is the busy count /slots should show once a lease granted now
// is visible: the current snapshot's busy slots, plus every lease still
// unseen, plus the new one. Caller holds the balancer lock.
func (b *backend) expectedBusy(now time.Time) int {
	n := 1
	if b.snap != nil {
		n += b.snap.busy()
	}
	for _, l := range b.leases {
		if b.unseen(l, now) {
			n++
		}
	}
	return n
}

// observe stores a new snapshot and marks the leases it shows as seen.
// Caller holds the balancer lock.
func (b *backend) observe(s *snapshot) {
	b.snap = s
	busy := s.busy()
	for _, l := range b.leases {
		if !l.seen && s.sentAt.After(l.start) && busy >= l.expectBusy {
			l.seen = true
		}
	}
}

// forget drops a finished lease. Leases that started after it counted it in
// their expected busy count, so theirs drops by one.
func (b *backend) forget(gone *Lease) {
	delete(b.leases, gone.id)
	for _, l := range b.leases {
		if !l.seen && l.id > gone.id {
			l.expectBusy--
		}
	}
}

func (b *backend) mode(now time.Time) string {
	if b.slotsFresh(now) {
		return "slots"
	}
	return "fallback"
}

func (b *backend) endpoint(path string) string {
	u := *b.cfg.ParsedURL
	u.Path += path
	return u.String()
}

// signalsPath is the scheduler-signals endpoint of the fwe contract; the
// contract fixes the path, so it is not configurable.
const signalsPath = "/fwe/v1/signals"

// pollSignals fetches the backend's scheduler-signals body verbatim. The
// poll loop parses it once (fwesignals.Parse) and the readers decide what
// the parsed body says (fwesignals.Credit and fwesignals.Rates); a poll here
// only moves bytes and refuses anything but a 200.
func (b *backend) pollSignals(ctx context.Context, client *http.Client) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, b.cfg.Capacity.PollTimeout.D())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.endpoint(signalsPath), nil)
	if err != nil {
		return nil, err
	}
	if b.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+b.cfg.APIKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("signals status %d", resp.StatusCode)
	}
	return body, nil
}

// checkHealth performs one health check.
func (b *backend) checkHealth(ctx context.Context, client *http.Client) error {
	ctx, cancel := context.WithTimeout(ctx, b.cfg.Health.Timeout.D())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.endpoint(b.cfg.Health.Path), nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health status %d", resp.StatusCode)
	}
	return nil
}

// pollSlots fetches the backend's slot list.
func (b *backend) pollSlots(ctx context.Context, client *http.Client) ([]slotInfo, error) {
	ctx, cancel := context.WithTimeout(ctx, b.cfg.Capacity.PollTimeout.D())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.endpoint(b.cfg.Capacity.SlotsPath), nil)
	if err != nil {
		return nil, err
	}
	if b.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+b.cfg.APIKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("slots status %d", resp.StatusCode)
	}
	var slots []slotInfo
	if err := json.Unmarshal(body, &slots); err != nil {
		return nil, fmt.Errorf("slots: %w", err)
	}
	if len(slots) == 0 {
		return nil, fmt.Errorf("slots: empty list")
	}
	return slots, nil
}
