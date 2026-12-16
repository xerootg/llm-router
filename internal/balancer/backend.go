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

	poke       chan struct{}
	healthPoke chan struct{}
}

func newBackend(cfg config.Backend, idx int) *backend {
	return &backend{
		cfg:        cfg,
		idx:        idx,
		hyst:       Hysteresis{Fall: cfg.Health.Fall, Rise: cfg.Health.Rise, Healthy: cfg.Health.Initial == "up"},
		leases:     map[uint64]*Lease{},
		poke:       make(chan struct{}, 1),
		healthPoke: make(chan struct{}, 1),
	}
}

func (b *backend) slotsFresh(now time.Time) bool {
	return b.snap != nil && len(b.snap.slots) > 0 && now.Sub(b.snap.gotAt) <= b.cfg.Capacity.StaleAfter.D()
}

// view computes what Decide sees. Caller holds the balancer lock.
func (b *backend) view(now time.Time) View {
	v := View{Name: b.cfg.Name, Healthy: b.hyst.Healthy, Reserve: b.cfg.ReserveSlots}
	c := b.cfg.Capacity
	if c.MaxInflight > 0 && len(b.leases) >= c.MaxInflight {
		v.AtCap = true
	}
	if !b.slotsFresh(now) {
		n := c.FallbackSlots - len(b.leases)
		for range max(n, 0) {
			v.Free = append(v.Free, c.FallbackSlotCtx)
		}
		v.MaxCtx = c.FallbackSlotCtx
		return v
	}
	for _, s := range b.snap.slots {
		v.MaxCtx = max(v.MaxCtx, s.NCtx)
		if !s.IsProcessing {
			v.Free = append(v.Free, s.NCtx)
		}
	}
	// Requests this router sent that the snapshot cannot show yet take a free
	// slot each: the smallest that holds them (best fit), else the largest.
	cut := b.snap.sentAt.Add(-c.ObserveGrace.D())
	var unseen []int
	for _, l := range b.leases {
		if l.start.After(cut) {
			unseen = append(unseen, l.need)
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
	defer resp.Body.Close()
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
	defer resp.Body.Close()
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
