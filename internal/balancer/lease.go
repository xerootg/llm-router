// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// Maintenance lease states, as reported by the API, /status and metrics.
const (
	StateDraining  = "draining"  // lease held, requests still in flight
	StateDrained   = "drained"   // lease held, nothing in flight
	StateReturning = "returning" // lease ended, waiting for a passing health check
)

// maintState is the closed set of lease states.
type maintState uint8

const (
	maintDraining maintState = iota + 1
	maintDrained
	maintReturning
)

func (s maintState) String() string {
	switch s {
	case maintDraining:
		return StateDraining
	case maintDrained:
		return StateDrained
	case maintReturning:
		return StateReturning
	default:
		return ""
	}
}

// maintRecord is the live lease state of one backend. Guarded by Balancer.mu.
// returnSince marks when the lease entered returning: only health checks that
// started after it count toward the return (a check from the lease's active
// era says nothing about the backend now). okRun counts consecutive passing
// checks since then.
type maintRecord struct {
	holder, reason string
	state          maintState
	takenAt        time.Time
	expires        time.Time
	returnSince    time.Time
	okRun          int
}

// LeaseInfo is one maintenance lease as the API, /status and the lease file
// report it.
type LeaseInfo struct {
	Backend string    `json:"backend"`
	Holder  string    `json:"holder"`
	Reason  string    `json:"reason"`
	State   string    `json:"state"`
	TakenAt time.Time `json:"taken_at"`
	Expires time.Time `json:"expires"`
}

// LeaseError refuses a maintenance-lease request: Status is the HTTP status
// and Reason is plain text for the caller.
type LeaseError struct {
	Status int
	Reason string
}

func (e *LeaseError) Error() string { return e.Reason }

func leaseErr(status int, format string, args ...any) *LeaseError {
	return &LeaseError{Status: status, Reason: fmt.Sprintf(format, args...)}
}

// capacityReason decides whether backend target may be leased out. It returns
// "" when the healthy backends that remain can carry the traffic, else a plain
// reason. A view that is not Healthy is already out of rotation (unhealthy or
// leased), so it cannot help carry anything.
func capacityReason(views []View, target string, minFree int) string {
	var free, others int
	var capped []string
	for _, v := range views {
		if v.Name == target || !v.Healthy {
			continue
		}
		others++
		if v.MaxBusySlots > 0 && v.BusySlots >= v.MaxBusySlots {
			// At its cap a backend fits no new conversation: its free slots are not capacity.
			capped = append(capped, v.Name)
			continue
		}
		room := max(len(v.Free)-v.Reserve, 0)
		if v.MaxBusySlots > 0 {
			// Below its cap a backend still fits only as many new conversations as it has to spare.
			room = min(room, v.MaxBusySlots-v.BusySlots)
		}
		free += room
	}
	if others == 0 {
		return "no other healthy backend would remain to serve requests"
	}
	if free < minFree {
		reason := fmt.Sprintf("the %d remaining healthy backend(s) hold %d free non-reserved slot(s), fewer than maintenance.min_free_slots=%d",
			others, free, minFree)
		if len(capped) > 0 {
			reason += fmt.Sprintf(" (%s at max_busy_slots, which fits no new conversation)", strings.Join(capped, ", "))
		}
		return reason
	}
	return ""
}

// TakeMaintenance takes a maintenance lease on a backend: from now on the
// router sends it no new requests (affinity hits included), in-flight ones
// finish, and the lease reports draining until they have, then drained. A new
// lease needs a ttl (capped by maintenance.max_ttl) and passes a capacity
// check on the backends that remain, unless force is set. Taking a backend
// that the same holder already leases extends the lease; an extension skips
// the capacity check, since the traffic the lease already took is accounted
// for. A lease that cannot be persisted is not granted.
func (b *Balancer) TakeMaintenance(name, holder, reason string, ttl time.Duration, force bool) (LeaseInfo, error) {
	if holder == "" || len(holder) > 256 {
		return LeaseInfo{}, leaseErr(http.StatusBadRequest, "holder is required and must be at most 256 bytes")
	}
	if reason == "" || len(reason) > 256 {
		return LeaseInfo{}, leaseErr(http.StatusBadRequest, "reason is required and must be at most 256 bytes")
	}
	if ttl <= 0 {
		return LeaseInfo{}, leaseErr(http.StatusBadRequest, `ttl is required as a Go duration, e.g. "30m"`)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.now()
	be := b.backendLocked(name)
	if be == nil {
		return LeaseInfo{}, leaseErr(http.StatusNotFound, "unknown backend %q", name)
	}
	prev := be.maint
	extend := prev != nil && prev.state != maintReturning && prev.holder == holder
	if prev != nil && prev.state == maintReturning {
		return LeaseInfo{}, leaseErr(http.StatusConflict, "the backend is returning from %q's lease; retry after its health check passes", prev.holder)
	}
	if prev != nil && !extend {
		return LeaseInfo{}, leaseErr(http.StatusConflict, "the backend is already leased by %q", prev.holder)
	}
	if !extend {
		capNote := capacityReason(b.views(now), name, b.maintMinFree)
		if capNote != "" && !force {
			return LeaseInfo{}, leaseErr(http.StatusConflict, "%s", capNote)
		}
		if capNote != "" {
			b.log.Warn("maintenance lease forced past the capacity check", "backend", name, "holder", holder, "capacity", capNote)
		}
	}
	ttl = min(ttl, b.maintMaxTTL)
	state := maintDraining
	if len(be.leases) == 0 && be.passthrough == 0 {
		state = maintDrained
	}
	takenAt := now
	verb := "taken"
	if extend {
		verb = "extended"
		takenAt = prev.takenAt
	}
	rec := &maintRecord{
		holder:  holder,
		reason:  reason,
		state:   state,
		takenAt: takenAt,
		expires: now.Add(ttl),
	}
	be.maint = rec
	if err := b.saveMaintLocked(); err != nil {
		be.maint = prev // the lease is not granted if it cannot be persisted
		return LeaseInfo{}, leaseErr(http.StatusInternalServerError, "persisting the lease failed, not granted: %v", err)
	}
	b.log.Info("maintenance lease "+verb, "backend", name, "holder", holder, "reason", reason,
		"state", state.String(), "expires", rec.expires.Format(time.RFC3339))
	b.maintChangedLocked()
	b.dispatchLocked()
	return be.leaseInfo(), nil
}

// ReleaseMaintenance ends a lease early. The backend stays out of the pool
// (state returning) until health checks that started after the release pass.
// With holder set, only that holder may release.
func (b *Balancer) ReleaseMaintenance(name, holder string) (LeaseInfo, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	be := b.backendLocked(name)
	if be == nil {
		return LeaseInfo{}, leaseErr(http.StatusNotFound, "unknown backend %q", name)
	}
	if be.maint == nil {
		return LeaseInfo{}, leaseErr(http.StatusNotFound, "no maintenance lease for backend %q", name)
	}
	if holder != "" && holder != be.maint.holder {
		return LeaseInfo{}, leaseErr(http.StatusConflict, "the lease is held by %q", be.maint.holder)
	}
	if be.maint.state == maintReturning {
		return LeaseInfo{}, leaseErr(http.StatusNotFound, "the lease has already ended; the backend is returning")
	}
	if err := b.maintEndLocked(be, "released"); err != nil {
		return LeaseInfo{}, leaseErr(http.StatusInternalServerError, "releasing failed, lease still held: %v", err)
	}
	return be.leaseInfo(), nil
}

// WaitMaintenance waits until the backend has no more in-flight requests
// (drained), its lease ends, or the timeout passes. It returns the observed
// state ("" when the backend has no lease) and whether that state is drained.
func (b *Balancer) WaitMaintenance(ctx context.Context, name string, timeout time.Duration) (string, bool, error) {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	b.mu.Lock()
	be := b.backendLocked(name)
	if be == nil {
		b.mu.Unlock()
		return "", false, leaseErr(http.StatusNotFound, "unknown backend %q", name)
	}
	for {
		if be.maint == nil || be.maint.state != maintDraining {
			state := ""
			if be.maint != nil {
				state = be.maint.state.String()
			}
			b.mu.Unlock()
			return state, state == StateDrained, nil
		}
		wake := b.maintWake
		b.mu.Unlock()
		select {
		case <-ctx.Done():
			return StateDraining, false, ctx.Err()
		case <-timer.C:
			b.mu.Lock()
			state := ""
			if cur := b.backendLocked(name); cur != nil && cur.maint != nil {
				state = cur.maint.state.String()
			}
			b.mu.Unlock()
			return state, false, nil
		case <-wake:
			b.mu.Lock()
			be = b.backendLocked(name)
			if be == nil {
				b.mu.Unlock()
				return "", false, nil
			}
		}
	}
}

// MaintenanceList returns every live lease, sorted by backend name.
func (b *Balancer) MaintenanceList() []LeaseInfo {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]LeaseInfo, 0, len(b.backends))
	for _, be := range b.backends {
		if be.maint != nil {
			out = append(out, be.leaseInfo())
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Backend < out[j].Backend })
	return out
}

func (be *backend) leaseInfo() LeaseInfo {
	return LeaseInfo{
		Backend: be.cfg.Name,
		Holder:  be.maint.holder,
		Reason:  be.maint.reason,
		State:   be.maint.state.String(),
		TakenAt: be.maint.takenAt,
		Expires: be.maint.expires,
	}
}

func (b *Balancer) backendLocked(name string) *backend {
	for _, be := range b.backends {
		if be.cfg.Name == name {
			return be
		}
	}
	return nil
}

// maintChangedLocked wakes WaitMaintenance callers.
func (b *Balancer) maintChangedLocked() {
	close(b.maintWake)
	b.maintWake = make(chan struct{})
}

// maintDrainedLocked flips draining to drained when the backend has no
// in-flight request left (slot requests and slot-less passthrough ones). It is
// idempotent: the sweep calls it again so a transition whose save failed is
// retried. Caller holds the lock.
func (b *Balancer) maintDrainedLocked(be *backend) {
	if be.maint == nil || be.maint.state != maintDraining || len(be.leases) > 0 || be.passthrough > 0 {
		return
	}
	be.maint.state = maintDrained
	if err := b.saveMaintLocked(); err != nil {
		be.maint.state = maintDraining // retried by the sweep
		b.log.Error("save maintenance leases", "path", b.maintPath, "error", err)
		return
	}
	b.log.Info("maintenance lease drained", "backend", be.cfg.Name, "holder", be.maint.holder)
	b.maintChangedLocked()
}

// maintEndLocked ends an active lease (released or expired): the backend
// stays out of the pool until health checks that started after this pass. If
// the change cannot be persisted the state is rolled back, so the lease
// stays held and the sweep retries the expiry. Caller holds the lock.
func (b *Balancer) maintEndLocked(be *backend, verb string) error {
	rec := be.maint
	if rec == nil || rec.state == maintReturning {
		return nil
	}
	prev := rec.state
	rec.state = maintReturning
	rec.returnSince = b.now()
	rec.okRun = 0
	if err := b.saveMaintLocked(); err != nil {
		rec.state = prev
		return err
	}
	b.log.Info("maintenance lease "+verb, "backend", be.cfg.Name, "holder", rec.holder,
		"state", rec.state.String(), "expires", rec.expires.Format(time.RFC3339))
	b.maintChangedLocked()
	b.dispatchLocked()
	select {
	case be.healthPoke <- struct{}{}:
	default:
	}
	return nil
}

// maintSweepLocked ends active leases whose expiry has passed and retries
// drained transitions that failed to save. Caller holds the lock (the Run
// ticker calls it every second).
func (b *Balancer) maintSweepLocked(now time.Time) {
	for _, be := range b.backends {
		if be.maint == nil || be.maint.state == maintReturning {
			continue
		}
		if !now.Before(be.maint.expires) {
			if err := b.maintEndLocked(be, "expired"); err != nil {
				b.log.Error("maintenance lease expiry not persisted; retrying", "backend", be.cfg.Name, "error", err)
			}
			continue
		}
		b.maintDrainedLocked(be)
	}
}

// maintHealthLocked returns a backend to the pool once its lease has ended
// and Rise health checks that started after that have all passed. A failing
// check resets the count; a check that started before the lease ended (or
// while it was still active) is stale and does not count. Caller holds the
// lock (the health loop calls it after every check).
func (b *Balancer) maintHealthLocked(be *backend, checkStarted time.Time, checkOK bool) {
	rec := be.maint
	if rec == nil || rec.state != maintReturning {
		return
	}
	if !checkOK {
		rec.okRun = 0
		return
	}
	if !checkStarted.After(rec.returnSince) {
		return
	}
	rec.okRun++
	if rec.okRun < be.cfg.Health.Rise {
		return
	}
	name, holder, checks := be.cfg.Name, rec.holder, rec.okRun
	be.maint = nil
	if err := b.saveMaintLocked(); err != nil {
		// Roll back so the backend stays out; the next passing check retries.
		be.maint = rec
		b.log.Error("save maintenance leases", "path", b.maintPath, "error", err)
		return
	}
	b.log.Info("backend returned to the pool after maintenance", "backend", name, "holder", holder, "checks", checks)
	b.maintChangedLocked()
	b.dispatchLocked()
}

// maintDiskVersion is the lease file format version.
const maintDiskVersion = 1

type maintDisk struct {
	Version int         `json:"version"`
	Leases  []LeaseInfo `json:"leases"`
}

// saveMaintLocked writes the lease file atomically (temp file, fsync, rename,
// directory fsync) so leases survive a restart. Callers decide whether a
// failure rolls their change back. The caller holds the lock; writes are
// small and rare.
func (b *Balancer) saveMaintLocked() error {
	if b.maintPath == "" {
		return nil
	}
	d := maintDisk{Version: maintDiskVersion}
	for _, be := range b.backends {
		if be.maint != nil {
			d.Leases = append(d.Leases, be.leaseInfo())
		}
	}
	data, err := json.Marshal(d)
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}
	tmp := b.maintPath + ".tmp"
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err == nil {
		_, err = f.Write(data)
		if err == nil {
			err = f.Sync()
		}
		err = errors.Join(err, f.Close())
		if err == nil {
			err = os.Rename(tmp, b.maintPath)
		}
	}
	if err == nil {
		// Make the rename itself durable.
		dir, derr := os.Open(filepath.Dir(b.maintPath))
		if derr == nil {
			err = errors.Join(dir.Sync(), dir.Close())
		} else {
			err = derr
		}
	}
	return err
}

// loadMaint restores persisted leases at startup. A lease still in the future
// continues as drained (the restart emptied in-flight); an expired one goes
// straight to returning, so the backend stays out until healthy. A missing
// file is normal; an unreadable one is moved aside and the router starts
// without leases rather than blocking over a cache file.
func (b *Balancer) loadMaint() {
	if b.maintPath == "" {
		return
	}
	data, err := os.ReadFile(b.maintPath)
	if err != nil {
		if !errors.Is(err, fs.ErrNotExist) {
			b.log.Error("load maintenance leases", "path", b.maintPath, "error", err)
		}
		b.maintCheckWritable()
		return
	}
	var d maintDisk
	if err := json.Unmarshal(data, &d); err != nil {
		b.retireBrokenMaintFile("unreadable json", err)
		b.maintCheckWritable()
		return
	}
	if d.Version != maintDiskVersion {
		b.retireBrokenMaintFile(fmt.Sprintf("version %d, want %d", d.Version, maintDiskVersion), errVersionMismatch)
		b.maintCheckWritable()
		return
	}
	byName := map[string]*backend{}
	for _, be := range b.backends {
		byName[be.cfg.Name] = be
	}
	restored := 0
	for _, li := range d.Leases {
		be := byName[li.Backend]
		if be == nil {
			b.log.Warn("maintenance lease for an unknown backend dropped", "backend", li.Backend)
			continue
		}
		rec := &maintRecord{
			holder:  li.Holder,
			reason:  li.Reason,
			takenAt: li.TakenAt,
			expires: li.Expires,
		}
		if !b.now().Before(li.Expires) {
			rec.state = maintReturning
			rec.returnSince = b.now()
		} else {
			rec.state = maintDrained
		}
		be.maint = rec
		restored++
	}
	if restored > 0 {
		b.log.Info("maintenance leases restored", "count", restored, "path", b.maintPath)
	}
	b.maintCheckWritable()
}

var errVersionMismatch = errors.New("unsupported version")

// retireBrokenMaintFile moves an unreadable lease file aside so the router
// starts without leases and the broken file is kept for inspection.
func (b *Balancer) retireBrokenMaintFile(why string, err error) {
	bad := b.maintPath + ".corrupt-" + b.now().UTC().Format("20060102T150405.000000000Z")
	if rerr := os.Rename(b.maintPath, bad); rerr != nil {
		b.log.Error("load maintenance leases: unreadable file, and moving it aside failed", "path", b.maintPath, "reason", why, "error", err.Error(), "rename_error", rerr.Error())
		return
	}
	b.log.Error("load maintenance leases: file moved aside, starting without leases", "path", b.maintPath, "moved_to", bad, "reason", why, "error", err.Error())
}

// maintCheckWritable verifies early that the lease path can be written, so a
// misconfigured path shows up at startup and not only when a lease is taken.
func (b *Balancer) maintCheckWritable() {
	dir := filepath.Dir(b.maintPath)
	probe := filepath.Join(dir, ".llm-router-lease-probe")
	f, err := os.OpenFile(probe, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err == nil {
		err = errors.Join(f.Close(), os.Remove(probe))
	}
	if err != nil {
		b.log.Error("maintenance.path is not writable; taking leases will fail", "path", b.maintPath, "error", err)
	}
}
