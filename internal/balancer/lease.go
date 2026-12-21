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
	"sort"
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
type maintRecord struct {
	holder, reason string
	state          maintState
	takenAt        time.Time
	expires        time.Time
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
	for _, v := range views {
		if v.Name == target || !v.Healthy {
			continue
		}
		others++
		free += max(len(v.Free)-v.Reserve, 0)
	}
	if others == 0 {
		return "no other healthy backend would remain to serve requests"
	}
	if free < minFree {
		return fmt.Sprintf("the %d remaining healthy backend(s) hold %d free non-reserved slot(s), fewer than maintenance.min_free_slots=%d",
			others, free, minFree)
	}
	return ""
}

// TakeMaintenance takes a maintenance lease on a backend: from now on the
// router sends it no new requests (affinity hits included), in-flight ones
// finish, and the lease reports draining until they have, then drained. A new
// lease needs a ttl (capped by maintenance.max_ttl) and passes a capacity
// check on the backends that remain, unless force is set. Taking a backend
// that the same holder already leases extends the lease.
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
	capNote := capacityReason(b.views(now), name, b.maintMinFree)
	if capNote != "" && !force {
		return LeaseInfo{}, leaseErr(http.StatusConflict, "%s", capNote)
	}
	ttl = min(ttl, b.maintMaxTTL)
	state := maintDraining
	if len(be.leases) == 0 {
		state = maintDrained
	}
	takenAt := now
	verb := "taken"
	if be.maint != nil && be.maint.state != maintReturning && be.maint.holder == holder {
		verb = "extended"
		takenAt = be.maint.takenAt
	} else if be.maint != nil && be.maint.state != maintReturning {
		return LeaseInfo{}, leaseErr(http.StatusConflict, "the backend is already leased by %q", be.maint.holder)
	}
	be.maint = &maintRecord{
		holder:  holder,
		reason:  reason,
		state:   state,
		takenAt: takenAt,
		expires: now.Add(ttl),
	}
	if force && capNote != "" {
		b.log.Warn("maintenance lease forced past the capacity check", "backend", name, "holder", holder, "capacity", capNote)
	} else {
		b.log.Info("maintenance lease "+verb, "backend", name, "holder", holder, "reason", reason,
			"state", state.String(), "expires", be.maint.expires.Format(time.RFC3339))
	}
	b.saveMaintLocked()
	b.maintChangedLocked()
	b.dispatchLocked()
	return be.leaseInfo(), nil
}

// ReleaseMaintenance ends a lease early. The backend stays out of the pool
// (state returning) until its health check passes. With holder set, only that
// holder may release.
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
	b.maintEndLocked(be, "released")
	return be.leaseInfo(), nil
}

// WaitMaintenance waits until the backend has no more in-flight requests
// (drained), its lease ends, or the timeout passes. It returns the observed
// state ("" when the backend has no lease) and whether that state ends the
// wait.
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
			return state, true, nil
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
				return "", true, nil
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

// maintDrainedLocked flips draining to drained when the backend's last
// in-flight request finished. Caller holds the lock.
func (b *Balancer) maintDrainedLocked(be *backend) {
	if be.maint == nil || be.maint.state != maintDraining || len(be.leases) > 0 {
		return
	}
	be.maint.state = maintDrained
	b.log.Info("maintenance lease drained", "backend", be.cfg.Name, "holder", be.maint.holder)
	b.saveMaintLocked()
	b.maintChangedLocked()
}

// maintEndLocked ends an active lease (released or expired): the backend
// stays out of the pool until its health check passes. Caller holds the lock.
func (b *Balancer) maintEndLocked(be *backend, verb string) {
	if be.maint == nil || be.maint.state == maintReturning {
		return
	}
	be.maint.state = maintReturning
	b.log.Info("maintenance lease "+verb, "backend", be.cfg.Name, "holder", be.maint.holder,
		"state", be.maint.state.String(), "expires", be.maint.expires.Format(time.RFC3339))
	b.saveMaintLocked()
	b.maintChangedLocked()
	b.dispatchLocked()
	select {
	case be.healthPoke <- struct{}{}:
	default:
	}
}

// maintSweepLocked ends active leases whose expiry has passed. Caller holds
// the lock (the Run ticker calls it every second).
func (b *Balancer) maintSweepLocked(now time.Time) {
	for _, be := range b.backends {
		if be.maint != nil && be.maint.state != maintReturning && !now.Before(be.maint.expires) {
			b.maintEndLocked(be, "expired")
		}
	}
}

// maintHealthLocked returns a backend to the pool once its lease has ended
// and a health check passed. Caller holds the lock (the health loop calls it
// after every check).
func (b *Balancer) maintHealthLocked(be *backend) {
	if be.maint == nil || be.maint.state != maintReturning || !be.hyst.Healthy {
		return
	}
	name, holder := be.cfg.Name, be.maint.holder
	be.maint = nil
	b.log.Info("backend returned to the pool after maintenance", "backend", name, "holder", holder)
	b.saveMaintLocked()
	b.maintChangedLocked()
	b.dispatchLocked()
}

// maintDiskVersion is the lease file format version.
const maintDiskVersion = 1

type maintDisk struct {
	Version int         `json:"version"`
	Leases  []LeaseInfo `json:"leases"`
}

// saveMaintLocked writes the lease file atomically (temp file, fsync, rename)
// so leases survive a restart. Writes are small and rare; the caller holds
// the lock.
func (b *Balancer) saveMaintLocked() {
	if b.maintPath == "" {
		return
	}
	d := maintDisk{Version: maintDiskVersion}
	for _, be := range b.backends {
		if be.maint != nil {
			d.Leases = append(d.Leases, be.leaseInfo())
		}
	}
	data, err := json.Marshal(d)
	if err != nil {
		b.log.Error("marshal maintenance leases", "error", err)
		return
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
	if err != nil {
		b.log.Error("save maintenance leases", "path", b.maintPath, "error", err)
	}
}

// loadMaint restores persisted leases at startup. A lease still in the future
// continues as drained (the restart emptied in-flight); an expired one goes
// straight to returning, so the backend stays out until healthy. A missing
// file is normal; a broken one is logged and ignored rather than blocking
// startup over a cache file.
func (b *Balancer) loadMaint() {
	if b.maintPath == "" {
		return
	}
	data, err := os.ReadFile(b.maintPath)
	if err != nil {
		if !errors.Is(err, fs.ErrNotExist) {
			b.log.Error("load maintenance leases", "path", b.maintPath, "error", err)
		}
		return
	}
	var d maintDisk
	if err := json.Unmarshal(data, &d); err != nil {
		b.log.Error("load maintenance leases: unreadable file, starting without leases", "path", b.maintPath, "error", err)
		return
	}
	if d.Version != maintDiskVersion {
		b.log.Error("load maintenance leases: unsupported version, starting without leases", "path", b.maintPath, "version", d.Version)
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
		state := maintDrained
		if !b.now().Before(li.Expires) {
			state = maintReturning
		}
		be.maint = &maintRecord{
			holder:  li.Holder,
			reason:  li.Reason,
			state:   state,
			takenAt: li.TakenAt,
			expires: li.Expires,
		}
		restored++
	}
	if restored > 0 {
		b.log.Info("maintenance leases restored", "count", restored, "path", b.maintPath)
	}
}
