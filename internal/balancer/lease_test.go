// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/metrics"
)

func maintConfig(t *testing.T, path string) *config.Config {
	t.Helper()
	yml := fmt.Sprintf(`
maintenance: {path: %q, max_ttl: 1h, min_free_slots: 1}
backends:
  - name: a
    url: http://backend-a.example:8080
    reserve_slots: 1
    health: {rise: 2}
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
  - name: b
    url: http://backend-b.example:8080
    reserve_slots: 1
    health: {rise: 2}
    capacity: {fallback_slots: 2, fallback_slot_ctx: 1000000}
`, path)
	return testConfig(t, yml)
}

func newMaintBalancer(t *testing.T, path string) (*Balancer, *time.Time) {
	t.Helper()
	b := New(maintConfig(t, path), slog.New(slog.NewTextHandler(io.Discard, nil)), metrics.New())
	// A frozen real timestamp: persisted leases must compare sensibly against
	// the wall clock another process would use.
	now := time.Now()
	b.now = func() time.Time { return now }
	return b, &now
}

func TestMaintStateStrings(t *testing.T) {
	tests := map[maintState]string{
		maintDraining:  "draining",
		maintDrained:   "drained",
		maintReturning: "returning",
		maintState(0):  "",
	}
	for s, want := range tests {
		if got := s.String(); got != want {
			t.Errorf("state %d: %q, want %q", s, got, want)
		}
	}
}

func TestMaintCapacityReason(t *testing.T) {
	tests := []struct {
		name    string
		views   []View
		target  string
		minFree int
		want    string // "" = allowed
	}{
		{
			name:    "no other healthy backend",
			views:   []View{{Name: "a", Healthy: true, Free: []int{1, 2}}},
			target:  "a",
			minFree: 1,
			want:    "no other healthy backend",
		},
		{
			name:    "others below the minimum",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: true, Free: []int{1}, Reserve: 1}},
			target:  "a",
			minFree: 1,
			want:    "fewer than maintenance.min_free_slots",
		},
		{
			name:    "reserve slots do not count",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: true, Free: []int{1, 2}, Reserve: 1}},
			target:  "a",
			minFree: 2,
			want:    "fewer than maintenance.min_free_slots",
		},
		{
			name:    "unhealthy others do not count",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: false, Free: []int{1, 2, 3}}},
			target:  "a",
			minFree: 1,
			want:    "no other healthy backend",
		},
		{
			name:    "leased-out others do not count (not Healthy)",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: false}},
			target:  "a",
			minFree: 1,
			want:    "no other healthy backend",
		},
		{
			name:    "allowed at the minimum",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: true, Free: []int{1, 2}, Reserve: 1}, {Name: "c", Healthy: true, Free: []int{1}}},
			target:  "a",
			minFree: 2,
			want:    "",
		},
		{
			name:    "a backend at its max_busy_slots holds nothing free for new conversations",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: true, Free: []int{1, 2, 3}, BusySlots: 2, MaxBusySlots: 2}},
			target:  "a",
			minFree: 1,
			want:    "fewer than maintenance.min_free_slots=1 (b at max_busy_slots, which fits no new conversation)",
		},
		{
			name:    "a backend one below its cap fits one new conversation, whatever its free slots",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: true, Free: []int{1, 2, 3}, BusySlots: 1, MaxBusySlots: 2}},
			target:  "a",
			minFree: 2,
			want:    "fewer than maintenance.min_free_slots",
		},
		{
			name:    "a capped backend before one with room: the free slots of the latter count",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: true, Free: []int{1, 2, 3}, BusySlots: 2, MaxBusySlots: 2}, {Name: "c", Healthy: true, Free: []int{1, 2}}},
			target:  "a",
			minFree: 1,
			want:    "",
		},
		{
			name:    "zero minimum only needs a healthy other",
			views:   []View{{Name: "a", Healthy: true}, {Name: "b", Healthy: true}},
			target:  "a",
			minFree: 0,
			want:    "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := capacityReason(tt.views, tt.target, tt.minFree)
			if tt.want == "" {
				if got != "" {
					t.Fatalf("refused: %q", got)
				}
				return
			}
			if !strings.Contains(got, tt.want) {
				t.Fatalf("reason %q, want it to contain %q", got, tt.want)
			}
		})
	}
}

// Take while a request is in flight: draining; new requests (affinity
// included) go elsewhere.
func TestMaintTakeDrains(t *testing.T) {
	b, _ := newMaintBalancer(t, "")
	hold := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10}) // in flight on a

	li, err := b.TakeMaintenance("a", "agent", "upgrade", time.Hour, false)
	if err != nil {
		t.Fatal(err)
	}
	if li.State != StateDraining {
		t.Fatalf("state %q, want draining", li.State)
	}

	// A new request goes to b...
	l := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10, ConversationKey: "conv"})
	if l.Backend != "b" {
		t.Fatalf("routed to %s, want b", l.Backend)
	}
	l.Release(true)
	// ...and an affinity hit for the conversation a served moves too.
	b.mu.Lock()
	b.aff.put("conv", "a", 10, b.now())
	b.mu.Unlock()
	l = acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10, ConversationKey: "conv"})
	if l.Backend != "b" {
		t.Fatalf("affinity routed to %s, want b", l.Backend)
	}
	l.Release(false)
	_ = hold
}

// The full life cycle: draining -> drained -> released -> returning -> gone.
func TestMaintLifeCycle(t *testing.T) {
	b, _ := newMaintBalancer(t, "")
	hold := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	if _, err := b.TakeMaintenance("a", "agent", "upgrade", 30*time.Minute, false); err != nil {
		t.Fatal(err)
	}
	if got := b.backends[0].maint.state; got != maintDraining {
		t.Fatalf("state %v, want draining", got)
	}
	// The last in-flight request finishing flips the state to drained and
	// wakes waiters.
	wake := b.maintWake
	hold.Release(true)
	b.mu.Lock()
	state := b.backends[0].maint.state
	wakeClosed := wakeClosedChan(wake)
	b.mu.Unlock()
	if state != maintDrained || !wakeClosed {
		t.Fatalf("state %v wakeClosed %v, want drained and woken", state, wakeClosed)
	}
	// Take again by the same holder extends (expiry moves out); another
	// holder conflicts.
	first := b.MaintenanceList()[0]
	if _, err := b.TakeMaintenance("a", "agent", "still going", time.Hour, false); err != nil {
		t.Fatal(err)
	}
	ext := b.MaintenanceList()[0]
	if !ext.TakenAt.Equal(first.TakenAt) || !ext.Expires.After(first.Expires) {
		t.Fatalf("extend: taken %v expires %v, want original taken, later expiry", ext.TakenAt, ext.Expires)
	}
	if _, err := b.TakeMaintenance("a", "other", "conflict", time.Hour, false); err == nil {
		t.Fatal("another holder took an active lease")
	}
	// Release enforces the holder match, then the state is returning.
	if _, err := b.ReleaseMaintenance("a", "wrong"); err == nil {
		t.Fatal("wrong holder released the lease")
	}
	li, err := b.ReleaseMaintenance("a", "agent")
	if err != nil {
		t.Fatal(err)
	}
	if li.State != StateReturning {
		t.Fatalf("release state %q, want returning", li.State)
	}
	// It stays out until Rise health checks that started after the release
	// pass.
	b.mu.Lock()
	routable := b.backends[0].routable()
	b.mu.Unlock()
	if routable {
		t.Fatal("returning backend is routable")
	}
	b.mu.Lock()
	start := b.now().Add(time.Second)
	b.maintHealthLocked(b.backends[0], start, true)
	b.maintHealthLocked(b.backends[0], start.Add(time.Second), true)
	gone := b.backends[0].maint == nil
	b.mu.Unlock()
	if !gone {
		t.Fatal("healthy returning backend not returned to the pool")
	}
	l := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	if l.Backend != "a" {
		t.Fatalf("routed to %s, want a after return", l.Backend)
	}
	l.Release(false)
}

func wakeClosedChan(ch chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

func TestMaintTakeRefusals(t *testing.T) {
	b, _ := newMaintBalancer(t, "")
	markDown := func() func() {
		b.mu.Lock()
		b.backends[1].hyst.Healthy = false
		b.mu.Unlock()
		return func() {
			b.mu.Lock()
			b.backends[1].hyst.Healthy = true
			b.mu.Unlock()
		}
	}
	tests := []struct {
		name     string
		call     func() error
		status   int
		contains string
	}{
		{
			name:     "unknown backend",
			call:     func() error { _, err := b.TakeMaintenance("zz", "h", "r", time.Hour, false); return err },
			status:   http.StatusNotFound,
			contains: "unknown backend",
		},
		{
			name:     "no holder",
			call:     func() error { _, err := b.TakeMaintenance("a", "", "r", time.Hour, false); return err },
			status:   http.StatusBadRequest,
			contains: "holder",
		},
		{
			name:     "no reason",
			call:     func() error { _, err := b.TakeMaintenance("a", "h", "", time.Hour, false); return err },
			status:   http.StatusBadRequest,
			contains: "reason",
		},
		{
			name:     "no ttl",
			call:     func() error { _, err := b.TakeMaintenance("a", "h", "r", 0, false); return err },
			status:   http.StatusBadRequest,
			contains: "ttl",
		},
		{
			name: "capacity: no other healthy backend",
			call: func() error {
				restore := markDown()
				defer restore()
				_, err := b.TakeMaintenance("a", "h", "r", time.Hour, false)
				return err
			},
			status:   http.StatusConflict,
			contains: "no other healthy backend",
		},
		{
			name: "force passes the capacity check",
			call: func() error {
				restore := markDown()
				defer restore()
				_, err := b.TakeMaintenance("a", "h", "r", time.Hour, true)
				return err
			},
			status: 0,
		},
	}
	var leaseErr *LeaseError
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Reset any lease the previous case left on a.
			b.mu.Lock()
			b.backends[0].maint = nil
			b.mu.Unlock()
			err := tt.call()
			if tt.status == 0 {
				if err != nil {
					t.Fatalf("forced take failed: %v", err)
				}
				return
			}
			if !errors.As(err, &leaseErr) {
				t.Fatalf("got %v, want a LeaseError", err)
			}
			if leaseErr.Status != tt.status || !strings.Contains(leaseErr.Reason, tt.contains) {
				t.Fatalf("status %d reason %q, want %d containing %q", leaseErr.Status, leaseErr.Reason, tt.status, tt.contains)
			}
		})
	}
	// Releasing a backend without a lease is a plain 404.
	if _, err := b.ReleaseMaintenance("b", ""); !errors.As(err, &leaseErr) || leaseErr.Status != http.StatusNotFound {
		t.Fatalf("release without lease: %v", err)
	}
}

// The ttl is capped by maintenance.max_ttl.
func TestMaintTTLCapped(t *testing.T) {
	b, _ := newMaintBalancer(t, "")
	if _, err := b.TakeMaintenance("a", "h", "r", 48*time.Hour, true); err != nil {
		t.Fatal(err)
	}
	got := b.MaintenanceList()[0]
	if got.Expires.Sub(got.TakenAt) != time.Hour {
		t.Fatalf("ttl %v, want capped to 1h", got.Expires.Sub(got.TakenAt))
	}
}

// An expired lease ends on its own: the backend waits for health (returning),
// even though it was never released.
func TestMaintExpiry(t *testing.T) {
	b, now := newMaintBalancer(t, "")
	if _, err := b.TakeMaintenance("a", "h", "r", 30*time.Second, true); err != nil {
		t.Fatal(err)
	}
	if got := len(b.MaintenanceList()); got != 1 {
		t.Fatalf("leases %d, want 1", got)
	}
	*now = now.Add(31 * time.Second)
	b.mu.Lock()
	b.maintSweepLocked(*now)
	b.mu.Unlock()
	list := b.MaintenanceList()
	if len(list) != 1 || list[0].State != StateReturning {
		t.Fatalf("after expiry %+v, want one returning lease", list)
	}
	// Rise passing checks that started after the expiry return it to the pool.
	b.mu.Lock()
	start := *now
	b.maintHealthLocked(b.backends[0], start.Add(time.Second), true)
	b.maintHealthLocked(b.backends[0], start.Add(2*time.Second), true)
	b.mu.Unlock()
	if got := len(b.MaintenanceList()); got != 0 {
		t.Fatalf("leases after health %d, want 0", got)
	}
	// A record already in returning is not re-ended by the sweep.
	b.mu.Lock()
	b.backends[0].maint = &maintRecord{holder: "h", state: maintReturning, expires: now.Add(-time.Hour)}
	b.maintSweepLocked(*now)
	b.mu.Unlock()
	if list := b.MaintenanceList(); len(list) != 1 {
		t.Fatalf("returning record was re-ended: %+v", list)
	}
}

func TestMaintWait(t *testing.T) {
	b, _ := newMaintBalancer(t, "")
	// No lease: not an error, but not drained either.
	if st, drained, err := b.WaitMaintenance(context.Background(), "a", time.Second); err != nil || drained || st != "" {
		t.Fatalf("wait without a lease: %q %v %v, want immediate not-drained", st, drained, err)
	}
	hold := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	if _, err := b.TakeMaintenance("a", "h", "r", time.Hour, true); err != nil {
		t.Fatal(err)
	}
	// Wait times out while requests are in flight.
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st, drained, err := b.WaitMaintenance(ctx, "a", 50*time.Millisecond)
	if err != nil || drained || st != StateDraining {
		t.Fatalf("wait: state %q drained %v err %v, want draining/not drained", st, drained, err)
	}
	// It returns as soon as the last request finished.
	done := make(chan struct{})
	go func() {
		defer close(done)
		st, drained, err := b.WaitMaintenance(ctx, "a", 5*time.Second)
		if err != nil || !drained || st != StateDrained {
			t.Errorf("wait: state %q drained %v err %v, want drained", st, drained, err)
		}
	}()
	time.Sleep(20 * time.Millisecond)
	hold.Release(true)
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("wait never returned after drain")
	}
	// A returning backend (released) ends the wait but is not drained.
	if _, err := b.ReleaseMaintenance("a", "h"); err != nil {
		t.Fatal(err)
	}
	if st, drained, err := b.WaitMaintenance(ctx, "a", time.Second); err != nil || drained || st != StateReturning {
		t.Fatalf("wait returning: state %q drained %v err %v", st, drained, err)
	}
	// Unknown backend is an error.
	if _, _, err := b.WaitMaintenance(ctx, "zz", time.Second); err == nil {
		t.Fatal("wait on unknown backend")
	}
}

func TestMaintPersistence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "leases.json")
	cfg := maintConfig(t, path)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	b := New(cfg, log, metrics.New())
	now := time.Now()
	b.now = func() time.Time { return now }
	if _, err := b.TakeMaintenance("a", "agent", "upgrade", time.Hour, true); err != nil {
		t.Fatal(err)
	}
	// The file exists and holds the lease.
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Leases []LeaseInfo `json:"leases"`
	}
	if err := json.Unmarshal(raw, &d); err != nil {
		t.Fatal(err)
	}
	if len(d.Leases) != 1 || d.Leases[0].Backend != "a" || d.Leases[0].Holder != "agent" {
		t.Fatalf("file leases %+v", d.Leases)
	}

	// A fresh router restores it: the backend stays out (drained), requests
	// go to b.
	b2 := New(cfg, log, metrics.New())
	b2.now = func() time.Time { return now }
	list := b2.MaintenanceList()
	if len(list) != 1 || list[0].State != StateDrained {
		t.Fatalf("restored %+v, want a drained lease", list)
	}
	l, _, err := b2.Acquire(context.Background(), Ask{PromptTokens: 10, NeedTokens: 10, ConversationKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	if l.Backend != "b" {
		t.Fatalf("routed to %s, want b while the restored lease holds", l.Backend)
	}
	l.Release(false)

	// Release leaves the record in returning; the file matches.
	if _, err := b2.ReleaseMaintenance("a", "agent"); err != nil {
		t.Fatal(err)
	}
	raw, err = os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"state":"returning"`) {
		t.Fatalf("released lease not returning in file: %s", raw)
	}
	// Rise passing checks after the release: the record is dropped and the
	// file updated.
	b2.mu.Lock()
	start := b2.now().Add(time.Second)
	b2.maintHealthLocked(b2.backends[0], start, true)
	b2.maintHealthLocked(b2.backends[0], start.Add(time.Second), true)
	b2.mu.Unlock()
	raw, err = os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "agent") {
		t.Fatalf("returned lease still in file: %s", raw)
	}
}

// A broken or wrong-version lease file is moved aside (kept for inspection)
// and the router starts without leases.
func TestMaintBrokenFileMovedAside(t *testing.T) {
	dir := t.TempDir()
	logbuf := &strings.Builder{}
	start := func(path, content string) *Balancer {
		t.Helper()
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		b := New(maintConfig(t, path), slog.New(slog.NewTextHandler(logbuf, nil)), metrics.New())
		b.now = func() time.Time { return time.Now() }
		return b
	}
	// Unreadable json.
	path := filepath.Join(dir, "leases.json")
	if b := start(path, "{not json"); len(b.MaintenanceList()) != 0 {
		t.Fatalf("leases %d, want 0", len(b.MaintenanceList()))
	}
	moved, err := filepath.Glob(path + ".corrupt-*")
	if err != nil || len(moved) != 1 {
		t.Fatalf("broken file not moved aside: %v %v", moved, err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("broken file still at its original path")
	}
	if !strings.Contains(logbuf.String(), "moved aside") {
		t.Fatalf("log: %s", logbuf.String())
	}
	// Wrong version.
	logbuf.Reset()
	path2 := filepath.Join(dir, "leases2.json")
	if b := start(path2, `{"version":99,"leases":[]}`); len(b.MaintenanceList()) != 0 {
		t.Fatalf("leases %d, want 0", len(b.MaintenanceList()))
	}
	moved2, err := filepath.Glob(path2 + ".corrupt-*")
	if err != nil || len(moved2) != 1 {
		t.Fatalf("wrong-version file not moved aside: %v %v", moved2, err)
	}
	if !strings.Contains(logbuf.String(), "version 99") {
		t.Fatalf("log: %s", logbuf.String())
	}
}

// A failed save rolls the take back: the lease is not granted, and the
// startup log points at the unwritable path.
func TestMaintPersistFailureRollsBack(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "leases.json")
	if err := os.Chmod(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
	logbuf := &strings.Builder{}
	b := New(maintConfig(t, path), slog.New(slog.NewTextHandler(logbuf, nil)), metrics.New())
	b.now = func() time.Time { return time.Now() }
	if !strings.Contains(logbuf.String(), "not writable") {
		t.Fatalf("startup did not flag the unwritable path: %s", logbuf.String())
	}
	var le *LeaseError
	_, err := b.TakeMaintenance("a", "h", "r", time.Hour, true)
	if !errors.As(err, &le) || le.Status != http.StatusInternalServerError || !strings.Contains(le.Reason, "persisting") {
		t.Fatalf("take on unwritable path: %v", err)
	}
	if got := len(b.MaintenanceList()); got != 0 {
		t.Fatalf("leases %d after a rolled-back take, want none", got)
	}
	// Releasing a lease that cannot be persisted fails and keeps the lease.
	if err := os.Chmod(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := b.TakeMaintenance("a", "h", "r", time.Hour, true); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	_, err = b.ReleaseMaintenance("a", "h")
	if !errors.As(err, &le) || le.Status != http.StatusInternalServerError {
		t.Fatalf("release on unwritable path: %v", err)
	}
	if got := len(b.MaintenanceList()); got != 1 {
		t.Fatalf("release rolled back but the lease is gone: %d", got)
	}
}

// Slot-less passthrough requests hold the drain: the lease stays draining
// until they finish, too.
func TestMaintPassthroughHoldsDrain(t *testing.T) {
	b, _ := newMaintBalancer(t, "")
	pass := acquire(t, b, Ask{Passthrough: true})
	if pass.tracked {
		t.Fatal("passthrough lease must be untracked")
	}
	li, err := b.TakeMaintenance("a", "h", "r", time.Hour, false)
	if err != nil {
		t.Fatal(err)
	}
	if li.State != StateDraining {
		t.Fatalf("state %q, want draining while the passthrough runs", li.State)
	}
	if st, drained, err := b.WaitMaintenance(context.Background(), "a", 50*time.Millisecond); err != nil || drained || st != StateDraining {
		t.Fatalf("wait: %q %v %v, want draining/not drained", st, drained, err)
	}
	pass.Release(false)
	list := b.MaintenanceList()
	if len(list) != 1 || list[0].State != StateDrained {
		t.Fatalf("after the passthrough finished: %+v, want drained", list)
	}
}

// The return needs Rise passing checks that started after the lease ended:
// stale passes do not count and a failure resets the count.
func TestMaintReturnNeedsChecksAfterReturning(t *testing.T) {
	b, now := newMaintBalancer(t, "")
	be := b.backends[0]
	if _, err := b.TakeMaintenance("a", "h", "r", 30*time.Second, true); err != nil {
		t.Fatal(err)
	}
	*now = now.Add(31 * time.Second)
	b.mu.Lock()
	b.maintSweepLocked(*now) // returnSince is now
	start := *now
	// A pass from before the lease ended is stale.
	b.maintHealthLocked(be, start.Add(-time.Second), true)
	if be.maint == nil || be.maint.okRun != 0 {
		t.Fatal("a check started before the lease ended counted")
	}
	// One that started exactly at the transition is not after it.
	b.maintHealthLocked(be, start, true)
	if be.maint == nil || be.maint.okRun != 0 {
		t.Fatal("a check started at the transition counted")
	}
	// A failure resets the count.
	b.maintHealthLocked(be, start.Add(time.Second), true)
	b.maintHealthLocked(be, start.Add(2*time.Second), false)
	b.maintHealthLocked(be, start.Add(3*time.Second), true)
	if be.maint == nil || be.maint.okRun != 1 {
		t.Fatal("a failing check did not reset the count")
	}
	// Rise (=2 here) consecutive passes after the lease ended return it.
	b.maintHealthLocked(be, start.Add(4*time.Second), true)
	gone := be.maint == nil
	b.mu.Unlock()
	if !gone {
		t.Fatal("Rise consecutive passing checks did not return the backend")
	}
}

// An explicit min_free_slots of 0 keeps only the "another healthy backend"
// part of the check: an other with just its reserve free is enough.
func TestMaintMinFreeSlotsZero(t *testing.T) {
	b := New(testConfig(t, `
maintenance: {min_free_slots: 0}
backends:
  - {name: a, url: 'http://backend-a.example:8080', reserve_slots: 1, health: {rise: 2}, capacity: {fallback_slots: 2, fallback_slot_ctx: 1000}}
  - {name: b, url: 'http://backend-b.example:8080', reserve_slots: 1, health: {rise: 2}, capacity: {fallback_slots: 2, fallback_slot_ctx: 1000}}
`), slog.New(slog.NewTextHandler(io.Discard, nil)), metrics.New())
	now := time.Now()
	b.now = func() time.Time { return now }
	// Fill a, then b's last usable slot: b has 0 free non-reserved slots.
	holdA := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	holdB := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	if holdB.Backend != "b" {
		t.Fatalf("hold on %s, want b", holdB.Backend)
	}
	li, err := b.TakeMaintenance("a", "h", "r", time.Hour, false)
	if err != nil {
		t.Fatalf("min_free_slots 0 refused: %v", err)
	}
	if li.State != StateDraining {
		t.Fatalf("state %q, want draining", li.State)
	}
	holdA.Release(false)
	holdB.Release(false)
}

// An extension by the same holder skips the capacity check; another holder is
// still refused, and the held-by conflict wins over the capacity reason.
func TestMaintExtendSkipsCapacity(t *testing.T) {
	b, _ := newMaintBalancer(t, "")
	b.mu.Lock()
	b.backends[1].hyst.Healthy = false
	b.mu.Unlock()
	defer func() {
		b.mu.Lock()
		b.backends[1].hyst.Healthy = true
		b.mu.Unlock()
	}()
	if _, err := b.TakeMaintenance("a", "h", "r", 30*time.Minute, true); err != nil {
		t.Fatal(err)
	}
	// The capacity check would refuse a fresh take (b is down); an extension
	// must not.
	if _, err := b.TakeMaintenance("a", "h", "longer", time.Hour, false); err != nil {
		t.Fatalf("extend skipped the capacity check and failed: %v", err)
	}
	var le *LeaseError
	if _, err := b.TakeMaintenance("a", "other", "r", time.Hour, false); !errors.As(err, &le) || le.Status != http.StatusConflict || !strings.Contains(le.Reason, "already leased by") {
		t.Fatalf("other holder: %v", err)
	}
}

// A persisted lease that already expired while the router was down comes back
// as returning, not drained.
func TestMaintPersistenceExpired(t *testing.T) {
	path := filepath.Join(t.TempDir(), "leases.json")
	now := time.Now()
	d := maintDisk{Version: maintDiskVersion, Leases: []LeaseInfo{{
		Backend: "a", Holder: "h", Reason: "r", State: StateDrained,
		TakenAt: now.Add(-2 * time.Hour), Expires: now.Add(-time.Hour),
	}}}
	raw, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	b := New(maintConfig(t, path), slog.New(slog.NewTextHandler(io.Discard, nil)), metrics.New())
	b.now = func() time.Time { return now }
	list := b.MaintenanceList()
	if len(list) != 1 || list[0].State != StateReturning {
		t.Fatalf("restored %+v, want returning", list)
	}
}

// /status reports what runs on a leased-out backend: the request still in
// flight counts as busy, with and without a slots snapshot showing it; no
// slot is free for the router; and the lease is shown, while the backend
// itself stays healthy.
func TestMaintStatusShowsBusyOfLeasedOut(t *testing.T) {
	for _, withSnapshot := range []bool{false, true} {
		t.Run(fmt.Sprintf("snapshot %v", withSnapshot), func(t *testing.T) {
			b, now := newMaintBalancer(t, "")
			hold := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10}) // in flight on a
			if withSnapshot {
				*now = now.Add(time.Second) // /slots answered after the request started, and shows it
				s := &snapshot{sentAt: *now, gotAt: *now, slots: []slotInfo{{ID: 0, NCtx: 1000, IsProcessing: true}, {ID: 1, NCtx: 1000}}}
				b.mu.Lock()
				b.backends[0].observe(s)
				b.mu.Unlock()
			}
			if _, err := b.TakeMaintenance("a", "agent", "upgrade", time.Hour, false); err != nil {
				t.Fatal(err)
			}
			for _, bs := range b.Status().Backends {
				if bs.Name != "a" {
					continue
				}
				if bs.BusySlots != 1 || len(bs.FreeForRouter) != 0 || bs.Lease == nil || !bs.Healthy {
					t.Fatalf("leased-out a: busy %d, free %v, lease %v, healthy %v; want 1, none, a lease, healthy", bs.BusySlots, bs.FreeForRouter, bs.Lease, bs.Healthy)
				}
				hold.Release(false)
				return
			}
			t.Fatal("backend a missing from /status")
		})
	}
}
