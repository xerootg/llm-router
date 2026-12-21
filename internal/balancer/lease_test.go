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
    capacity: {fallback_slots: 3, fallback_slot_ctx: 1000000}
  - name: b
    url: http://backend-b.example:8080
    reserve_slots: 1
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
	// It stays out until a health check passes.
	b.mu.Lock()
	routable := b.backends[0].routable()
	b.mu.Unlock()
	if routable {
		t.Fatal("returning backend is routable")
	}
	b.mu.Lock()
	b.backends[0].hyst.Healthy = true
	b.maintHealthLocked(b.backends[0])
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
	// Healthy again: back to the pool.
	b.mu.Lock()
	b.backends[0].hyst.Healthy = true
	b.maintHealthLocked(b.backends[0])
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
	if st, reached, err := b.WaitMaintenance(context.Background(), "a", time.Second); err != nil || !reached || st != "" {
		t.Fatalf("wait without a lease: %q %v %v, want immediate", st, reached, err)
	}
	hold := acquire(t, b, Ask{PromptTokens: 10, NeedTokens: 10})
	if _, err := b.TakeMaintenance("a", "h", "r", time.Hour, true); err != nil {
		t.Fatal(err)
	}
	// Wait times out while requests are in flight.
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st, reached, err := b.WaitMaintenance(ctx, "a", 50*time.Millisecond)
	if err != nil || reached || st != StateDraining {
		t.Fatalf("wait: state %q reached %v err %v, want draining/not reached", st, reached, err)
	}
	// It returns as soon as the last request finished.
	done := make(chan struct{})
	go func() {
		defer close(done)
		st, reached, err := b.WaitMaintenance(ctx, "a", 5*time.Second)
		if err != nil || !reached || st != StateDrained {
			t.Errorf("wait: state %q reached %v err %v, want drained", st, reached, err)
		}
	}()
	time.Sleep(20 * time.Millisecond)
	hold.Release(true)
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("wait never returned after drain")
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
	// Health passes: the record is dropped and the file updated.
	b2.mu.Lock()
	b2.backends[0].hyst.Healthy = true
	b2.maintHealthLocked(b2.backends[0])
	b2.mu.Unlock()
	raw, err = os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "agent") {
		t.Fatalf("returned lease still in file: %s", raw)
	}
}

// A broken lease file must not stop the router; leases just start empty.
func TestMaintPersistenceBrokenFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "leases.json")
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	b := New(maintConfig(t, path), slog.New(slog.NewTextHandler(io.Discard, nil)), metrics.New())
	if got := len(b.MaintenanceList()); got != 0 {
		t.Fatalf("leases %d, want 0", got)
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
