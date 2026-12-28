// SPDX-License-Identifier: AGPL-3.0-only

package config

import (
	"os"
	"strings"
	"testing"
	"time"
)

func env(m map[string]string) func(string) string { return func(k string) string { return m[k] } }

func TestParseDefaultsAndKeys(t *testing.T) {
	c, err := Parse([]byte(`
poll_api_key_env: POLL
clients:
  - {name: vip, key_env: VIP_KEY, priority: true}
  - {name: hashed, key_sha256: `+HashKey("h")+`}
backends:
  - name: a
    url: http://backend-a.example:8080/
  - name: b
    url: http://backend-b.example:8080/prefix
    api_key_env: B_KEY
    health: {rise: 2}
`), env(map[string]string{"POLL": "pk", "VIP_KEY": "v", "B_KEY": "bk"}), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	a, b := c.Backends[0], c.Backends[1]
	if a.Health.Fall != 3 || a.Health.Rise != 12 || a.Health.Interval.D() != 10*time.Second || a.Health.Timeout.D() != 15*time.Second {
		t.Fatalf("health defaults: %+v", a.Health)
	}
	if b.Health.Rise != 2 || a.APIKey != "pk" || b.APIKey != "bk" {
		t.Fatalf("overrides: rise %d keys %q %q", b.Health.Rise, a.APIKey, b.APIKey)
	}
	if a.ParsedURL.Path != "" || b.ParsedURL.Path != "/prefix" {
		t.Fatalf("paths %q %q", a.ParsedURL.Path, b.ParsedURL.Path)
	}
	keys, err := c.ClientKeys(env(map[string]string{"VIP_KEY": "v"}), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if !keys[HashKey("v")].Priority || keys[HashKey("h")].Name != "hashed" {
		t.Fatalf("keys: %+v", keys)
	}
	if !c.IsSlotPath("/v1/chat/completions") || c.IsSlotPath("/v1/models") {
		t.Fatal("slot paths")
	}
}

func TestParseErrors(t *testing.T) {
	tests := map[string]string{
		"no backends":              `listen: ":1"`,
		"unknown field":            "backends: [{name: a, url: 'http://x.example', bogus: 1}]",
		"bad url":                  "backends: [{name: a, url: 'ftp://x.example'}]",
		"duplicate":                "backends: [{name: a, url: 'http://x.example'}, {name: a, url: 'http://y.example'}]",
		"bad duration":             "backends: [{name: a, url: 'http://x.example', health: {interval: soon}}]",
		"two key kinds":            "clients: [{name: c, key_env: A, key_sha256: B}]\nbackends: [{name: a, url: 'http://x.example'}]",
		"empty key env":            "clients: [{name: c, key_env: MISSING}]\nbackends: [{name: a, url: 'http://x.example'}]",
		"empty poll key env":       "poll_api_key_env: MISSING\nbackends: [{name: a, url: 'http://x.example'}]",
		"negative poll interval":   "backends: [{name: a, url: 'http://x.example', capacity: {poll_interval: -1s}}]",
		"negative health interval": "backends: [{name: a, url: 'http://x.example', health: {interval: -10s}}]",
		"negative queue size":      "queue: {max_size: -1}\nbackends: [{name: a, url: 'http://x.example'}]",
	}
	for name, y := range tests {
		t.Run(name, func(t *testing.T) {
			if _, err := Parse([]byte(y), env(nil), os.ReadFile); err == nil {
				t.Fatal("expected an error")
			}
		})
	}
}

func TestQueueSize(t *testing.T) {
	for y, want := range map[string]int{
		"":                        256,
		"queue: {max_size: 0}\n":  0,
		"queue: {max_size: 12}\n": 12,
	} {
		c, err := Parse([]byte(y+"backends: [{name: a, url: 'http://x.example'}]"), env(nil), os.ReadFile)
		if err != nil {
			t.Fatal(err)
		}
		if got := c.Queue.Size(); got != want {
			t.Errorf("%q: queue size %d, want %d", y, got, want)
		}
	}
}

func TestExampleConfigParses(t *testing.T) {
	raw, err := os.ReadFile("../../examples/config.yaml")
	if err != nil {
		t.Fatal(err)
	}
	c, err := Parse(raw, func(k string) string {
		if strings.HasSuffix(k, "KEY") {
			return "example"
		}
		return ""
	}, os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Backends) < 2 {
		t.Fatal("example should show several backends")
	}
}

func TestMaxBusySlotsConfig(t *testing.T) {
	c, err := Parse([]byte(`backends:
  - {name: a, url: 'http://x.example', max_busy_slots: 2}
  - {name: b, url: 'http://y.example'}
`), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Backends[0].MaxBusySlots != 2 || c.Backends[1].MaxBusySlots != 0 {
		t.Fatalf("max_busy_slots: %d %d, want 2 0", c.Backends[0].MaxBusySlots, c.Backends[1].MaxBusySlots)
	}
	if _, err := Parse([]byte("backends: [{name: a, url: 'http://x.example', max_busy_slots: -1}]"), env(nil), os.ReadFile); err == nil {
		t.Fatal("a negative max_busy_slots was accepted")
	}
}

func TestLongPromptConfig(t *testing.T) {
	c, err := Parse([]byte(`backends:
  - {name: a, url: 'http://x.example', fast_prefill: true}
  - {name: b, url: 'http://y.example'}
`), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.LongPrompt.Tokens != 16000 {
		t.Fatalf("default tokens %d, want 16000", c.LongPrompt.Tokens)
	}
	if !c.Backends[0].FastPrefill || c.Backends[1].FastPrefill {
		t.Fatalf("fast_prefill flags: %v %v", c.Backends[0].FastPrefill, c.Backends[1].FastPrefill)
	}
	c, err = Parse([]byte("long_prompt: {tokens: 4096}\nbackends: [{name: a, url: 'http://x.example'}]"), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.LongPrompt.Tokens != 4096 {
		t.Fatalf("tokens %d, want 4096", c.LongPrompt.Tokens)
	}
	if _, err := Parse([]byte("long_prompt: {tokens: -1}\nbackends: [{name: a, url: 'http://x.example'}]"), env(nil), os.ReadFile); err == nil {
		t.Fatal("negative tokens must fail")
	}
}

func TestMaintenanceAndAdminKey(t *testing.T) {
	c, err := Parse([]byte(`
admin_key_env: ADMIN_KEY
maintenance: {path: /var/lib/llm-router/leases.json, max_ttl: 2h}
backends: [{name: a, url: 'http://x.example'}]
`), env(map[string]string{"ADMIN_KEY": "sekrit"}), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.AdminKeyHash != HashKey("sekrit") {
		t.Fatalf("admin key hash %q", c.AdminKeyHash)
	}
	if c.Maintenance.MaxTTL.D() != 2*time.Hour || c.Maintenance.FreeSlots() != 1 || c.Maintenance.Path != "/var/lib/llm-router/leases.json" {
		t.Fatalf("maintenance defaults: %+v", c.Maintenance)
	}
	// With no key configured there is no hash: the lease API fails closed.
	c, err = Parse([]byte(`backends: [{name: a, url: 'http://x.example'}]`), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.AdminKeyHash != "" || c.Maintenance.MaxTTL.D() != 4*time.Hour || c.Maintenance.FreeSlots() != 1 {
		t.Fatalf("no key: hash %q ttl %v min %d", c.AdminKeyHash, c.Maintenance.MaxTTL.D(), c.Maintenance.FreeSlots())
	}
	// An explicit 0 keeps the "another healthy backend" check but drops the
	// slot minimum.
	c, err = Parse([]byte("maintenance: {min_free_slots: 0}\nbackends: [{name: a, url: 'http://x.example'}]"), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Maintenance.FreeSlots() != 0 {
		t.Fatalf("explicit min_free_slots 0: %d", c.Maintenance.FreeSlots())
	}
	if _, err := Parse([]byte("admin_key_env: MISSING\nbackends: [{name: a, url: 'http://x.example'}]"), env(nil), os.ReadFile); err == nil {
		t.Fatal("empty admin key env must fail")
	}
	if _, err := Parse([]byte("maintenance: {min_free_slots: -1}\nbackends: [{name: a, url: 'http://x.example'}]"), env(nil), os.ReadFile); err == nil {
		t.Fatal("negative min_free_slots must fail")
	}
}

func TestPlacementConfig(t *testing.T) {
	backends := "backends: [{name: a, url: 'http://x.example'}]"
	c, err := Parse([]byte("placement: {scorers: {queue: 1, latency: 2}}\n"+backends), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Placement.Scorers["queue"] != 1 || c.Placement.Scorers["latency"] != 2 || len(c.Placement.Scorers) != 2 {
		t.Fatalf("scorers: %+v", c.Placement.Scorers)
	}
	if c.Placement.AffinityMargin != 0.05 {
		t.Fatalf("margin %v, want the 0.05 default", c.Placement.AffinityMargin)
	}

	// An explicit margin is kept.
	c, err = Parse([]byte("placement: {scorers: {queue: 1}, affinity_margin: 0.2}\n"+backends), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Placement.AffinityMargin != 0.2 {
		t.Fatalf("margin %v, want 0.2", c.Placement.AffinityMargin)
	}

	// No placement section: no scorers.
	c, err = Parse([]byte(backends), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Placement.Scorers != nil {
		t.Fatalf("scorers %+v without a placement section, want nil", c.Placement.Scorers)
	}

	// An empty placement section or empty scorers map: also no scorers.
	for _, y := range []string{"placement: {}\n" + backends, "placement: {scorers: {}}\n" + backends} {
		c, err = Parse([]byte(y), env(nil), os.ReadFile)
		if err != nil {
			t.Fatal(err)
		}
		if c.Placement.Scorers != nil {
			t.Fatalf("scorers %+v for %q, want nil", c.Placement.Scorers, y)
		}
	}
}

func TestPlacementConfigErrors(t *testing.T) {
	backends := "backends: [{name: a, url: 'http://x.example'}]"
	for _, y := range []string{
		"placement: {scorers: {speed: 1}}",  // unknown scorer
		"placement: {scorers: {queue: 0}}",  // zero weight
		"placement: {scorers: {queue: -1}}", // negative weight
		"placement: {scorers: {queue: 1}, affinity_margin: -0.1}",
		"placement: {scorers: {queue: 1}, affinity_margin: 1.5}",
	} {
		if _, err := Parse([]byte(y+"\n"+backends), env(nil), os.ReadFile); err == nil {
			t.Fatalf("%q parsed, want an error", y)
		}
	}
}

// The latency scorer already counts each backend's cached prefix as prefill
// time saved: a config that also weights prefix_cache counts the same cache
// twice and is refused, with an error that names both keys and says why.
func TestPlacementRefusesCacheCountedTwice(t *testing.T) {
	backends := "backends: [{name: a, url: 'http://x.example'}]"
	_, err := Parse([]byte("placement: {scorers: {prefix_cache: 10, queue: 1, latency: 1}}\n"+backends), env(nil), os.ReadFile)
	if err == nil {
		t.Fatal("prefix_cache and latency both weighted parsed, want an error")
	}
	for _, want := range []string{"prefix_cache", "latency", "twice"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
	// Either one alone is fine.
	for _, y := range []string{"placement: {scorers: {prefix_cache: 10, queue: 1}}", "placement: {scorers: {queue: 2, latency: 1}}"} {
		if _, err := Parse([]byte(y+"\n"+backends), env(nil), os.ReadFile); err != nil {
			t.Errorf("%q: %v", y, err)
		}
	}
}

// expected_output_tokens defaults to 512, keeps an explicit value, and
// refuses a negative one.
func TestPlacementExpectedOutputTokens(t *testing.T) {
	backends := "backends: [{name: a, url: 'http://x.example'}]"
	c, err := Parse([]byte("placement: {scorers: {queue: 2, latency: 1}}\n"+backends), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Placement.ExpectedOutputTokens != 512 {
		t.Errorf("default expected_output_tokens = %d, want 512", c.Placement.ExpectedOutputTokens)
	}
	c, err = Parse([]byte("placement: {scorers: {queue: 2, latency: 1}, expected_output_tokens: 2000}\n"+backends), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Placement.ExpectedOutputTokens != 2000 {
		t.Errorf("expected_output_tokens = %d, want 2000", c.Placement.ExpectedOutputTokens)
	}
	if _, err := Parse([]byte("placement: {scorers: {latency: 1}, expected_output_tokens: -1}\n"+backends), env(nil), os.ReadFile); err == nil {
		t.Error("a negative expected_output_tokens parsed, want an error")
	}
}

func TestBackendSeedRates(t *testing.T) {
	raw := `
placement: {scorers: {latency: 2, queue: 1}}
backends:
  - name: fast
    url: http://a.example
    seed_prefill_tok_per_s: 935
    seed_decode_tok_per_s: 62
  - name: slow
    url: http://b.example
`
	c, err := Parse([]byte(raw), env(nil), os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	if c.Backends[0].SeedPrefillTokS != 935 || c.Backends[0].SeedDecodeTokS != 62 {
		t.Fatalf("fast seed rates = (%v, %v), want (935, 62)", c.Backends[0].SeedPrefillTokS, c.Backends[0].SeedDecodeTokS)
	}
	if c.Backends[1].SeedPrefillTokS != 0 || c.Backends[1].SeedDecodeTokS != 0 {
		t.Fatalf("default seed rates = (%v, %v), want (0, 0)", c.Backends[1].SeedPrefillTokS, c.Backends[1].SeedDecodeTokS)
	}

	for _, bad := range []string{
		"backends: [{name: a, url: 'http://x.example', seed_prefill_tok_per_s: -1}]",
		"backends: [{name: a, url: 'http://x.example', seed_decode_tok_per_s: -0.1}]",
		"backends: [{name: a, url: 'http://x.example', seed_prefill_tok_per_s: .nan}]",
		"backends: [{name: a, url: 'http://x.example', seed_prefill_tok_per_s: .inf}]",
		"backends: [{name: a, url: 'http://x.example', seed_prefill_tok_per_s: -.inf}]",
		"backends: [{name: a, url: 'http://x.example', seed_decode_tok_per_s: .nan}]",
		"backends: [{name: a, url: 'http://x.example', seed_decode_tok_per_s: .inf}]",
		"backends: [{name: a, url: 'http://x.example', seed_decode_tok_per_s: -.inf}]",
	} {
		if _, err := Parse([]byte(bad), env(nil), os.ReadFile); err == nil {
			t.Errorf("%q parsed, want an error", bad)
		}
	}
}
