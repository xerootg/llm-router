// SPDX-License-Identifier: AGPL-3.0-only

package proxy_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/xerootg/llm-router/internal/balancer"
	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/fwesignals"
	"github.com/xerootg/llm-router/internal/metrics"
	"github.com/xerootg/llm-router/internal/proxy"
)

// postBody sends a raw chat request body and returns the response.
func postBody(t *testing.T, url, key, body string) *http.Response {
	t.Helper()
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// backendOf reads the routing decision off the response headers.
func backendOf(t *testing.T, resp *http.Response) string {
	t.Helper()
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.Header.Get("X-LLM-Router-Backend") + "/" + resp.Header.Get("X-LLM-Router-Reason")
}

// The full fwe path: the proxy hashes the request body into a chain, the
// balancer matches it against the signals body an fwe backend publishes, and
// the request lands on that backend despite being the second preference. A
// request without a chain, one whose chain matches nothing, and a backend
// whose signals endpoint stopped answering all fall back to the preference
// order.
func TestFweSignalsEndToEnd(t *testing.T) {
	plain := newFake(t, "plain", 100000, 100000)
	fweb := newFake(t, "fwe", 100000, 100000)

	const user = "Name the moons of Mars."
	chatBody := fmt.Sprintf(`{"model":"m","stream":false,"max_tokens":16,"messages":[{"role":"user","content":%q}]}`, user)
	chain := fwesignals.Chain([]byte(chatBody), "")
	if len(chain) != 1 {
		t.Fatalf("chain = %v", chain)
	}
	hashes, _ := json.Marshal(chain)
	signals := fmt.Sprintf(`{"schema_version":3,"draining":false,"queue_depth":0,"rates":{"prefill_tok_s":900,"decode_tok_s":[30]},`+
		`"slots":[{"id":0,"state":"idle","n_ctx":100000,"cached_tokens":140,"reuse":"full_resident_prefix","prefix":{"hashes":%s,"tokens":[140]}}]}`, hashes)
	fweb.signalsBody.Store([]byte(signals))

	var b strings.Builder
	fmt.Fprintf(&b, "poll_api_key_env: POLL\nqueue: {max_size: 8, timeout: 3s}\n"+
		// Affinity off: the decision must come from the signals alone, not
		// from which backend served the conversation before.
		"affinity: {enabled: false}\n"+
		"placement:\n  scorers: {prefix_cache: 10, queue: 1}\nclients:\n  - {name: user, key_sha256: %s}\nbackends:\n",
		config.HashKey(userKey))
	for i, f := range []*fakeLlama{plain, fweb} {
		flag := ""
		if i == 1 {
			flag = "\n    signals: fwe"
		}
		fmt.Fprintf(&b, `  - name: b%d
    url: %s%s
    reserve_slots: 1
    health: {interval: 20ms, timeout: 200ms, fall: 2, rise: 2}
    capacity: {poll_interval: 20ms, poll_timeout: 200ms, fallback_slots: 2, fallback_slot_ctx: 100000}
`, i, f.srv.URL, flag)
	}
	cfg, err := config.Parse([]byte(b.String()), func(k string) string {
		if k == "POLL" {
			return pollKey
		}
		return ""
	}, os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	clients, err := cfg.ClientKeys(os.Getenv, os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.NewJSONHandler(io.Discard, nil))
	reg := metrics.New()
	bal := balancer.New(cfg, log, reg)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { bal.Run(ctx); close(done) }()
	t.Cleanup(func() { cancel(); <-done })
	srv := httptest.NewServer(proxy.New(cfg, bal, clients, log, reg))
	t.Cleanup(srv.Close)

	// Both /slots polled and the fwe signals body stored.
	eventually(t, func() bool {
		for _, be := range bal.Status().Backends {
			if be.CapacityMode != "slots" {
				return false
			}
		}
		return bal.Status().Backends[1].SignalsAgeMS != 0
	})

	// The chain the fwe slot holds: the request goes to the second preference.
	if got := backendOf(t, chat(context.Background(), t, srv.URL, userKey, false, user)); got != "b1/scored" {
		t.Errorf("request with a matching chain went to %s, want b1", got)
	}
	// No chain (preserve_thinking false): no fwe credit, first preference.
	noChain := fmt.Sprintf(`{"model":"m","stream":false,"max_tokens":16,"messages":[{"role":"user","content":%q}],"chat_template_kwargs":{"preserve_thinking":false}}`, user)
	if got := backendOf(t, postBody(t, srv.URL, userKey, noChain)); got != "b0/scored" {
		t.Errorf("request without a chain went to %s, want b0", got)
	}
	// A chain the slot does not hold: first preference.
	if got := backendOf(t, chat(context.Background(), t, srv.URL, userKey, false, "Different question entirely")); got != "b0/scored" {
		t.Errorf("request with an unmatched chain went to %s, want b0", got)
	}

	// The signals endpoint failing drops the backend's body: the same
	// conversation falls back to the first preference. The rig leaves the
	// latency scorer out because a backend with no rates at all scores as
	// instant (the optimistic unknown-rates rule in pick.go), which would
	// mask the loss of credit; with prefix_cache and queue only, both
	// backends tie once the body is gone and the stable order picks b0.
	fweb.signalsFail.Store(true)
	eventually(t, func() bool {
		return bal.Status().Backends[1].SignalsAgeMS == 0
	})
	if got := backendOf(t, chat(context.Background(), t, srv.URL, userKey, false, user)); got != "b0/scored" {
		t.Errorf("request after the signals poll failed went to %s, want b0", got)
	}
}
