// SPDX-License-Identifier: AGPL-3.0-only

package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/xerootg/llm-router/internal/balancer"
)

// defaultAdminKeyEnv is the environment variable the lease CLI reads the
// admin bearer key from.
const defaultAdminKeyEnv = "LLM_ROUTER_ADMIN_KEY"

const leaseUsage = `usage: llm-router lease <verb> [flags]

Take a backend out of the pool for maintenance (drain, not kill): the router
sends it no new requests, in-flight ones finish, and it returns only after its
health check passes again (when the lease is released or expires).

Verbs:
  take    -addr URL -backend NAME -holder NAME -reason TEXT -ttl 30m [-force] [-wait 2m]
  release -addr URL -backend NAME [-holder NAME]
  list    -addr URL
  wait    -addr URL -backend NAME -timeout 2m

Common flags:
  -addr     admin base URL (the admin_listen address), required
  -key-env  environment variable with the admin bearer key
            (default ` + defaultAdminKeyEnv + `)
  -timeout  HTTP timeout (default 30s)

States: draining (requests still in flight), drained (safe to reconfigure the
backend), returning (lease ended, waiting for the health check to pass).

Example:
  llm-router lease take -addr http://127.0.0.1:9090 -backend backend-a \
    -holder upgrade-agent -reason "llama-server upgrade" -ttl 30m -wait 2m
`

// runLease is the `llm-router lease` subcommand: a small client for the admin
// lease API, so agents can drain a backend from a shell. It returns the
// process exit code.
func runLease(args []string, getenv func(string) string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		_, _ = fmt.Fprint(stderr, leaseUsage)
		return 2
	}
	switch args[0] {
	case "take":
		return leaseTake(args[1:], getenv, stdout, stderr)
	case "release":
		return leaseRelease(args[1:], getenv, stdout, stderr)
	case "list":
		return leaseList(args[1:], getenv, stdout, stderr)
	case "wait":
		return leaseWait(args[1:], getenv, stdout, stderr)
	case "help", "-h", "--help":
		_, _ = fmt.Fprint(stdout, leaseUsage)
		return 0
	default:
		_, _ = fmt.Fprintf(stderr, "lease: unknown verb %q\n\n%s", args[0], leaseUsage)
		return 2
	}
}

func newLeaseFlags(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	return fs
}

func leaseCommon(fs *flag.FlagSet) (addr, keyEnv *string, httpTimeout *time.Duration) {
	addr = fs.String("addr", "", "admin base URL, e.g. http://127.0.0.1:9090")
	keyEnv = fs.String("key-env", defaultAdminKeyEnv, "environment variable with the admin bearer key")
	httpTimeout = fs.Duration("timeout", 30*time.Second, "HTTP timeout")
	return addr, keyEnv, httpTimeout
}

func leaseFlagsError(stderr io.Writer, err error) int {
	_, _ = fmt.Fprintf(stderr, "lease: %v\n", err)
	return 2
}

func leaseFail(stderr io.Writer, err error) int {
	_, _ = fmt.Fprintf(stderr, "lease: %v\n", err)
	return 1
}

// leaseKey resolves the bearer key: an unset or empty variable means no key,
// which the server refuses with a plain message of its own.
func leaseKey(getenv func(string) string, envVar string) string {
	if envVar == "" {
		return ""
	}
	return getenv(envVar)
}

func leaseDo(getenv func(string) string, addr, keyEnv string, timeout time.Duration, method, path string, body any) ([]byte, error) {
	if addr == "" {
		return nil, fmt.Errorf("-addr is required (the admin_listen address)")
	}
	var rdr io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		rdr = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, strings.TrimRight(addr, "/")+path, rdr)
	if err != nil {
		return nil, err
	}
	if key := leaseKey(getenv, keyEnv); key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: timeout}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("%s", leaseErrorText(data, resp.StatusCode))
	}
	return data, nil
}

func leaseErrorText(data []byte, status int) string {
	var e struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(data, &e) == nil && e.Error != "" {
		return e.Error
	}
	return fmt.Sprintf("HTTP %d: %s", status, strings.TrimSpace(string(data)))
}

// leaseClientTimeout sizes the HTTP client timeout: a wait must be able to
// run to its own timeout on the server, so the client allows wait + 30s.
func leaseClientTimeout(httpTimeout time.Duration, wait string) time.Duration {
	if w, err := time.ParseDuration(wait); err == nil && w > 0 {
		httpTimeout = max(httpTimeout, w+30*time.Second)
	}
	return httpTimeout
}

func leaseTake(args []string, getenv func(string) string, stdout, stderr io.Writer) int {
	fs := newLeaseFlags("lease take")
	addr, keyEnv, httpTimeout := leaseCommon(fs)
	backend := fs.String("backend", "", "backend to lease out (its config name), required")
	holder := fs.String("holder", "", "who holds the lease (your name), required")
	reason := fs.String("reason", "", "why the backend is taken, required")
	ttl := fs.String("ttl", "", "how long, e.g. 30m (capped by maintenance.max_ttl), required")
	force := fs.Bool("force", false, "take it even when the capacity check refuses")
	wait := fs.String("wait", "", "also wait until drained, e.g. 2m")
	if err := fs.Parse(args); err != nil {
		return leaseFlagsError(stderr, err)
	}
	switch {
	case *backend == "":
		return leaseFlagsError(stderr, fmt.Errorf("-backend is required"))
	case *holder == "":
		return leaseFlagsError(stderr, fmt.Errorf("-holder is required (who is taking the lease)"))
	case *reason == "":
		return leaseFlagsError(stderr, fmt.Errorf("-reason is required"))
	}
	if d, err := time.ParseDuration(*ttl); err != nil || d <= 0 {
		return leaseFlagsError(stderr, fmt.Errorf(`-ttl is required as a Go duration, e.g. "30m"`))
	}
	body := map[string]any{
		"backend": *backend,
		"holder":  *holder,
		"reason":  *reason,
		"ttl":     *ttl,
		"force":   *force,
		"wait":    *wait,
	}
	data, err := leaseDo(getenv, *addr, *keyEnv, leaseClientTimeout(*httpTimeout, *wait), http.MethodPost, "/lease/take", body)
	if err != nil {
		return leaseFail(stderr, err)
	}
	var resp struct {
		Lease balancer.LeaseInfo `json:"lease"`
		Wait  *struct {
			State   string `json:"state"`
			Drained bool   `json:"drained"`
		} `json:"wait"`
	}
	if err := json.Unmarshal(data, &resp); err != nil {
		return leaseFail(stderr, err)
	}
	_, _ = fmt.Fprintf(stdout, "%s state=%s holder=%s expires=%s\n",
		resp.Lease.Backend, resp.Lease.State, resp.Lease.Holder, resp.Lease.Expires.Format(time.RFC3339))
	if resp.Wait != nil {
		if code := leaseWaitResult(*backend, resp.Wait.State, resp.Wait.Drained, stdout); code != 0 {
			return code
		}
	}
	return 0
}

// leaseWaitResult prints the outcome of a wait and returns the exit code:
// drained is 0, every other state (still draining on timeout, returning,
// no lease) is 1 with a plain message.
func leaseWaitResult(backend, state string, drained bool, stdout io.Writer) int {
	switch {
	case drained:
		_, _ = fmt.Fprintf(stdout, "%s drained\n", backend)
		return 0
	case state == balancer.StateReturning:
		_, _ = fmt.Fprintf(stdout, "%s is returning: the lease has ended and the router is waiting for a passing health check\n", backend)
		return 1
	case state == "":
		_, _ = fmt.Fprintf(stdout, "%s has no maintenance lease\n", backend)
		return 1
	default:
		_, _ = fmt.Fprintf(stdout, "%s still %s (timed out)\n", backend, state)
		return 1
	}
}

func leaseRelease(args []string, getenv func(string) string, stdout, stderr io.Writer) int {
	fs := newLeaseFlags("lease release")
	addr, keyEnv, httpTimeout := leaseCommon(fs)
	backend := fs.String("backend", "", "backend to release, required")
	holder := fs.String("holder", "", "release only if held by this holder")
	if err := fs.Parse(args); err != nil {
		return leaseFlagsError(stderr, err)
	}
	if *backend == "" {
		return leaseFlagsError(stderr, fmt.Errorf("-backend is required"))
	}
	body := map[string]any{"backend": *backend, "holder": *holder}
	data, err := leaseDo(getenv, *addr, *keyEnv, *httpTimeout, http.MethodPost, "/lease/release", body)
	if err != nil {
		return leaseFail(stderr, err)
	}
	var resp struct {
		Lease balancer.LeaseInfo `json:"lease"`
	}
	if err := json.Unmarshal(data, &resp); err != nil {
		return leaseFail(stderr, err)
	}
	_, _ = fmt.Fprintf(stdout, "%s state=%s (returns to the pool once its health check passes)\n",
		resp.Lease.Backend, resp.Lease.State)
	return 0
}

func leaseList(args []string, getenv func(string) string, stdout, stderr io.Writer) int {
	fs := newLeaseFlags("lease list")
	addr, keyEnv, httpTimeout := leaseCommon(fs)
	if err := fs.Parse(args); err != nil {
		return leaseFlagsError(stderr, err)
	}
	data, err := leaseDo(getenv, *addr, *keyEnv, *httpTimeout, http.MethodGet, "/lease/list", nil)
	if err != nil {
		return leaseFail(stderr, err)
	}
	var pretty bytes.Buffer
	if err := json.Indent(&pretty, data, "", "  "); err != nil {
		pretty.Write(data)
	}
	_, _ = fmt.Fprintln(stdout, pretty.String())
	return 0
}

func leaseWait(args []string, getenv func(string) string, stdout, stderr io.Writer) int {
	fs := newLeaseFlags("lease wait")
	addr := fs.String("addr", "", "admin base URL, e.g. http://127.0.0.1:9090")
	keyEnv := fs.String("key-env", defaultAdminKeyEnv, "environment variable with the admin bearer key")
	backend := fs.String("backend", "", "backend to wait for, required")
	timeout := fs.Duration("timeout", 2*time.Minute, "how long to wait for drained")
	if err := fs.Parse(args); err != nil {
		return leaseFlagsError(stderr, err)
	}
	if *backend == "" {
		return leaseFlagsError(stderr, fmt.Errorf("-backend is required"))
	}
	// The HTTP client must outlive the server-side wait.
	httpTimeout := *timeout + 30*time.Second
	body := map[string]any{"backend": *backend, "timeout": timeout.String()}
	data, err := leaseDo(getenv, *addr, *keyEnv, httpTimeout, http.MethodPost, "/lease/wait", body)
	if err != nil {
		return leaseFail(stderr, err)
	}
	var resp struct {
		State   string `json:"state"`
		Drained bool   `json:"drained"`
	}
	if err := json.Unmarshal(data, &resp); err != nil {
		return leaseFail(stderr, err)
	}
	return leaseWaitResult(*backend, resp.State, resp.Drained, stdout)
}
