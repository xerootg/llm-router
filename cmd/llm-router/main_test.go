// SPDX-License-Identifier: AGPL-3.0-only

package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/xerootg/llm-router/internal/config"
)

// A SIGTERM (stop) while a stream runs: /readyz fails, new connections are
// refused, and the running stream still finishes before run returns.
func TestShutdownDrainsStreams(t *testing.T) {
	gate := make(chan struct{})
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			return
		case "/slots":
			http.Error(w, "disabled", http.StatusNotImplemented)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: 1\n\n")
		w.(http.Flusher).Flush()
		<-gate
		_, _ = io.WriteString(w, "data: 2\n\ndata: [DONE]\n\n")
	}))
	defer backend.Close()

	cfg, err := config.Parse([]byte(fmt.Sprintf(`
shutdown: {delay: 100ms, drain_timeout: 10s}
backends:
  - name: a
    url: %s
    capacity: {fallback_slots: 4}
`, backend.URL)), os.Getenv, os.ReadFile)
	if err != nil {
		t.Fatal(err)
	}
	pl, _ := net.Listen("tcp", "127.0.0.1:0")
	al, _ := net.Listen("tcp", "127.0.0.1:0")
	proxyURL, adminURL := "http://"+pl.Addr().String(), "http://"+al.Addr().String()
	stop, sigterm := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- run(stop, pl, al, cfg, nil, slog.New(slog.NewTextHandler(io.Discard, nil))) }()

	resp, err := http.Post(proxyURL+"/v1/chat/completions", "application/json", strings.NewReader(`{"stream":true,"messages":[{"role":"user","content":"x"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	br := bufio.NewReader(resp.Body)
	if line, _ := br.ReadString('\n'); line != "data: 1\n" {
		t.Fatalf("first line %q", line)
	}

	sigterm()
	deadline := time.Now().Add(3 * time.Second)
	for {
		r, err := http.Get(adminURL + "/readyz")
		if err == nil {
			_ = r.Body.Close()
			if r.StatusCode == http.StatusServiceUnavailable {
				break
			}
		}
		if time.Now().After(deadline) {
			t.Fatal("/readyz never failed during drain")
		}
		time.Sleep(10 * time.Millisecond)
	}
	// After the delay the listener closes for new connections.
	time.Sleep(300 * time.Millisecond)
	if c, err := net.DialTimeout("tcp", pl.Addr().String(), 200*time.Millisecond); err == nil {
		_ = c.Close()
		t.Fatal("proxy still accepts connections while draining")
	}
	select {
	case err := <-done:
		t.Fatalf("run returned before the stream ended: %v", err)
	default:
	}

	close(gate)
	rest, _ := io.ReadAll(br)
	if !strings.Contains(string(rest), "data: [DONE]") {
		t.Fatalf("stream cut during drain: %q", rest)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return after the stream ended")
	}
}

// The first SIGTERM starts the drain; a second one exits at once instead of
// waiting out drain_timeout.
func TestSecondSignalExits(t *testing.T) {
	exited := make(chan int, 1)
	ctx, stop := shutdownSignals(slog.New(slog.NewTextHandler(io.Discard, nil)), func(code int) { exited <- code })
	defer stop()
	if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case <-ctx.Done():
	case <-time.After(3 * time.Second):
		t.Fatal("first signal did not start the drain")
	}
	select {
	case <-exited:
		t.Fatal("exited on the first signal")
	case <-time.After(50 * time.Millisecond):
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case code := <-exited:
		if code != 1 {
			t.Fatalf("exit code %d, want 1", code)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("second signal did not exit")
	}
}
