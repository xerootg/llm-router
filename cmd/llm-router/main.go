// SPDX-License-Identifier: AGPL-3.0-only

// Command llm-router is a capacity-aware load balancer for llama.cpp
// llama-server (and other OpenAI-compatible) backends.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/xerootg/llm-router/internal/balancer"
	"github.com/xerootg/llm-router/internal/config"
	"github.com/xerootg/llm-router/internal/metrics"
	"github.com/xerootg/llm-router/internal/proxy"
)

// version is set at build time with -ldflags "-X main.version=...".
var version = "dev"

const sourceURL = "https://github.com/xerootg/llm-router"

func main() {
	if len(os.Args) > 1 && os.Args[1] == "lease" {
		os.Exit(runLease(os.Args[2:], os.Getenv, os.Stdout, os.Stderr))
	}
	cfgPath := flag.String("config", "/etc/llm-router/config.yaml", "path to the YAML config")
	logLevel := flag.String("log-level", "info", "debug, info, warn or error")
	check := flag.Bool("check", false, "validate the config and exit")
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.Parse()

	if *showVersion {
		fmt.Println(version)
		return
	}
	var lvl slog.Level
	if err := lvl.UnmarshalText([]byte(*logLevel)); err != nil {
		fmt.Fprintln(os.Stderr, "bad -log-level:", err)
		os.Exit(2)
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: lvl}))

	cfg, err := config.Load(*cfgPath)
	if err != nil {
		log.Error("config", "error", err)
		os.Exit(1)
	}
	clients, err := cfg.ClientKeys(os.Getenv, os.ReadFile)
	if err != nil {
		log.Error("config", "error", err)
		os.Exit(1)
	}
	if *check {
		fmt.Printf("config ok: %d backends, %d clients\n", len(cfg.Backends), len(clients))
		return
	}
	pl, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		log.Error("listen", "error", err)
		os.Exit(1)
	}
	al, err := net.Listen("tcp", cfg.AdminListen)
	if err != nil {
		log.Error("listen", "error", err)
		os.Exit(1)
	}
	sigCtx, stopSig := shutdownSignals(log, os.Exit)
	defer stopSig()
	if err := run(sigCtx, pl, al, cfg, clients, log); err != nil {
		log.Error("exit", "error", err)
		os.Exit(1)
	}
}

// run serves until stop is done (SIGTERM), then drains: /readyz fails, the
// proxy listener closes, and running requests, streams included, finish.
func run(stop context.Context, pl, al net.Listener, cfg *config.Config, clients map[string]config.Client, log *slog.Logger) error {
	reg := metrics.New()
	bal := balancer.New(cfg, log, reg)
	px := proxy.New(cfg, bal, clients, log, reg)

	var draining atomic.Bool
	reg.GaugeFunc("llm_router_draining", "1 while the router is shutting down.", nil, func(emit func(float64, ...string)) {
		v := 0.0
		if draining.Load() {
			v = 1
		}
		emit(v)
	})
	reg.GaugeFunc("llm_router_build_info", "Build information.", []string{"version"}, func(emit func(float64, ...string)) {
		emit(1, version)
	})

	admin := http.NewServeMux()
	admin.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		_ = reg.Write(w)
	})
	admin.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		_ = enc.Encode(struct {
			Version  string `json:"version"`
			Source   string `json:"source"`
			Draining bool   `json:"draining"`
			balancer.Status
		}{version, sourceURL, draining.Load(), bal.Status()})
	})
	admin.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("ok\n"))
	})
	admin.HandleFunc("GET /readyz", func(w http.ResponseWriter, _ *http.Request) {
		if draining.Load() {
			http.Error(w, "draining", http.StatusServiceUnavailable)
			return
		}
		_, _ = w.Write([]byte("ok\n"))
	})
	addLeaseHandlers(admin, bal)

	proxySrv := &http.Server{
		Addr:              cfg.Listen,
		Handler:           px,
		ReadHeaderTimeout: cfg.Timeouts.ReadHeader.D(),
		IdleTimeout:       cfg.Timeouts.ClientIdle.D(),
		ErrorLog:          slog.NewLogLogger(log.Handler(), slog.LevelWarn),
	}
	adminSrv := &http.Server{
		Addr:              cfg.AdminListen,
		Handler:           adminAuth(admin, cfg.AdminKeyHash),
		ReadHeaderTimeout: 10 * time.Second,
	}

	ctx, cancelBal := context.WithCancel(context.Background())
	defer cancelBal()
	balDone := make(chan struct{})
	go func() { bal.Run(ctx); close(balDone) }()

	errc := make(chan error, 2)
	go func() { errc <- serve(proxySrv, pl) }()
	go func() { errc <- serve(adminSrv, al) }()
	log.Info("listening", "proxy", pl.Addr().String(), "admin", al.Addr().String(), "backends", len(cfg.Backends), "version", version)

	select {
	case err := <-errc:
		return err
	case <-stop.Done():
		log.Info("shutting down: finishing running requests", "drain_timeout", cfg.Shutdown.DrainTimeout.D().String())
	}

	draining.Store(true)
	time.Sleep(cfg.Shutdown.Delay.D())
	dctx, cancel := context.WithTimeout(context.Background(), cfg.Shutdown.DrainTimeout.D())
	defer cancel()
	// Shutdown closes the listener and waits for every running request,
	// streams included. Health checks and polling keep running meanwhile so
	// queued requests can still be placed.
	err := proxySrv.Shutdown(dctx)
	if err != nil {
		log.Warn("drain timeout reached, closing remaining connections", "error", err)
		_ = proxySrv.Close()
	}
	cancelBal()
	<-balDone
	_ = adminSrv.Shutdown(context.Background())
	log.Info("stopped")
	return nil
}

// shutdownSignals returns a context that ends at the first SIGTERM or SIGINT,
// which starts the drain. A second signal calls exit(1) at once, so an
// operator is never stuck behind a long drain_timeout. stop unregisters.
func shutdownSignals(log *slog.Logger, exit func(int)) (ctx context.Context, stop func()) {
	ctx, cancel := context.WithCancel(context.Background())
	ch := make(chan os.Signal, 2)
	signal.Notify(ch, syscall.SIGTERM, syscall.SIGINT)
	quit := make(chan struct{})
	go func() {
		select {
		case sig := <-ch:
			log.Info("signal received, draining; send it again to exit at once", "signal", sig.String())
			cancel()
		case <-quit:
			return
		}
		select {
		case sig := <-ch:
			log.Warn("second signal, exiting without finishing running requests", "signal", sig.String())
			exit(1)
		case <-quit:
		}
	}()
	var once sync.Once
	return ctx, func() {
		once.Do(func() {
			signal.Stop(ch)
			close(quit)
			cancel()
		})
	}
}

func serve(s *http.Server, l net.Listener) error {
	if err := s.Serve(l); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}
