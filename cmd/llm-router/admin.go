// SPDX-License-Identifier: AGPL-3.0-only

package main

import (
	"crypto/subtle"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/xerootg/llm-router/internal/balancer"
	"github.com/xerootg/llm-router/internal/config"
)

// adminAuth guards the admin port. With a key configured, everything but the
// probe endpoints needs the bearer key; without one, only the lease API is
// refused, because it changes routing and must not be open by accident. Keys
// are compared as SHA-256 hashes and never logged.
func adminAuth(next http.Handler, keyHash string) http.Handler {
	probes := map[string]bool{"/healthz": true, "/readyz": true}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if keyHash == "" {
			if strings.HasPrefix(r.URL.Path, "/lease/") {
				writeLeaseError(w, http.StatusForbidden, "no admin key is configured (admin_key_env); the lease API is disabled")
				return
			}
			next.ServeHTTP(w, r)
			return
		}
		if probes[r.URL.Path] {
			next.ServeHTTP(w, r)
			return
		}
		got := bearerKey(r)
		if subtle.ConstantTimeCompare([]byte(config.HashKey(got)), []byte(keyHash)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="llm-router admin"`)
			writeLeaseError(w, http.StatusUnauthorized, "admin key required")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func bearerKey(r *http.Request) string {
	h := r.Header.Get("Authorization")
	if len(h) > 7 && strings.EqualFold(h[:7], "Bearer ") {
		return strings.TrimSpace(h[7:])
	}
	return ""
}

// addLeaseHandlers adds the maintenance-lease API to the admin mux:
//
//	POST /lease/take    {"backend","holder","reason","ttl","force","wait"}
//	POST /lease/release {"backend","holder"}
//	POST /lease/wait    {"backend","timeout"}
//	GET  /lease/list
func addLeaseHandlers(admin *http.ServeMux, bal *balancer.Balancer) {
	admin.HandleFunc("POST /lease/take", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Backend string `json:"backend"`
			Holder  string `json:"holder"`
			Reason  string `json:"reason"`
			TTL     string `json:"ttl"`
			Force   bool   `json:"force"`
			Wait    string `json:"wait"`
		}
		if !readLeaseBody(w, r, &req) {
			return
		}
		ttl, err := time.ParseDuration(req.TTL)
		if err != nil || ttl <= 0 {
			writeLeaseError(w, http.StatusBadRequest, `ttl is required as a Go duration, e.g. "30m"`)
			return
		}
		// Validate the wait before taking: a rejected request must have no
		// side effects.
		var wait time.Duration
		if req.Wait != "" {
			wait, err = time.ParseDuration(req.Wait)
			if err != nil || wait <= 0 {
				writeLeaseError(w, http.StatusBadRequest, `wait must be empty or a positive Go duration, e.g. "2m"`)
				return
			}
		}
		li, err := bal.TakeMaintenance(req.Backend, req.Holder, req.Reason, ttl, req.Force)
		if err != nil {
			writeAPIError(w, err)
			return
		}
		resp := map[string]any{"lease": li, "drained": li.State == balancer.StateDrained}
		if wait > 0 {
			st, drained, werr := bal.WaitMaintenance(r.Context(), req.Backend, wait)
			if werr != nil {
				writeAPIError(w, werr)
				return
			}
			resp["wait"] = map[string]any{"state": st, "drained": drained}
		}
		writeJSON(w, http.StatusOK, resp)
	})
	admin.HandleFunc("POST /lease/release", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Backend string `json:"backend"`
			Holder  string `json:"holder"`
		}
		if !readLeaseBody(w, r, &req) {
			return
		}
		li, err := bal.ReleaseMaintenance(req.Backend, req.Holder)
		if err != nil {
			writeAPIError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"lease": li})
	})
	admin.HandleFunc("POST /lease/wait", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Backend string `json:"backend"`
			Timeout string `json:"timeout"`
		}
		if !readLeaseBody(w, r, &req) {
			return
		}
		timeout, err := time.ParseDuration(req.Timeout)
		if err != nil || timeout <= 0 {
			writeLeaseError(w, http.StatusBadRequest, `timeout is required as a Go duration, e.g. "2m"`)
			return
		}
		st, drained, werr := bal.WaitMaintenance(r.Context(), req.Backend, timeout)
		if werr != nil {
			writeAPIError(w, werr)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"backend": req.Backend, "state": st, "drained": drained})
	})
	admin.HandleFunc("GET /lease/list", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"leases": bal.MaintenanceList()})
	})
}

func readLeaseBody(w http.ResponseWriter, r *http.Request, v any) bool {
	r.Body = http.MaxBytesReader(w, r.Body, 64<<10)
	if err := json.NewDecoder(r.Body).Decode(v); err != nil {
		writeLeaseError(w, http.StatusBadRequest, "bad request body: "+err.Error())
		return false
	}
	return true
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		writeLeaseError(w, http.StatusInternalServerError, "encode: "+err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(append(data, '\n'))
}

func writeLeaseError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{"error": msg})
}

func writeAPIError(w http.ResponseWriter, err error) {
	var le *balancer.LeaseError
	if errors.As(err, &le) {
		writeLeaseError(w, le.Status, le.Reason)
		return
	}
	writeLeaseError(w, http.StatusInternalServerError, err.Error())
}
