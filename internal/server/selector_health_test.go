package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/process"
	"github.com/mostlygeek/llama-swap/internal/router"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSelector_SpilloverSkipsOfflinePeerAndSticksByPrefix(t *testing.T) {
	cfg, err := config.LoadConfigFromReader(strings.NewReader(`
models:
  local-a:
    cmd: echo ${PORT}
peers:
  hal:
    proxy: http://peer-a:8080
    models: [inkling-2-mini]
    healthCheck:
      enabled: true
selectors:
  pool:
    strategy: spillover
    targets: [local-a, hal/inkling-2-mini]
    settings:
      spillover: 1
      sticky: true
      stickyTTL: 600
`))
	require.NoError(t, err)

	tracker := newSelectorSpilloverTracker(cfg)
	running := map[string]process.ProcessState{"local-a": process.StateReady}

	// 1. Peer offline: both concurrent requests stay on local-a.
	peerOnline := false
	peerAvail := func(fqn string) bool { return peerOnline && fqn == "hal/inkling-2-mini" }

	t1, err := strategySpilloverWithOptions("pool", tracker, running, peerAvail, "sess-A")
	require.NoError(t, err)
	assert.Equal(t, "local-a", t1)

	t2, err := strategySpilloverWithOptions("pool", tracker, running, peerAvail, "sess-B")
	require.NoError(t, err)
	assert.Equal(t, "local-a", t2, "offline peer must be skipped")

	tracker.release("pool", t1)
	tracker.release("pool", t2)

	// 2. Peer comes online: sess-A pins to local-a, concurrent sess-C spills to hal.
	peerOnline = true

	tA1, err := strategySpilloverWithOptions("pool", tracker, running, peerAvail, "sess-A")
	require.NoError(t, err)
	assert.Equal(t, "local-a", tA1)

	tC1, err := strategySpilloverWithOptions("pool", tracker, running, peerAvail, "sess-C")
	require.NoError(t, err)
	assert.Equal(t, "hal/inkling-2-mini", tC1)

	// Release both so local-a is completely idle again.
	tracker.release("pool", tA1)
	tracker.release("pool", tC1)

	// 3. Turn 2 of sess-C arrives while local-a is idle: must STICK to hal to preserve prefix cache!
	tC2, err := strategySpilloverWithOptions("pool", tracker, running, peerAvail, "sess-C")
	require.NoError(t, err)
	assert.Equal(t, "hal/inkling-2-mini", tC2)
	tracker.release("pool", tC2)

	// Turn 2 of sess-A sticks to local-a.
	tA2, err := strategySpilloverWithOptions("pool", tracker, running, peerAvail, "sess-A")
	require.NoError(t, err)
	assert.Equal(t, "local-a", tA2)
	tracker.release("pool", tA2)

	// 4. Peer goes offline mid-session: Turn 3 of sess-C transparently falls back to local-a.
	peerOnline = false
	tC3, err := strategySpilloverWithOptions("pool", tracker, running, peerAvail, "sess-C")
	require.NoError(t, err)
	assert.Equal(t, "local-a", tC3)
	tracker.release("pool", tC3)
}

func TestExtractStickyKey_MultiTurnChatConsistency(t *testing.T) {
	turn1 := `{"model":"pool","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Fix bug #42"}]}`
	turn2 := `{"model":"pool","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Fix bug #42"},{"role":"assistant","content":"Sure"},{"role":"user","content":"Now run tests"}]}`
	other := `{"model":"pool","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Different task"}]}`

	makeReq := func(body string) *http.Request {
		r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		return r
	}

	k1 := extractStickyKey(makeReq(turn1))
	k2 := extractStickyKey(makeReq(turn2))
	kOther := extractStickyKey(makeReq(other))

	assert.NotEmpty(t, k1)
	assert.Equal(t, k1, k2, "multi-turn requests in the same conversation must share a sticky key")
	assert.NotEqual(t, k1, kOther, "distinct conversations must get distinct sticky keys")

	// Explicit header overrides body hashing.
	rHdr := makeReq(other)
	rHdr.Header.Set("X-Session-Id", "explicit-123")
	assert.Equal(t, "hdr:explicit-123", extractStickyKey(rHdr))
}

func TestServer_APIPeersAndLiveModelStatus(t *testing.T) {
	var online atomic.Bool
	online.Store(true)

	peerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			if !online.Load() {
				http.Error(w, "down", http.StatusServiceUnavailable)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"data":[{"id":"inkling-2-mini","context_length":131144,"owned_by":"ninfer","status":{"value":"loaded"}}]}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer peerSrv.Close()

	cfg, err := config.LoadConfigFromReader(strings.NewReader(`
models:
  local-a:
    cmd: echo ${PORT}
peers:
  hal:
    proxy: ` + peerSrv.URL + `
    models: [inkling-2-mini]
    healthCheck:
      enabled: true
      interval: 60
      timeout: 2
`))
	require.NoError(t, err)

	peerRouter, err := router.NewPeer(cfg, logmon.NewWriter(io.Discard))
	require.NoError(t, err)
	defer peerRouter.Shutdown(2 * time.Second)
	peerRouter.ProbeNow(context.Background())

	s := newTestServer(newStubRouter(nil, ""), peerRouter)
	s.cfg = cfg
	s.routes()
	t.Cleanup(func() { s.store.Close() })

	// 1. GET /api/peers/health reports online + loaded model metadata, while
	// upstream GET /api/peers continues to report the catalog summary array.
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/peers/health", nil))
	require.Equal(t, http.StatusOK, w.Code)
	var peersResp struct {
		Peers []router.PeerStatus `json:"peers"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &peersResp))
	require.Len(t, peersResp.Peers, 1)
	assert.Equal(t, "hal", peersResp.Peers[0].ID)
	assert.True(t, peersResp.Peers[0].Online)
	require.Len(t, peersResp.Peers[0].LoadedModels, 1)
	assert.Equal(t, 131144, peersResp.Peers[0].LoadedModels[0].ContextLength)

	wCatalog := httptest.NewRecorder()
	s.ServeHTTP(wCatalog, httptest.NewRequest(http.MethodGet, "/api/peers", nil))
	require.Equal(t, http.StatusOK, wCatalog.Code)
	var catalogResp []apiPeer
	require.NoError(t, json.Unmarshal(wCatalog.Body.Bytes(), &catalogResp))
	require.Len(t, catalogResp, 1)
	assert.Equal(t, "hal", catalogResp[0].ID)

	// 2. modelStatus() reports state="ready" and discovered context_length.
	ms := s.modelStatus()
	var found bool
	for _, m := range ms {
		if m.Id == "hal/inkling-2-mini" {
			found = true
			assert.Equal(t, "ready", m.State)
			assert.Equal(t, 131144, m.ContextLength)
		}
	}
	assert.True(t, found)

	// 3. /v1/models reports status="loaded" and context_length=131144.
	w2 := httptest.NewRecorder()
	s.ServeHTTP(w2, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	require.Equal(t, http.StatusOK, w2.Code)
	var listResp struct {
		Data []modelRecord `json:"data"`
	}
	require.NoError(t, json.Unmarshal(w2.Body.Bytes(), &listResp))
	for _, m := range listResp.Data {
		if m.ID == "hal/inkling-2-mini" {
			assert.Equal(t, "loaded", m.Status["value"])
			assert.Equal(t, 131144, m.ContextLength)
		}
	}

	// 4. Peer goes offline -> modelStatus reports "stopped", /v1/models reports "unloaded".
	online.Store(false)
	peerRouter.ProbeNow(context.Background())

	for _, m := range s.modelStatus() {
		if m.Id == "hal/inkling-2-mini" {
			assert.Equal(t, "stopped", m.State)
		}
	}
	w3 := httptest.NewRecorder()
	s.ServeHTTP(w3, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	var listResp2 struct {
		Data []modelRecord `json:"data"`
	}
	require.NoError(t, json.Unmarshal(w3.Body.Bytes(), &listResp2))
	for _, m := range listResp2.Data {
		if m.ID == "hal/inkling-2-mini" {
			assert.Equal(t, "unloaded", m.Status["value"])
		}
	}
}
