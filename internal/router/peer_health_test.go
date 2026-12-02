package router

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/event"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/swaputil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPeerProbeURL(t *testing.T) {
	cases := []struct {
		base string
		path string
		want string
	}{
		{"http://peer-a:8080", "/v1/models", "http://peer-a:8080/v1/models"},
		{"http://peer-a:8080/", "/v1/models", "http://peer-a:8080/v1/models"},
		{"http://peer-a:8080/v1", "/v1/models", "http://peer-a:8080/v1/models"},
		{"http://peer-a:8080/v1/", "/v1/models", "http://peer-a:8080/v1/models"},
		{"https://openrouter.ai/api", "/v1/models", "https://openrouter.ai/api/v1/models"},
	}
	for _, tc := range cases {
		u, err := url.Parse(tc.base)
		require.NoError(t, err)
		assert.Equal(t, tc.want, peerProbeURL(u, tc.path))
	}
}

func TestPeer_HealthProbeAndPassiveFastFail(t *testing.T) {
	var mode atomic.Int32 // 0=online with inkling, 1=online with other model, 2=HTTP 503
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			switch mode.Load() {
			case 0:
				w.Header().Set("Content-Type", "application/json")
				w.Write([]byte(`{"data":[` +
					`{"id":"inkling-2-mini","context_length":131144,"owned_by":"ninfer","status":{"value":"loaded"}},` +
					`{"id":"parked-model","context_length":65536,"status":{"value":"unloaded"}}` +
					`]}`))
			case 1:
				w.Header().Set("Content-Type", "application/json")
				w.Write([]byte(`{"data":[{"id":"qwen3.8-27b","max_model_len":220000,"owned_by":"vllm"}]}`))
			default:
				http.Error(w, "unavailable", http.StatusServiceUnavailable)
			}
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	cfg, err := config.LoadConfigFromReader(strings.NewReader(`
peers:
  hal:
    proxy: ` + srv.URL + `
    models:
      - inkling-2-mini
      - parked-model
      - qwen3.8-27b
    timeouts:
      connect: 2
    healthCheck:
      enabled: true
      interval: 60
      timeout: 2
`))
	require.NoError(t, err)

	events := make(chan swaputil.PeerStateChangeEvent, 16)
	unsub := event.On(func(e swaputil.PeerStateChangeEvent) {
		select {
		case events <- e:
		default:
		}
	})
	defer unsub()

	logger := logmon.NewWriter(io.Discard)
	peer, err := NewPeer(cfg, logger)
	require.NoError(t, err)
	defer peer.Shutdown(2 * time.Second)

	// Wait for initial probe to complete.
	peer.ProbeNow(context.Background())

	assert.True(t, peer.IsModelAvailable("hal/inkling-2-mini"))
	assert.True(t, peer.IsModelAvailable("inkling-2-mini"))
	assert.Equal(t, 131144, peer.ModelContextLength("hal/inkling-2-mini"))
	assert.False(t, peer.IsModelAvailable("hal/parked-model"), "unloaded peer model must not be available")
	assert.False(t, peer.IsModelAvailable("hal/qwen3.8-27b"), "absent peer model must not be available")

	statuses := peer.PeerStatuses()
	require.Len(t, statuses, 1)
	assert.True(t, statuses[0].Online)
	assert.True(t, statuses[0].HealthCheck)
	require.Len(t, statuses[0].LoadedModels, 1)
	assert.Equal(t, "inkling-2-mini", statuses[0].LoadedModels[0].ID)
	assert.Equal(t, 131144, statuses[0].LoadedModels[0].ContextLength)

	// Model swap on remote host: inkling disappears, qwen appears.
	mode.Store(1)
	peer.ProbeNow(context.Background())
	assert.False(t, peer.IsModelAvailable("hal/inkling-2-mini"))
	assert.True(t, peer.IsModelAvailable("hal/qwen3.8-27b"))
	assert.Equal(t, 220000, peer.ModelContextLength("hal/qwen3.8-27b"))

	// Host returns 503 -> offline.
	mode.Store(2)
	peer.ProbeNow(context.Background())
	assert.False(t, peer.IsModelAvailable("hal/qwen3.8-27b"))
	assert.False(t, peer.PeerStatuses()[0].Online)
	assert.Contains(t, peer.PeerStatuses()[0].LastError, "HTTP 503")

	// Bring host back online, then close server to verify passive fast-fail on live proxy error.
	mode.Store(0)
	peer.ProbeNow(context.Background())
	require.True(t, peer.IsModelAvailable("hal/inkling-2-mini"))

	srv.Close()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"hal/inkling-2-mini"}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	peer.ServeHTTP(w, req)
	assert.Equal(t, http.StatusBadGateway, w.Code)
	assert.False(t, peer.IsModelAvailable("hal/inkling-2-mini"), "proxy error must mark peer offline immediately")
	assert.False(t, peer.PeerStatuses()[0].Online)

	// Confirm at least one PeerStateChangeEvent was emitted.
	select {
	case <-events:
	case <-time.After(time.Second):
		t.Fatal("expected PeerStateChangeEvent")
	}
}
