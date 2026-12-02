package router

import (
	"net/http"
	"time"

	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/process"
	"github.com/mostlygeek/llama-swap/internal/swaputil"
)

var (
	ErrNoRouterFound     = swaputil.ErrNoRouterFound
	ErrNoPeerModelFound  = swaputil.ErrNoPeerModelFound
	ErrNoLocalModelFound = swaputil.ErrNoLocalModelFound
)

type Router interface {
	// Shutdown blocks until the router has shutdown returning nil
	// when the router has shutdown successfully.
	//
	// timeout controls how long to wait for inflight requests to finish. After
	// the timeout all inflight requests will be cancelled.
	Shutdown(timeout time.Duration) error

	// ServeHTTP implements the http.Handler and requests coming in will
	// trigger any model swapping and routing logic.
	ServeHTTP(http.ResponseWriter, *http.Request)

	// Handles reports whether this router can serve requests for the given model.
	Handles(model string) bool
}

// LocalRouter is a Router backed by local processes whose state can be
// inspected and which can be individually stopped. Peer routers, which only
// forward to remote hosts, do not implement it.
type LocalRouter interface {
	Router

	// RunningModels returns the current state of every process that is not
	// stopped or shut down, keyed by model ID.
	RunningModels() map[string]process.ProcessState

	// Unload stops the named models, or every running model when none are
	// named. It blocks until each targeted process has stopped. A timeout <= 0
	// gives each process its configured unloadTimeout to stop gracefully:
	// models sharing a timeout stop in parallel, smaller timeouts before
	// larger ones. A positive timeout overrides the configured values for
	// every target.
	Unload(timeout time.Duration, models ...string)

	// ProcessLogger returns the log monitor for the named model's process.
	// modelID must be a real (non-alias) config key. Returns false when the
	// model is not known to this router.
	ProcessLogger(modelID string) (*logmon.Monitor, bool)
}

// PeerModelInfo describes a single model currently reported as loaded by a
// health-checked remote peer's /v1/models endpoint.
type PeerModelInfo struct {
	ID            string `json:"id"`
	ContextLength int    `json:"context_length,omitempty"`
	OwnedBy       string `json:"owned_by,omitempty"`
	Status        string `json:"status,omitempty"`
}

// PeerStatus is the live health snapshot of a configured remote peer, surfaced
// by GET /api/peers and used to drive /api/events modelStatus updates.
type PeerStatus struct {
	ID           string          `json:"id"`
	Proxy        string          `json:"proxy"`
	HealthCheck  bool            `json:"health_check"`
	Online       bool            `json:"online"`
	LatencyMs    int64           `json:"latency_ms,omitempty"`
	LoadedModels []PeerModelInfo `json:"loaded_models,omitempty"`
	LastChecked  *time.Time      `json:"last_checked,omitempty"`
	LastError    string          `json:"last_error,omitempty"`
}

// PeerInspector is optionally implemented by peer routers that track remote
// host health and loaded model availability.
type PeerInspector interface {
	// IsModelAvailable reports whether the named peer model (FQN or unique bare
	// model ID) is currently reachable and loaded on its peer. Peers without
	// health checks enabled are always considered available.
	IsModelAvailable(model string) bool

	// ModelContextLength returns the context length discovered from the peer's
	// /v1/models response for the given model, or 0 if unknown.
	ModelContextLength(model string) int

	// PeerStatuses returns a snapshot of all configured peers sorted by ID.
	PeerStatuses() []PeerStatus
}
