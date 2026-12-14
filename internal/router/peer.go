package router

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/event"
	"github.com/mostlygeek/llama-swap/internal/hint"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/swaputil"
	"github.com/mostlygeek/llama-swap/internal/tailcat"
)

var _ PeerRouter = (*Peer)(nil)
var _ PeerInspector = (*Peer)(nil)

type peerMember struct {
	peerID       string
	proxyRaw     string
	proxyURL     *url.URL
	reverseProxy *httputil.ReverseProxy
	transport    *http.Transport
	tailcat      *tailcat.Client
	apiKey       string
	// upstream is the provider behind the peer, guessed once from its proxy
	// host. hint.Unknown when no detection rule matches.
	upstream hint.Upstream
	// refresh hands the peer's catalog loop a manual refresh. It holds at
	// most one, the pending one, so sends never block. nil for peers
	// without model discovery.
	refresh chan *catalogRefresh
	// pending is the manual refresh waiting for or being served by the
	// catalog loop; concurrent callers share it. Guarded by refreshMu.
	refreshMu sync.Mutex
	pending   *catalogRefresh

	healthCfg    config.PeerHealthCheckConfig
	probeClient  *http.Client
	healthMu     sync.RWMutex
	online       bool
	loadedModels map[string]PeerModelInfo
	latencyMs    int64
	lastChecked  time.Time
	lastErr      string
}

type Peer struct {
	cfg     config.Config
	logger  *logmon.Monitor
	byID    map[string]*peerMember
	members []*peerMember

	catalogMu     sync.Mutex
	catalogStatus map[string]*PeerCatalogStatus
	// minManualRefresh is how soon after a catalog fetch a manual refresh
	// may fetch again. Sooner requests get the last fetch's result.
	minManualRefresh time.Duration

	probeCtx    context.Context
	probeCancel context.CancelFunc
	probeWG     sync.WaitGroup

	shutdownCtx  context.Context
	shutdownFn   context.CancelFunc
	shuttingDown atomic.Bool
	inflight     sync.WaitGroup
}

func NewPeer(cfg config.Config, logger *logmon.Monitor) (*Peer, error) {
	if err := config.ValidatePeerNamespace(cfg); err != nil {
		return nil, err
	}

	peers := cfg.Peers
	byID := make(map[string]*peerMember, len(peers))

	peerIDs := make([]string, 0, len(peers))
	tailcatClients := make(map[string]*tailcat.Client)
	for peerID := range peers {
		peerIDs = append(peerIDs, peerID)
	}
	sort.Strings(peerIDs)

	probeCtx, probeCancel := context.WithCancel(context.Background())
	shutdownCtx, shutdownFn := context.WithCancel(context.Background())

	p := &Peer{
		cfg:              cfg,
		logger:           logger,
		byID:             byID,
		members:          make([]*peerMember, 0, len(peers)),
		probeCtx:         probeCtx,
		probeCancel:      probeCancel,
		shutdownCtx:      shutdownCtx,
		shutdownFn:       shutdownFn,
		minManualRefresh: peerCatalogMinManualRefresh,
	}

	for _, peerID := range peerIDs {
		peer := peers[peerID]
		proxyURL := peer.ProxyURL
		if proxyURL == nil && peer.Proxy != "" {
			if parsed, err := url.Parse(peer.Proxy); err == nil {
				proxyURL = parsed
			}
		}

		hc := peer.HealthCheck
		if hc.Enabled {
			if hc.Path == "" {
				hc.Path = "/v1/models"
			}
			if !strings.HasPrefix(hc.Path, "/") {
				hc.Path = "/" + hc.Path
			}
			if hc.Interval < 1 {
				hc.Interval = 10
			}
			if hc.Timeout < 1 {
				hc.Timeout = 2
			}
		}

		var tailcatClient *tailcat.Client
		proxyFromEnvironment := http.ProxyFromEnvironment
		dialContext := (&net.Dialer{
			Timeout:   time.Duration(peer.Timeouts.Connect) * time.Second,
			KeepAlive: time.Duration(peer.Timeouts.KeepAlive) * time.Second,
		}).DialContext
		if _, blob, privateKey, found := peer.Tailcat(); found {
			clientKey := "ephemeral:" + peerID
			if privateKey != nil {
				clientKey = privateKey.Identity() + ":" + blob
			}
			tailcatClient = tailcatClients[clientKey]
			if tailcatClient == nil {
				tailcatClient = tailcat.NewClient(peerID, blob, privateKey, logger)
				tailcatClients[clientKey] = tailcatClient
			}
			proxyFromEnvironment = nil
			dialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
				if peer.Timeouts.Connect > 0 {
					var cancel context.CancelFunc
					ctx, cancel = context.WithTimeout(ctx, time.Duration(peer.Timeouts.Connect)*time.Second)
					defer cancel()
				}
				return tailcatClient.DialContext(ctx, network, address)
			}
		}

		// Tailcat needs a new dial per request so a restarted server cannot
		// strand an HTTP request on a connection from the old server.
		peerTransport := &http.Transport{
			Proxy:                 proxyFromEnvironment,
			DialContext:           dialContext,
			DisableKeepAlives:     tailcatClient != nil,
			TLSHandshakeTimeout:   time.Duration(peer.Timeouts.TLSHandshake) * time.Second,
			ResponseHeaderTimeout: time.Duration(peer.Timeouts.ResponseHeader) * time.Second,
			ExpectContinueTimeout: time.Duration(peer.Timeouts.ExpectContinue) * time.Second,
			ForceAttemptHTTP2:     true,
			MaxIdleConns:          100,
			MaxIdleConnsPerHost:   10,
			IdleConnTimeout:       time.Duration(peer.Timeouts.IdleConn) * time.Second,
		}

		pp := &peerMember{
			peerID:       peerID,
			proxyRaw:     peer.Proxy,
			proxyURL:     proxyURL,
			transport:    peerTransport,
			tailcat:      tailcatClient,
			apiKey:       peer.ApiKey,
			upstream:     hint.ForURL(proxyURL),
			healthCfg:    hc,
			online:       !hc.Enabled,
			loadedModels: make(map[string]PeerModelInfo),
		}
		if hc.Enabled {
			probeDial := (&net.Dialer{
				Timeout: time.Duration(hc.Timeout) * time.Second,
			}).DialContext
			if tailcatClient != nil {
				probeDial = dialContext
			}
			pp.probeClient = &http.Client{
				Timeout: time.Duration(hc.Timeout) * time.Second,
				Transport: &http.Transport{
					Proxy:               proxyFromEnvironment,
					DialContext:         probeDial,
					DisableKeepAlives:   tailcatClient != nil,
					TLSHandshakeTimeout: time.Duration(hc.Timeout) * time.Second,
					MaxIdleConnsPerHost: 2,
					IdleConnTimeout:     30 * time.Second,
				},
			}
		}

		reverseProxy := &httputil.ReverseProxy{
			Transport: peerTransport,
			Rewrite: func(r *httputil.ProxyRequest) {
				r.SetURL(proxyURL)
				r.Out.Host = r.Out.URL.Host
				// The peer is a server-to-server hop. Some APIs (Anthropic)
				// reject requests carrying a browser Origin; see issue #1214.
				swaputil.StripBrowserRequestHeaders(r.Out.Header)
			},
		}

		reverseProxy.ModifyResponse = func(resp *http.Response) error {
			// The peer is another llama-swap that already applied its own CORS
			// policy. ReverseProxy adds rather than replaces headers, so keep
			// only this instance's; see issue #85.
			swaputil.StripUpstreamCORSHeaders(resp.Header)

			if strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
				resp.Header.Set("X-Accel-Buffering", "no")
			}
			return nil
		}

		reverseProxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
			// A cancelled request is not a peer failure, so keep it out of the
			// warning stream whether or not the sentinel applies below.
			if errors.Is(err, context.Canceled) || r.Context().Err() != nil {
				logger.Debugf("peer %s: request cancelled: %v", peerID, err)
			} else {
				logger.Warnf("peer %s: proxy error: %v", peerID, err)
				if pp.healthCfg.Enabled {
					p.markPeerOffline(pp, err.Error())
				}
			}

			// Only a client that actually hung up gets the recorded-only
			// sentinel (#1029). A request cancelled server-side still has a
			// client waiting for an answer.
			if swaputil.MarkClientClosed(w, r) || swaputil.ResponseStarted(w) {
				return
			}

			errMsg := fmt.Sprintf("peer proxy error: %v", err)
			if runtime.GOOS == "darwin" && strings.Contains(err.Error(), "connect: no route to host") {
				errMsg += " (hint: on macOS, check System Settings > Privacy & Security > Local Network permissions)"
			}
			swaputil.SendResponse(w, r, http.StatusBadGateway, errMsg)
		}

		pp.reverseProxy = reverseProxy
		if peer.Discovery() {
			pp.refresh = make(chan *catalogRefresh, 1)
		}
		p.members = append(p.members, pp)
		byID[peerID] = pp
	}

	for _, member := range p.members {
		if !member.healthCfg.Enabled {
			continue
		}
		m := member
		p.probeWG.Add(1)
		go func() {
			defer p.probeWG.Done()
			p.runPeerProbeLoop(m)
		}()
	}

	return p, nil
}

func (r *Peer) Handles(model string) bool {
	_, _, ok := r.route(model)
	return ok
}

// route resolves a model name to the peer member serving it and the peer's
// own model ID. It reads the config's peer index, which catalog refreshes
// update while the router runs.
func (r *Peer) route(model string) (*peerMember, string, bool) {
	peerID, modelID, found := r.cfg.ResolvePeerModel(model)
	if !found {
		return nil, "", false
	}
	member, ok := r.byID[peerID]
	return member, modelID, ok
}

// IsModelAvailable reports whether the named peer model (FQN or unique bare
// model ID) is currently online and loaded on its peer. Peers without health
// checks enabled are always treated as available.
func (r *Peer) IsModelAvailable(model string) bool {
	pp, modelID, ok := r.route(model)
	if !ok {
		return false
	}
	if !pp.healthCfg.Enabled {
		return true
	}
	pp.healthMu.RLock()
	defer pp.healthMu.RUnlock()
	if !pp.online {
		return false
	}
	if !pp.healthCfg.ShouldCheckModels() {
		return true
	}
	_, loaded := pp.loadedModels[modelID]
	return loaded
}

// ModelContextLength returns the context length discovered from the peer's
// /v1/models response for the given model, or 0 if unknown.
func (r *Peer) ModelContextLength(model string) int {
	pp, modelID, ok := r.route(model)
	if !ok {
		return 0
	}
	if !pp.healthCfg.Enabled {
		return 0
	}
	pp.healthMu.RLock()
	defer pp.healthMu.RUnlock()
	if info, ok := pp.loadedModels[modelID]; ok {
		return info.ContextLength
	}
	return 0
}

// PeerStatuses returns a snapshot of every configured peer sorted by ID.
func (r *Peer) PeerStatuses() []PeerStatus {
	out := make([]PeerStatus, 0, len(r.members))
	for _, pp := range r.members {
		pp.healthMu.RLock()
		st := PeerStatus{
			ID:          pp.peerID,
			Proxy:       pp.proxyRaw,
			HealthCheck: pp.healthCfg.Enabled,
			Online:      pp.online,
			LatencyMs:   pp.latencyMs,
			LastError:   pp.lastErr,
		}
		if !pp.lastChecked.IsZero() {
			t := pp.lastChecked
			st.LastChecked = &t
		}
		if len(pp.loadedModels) > 0 {
			models := make([]PeerModelInfo, 0, len(pp.loadedModels))
			for _, m := range pp.loadedModels {
				models = append(models, m)
			}
			sort.Slice(models, func(i, j int) bool { return models[i].ID < models[j].ID })
			st.LoadedModels = models
		}
		pp.healthMu.RUnlock()
		out = append(out, st)
	}
	return out
}

// ProbeNow triggers an immediate synchronous probe of all health-checked peers.
func (r *Peer) ProbeNow(ctx context.Context) {
	for _, pp := range r.members {
		if pp.healthCfg.Enabled {
			r.probePeer(ctx, pp)
		}
	}
}

func (r *Peer) runPeerProbeLoop(pp *peerMember) {
	r.probePeer(r.probeCtx, pp)

	ticker := time.NewTicker(time.Duration(pp.healthCfg.Interval) * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-r.probeCtx.Done():
			return
		case <-ticker.C:
			r.probePeer(r.probeCtx, pp)
		}
	}
}

func peerProbeURL(base *url.URL, probePath string) string {
	if base == nil {
		return ""
	}
	u := *base
	basePath := strings.TrimRight(u.Path, "/")
	if !strings.HasPrefix(probePath, "/") {
		probePath = "/" + probePath
	}
	if strings.HasSuffix(basePath, "/v1") && strings.HasPrefix(probePath, "/v1/") {
		basePath = strings.TrimSuffix(basePath, "/v1")
	}
	u.Path = basePath + probePath
	u.RawPath = ""
	u.RawQuery = ""
	u.Fragment = ""
	return u.String()
}

type peerModelsResponse struct {
	Data []struct {
		ID            string `json:"id"`
		OwnedBy       string `json:"owned_by"`
		ContextLength int    `json:"context_length"`
		MaxModelLen   int    `json:"max_model_len"`
		ContextWindow int    `json:"context_window"`
		Meta          struct {
			NCtx int `json:"n_ctx"`
		} `json:"meta"`
		Status struct {
			Value string `json:"value"`
		} `json:"status"`
	} `json:"data"`
}

func parsePeerModels(body []byte) (map[string]PeerModelInfo, error) {
	var parsed peerModelsResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, err
	}
	loaded := make(map[string]PeerModelInfo, len(parsed.Data))
	for _, item := range parsed.Data {
		if item.ID == "" {
			continue
		}
		statusVal := strings.TrimSpace(item.Status.Value)
		if statusVal != "" && !strings.EqualFold(statusVal, "loaded") && !strings.EqualFold(statusVal, "ready") {
			continue
		}
		ctxLen := item.ContextLength
		if ctxLen <= 0 {
			ctxLen = item.MaxModelLen
		}
		if ctxLen <= 0 {
			ctxLen = item.ContextWindow
		}
		if ctxLen <= 0 {
			ctxLen = item.Meta.NCtx
		}
		loaded[item.ID] = PeerModelInfo{
			ID:            item.ID,
			ContextLength: ctxLen,
			OwnedBy:       item.OwnedBy,
			Status:        statusVal,
		}
	}
	return loaded, nil
}

func sameLoadedModels(a, b map[string]PeerModelInfo) bool {
	if len(a) != len(b) {
		return false
	}
	for k, va := range a {
		vb, ok := b[k]
		if !ok || va.ContextLength != vb.ContextLength {
			return false
		}
	}
	return true
}

func (r *Peer) probePeer(ctx context.Context, pp *peerMember) {
	probeURL := peerProbeURL(pp.proxyURL, pp.healthCfg.Path)
	if probeURL == "" {
		r.updatePeerHealth(pp, false, 0, nil, "missing peer proxy URL")
		return
	}

	reqCtx, cancel := context.WithTimeout(ctx, time.Duration(pp.healthCfg.Timeout)*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, probeURL, nil)
	if err != nil {
		r.updatePeerHealth(pp, false, 0, nil, err.Error())
		return
	}
	if pp.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+pp.apiKey)
		req.Header.Set("x-api-key", pp.apiKey)
	}

	start := time.Now()
	resp, err := pp.probeClient.Do(req)
	latencyMs := time.Since(start).Milliseconds()
	if err != nil {
		if ctx.Err() != nil {
			return
		}
		r.updatePeerHealth(pp, false, latencyMs, nil, err.Error())
		return
	}
	defer resp.Body.Close()

	body, readErr := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		r.updatePeerHealth(pp, false, latencyMs, nil, fmt.Sprintf("HTTP %d", resp.StatusCode))
		return
	}
	if readErr != nil {
		r.updatePeerHealth(pp, false, latencyMs, nil, readErr.Error())
		return
	}

	if !pp.healthCfg.ShouldCheckModels() {
		r.updatePeerHealth(pp, true, latencyMs, nil, "")
		return
	}

	loaded, parseErr := parsePeerModels(body)
	if parseErr != nil {
		r.updatePeerHealth(pp, false, latencyMs, nil, fmt.Sprintf("parse models: %v", parseErr))
		return
	}
	r.updatePeerHealth(pp, true, latencyMs, loaded, "")
}

func (r *Peer) markPeerOffline(pp *peerMember, reason string) {
	r.updatePeerHealth(pp, false, 0, nil, reason)
}

func (r *Peer) updatePeerHealth(pp *peerMember, online bool, latencyMs int64, loaded map[string]PeerModelInfo, errMsg string) {
	if loaded == nil {
		loaded = make(map[string]PeerModelInfo)
	}

	pp.healthMu.Lock()
	prevOnline := pp.online
	prevLoaded := pp.loadedModels
	hadChecked := !pp.lastChecked.IsZero()

	pp.online = online
	pp.latencyMs = latencyMs
	pp.loadedModels = loaded
	pp.lastChecked = time.Now()
	pp.lastErr = errMsg
	pp.healthMu.Unlock()

	changed := prevOnline != online || !sameLoadedModels(prevLoaded, loaded)
	if !changed {
		return
	}

	if r.logger != nil {
		if online {
			ids := make([]string, 0, len(loaded))
			for id := range loaded {
				ids = append(ids, id)
			}
			sort.Strings(ids)
			r.logger.Infof("peer %s: online (%d ms, models=%v)", pp.peerID, latencyMs, ids)
		} else if hadChecked || prevOnline {
			r.logger.Warnf("peer %s: offline (%s)", pp.peerID, errMsg)
		}
	}

	event.Emit(swaputil.PeerStateChangeEvent{
		PeerID: pp.peerID,
		Online: online,
	})
}

func (r *Peer) Shutdown(timeout time.Duration) error {
	if !r.shuttingDown.CompareAndSwap(false, true) {
		return fmt.Errorf("shutdown already in progress")
	}

	r.probeCancel()
	r.probeWG.Wait()

	if timeout == 0 {
		r.shutdownFn()
		r.inflight.Wait()
		return r.closeTransports(time.Second)
	}

	deadline := time.Now().Add(timeout)
	deadlineCtx, cancelDeadline := context.WithDeadline(context.Background(), deadline)
	defer cancelDeadline()

	done := make(chan struct{})
	go func() {
		r.inflight.Wait()
		close(done)
	}()

	select {
	case <-done:
		r.shutdownFn()
		return r.closeTransports(max(time.Until(deadline), 0))
	case <-deadlineCtx.Done():
		r.shutdownFn()
		select {
		case <-done:
		case <-deadlineCtx.Done():
		}
		return errors.Join(fmt.Errorf("peer shutdown timed out after %v", timeout), r.closeTransports(max(time.Until(deadline), 0)))
	}
}

func (r *Peer) closeTransports(timeout time.Duration) error {
	type closeResult struct {
		index int
		err   error
	}

	deadline := time.Now().Add(timeout)
	closedTailcat := make(map[*tailcat.Client]struct{})
	errs := make([]error, len(r.members))
	done := make(chan closeResult, len(r.members))
	for i, member := range r.members {
		closeTailcat := false
		if member.tailcat != nil {
			if _, closed := closedTailcat[member.tailcat]; !closed {
				closedTailcat[member.tailcat] = struct{}{}
				closeTailcat = true
			}
		}

		go func() {
			var err error
			member.transport.CloseIdleConnections()
			if closeTailcat {
				if closeErr := member.tailcat.CloseWithTimeout(max(time.Until(deadline), 0)); closeErr != nil {
					err = fmt.Errorf("peer %s: %w", member.peerID, closeErr)
				}
			}
			done <- closeResult{index: i, err: err}
		}()
	}

	timer := time.NewTimer(max(time.Until(deadline), 0))
	defer timer.Stop()
	for range r.members {
		select {
		case result := <-done:
			errs[result.index] = result.err
		case <-timer.C:
			return errors.Join(errs...)
		}
	}
	return errors.Join(errs...)
}

func (r *Peer) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if r.shuttingDown.Load() {
		swaputil.SendError(w, req, fmt.Errorf("peer proxy is shutting down"))
		return
	}
	r.inflight.Add(1)
	defer r.inflight.Done()

	data, err := swaputil.FetchContext(req, r.cfg)
	if err != nil {
		swaputil.SendError(w, req, err)
		return
	}

	pp, peerModelID, found := r.route(data.ModelID)
	if !found {
		r.logger.Warnf("peer model not found: %s", data.ModelID)
		swaputil.SendError(w, req, ErrNoPeerModelFound)
		return
	}

	r.logger.Debugf("peer: routing model %s to peer %s as %s", data.ModelID, pp.peerID, peerModelID)

	if h := hint.From(req.Context()); h != nil {
		h.Route = hint.RoutePeer
		h.PeerID = pp.peerID
		h.Upstream = pp.upstream
	}

	if data.Model != peerModelID {
		req, err = swaputil.ReplaceRequestModel(req, data.Model, peerModelID)
		if err != nil {
			swaputil.SendResponse(w, req, http.StatusBadRequest, err.Error())
			return
		}
	}

	if pp.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+pp.apiKey)
		req.Header.Set("x-api-key", pp.apiKey)
	}

	// Cancel the proxy request when the client disconnects or shutdown times out.
	// Deriving from the request covers the client half directly and keeps the
	// request's context values — notably the client context that tells a real
	// disconnect apart from a server-side cancel. AfterFunc links the unrelated
	// shutdown context in without a goroutine leak.
	ctx, cancel := context.WithCancel(req.Context())
	stopShutdown := context.AfterFunc(r.shutdownCtx, cancel)
	req = req.WithContext(ctx)

	pp.reverseProxy.ServeHTTP(w, req)

	stopShutdown()
	cancel()
}
