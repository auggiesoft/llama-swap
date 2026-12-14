package server

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/mostlygeek/llama-swap/internal/chain"
	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/process"
	"github.com/mostlygeek/llama-swap/internal/router"
	"github.com/mostlygeek/llama-swap/internal/swaputil"
	"github.com/tidwall/gjson"
)

const (
	defaultStickyTTL       = 30 * time.Minute
	maxStickyEntries       = 4096
	maxStickyHashFieldSize = 4096
)

type stickyEntry struct {
	targetModelID string
	expiresAt     time.Time
}

type selectorContextKey struct{}

func withSelectorContext(r *http.Request, selectorID string) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), selectorContextKey{}, selectorID))
}

func selectorFromContext(ctx context.Context) string {
	selectorID, _ := ctx.Value(selectorContextKey{}).(string)
	return selectorID
}

type spilloverTarget struct {
	target  string
	modelID string
	local   bool
}

type selectorSpilloverState struct {
	mu        sync.Mutex
	spillover int
	sticky    bool
	stickyTTL time.Duration
	stickyMap map[string]stickyEntry
	targets   []spilloverTarget
	inflight  map[string]int
	rr        uint64
}

type selectorSpilloverTracker struct {
	states map[string]*selectorSpilloverState
}

func newSelectorSpilloverTracker(cfg config.Config) *selectorSpilloverTracker {
	tracker := &selectorSpilloverTracker{states: make(map[string]*selectorSpilloverState)}
	for selectorID, selector := range cfg.Selectors {
		if selector.Strategy != config.SelectorStrategySpillover {
			continue
		}
		ttl := time.Duration(selector.Settings.StickyTTL) * time.Second
		if ttl <= 0 {
			ttl = defaultStickyTTL
		}
		state := &selectorSpilloverState{
			spillover: selector.Settings.Spillover,
			sticky:    selector.Settings.Sticky,
			stickyTTL: ttl,
			targets:   make([]spilloverTarget, 0, len(selector.Targets)),
			inflight:  make(map[string]int, len(selector.Targets)),
		}
		if state.sticky {
			state.stickyMap = make(map[string]stickyEntry)
		}
		for _, target := range selector.Targets {
			modelID, local := cfg.RealModelName(target)
			if !local {
				if peerID, peerModelID, found := cfg.ResolvePeerModel(target); found {
					modelID = config.PeerModelFQN(peerID, peerModelID)
				} else {
					// A model expected from a peer's catalog.
					modelID = target
				}
			}
			state.targets = append(state.targets, spilloverTarget{
				target:  target,
				modelID: modelID,
				local:   local,
			})
		}
		tracker.states[selectorID] = state
	}
	return tracker
}

func (t *selectorSpilloverTracker) release(selectorID, target string) {
	if t == nil {
		return
	}
	state := t.states[selectorID]
	if state == nil {
		return
	}
	state.mu.Lock()
	for _, candidate := range state.targets {
		if candidate.target == target && state.inflight[candidate.modelID] > 0 {
			state.inflight[candidate.modelID]--
			break
		}
	}
	state.mu.Unlock()
}

// CreateSelectorMiddleware resolves selector model IDs after profile rewrites
// and before the normal request context, filters, routing, and metrics pipeline.
func CreateSelectorMiddleware(s *Server) chain.Middleware {
	spillovers := newSelectorSpilloverTracker(s.cfg)
	var ignored []string
	for selectorID, selector := range s.cfg.Selectors {
		if !s.cfg.SelectorEnabled(selector) {
			ignored = append(ignored, selectorID)
		}
	}
	if len(ignored) > 0 {
		slices.Sort(ignored)
		s.logs.ProxyLogs.Warnf("selector: ignoring fit selectors %v: strategy fit requires routing.router.use: capacity", ignored)
	}
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if len(s.cfg.Selectors) == 0 {
				next.ServeHTTP(w, r)
				return
			}

			model, err := swaputil.ExtractModel(r)
			if err != nil || model == "" {
				next.ServeHTTP(w, r)
				return
			}
			selector, found := s.cfg.Selectors[model]
			if !found {
				next.ServeHTTP(w, r)
				return
			}
			if !s.cfg.SelectorEnabled(selector) {
				// Answer here: passing it on could reach a peer model that
				// shares the selector's bare name.
				swaputil.SendResponse(w, r, http.StatusNotFound,
					fmt.Sprintf("selector %q is disabled: strategy %q requires routing.router.use: capacity", model, selector.Strategy))
				return
			}

			var target string
			switch selector.Strategy {
			case config.SelectorStrategyPin:
				target, err = strategyPin(selector)
			case config.SelectorStrategyWarm:
				target, err = strategyWarm(s.cfg, selector, s.local.RunningModels())
			case config.SelectorStrategySpillover:
				var peerAvail func(string) bool
				if inspector, ok := s.peer.(router.PeerInspector); ok {
					peerAvail = inspector.IsModelAvailable
				}
				var stickyKey string
				if selector.Settings.Sticky {
					stickyKey = extractStickyKey(r)
				}
				target, err = strategySpilloverWithOptions(model, spillovers, s.local.RunningModels(), peerAvail, stickyKey)
			case config.SelectorStrategyFit:
				target, err = strategyFit(r.Context(), s.cfg, selector, s.local)
				if errors.Is(err, errNoFit) {
					swaputil.SendResponse(w, r, http.StatusTooManyRequests, err.Error())
					return
				}
			default:
				err = fmt.Errorf("unknown selector strategy %q", selector.Strategy)
			}
			if err != nil {
				swaputil.SendResponse(w, r, http.StatusServiceUnavailable, err.Error())
				return
			}

			updated, err := swaputil.ReplaceRequestModel(r, model, target)
			if err != nil {
				if selector.Strategy == config.SelectorStrategySpillover {
					spillovers.release(model, target)
				}
				swaputil.SendResponse(w, r, http.StatusBadRequest, err.Error())
				return
			}

			s.logs.ProxyLogs.Debugf("selector: id=%s target=%s", model, target)

			if selector.Strategy == config.SelectorStrategySpillover {
				modelConfig, _, local := s.cfg.FindConfig(target)
				if local && modelConfig.Compat.IgnoreWebsockets && swaputil.IsWebSocketUpgrade(updated) {
					// strategySpillover reserves while choosing. Release immediately
					// so a long-lived ignored websocket does not affect later choices.
					spillovers.release(model, target)
				} else {
					defer spillovers.release(model, target)
				}
			}
			next.ServeHTTP(w, withSelectorContext(updated, model))
		})
	}
}

func strategyPin(selector config.SelectorConfig) (string, error) {
	if len(selector.Targets) == 0 {
		return "", fmt.Errorf("selector has no targets")
	}
	return selector.Targets[0], nil
}

func strategyWarm(cfg config.Config, selector config.SelectorConfig, running map[string]process.ProcessState) (string, error) {
	if len(selector.Targets) == 0 {
		return "", fmt.Errorf("selector has no targets")
	}

	for _, target := range selector.Targets {
		modelID, _ := cfg.RealModelName(target)
		if running[modelID] == process.StateReady {
			return target, nil
		}
	}
	for _, target := range selector.Targets {
		modelID, _ := cfg.RealModelName(target)
		if running[modelID] == process.StateStarting {
			return target, nil
		}
	}
	return selector.Targets[0], nil
}

func strategySpillover(selectorID string, tracker *selectorSpilloverTracker, running map[string]process.ProcessState) (string, error) {
	return strategySpilloverWithOptions(selectorID, tracker, running, nil, "")
}

func strategySpilloverWithOptions(
	selectorID string,
	tracker *selectorSpilloverTracker,
	running map[string]process.ProcessState,
	peerAvailable func(string) bool,
	stickyKey string,
) (string, error) {
	if tracker == nil || tracker.states[selectorID] == nil {
		return "", fmt.Errorf("spillover selector %q is not configured", selectorID)
	}
	state := tracker.states[selectorID]
	state.mu.Lock()
	defer state.mu.Unlock()

	active := make([]spilloverTarget, 0, len(state.targets))
	cold := make([]spilloverTarget, 0, len(state.targets))
	eligible := make(map[string]spilloverTarget, len(state.targets))
	for _, target := range state.targets {
		if !target.local {
			if peerAvailable != nil && !peerAvailable(target.modelID) {
				continue
			}
			eligible[target.modelID] = target
			if state.inflight[target.modelID] > 0 {
				active = append(active, target)
			} else {
				cold = append(cold, target)
			}
			continue
		}

		processState, runningNow := running[target.modelID]
		switch {
		case processState == process.StateStopping || processState == process.StateShutdown:
			continue
		case processState == process.StateReady || processState == process.StateStarting:
			eligible[target.modelID] = target
			active = append(active, target)
		case state.inflight[target.modelID] > 0:
			eligible[target.modelID] = target
			active = append(active, target)
		case !runningNow || processState == process.StateStopped:
			eligible[target.modelID] = target
			cold = append(cold, target)
		}
	}

	now := time.Now()
	if state.sticky && stickyKey != "" {
		if entry, ok := state.stickyMap[stickyKey]; ok {
			if now.Before(entry.expiresAt) {
				if pinned, ok := eligible[entry.targetModelID]; ok {
					state.stickyMap[stickyKey] = stickyEntry{
						targetModelID: pinned.modelID,
						expiresAt:     now.Add(state.stickyTTL),
					}
					return state.reserve(pinned), nil
				}
			} else {
				delete(state.stickyMap, stickyKey)
			}
		}
	}

	var chosen spilloverTarget
	switch {
	case len(active) == 0:
		if len(cold) == 0 {
			return "", fmt.Errorf("selector %q has no available spillover targets", selectorID)
		}
		chosen = cold[0]
	case state.minimum(active) < state.spillover:
		chosen = state.pickLeastBusy(active)
	case len(cold) > 0:
		chosen = cold[0]
	default:
		chosen = state.pickLeastBusy(active)
	}

	if state.sticky && stickyKey != "" {
		state.bindSticky(stickyKey, chosen.modelID, now)
	}
	return state.reserve(chosen), nil
}

func (s *selectorSpilloverState) bindSticky(key, targetModelID string, now time.Time) {
	if s.stickyMap == nil {
		s.stickyMap = make(map[string]stickyEntry)
	}
	if len(s.stickyMap) >= maxStickyEntries {
		for k, v := range s.stickyMap {
			if !now.Before(v.expiresAt) {
				delete(s.stickyMap, k)
			}
		}
		if len(s.stickyMap) >= maxStickyEntries {
			// Evict oldest expiring entry to keep memory strictly bounded.
			var oldestKey string
			var oldestTime time.Time
			for k, v := range s.stickyMap {
				if oldestKey == "" || v.expiresAt.Before(oldestTime) {
					oldestKey = k
					oldestTime = v.expiresAt
				}
			}
			if oldestKey != "" {
				delete(s.stickyMap, oldestKey)
			}
		}
	}
	s.stickyMap[key] = stickyEntry{
		targetModelID: targetModelID,
		expiresAt:     now.Add(s.stickyTTL),
	}
}

func (s *selectorSpilloverState) reserve(target spilloverTarget) string {
	s.inflight[target.modelID]++
	return target.target
}

func (s *selectorSpilloverState) pickLeastBusy(targets []spilloverTarget) spilloverTarget {
	minimum := s.minimum(targets)
	tied := make([]spilloverTarget, 0, len(targets))
	for _, target := range targets {
		if s.inflight[target.modelID] == minimum {
			tied = append(tied, target)
		}
	}
	target := tied[s.rr%uint64(len(tied))]
	s.rr++
	return target
}

func (s *selectorSpilloverState) minimum(targets []spilloverTarget) int {
	minimum := -1
	for _, target := range targets {
		if count := s.inflight[target.modelID]; minimum < 0 || count < minimum {
			minimum = count
		}
	}
	return minimum
}

// extractStickyKey derives a session affinity key for prefix-cache-preserving
// routing. Explicit session headers/fields win; otherwise it hashes the stable
// conversation prefix (system/developer instructions + first user turn) from
// JSON request bodies so multi-turn chats stick to the same host without
// requiring client-side headers.
func extractStickyKey(r *http.Request) string {
	for _, hdr := range []string{"X-Session-Id", "X-Affinity-Key", "X-Bf-Session-Id"} {
		if v := strings.TrimSpace(r.Header.Get(hdr)); v != "" {
			return "hdr:" + v
		}
	}

	if r.Method == http.MethodGet || r.Body == nil {
		return ""
	}
	if !strings.Contains(strings.ToLower(r.Header.Get("Content-Type")), "application/json") {
		return ""
	}

	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		return ""
	}
	r.Body = io.NopCloser(bytes.NewReader(bodyBytes))

	for _, field := range []string{"prompt_cache_key", "session_id", "conversation_id"} {
		if res := gjson.GetBytes(bodyBytes, field); res.Exists() && res.Type == gjson.String {
			if v := strings.TrimSpace(res.String()); v != "" {
				return "key:" + v
			}
		}
	}

	h := sha256.New()
	wrote := false
	writeCapped := func(label, raw string) {
		if raw == "" {
			return
		}
		if len(raw) > maxStickyHashFieldSize {
			raw = raw[:maxStickyHashFieldSize]
		}
		h.Write([]byte(label))
		h.Write([]byte{0})
		h.Write([]byte(raw))
		h.Write([]byte{0})
		wrote = true
	}

	if sys := gjson.GetBytes(bodyBytes, "system"); sys.Exists() {
		writeCapped("system", sys.Raw)
	}
	if inst := gjson.GetBytes(bodyBytes, "instructions"); inst.Exists() {
		writeCapped("instructions", inst.Raw)
	}

	hashMessageArray := func(arr gjson.Result) {
		arr.ForEach(func(_, item gjson.Result) bool {
			role := strings.ToLower(item.Get("role").String())
			if role == "system" || role == "developer" {
				writeCapped("msg:"+role, item.Raw)
				return true
			}
			writeCapped("msg:first", item.Raw)
			return false // stop after first non-system turn so Turn 1..N share the same hash
		})
	}

	if msgs := gjson.GetBytes(bodyBytes, "messages"); msgs.IsArray() {
		hashMessageArray(msgs)
	} else if inp := gjson.GetBytes(bodyBytes, "input"); inp.Exists() {
		if inp.IsArray() {
			hashMessageArray(inp)
		} else {
			writeCapped("input", inp.Raw)
		}
	} else if prompt := gjson.GetBytes(bodyBytes, "prompt"); prompt.Exists() {
		writeCapped("prompt", prompt.Raw)
	}

	if !wrote {
		return ""
	}
	sum := h.Sum(nil)
	return "pfx:" + hex.EncodeToString(sum[:16])
}

// errNoFit is returned by strategyFit when no_evict leaves no target. The
// selector answers 429 so the client can retry once capacity frees up.
var errNoFit = errors.New("no selector target fits without evicting a running model")

// fitWarmth ranks process states for strategyFit: ready, then starting, then
// everything else (cold).
func fitWarmth(state process.ProcessState) int {
	switch state {
	case process.StateReady:
		return 0
	case process.StateStarting:
		return 1
	default:
		return 2
	}
}

// strategyFit asks the router what each target would evict right now and picks
// the cheapest: lowest total evict_cost, then fewest models stopped, then
// ready over starting over cold, then earliest in targets. With no_evict, any
// target that would stop a model is skipped.
func strategyFit(ctx context.Context, cfg config.Config, selector config.SelectorConfig, local router.LocalRouter) (string, error) {
	if len(selector.Targets) == 0 {
		return "", fmt.Errorf("selector has no targets")
	}
	modelIDs := make([]string, len(selector.Targets))
	for i, target := range selector.Targets {
		modelIDs[i], _ = cfg.RealModelName(target)
	}
	evictions, err := local.Evictions(ctx, modelIDs...)
	if err != nil {
		return "", err
	}

	best := -1
	var bestEviction router.Eviction
	for i, modelID := range modelIDs {
		eviction, ok := evictions[modelID]
		if !ok {
			continue
		}
		if selector.Settings.NoEvict && len(eviction.Models) > 0 {
			continue
		}
		if best >= 0 && cmp.Or(
			cmp.Compare(eviction.Cost, bestEviction.Cost),
			cmp.Compare(len(eviction.Models), len(bestEviction.Models)),
			cmp.Compare(fitWarmth(eviction.State), fitWarmth(bestEviction.State)),
		) >= 0 {
			continue
		}
		best, bestEviction = i, eviction
	}
	if best < 0 {
		if selector.Settings.NoEvict {
			return "", errNoFit
		}
		return "", fmt.Errorf("no selector target is available")
	}
	return selector.Targets[best], nil
}
