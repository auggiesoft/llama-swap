package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/process"
)

func TestServer_OllamaEmbed(t *testing.T) {
	local := newStubRouter([]string{"embedder"}, "")
	local.serveHTTP = func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/embeddings" {
			t.Errorf("upstream path = %q, want /v1/embeddings", r.URL.Path)
		}
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Model          string   `json:"model"`
			Input          []string `json:"input"`
			EncodingFormat string   `json:"encoding_format"`
		}
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatalf("upstream body decode: %v (body=%s)", err, body)
		}
		if req.Model != "embedder" || len(req.Input) != 2 || req.EncodingFormat != "float" {
			t.Errorf("unexpected upstream request: %s", body)
		}
		w.Header().Set("Content-Type", "application/json")
		// out of order on purpose: the adapter must sort by index
		w.Write([]byte(`{"model":"embedder","data":[
			{"index":1,"embedding":[0.3,0.4]},
			{"index":0,"embedding":[0.1,0.2]}
		],"usage":{"prompt_tokens":7}}`))
	}
	s := newTestServer(local, newStubRouter(nil, ""))

	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/embed",
		strings.NewReader(`{"model":"embedder","input":["hello","world"],"truncate":true,"options":{"num_ctx":8192}}`))
	req.Header.Set("Content-Type", "application/json")
	s.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d body=%s", w.Code, w.Body.String())
	}
	var resp struct {
		Model           string      `json:"model"`
		Embeddings      [][]float32 `json:"embeddings"`
		PromptEvalCount int         `json:"prompt_eval_count"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if resp.Model != "embedder" || resp.PromptEvalCount != 7 {
		t.Errorf("model=%q prompt_eval_count=%d", resp.Model, resp.PromptEvalCount)
	}
	if len(resp.Embeddings) != 2 || resp.Embeddings[0][0] != 0.1 || resp.Embeddings[1][0] != 0.3 {
		t.Errorf("embeddings not sorted by index: %v", resp.Embeddings)
	}
}

func TestServer_OllamaEmbed_StringInput(t *testing.T) {
	local := newStubRouter([]string{"embedder"}, "")
	local.serveHTTP = func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Input string `json:"input"`
		}
		if err := json.Unmarshal(body, &req); err != nil || req.Input != "hello" {
			t.Errorf("string input not passed through: %s", body)
		}
		w.Write([]byte(`{"data":[{"index":0,"embedding":[0.5]}],"usage":{"prompt_tokens":1}}`))
	}
	s := newTestServer(local, newStubRouter(nil, ""))

	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/embed",
		strings.NewReader(`{"model":"embedder","input":"hello"}`))
	req.Header.Set("Content-Type", "application/json")
	s.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d body=%s", w.Code, w.Body.String())
	}
	var resp struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v", err)
	}
	// upstream omitted model; the adapter falls back to the request's model
	if resp.Model != "embedder" {
		t.Errorf("model = %q, want fallback to request model", resp.Model)
	}
}

func TestServer_OllamaEmbed_UpstreamError(t *testing.T) {
	local := newStubRouter([]string{"embedder"}, "")
	local.serveHTTP = func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		w.Write([]byte(`{"error":"loading model"}`))
	}
	s := newTestServer(local, newStubRouter(nil, ""))

	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/embed",
		strings.NewReader(`{"model":"embedder","input":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	s.ServeHTTP(w, req)

	if w.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want upstream 503 passed through", w.Code)
	}
	if !strings.Contains(w.Body.String(), "loading model") {
		t.Errorf("upstream error body not passed through: %s", w.Body.String())
	}
}

func TestServer_OllamaEmbed_BadRequest(t *testing.T) {
	s := newTestServer(newStubRouter([]string{"embedder"}, ""), newStubRouter(nil, ""))

	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/embed",
		strings.NewReader(`{"model":"embedder"}`)) // no input
	req.Header.Set("Content-Type", "application/json")
	s.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400 for missing input", w.Code)
	}
}

func TestServer_OllamaPs(t *testing.T) {
	local := newStubRouter([]string{"embedder", "chat", "bare"}, "")
	local.running = map[string]process.ProcessState{
		"embedder": process.StateReady,
		"chat":     process.StateReady,
		"bare":     process.StateReady,
	}
	s := newTestServer(local, newStubRouter(nil, ""))
	s.cfg = config.Config{
		Models: map[string]config.ModelConfig{
			"embedder": {VRAM: map[string]int{"gpu": 1052}},
			"chat":     {VRAM: map[string]int{"gpu0": 17732, "gpu1": 19652, "ram": 2048}},
			"bare":     {},
		},
	}

	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/ps", nil))

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d", w.Code)
	}
	var resp struct {
		Models []ollamaPsModel `json:"models"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(resp.Models) != 3 {
		t.Fatalf("len(models) = %d, want 3", len(resp.Models))
	}
	byName := map[string]ollamaPsModel{}
	for _, m := range resp.Models {
		byName[m.Name] = m
	}
	if got := byName["embedder"].SizeVRAM; got != 1052*mibBytes {
		t.Errorf("embedder size_vram = %d, want %d", got, 1052*mibBytes)
	}
	if got := byName["chat"].SizeVRAM; got != (17732+19652)*mibBytes {
		t.Errorf("chat size_vram = %d (ram must not count)", got)
	}
	if got := byName["chat"].Size; got != (17732+19652+2048)*mibBytes {
		t.Errorf("chat size = %d (ram must count)", got)
	}
	if byName["bare"].SizeVRAM != 0 {
		t.Errorf("bare size_vram = %d, want 0", byName["bare"].SizeVRAM)
	}
}
