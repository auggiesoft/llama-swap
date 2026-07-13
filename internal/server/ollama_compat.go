package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"sort"
	"strings"
)

// This file implements a minimal Ollama compatibility shim so Ollama-native
// clients (e.g. Project NOMAD, LibreChat) can talk to llama-swap without a
// per-request fallback round trip:
//
//   - POST /api/embed  → translated to /v1/embeddings and back
//   - GET  /api/ps     → running models with size_vram from each model's
//     declared `vram` map (budget router metadata)
//
// /api/tags is deliberately NOT implemented: clients commonly use it to sniff
// whether the server is a real Ollama and then enable Ollama-only behavior
// (pulls, keep_alive unload hints) that llama-swap does not support. Clients
// fall back to /v1/models on its 404.

// ollamaEmbedRequest is the subset of Ollama's /api/embed body we translate.
// Input may be a string or an array of strings; both are legal for
// /v1/embeddings so it is passed through untouched.
type ollamaEmbedRequest struct {
	Model string          `json:"model"`
	Input json.RawMessage `json:"input"`
}

// openaiEmbeddingResponse is the subset of an /v1/embeddings response needed
// to build the Ollama reply.
type openaiEmbeddingResponse struct {
	Data []struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
	Model string `json:"model"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
}

// bufferedResponseWriter captures a downstream handler's response so it can be
// translated before anything reaches the client.
type bufferedResponseWriter struct {
	header http.Header
	body   bytes.Buffer
	status int
}

func (b *bufferedResponseWriter) Header() http.Header {
	if b.header == nil {
		b.header = make(http.Header)
	}
	return b.header
}

func (b *bufferedResponseWriter) Write(p []byte) (int, error) { return b.body.Write(p) }

func (b *bufferedResponseWriter) WriteHeader(status int) {
	if b.status == 0 {
		b.status = status
	}
}

func (b *bufferedResponseWriter) statusCode() int {
	if b.status == 0 {
		return http.StatusOK
	}
	return b.status
}

// ollamaEmbedAdapter rewrites an Ollama /api/embed request into an OpenAI
// /v1/embeddings request, dispatches it to next (the normal model-routed
// proxy), and translates the response back to Ollama's shape. It runs inside
// the model middleware chain, so the body it reads has already had model
// filters applied; only the endpoint dialect is translated here.
func ollamaEmbedAdapter(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, `{"error":"could not read request body"}`, http.StatusBadRequest)
			return
		}
		var req ollamaEmbedRequest
		if err := json.Unmarshal(body, &req); err != nil || req.Model == "" || len(req.Input) == 0 {
			http.Error(w, `{"error":"invalid /api/embed request: model and input are required"}`, http.StatusBadRequest)
			return
		}

		oaBody, err := json.Marshal(map[string]any{
			"model":           req.Model,
			"input":           req.Input,
			"encoding_format": "float",
		})
		if err != nil {
			http.Error(w, `{"error":"could not build upstream request"}`, http.StatusInternalServerError)
			return
		}

		r.URL.Path = "/v1/embeddings"
		r.Body = io.NopCloser(bytes.NewReader(oaBody))
		r.ContentLength = int64(len(oaBody))
		r.Header.Set("Content-Type", "application/json")

		buf := &bufferedResponseWriter{}
		next.ServeHTTP(buf, r)

		// Pass upstream errors through untranslated so the client sees the
		// real status and message.
		if buf.statusCode() < 200 || buf.statusCode() >= 300 {
			for k, v := range buf.Header() {
				w.Header()[k] = v
			}
			w.WriteHeader(buf.statusCode())
			w.Write(buf.body.Bytes())
			return
		}

		var oaResp openaiEmbeddingResponse
		if err := json.Unmarshal(buf.body.Bytes(), &oaResp); err != nil {
			http.Error(w, `{"error":"invalid upstream /v1/embeddings response"}`, http.StatusBadGateway)
			return
		}
		sort.Slice(oaResp.Data, func(i, j int) bool { return oaResp.Data[i].Index < oaResp.Data[j].Index })
		embeddings := make([][]float32, len(oaResp.Data))
		for i, d := range oaResp.Data {
			embeddings[i] = d.Embedding
		}

		model := oaResp.Model
		if model == "" {
			model = req.Model
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{
			"model":             model,
			"embeddings":        embeddings,
			"prompt_eval_count": oaResp.Usage.PromptTokens,
		})
	})
}

// ollamaPsModel is one entry in the Ollama-style /api/ps listing.
type ollamaPsModel struct {
	Name     string `json:"name"`
	Model    string `json:"model"`
	Size     int64  `json:"size"`
	SizeVRAM int64  `json:"size_vram"`
}

const mibBytes = 1024 * 1024

// handleOllamaPs reports running models in Ollama's /api/ps shape. size_vram
// is derived from the model's declared `vram` map (MiB per device/class, see
// budget router config); keys named "ram" count toward size but not
// size_vram. Models with no vram declaration report zero sizes.
func (s *Server) handleOllamaPs(w http.ResponseWriter, r *http.Request) {
	states := s.local.RunningModels()
	models := make([]ollamaPsModel, 0, len(states))
	for id := range states {
		var vramMiB, ramMiB int64
		for key, mib := range s.cfg.Models[id].VRAM {
			if strings.EqualFold(key, "ram") {
				ramMiB += int64(mib)
			} else {
				vramMiB += int64(mib)
			}
		}
		models = append(models, ollamaPsModel{
			Name:     id,
			Model:    id,
			Size:     (vramMiB + ramMiB) * mibBytes,
			SizeVRAM: vramMiB * mibBytes,
		})
	}
	sort.Slice(models, func(i, j int) bool { return models[i].Name < models[j].Name })

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"models": models})
}
