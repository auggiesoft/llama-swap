package server

import (
	"testing"
	"time"
)

func TestHasGeneratedToken(t *testing.T) {
	cases := map[string]bool{
		`data: {"choices":[{"delta":{"role":"assistant","content":""}}]}`:         false,
		`data: {"choices":[{"delta":{"role":"assistant"}}]}`:                      false,
		`data: {"choices":[{"delta":{"content":"Hi"}}]}`:                          true,
		`data: {"choices":[{"delta":{"reasoning":"The user"}}]}`:                  true,
		`data: {"choices":[{"delta":{"reasoning_content":"x"}}]}`:                 true,
		`data: {"choices":[{"delta":{"content":"","reasoning":"a"}}]}`:            true,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1"}]}}]}`:    true,
		`data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3}}`: false,
		`data: {"choices":[{"delta":{"content":"","tool_calls":[]}}]}`:            false,
	}
	for in, want := range cases {
		if got := hasGeneratedToken([]byte(in)); got != want {
			t.Errorf("hasGeneratedToken(%s) = %v, want %v", in, got, want)
		}
	}
}

func TestStreamTimingRates(t *testing.T) {
	h := time.Unix(1000, 0)
	first := h.Add(2 * time.Second)
	end := first.Add(4 * time.Second)

	// 10,000 input of which 2,000 cached over 2 s prefill; 401 output, 400 after the first over 4 s.
	pp, tp := streamTimingRates(h, first, end, 10000, 2000, 401)
	if pp != 4000 || tp != 100 {
		t.Fatalf("got pp=%v tp=%v, want 4000/100", pp, tp)
	}
	// cached unknown (-1) counts as 0
	if pp, _ := streamTimingRates(h, first, end, 10000, -1, 401); pp != 5000 {
		t.Fatalf("cached -1: pp=%v want 5000", pp)
	}
	// missing timestamps -> unknown
	if pp, tp := streamTimingRates(time.Time{}, first, end, 10, 0, 10); pp != -1 || tp != -1 {
		t.Fatalf("no header: %v %v", pp, tp)
	}
	if pp, tp := streamTimingRates(h, time.Time{}, end, 10, 0, 10); pp != -1 || tp != -1 {
		t.Fatalf("no first token: %v %v", pp, tp)
	}
	// fully cached prompt -> prompt rate unknown, decode still measured
	if pp, tp := streamTimingRates(h, first, end, 100, 100, 401); pp != -1 || tp != 100 {
		t.Fatalf("all cached: %v %v", pp, tp)
	}
	// single output token -> decode rate unknown
	if _, tp := streamTimingRates(h, first, end, 100, 0, 1); tp != -1 {
		t.Fatalf("one token: %v", tp)
	}
}
