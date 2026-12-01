package qwen

import (
	"math/rand"
	"sort"
	"testing"
)

// A ROW'S CANDIDATES DRAW THE TOKEN ITS LOGITS DRAW.
//
// sampleCandidates over a row's K+64 most likely tokens, given in any
// order, draws what sampleToken draws over every logit, at top-k K, with
// and without a repetition penalty over the last 64 tokens: the same random
// source, the same top-k, ties broken by the lower id.
func TestARowsCandidatesDrawTheTokenItsLogitsDraw(t *testing.T) {
	const V, K = 5000, 20
	src := rand.New(rand.NewSource(3))
	for trial := 0; trial < 400; trial++ {
		logits := make([]float32, V)
		for i := range logits {
			logits[i] = float32(src.NormFloat64() * 3)
		}
		if trial%4 == 0 {
			// Ties at the top: the order between them is the lower id.
			for i := 0; i < 8; i++ {
				logits[src.Intn(V)] = 9
			}
		}
		ids := make([]int32, V)
		for i := range ids {
			ids[i] = int32(i)
		}
		sort.Slice(ids, func(a, b int) bool { return logits[ids[a]] > logits[ids[b]] })
		recent := make([]int32, 100)
		for i := range recent {
			recent[i] = ids[src.Intn(60)] // tokens near the top, penalized
		}
		cand := append([]int32(nil), ids[:K+64]...)
		src.Shuffle(len(cand), func(a, b int) { cand[a], cand[b] = cand[b], cand[a] })
		vals := make([]float32, len(cand))
		for i, id := range cand {
			vals[i] = logits[id]
		}
		p := SampleParams{Temp: 0.7 + float32(trial%3)*0.3, TopK: K, TopP: 0.95}
		if trial%2 == 1 {
			p.RepeatPenalty, p.RepeatLastN = 1.1+float32(trial%5)*0.4, 64
		}
		seed := int64(1000 + trial)
		want := sampleToken(append([]float32(nil), logits...), p, rand.New(rand.NewSource(seed)), recent)
		got := sampleCandidates(cand, vals, p, rand.New(rand.NewSource(seed)), recent)
		if got != want {
			t.Fatalf("trial %d: candidates drew %d, every logit %d", trial, got, want)
		}
	}
}
