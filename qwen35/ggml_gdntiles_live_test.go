//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/janis/ggml"
)

// A PROMPT READ WITH THE TILED GATED DELTA NET GIVES THE KERNEL'S NEXT TOKENS
// (JANIS_GGML_GDN_TILES=6), on ggml.
//
// Three prompts of 300, 700 and 1,100 tokens are prefilled, then 16 tokens
// decoded greedily, with the kernel as it was; then again with layout 6, fed
// the same tokens. Layout 6 sums in another order, so its logits differ by
// rounding: the next-token distributions must stay within a mean KL of 1e-3
// nats and pick the same top token at all but one step a prompt.
// JANIS_BATCH_MODEL names the model (default Qwen3.5-0.8B-MLX-4bit).
//
//	JANIS_BATCH_E2E=1 JANIS_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run TiledGatedDeltaNet -v
func TestAPromptReadWithTheTiledGatedDeltaNetGivesTheKernelsNextTokens(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer ggml.SetGDNTiles(ggml.SetGDNTiles(0))
	const steps = 16
	prompt := func(n int, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32(1000 + (i*7919+seed*104729)%30000)
		}
		return ids
	}
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	run := func(layout int, p []int32, force []int32) ([]int32, [][]float32) {
		ggml.SetGDNTiles(layout)
		s := m.NewSession()
		l := s.Prefill(b, p, nil)
		var toks []int32
		var logits [][]float32
		off := len(p)
		for n := 0; n < steps; n++ {
			logits = append(logits, l)
			tok := argmax(l)
			if force != nil {
				tok = force[n]
			}
			toks = append(toks, tok)
			l = b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, off, s.Caches))
			off++
		}
		return toks, logits
	}
	softmax := func(v []float32) []float64 {
		mx := math.Inf(-1)
		for _, x := range v {
			mx = math.Max(mx, float64(x))
		}
		p, sum := make([]float64, len(v)), 0.0
		for i, x := range v {
			p[i] = math.Exp(float64(x) - mx)
			sum += p[i]
		}
		for i := range p {
			p[i] /= sum
		}
		return p
	}
	for i, n := range []int{300, 700, 1100} {
		p := prompt(n, i)
		toks, want := run(0, p, nil)
		_, got := run(6, p, toks)
		kl, worst, largest, agree := 0.0, 0.0, 0.0, 0
		for s := range want {
			pw, pg := softmax(want[s]), softmax(got[s])
			for j := range pw {
				if pw[j] > 0 && pg[j] > 0 {
					kl += pw[j] * math.Log(pw[j]/pg[j])
				}
				worst = math.Max(worst, math.Abs(float64(want[s][j]-got[s][j])))
				largest = math.Max(largest, math.Abs(float64(want[s][j])))
			}
			if argmax(want[s]) == argmax(got[s]) {
				agree++
			}
		}
		kl /= steps
		t.Logf("prompt of %d tokens: mean KL %.3g nats, max |logit diff| %.3g of %.3g, top token the same at %d of %d steps", n, kl, worst, largest, agree, steps)
		if kl > 1e-3 || agree < steps-1 {
			t.Errorf("prompt of %d tokens: mean KL %.3g, top token the same at %d of %d steps", n, kl, agree, steps)
		}
	}
}
