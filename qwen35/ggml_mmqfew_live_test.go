//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// TWENTY ROWS DECODED ON THE FEW-ROW MATMUL GIVE THE NEXT TOKENS OF MMQ, on
// CUDA with scripts/ggml-patches/mmq-few.py.
//
// Twenty prompts of 40 to 211 tokens are prefilled, then 16 steps decode
// the twenty rows together: first on MMQ (the few-row matmul off), each
// row's greedy token fed back; then on the few-row matmul, fed the same
// tokens. The few-row kernel sums in another order, so the logits differ by
// rounding: the next-token distributions must stay within a mean KL of
// 1e-3 nats and pick the same top token at all but one step a row.
// MEMDOORLLM_BATCH_MODEL names the model (default Qwen3.5-0.8B-MLX-4bit).
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run FewRowMatmul -v
func TestTwentyRowsDecodedOnTheFewRowMatmulGiveTheNextTokensOfMMQ(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	if !ggml.MMQFewPatched() {
		t.Skip("ggml-cuda without scripts/ggml-patches/mmq-few.py")
	}
	defer ggml.SetMMQFew(ggml.SetMMQFew(true))
	const rows, steps = 20, 16
	prompts := make([][]int32, rows)
	for j := range prompts {
		prompts[j] = make([]int32, 40+9*j)
		for i := range prompts[j] {
			prompts[j][i] = int32(1000 + (i*7919+j*104729)%30000)
		}
	}
	argmax := func(row []float32) int32 {
		top := 0
		for i := range row {
			if row[i] > row[top] {
				top = i
			}
		}
		return int32(top)
	}
	// decode returns each step's logits and greedy picks; fed, a step takes
	// feed's tokens instead of the picks before it. Step 0 takes the
	// prompt's own next token (the prompts are read by MMQ in both arms).
	decode := func(few bool, feed [][]int32) ([][]float32, [][]int32, []int32) {
		ggml.SetMMQFew(few)
		caches := make([][]qwen.LayerCache, rows)
		offsets := make([]int, rows)
		ids := make([]int32, rows)
		for j, p := range prompts {
			s := m.NewSession()
			ids[j] = argmax(s.Prefill(b, p, nil))
			caches[j], offsets[j] = s.Caches, len(p)
			for _, c := range s.Caches {
				b.Pin(c.Tensors()...)
			}
		}
		first := append([]int32(nil), ids...)
		var logits [][]float32
		var picks [][]int32
		for n := 0; n < steps; n++ {
			if feed != nil {
				copy(ids, feed[n])
			}
			out := b.Floats(m.ForwardBatch(b, ids, offsets, caches))
			logits = append(logits, out)
			V := len(out) / rows
			next := make([]int32, rows)
			for j := range next {
				next[j] = argmax(out[j*V : (j+1)*V])
				offsets[j]++
			}
			picks = append(picks, next)
			ids = next
		}
		return logits, picks, first
	}
	mmqLogits, mmqPicks, mmqFirst := decode(false, nil)
	// The few-row arm is fed what MMQ's steps took: the prompts' next
	// tokens, then MMQ's picks.
	feed := append([][]int32{mmqFirst}, mmqPicks[:steps-1]...)
	fewLogits, fewPicks, fewFirst := decode(true, feed)
	for j := range fewFirst {
		if fewFirst[j] != mmqFirst[j] {
			t.Fatalf("row %d: the prompt's next token is %d, then %d: a prompt is not read by MMQ in both arms", j, mmqFirst[j], fewFirst[j])
		}
	}
	sumKL, maxKL := 0.0, 0.0
	for j := 0; j < rows; j++ {
		differ := 0
		for n := 0; n < steps; n++ {
			V := len(mmqLogits[n]) / rows
			kl := klOf(mmqLogits[n][j*V:(j+1)*V], fewLogits[n][j*V:(j+1)*V])
			sumKL += kl
			maxKL = math.Max(maxKL, kl)
			if mmqPicks[n][j] != fewPicks[n][j] {
				differ++
			}
		}
		if differ > 1 {
			t.Errorf("row %d: the top token differs at %d of %d steps", j, differ, steps)
		}
	}
	mean := sumKL / float64(rows*steps)
	t.Logf("%d rows x %d steps: KL(MMQ || few-row) mean %.2e, max %.2e nats", rows, steps, mean, maxKL)
	if mean > 1e-3 {
		t.Errorf("mean KL %.2e nats, want at most 1e-3", mean)
	}
}

// klOf is KL(p || q) in nats of the softmaxes of logits p and q.
func klOf(p, q []float32) float64 {
	lse := func(v []float32) float64 {
		mx := float64(v[0])
		for _, x := range v {
			mx = math.Max(mx, float64(x))
		}
		s := 0.0
		for _, x := range v {
			s += math.Exp(float64(x) - mx)
		}
		return mx + math.Log(s)
	}
	lp, lq := lse(p), lse(q)
	kl := 0.0
	for i := range p {
		a, c := float64(p[i])-lp, float64(q[i])-lq
		kl += math.Exp(a) * (a - c)
	}
	return kl
}
