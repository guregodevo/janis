package qwen35

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/qwen"
)

// passMarkTurns is a conversation's first turn, then a second prompt that
// parts from it one token short of the first prompt's end, as on sets
// JANIS_PASS_MARK: how many forwards read the first prompt, the second
// prompt's tokens forwarded, the reply, the second prompt's logits, the
// first prompt's and the session's marks.
func passMarkTurns(b engine.Backend, m *Model, n int, on bool) (forwards, second int, reply []int32, logits, firstLogits []float32, marks string) {
	defer qwen.SetPassMark(qwen.SetPassMark(on))
	first := make([]int32, n)
	for i := range first {
		first[i] = int32(1000 + (i*37)%5000)
	}
	next := append(append([]int32{}, first[:n-1]...), 9707, 11, 1879)
	s := m.NewSession()
	f := s.Forward
	var tokens []int
	s.Forward = func(b engine.Backend, x engine.Tensor, k, offset int, caches []qwen.LayerCache) engine.Tensor {
		if offset < n {
			forwards++ // a forward of the first prompt's rows; the reply's steps come after
		}
		tokens = append(tokens, k)
		out := f(b, x, k, offset, caches)
		if offset+k == n && firstLogits == nil {
			firstLogits = b.Floats(out)
		}
		return out
	}
	reply = s.Generate(b, first, 4, qwen.SampleParams{})
	tokens = nil
	logits = s.Prefill(b, next, nil)
	for _, k := range tokens {
		second += k
	}
	return forwards, second, reply, logits, firstLogits, fmt.Sprint(s.Marks())
}

// checkPassMark: the mark kept inside the prompt's forward saves that
// forward and gives the next turn what the mark of a forward of its own
// gave.
func checkPassMark(t *testing.T, b engine.Backend, m *Model) {
	t.Helper()
	for _, n := range []int{20, 100, 300} {
		offF, offSecond, offReply, offLogits, offFirst, offMarks := passMarkTurns(b, m, n, false)
		onF, onSecond, onReply, onLogits, onFirst, onMarks := passMarkTurns(b, m, n, true)
		if onF != offF-1 {
			t.Fatalf("%d tokens: the first prompt took %d forwards with the mark inside, %d without; want one fewer", n, onF, offF)
		}
		if onSecond != 3 || offSecond != 3 || onMarks != offMarks {
			t.Fatalf("%d tokens: the second prompt forwarded %d tokens (%d without), marks %s (%s without); want 3 from the mark at %d", n, onSecond, offSecond, onMarks, offMarks, n-1)
		}
		kl := passMarkKL(offLogits, onLogits)
		top, offTop := passMarkTop(onLogits), passMarkTop(offLogits)
		if kl > 0.02 || (top != offTop && math.Abs(float64(offLogits[top]-offLogits[offTop])) > 0.05) {
			t.Fatalf("%d tokens: the second prompt's next token from the mark kept inside, KL %.3g, top %d (%d without)", n, kl, top, offTop)
		}
		// The prompt's last token is now a row of the prompt's forward,
		// not a forward of its own: the same up to rounding.
		firstKL := passMarkKL(offFirst, onFirst)
		ft, offFt := passMarkTop(onFirst), passMarkTop(offFirst)
		if firstKL > 0.02 || (ft != offFt && math.Abs(float64(offFirst[ft]-offFirst[offFt])) > 0.05) {
			t.Fatalf("%d tokens: the first prompt's next token, KL %.3g, top %d (%d without)", n, firstKL, ft, offFt)
		}
		t.Logf("%d tokens: %d forwards → %d; first prompt KL %.3g, top %d / %d, reply %v / %v; second prompt from the mark, KL %.3g, top %d / %d", n, offF, onF, firstKL, offFt, ft, offReply, onReply, kl, offTop, top)
	}
}

func passMarkKL(p, q []float32) float64 {
	sm := func(v []float32) []float64 {
		mx := math.Inf(-1)
		for _, x := range v {
			mx = math.Max(mx, float64(x))
		}
		out, sum := make([]float64, len(v)), 0.0
		for i, x := range v {
			out[i] = math.Exp(float64(x) - mx)
			sum += out[i]
		}
		for i := range out {
			out[i] /= sum
		}
		return out
	}
	pp, qq := sm(p), sm(q)
	kl := 0.0
	for i := range pp {
		if pp[i] > 0 && qq[i] > 0 {
			kl += pp[i] * math.Log(pp[i]/qq[i])
		}
	}
	return kl
}

func passMarkTop(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
