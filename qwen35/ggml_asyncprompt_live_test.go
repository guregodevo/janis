//go:build ggml

package qwen35

import (
	"fmt"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// Not a check: A PROMPT READ ON A SECOND STREAM BESIDE DECODE STEPS. 20
// conversations decode on the model's backend (recorded steps); a prompt of
// ~1,100 tokens is read on a second backend instance of the same device (its
// own CUDA stream), the model's weights shared, by a goroutine of its own,
// while the steps go on. Logs a step alone, the prompt alone, and both at
// once: the steps while the prompt is read and the prompt's time.
//
//	MEMDOORLLM_ASYNC_PROMPT_SPIKE=1 MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_BATCH_MODEL=Qwen3.8-27B-4bit go test -tags ggml ./qwen35 -run SecondStream -v
func TestAPromptReadOnASecondStreamBesideDecodeSteps(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_ASYNC_PROMPT_SPIKE") != "1" {
		t.Skip("set MEMDOORLLM_ASYNC_PROMPT_SPIKE=1 to run")
	}
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "1")
	b, m := ggmlModel(t)
	const rows = 20
	caches := make([][]qwen.LayerCache, rows)
	offsets := make([]int, rows)
	ids := make([]int32, rows)
	for j := range caches {
		s := m.NewSession()
		prompt := []int32{785, 6722, 315, 9625, 374, int32(40 + j), 1079, 264, 2632, 315, 279, 1879, 13}
		s.Prefill(b, prompt, nil)
		caches[j], offsets[j], ids[j] = s.Caches, len(prompt), 264
		for _, c := range s.Caches {
			b.Pin(c.Tensors()...)
		}
	}
	d := m.NewBatchDecoder()
	step := func() time.Duration {
		t0 := time.Now()
		d.Step(b, ids, offsets, caches)
		for j := range offsets {
			offsets[j]++
		}
		return time.Since(t0)
	}
	for i := 0; i < 4; i++ {
		step()
	}
	var alone []time.Duration
	for i := 0; i < 30; i++ {
		alone = append(alone, step())
	}

	b2 := ggml.New()
	promptIDs := func(seed int) []int32 {
		out := make([]int32, 1100)
		for i := range out {
			out[i] = int32(1000 + (i*7919+seed*104729)%30000)
		}
		return out
	}
	read := func(seed int) time.Duration {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		s := m.NewSession()
		t0 := time.Now()
		s.Prefill(b2, promptIDs(seed), nil)
		return time.Since(t0)
	}
	// The second backend's first prompt builds what it keeps (graphs, pools).
	done := make(chan time.Duration)
	go func() { done <- read(1) }()
	<-done
	go func() { done <- read(2) }()
	promptAlone := <-done

	var during []time.Duration
	go func() { done <- read(3) }()
	var promptBeside time.Duration
	for promptBeside == 0 {
		during = append(during, step())
		select {
		case promptBeside = <-done:
		default:
		}
	}
	ms := func(ds []time.Duration) string {
		s := append([]time.Duration(nil), ds...)
		sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
		sum := time.Duration(0)
		for _, x := range s {
			sum += x
		}
		return fmt.Sprintf("%d steps, mean %.1f ms, median %.1f, max %.1f", len(s), float64(sum.Microseconds())/float64(len(s))/1000,
			float64(s[len(s)/2].Microseconds())/1000, float64(s[len(s)-1].Microseconds())/1000)
	}
	t.Logf("%d rows, a step alone: %s", rows, ms(alone))
	t.Logf("a ~1,100-token prompt alone on the second stream: %.1f ms", float64(promptAlone.Microseconds())/1000)
	t.Logf("both at once: the prompt %.1f ms; the steps meanwhile: %s", float64(promptBeside.Microseconds())/1000, ms(during))
	d.Settle()
}
