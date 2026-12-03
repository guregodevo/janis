package llm

import (
	"fmt"
	"os"
	"runtime"
	"runtime/pprof"
	"testing"
	"time"
)

// WHERE A BATCHED STEP'S HOST TIME GOES.
//
// 20 replies on JANIS_BATCH_MODEL, sampled as the 27B samples by default
// (temperature 1, top-p 0.95, top-k 20: the candidates path), their text
// streamed as the server streams it, stepped together as the server's loop
// steps them: after 50 steps, a CPU profile at 1 kHz of 300 more, written
// to JANIS_STEP_PROF, and the wall time a step.
//
//	JANIS_STEP_PROF=/root/step.prof JANIS_BATCH_E2E=1 JANIS_BATCH_MODEL=Qwen3.8-27B-4bit go test -tags ggml . -run HostTimeGoes -v
func TestWhereABatchedStepsHostTimeGoes(t *testing.T) {
	path := os.Getenv("JANIS_STEP_PROF")
	if path == "" {
		t.Skip("set JANIS_STEP_PROF=path to run")
	}
	const n, warm, steps = 20, 50, 300
	e := batchEngine(t, n)
	var live []Reply
	streamed := 0
	for i := 0; i < n; i++ {
		msgs := userPrompt(fmt.Sprintf("Request %d. Write a very long, detailed story about a lighthouse keeper. Do not stop early.", i))
		r, err := e.BeginChat(msgs, Options{Temp: 1, TopP: 0.95, TopK: 20, MaxTokens: warm + steps + 50}, func(s string) { streamed += len(s) })
		if err != nil || r == nil || r.Done() {
			t.Fatalf("BeginChat %d: %v %v", i, r, err)
		}
		live = append(live, r)
	}
	for i := 0; i < warm; i++ {
		e.StepChats(live)
	}
	out, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	runtime.SetCPUProfileRate(1000)
	if err := pprof.StartCPUProfile(out); err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	for i := 0; i < steps; i++ {
		e.StepChats(live)
	}
	wall := time.Since(t0)
	pprof.StopCPUProfile()
	for _, r := range live {
		if r.Done() {
			t.Fatalf("a reply ended within %d steps: the profile has a row change in it", warm+steps)
		}
		e.FinishChat(r)
	}
	t.Logf("%d steps of %d rows: %.2f ms a step; %d bytes of text streamed", steps, n, float64(wall.Microseconds())/1000/steps, streamed)
}
