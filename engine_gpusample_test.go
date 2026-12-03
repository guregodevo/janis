//go:build ggml

package llm

import (
	"fmt"
	"testing"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/ggml"
)

// REPLIES DRAWN ON THE DEVICE ARE THE REPLIES DRAWN ON THE HOST
// (JANIS_GGML_GPU_SAMPLE=1).
//
// Six prompts sampled together at temperature 1, top-p 0.95, top-k 20, up to
// 300 tokens (past a bucket of the recorded steps, some ending early), the
// penalty's window of 64, one seed: once each row's token drawn on the host
// from its candidates, once on the device. The draws follow the seed and
// the position the same way on both, so the replies are the same; the
// device's steps are counted, so a pass cannot be the host's path twice.
//
//	JANIS_BATCH_E2E=1 go test -tags ggml . -run DrawnOnTheDevice -v
func TestRepliesDrawnOnTheDeviceAreTheRepliesDrawnOnTheHost(t *testing.T) {
	prompts := [][]Message{
		userPrompt("Name three prime numbers and say why each is prime."),
		userPrompt("Write two sentences about the sea."),
		userPrompt("What is 12 times 12? Explain how you got it."),
		userPrompt("Describe a lighthouse at night."),
		userPrompt("List four colours and one thing of each colour."),
		userPrompt("Tell a very short story about a cat and a clock."),
	}
	opts := Options{Temp: 1, TopP: 0.95, TopK: 20, MaxTokens: 300, Seed: 42}
	arms := []struct {
		name         string
		sample, pipe bool
	}{{"host", false, false}, {"device", true, false}, {"device, launched ahead", true, true}}
	out := map[string][]string{}
	steps := map[string]int{}
	for _, a := range arms {
		t.Run(a.name, func(t *testing.T) {
			defer ggml.SetGPUSample(ggml.SetGPUSample(a.sample))
			old := engine.GPUPipe
			engine.GPUPipe = a.pipe
			defer func() { engine.GPUPipe = old }()
			before := ggml.SampledSteps()
			e := batchEngine(t, len(prompts))
			out[a.name] = decodeTogether(t, e, prompts, opts)
			steps[a.name] = ggml.SampledSteps() - before
			// A session holds in its caches its tokens, or all but the
			// last when no step read it: never more.
			for i, s := range e.slots {
				if s == nil || len(s.Caches) == 0 {
					continue
				}
				if n, ids := s.Caches[0].Len(), len(s.IDs); n > ids || n < ids-1 {
					t.Errorf("slot %d holds %d tokens in its caches for %d tokens", i, n, ids)
				}
			}
		})
	}
	for _, a := range arms[1:] {
		if steps[a.name] == 0 {
			t.Fatalf("%s: no step drew on the device: the patch is not in, or the steps were not replayed", a.name)
		}
		for i := range prompts {
			if out[a.name][i] != out["host"][i] {
				t.Errorf("prompt %d: %s %q, on the host %q", i, a.name, out[a.name][i], out["host"][i])
			}
		}
	}
	t.Logf("steps drawn on the device %v; prompt 0: %q", steps, out["device, launched ahead"][0])
}

// TWENTY REPLIES LAUNCHED AHEAD FINISH AS THE HOST'S DO: the server's burst
// on the engine (r93b: janis aborted finishing a reply, its row's stacked
// state freed). 20 prompts of different lengths, up to 600 tokens, rows
// ending one after another, finished as the server finishes them: the
// replies the host draws, and no crash.
//
//	JANIS_BATCH_E2E=1 go test -tags ggml . -run TwentyReplies -v
func TestTwentyRepliesLaunchedAheadFinishAsTheHostsDo(t *testing.T) {
	var prompts [][]Message
	for i := 0; i < 20; i++ {
		prompts = append(prompts, userPrompt(fmt.Sprintf("Request %d. Write %d sentences about the sea and a lighthouse.", i, 2+i%9)))
	}
	opts := Options{Temp: 1, TopP: 0.95, TopK: 20, MaxTokens: 600, Seed: 7}
	arms := []struct {
		name         string
		sample, pipe bool
	}{{"host", false, false}, {"device", true, false}, {"launched ahead", true, true}}
	out := map[string][]string{}
	for _, a := range arms {
		t.Run(a.name, func(t *testing.T) {
			defer ggml.SetGPUSample(ggml.SetGPUSample(a.sample))
			old := engine.GPUPipe
			engine.GPUPipe = a.pipe
			defer func() { engine.GPUPipe = old }()
			e := batchEngine(t, len(prompts))
			out[a.name] = decodeTogether(t, e, prompts, opts)
			if host := out["host"]; host != nil && a.name != "host" {
				for i := range prompts {
					got, want := out[a.name][i], host[i]
					at := 0
					for at < len(got) && at < len(want) && got[at] == want[at] {
						at++
					}
					if at < len(got) || at < len(want) {
						t.Logf("%s, prompt %d parts at token %d", a.name, i, len(e.tok.Encode(want[:at])))
					}
				}
			}
		})
	}
	for _, a := range arms[1:] {
		for i := range prompts {
			got, want := out[a.name][i], out["host"][i]
			if got != want {
				at := 0
				for at < len(got) && at < len(want) && got[at] == want[at] {
					at++
				}
				t.Errorf("%s, prompt %d: %d bytes, the host %d, parting at byte %d: %q / %q", a.name, i, len(got), len(want), at,
					got[max(0, at-20):min(len(got), at+20)], want[max(0, at-20):min(len(want), at+20)])
			}
		}
	}
}
