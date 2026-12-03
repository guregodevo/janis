//go:build ggml

package llm

import (
	"testing"

	"github.com/guregodevo/janis/ggml"
)

// REPLIES DRAWN ON THE DEVICE ARE THE REPLIES DRAWN ON THE HOST
// (JANIS_GGML_GPU_SAMPLE=1).
//
// Six prompts sampled together at temperature 1, top-p 0.95, top-k 20, the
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
	opts := Options{Temp: 1, TopP: 0.95, TopK: 20, MaxTokens: 48, Seed: 42}
	out := map[bool][]string{}
	steps := 0
	for _, on := range []bool{false, true} {
		t.Run(map[bool]string{false: "host", true: "device"}[on], func(t *testing.T) {
			defer ggml.SetGPUSample(ggml.SetGPUSample(on))
			before := ggml.SampledSteps()
			e := batchEngine(t, len(prompts))
			out[on] = decodeTogether(t, e, prompts, opts)
			if on {
				steps = ggml.SampledSteps() - before
			}
		})
	}
	if steps == 0 {
		t.Fatalf("no step drew on the device: the patch is not in, or the steps were not replayed")
	}
	for i := range prompts {
		if out[false][i] != out[true][i] {
			t.Errorf("prompt %d: on the device %q, on the host %q", i, out[true][i], out[false][i])
		}
	}
	t.Logf("%d steps drew on the device; prompt 0: %q", steps, out[true][0])
}
