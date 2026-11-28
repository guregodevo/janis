//go:build ggml

package inkling2

import (
	"testing"

	"github.com/guregodevo/janis/ggml"
)

// A BATCHED STEP ON GGML GIVES EACH CONVERSATION THE LOGITS OF ITS STEP
// ALONE.
//
// TestABatchedStepGivesTheLogitsOfAStepAlone on the ggml backend (the CPU
// device here, CUDA on a GPU host): from the second step on, each
// conversation's token goes through the backend's own attention over its
// caches read in place and its own convolution windows, and the batch's
// tokens through one quantized matmul a projection. With the attention's
// query and caches read in f16, as on a GPU, and in f32. Held to 2e-3 of
// the largest logit, as a chunk is held to one pass; on the CPU device the
// two are the same to the bit (measured).
func TestGGMLABatchedStepGivesTheLogitsOfAStepAlone(t *testing.T) {
	for _, f32 := range []string{"0", "1"} {
		t.Run("JANIS_GGML_REL_F32="+f32, func(t *testing.T) {
			t.Setenv("JANIS_GGML_REL_F32", f32)
			b := ggml.New()
			defer b.Close()
			m, want := loadTiny(t, b, "f32", false)
			b.PinAll()
			checkBatchSteps(t, b, m, wantTokens(t, want), 6, 2e-3)
		})
	}
}

// REPLIES DECODED TOGETHER ON GGML ARE THE REPLIES DECODED ALONE.
//
// TestRepliesDecodedTogetherAreTheRepliesDecodedAlone on the ggml backend,
// the attention read in f32: in f16 a next turn read from a mark and the
// same turn read in one pass part by more than the logits' tolerance on the
// tiny model's random weights, batched or not (TestGGMLStepsFollowOnePass).
func TestGGMLRepliesDecodedTogetherAreTheRepliesDecodedAlone(t *testing.T) {
	t.Setenv("JANIS_GGML_REL_F32", "1")
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	checkBatchGreedy(t, b, m, wantTokens(t, want), 2e-3)
}
