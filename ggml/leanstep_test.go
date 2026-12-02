//go:build ggml

package ggml

import (
	"math"
	"math/rand"
	"testing"

	"github.com/guregodevo/janis/engine"
)

// A REPLAYED STEP'S KEPT EMBEDDING ROWS ARE THE ROWS READ FROM THE DEVICE.
//
// JANIS_GGML_LEAN_STEP=1: 40 rows of 4-bit and 8-bit words with their
// scales and biases; batches of 20 tokens, with repeats, dequantized by
// stepRows are the bits dequantRows gives, the first time (read from the
// device) and again (kept), and after the kept rows were dropped for
// reaching their limit (12 here).
func TestAReplayedStepsKeptEmbeddingRowsAreTheRowsReadFromTheDevice(t *testing.T) {
	g := New()
	defer g.Close()
	defer SetLeanStep(SetLeanStep(true))
	old := stepRowsKept
	stepRowsKept = 12
	defer func() { stepRowsKept = old }()
	for _, bits := range []int{4, 8} {
		const rowsN, in, gs = 40, 256, 64
		P, G := in*bits/32, in/gs
		w := as(g.FromRaw(engine.U32, rndPackedU32(rowsN*P, 31), rowsN, P))
		s, b := as(g.FromFloats(rnd(rowsN*G, 32), rowsN, G)), as(g.FromFloats(rnd(rowsN*G, 33), rowsN, G))
		src := rand.New(rand.NewSource(35))
		for round := 0; round < 12; round++ {
			ids := make([]int32, 20)
			for i := range ids {
				ids[i] = int32(src.Intn(min(rowsN, 8+3*round))) // few tokens at first: the rows are kept; then more than the limit
			}
			got, want := stepRows(w, s, b, ids, gs, bits), dequantRows(w, s, b, ids, gs, bits)
			if len(got) != len(want) {
				t.Fatalf("%d bits, round %d: %d values, want %d", bits, round, len(got), len(want))
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%d bits, round %d: value %d (token %d) is %g, want %g", bits, round, i, ids[i/in], got[i], want[i])
				}
			}
		}
		dropKeptRows(w)
	}
}
