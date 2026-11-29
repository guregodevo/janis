//go:build ggml

package inkling2

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/ggml"
	"github.com/guregodevo/janis/qwen"
	"github.com/guregodevo/janis/safetensors"
)

// EVERY EXPERT ON EVERY ROW, EACH TOKEN'S TAKEN AFTER, IS THE GATHERED PRODUCT.
//
// JANIS_GGML_ALL_EXPERTS=1: for each of the tiny model's expert stacks in
// a mode with no zero points, ModeMatmulAll then TakeExperts gives the bits
// of GatherModeMatmul: with one input for every expert (the gate and up
// experts) and with each expert's own (the down experts, whose input is the
// activation of the expert the token was sent to).
func TestGGMLEveryExpertOnEveryRowIsTheGatheredProduct(t *testing.T) {
	dir := filepath.Join("testdata", "tiny-f32")
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := ggml.New()
	defer b.Close()
	var d engine.DenseExperts = b
	r := rand.New(rand.NewSource(3))
	floats := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = r.Float32()*2 - 1
		}
		return v
	}
	L, k := 5, 2
	if v := os.Getenv("XL"); v != "" {
		fmt.Sscan(v, &L)
	}
	stacks := 0
	for _, name := range st.Names() {
		if len(name) < 7 || name[len(name)-7:] != ".weight" {
			continue
		}
		base := name[:len(name)-7]
		wdt, ws, _ := st.Info(name)
		sdt, ss, err := st.Info(base + ".scales")
		if err != nil || wdt != "U32" || len(ws) != 3 || sdt != "U8" {
			continue
		}
		in := ss[2] * 16
		bits := 4
		if ws[2]*32/in != 4 {
			in = ss[2] * 32
			bits = ws[2] * 32 / in
		}
		gs := in / ss[2]
		mode := expertModes[[2]int{bits, gs}]
		E := ws[0]
		ids := make([]int32, L*k)
		for i := range ids {
			ids[i] = int32((i*7 + i/k) % E)
		}
		stacks++
		t.Run(fmt.Sprintf("%s %s", base, mode), func(t *testing.T) {
			w, _ := qwen.LoadTensor(b, st, name)
			sc, _ := qwen.LoadTensor(b, st, base+".scales")
			idx := b.FromInt32(ids, 1, L, k)
			same := func(what string, want, got []float32) {
				t.Helper()
				if len(want) != len(got) {
					t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
				}
				for i := range want {
					if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
						t.Fatalf("%s value %d: gathered %g, every expert %g", what, i, want[i], got[i])
					}
				}
			}
			// One input for every expert.
			x := floats(L * in)
			gathered := b.Floats(b.GatherModeMatmul(b.FromFloats(x, 1, L, 1, 1, in), w, sc, idx, gs, bits, mode))
			all := d.ModeMatmulAll(b.FromFloats(x, 1, L, 1, 1, in), w, sc, gs, bits, mode)
			out := all.Shape()[4]
			same("one input", gathered, b.Floats(d.TakeExperts(b.Reshape(all, 1, L, E, out), idx)))
			// Each expert its own input: the gathered product reads the
			// inputs of the experts the tokens were sent to.
			xs := floats(L * E * in)
			picked := make([]float32, 0, L*k*in)
			for l := 0; l < L; l++ {
				for j := 0; j < k; j++ {
					e := int(ids[l*k+j])
					picked = append(picked, xs[(l*E+e)*in:(l*E+e+1)*in]...)
				}
			}
			gathered = b.Floats(b.GatherModeMatmul(b.FromFloats(picked, 1, L, k, 1, in), w, sc, idx, gs, bits, mode))
			all = d.ModeMatmulAll(b.FromFloats(xs, 1, L, E, 1, in), w, sc, gs, bits, mode)
			same("each its own input", gathered, b.Floats(d.TakeExperts(b.Reshape(all, 1, L, E, out), idx)))
		})
	}
	if stacks != 16 {
		t.Errorf("%d expert stacks compared, the tiny model has 16", stacks)
	}
}
