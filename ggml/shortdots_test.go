//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE SHORT DOTS ADD IN THE LANES' ORDER, WITHIN ROUNDING OF THE MATMUL.
//
// JANIS_GGML_SHORTDOTS=1: a chunk's WeightedSum and DepthMix are products
// and adds (laneDot). Their sums are a float32 reference's that adds in
// sum_rows' lane order, to the bit, on every backend (element-wise adds;
// JANIS_GGML_SHORTDOTS_ROWS=0); they are the matmul's within float rounding
// of the terms.
func TestTheShortDotsAddInTheLanesOrder(t *testing.T) {
	const L, D = 5, 64
	for _, S := range []int{1, 2, 3, 8, 9, 24, 70} {
		t.Run(fmt.Sprintf("S=%d", S), func(t *testing.T) {
			g := New()
			defer g.Close()
			y := rnd(L*S*D, int64(3+S))
			for i := range y {
				y[i] *= float32(math.Pow(10, float64(i%7-3))) // magnitudes 1e-3 to 1e3
			}
			w := rnd(L*S, int64(11+S))
			t.Setenv("JANIS_GGML_SHORTDOTS_ROWS", "0")
			sum := func(short string) []float32 {
				t.Setenv("JANIS_GGML_SHORTDOTS", short)
				return g.Floats(g.WeightedSum(g.FromFloats(y, 1, L, S, D), g.FromFloats(w, 1, L, S)))
			}
			matmul, short := sum(""), sum("1")
			for l := 0; l < L; l++ {
				for d := 0; d < D; d++ {
					i := l*D + d
					term := func(s int) float32 { return float32(y[(l*S+s)*D+d] * w[l*S+s]) }
					if want := laneOrder(S, term); math.Float32bits(short[i]) != math.Float32bits(want) {
						t.Fatalf("token %d element %d: short dots %g, lane order %g", l, d, short[i], want)
					}
					var mag float64
					for s := 0; s < S; s++ {
						mag += math.Abs(float64(term(s)))
					}
					if diff := math.Abs(float64(short[i] - matmul[i])); diff > 1e-6*mag {
						t.Fatalf("token %d element %d: short dots %g, matmul %g", l, d, short[i], matmul[i])
					}
				}
			}
		})
	}
}

// laneOrder is the sum of S terms as laneDot adds them, each add rounded:
// lane i the terms i, i+32, ... in turn, the lanes by xor butterfly.
func laneOrder(S int, term func(int) float32) float32 {
	lanes := make([]float32, min(S, 32))
	for i := range lanes {
		lanes[i] = term(i)
		for s := i + 32; s < S; s += 32 {
			lanes[i] = float32(lanes[i] + term(s))
		}
	}
	for o := 16; o >= 1; o >>= 1 {
		for i := 0; i < o && i+o < len(lanes); i++ {
			lanes[i] = float32(lanes[i] + lanes[i+o])
		}
		lanes = lanes[:min(len(lanes), o)]
	}
	return lanes[0]
}

// A chunk's DepthMix with the short dots is the matmul's within rounding,
// for one query and for several, a chunk and one token.
func TestTheShortDotsMixTheStatesAsTheMatmul(t *testing.T) {
	const S, D = 9, 128
	for _, c := range []struct{ L, Q int }{{6, 1}, {6, 3}, {1, 3}} {
		t.Run(fmt.Sprintf("L=%d,Q=%d", c.L, c.Q), func(t *testing.T) {
			g := New()
			defer g.Close()
			stack := rnd(c.L*S*D, int64(5+c.Q))
			q := rnd(D*c.Q, int64(9+c.Q))
			mix := func(short string) []float32 {
				t.Setenv("JANIS_GGML_SHORTDOTS", short)
				return g.Floats(g.DepthMix(g.FromFloats(stack, 1, c.L, S, D), g.FromFloats(q, D, c.Q)))
			}
			matmul, short := mix(""), mix("1")
			if len(short) != c.L*c.Q*D {
				t.Fatalf("%d values, want %d", len(short), c.L*c.Q*D)
			}
			for i := range matmul {
				l, d := i/(c.Q*D), i%D
				var mag float64 // the weights are a softmax: the states bound the terms
				for s := 0; s < S; s++ {
					mag += math.Abs(float64(stack[(l*S+s)*D+d]))
				}
				if diff := math.Abs(float64(short[i] - matmul[i])); diff > 1e-6*mag {
					t.Fatalf("value %d: short dots %g, matmul %g", i, short[i], matmul[i])
				}
			}
		})
	}
}

// With the short dots a token's WeightedSum is the same bits alone and among
// others (a batch's rows, a prompt's tokens), and so is its DepthMix on the
// CPU. On a GPU DepthMix's scores, a dot over the states' length, are
// cuBLAS's with TF32 (ggml-cuda's math mode) among several tokens and
// ggml's own f32 kernel for one: there the mixes agree within the scores'
// rounding.
func TestTheShortDotsGiveATokenTheSameBitsAloneAndInABatch(t *testing.T) {
	t.Setenv("JANIS_GGML_SHORTDOTS", "1")
	const L, D = 7, 64
	for _, c := range []struct{ S, Q int }{{1, 4}, {2, 1}, {3, 1}, {3, 3}, {9, 1}} {
		t.Run(fmt.Sprintf("S=%d,Q=%d", c.S, c.Q), func(t *testing.T) {
			g := New()
			defer g.Close()
			stack := rnd(L*c.S*D, int64(21+c.S))
			q := rnd(D*c.Q, int64(31+c.Q))
			w := rnd(L*c.S, int64(41+c.S))
			mix := g.Floats(g.DepthMix(g.FromFloats(stack, 1, L, c.S, D), g.FromFloats(q, D, c.Q)))
			sum := g.Floats(g.WeightedSum(g.FromFloats(stack, 1, L, c.S, D), g.FromFloats(w, 1, L, c.S)))
			for l := 0; l < L; l++ {
				one := stack[l*c.S*D : (l+1)*c.S*D]
				mix1 := g.Floats(g.DepthMix(g.FromFloats(one, 1, 1, c.S, D), g.FromFloats(q, D, c.Q)))
				sum1 := g.Floats(g.WeightedSum(g.FromFloats(one, 1, 1, c.S, D), g.FromFloats(w[l*c.S:(l+1)*c.S], 1, 1, c.S)))
				for i := range mix1 {
					a, b := mix[l*c.Q*D+i], mix1[i]
					if g.cpu && math.Float32bits(a) != math.Float32bits(b) {
						t.Fatalf("token %d mix value %d: among %d %g, alone %g", l, i, L, a, b)
					}
					var mag float64 // the weights are a softmax: the states bound the mix
					for s := 0; s < c.S; s++ {
						mag = math.Max(mag, math.Abs(float64(one[s*D+i%D])))
					}
					if d := math.Abs(float64(a - b)); !g.cpu && d > 4e-3*mag {
						t.Fatalf("token %d mix value %d: among %d %g, alone %g, past the scores' TF32 rounding", l, i, L, a, b)
					}
				}
				for i := range sum1 {
					if a, b := sum[l*D+i], sum1[i]; math.Float32bits(a) != math.Float32bits(b) {
						t.Fatalf("token %d sum value %d: among %d %g, alone %g", l, i, L, a, b)
					}
				}
			}
		})
	}
}

// The short dots through sum_rows (a decode step's few tokens) give the bits
// of the element-wise adds on a GPU, and within float rounding on the CPU,
// whose row sum adds in double precision.
func TestTheShortDotsBySumRowsGiveTheBitsOfTheAdds(t *testing.T) {
	t.Setenv("JANIS_GGML_SHORTDOTS", "1")
	const L, D = 5, 256
	for _, S := range []int{1, 2, 3, 8, 9, 24, 33, 70} {
		t.Run(fmt.Sprintf("S=%d", S), func(t *testing.T) {
			g := New()
			defer g.Close()
			y := rnd(L*S*D, int64(51+S))
			for i := range y {
				y[i] *= float32(math.Pow(10, float64(i%7-3)))
			}
			w := rnd(L*S, int64(61+S))
			q := rnd(D, int64(71+S))
			run := func(rows string) ([]float32, []float32) {
				t.Setenv("JANIS_GGML_SHORTDOTS_ROWS", rows)
				return g.Floats(g.WeightedSum(g.FromFloats(y, 1, L, S, D), g.FromFloats(w, 1, L, S))),
					g.Floats(g.DepthMix(g.FromFloats(y, 1, L, S, D), g.FromFloats(q, D, 1)))
			}
			addsW, addsM := run("0")
			rowsW, rowsM := run("100000")
			for _, c := range []struct {
				what       string
				adds, rows []float32
			}{{"WeightedSum", addsW, rowsW}, {"DepthMix", addsM, rowsM}} {
				for i := range c.adds {
					l, d := i/D, i%D
					var mag float64 // the weights lie within ±1: the states bound the terms
					for s := 0; s < S; s++ {
						mag += math.Abs(float64(y[(l*S+s)*D+d]))
					}
					if g.cpu {
						if diff := math.Abs(float64(c.adds[i] - c.rows[i])); diff > 1e-6*mag {
							t.Fatalf("%s value %d: adds %g, sum_rows %g", c.what, i, c.adds[i], c.rows[i])
						}
					} else if math.Float32bits(c.adds[i]) != math.Float32bits(c.rows[i]) {
						t.Fatalf("%s value %d: adds %g, sum_rows %g, not the same bits", c.what, i, c.adds[i], c.rows[i])
					}
				}
			}
		})
	}
}
