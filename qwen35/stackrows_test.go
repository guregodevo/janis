//go:build ggml

package qwen35

import (
	"testing"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/ggml"
)

// ROWS ARE STACKED IN THEIR ORDER, whatever their number: 1 to 9 caches,
// one without a state, each row its own values.
func TestRowsAreStackedInTheirOrder(t *testing.T) {
	b := ggml.New()
	defer b.Close()
	const w = 6
	for n := 1; n <= 9; n++ {
		caches := make([]*LinearCache, n)
		for j := range caches {
			if j == 2 {
				continue // nil: zeros
			}
			v := make([]float32, w)
			for i := range v {
				v[i] = float32(100*j + i + 1)
			}
			caches[j] = &LinearCache{State: b.FromFloats(v, 1, w)}
		}
		got := b.Floats(stackRows(b, caches, func(c *LinearCache) engine.Tensor { return c.State }, func() engine.Tensor {
			return b.FromFloats(make([]float32, w), 1, w)
		}))
		if len(got) != n*w {
			t.Fatalf("%d rows: %d values", n, len(got))
		}
		for j := 0; j < n; j++ {
			for i := 0; i < w; i++ {
				want := float32(100*j + i + 1)
				if j == 2 {
					want = 0
				}
				if got[j*w+i] != want {
					t.Fatalf("%d rows: row %d value %d is %v, want %v", n, j, i, got[j*w+i], want)
				}
			}
		}
	}
}
