//go:build ggml

package ggml

import (
	"testing"

	"github.com/guregodevo/janis/engine"
)

// takeRowsBack slices every row of a computed, pinned stack and pins each
// slice before it is computed, as qwen.Release takes a batch's rows back,
// then flushes once. It returns the rows and the last batch's bytes and
// held results.
func takeRowsBack(t *testing.T, direct bool, rows, cols int) (g *Backend, stack engine.Tensor, got []engine.Tensor, bytes, held int) {
	t.Helper()
	was := ownDirect
	ownDirect = direct
	t.Cleanup(func() { ownDirect = was })
	g = New()
	stack = g.Mul(g.FromFloats(rnd(rows*cols, 951), rows, 1, cols), g.FromFloats(rnd(rows*cols, 952), rows, 1, cols))
	g.Eval(stack)
	g.Pin(stack)
	for j := 0; j < rows; j++ {
		got = append(got, g.Slice(stack, 0, j, j+1))
	}
	for _, r := range got {
		g.Pin(r)
	}
	g.FlushOwned()
	return g, stack, got, int(g.lastBatch.bytes), g.lastBatch.held
}

// Rows taken back with JANIS_GGML_OWNDIRECT=1 are the stack's bits, and the
// batch that copied them holds none: each row was written straight into its
// own buffer. Without it the batch holds every row until the last one has
// been copied out of it again (janis#95: the rows three times at once).
func TestRowsTakenBackGoStraightToTheirOwnBuffers(t *testing.T) {
	const rows, cols = 14, 4096
	for _, direct := range []bool{false, true} {
		g, stack, got, bytes, held := takeRowsBack(t, direct, rows, cols)
		want := g.Floats(stack)
		for j, r := range got {
			x := r.(*tensor)
			if x.grp != nil || x.buf == nil {
				t.Fatalf("direct=%v: row %d owns its buffer: grp=%v buf=%v", direct, j, x.grp, x.buf)
			}
			v := g.Floats(r)
			for i := range v {
				if v[i] != want[j*cols+i] {
					t.Fatalf("direct=%v: row %d value %d: %v, the stack's %v", direct, j, i, v[i], want[j*cols+i])
				}
			}
		}
		if direct {
			if held != 0 {
				t.Fatalf("the batch holds %d rows; want none", held)
			}
			if rowBytes := rows * cols * 4; bytes >= rowBytes/2 {
				t.Fatalf("the batch took %d bytes for %d bytes of rows; want the rows not laid out together", bytes, rowBytes)
			}
		} else if held != rows {
			t.Fatalf("without the flag the batch holds every row: %d of %d", held, rows)
		}
		g.Close()
	}
}

// A row taken back directly is still right once the stack it was cut from
// is unpinned and swept.
func TestARowTakenBackDirectlyOutlivesItsStack(t *testing.T) {
	g, stack, got, _, _ := takeRowsBack(t, true, 3, 64)
	defer g.Close()
	want := g.Floats(stack)
	g.Unpin(stack)
	g.Sweep()
	for j, r := range got {
		v := g.Floats(g.Add(r, g.FromFloats(make([]float32, 64), 1, 1, 64)))
		for i := range v {
			if v[i] != want[j*64+i] {
				t.Fatalf("row %d value %d after the stack was swept: %v, want %v", j, i, v[i], want[j*64+i])
			}
		}
	}
}
