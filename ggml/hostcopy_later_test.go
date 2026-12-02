//go:build ggml

package ggml

import (
	"bytes"
	"testing"

	"github.com/guregodevo/janis/engine"
)

// A COPY TO HOST MEMORY MADE LATER IS THE COPY MADE AT ONCE.
//
// Forty tensors of several shapes and types, each a result still to be
// computed when it is asked for: ToHostLater's copy, once done is closed,
// holds ToHost's bytes, type, shape and first position, and FromHost of it
// gives the tensor's values.
func TestACopyToHostMemoryMadeLaterIsTheCopyMadeAtOnce(t *testing.T) {
	b := New()
	defer b.Close()
	var later []engine.HostCopy
	var dones []<-chan struct{}
	var now []engine.HostCopy
	var want [][]float32
	for i := 0; i < 40; i++ {
		x := b.Add(b.FromFloats(rnd(3*(i+1)*8, int64(70+i)), 3, i+1, 8), b.FromFloats(rnd(8, int64(200+i)), 8))
		if i%3 == 1 {
			x = b.Cast(x, engine.F16)
		}
		h, done := b.ToHostLater(x)
		if h == nil {
			t.Fatalf("tensor %d: no copy", i)
		}
		later, dones = append(later, h), append(dones, done)
		now = append(now, b.ToHost(x))
		want = append(want, b.Floats(x))
	}
	for i, h := range later {
		<-dones[i]
		l, n := h.(*hostCopy), now[i].(*hostCopy)
		if !bytes.Equal(l.raw, n.raw) || l.dt != n.dt || l.off != n.off || len(l.shape) != len(n.shape) {
			t.Fatalf("tensor %d: the later copy is not the copy made at once", i)
		}
		got := b.Floats(b.FromHost(h))
		for j := range got {
			if got[j] != want[i][j] {
				t.Fatalf("tensor %d, value %d: %v from the later copy, want %v", i, j, got[j], want[i][j])
			}
		}
	}
	t.Logf("%d tensors: the later copies are the copies made at once", len(later))
}
