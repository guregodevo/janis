//go:build ggml

package ggml

import (
	"math"
	"os"
	"testing"
	"time"
)

// THE GATED DELTA NET'S TIME AT THE 27B'S SIZES, with JANIS_GGML_GDN_TILES
// off and on: 48 value heads of 128, a 1,124-token prompt. For a profiler
// (ncu) more than for a verdict: it prints the times and checks nothing.
//
//	JANIS_GDN_TIME=1 JANIS_GGML_DEVICE=gpu go test -tags ggml ./ggml -run GatedDeltaNetTime -v
func TestTheGatedDeltaNetTimeAtThe27BsSizes(t *testing.T) {
	if os.Getenv("JANIS_GDN_TIME") != "1" {
		t.Skip("set JANIS_GDN_TIME=1 to run")
	}
	b := New()
	defer b.Close()
	const Hk, Hv, D, T = 16, 48, 128, 1124
	lg, bb := rnd(T*Hv, 71), rnd(T*Hv, 72)
	g := make([]float32, len(lg))
	for i := range lg {
		g[i] = float32(math.Exp(-0.1 * math.Abs(float64(lg[i]))))
		bb[i] = 0.5 + 0.5*float32(math.Abs(float64(bb[i])))
	}
	q, k := b.FromFloats(rnd(T*Hk*D, 73), 1, T, Hk, D), b.FromFloats(rnd(T*Hk*D, 74), 1, T, Hk, D)
	v, gt, bt := b.FromFloats(rnd(T*Hv*D, 75), 1, T, Hv, D), b.FromFloats(g, 1, T, Hv), b.FromFloats(bb, 1, T, Hv)
	st := b.FromFloats(rnd(Hv*D*D, 76), 1, Hv, D, D)
	for _, tiles := range []bool{false, true} {
		gdnTiles = tiles
		for i := 0; i < 4; i++ {
			t0 := time.Now()
			y, _ := b.GatedDeltaScan(q, k, v, gt, bt, st)
			b.Floats(y)
			t.Logf("tiles %v run %d: %.2f ms with the inputs' repeat and the read back", tiles, i, float64(time.Since(t0).Microseconds())/1000)
		}
	}
	gdnTiles = os.Getenv("JANIS_GGML_GDN_TILES") == "1"
}
