//go:build ggml

package ggml

import (
	"os"
	"sync"
)

// leanStep is JANIS_GGML_LEAN_STEP=1: a replayed step leaves out the host's
// calls to the device it can do without. Each run read its tokens'
// embedding rows from the device, three reads a token (the 4-bit words,
// the scales, the biases), and wrote an input a row its graph did not
// read: ~85 calls a 20-row step of the 27B, each a copy and a wait
// (nsys, RTX 5090, 2026-12-01), 1.4-1.9 ms between a step's graph calls
// (2026-12-02). With it a token's dequantized row is kept in host memory
// the first time it is read, and an input no node reads is not written.
// The values are the same.
var leanStep = os.Getenv("JANIS_GGML_LEAN_STEP") == "1"

// SetLeanStep sets JANIS_GGML_LEAN_STEP for the steps run from now on and
// returns the value it replaces: for tests and measurements.
func SetLeanStep(on bool) bool {
	old := leanStep
	leanStep = on
	return old
}

// stepRowsKept is the most dequantized embedding rows kept in host
// memory: 8,192 rows of the 27B's 5,120 values are 160 MB.
var stepRowsKept = 8192

// keptRows are the embedding rows a replayed step has dequantized, by the
// tensor of their words and their token.
var keptRows = struct {
	sync.Mutex
	by map[*tensor]map[int32][]float32
	n  int
}{by: map[*tensor]map[int32][]float32{}}

// stepRows is dequantRows for a replayed step: with leanStep a token's row
// is read from the device and dequantized once, then kept. The rows kept
// are dropped when they reach stepRowsKept, and a tensor's when it is freed
// (dropKeptRows).
func stepRows(w, sc, bi *tensor, rows []int32, groupSize, bits int) []float32 {
	if !leanStep {
		return dequantRows(w, sc, bi, rows, groupSize, bits)
	}
	in := w.shape[len(w.shape)-1] * (32 / bits)
	out := make([]float32, len(rows)*in)
	keptRows.Lock()
	defer keptRows.Unlock()
	kept := keptRows.by[w]
	if kept == nil {
		kept = map[int32][]float32{}
		keptRows.by[w] = kept
	}
	var missing []int32
	for _, r := range rows {
		if _, ok := kept[r]; !ok {
			kept[r] = nil
			missing = append(missing, r)
		}
	}
	if len(missing) > 0 {
		if keptRows.n+len(missing) > stepRowsKept {
			for k := range keptRows.by {
				delete(keptRows.by, k)
			}
			kept = map[int32][]float32{}
			keptRows.by[w], keptRows.n = kept, 0
			missing = missing[:0]
			for _, r := range rows {
				if _, ok := kept[r]; !ok {
					kept[r] = nil
					missing = append(missing, r)
				}
			}
		}
		got := dequantRows(w, sc, bi, missing, groupSize, bits)
		for i, r := range missing {
			kept[r] = got[i*in : (i+1)*in : (i+1)*in]
		}
		keptRows.n += len(missing)
	}
	for i, r := range rows {
		copy(out[i*in:(i+1)*in], kept[r])
	}
	return out
}

// dropKeptRows forgets the rows kept for w: its buffer is freed, and
// another tensor may come to its address.
func dropKeptRows(w *tensor) {
	keptRows.Lock()
	if kept, ok := keptRows.by[w]; ok {
		keptRows.n -= len(kept)
		delete(keptRows.by, w)
	}
	keptRows.Unlock()
}
