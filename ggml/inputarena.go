//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"os"
	"slices"
	"unsafe"
)

// inputArenaOn is JANIS_GGML_INPUT_ARENA=1: a recorded step's inputs live in
// one device buffer, written with one copy a run. Each written alone, a
// replayed step of the 27B at 20 rows made ~82 copies, each a transfer and a
// wait for the device: 6.5 ms between steps of 41 (RTX 5090, 2026-11-30).
var inputArenaOn = os.Getenv("JANIS_GGML_INPUT_ARENA") == "1"

// inputArena is a recorded step's inputs in one device buffer, and the
// buffer's contents on the host. setInt32 and setFloat32 write an input's
// part of the host copy; upload sends the whole of it before a run.
type inputArena struct {
	buf   C.ggml_backend_buffer_t
	ctx   *C.struct_ggml_context
	whole *C.struct_ggml_tensor // the buffer as bytes
	host  []byte
	dirty bool
}

// write puts n bytes from p at off of the host copy.
func (a *inputArena) write(off int, p unsafe.Pointer, n int) {
	copy(a.host[off:off+n], unsafe.Slice((*byte)(p), n))
	a.dirty = true
}

// upload sends the host copy to the device when an input changed since.
func (a *inputArena) upload() {
	if a == nil || !a.dirty {
		return
	}
	C.ggml_backend_tensor_set(a.whole, unsafe.Pointer(&a.host[0]), 0, C.size_t(len(a.host)))
	a.dirty = false
}

// free gives the buffer back. The inputs' own contexts are freed with them.
func (a *inputArena) free() {
	if a == nil {
		return
	}
	freeBuf(a.buf)
	C.ggml_free(a.ctx)
	a.buf, a.ctx, a.whole = nil, nil, nil
}

// inputs is every input a run of the recorded step writes from the host:
// the token ids, the gathered embeddings, the positions, the rows, the
// columns and the masks, once each, in a stable order.
func (rs *recording) inputs(ids *tensor) []*tensor {
	var out []*tensor
	seen := map[*tensor]bool{}
	add := func(ts ...*tensor) {
		for _, t := range ts {
			if t != nil && !seen[t] {
				seen[t] = true
				out = append(out, t)
			}
		}
	}
	add(ids, rs.pos, rs.row, rs.posB, rs.onB, rs.offB)
	add(rs.rowsB...)
	for _, e := range rs.embeds {
		add(e.out)
	}
	for _, m := range []map[[3]int]*tensor{rs.cols, rs.colsB} {
		for _, k := range sortedKeys3(m) {
			add(m[k])
		}
	}
	for _, k := range sortedKeysInt(rs.rows) {
		add(rs.rows[k])
	}
	for _, k := range sortedKeysInt(rs.masks) {
		add(rs.masks[k])
	}
	for _, k := range sortedKeys2(rs.masksB) {
		add(rs.masksB[k])
	}
	for _, k := range sortedKeys2(rs.poolCols) {
		add(rs.poolCols[k])
	}
	for _, k := range sortedKeysInt(rs.poolMasks) {
		add(rs.poolMasks[k])
	}
	for _, k := range sortedKeys4(rs.rel) {
		add(rs.rel[k].idx, rs.rel[k].hidden)
	}
	for _, f := range rs.floats {
		add(f.t)
	}
	for _, in := range rs.rowIns {
		add(in.t)
	}
	return out
}

// packInputs moves ins into one new device buffer, their values kept, and
// frees each one's own buffer. Nil, nothing moved, when an input is not a
// leaf of its own buffer or the device has no room.
func (b *Backend) packInputs(ins []*tensor) *inputArena {
	if len(ins) == 0 {
		return nil
	}
	for _, x := range ins {
		if x.buf == nil || x.ctx == nil || x.grp != nil || x.t == nil || x.t.data == nil || x.t.view_src != nil {
			return nil
		}
	}
	align := C.ggml_backend_buft_get_alignment(b.buft)
	offs := make([]C.size_t, len(ins))
	var total C.size_t
	for i, x := range ins {
		offs[i] = total
		total += (C.ggml_nbytes(x.t) + align - 1) / align * align
	}
	buf := C.ggml_backend_buft_alloc_buffer(b.buft, total)
	if buf == nil {
		return nil
	}
	b.noteBuf(buf, heldLeaves)
	base := C.ggml_backend_buffer_get_base(buf)
	ctx, whole := newByteTensor(total)
	if C.ggml_backend_tensor_alloc(buf, whole, base) != C.GGML_STATUS_SUCCESS {
		freeBuf(buf)
		C.ggml_free(ctx)
		return nil
	}
	a := &inputArena{buf: buf, ctx: ctx, whole: whole, host: make([]byte, total)}
	memMu.Lock()
	defer memMu.Unlock()
	for i, x := range ins {
		n := C.ggml_nbytes(x.t)
		if n > 0 {
			C.ggml_backend_tensor_get(x.t, unsafe.Pointer(&a.host[offs[i]]), 0, n)
		}
		old := x.buf
		x.t.data = unsafe.Add(base, offs[i])
		x.t.buffer = buf
		x.buf, x.arena, x.arenaOff = nil, a, int(offs[i])
		freeBuf(old)
	}
	a.dirty = true
	a.upload()
	inputArenas++
	return a
}

// inputArenas counts the recorded steps whose inputs were packed (tests).
var inputArenas int

func sortedKeysInt[V any](m map[int]V) []int {
	ks := make([]int, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.Sort(ks)
	return ks
}

func sortedKeys2[V any](m map[[2]int]V) [][2]int {
	ks := make([][2]int, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.SortFunc(ks, func(a, b [2]int) int { return slices.Compare(a[:], b[:]) })
	return ks
}

func sortedKeys3[V any](m map[[3]int]V) [][3]int {
	ks := make([][3]int, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.SortFunc(ks, func(a, b [3]int) int { return slices.Compare(a[:], b[:]) })
	return ks
}

func sortedKeys4[V any](m map[[4]int]V) [][4]int {
	ks := make([][4]int, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.SortFunc(ks, func(a, b [4]int) int { return slices.Compare(a[:], b[:]) })
	return ks
}
