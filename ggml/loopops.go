//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"sync"

	"github.com/guregodevo/janis/engine"
)

// The operations of engine.LoopOps (Inkling 2), on the nodes llama.cpp's
// own graph of the model uses: argsort for the router's top k, batched
// get_rows for a gather along an axis, mul_mat_id over NVFP4 experts.

func (b *Backend) Sqrt(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_sqrt(c, t)
	})
}

func (b *Backend) Div(x, y engine.Tensor) engine.Tensor {
	return b.binary(x, y, func(ctx *C.struct_ggml_context, p, q *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_div(ctx, p, q)
	}, false)
}

// Minimum is x - relu(x - y): this ggml has no elementwise minimum.
func (b *Backend) Minimum(x, y engine.Tensor) engine.Tensor {
	return b.binary(x, y, func(ctx *C.struct_ggml_context, p, q *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_sub(ctx, p, C.ggml_relu(ctx, C.ggml_sub(ctx, p, q)))
	}, false)
}

// TopK is a descending argsort of each row cut at k, as llama.cpp picks a
// MoE layer's experts.
func (b *Backend) TopK(x engine.Tensor, k int) engine.Tensor {
	tx := as(x)
	shape := append([]int(nil), tx.shape...)
	shape[len(shape)-1] = k
	return b.op(engine.I32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		top := C.ggml_argsort_top_k(ctx, contig(ctx, f32(ctx, tx)), C.int(k))
		if C.ggml_is_contiguous(top) { // one row: its first k lie together
			m := ne(shape)
			return C.ggml_reshape_4d(ctx, top, m[0], m[1], m[2], m[3])
		}
		return C.ggml_cont(ctx, top)
	})
}

// TakeAlong gathers along the last axis with ggml's batched get_rows: the
// axes the indices have are the batch, the axes they broadcast over (size
// 1 in indices) are the row that is taken whole.
func (b *Backend) TakeAlong(a, indices engine.Tensor, axis int) engine.Tensor {
	ta, ti := as(a), as(indices)
	nd := len(ta.shape)
	if axis < 0 {
		axis += nd
	}
	if axis != nd-1 || len(ti.shape) != nd {
		panic(fmt.Sprintf("ggml: TakeAlong of %v by %v along axis %d: only the last axis, at the same rank", ta.shape, ti.shape, axis))
	}
	var batch, wide []int
	T, W := 1, 1
	for d := 0; d < nd-1; d++ {
		switch {
		case ti.shape[d] == ta.shape[d]:
			batch = append(batch, d)
			T *= ta.shape[d]
		case ti.shape[d] == 1:
			wide = append(wide, d)
			W *= ta.shape[d]
		default:
			panic(fmt.Sprintf("ggml: TakeAlong of %v by %v: the indices are wider than the values", ta.shape, ti.shape))
		}
	}
	N, K := ta.shape[nd-1], ti.shape[nd-1]
	order := append(append(append([]int(nil), batch...), nd-1), wide...)
	src := a
	if len(wide) > 0 {
		src = b.Transpose(a, order...)
	}
	ts := as(src)
	moved := make([]int, nd) // the result's shape in the order of src
	for i, d := range order {
		moved[i] = ta.shape[d]
	}
	moved[len(batch)] = K
	got := b.op(engine.F32, moved, []*tensor{ts, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		rows := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(W), C.int64_t(N), C.int64_t(T))
		ids := C.ggml_reshape_2d(ctx, contig(ctx, ti.t), C.int64_t(K), C.int64_t(T))
		m := ne(moved)
		return C.ggml_reshape_4d(ctx, C.ggml_get_rows(ctx, rows, ids), m[0], m[1], m[2], m[3])
	})
	if len(wide) == 0 {
		return got
	}
	inv := make([]int, nd)
	for i, d := range order {
		inv[d] = i
	}
	return b.Transpose(got, inv...)
}

// e2m1 is a 4-bit float: sign, two bits of exponent, one of mantissa.
var e2m1 = [16]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}

// e4m3 is an 8-bit float: sign, four bits of exponent, three of mantissa.
func e4m3(x byte) float32 {
	exp, man := int(x>>3)&0xF, float64(x&7)
	var v float64
	if exp == 0 {
		v = math.Ldexp(man, -9)
	} else {
		v = math.Ldexp(1+man/8, exp-7)
	}
	if x&0x80 != 0 {
		v = -v
	}
	return float32(v)
}

// modeStack is a stack of experts in a floating-point format, ready for
// mul_mat_id: ne (in, out, E). nvfp4 rows of whole 64-value blocks become
// ggml's NVFP4, the same numbers in another byte order (4 scale bytes then
// 32 bytes of nibbles a block; value j of a group of 16 in the low nibble of
// byte j for j < 8, the high nibble of byte j-8 after). mxfp8 becomes Q8_0
// with JANIS_GGML_MXFP8=q8_0 (mxfp8AsQ8). Anything else is decoded to f16.
// Built once per stack and pinned; the words and the scales go.
func (b *Backend) modeStack(tw, ts *tensor, groupSize, bits int, mode string) *tensor {
	if tw.q4 != nil {
		return tw.q4
	}
	words, scales := b.Bytes(tw), b.Bytes(ts)
	P := tw.shape[len(tw.shape)-1]
	in := P * 32 / bits
	rows := numel(tw.shape) / P
	G := in / groupSize
	shape := append([]int(nil), tw.shape...)
	shape[len(shape)-1] = in
	// from is the stack's row that is written as row r: itself, or with
	// PairRows each expert's even rows first, then its odd ones.
	out := tw.shape[1]
	from := func(r int) int {
		if !tw.pairRows {
			return r
		}
		e, o := r/out, r%out
		if o < out/2 {
			return e*out + 2*o
		}
		return e*out + 2*(o-out/2) + 1
	}
	var typ C.enum_ggml_type
	var raw []byte
	var row func(r int)
	if mode == "nvfp4" && in%64 == 0 && os.Getenv("JANIS_GGML_DENSE_EXPERTS") != "1" {
		typ = C.GGML_TYPE_NVFP4
		raw = make([]byte, rows*(in/64)*36)
		row = func(r int) {
			wr, sr := words[from(r)*P*4:], scales[from(r)*G:]
			for blk := 0; blk < in/64; blk++ {
				o := (r*(in/64) + blk) * 36
				copy(raw[o:o+4], sr[blk*4:blk*4+4])
				for s := 0; s < 4; s++ {
					m := wr[(blk*4+s)*8:]
					for j := 0; j < 8; j++ {
						lo := m[j/2] >> (4 * uint(j%2)) & 0xF
						hi := m[4+j/2] >> (4 * uint(j%2)) & 0xF
						raw[o+4+s*8+j] = lo | hi<<4
					}
				}
			}
		}
	} else if mode == "mxfp8" && groupSize == 32 && mxfp8AsQ8() {
		// A group of 32 is a Q8_0 block: d = the group's largest value / 127,
		// each value rounded to a multiple of d.
		typ = C.GGML_TYPE_Q8_0
		const blk = 34 // sizeof(block_q8_0): f16 d, 32 int8
		raw = make([]byte, rows*G*blk)
		row = func(r int) {
			src := from(r)
			var vals [32]float32
			for g := 0; g < G; g++ {
				d := float32(math.Ldexp(1, int(scales[src*G+g])-127))
				amax := float32(0)
				for j := range vals {
					vals[j] = e4m3(words[src*P*4+g*32+j]) * d
					amax = max(amax, float32(math.Abs(float64(vals[j]))))
				}
				q := amax / 127
				o := (r*G + g) * blk
				binary.LittleEndian.PutUint16(raw[o:], f32tof16(q))
				for j, v := range vals {
					c := 0
					if q > 0 {
						c = int(math.Round(float64(v / q)))
					}
					raw[o+2+j] = byte(int8(max(-127, min(127, c))))
				}
			}
		}
	} else {
		typ = C.GGML_TYPE_F16
		raw = make([]byte, rows*in*2)
		var codes [256]float32 // a weight's code as a number
		for c := range codes {
			if bits == 4 {
				codes[c] = e2m1[c&0xF]
			} else {
				codes[c] = e4m3(byte(c))
			}
		}
		row = func(r int) {
			src := from(r)
			for g := 0; g < G; g++ {
				sb := scales[src*G+g]
				var d float32
				if mode == "nvfp4" {
					d = e4m3(sb & 0x7F)
				} else {
					d = float32(math.Ldexp(1, int(sb)-127))
				}
				for j := 0; j < groupSize; j++ {
					i := g*groupSize + j
					c := words[src*P*4+i]
					if bits == 4 {
						c = words[src*P*4+i/2] >> (4 * uint(i%2))
					}
					h := f16bits(codes[c] * d)
					raw[(r*in+i)*2], raw[(r*in+i)*2+1] = byte(h), byte(h>>8)
				}
			}
		}
	}
	var wg sync.WaitGroup
	workers := runtime.NumCPU()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for r := w; r < rows; r += workers {
				row(r)
			}
		}(w)
	}
	wg.Wait()
	q := b.newWeight(typ, shape, raw, mode+" experts")
	tw.q4 = q
	b.dropPacked(tw, ts)
	return q
}

// mxfp8AsQ8 is JANIS_GGML_MXFP8=q8_0: 8-bit float experts kept as Q8_0
// (8.5 bits a weight) instead of f16 (16). ggml has no 8-bit float type,
// and f16 is the narrowest that holds every mxfp8 value as it is: the 4
// such layers of Inkling 2 Mini take 7,776 MiB as f16 against 3,888 in
// the file (2026-11-28 log of an RTX 5090), 4,131 as Q8_0. Q8_0 rounds
// each value to 1/127 of its group's largest, so a conversation's logits
// change: off until measured on a GPU, as every change of the numbers.
func mxfp8AsQ8() bool { return os.Getenv("JANIS_GGML_MXFP8") == "q8_0" }

// f16bits is v as IEEE half precision, rounded to nearest even; past the
// largest half it is that half, as a clipped weight.
func f16bits(v float32) uint16 {
	x := math.Float32bits(v)
	sign := uint16(x>>16) & 0x8000
	exp := int(x>>23&0xFF) - 127 + 15
	man := x & 0x7FFFFF
	switch {
	case exp >= 31:
		return sign | 0x7BFF
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		man |= 0x800000
		shift := uint(14 - exp)
		h := man >> shift
		if rem, half := man&(1<<shift-1), uint32(1)<<(shift-1); rem > half || rem == half && h&1 == 1 {
			h++
		}
		return sign | uint16(h)
	}
	h := uint32(exp)<<10 | man>>13
	if rem := man & 0x1FFF; rem > 0x1000 || rem == 0x1000 && h&1 == 1 {
		h++
	}
	return sign | uint16(h)
}

// GatherModeMatmul is GatherQuantMatmul for experts with no zero points.
func (b *Backend) GatherModeMatmul(x, w, scales, rhsIndices engine.Tensor, groupSize, bits int, mode string) engine.Tensor {
	tx, ti := as(x), as(rhsIndices)
	q := b.modeStack(as(w), as(scales), groupSize, bits, mode)
	xs, rs := tx.shape, ti.shape
	in, A := xs[len(xs)-1], xs[len(xs)-3]
	K := rs[len(rs)-1]
	nTok := numel(rs) / K
	shape := append(append([]int(nil), rs...), 1, q.shape[1])
	return b.op(engine.F32, shape, []*tensor{tx, ti, q, as(w)}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xb := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(in), C.int64_t(A), C.int64_t(nTok))
		ids := C.ggml_reshape_2d(ctx, contig(ctx, ti.t), C.int64_t(K), C.int64_t(nTok))
		r := C.ggml_mul_mat_id(ctx, q.t, xb, ids) // ne (out, K, nTok)
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, r, m[0], m[1], m[2], m[3])
	})
}

// allExperts (JANIS_GGML_ALL_EXPERTS=1) runs every expert on every row
// of a step of more than ggml-cuda's vector-kernel batch of rows (8), up to
// allExpertsMax: a mul_mat_id past those rows synchronizes the stream to
// sort the rows by expert, and ggml-cuda then launches the step kernel by
// kernel instead of as a CUDA graph. At 32 rows of Inkling 2 Mini on an
// RTX 5090 a step was ~6,400 launches and 86 synchronizations, the GPU busy
// 75% of it (2026-11-29, nsys); at 32 rows 112 of 128 experts are read
// anyway, so every expert reads a seventh more. Opt-in until measured.
// JANIS_GGML_ALL_EXPERTS_MIN sets the least rows (for tests).
func allExperts() bool { return os.Getenv("JANIS_GGML_ALL_EXPERTS") == "1" }

const allExpertsMax = 64

// DenseExpertsFor is whether a step of rows tokens takes every expert
// (engine.DenseExperts).
func (b *Backend) DenseExpertsFor(rows int) bool {
	least := 9
	if v, err := strconv.Atoi(os.Getenv("JANIS_GGML_ALL_EXPERTS_MIN")); err == nil && v > 0 {
		least = v
	}
	return allExperts() && rows >= least && rows <= allExpertsMax
}

// ModeMatmulAll is GatherModeMatmul for every expert of the stack, one
// batched mul_mat over the experts (engine.DenseExperts).
func (b *Backend) ModeMatmulAll(x, w, scales engine.Tensor, groupSize, bits int, mode string) engine.Tensor {
	tx := as(x)
	q := b.modeStack(as(w), as(scales), groupSize, bits, mode)
	xs := tx.shape
	in, A, L := xs[len(xs)-1], xs[len(xs)-3], xs[len(xs)-4]
	E, out := q.shape[0], q.shape[1]
	if A != 1 && A != E {
		panic(fmt.Sprintf("ggml: ModeMatmulAll of %v over %d experts", xs, E))
	}
	return b.op(engine.F32, []int{1, L, E, 1, out}, []*tensor{tx, q, as(w)}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cin, cL, cE := C.int64_t(in), C.int64_t(L), C.int64_t(E)
		xb := contig(ctx, f32(ctx, tx))
		var xe *C.struct_ggml_tensor // ne (in, L, E)
		if A == 1 {
			xe = C.ggml_repeat_4d(ctx, C.ggml_reshape_3d(ctx, xb, cin, cL, 1), cin, cL, cE, 1)
		} else {
			xe = C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, xb, cin, cE, cL), 0, 2, 1, 3))
		}
		r := C.ggml_mul_mat(ctx, q.t, xe)                        // ne (out, L, E)
		r = C.ggml_cont(ctx, C.ggml_permute(ctx, r, 0, 2, 1, 3)) // ne (out, E, L)
		return C.ggml_reshape_4d(ctx, r, C.int64_t(out), 1, cE, cL)
	})
}

// TakeExperts gathers each token's k experts' rows (engine.DenseExperts).
func (b *Backend) TakeExperts(y, idx engine.Tensor) engine.Tensor {
	ty, ti := as(y), as(idx)
	L, E, D := ty.shape[1], ty.shape[2], ty.shape[3]
	k := ti.shape[2]
	return b.op(engine.F32, []int{1, L, k, D}, []*tensor{ty, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		yy := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, ty)), C.int64_t(D), C.int64_t(E), C.int64_t(L))
		ids := C.ggml_reshape_2d(ctx, contig(ctx, ti.t), C.int64_t(k), C.int64_t(L))
		return C.ggml_get_rows(ctx, yy, ids) // ne (D, k, L)
	})
}

var _ engine.DenseExperts = (*Backend)(nil)

var _ engine.LoopOps = (*Backend)(nil)

// ggmlHalf is ggml's own conversion, which f16bits is tested against.
func ggmlHalf(v float32) uint16 { return uint16(C.ggml_fp32_to_fp16(C.float(v))) }
