//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // RTLD_DEFAULT on glibc
#endif
#include <dlfcn.h>
#include <stddef.h>
#include <string.h>
#include "ggml.h"
#include "ggml-backend.h"

// janis_gdn_decode_patched reports whether the ggml-cuda this process
// loaded has scripts/ggml-patches/gdn-decode.py: its exported marker.
static int janis_gdn_decode_marker(const char *marker) {
	const char *names[] = {"libggml-cuda.so", "libggml-cuda.so.0", NULL};
	for (int i = 0; names[i] != NULL; i++) {
		void *h = dlopen(names[i], RTLD_NOW | RTLD_NOLOAD);
		if (h == NULL) continue;
		int (*f)(void) = (int (*)(void)) dlsym(h, marker);
		dlclose(h);
		if (f != NULL) return f();
	}
	int (*g)(void) = (int (*)(void)) dlsym(RTLD_DEFAULT, marker);
	return g != NULL ? g() : 0;
}

static int janis_gdn_decode_patched(void) { return janis_gdn_decode_marker("janis_gdn_decode_v1"); }

// janis_gdn_decode_holds reports whether the patch takes the rows on and
// held (src4 of the prep mode).
static int janis_gdn_decode_holds(void) { return janis_gdn_decode_marker("janis_gdn_decode_v2"); }

// janis_set_param_f32 writes a float into a node's op_params at slot i.
static void janis_set_param_f32(struct ggml_tensor *t, int i, float v) {
	memcpy((char *) t->op_params + i * sizeof(int32_t), &v, sizeof(float));
}
*/
import "C"

import (
	"math"
	"os"

	"github.com/guregodevo/janis/engine"
)

// The modes of an RMS_NORM node's op_params[1]
// (scripts/ggml-patches/gdn-decode.py).
const (
	gdnPrepOp = 0x4a475050
	gdnPostOp = 0x4a47504f
)

// gdnFuseWanted is JANIS_GGML_GDN_FUSE=1: a decode step's gated delta net
// layer prepares the scan's inputs in one kernel and its output in another,
// where the backend's ggml has the patch (engine.GatedDeltaDecoder), in
// place of ~18 small ones a layer.
var gdnFuseWanted = os.Getenv("JANIS_GGML_GDN_FUSE") == "1"

// SetGDNFuse sets JANIS_GGML_GDN_FUSE for the graphs built from now on and
// returns the value it replaces: for tests and measurements.
func SetGDNFuse(on bool) bool {
	old := gdnFuseWanted
	gdnFuseWanted = on
	return old
}

// gdnFused counts the fused decode ops built: for tests.
var gdnFused int

// GDNFused is how many fused decode ops have been built since the start.
func GDNFused() int { return gdnFused }

// GDNFuses reports whether this backend runs the fused decode ops (its
// ggml has the patch), whatever JANIS_GGML_GDN_FUSE says: for tests.
func (b *Backend) GDNFuses() bool {
	b.gdnFuseOnce.Do(func() {
		b.gdnFusePatched = !b.cpu && C.janis_gdn_decode_patched() == 1
		b.gdnFuseHolds = b.gdnFusePatched && C.janis_gdn_decode_holds() == 1
	})
	return b.gdnFusePatched
}

// GatedDeltaDecode is one decode token a row through the scan, its inputs
// prepared in one kernel (engine.GatedDeltaDecoder): conv [B, 1, 2*Hk*D +
// Hv*D] is the conv's output after its SiLU, whole's rows the fused
// projection with the decay's input at offA and the write's at offB (Hv
// each), dtBias and negA [Hv], state the rows' states [N >= B, Hv, D, D]:
// with more rows than conv's, a stack whose first B rows are scanned. on,
// not nil, is the rows on (1) and held (0), B values: a held row's decay
// is 1 and its write 0, which leave its state. It returns y [B, 1, Hv, D]
// and the new state (state itself when written in place, else [B, Hv, D,
// D]), as GatedDeltaConvScan with logG = softplus(a + dtBias) * negA and
// beta = sigmoid(b) does: the same values. ok false, nothing built, when
// JANIS_GGML_GDN_FUSE is off or the backend has no patch.
func (b *Backend) GatedDeltaDecode(conv, whole engine.Tensor, offA, offB int, dtBias, negA, state, on engine.Tensor, Hk, Hv, D int) (y, st engine.Tensor, ok bool) {
	if !gdnFuseWanted || !b.GDNFuses() || (on != nil && !b.gdnFuseHolds) {
		return nil, nil, false
	}
	tc, tx, td, tn, ts := as(conv), as(whole), as(dtBias), as(negA), as(state)
	var to *tensor
	if on != nil {
		to = as(on)
		if to.dt != engine.F32 || numel(to.shape) != tc.shape[0] {
			return nil, nil, false
		}
	}
	B, Cn := tc.shape[0], tc.shape[len(tc.shape)-1]
	inner := tx.shape[len(tx.shape)-1]
	if len(tc.shape) != 3 || tc.shape[1] != 1 || Cn != 2*Hk*D+Hv*D || Hv%Hk != 0 || Hv > 256 || D > 256 ||
		numel(tx.shape)/inner != B || offA+Hv > inner || offB+Hv > inner || numel(td.shape) != Hv || numel(tn.shape) != Hv ||
		tc.dt != engine.F32 || tx.dt != engine.F32 || td.dt != engine.F32 || tn.dt != engine.F32 || ts.shape[0] < B {
		return nil, nil, false
	}
	gdnFused++
	per := 2*Hv*D + 2*Hv
	prepIn := []*tensor{tc, tx, td, tn}
	if to != nil {
		prepIn = append(prepIn, to)
	}
	prep := b.op(engine.F32, []int{B * per}, prepIn, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		c2 := C.ggml_reshape_2d(ctx, contig(ctx, tc.t), C.int64_t(Cn), C.int64_t(B))
		x2 := C.ggml_reshape_2d(ctx, contig(ctx, tx.t), C.int64_t(inner), C.int64_t(B))
		r := C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_F32, C.int64_t(B*per))
		r.op = C.GGML_OP_RMS_NORM
		r.src[0], r.src[1], r.src[2], r.src[3] = c2, x2, contig(ctx, td.t), contig(ctx, tn.t)
		if to != nil {
			r.src[4] = contig(ctx, to.t)
		}
		C.janis_set_param_f32(r, 0, 1e-6)
		r.op_params[1] = C.int32_t(gdnPrepOp)
		r.op_params[2], r.op_params[3] = C.int32_t(offA), C.int32_t(offB)
		r.op_params[4], r.op_params[5], r.op_params[6] = C.int32_t(Hk), C.int32_t(Hv), C.int32_t(D)
		C.janis_set_param_f32(r, 7, C.float(1/math.Sqrt(float64(D))))
		return r
	})
	tp := as(prep)
	keys := 2 * Hk * D
	rows := B + D*B
	inPlace := b.gdnInPlaceFor(ts)
	res := b.op(engine.F32, []int{rows, Hv * D}, []*tensor{tp, tc, ts}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		es := C.size_t(4)
		qkRow := C.size_t(2*Hv*D) * es
		half := func(off int) *C.struct_ggml_tensor {
			return C.ggml_view_4d(ctx, tp.t, C.int64_t(D), C.int64_t(Hv), 1, C.int64_t(B), C.size_t(D)*es, qkRow, qkRow, C.size_t(off)*es)
		}
		gate := func(off int) *C.struct_ggml_tensor {
			return C.ggml_view_4d(ctx, tp.t, 1, C.int64_t(Hv), 1, C.int64_t(B), es, C.size_t(Hv)*es, C.size_t(Hv)*es, C.size_t(off)*es)
		}
		x := C.ggml_reshape_2d(ctx, contig(ctx, tc.t), C.int64_t(Cn), C.int64_t(B))
		vh := C.ggml_view_4d(ctx, x, C.int64_t(D), C.int64_t(Hv), 1, C.int64_t(B), C.size_t(D)*x.nb[0], x.nb[1], x.nb[1], C.size_t(keys)*C.size_t(x.nb[0]))
		var sh *C.struct_ggml_tensor
		if all := contig(ctx, f32(ctx, ts)); ts.shape[0] > B {
			// The stack's first B rows (engine.PrefixWriter).
			sh = C.ggml_view_4d(ctx, all, C.int64_t(D), C.int64_t(D), C.int64_t(Hv), C.int64_t(B), C.size_t(D)*all.nb[0], C.size_t(D*D)*all.nb[0], C.size_t(D*D*Hv)*all.nb[0], 0)
			if all == ts.t && ts.t.data != nil {
				C.ggml_backend_view_init(sh)
			}
		} else {
			sh = C.ggml_reshape_4d(ctx, all, C.int64_t(D), C.int64_t(D), C.int64_t(Hv), C.int64_t(B))
		}
		r := C.ggml_gated_delta_net(ctx, half(0), half(Hv*D), vh, gate(B*2*Hv*D), gate(B*2*Hv*D+B*Hv), sh)
		if inPlace {
			r.op_params[0] = 1 // the new state into ts (gdnInPlace)
		}
		return r
	})
	y = b.Reshape(b.Slice(res, 0, 0, B), B, 1, Hv, D)
	if inPlace {
		return y, state, true
	}
	return y, b.Reshape(b.Slice(res, 0, B, rows), B, Hv, D, D), true
}

// GatedDeltaOutput is silu(z) * RMSNorm(y, w, eps) in one kernel
// (engine.GatedDeltaDecoder): y [.., Hv, D] the scan's output for B rows,
// whole's rows the fused projection with the gate z (Hv*D values) at offZ,
// w the norm's weight [D]. The result is [1, B, Hv, D]; nil when
// JANIS_GGML_GDN_FUSE is off or the backend has no patch.
func (b *Backend) GatedDeltaOutput(y, whole engine.Tensor, offZ int, w engine.Tensor, eps float32, Hv, D int) engine.Tensor {
	if !gdnFuseWanted || !b.GDNFuses() {
		return nil
	}
	ty, tx, tw := as(y), as(whole), as(w)
	inner := tx.shape[len(tx.shape)-1]
	B := numel(tx.shape) / inner
	if numel(ty.shape) != B*Hv*D || numel(tw.shape) != D || offZ+Hv*D > inner || D > 256 ||
		ty.dt != engine.F32 || tx.dt != engine.F32 || tw.dt != engine.F32 {
		return nil
	}
	gdnFused++
	return b.op(engine.F32, []int{1, B, Hv, D}, []*tensor{ty, tx, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		y3 := C.ggml_reshape_3d(ctx, contig(ctx, ty.t), C.int64_t(D), C.int64_t(Hv), C.int64_t(B))
		x2 := C.ggml_reshape_2d(ctx, contig(ctx, tx.t), C.int64_t(inner), C.int64_t(B))
		r := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F32, C.int64_t(D), C.int64_t(Hv), C.int64_t(B), 1)
		r.op = C.GGML_OP_RMS_NORM
		r.src[0], r.src[1], r.src[2] = y3, x2, contig(ctx, tw.t)
		C.janis_set_param_f32(r, 0, C.float(eps))
		r.op_params[1] = C.int32_t(gdnPostOp)
		r.op_params[2] = C.int32_t(offZ)
		r.op_params[5], r.op_params[6] = C.int32_t(Hv), C.int32_t(D)
		return r
	})
}
