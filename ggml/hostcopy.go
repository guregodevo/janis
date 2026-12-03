//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"runtime"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
)

// hostCopy is a tensor's bytes in host memory (engine.HostKeeper): its
// type, shape and first position, to be made again on the device.
type hostCopy struct {
	raw   []byte
	dt    engine.DType
	shape []int
	off   int
}

func (h *hostCopy) Size() int { return len(h.raw) }

// ToHost copies t to host memory (engine.HostKeeper), or returns nil for
// a tensor it cannot make again as it was: a Q8_0 cache, a view.
func (b *Backend) ToHost(t engine.Tensor) engine.HostCopy {
	b.flush()
	x := as(t)
	if x.kv8() || !bool(C.ggml_is_contiguous(x.t)) {
		return nil
	}
	h := &hostCopy{raw: b.Bytes(x), dt: x.dt, shape: append([]int(nil), x.shape...), off: x.firstPos()}
	runtime.KeepAlive(x)
	return h
}

// FromHost makes a tensor ToHost copied on the device again, at the same
// first position (engine.HostKeeper).
func (b *Backend) FromHost(h engine.HostCopy) engine.Tensor {
	hc := h.(*hostCopy)
	var p unsafe.Pointer
	if len(hc.raw) > 0 {
		p = unsafe.Pointer(&hc.raw[0])
	}
	out := b.newFrom(hc.dt, hc.shape, p, len(hc.raw))
	out.off = hc.off
	return out
}

// DeviceFree is the device's free bytes, -1 on the CPU (engine.DeviceMemory).
func (b *Backend) DeviceFree() int64 {
	if b.cpu {
		return -1
	}
	return b.devFree()
}
