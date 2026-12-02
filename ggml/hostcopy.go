//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"runtime"
	"unsafe"

	"github.com/guregodevo/janis/engine"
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

// hostJob is a tensor to copy to host memory off the engine's thread.
type hostJob struct {
	x    *tensor
	h    *hostCopy
	done chan struct{}
}

// ToHostLater is ToHost with the copy made by a thread of its own
// (engine.HostKeeperLater): t is computed now, its bytes are read after
// the call returns, one tensor after another, and done is closed when the
// copy holds them. The caller keeps t as it is until then. nil for a
// tensor ToHost returns nil for. A copy to host memory waits for the
// device's stream and copies through the host's page cache: 48 states of a
// 27B prompt were ~56 ms of its prefill (RTX 5090, 2026-12-02).
func (b *Backend) ToHostLater(t engine.Tensor) (engine.HostCopy, <-chan struct{}) {
	b.flush()
	x := as(t)
	if x.kv8() || x.t == nil || !bool(C.ggml_is_contiguous(x.t)) {
		return nil, nil
	}
	h := &hostCopy{dt: x.dt, shape: append([]int(nil), x.shape...), off: x.firstPos()}
	j := hostJob{x: x, h: h, done: make(chan struct{})}
	b.hostOnce.Do(func() {
		b.hostJobs = make(chan hostJob, 4096)
		go func() {
			runtime.LockOSThread() // one device stream for these copies
			for j := range b.hostJobs {
				n := int(C.ggml_nbytes(j.x.t))
				raw := make([]byte, n)
				if n > 0 {
					C.ggml_backend_tensor_get(j.x.t, unsafe.Pointer(&raw[0]), 0, C.size_t(n))
				}
				j.h.raw = raw
				runtime.KeepAlive(j.x)
				close(j.done)
			}
		}()
	})
	b.hostJobs <- j
	return h, j.done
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
