//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"

// memdoorllm_host_buft is the device's pinned host buffer type (cudaMallocHost
// on CUDA), NULL when the backend has none.
static ggml_backend_buffer_type_t memdoorllm_host_buft(ggml_backend_t be) {
	ggml_backend_dev_t dev = ggml_backend_get_device(be);
	if (dev == NULL) return NULL;
	return ggml_backend_dev_host_buffer_type(dev);
}
*/
import "C"

import (
	"runtime"
	"strconv"
	"sync"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// hostCopy is a tensor's bytes in host memory (engine.HostKeeper): its
// type, shape and first position, to be made again on the device. In
// pinned memory (pin set) the copy runs on the device's stream after what
// was queued before it, and is read only after a wait (pinnedPool.wait).
type hostCopy struct {
	raw   []byte
	pin   *pinnedSpan
	dt    engine.DType
	shape []int
	off   int
}

func (h *hostCopy) Size() int {
	if h.pin != nil {
		return h.pin.n
	}
	return len(h.raw)
}

// ToHost copies t to host memory (engine.HostKeeper), or returns nil for
// a tensor it cannot make again as it was: a Q8_0 cache, a view. On a
// device with pinned host memory the copy is queued on the device's stream
// and not waited for: a mark of the 27B took ~75 ms copied synchronously
// to pageable memory (finding 112). Past MEMDOORLLM_PINNED_MB it is the
// synchronous copy.
func (b *Backend) ToHost(t engine.Tensor) engine.HostCopy {
	b.flush()
	x := as(t)
	if x.kv8() || !bool(C.ggml_is_contiguous(x.t)) {
		return nil
	}
	h := &hostCopy{dt: x.dt, shape: append([]int(nil), x.shape...), off: x.firstPos()}
	n := int(C.ggml_nbytes(x.t))
	if sp := b.pinned().alloc(b, n); sp != nil {
		C.ggml_backend_tensor_get_async(b.be, x.t, sp.ptr, 0, C.size_t(n))
		b.pins.pending = true
		h.pin = sp
		runtime.SetFinalizer(h, func(h *hostCopy) { h.pin.release() })
	} else {
		h.raw = b.Bytes(x)
	}
	runtime.KeepAlive(x)
	return h
}

// FromHost makes a tensor ToHost copied on the device again, at the same
// first position (engine.HostKeeper).
func (b *Backend) FromHost(h engine.HostCopy) engine.Tensor {
	hc := h.(*hostCopy)
	var p unsafe.Pointer
	n := len(hc.raw)
	if hc.pin != nil {
		b.pinned().wait(b)
		p, n = hc.pin.ptr, hc.pin.n
	} else if n > 0 {
		p = unsafe.Pointer(&hc.raw[0])
	}
	out := b.newFrom(hc.dt, hc.shape, p, n)
	out.off = hc.off
	runtime.KeepAlive(hc)
	return out
}

// DeviceFree is the device's free bytes, -1 on the CPU (engine.DeviceMemory).
func (b *Backend) DeviceFree() int64 {
	if b.cpu {
		return -1
	}
	return b.devFree()
}

// pinnedBudget is the pinned host memory the marks' copies may take on CUDA,
// MEMDOORLLM_PINNED_MB (default 8,192; 0: the synchronous copy to pageable
// memory, as before).
var pinnedBudget = func() int64 {
	mb := 8192
	if v := envvar.Getenv("MEMDOORLLM_PINNED_MB"); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			mb = n
		}
	}
	return int64(mb) << 20
}()

const pinnedSlabSize = 256 << 20

// pinnedPool hands out pinned host memory in slabs of 256 MiB, a span at a
// time, for the host copies of the marks. A slab is freed once its last
// span is released and another is being filled. Spans are released by
// finalizers, on another goroutine: they are queued, and the slabs freed
// on the engine's thread at the next alloc.
type pinnedPool struct {
	mu       sync.Mutex
	released []*pinnedSpan
	cur      *pinnedSlab
	total    int64
	pending  bool // a copy was queued since the last wait
	off      bool // no pinned host memory here
}

type pinnedSlab struct {
	buf        C.ggml_backend_buffer_t
	base       unsafe.Pointer
	size, used int
	live       int
}

type pinnedSpan struct {
	slab *pinnedSlab
	ptr  unsafe.Pointer
	n    int
	pool *pinnedPool
}

func (b *Backend) pinned() *pinnedPool {
	if b.pins == nil {
		b.pins = &pinnedPool{off: !b.IsCUDA() || pinnedBudget <= 0 || C.memdoorllm_host_buft(b.be) == nil}
	}
	return b.pins
}

func (p *pinnedPool) alloc(b *Backend, n int) *pinnedSpan {
	if p.off || n <= 0 {
		return nil
	}
	p.mu.Lock()
	rel := p.released
	p.released = nil
	p.mu.Unlock()
	if len(rel) > 0 {
		// A slab is freed only once the stream has run every copy into it.
		p.wait(b)
		for _, sp := range rel {
			s := sp.slab
			s.live--
			if s.live == 0 && s != p.cur {
				C.ggml_backend_buffer_free(s.buf)
				p.total -= int64(s.size)
			}
		}
	}
	n16 := (n + 15) &^ 15
	if p.cur == nil || p.cur.used+n16 > p.cur.size {
		size := max(pinnedSlabSize, n16)
		if p.total+int64(size) > pinnedBudget {
			return nil
		}
		buf := C.ggml_backend_buft_alloc_buffer(C.memdoorllm_host_buft(b.be), C.size_t(size))
		if buf == nil {
			return nil
		}
		if old := p.cur; old != nil && old.live == 0 {
			p.wait(b)
			C.ggml_backend_buffer_free(old.buf)
			p.total -= int64(old.size)
		}
		p.cur = &pinnedSlab{buf: buf, base: C.ggml_backend_buffer_get_base(buf), size: size}
		p.total += int64(size)
	}
	s := p.cur
	sp := &pinnedSpan{slab: s, ptr: unsafe.Add(s.base, s.used), n: n, pool: p}
	s.used += n16
	s.live++
	return sp
}

// wait lets the device's stream run the copies queued so far.
func (p *pinnedPool) wait(b *Backend) {
	if p.pending {
		C.ggml_backend_synchronize(b.be)
		p.pending = false
	}
}

func (sp *pinnedSpan) release() {
	sp.pool.mu.Lock()
	sp.pool.released = append(sp.pool.released, sp)
	sp.pool.mu.Unlock()
}
