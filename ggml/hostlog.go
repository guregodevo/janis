//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
	"unsafe"
)

// hostLog (JANIS_GGML_HOSTLOG=1) counts every read and write of device
// memory from the host, every wait for the device and every graph computed,
// by the backend method and the model code that asked, and prints them with
// the resident report. A replayed 20-row decode step of the 27B made ~80
// copies and ~80 waits on an RTX 5090, ~4 ms of the GPU idle a step, where
// vLLM made ~10 copies and one graph launch (nsys, 2026-12-01): this says
// which.
var hostLog = os.Getenv("JANIS_GGML_HOSTLOG") == "1"

// The counts are printed every 10 s while hostLog is on: a window of steady
// decode, divided by the steps JANIS_BATCH_STATS=1 counts in it, is a step's.
func init() {
	if hostLog {
		go func() {
			for range time.Tick(10 * time.Second) {
				fmt.Fprintf(os.Stderr, "ggml host 10s: %s\n", HostReport())
			}
		}()
	}
}

var hostCalls = struct {
	sync.Mutex
	n     map[string]int64
	bytes map[string]int64
	ns    map[string]int64
}{n: map[string]int64{}, bytes: map[string]int64{}, ns: map[string]int64{}}

// countHost adds a call of what that moved bytes and took since t0.
func countHost(what string, bytes int64, t0 time.Time) {
	d := time.Since(t0).Nanoseconds()
	key := what + " " + hostSite()
	hostCalls.Lock()
	hostCalls.n[key]++
	hostCalls.bytes[key] += bytes
	hostCalls.ns[key] += d
	hostCalls.Unlock()
}

// hostSite names the backend function that made the call and the first
// caller outside the backend.
func hostSite() string {
	pc := make([]uintptr, 12)
	n := runtime.Callers(4, pc)
	fs := runtime.CallersFrames(pc[:n])
	var inner string
	for {
		f, more := fs.Next()
		name := f.Function[strings.LastIndex(f.Function, "/")+1:]
		if !strings.HasPrefix(name, "ggml.") {
			return inner + " < " + name
		}
		if inner == "" {
			inner = strings.TrimPrefix(strings.TrimPrefix(name, "ggml.(*Backend)."), "ggml.")
		}
		if !more {
			return inner
		}
	}
}

func tensorGet(t *C.struct_ggml_tensor, data unsafe.Pointer, offset, size C.size_t) {
	if hostLog {
		defer countHost("get", int64(size), time.Now())
	}
	C.ggml_backend_tensor_get(t, data, offset, size)
}

func tensorSet(t *C.struct_ggml_tensor, data unsafe.Pointer, offset, size C.size_t) {
	if hostLog {
		defer countHost("set", int64(size), time.Now())
	}
	C.ggml_backend_tensor_set(t, data, offset, size)
}

func backendSync(be C.ggml_backend_t) {
	if hostLog {
		defer countHost("sync", 0, time.Now())
	}
	C.ggml_backend_synchronize(be)
}

func graphCompute(be C.ggml_backend_t, g *C.struct_ggml_cgraph) C.enum_ggml_status {
	if hostLog {
		defer countHost("compute", 0, time.Now())
	}
	return C.ggml_backend_graph_compute(be, g)
}

// HostReport is the host's calls on the device since the last report, most
// first, and resets the count.
func HostReport() string {
	hostCalls.Lock()
	defer hostCalls.Unlock()
	keys := make([]string, 0, len(hostCalls.n))
	for k := range hostCalls.n {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return hostCalls.n[keys[i]] > hostCalls.n[keys[j]] })
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s %d× %.1f KiB %.1f ms", k, hostCalls.n[k], float64(hostCalls.bytes[k])/1024, float64(hostCalls.ns[k])/1e6))
	}
	clear(hostCalls.n)
	clear(hostCalls.bytes)
	clear(hostCalls.ns)
	return strings.Join(parts, "; ")
}
