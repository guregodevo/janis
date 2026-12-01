//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
)

// copyLog (JANIS_GGML_COPYLOG=1) counts the bytes of every copy node a
// backend method builds (CPY, CONT, DUP, CONCAT), by the method and the model
// code that called it, and prints them with the resident report: what a
// forward copies, and where, so a change can show it copies less. The
// delta net of the 0.8B copied 425 MiB a 200-token prompt before its prompt
// paths read their inputs where they lie, 87 MiB after (2026-12-01).
var copyLog = os.Getenv("JANIS_GGML_COPYLOG") == "1"

var copies = struct {
	sync.Mutex
	bytes map[string]int64
}{bytes: map[string]int64{}}

// countCopies adds the copy nodes made in ctx after before (nil: from the
// first) to the count of the backend method that made them, and returns the
// last node of ctx.
func countCopies(ctx *C.struct_ggml_context, before *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	t := C.ggml_get_first_tensor(ctx)
	if before != nil {
		t = C.ggml_get_next_tensor(ctx, before)
	}
	last := before
	var site string
	for ; t != nil; t = C.ggml_get_next_tensor(ctx, t) {
		last = t
		switch t.op {
		case C.GGML_OP_CPY, C.GGML_OP_CONT, C.GGML_OP_DUP, C.GGML_OP_CONCAT:
			if site == "" {
				site = copySite()
			}
			copies.Lock()
			copies.bytes[C.GoString(C.ggml_op_name(t.op))+" "+site] += int64(C.ggml_nbytes(t))
			copies.Unlock()
		}
	}
	return last
}

// copySite names the backend method that built a node and the first caller
// outside the backend.
func copySite() string {
	pc := make([]uintptr, 10)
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

// CopiesReport is the copy bytes counted since the last report, largest
// first, and resets the count.
func CopiesReport() string {
	copies.Lock()
	defer copies.Unlock()
	type kv struct {
		k string
		v int64
	}
	var all []kv
	var sum int64
	for k, v := range copies.bytes {
		all = append(all, kv{k, v})
		sum += v
	}
	clear(copies.bytes)
	sort.Slice(all, func(i, j int) bool { return all[i].v > all[j].v })
	parts := []string{fmt.Sprintf("%.1f MiB", float64(sum)/(1<<20))}
	for _, e := range all {
		parts = append(parts, fmt.Sprintf("%s %.1f", e.k, float64(e.v)/(1<<20)))
	}
	return strings.Join(parts, "; ")
}
