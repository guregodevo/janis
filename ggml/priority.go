//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // RTLD_DEFAULT on glibc
#endif
#include <dlfcn.h>
#include <stddef.h>
#include "ggml-backend.h"

// memdoorllm_high_priority calls scripts/ggml-patches/stream-priority.py's
// function in the ggml-cuda this process loaded, -1 without it.
static int memdoorllm_high_priority(ggml_backend_t be) {
	const char *libs[] = {"libggml-cuda.so", "libggml-cuda.so.0", NULL};
	void *f = NULL;
	for (int i = 0; libs[i] != NULL && f == NULL; i++) {
		void *h = dlopen(libs[i], RTLD_NOW | RTLD_NOLOAD);
		if (h == NULL) continue;
		f = dlsym(h, "memdoorllm_cuda_stream_high_priority");
		dlclose(h);
	}
	if (f == NULL) f = dlsym(RTLD_DEFAULT, "memdoorllm_cuda_stream_high_priority");
	return f != NULL ? ((int (*)(ggml_backend_t)) f)(be) : -1;
}
*/
import "C"

// HighPriority makes the backend's CUDA stream at the device's highest
// priority, before it has run anything (patch stream-priority.py): its
// kernels are scheduled before another backend instance's when both are
// ready. False when not made (not CUDA, the patch not in, or the backend
// already ran).
func (b *Backend) HighPriority() bool { return C.memdoorllm_high_priority(b.be) == 1 }
