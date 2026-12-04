#!/usr/bin/env python3
"""stream-priority.py LLAMA_SRC_DIR: memdoorllm_cuda_stream_high_priority(backend) creates a CUDA backend's main stream at
the device's highest priority, before the backend has run anything (its stream does not exist yet; ggml creates it
on first use, at the default priority). memdoorllm reads a prompt on a second backend instance beside the decode
steps (llm's asyncPrompt): with its stream first, the prompt's kernels are scheduled before the steps' when both
are ready, and the steps fill the gaps. Returns 1 when it made the stream, 0 when the backend is not CUDA or its
stream exists. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/ggml-cuda.cu"
s = p.read_text()
MARK = "memdoorllm_cuda_stream_high_priority"
if MARK in s:
    sys.exit(0)
s += '''
// memdoorllm: the backend's main stream at the device's highest priority (scripts/ggml-patches/stream-priority.py).
extern "C" __attribute__((visibility("default"))) int memdoorllm_cuda_stream_high_priority(ggml_backend_t backend) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) {
        return 0;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (ctx->streams[ctx->device][0] != nullptr) {
        return 0;
    }
    int least = 0, greatest = 0;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CUDA_CHECK(cudaStreamCreateWithPriority(&ctx->streams[ctx->device][0], cudaStreamNonBlocking, greatest));
    return 1;
}
'''
p.write_text(s)
print("stream-priority: patched", p)
