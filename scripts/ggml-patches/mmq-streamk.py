#!/usr/bin/env python3
"""mmq-streamk.py LLAMA_SRC_DIR: ggml-cuda's quantized matmul (mul_mat_q) splits its tiles over the SMs and merges the
pieces (stream-k) on every NVIDIA GPU from Volta; JANIS_MMQ_NO_STREAMK=1 (read once) gives each tile to one block
instead, as upstream llama.cpp's per-shape table does for some shapes. A 20-row decode step of the 27B on an RTX 5090
ran 258 fix-up kernels, ~1.0 ms of its ~19 ms (r89b): for measuring whether the step is shorter without them.
Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq.cu"
s = p.read_text()
MARK = "// janis: mmq-streamk"
if MARK in s:
    sys.exit(0)
old = '''    const bool use_stream_k = (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA)
                            || GGML_CUDA_CC_IS_CDNA(cc);'''
n = s.count(old)
if n < 1:
    sys.exit("mmq-streamk: stream-k choice not found")
new = '''    const bool use_stream_k = ((GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA)
                            || GGML_CUDA_CC_IS_CDNA(cc)) && !janis_mmq_no_stream_k(); ''' + MARK
s = s.replace(old, new)
s = s.replace('#include "mmq.cuh"', '#include "mmq.cuh"\n#include <cstdlib>\n\n' + MARK + '''
static bool janis_mmq_no_stream_k() {
    static const bool off = [] { const char * v = std::getenv("JANIS_MMQ_NO_STREAMK"); return v != nullptr && v[0] == '1'; }();
    return off;
}''', 1)
p.write_text(s)
print(f"mmq-streamk: patched {n} choice(s) in", p)
