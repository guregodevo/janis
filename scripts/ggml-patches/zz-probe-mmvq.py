#!/usr/bin/env python3
"""zz-probe-mmvq.py LLAMA_SRC_DIR: a throwaway probe, not for main. JANIS_NO_MMVQ=1 makes ggml-cuda's dense
matmul skip mul_mat_vec_q for batches of 8 rows or fewer, so every row count runs the same kernels (r95i)."""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/ggml-cuda.cu"
s = p.read_text()
if "janis_no_mmvq" in s:
    sys.exit(0)
old = "src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;"
if s.count(old) != 2:
    sys.exit("zz-probe-mmvq: expected 2 sites, found %d" % s.count(old))
s = s.replace(old, "src1->ne[1] <= MMVQ_MAX_BATCH_SIZE && !janis_no_mmvq();")
anchor = "#ifndef GGML_CUDA_PEER_MAX_BATCH_SIZE"
assert s.count(anchor) == 1, "anchor"
s = s.replace(anchor, "#include <cstdlib>\nstatic bool janis_no_mmvq() { static const bool v = std::getenv(\"JANIS_NO_MMVQ\") != nullptr; return v; }\n\n" + anchor)
p.write_text(s)
print("zz-probe-mmvq: patched", p)
