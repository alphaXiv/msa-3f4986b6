#!/usr/bin/env bash
# Minimal proof-of-concept for MiniMax Sparse Attention (MSA) on 1x B200 (SM100).
#
# Demonstrates the paper's two core claims at the smallest config that still
# illustrates them:
#   (1) QUALITY: the MSA sparse-attention kernel output matches a PyTorch dense
#       reference (cosine similarity > 0.9999).  -> paper Table 2 ("on par with
#       full attention").
#   (2) SPEEDUP: sparse prefill is faster than dense FlashAttention prefill, and
#       the speedup grows with context length.  -> paper Fig 4 (14.2x prefill
#       speedup at 1M tokens).
#
# The csrc JIT stack (dense FMHA + sparse_topk_select + sparse FMHA) is the only
# thing the bf16 path needs, so we install just its deps (no nvidia-cutlass-dsl /
# quack-kernels, which are for the nvfp4 / decode CuTe-DSL path).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
ART="$ROOT/.openresearch/artifacts"
mkdir -p "$ART"

echo "=========================================================="
echo " MSA PoC  |  $(date -u)"
echo "=========================================================="
echo "--- GPU / toolchain ---"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || true
which nvcc && nvcc --version || echo "WARNING: nvcc not on PATH"
python -c "import sys; print('python', sys.version)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('dev', torch.cuda.get_device_name(0)); p=torch.cuda.get_device_properties(0); print('sm', p.major, p.minor)"

# --- CUTLASS headers: the orx project is a flat copy of the repo, so the git
#     submodule at python/fmha_sm100/cutlass is empty. JIT needs include/ and
#     tools/util/include/. Clone it if absent. ---
CUTLASS_DIR="$ROOT/python/fmha_sm100/cutlass"
if [ ! -f "$CUTLASS_DIR/include/cutlass/cutlass.h" ]; then
  echo "--- cloning CUTLASS headers (submodule was empty) ---"
  rm -rf "$CUTLASS_DIR"
  git clone --depth 1 https://github.com/NVIDIA/cutlass.git "$CUTLASS_DIR"
fi
echo "cutlass: $(git -C "$CUTLASS_DIR" describe --tags --always 2>/dev/null || echo unknown)"

# --- Install package + the csrc-path runtime deps only (keep existing torch). ---
echo "--- pip install (no-deps pkg + csrc deps) ---"
pip install -q --no-deps -e . 2>&1 | tail -3 || true
pip install -q "apache-tvm-ffi" "jinja2" "ninja" "pybind11" 2>&1 | tail -3

export PYTHONUNBUFFERED=1

echo ""
echo "=========================================================="
echo " 1. Smoke: JIT-compile sparse_topk_select indexer"
echo "=========================================================="
python tests/smoke/test_sparse_topk_forced.py

echo ""
echo "=========================================================="
echo " 2. Quality: sparse kernel vs PyTorch dense reference"
echo "=========================================================="
python tests/regression/test_sparse_attn.py 2>&1 | tee "$ART/correctness.log"

echo ""
echo "=========================================================="
echo " 3. Speedup: dense vs sparse prefill across context lengths"
echo "=========================================================="
SEQS="8192,16384,32768,65536,131072,262144"
COMMON="--dtype bf16 --tp 1 --output_mode o --head-dim 128 --blk-kv 128 --dry-run-ms 50 --repeat-ms 300 --seqs $SEQS"
echo "--- dense prefill ---"
python benchmarks/bench_sparse_attention_ops.py $COMMON --sections prefill        -o "$ART/dense_prefill.tsv"
echo "--- sparse prefill (topk=16) ---"
python benchmarks/bench_sparse_attention_ops.py $COMMON --sections sparse_prefill --topk 16 -o "$ART/sparse_prefill.tsv"

echo ""
echo "=========================================================="
echo " 4. Decode speedup: paged dense vs sparse decode (q=8, MBU)"
echo "=========================================================="
python benchmarks/bench_sparse_attention_ops.py --dtype bf16 --tp 1 --output_mode o \
    --head-dim 128 --blk-kv 128 --dry-run-ms 50 --repeat-ms 300 \
    --sections sparse_decode --topk 16 \
    --decode-k 8192,32768,131072 --decode-b 16,64 \
    -o "$ART/sparse_decode.tsv"

echo ""
echo "=========================================================="
echo " 5. Analyze: speedup table -> EVAL.md"
echo "=========================================================="
python analyze_poc.py "$ART/dense_prefill.tsv" "$ART/sparse_prefill.tsv" "$ART/correctness.log" "$ART/EVAL.md" "$ART/sparse_decode.tsv"
cp "$ART/EVAL.md" "$ROOT/EVAL.md"
echo ""
echo "===== EVAL.md ====="
cat "$ROOT/EVAL.md"
echo ""
echo "PoC complete."
