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
# The kernels are SM100-only and JIT-compiled at runtime, so the script first
# provisions a Blackwell-capable toolchain:
#   - CUDA 12.8 toolkit (nvcc) for the csrc JIT path (sm_100a).
#   - cu128 PyTorch (the stock image ships cu124, which has no sm_100 support).
#   - nvidia-cutlass-dsl + quack-kernels (importing fmha_sm100 eagerly imports
#     the CuTe-DSL stack).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
ART="$ROOT/.openresearch/artifacts"
mkdir -p "$ART"

echo "=========================================================="
echo " MSA PoC  |  $(date -u)"
echo "=========================================================="
echo "--- GPU ---"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || true

# ---------------------------------------------------------------------------
# 1. CUDA 12.8 toolkit (nvcc).  The stock image has no nvcc (or only 12.4,
#    which cannot target sm_100a).  Install 12.8 via the NVIDIA apt repo.
# ---------------------------------------------------------------------------
need_nvcc=1
if command -v nvcc >/dev/null 2>&1; then
  ver=$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+')
  major=${ver%.*}; minor=${ver#*.}
  if [ "$major" -gt 12 ] || { [ "$major" -eq 12 ] && [ "$minor" -ge 8 ]; }; then need_nvcc=0; fi
fi
if [ "$need_nvcc" -eq 1 ]; then
  echo "--- installing CUDA 12.8 toolkit (nvcc) via apt ---"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq wget >/dev/null
  cd /tmp
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i cuda-keyring_1.1-1_all.deb >/dev/null 2>&1
  apt-get update -qq
  apt-get install -y -qq cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-crt-12-8 \
      libcublas-dev-12-8 >/dev/null
  cd "$ROOT"
fi
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
echo "nvcc: $(nvcc --version | tail -2 | head -1)"

# ---------------------------------------------------------------------------
# 2. CUTLASS headers.  The orx project is a flat copy, so the git submodule at
#    python/fmha_sm100/cutlass is empty; JIT needs include/ + tools/util/include/.
# ---------------------------------------------------------------------------
CUTLASS_DIR="$ROOT/python/fmha_sm100/cutlass"
if [ ! -f "$CUTLASS_DIR/include/cutlass/cutlass.h" ]; then
  echo "--- cloning CUTLASS headers (submodule was empty) ---"
  rm -rf "$CUTLASS_DIR"
  git clone --depth 1 https://github.com/NVIDIA/cutlass.git "$CUTLASS_DIR" 2>&1 | tail -1
fi
echo "cutlass: $(git -C "$CUTLASS_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# ---------------------------------------------------------------------------
# 3. Python deps.  cu128 torch first (sm_100), then the package + runtime deps.
# ---------------------------------------------------------------------------
echo "--- installing cu128 torch ---"
pip install -q --index-url https://download.pytorch.org/whl/cu128 torch 2>&1 | tail -2
echo "--- installing fmha_sm100 + csrc/cute deps ---"
pip install -q --no-deps -e . 2>&1 | tail -2 || true
pip install -q "apache-tvm-ffi" "jinja2" "ninja" "pybind11" "cuda-python" \
    "nvidia-cutlass-dsl>=4.4.1" "quack-kernels>=0.2.10" 2>&1 | tail -3

export PYTHONUNBUFFERED=1
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); p=torch.cuda.get_device_properties(0); print('dev', torch.cuda.get_device_name(0), 'sm', p.major, p.minor)"

echo ""
echo "=========================================================="
echo " 1. Smoke: JIT-compile sparse_topk_select indexer (cold nvcc ~minutes)"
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
SEQS="8192,16384,32768,65536,131072"
COMMON="--dtype bf16 --tp 1 --output_mode o --head-dim 128 --blk-kv 128 --dry-run-ms 50 --repeat-ms 300 --seqs $SEQS"
echo "--- dense prefill ---"
python benchmarks/bench_sparse_attention_ops.py $COMMON --sections prefill        -o "$ART/dense_prefill.tsv"
TOPKS="4 8 16 32"
SPARSE_TSVS=()
for K in $TOPKS; do
  echo "--- sparse prefill (topk=$K) ---"
  python benchmarks/bench_sparse_attention_ops.py $COMMON --sections sparse_prefill --topk "$K" -o "$ART/sparse_prefill_topk${K}.tsv"
  SPARSE_TSVS+=("$ART/sparse_prefill_topk${K}.tsv")
done

echo ""
echo "=========================================================="
echo " 4. Analyze: speedup table -> EVAL.md"
echo "=========================================================="
python analyze_poc.py "$ART/dense_prefill.tsv" "$ART/correctness.log" "$ART/EVAL.md" "${SPARSE_TSVS[@]}"
cp "$ART/EVAL.md" "$ROOT/EVAL.md"
echo ""
echo "===== EVAL.md ====="
cat "$ROOT/EVAL.md"
echo ""
echo "PoC complete."
