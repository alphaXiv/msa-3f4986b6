#!/usr/bin/env bash
# Minimal proof-of-concept for MiniMax Sparse Attention (MSA) on 1x B200 (SM100).
#
# Demonstrates the paper's core efficiency claim at the smallest config that
# still illustrates it, using the CuTe-DSL kernel path. That path JIT-compiles
# via NVRTC bundled inside the nvidia-cutlass-dsl pip package, so it needs NO
# system CUDA toolkit (nvcc) and NO CUTLASS C++ submodule. The only host
# requirement is a Blackwell-capable PyTorch (the stock image ships cu124, which
# has no sm_100 support), so we install cu128 torch first.
#
# poc_speedup.py then:
#   (1) checks MSA's block-sparse kernel output against the repo's PyTorch golden
#       sparse reference (kernel correctness == quality claim at kernel level);
#   (2) times sparse_atten_func vs torch SDPA full attention across context
#       lengths, showing the speedup grows with length (paper Fig 4 mechanism).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

echo "=========================================================="
echo " MSA PoC (CuTe-DSL / NVRTC)  |  $(date -u)"
echo "=========================================================="
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || true

echo "--- installing cu128 torch (Blackwell sm_100) ---"
# Version floor + --upgrade is load-bearing: the stock image ships
# torch 2.4.1+cu124 (no sm_100), and a bare "pip install torch" treats that as
# already satisfying the requirement and never fetches the cu128 build.
pip install -q --upgrade --index-url https://download.pytorch.org/whl/cu128 "torch>=2.7" 2>&1 | tail -2
echo "--- installing CuTe-DSL sparse-attention deps (NVRTC, no nvcc) ---"
pip install -q "nvidia-cutlass-dsl>=4.4.1" "quack-kernels>=0.2.10" "pytest" 2>&1 | tail -3

export PYTHONUNBUFFERED=1
python -c "import torch; p=torch.cuda.get_device_properties(0); print('torch', torch.__version__, 'cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0), 'sm', p.major, p.minor)"

echo ""
echo "=========================================================="
echo " Run PoC  (first sparse call NVRTC-compiles the kernel; ~minutes)"
echo "=========================================================="
cd "$ROOT/python/fmha_sm100/cute"
python poc_speedup.py

echo ""
echo "PoC complete. Artifacts in .openresearch/artifacts/ (EVAL.md, speedup.tsv)."
