#!/usr/bin/env bash
# Minimal proof-of-concept for MiniMax Sparse Attention (MSA) on 1x B200 (SM100).
#
# Demonstrates the paper's core efficiency claim at the smallest config that
# still illustrates it, using the CuTe-DSL kernel path.
#
# Toolchain notes (the stock RunPod image ships torch 2.4.1+cu124 and no usable
# CUDA toolkit; both are inadequate for Blackwell):
#   - cu128 PyTorch: the stock cu124 build has no sm_100 support.
#   - nvcc 12.8: the MSA q2k->k2q CSR builder (build_k2q_csr.cu) is a torch CUDA
#     cpp_extension compiled at import with -arch=sm_100, so it needs ninja and
#     an nvcc >= 12.8. We provision nvcc from pip wheels (deterministic; the
#     distro apt CUDA repo proved unreliable here) merged into a CUDA_HOME.
#   - nvidia-cutlass-dsl: the attention kernel itself is NVRTC-compiled by this
#     package (no nvcc needed for it).
#
# poc_speedup.py then (1) checks MSA's block-sparse kernel output against the
# repo's PyTorch golden sparse reference, and (2) times sparse_atten_func vs
# torch SDPA full attention across context lengths (paper Fig 4 mechanism).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

echo "=========================================================="
echo " MSA PoC (CuTe-DSL)  |  $(date -u)"
echo "=========================================================="
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || true
echo "os: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"

# ---------------------------------------------------------------------------
# 1. cu128 torch (Blackwell sm_100).  Version floor + --upgrade is load-bearing:
#    a bare "pip install torch" treats the stock cu124 build as satisfying the
#    requirement and never fetches cu128.
# ---------------------------------------------------------------------------
echo "--- installing cu128 torch ---"
pip install -q --upgrade --index-url https://download.pytorch.org/whl/cu128 "torch>=2.7" 2>&1 | tail -2
echo "--- installing CuTe-DSL deps + build tools ---"
pip install -q "nvidia-cutlass-dsl>=4.4.1" "quack-kernels>=0.2.10" "ninja" "pytest" 2>&1 | tail -3

# ---------------------------------------------------------------------------
# 2. nvcc 12.8 for the CSR cpp_extension (-arch=sm_100), provisioned from pip
#    wheels and merged into a single CUDA_HOME tree (symlinks).
# ---------------------------------------------------------------------------
have_nvcc=0
if command -v nvcc >/dev/null 2>&1; then
  v=$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+')
  if [ "${v%.*}" -gt 12 ] || { [ "${v%.*}" -eq 12 ] && [ "${v#*.}" -ge 8 ]; }; then
    have_nvcc=1; export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi
if [ "$have_nvcc" -eq 0 ]; then
  # Try pip wheels first (deterministic, fast). The full nvcc *driver* lives in
  # nvidia-cuda-nvcc-cu12; torch only bundles a slim ptxas-only variant, so we
  # force-reinstall the full wheel and then LOCATE nvcc by scoped find (the
  # bundled slim one may shadow it). If no nvcc driver materializes, fall back
  # to the apt cuda-toolkit-12-8 metapackage.
  echo "--- provisioning nvcc 12.8: pip wheels ---"
  pip install -q --force-reinstall --no-deps "nvidia-cuda-nvcc-cu12~=12.8.0" 2>&1 | tail -1 || true
  pip install -q "nvidia-cuda-runtime-cu12~=12.8.0" "nvidia-cuda-cccl-cu12~=12.8.0" \
      "nvidia-cuda-nvrtc-cu12~=12.8.0" 2>&1 | tail -1 || true
  NVD=$(python -c "import nvidia; print(nvidia.__path__[0])")
  NVCC_SRC=$(find "$NVD" -type f -name nvcc 2>/dev/null | head -1 || true)
  echo "nvcc driver found at: ${NVCC_SRC:-NONE}"
  if [ -n "$NVCC_SRC" ]; then
    NVBIN=$(dirname "$NVCC_SRC"); NVROOT=$(dirname "$NVBIN")
    export CUDA_HOME=/opt/cudahome
    rm -rf "$CUDA_HOME"; mkdir -p "$CUDA_HOME/bin" "$CUDA_HOME/include" "$CUDA_HOME/lib64"
    cp -asn "$NVBIN/." "$CUDA_HOME/bin/" 2>/dev/null || true
    [ -d "$NVROOT/nvvm" ] && ln -sfn "$NVROOT/nvvm" "$CUDA_HOME/nvvm"
    for p in cuda_nvcc cuda_runtime cuda_cccl cuda_nvrtc; do
      [ -d "$NVD/$p/include" ] && cp -asn "$NVD/$p/include/." "$CUDA_HOME/include/" 2>/dev/null || true
    done
    for p in cuda_runtime cuda_nvcc cuda_nvrtc; do
      [ -d "$NVD/$p/lib" ] && cp -asn "$NVD/$p/lib/." "$CUDA_HOME/lib64/" 2>/dev/null || true
    done
    ln -sfn "$CUDA_HOME" /usr/local/cuda
  else
    echo "--- pip wheel has no nvcc driver; falling back to apt cuda-toolkit-12-8 ---"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq apt-utils ca-certificates gnupg wget >/dev/null 2>&1 || true
    wget -qO /tmp/cuda-keyring.deb \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 || true
    apt-get update -qq
    apt-get install -y -qq cuda-toolkit-12-8 >/dev/null
    export CUDA_HOME=/usr/local/cuda-12.8
    ln -sfn /usr/local/cuda-12.8 /usr/local/cuda
  fi
  echo "CUDA_HOME=$CUDA_HOME"; echo "bin:"; ls "$CUDA_HOME/bin" 2>/dev/null | tr '\n' ' '; echo
fi
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
command -v g++ >/dev/null 2>&1 || { echo "installing g++"; apt-get update -qq && apt-get install -y -qq g++ >/dev/null 2>&1 || true; }
echo "nvcc: $(nvcc --version | grep release || echo MISSING)"

# Verify nvcc can actually target sm_100 before we lean on it.
echo '__global__ void k(){}' > /tmp/_t.cu
if nvcc -arch=sm_100 -c /tmp/_t.cu -o /tmp/_t.o 2>/tmp/_nvcc.err; then
  echo "nvcc sm_100 compile: OK"
else
  echo "nvcc sm_100 compile: FAILED"; cat /tmp/_nvcc.err; exit 1
fi

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import torch; p=torch.cuda.get_device_properties(0); print('torch', torch.__version__, 'cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0), 'sm', p.major, p.minor)"

echo ""
echo "=========================================================="
echo " Run PoC  (first calls JIT-compile CSR .cu + NVRTC kernel; ~minutes)"
echo "=========================================================="
cd "$ROOT/python/fmha_sm100/cute"
python poc_speedup.py

echo ""
echo "PoC complete. Artifacts in .openresearch/artifacts/ (EVAL.md, speedup.tsv)."
