#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Minimal MSA proof-of-concept (CuTe-DSL path, NVRTC-compiled, no nvcc).

Two core-claim checks on a single B200 (SM100):

  (1) QUALITY (kernel correctness): the MSA block-sparse attention kernel output
      matches the repository's PyTorch golden sparse reference (high cosine
      similarity).  This is the kernel-level form of the paper's quality claim;
      end-task parity vs full attention (Table 2) is a training-time result and
      is out of scope for a kernel repro.

  (2) SPEEDUP: MSA sparse prefill keeps a fixed KV budget (topk*blk = 16*128 =
      2048 tokens / query) while dense full attention grows with context, so the
      wall-clock speedup grows with sequence length.  This is the mechanism
      behind the paper's Fig 4 prefill speedup.

We reuse the repo's own input builder (`_build_sparse_inputs`) and golden
reference (`_reference_varlen_forward`) from the test module, then time the
public `sparse_atten_func` against torch SDPA full attention at the same shapes.
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import test_sparse_atten as T
from interface import sparse_atten_func

ROOT = Path(__file__).resolve().parents[3]          # repo root
ART = ROOT / ".openresearch" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

HEAD_KV = 4
QHEAD_PER_KV = 16            # h_q = 64, h_kv = 4 -> GQA, matches paper attn config
H_Q = HEAD_KV * QHEAD_PER_KV
DIM = 128
BLK = 128
TOPK = 16                    # k*blk = 2048 KV-token budget per query
DTYPE = torch.bfloat16

SPEEDUP_SEQS = [8192, 16384, 32768, 65536, 131072]
# The PyTorch golden reference materializes a full O(S^2 * H) score matrix, so
# correctness is checked only at small S (the kernel is shape-agnostic; matching
# the reference at these lengths validates it).
CORRECTNESS_SEQS = [4096, 8192]


def free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def bench_ms(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def make_sparse_call(inp):
    q, k, v = inp["q"], inp["k"], inp["v"]

    def call():
        return sparse_atten_func(
            q, k, v,
            inp["k2q_row_ptr"], inp["k2q_q_indices"], TOPK,
            blk_kv=BLK, causal=True, softmax_scale=inp["softmax_scale"],
            cu_seqlens_q=inp["cu_seqlens_q"], cu_seqlens_k=inp["cu_seqlens_k"],
            max_seqlen_q=inp["max_seqlen_q"], max_seqlen_k=inp["max_seqlen_k"],
            schedule=inp["schedule"], return_softmax_lse=True,
        )
    return call


def make_dense_call(inp, S):
    # [total, h, d] (batch=1) -> [1, h, S, d]; expand GQA KV to all q heads.
    q, k, v = inp["q"], inp["k"], inp["v"]
    qd = q.view(1, S, H_Q, DIM).transpose(1, 2).contiguous()
    kd = k.view(1, S, HEAD_KV, DIM).transpose(1, 2)
    vd = v.view(1, S, HEAD_KV, DIM).transpose(1, 2)
    kd = kd.repeat_interleave(QHEAD_PER_KV, dim=1).contiguous()
    vd = vd.repeat_interleave(QHEAD_PER_KV, dim=1).contiguous()
    scale = inp["softmax_scale"]

    def call():
        return F.scaled_dot_product_attention(qd, kd, vd, is_causal=True, scale=scale)
    return call


def correctness(S):
    inp = T._build_sparse_inputs(
        q_lens=(S,), k_lens=(S,), head_kv=HEAD_KV, qhead_per_kv=QHEAD_PER_KV,
        dim=DIM, topk=TOPK, blk_kv=BLK, causal=True, dtype=DTYPE,
    )
    out, lse = make_sparse_call(inp)()
    out_ref, _ = T._reference_varlen_forward(
        inp["q"].float(), inp["k"].float(), inp["v"].float(), inp["q2k"],
        q_lens=(S,), k_lens=(S,), blk_kv=BLK, causal=True,
        softmax_scale=inp["softmax_scale"], upcast=True,
    )
    valid = ~out_ref.isnan()
    cos = F.cosine_similarity(
        out[valid].float().reshape(-1), out_ref[valid].reshape(-1), dim=0
    ).item()
    max_diff = (out[valid].float() - out_ref[valid]).abs().max().item()
    print(f"  [correctness] S={S}: cos_sim={cos:.6f}, max_abs_diff={max_diff:.4f}")
    del inp, out, lse, out_ref, valid
    free()
    return cos, max_diff


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"device: {torch.cuda.get_device_name(0)}  sm_{p.major}{p.minor}  "
          f"torch {torch.__version__} cuda {torch.version.cuda}")
    if p.major != 10:
        print("WARNING: not an SM100 device; kernels expect Blackwell")

    print("\n=== 1. Quality: MSA sparse kernel vs PyTorch golden sparse reference ===")
    corr = {}
    for S in CORRECTNESS_SEQS:
        corr[S] = correctness(S)
    all_ok = all(c > 0.999 for c, _ in corr.values())

    print("\n=== 2. Speedup: MSA sparse prefill vs dense full attention ===")
    rows = []
    # Per-S optional FP8-KV-cache timing (BF16 Q + FP8 K/V via the
    # mixed-dtype path in _resolve_forward_mma_dtypes).  Currently only
    # populated at S=65536 to isolate the compounding gain from KV-cache
    # quantization on top of block sparsity.
    fp8_kv_ms_by_S: dict[int, float] = {}
    for S in SPEEDUP_SEQS:
        inp = T._build_sparse_inputs(
            q_lens=(S,), k_lens=(S,), head_kv=HEAD_KV, qhead_per_kv=QHEAD_PER_KV,
            dim=DIM, topk=TOPK, blk_kv=BLK, causal=True, dtype=DTYPE,
        )
        sparse_call = make_sparse_call(inp)
        sp = bench_ms(sparse_call)
        del sparse_call
        free()
        if S == 65536:
            # Cast the KV cache to FP8 E4M3 in place and re-time the sparse
            # kernel.  sparse_atten_func / _resolve_forward_mma_dtypes accept
            # BF16 Q + FP8 K/V and stage K/V back to BF16 for MMA, so this
            # measures KV-cache quantization alone (no Q-side change).
            inp["k"] = inp["k"].to(torch.float8_e4m3fn)
            inp["v"] = inp["v"].to(torch.float8_e4m3fn)
            fp8_sparse_call = make_sparse_call(inp)
            fp8_sp = bench_ms(fp8_sparse_call)
            fp8_kv_ms_by_S[S] = fp8_sp
            del fp8_sparse_call
            free()
        dense_call = make_dense_call(inp, S)
        dn = bench_ms(dense_call)
        spd = dn / sp
        rows.append((S, dn, sp, spd))
        extra = ""
        if S in fp8_kv_ms_by_S:
            extra = (
                f"  fp8_kv_sparse={fp8_kv_ms_by_S[S]:8.3f}ms"
                f"  fp8_kv/bf16_sparse={sp / fp8_kv_ms_by_S[S]:5.2f}x"
            )
        print(
            f"  S={S:>7}  dense={dn:8.3f}ms  sparse={sp:8.3f}ms  "
            f"speedup={spd:5.2f}x{extra}"
        )
        del inp, dense_call
        free()

    # ---- write EVAL.md ----
    lines = ["# MSA PoC results\n"]
    lines.append("## 1. Quality: sparse kernel vs PyTorch golden sparse reference\n")
    verdict = "PASS" if all_ok else "FAIL"
    lines.append(f"**{verdict}** — MSA block-sparse kernel output matches the "
                 f"golden reference.\n")
    lines.append("| ctx | cosine sim | max abs diff |")
    lines.append("|---:|---:|---:|")
    for S, (c, md) in corr.items():
        lines.append(f"| {S} | {c:.6f} | {md:.4f} |")
    lines.append("")
    lines.append("## 2. Speedup: sparse prefill vs dense full attention "
                 "(bf16, h_q=64/h_kv=4, topk=16, page=128)\n")
    lines.append(
        "The `fp8_kv ms` column is BF16 Q with the K/V cache cast to "
        "FP8 E4M3 (staged back to BF16 for MMA via the mixed-dtype path) "
        "and isolates the compounding gain from KV-cache quantization on "
        "top of block sparsity. It is reported only at the longest context "
        "where the KV-cache DRAM cost dominates.\n"
    )
    lines.append(
        "| ctx (q=kv) | dense ms | sparse ms | speedup | fp8_kv ms | "
        "speedup over bf16 sparse |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|")
    best = rows[-1]
    for S, dn, sp, spd in rows:
        if S in fp8_kv_ms_by_S:
            fp8_sp = fp8_kv_ms_by_S[S]
            fp8_ratio = sp / fp8_sp
            lines.append(
                f"| {S} | {dn:.3f} | {sp:.3f} | {spd:.2f}x | "
                f"{fp8_sp:.3f} | {fp8_ratio:.2f}x |"
            )
        else:
            lines.append(
                f"| {S} | {dn:.3f} | {sp:.3f} | {spd:.2f}x | - | - |"
            )
    lines.append("")
    lines.append(f"Speedup grows with context: at ctx={best[0]} MSA sparse prefill "
                 f"is **{best[3]:.2f}x** faster than dense full attention. Sparse "
                 f"keeps a fixed {TOPK*BLK}-token KV budget per query while dense "
                 f"cost grows with sequence length (paper Fig 4 mechanism).\n")
    if 65536 in fp8_kv_ms_by_S:
        fp8_sp = fp8_kv_ms_by_S[65536]
        # find bf16 sparse ms at S=65536
        bf16_sp_65k = next(sp for S, _, sp, _ in rows if S == 65536)
        lines.append(
            f"At ctx=65536, casting only the KV cache to FP8 E4M3 (BF16 Q "
            f"unchanged) gives an additional **{bf16_sp_65k / fp8_sp:.2f}x** "
            f"speedup over the BF16 sparse kernel ({bf16_sp_65k:.3f}ms -> "
            f"{fp8_sp:.3f}ms). This is a separate paper claim from the "
            f"topk-budget mechanism — KV-cache quantization compounds with "
            f"block sparsity.\n"
        )
    eval_md = "\n".join(lines)
    (ART / "EVAL.md").write_text(eval_md)
    (ROOT / "EVAL.md").write_text(eval_md)

    # ---- machine-readable companion ----
    with open(ART / "speedup.tsv", "w") as f:
        f.write("ctx\tdense_ms\tsparse_ms\tspeedup\tfp8_kv_ms\tspeedup_over_bf16_sparse\n")
        for S, dn, sp, spd in rows:
            if S in fp8_kv_ms_by_S:
                fp8_sp = fp8_kv_ms_by_S[S]
                f.write(
                    f"{S}\t{dn:.4f}\t{sp:.4f}\t{spd:.4f}\t"
                    f"{fp8_sp:.4f}\t{sp / fp8_sp:.4f}\n"
                )
            else:
                f.write(f"{S}\t{dn:.4f}\t{sp:.4f}\t{spd:.4f}\t\t\n")

    print("\n===== EVAL.md =====")
    print(eval_md)
    if not all_ok:
        sys.exit("correctness check failed")


if __name__ == "__main__":
    main()
