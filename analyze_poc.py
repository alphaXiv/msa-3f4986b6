#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize the MSA PoC: pair dense vs sparse prefill latency by context length
across a sweep of sparse topk values, compute the speedup at each topk, fold in
the correctness result, and write EVAL.md.

Usage: analyze_poc.py <dense.tsv> <correctness.log> <out_eval.md> <sparse_topkK.tsv>...

Each sparse TSV's topk is parsed from its filename (``...topk{K}.tsv``).
"""
import os
import re
import sys


def load_tsv(path):
    """Return {q_len: latency_ms} from a bench TSV (header + tab rows)."""
    rows = {}
    try:
        with open(path) as f:
            header = f.readline().rstrip("\n").split("\t")
            qi = header.index("q_len")
            li = header.index("latency_ms")
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(qi, li):
                    continue
                try:
                    rows[int(parts[qi])] = float(parts[li])
                except ValueError:
                    continue
    except FileNotFoundError:
        pass
    return rows


def parse_topk(path):
    m = re.search(r"topk(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None


def main():
    dense_p, corr_p, out_p = sys.argv[1:4]
    sparse_paths = sys.argv[4:]
    dense = load_tsv(dense_p)

    # {topk: {q_len: ms}}, sorted by topk
    sparse_by_k = {}
    for p in sparse_paths:
        k = parse_topk(p)
        if k is None:
            continue
        sparse_by_k[k] = load_tsv(p)
    topks = sorted(sparse_by_k)

    # correctness verdict
    corr_txt = ""
    try:
        with open(corr_p) as f:
            corr_txt = f.read()
    except FileNotFoundError:
        pass
    all_pass = "All tests PASSED" in corr_txt
    n_pass = corr_txt.count("[PASS]")
    n_fail = corr_txt.count("[FAIL]")

    seqs = sorted(set(dense).union(*(sparse_by_k[k] for k in topks)))
    lines = []
    lines.append("# MSA PoC results\n")
    lines.append("## 1. Quality: sparse kernel vs PyTorch dense reference\n")
    if all_pass:
        lines.append(f"**PASS** — all {n_pass} sparse-attention cases match the "
                     f"PyTorch dense reference (cosine similarity > 0.9999), "
                     f"{n_fail} failures.\n")
    else:
        lines.append(f"Correctness: {n_pass} PASS / {n_fail} FAIL "
                     f"(see correctness.log).\n")

    lines.append("\n## 2. Speedup: dense vs sparse prefill across topk "
                 "(bf16, TP1, page=128)\n")
    # one speedup column per topk; sparse ms columns omitted to keep the table
    # readable when sweeping. Raw latencies are in the per-topk TSVs.
    header = "| ctx (q=kv) | dense ms |" + "".join(f" topk={k} speedup |" for k in topks)
    sep = "|---:|---:|" + "".join("---:|" for _ in topks)
    lines.append(header)
    lines.append(sep)
    best = {k: None for k in topks}  # best (ctx, speedup) per topk
    for s in seqs:
        d = dense.get(s)
        cells = [str(s), f"{d:.3f}" if d else "-"]
        for k in topks:
            sp = sparse_by_k[k].get(s)
            if d and sp and sp > 0:
                spd = d / sp
                if best[k] is None or spd > best[k][1]:
                    best[k] = (s, spd)
                cells.append(f"{spd:.2f}x")
            else:
                cells.append("-")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    for k in topks:
        if best[k] is not None:
            ctx, spd = best[k]
            budget = k * 128
            lines.append(f"- topk={k} (KV budget {budget} tokens): peak "
                         f"**{spd:.2f}x** at ctx={ctx}.")
    lines.append("")
    lines.append("Each sparse run keeps a fixed budget of topk*page KV tokens "
                 "per query, so cost is roughly flat in context length while "
                 "dense grows quadratically; sweeping topk in {4,8,16,32} maps "
                 "the speedup/quality knob the kernel exposes (paper Fig 4).\n")

    out = "\n".join(lines)
    with open(out_p, "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
