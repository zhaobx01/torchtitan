#!/usr/bin/env python3
"""Summarize 3D+1M and 3D+2M DeepSeek-V3 baseline runs into JSON & Markdown.

Only parses logs that have a sibling ``*.meta.json`` produced by
``run_3d_baseline.sh`` (so unrelated logs are never swept in).

For 200-step benchmark runs, strictly excludes the first 20 warmup steps and
computes steady-state metrics over steps 21..200 (180 steps).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(
    r"step:\s*(\d+)\s+"
    r"loss:\s*([+-]?(?:[\d.]+(?:[Ee][+-]?\d+)?|nan|inf|NaN|Inf))\s+"
    r"grad_norm:\s*([+-]?(?:[\d.]+(?:[Ee][+-]?\d+)?|nan|inf|NaN|Inf))\s+"
    r"memory:\s*([\d.]+)GiB\(([\d.]+)%\)\s+"
    r"tps:\s*([\d,]+(?:\.\d+)?)\s+"
    r"tflops:\s*([\d.]+)\s+"
    r"mfu:\s*([\d.]+)%"
)
OOM_RE = re.compile(
    r"OutOfMemoryError|HIP out of memory|CUDA out of memory", re.IGNORECASE
)
SHORT_CIRCUIT_RE = re.compile(
    r"grouped_mm summary:\s*rank=(\d+)\s+empty_short_circuits=(\d+)"
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def parse_run(meta_path: Path, warmup_steps: int = 20) -> dict:
    meta = json.loads(meta_path.read_text(errors="replace"))
    log_path = meta_path.with_suffix("").with_suffix(".log")
    if not log_path.exists():
        log_path = Path(meta.get("log", ""))

    raw_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    text = ANSI_RE.sub("", raw_text)

    mode = meta.get("mode", "unknown")
    target_steps = int(meta.get("steps", 0))
    tokens_per_rank = int(meta.get("tokens_per_rank", 2048))
    start_step = (warmup_steps + 1) if (mode == "bench" and target_steps > warmup_steps) else 2

    # Deduplicate by step (in case multiple ranks were logged, keep rank0 / first seen per step)
    step_records: dict[int, dict] = {}
    mem_gib_all: list[float] = []
    mem_pct_all: list[float] = []
    nan_count = 0

    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        st = int(m.group(1))
        loss_raw = m.group(2)
        mem_gib = float(m.group(4))
        mem_pct = float(m.group(5))
        tps = float(m.group(6).replace(",", ""))
        tflops = float(m.group(7))
        mfu = float(m.group(8))

        mem_gib_all.append(mem_gib)
        mem_pct_all.append(mem_pct)

        try:
            loss_val = float(loss_raw)
            if math.isnan(loss_val) or math.isinf(loss_val):
                nan_count += 1
                loss_val = None
        except ValueError:
            nan_count += 1
            loss_val = None

        if st not in step_records:
            step_ms = (tokens_per_rank / tps) * 1000.0 if tps > 0 else 0.0
            step_records[st] = {
                "step": st,
                "loss": loss_val,
                "mem_gib": mem_gib,
                "mem_pct": mem_pct,
                "tps": tps,
                "step_ms": step_ms,
                "tflops": tflops,
                "mfu": mfu,
            }

    ordered_steps = sorted(step_records.keys())
    last_step = ordered_steps[-1] if ordered_steps else 0
    steady = [step_records[s] for s in ordered_steps if s >= start_step]

    sc_by_rank: dict[int, int] = {}
    for m_sc in SHORT_CIRCUIT_RE.finditer(text):
        sc_by_rank[int(m_sc.group(1))] = int(m_sc.group(2))

    is_oom = bool(OOM_RE.search(text))
    rc = int(meta.get("rc", -1))
    if rc == 0 and last_step >= target_steps:
        status = "PASS"
    elif is_oom:
        status = "OOM"
    else:
        status = f"FAIL(rc={rc})"

    error_hint = ""
    if status != "PASS":
        for line in reversed(text.splitlines()):
            if any(k in line for k in ("OutOfMemoryError", "HIP out of memory", "RuntimeError", "ValueError", "AssertionError")):
                error_hint = line.strip()[:220]
                break

    def _agg(vals: list[float]) -> dict | None:
        if not vals:
            return None
        return {
            "median": round(statistics.median(vals), 3),
            "mean": round(statistics.mean(vals), 3),
            "p95": round(_percentile(vals, 95.0), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }

    loss_first = step_records[ordered_steps[0]]["loss"] if ordered_steps else None
    loss_last = step_records[ordered_steps[-1]]["loss"] if ordered_steps else None

    return {
        "case_id": meta.get("case_id", meta_path.stem),
        "tier": str(meta.get("tier", "?")),
        "mode": mode,
        "model_tag": meta.get("model_tag", "?"),
        "status": status,
        "rc": rc,
        "target_steps": target_steps,
        "last_step": last_step,
        "steady_window": f"{start_step}..{last_step}" if steady else "-",
        "steady_count": len(steady),
        "step_ms": _agg([r["step_ms"] for r in steady]),
        "tps_per_dcu": _agg([r["tps"] for r in steady]),
        "tflops_per_dcu": _agg([r["tflops"] for r in steady]),
        "mfu_pct": _agg([r["mfu"] for r in steady]),
        "peak_mem_gib": round(max(mem_gib_all), 2) if mem_gib_all else None,
        "peak_mem_pct": round(max(mem_pct_all), 2) if mem_pct_all else None,
        "loss_first": round(loss_first, 4) if loss_first is not None else None,
        "loss_last": round(loss_last, 4) if loss_last is not None else None,
        "nan_count": nan_count,
        "empty_short_circuits": sc_by_rank,
        "duration_s": meta.get("duration_s"),
        "error_hint": error_hint,
        "out_dir": str(meta_path.parent),
    }


def _group_label(model_tag: str) -> str:
    return {
        "3d1m": "B3 (3D1M-256E)",
        "3d2m": "B4 (3D2M-256E)",
    }.get(model_tag, model_tag)


def render_markdown(rows: list[dict], warmup_steps: int) -> str:
    lines = [
        "# DeepSeek-V3 671B 减层基线汇总（B3 3D1M-256E / B4 3D2M-256E, TorchTitan v0.4.0）",
        "",
        f"- 正式测试（`bench`）稳态统计窗口：排除前 {warmup_steps} 步 Warmup，统计后 180 步（step {warmup_steps + 1}..200）。",
        "- 数据集：`c4_test`（4.6 MB），`SEQ=2048`，每卡微批 `1×2048 = 2048 tokens/DCU`（全局 16,384 tokens/步），`FSDP2 + EP=8`。",
        "",
        "| 实验组 | Tier | Mode | Case | 状态 | 步数 (稳态窗) | Step Time 中位/均值/P95 (ms) | TPS/DCU 中位/均值 | TFLOPS/DCU | MFU (%) | 峰值显存 | Loss 首→末 | NaN | 用时(s) |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        st_ms = r["step_ms"]
        tps = r["tps_per_dcu"]
        tf = r["tflops_per_dcu"]
        mfu = r["mfu_pct"]

        ms_str = f"{st_ms['median']:.1f} / {st_ms['mean']:.1f} / {st_ms['p95']:.1f}" if st_ms else "-"
        tps_str = f"{tps['median']:.1f} / {tps['mean']:.1f}" if tps else "-"
        tf_str = f"{tf['median']:.2f} / {tf['mean']:.2f}" if tf else "-"
        mfu_str = f"{mfu['median']:.2f}% / {mfu['mean']:.2f}%" if mfu else "-"
        mem_str = f"{r['peak_mem_gib']:.2f} GiB ({r['peak_mem_pct']:.1f}%)" if r["peak_mem_gib"] is not None else "-"
        loss_str = f"{r['loss_first']}→{r['loss_last']}" if r["loss_first"] is not None else "-"
        step_str = f"{r['last_step']}/{r['target_steps']} ({r['steady_window']})"

        lines.append(
            f"| {_group_label(r['model_tag'])} | T{r['tier']} | {r['mode']} | `{r['case_id']}` | {r['status']} | {step_str} | "
            f"{ms_str} | {tps_str} | {tf_str} | {mfu_str} | {mem_str} | {loss_str} | {r['nan_count']} | {r['duration_s']} |"
        )

    errors = [r for r in rows if r["error_hint"]]
    if errors:
        lines.append("")
        lines.append("## 失败 / OOM 边界记录")
        for r in errors:
            lines.append(f"- **T{r['tier']} {r['mode']} `{r['case_id']}`** (`{r['status']}`): `{r['error_hint']}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--warmup-steps", type=int, default=20)
    args = ap.parse_args()

    meta_files = sorted(args.results_dir.rglob("*.meta.json"))
    if not meta_files:
        print(f"No .meta.json files found under {args.results_dir}")
        return

    rows = [parse_run(mf, warmup_steps=args.warmup_steps) for mf in meta_files]
    (args.results_dir / "baseline_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    md = render_markdown(rows, warmup_steps=args.warmup_steps)
    (args.results_dir / "baseline_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
