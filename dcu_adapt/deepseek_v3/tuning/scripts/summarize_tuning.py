#!/usr/bin/env python3
"""Summarize TorchTitan B3 tuning experiments on identical metric basis."""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

B3_BASE_MED_MS = 780.5
B3_BASE_TPS = 2624.0
B3_BASE_MFU = 18.16
B3_BASE_MEM_GIB = 46.27

STEP_RE = re.compile(
    r"step:\s*(\d+)\s+"
    r"loss:\s*([0-9.naninfNaNInf+-]+)\s+"
    r".*?memory:\s*([0-9.]+)GiB\(([0-9.]+)%\)\s+"
    r"tps:\s*([0-9,]+)\s+"
    r"tflops:\s*([0-9.]+)\s+"
    r"mfu:\s*([0-9.]+)%"
)

ERR_RE = re.compile(r"(OutOfMemoryError|RuntimeError|AssertionError|ValueError|ImportError|ModuleNotFoundError|SIGABRT|TimeoutError|BackendCompilerFailed|Unsupported|Exception:).*")


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def parse_run(meta_path: Path) -> dict:
    meta = json.loads(meta_path.read_text())
    log_path = meta_path.parent / Path(meta["log_file"]).name
    cfg_path = meta_path.parent / "resolved_config.json"

    tok_per_rank = 2048
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
            tr = cfg.get("training", {})
            mbs_tok = tr.get("num_tokens_per_microbatch_per_dp_rank", 2048)
            g_tok = tr.get("num_tokens_per_train_step", -1)
            tok_per_rank = g_tok // 8 if g_tok and g_tok > 0 else mbs_tok
        except Exception:
            pass

    rows = []
    nan_count = 0
    err_snippet = ""
    if log_path.exists():
        text = ANSI_RE.sub("", log_path.read_text(errors="replace"))
        for m in STEP_RE.finditer(text):
            step = int(m.group(1))
            loss_s = m.group(2)
            try:
                loss = float(loss_s)
                if math.isnan(loss) or math.isinf(loss):
                    nan_count += 1
            except ValueError:
                loss = float("nan")
                nan_count += 1
            mem = float(m.group(3))
            mem_pct = float(m.group(4))
            tps = float(m.group(5).replace(",", ""))
            tflops = float(m.group(6))
            # TorchTitan reports MFU against device peak; normalize to 312 TF
            mfu_312 = tflops / 312.0 * 100.0
            step_ms = (tok_per_rank / tps * 1000.0) if tps > 0 else float("nan")
            rows.append((step, loss, mem, mem_pct, tps, tflops, mfu_312, step_ms))
        if meta["rc"] != 0:
            errs = ERR_RE.findall(text)
            if errs:
                # find last matching line
                for line in reversed(text.splitlines()):
                    if ERR_RE.search(line):
                        err_snippet = line.strip()[:140]
                        break

    warmup = 20 if meta["steps"] >= 50 else 1
    steady = [r for r in rows if r[0] > warmup] or rows
    if steady:
        step_ms_list = sorted(r[7] for r in steady)
        tps_list = [r[4] for r in steady]
        tf_list = [r[5] for r in steady]
        med_ms = statistics.median(step_ms_list)
        mean_ms = statistics.mean(step_ms_list)
        p95_ms = step_ms_list[min(len(step_ms_list) - 1, int(0.95 * len(step_ms_list)))]
        med_tps = statistics.median(tps_list)
        med_tf = statistics.median(tf_list)
        med_mfu = med_tf / 312.0 * 100.0
        peak_mem = max(r[2] for r in rows)
        peak_pct = max(r[3] for r in rows)
        first_loss = rows[0][1]
        last_loss = rows[-1][1]
        max_step = rows[-1][0]
    else:
        med_ms = mean_ms = p95_ms = med_tps = med_tf = med_mfu = peak_mem = peak_pct = first_loss = last_loss = float("nan")
        max_step = 0

    speedup_tps = (med_tps / B3_BASE_TPS) if not math.isnan(med_tps) else float("nan")
    speedup_ms = (B3_BASE_MED_MS / med_ms) if not math.isnan(med_ms) and med_ms > 0 else float("nan")
    return {
        **meta,
        "tok_per_rank": tok_per_rank,
        "max_step": max_step,
        "steady_n": len(steady),
        "med_ms": med_ms,
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "med_tps": med_tps,
        "med_tf": med_tf,
        "med_mfu_312": med_mfu,
        "peak_mem_gib": peak_mem,
        "peak_mem_pct": peak_pct,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "nan_count": nan_count,
        "speedup_vs_b3_tps": speedup_tps,
        "speedup_vs_b3_ms": speedup_ms,
        "err_snippet": err_snippet,
    }


def fmt(v: float, spec: str = ".1f") -> str:
    return "-" if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else format(v, spec)


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results"
    metas = sorted(root.rglob("*.meta.json"))
    records = [parse_run(m) for m in metas]

    (root / "tuning_summary.json").write_text(json.dumps(records, indent=2))

    lines = [
        "# TorchTitan B3 调优实验汇总表",
        "",
        f"基线参照：**B3 (3D1M-256E)** — 中位步时 `{B3_BASE_MED_MS} ms`，TPS `{B3_BASE_TPS}`，MFU(312TF) `{B3_BASE_MFU}%`，峰值显存 `{B3_BASE_MEM_GIB} GiB`。",
        "",
        "| Mode | Recipe | tok/卡 | 步数/rc | Step 中位/P95 (ms) | TPS/DCU | MFU(312TF) | 相对 B3 吞吐 | 峰值显存 | Loss (首→末) | NaN | 备注 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in records:
        status = f"{r['max_step']}/{r['steps']} (rc={r['rc']})"
        ms_s = f"{fmt(r['med_ms'])} / {fmt(r['p95_ms'])}"
        mem_s = f"{fmt(r['peak_mem_gib'], '.2f')}G ({fmt(r['peak_mem_pct'], '.1f')}%)" if not math.isnan(r["peak_mem_gib"]) else "-"
        loss_s = f"{fmt(r['first_loss'], '.2f')}→{fmt(r['last_loss'], '.2f')}" if not math.isnan(r["first_loss"]) else "-"
        sp_s = f"{fmt(r['speedup_vs_b3_tps'], '.3f')}×" if not math.isnan(r["speedup_vs_b3_tps"]) else "-"
        note = r["err_snippet"] if r["rc"] != 0 else f"{r['duration_sec']}s"
        lines.append(
            f"| {r['mode']} | `{r['recipe']}` | {r['tok_per_rank']} | {status} | {ms_s} | {fmt(r['med_tps'])} | {fmt(r['med_mfu_312'], '.2f')}% | {sp_s} | {mem_s} | {loss_s} | {r['nan_count']} | {note} |"
        )
    (root / "tuning_summary.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(records)} records to {root / 'tuning_summary.md'}")


if __name__ == "__main__":
    main()
