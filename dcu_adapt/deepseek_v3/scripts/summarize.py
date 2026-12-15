#!/usr/bin/env python3
"""Summarize reduced DeepSeek-V3 baseline runs into summary.json / summary.md.

Reuses the log parser from the existing DCU tuning suite
(``dcu_adapt/scripts/parse_titan_tuning.py``) so the throughput and memory
accounting stays identical across the repo.

Usage:
  python dcu_adapt/deepseek_v3/scripts/summarize.py
  python dcu_adapt/deepseek_v3/scripts/summarize.py --results-dir <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PARSER_PATH = REPO_ROOT / "dcu_adapt" / "scripts" / "parse_titan_tuning.py"
EP_RE = re.compile(r"ep=(\d+)")


def _load_parser():
    spec = importlib.util.spec_from_file_location("parse_titan_tuning", PARSER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load parser from {PARSER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _render(rows: list[dict], out_dir: Path) -> str:
    lines = [
        "# Reduced DeepSeek-V3 671B baseline (8x BW1000 64G)",
        "",
        "统计窗口：step 10 之后（跳过编译/预热）；随机初始化 + c4_test。",
        "**注意：c4_test 仅 4.6 MB，200 步约重复 12 遍，loss 下降主要反映记忆，"
        "本表只用于证明能跑通，不对收敛性下结论。**",
        "",
        "| Case | 阶段 | 状态 | 层/专家/EP | 步数 | 步时中位 (ms) | tok/s/卡 | 峰值显存 (GiB) | Loss 首→末 | NaN | 用时 (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        layers_experts_ep = row.get("layers_experts_ep", "-")
        loss = "-"
        if row.get("loss_first") is not None:
            loss = f"{row['loss_first']}→{row['loss_last']}"
        lines.append(
            "| `{case}` | {stage} | {status} | {lee} | {step}/{target} | {ms} | {tps} | {mem} | {loss} | {nan} | {dur} |".format(
                case=row.get("case", "-"),
                stage=row.get("stage", "-"),
                status=row.get("status", "-"),
                lee=layers_experts_ep,
                step=row.get("last_step", 0),
                target=row.get("target_steps", 0),
                ms=row.get("step_ms_median", "-"),
                tps=row.get("tok_s_gpu_median", "-"),
                mem=row.get("peak_mem_gib", "-"),
                loss=loss,
                nan=row.get("nan_count", "-"),
                dur=row.get("duration_s", "-"),
            )
        )
    for row in rows:
        hint = row.get("error_hint")
        if hint:
            lines.append("")
            lines.append(f"`{row['case']}` 报错：`{hint}`")
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir", type=Path, default=HERE.parent / "results"
    )
    ap.add_argument("--start-step", type=int, default=10)
    ap.add_argument("--end-step", type=int, default=999999)
    args = ap.parse_args()

    parser = _load_parser()
    results_dir: Path = args.results_dir
    logs = sorted(results_dir.rglob("*.log"))
    if not logs:
        print(f"no logs under {results_dir}")
        return

    rows = []
    for log in logs:
        row = parser.parse_log(log, args.start_step, args.end_step, num_gpus=8)
        meta_path = log.with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(errors="replace"))
            row["stage"] = meta.get("stage", "-")
        text = log.read_text(errors="replace")
        m_ep = EP_RE.search(text)
        n_layers = "2" if "2l" in log.name else ("8" if "8l" in log.name else "?")
        n_experts = "256" if "256e" in log.name else ("32" if "32e" in log.name else "?")
        row["layers_experts_ep"] = (
            f"{n_layers}/{n_experts}/ep{m_ep.group(1) if m_ep else '?'}"
        )
        rows.append(row)

    out_dir = results_dir
    (out_dir / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    print(_render(rows, out_dir))


if __name__ == "__main__":
    main()
