#!/usr/bin/env python3
"""Parse TorchTitan v0.4.0 tuning logs into summary.json and summary.md."""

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
    r"memory:\s*([\d.]+)GiB\([\d.]+%\)\s+"
    r"tps:\s*([\d,]+(?:\.\d+)?)\s+"
    r"tflops:\s*([\d.]+)\s+"
    r"mfu:\s*([\d.]+)%"
)
INIT_RE = re.compile(
    r"Trainer is initialized with (\d+) tokens per DP rank,\s*(\d+) tokens per train step,\s*gradient accumulation steps (\d+)"
)
MESH_RE = re.compile(
    r"Building device mesh with parallelism: pp=(\d+), dp_replicate=(\d+), dp_shard=(\d+), cp=(\d+), tp=(\d+), ep=(\d+)"
)
OOM_RE = re.compile(r"OutOfMemoryError|HIP out of memory|CUDA out of memory", re.IGNORECASE)

T3_MEAN_TOK_S = 1948.5
M_OPT_A_TOK_S = 2726.5
M_OPT_B_TOK_S = 4404.2
# Same FLOPs/token factor as Megatron Qwen3-8B (6*N + attn at seq=2048 -> 47.22e9 FLOPs/tok)
MEGATRON_FLOPS_PER_TOK = 47.22e9


def parse_log(log_path: Path, step_start: int, step_end: int, num_gpus: int = 8) -> dict:
    meta_path = log_path.with_suffix(".meta.json")
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(errors="replace"))
        except Exception:
            meta = {}

    raw_text = log_path.read_text(errors="replace")
    text = ANSI_RE.sub("", raw_text)

    tp = meta.get("tp")
    dp_rep = meta.get("dp_rep")
    dp_shard = meta.get("dp_shard")
    tokens_per_dp = None
    global_tokens = meta.get("global_tokens")
    ga = None

    m_mesh = MESH_RE.search(text)
    if m_mesh:
        dp_rep = int(m_mesh.group(2))
        dp_shard = int(m_mesh.group(3))
        tp = int(m_mesh.group(5))

    m_init = INIT_RE.search(text)
    if m_init:
        tokens_per_dp = int(m_init.group(1))
        global_tokens = int(m_init.group(2))
        ga = int(m_init.group(3))

    seq_len = meta.get("seq_len", 2048)
    gbs = (global_tokens // seq_len) if global_tokens else meta.get("gbs", 8)
    tokens_per_gpu_per_step = (gbs * seq_len) / float(num_gpus)

    tps_list = []
    tflops_titan_list = []
    mfu_list = []
    mem_list = []
    losses = []
    nan_count = 0
    last_step = 0
    target_steps = meta.get("steps", 0)

    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        st = int(m.group(1))
        loss_raw = m.group(2)
        mem_gib = float(m.group(4))
        tps = float(m.group(5).replace(",", ""))
        tflops_titan = float(m.group(6))
        mfu = float(m.group(7))

        last_step = max(last_step, st)
        mem_list.append(mem_gib)
        try:
            lv = float(loss_raw)
            if math.isnan(lv) or math.isinf(lv):
                nan_count += 1
            else:
                losses.append((st, lv))
        except ValueError:
            nan_count += 1

        if step_start <= st <= step_end:
            tps_list.append(tps)
            tflops_titan_list.append(tflops_titan)
            mfu_list.append(mfu)

    rc = meta.get("rc")
    oom = bool(OOM_RE.search(text))
    completed = "Training completed" in text
    if oom:
        status = "OOM"
    elif rc is not None and rc != 0:
        status = f"FAIL(rc={rc})"
    elif completed or (target_steps > 0 and last_step >= target_steps):
        status = "OK"
    elif last_step > 0:
        status = "PARTIAL"
    else:
        status = "FAIL"

    error_hint = None
    if status != "OK":
        err_lines = [
            ln.strip()
            for ln in text.splitlines()
            if any(
                k in ln
                for k in (
                    "AssertionError",
                    "ValueError",
                    "RuntimeError",
                    "TypeError",
                    "OutOfMemoryError",
                    "HIP out of memory",
                    "AttributeError",
                    "NotImplementedError",
                    "DistBackendError",
                )
            )
        ]
        if err_lines:
            error_hint = err_lines[-1][:180]

    res = {
        "case": log_path.stem,
        "status": status,
        "rc": rc,
        "tp": tp,
        "dp_rep": dp_rep,
        "dp_shard": dp_shard,
        "tokens_per_dp": tokens_per_dp,
        "gbs": gbs,
        "ga": ga,
        "last_step": last_step,
        "target_steps": target_steps,
        "window_samples": len(tps_list),
        "peak_mem_gib": round(max(mem_list), 2) if mem_list else None,
        "loss_first": round(losses[0][1], 4) if losses else None,
        "loss_last": round(losses[-1][1], 4) if losses else None,
        "nan_count": nan_count,
        "duration_s": meta.get("duration_s"),
        "desc": meta.get("desc", ""),
        "extra_env": meta.get("extra_env", ""),
        "error_hint": error_hint,
        "log": str(log_path),
    }

    if tps_list:
        tps_med = statistics.median(tps_list)
        tps_mean = statistics.mean(tps_list)
        step_ms_med = tokens_per_gpu_per_step / tps_med * 1000.0
        step_ms_mean = tokens_per_gpu_per_step / tps_mean * 1000.0
        tflops_titan_mean = statistics.mean(tflops_titan_list)
        tflops_mcore_equiv = tps_mean * MEGATRON_FLOPS_PER_TOK / 1e12
        res.update(
            {
                "step_ms_median": round(step_ms_med, 2),
                "step_ms_mean": round(step_ms_mean, 2),
                "tok_s_gpu_median": round(tps_med, 1),
                "tok_s_gpu_mean": round(tps_mean, 1),
                "tflops_titan_mean": round(tflops_titan_mean, 2),
                "tflops_mcore_equiv": round(tflops_mcore_equiv, 2),
                "mfu_mean_pct": round(statistics.mean(mfu_list), 2),
                "vs_t3_pct": round((tps_mean / T3_MEAN_TOK_S - 1.0) * 100.0, 2),
                "vs_m_opt_a_pct": round((tps_mean / M_OPT_A_TOK_S - 1.0) * 100.0, 2),
                "vs_m_opt_b_pct": round((tps_mean / M_OPT_B_TOK_S - 1.0) * 100.0, 2),
            }
        )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--start-step", type=int, default=15)
    parser.add_argument("--end-step", type=int, default=999999)
    parser.add_argument("--title", type=str, default="TorchTitan v0.4.0 调优结果")
    args = parser.parse_args()

    res_dir = args.results_dir
    logs = sorted(p for p in res_dir.glob("*.log") if p.name not in ("runner.log",))
    results = [parse_log(p, args.start_step, args.end_step) for p in logs]

    (res_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    lines = [
        f"# {args.title}",
        "",
        f"- 统计窗口：Step {args.start_step}–{args.end_step}（8× BW1000 64G，Qwen3-8B，SEQ=2048，纯官方原生配置，保留 FP32 主权重）",
        f"- 参考基线：T3 (v0.4.0 local_compile) = `{T3_MEAN_TOK_S} tok/s`；Megatron `M_opt_A` = `{M_OPT_A_TOK_S} tok/s`；Megatron `M_opt_B (G120)` = `{M_OPT_B_TOK_S} tok/s`",
        "",
        "| Case | 状态 | TP/DP/GA/GBS | 步数(窗) | 步时 中位/均值 (ms) | 单卡吞吐 中位/均值 (tok/s) | vs T3 | vs M_opt_A | Titan/对齐 TFLOP/s | 峰值显存 (GiB) | Loss 首→末 (NaN) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        dp_s = f"{r['dp_rep']}x{r['dp_shard']}" if r.get("dp_rep") and r["dp_rep"] > 1 else f"{r.get('dp_shard') or '?'}"
        cfg = f"TP{r['tp'] or '?'}/DP{dp_s}/GA{r['ga'] or '?'}/G{r['gbs']}"
        st = f"{r['last_step']}({r['window_samples']})"
        if r["window_samples"] > 0:
            step_s = f"{r['step_ms_median']:.1f} / {r['step_ms_mean']:.1f}"
            tps_s = f"{r['tok_s_gpu_median']:.1f} / {r['tok_s_gpu_mean']:.1f}"
            vt3 = f"{r['vs_t3_pct']:+.1f}%"
            vma = f"{r['vs_m_opt_a_pct']:+.1f}%"
            tf_s = f"{r['tflops_titan_mean']:.1f} / {r['tflops_mcore_equiv']:.1f}"
        else:
            step_s = tps_s = vt3 = vma = tf_s = "N/A"
        mem_s = f"{r['peak_mem_gib']:.2f}" if r["peak_mem_gib"] is not None else "N/A"
        if r["loss_first"] is not None:
            loss_s = f"{r['loss_first']:.2f}→{r['loss_last']:.2f} ({r['nan_count']})"
        else:
            loss_s = f"N/A ({r['nan_count']})"
        lines.append(
            f"| `{r['case']}` | {r['status']} | {cfg} | {st} | {step_s} | {tps_s} | {vt3} | {vma} | {tf_s} | {mem_s} | {loss_s} |"
        )

    failed = [r for r in results if r["error_hint"]]
    if failed:
        lines += ["", "## 失败/报错摘要", ""]
        for r in failed:
            lines.append(f"- `{r['case']}` ({r['status']}): `{r['error_hint']}`")

    md = "\n".join(lines) + "\n"
    (res_dir / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
