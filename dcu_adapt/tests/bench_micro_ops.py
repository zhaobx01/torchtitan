#!/usr/bin/env python3
"""Stage 5 single-GPU microbenchmarks, allocator fragmentation, and Profiler/Memory Snapshot verification."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dcu_adapt.dcu_compat import apply_dcu_compat
from torch.nn.attention.varlen import varlen_attn
from flash_attn import flash_attn_varlen_func

OUT_DIR = (Path(__file__).resolve().parents[1] / "results" / "stage5")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _time_cuda(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    mean_ms = sum(times_ms) / len(times_ms)
    return round(median_ms, 4), round(mean_ms, 4)


def bench_varlen_vs_flash_attn():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    configs = [
        {"name": "qwen3_8b_4x512", "seqlens": [512, 512, 512, 512], "hq": 32, "hkv": 8, "d": 128},
        {"name": "qwen3_8b_1x2048", "seqlens": [2048], "hq": 32, "hkv": 8, "d": 128},
        {"name": "llama3_8b_8x512", "seqlens": [512] * 8, "hq": 32, "hkv": 8, "d": 128},
        {"name": "llama3_8b_2x2048", "seqlens": [2048, 2048], "hq": 32, "hkv": 8, "d": 128},
        {"name": "mha_d64_4x1024", "seqlens": [1024] * 4, "hq": 16, "hkv": 16, "d": 64},
    ]
    rows = []
    for cfg in configs:
        seqlens = cfg["seqlens"]
        total_t = sum(seqlens)
        max_s = max(seqlens)
        hq, hkv, d = cfg["hq"], cfg["hkv"], cfg["d"]
        cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(seqlens), 0).tolist()), dtype=torch.int32, device=device)

        torch.manual_seed(42)
        q = torch.randn(total_t, hq, d, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(total_t, hkv, d, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(total_t, hkv, d, device=device, dtype=dtype, requires_grad=True)
        dout = torch.randn(total_t, hq, d, device=device, dtype=dtype)

        # Causal attention FLOPs: fwd = 2 * sum(s^2) * hq * d; fwd+bwd = 7 * sum(s^2) * hq * d (standard 2 fwd + 5 bwd)
        sum_s2 = sum(s * s for s in seqlens)
        fwd_flops = 2.0 * sum_s2 * hq * d
        fwdbwd_flops = 7.0 * sum_s2 * hq * d

        def vl_fwd():
            with torch.no_grad():
                return varlen_attn(q, k, v, cu, cu, max_s, max_s, window_size=(-1, 0), enable_gqa=(hq != hkv))

        def fa_fwd():
            with torch.no_grad():
                return flash_attn_varlen_func(q, k, v, cu, cu, max_s, max_s, causal=True)

        def vl_fwdbwd():
            q.grad = k.grad = v.grad = None
            out = varlen_attn(q, k, v, cu, cu, max_s, max_s, window_size=(-1, 0), enable_gqa=(hq != hkv))
            out.backward(dout)

        def fa_fwdbwd():
            q.grad = k.grad = v.grad = None
            out = flash_attn_varlen_func(q, k, v, cu, cu, max_s, max_s, causal=True)
            out.backward(dout)

        vl_fwd_med, _ = _time_cuda(vl_fwd)
        fa_fwd_med, _ = _time_cuda(fa_fwd)
        vl_fb_med, _ = _time_cuda(vl_fwdbwd)
        fa_fb_med, _ = _time_cuda(fa_fwdbwd)

        row = {
            "config": cfg["name"],
            "total_tokens": total_t,
            "hq_hkv_d": f"{hq}/{hkv}/{d}",
            "varlen_fwd_ms": vl_fwd_med,
            "flash_fwd_ms": fa_fwd_med,
            "fwd_ratio": round(vl_fwd_med / fa_fwd_med, 4),
            "varlen_fwd_tflops": round(fwd_flops / (vl_fwd_med * 1e-3) / 1e12, 2),
            "varlen_fwdbwd_ms": vl_fb_med,
            "flash_fwdbwd_ms": fa_fb_med,
            "fwdbwd_ratio": round(vl_fb_med / fa_fb_med, 4),
            "varlen_fwdbwd_tflops": round(fwdbwd_flops / (vl_fb_med * 1e-3) / 1e12, 2),
        }
        rows.append(row)
        print(f"[varlen_vs_fa] {row}")
    return rows


def bench_gemm():
    device = torch.device("cuda:0")
    shapes = [
        (4096, 4096, 4096),
        (4096, 14336, 4096),
        (8192, 4096, 4096),
        (8192, 14336, 4096),
    ]
    rows = []
    for dtype_name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)]:
        for m, n, k in shapes:
            a = torch.randn(m, k, device=device, dtype=dtype)
            b = torch.randn(k, n, device=device, dtype=dtype)
            med_ms, _ = _time_cuda(lambda: torch.matmul(a, b), warmup=10, iters=30)
            tflops = (2.0 * m * n * k) / (med_ms * 1e-3) / 1e12
            row = {
                "dtype": dtype_name,
                "shape": f"{m}x{k}x{n}",
                "median_ms": med_ms,
                "tflops": round(tflops, 2),
            }
            rows.append(row)
            print(f"[gemm] {row}")
    return rows


def bench_expandable_segments():
    """Run identical variable-shape allocation stress in subprocesses with expandable_segments False vs True."""
    worker_code = r"""
import json, os, torch
device = torch.device("cuda:0")
torch.cuda.set_device(device)
torch.cuda.init()
torch.cuda.reset_peak_memory_stats(device)
# Simulate oscillating variable-length packed sequence allocations causing fragmentation
live = []
sizes_mb = [37, 113, 61, 197, 89, 251, 47, 173, 131, 229, 71, 157] * 3
for step, mb in enumerate(sizes_mb):
    t = torch.empty(mb * 1024 * 256, dtype=torch.float32, device=device)  # mb MB
    t.fill_(float(step))
    live.append(t)
    if len(live) > 6:
        # Free alternating older tensors to induce non-contiguous holes
        live.pop(0)
        if len(live) > 2:
            live.pop(1)
    # Allocate a larger burst tensor
    burst = torch.empty(384 * 1024 * 256, dtype=torch.float32, device=device)
    burst.zero_()
    del burst
torch.cuda.synchronize()
stats = torch.cuda.memory_stats(device)
max_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
max_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
res = {
    "alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF", ""),
    "max_allocated_mb": round(max_alloc, 2),
    "max_reserved_mb": round(max_res, 2),
    "reserve_overhead_pct": round((max_res - max_alloc) / max(max_alloc, 1e-6) * 100.0, 2),
    "num_alloc_retries": stats.get("num_alloc_retries", 0),
    "num_ooms": stats.get("num_ooms", 0),
}
print("JSON_RESULT:" + json.dumps(res))
"""
    results = []
    for conf in ["", "expandable_segments:True"]:
        env = os.environ.copy()
        if conf:
            env["PYTORCH_ALLOC_CONF"] = conf
        else:
            env.pop("PYTORCH_ALLOC_CONF", None)
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        proc = subprocess.run(
            [sys.executable, "-c", worker_code],
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"expandable_segments worker failed (conf={conf!r}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        for line in proc.stdout.splitlines():
            if line.startswith("JSON_RESULT:"):
                parsed = json.loads(line.split("JSON_RESULT:", 1)[1])
                parsed["alloc_conf"] = conf or "default"
                results.append(parsed)
                print(f"[allocator] {parsed}")
    return results


def verify_profiler_and_memory_snapshot():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    dim = 1024
    hq, hkv, hd = 16, 4, 64
    seqlens = [512, 512, 1024]
    total_t = sum(seqlens)
    max_s = max(seqlens)
    cu = torch.tensor([0, 512, 1024, 2048], dtype=torch.int32, device=device)

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(dim, hq * hd, bias=False)
            self.wk = nn.Linear(dim, hkv * hd, bias=False)
            self.wv = nn.Linear(dim, hkv * hd, bias=False)
            self.wo = nn.Linear(hq * hd, dim, bias=False)
            self.w1 = nn.Linear(dim, dim * 2, bias=False)
            self.w2 = nn.Linear(dim, dim * 2, bias=False)
            self.w3 = nn.Linear(dim * 2, dim, bias=False)

        def forward(self, x):
            q = self.wq(x).view(total_t, hq, hd)
            k = self.wk(x).view(total_t, hkv, hd)
            v = self.wv(x).view(total_t, hkv, hd)
            a = varlen_attn(q, k, v, cu, cu, max_s, max_s, window_size=(-1, 0), enable_gqa=True).view(total_t, dim)
            x = x + self.wo(a)
            x = x + self.w3(F.silu(self.w1(x)) * self.w2(x))
            return x

    model = TinyBlock().to(device=device, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(total_t, dim, device=device, dtype=dtype)

    # 1. PyTorch Profiler (Kineto/ROCm) trace export
    trace_path = OUT_DIR / "profiler_trace.json"
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = model(x).float().pow(2).mean()
            loss.backward()
            opt.step()
            prof.step()

    prof.export_chrome_trace(str(trace_path))
    with open(trace_path, "r") as f:
        trace_obj = json.load(f)
    events = trace_obj.get("traceEvents", [])
    kernel_events = [e for e in events if e.get("cat") == "kernel"]
    top_avgs = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=5)
    print("[profiler] Top 5 GPU ops:\n" + top_avgs)

    # 2. Memory snapshot export
    snap_path = OUT_DIR / "memory_snapshot.pickle"
    torch.cuda.memory._record_memory_history(max_entries=10000)
    opt.zero_grad(set_to_none=True)
    loss = model(x).float().pow(2).mean()
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    torch.cuda.memory._dump_snapshot(str(snap_path))
    torch.cuda.memory._record_memory_history(enabled=None)

    res = {
        "trace_file": str(trace_path),
        "trace_size_kb": round(trace_path.stat().st_size / 1024.0, 2),
        "total_trace_events": len(events),
        "gpu_kernel_events": len(kernel_events),
        "profiler_valid": len(kernel_events) > 0,
        "snapshot_file": str(snap_path),
        "snapshot_size_kb": round(snap_path.stat().st_size / 1024.0, 2),
        "snapshot_valid": snap_path.exists() and snap_path.stat().st_size > 0,
    }
    print(f"[profiler_snapshot] {res}")
    assert res["profiler_valid"], "Profiler captured 0 GPU kernel events!"
    assert res["snapshot_valid"], "Memory snapshot file is empty!"
    return res


def main():
    apply_dcu_compat()
    t0 = time.time()
    out = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "varlen_vs_flash_attn": bench_varlen_vs_flash_attn(),
        "gemm": bench_gemm(),
        "expandable_segments": bench_expandable_segments(),
        "profiler_and_snapshot": verify_profiler_and_memory_snapshot(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_file = OUT_DIR / "stage5_micro.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"\n=== Stage 5 single-GPU microbench COMPLETE ({out['elapsed_sec']}s) -> {out_file} ===")


if __name__ == "__main__":
    main()
