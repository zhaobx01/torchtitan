#!/usr/bin/env python3
"""Stage 5 8-GPU RCCL communication bandwidth & 150-step FSDP2+AC+varlen_attn stability/determinism regression."""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.attention.varlen import varlen_attn

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dcu_adapt.dcu_compat import apply_dcu_compat
import torch_remat as remat

OUT_DIR = (Path(__file__).resolve().parents[1] / "results" / "stage5")


def _bench_collective(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    local_ms = torch.tensor([start.elapsed_time(end) / iters], device="cuda", dtype=torch.float64)
    dist.all_reduce(local_ms, op=dist.ReduceOp.MAX)
    return float(local_ms.item())


def bench_rccl_bandwidth(rank: int, world_size: int):
    rows = []
    # Total payload sizes (in MB): 32 MB and 256 MB
    for dtype_name, dtype, elem_bytes in [("bf16", torch.bfloat16, 2), ("fp32", torch.float32, 4)]:
        for total_mb in [32, 256]:
            total_bytes = total_mb * 1024 * 1024
            total_elems = total_bytes // elem_bytes
            shard_elems = total_elems // world_size
            # Ensure exact divisibility
            total_elems = shard_elems * world_size
            actual_bytes = total_elems * elem_bytes

            full_buf = torch.ones(total_elems, device="cuda", dtype=dtype)
            shard_buf = torch.ones(shard_elems, device="cuda", dtype=dtype)
            a2a_in = torch.ones(total_elems, device="cuda", dtype=dtype)
            a2a_out = torch.empty_like(a2a_in)

            # 1. AllReduce SUM
            ms = _bench_collective(lambda: dist.all_reduce(full_buf, op=dist.ReduceOp.SUM))
            algbw = actual_bytes / (ms * 1e-3) / 1e9
            busbw = algbw * 2.0 * (world_size - 1) / world_size
            rows.append({"op": "all_reduce_sum", "dtype": dtype_name, "size_mb": total_mb, "ms": round(ms, 3), "algbw_gbps": round(algbw, 2), "busbw_gbps": round(busbw, 2)})

            # 2. AllReduce AVG
            ms = _bench_collective(lambda: dist.all_reduce(full_buf, op=dist.ReduceOp.AVG))
            algbw = actual_bytes / (ms * 1e-3) / 1e9
            busbw = algbw * 2.0 * (world_size - 1) / world_size
            rows.append({"op": "all_reduce_avg", "dtype": dtype_name, "size_mb": total_mb, "ms": round(ms, 3), "algbw_gbps": round(algbw, 2), "busbw_gbps": round(busbw, 2)})

            # 3. AllGather
            ms = _bench_collective(lambda: dist.all_gather_into_tensor(full_buf, shard_buf))
            algbw = actual_bytes / (ms * 1e-3) / 1e9
            busbw = algbw * (world_size - 1) / world_size
            rows.append({"op": "all_gather", "dtype": dtype_name, "size_mb": total_mb, "ms": round(ms, 3), "algbw_gbps": round(algbw, 2), "busbw_gbps": round(busbw, 2)})

            # 4. ReduceScatter SUM
            ms = _bench_collective(lambda: dist.reduce_scatter_tensor(shard_buf, full_buf, op=dist.ReduceOp.SUM))
            algbw = actual_bytes / (ms * 1e-3) / 1e9
            busbw = algbw * (world_size - 1) / world_size
            rows.append({"op": "reduce_scatter_sum", "dtype": dtype_name, "size_mb": total_mb, "ms": round(ms, 3), "algbw_gbps": round(algbw, 2), "busbw_gbps": round(busbw, 2)})

            # 5. ReduceScatter AVG
            ms = _bench_collective(lambda: dist.reduce_scatter_tensor(shard_buf, full_buf, op=dist.ReduceOp.AVG))
            algbw = actual_bytes / (ms * 1e-3) / 1e9
            busbw = algbw * (world_size - 1) / world_size
            rows.append({"op": "reduce_scatter_avg", "dtype": dtype_name, "size_mb": total_mb, "ms": round(ms, 3), "algbw_gbps": round(algbw, 2), "busbw_gbps": round(busbw, 2)})

            # 6. AllToAll (per-rank buffer = actual_bytes)
            ms = _bench_collective(lambda: dist.all_to_all_single(a2a_out, a2a_in))
            algbw = actual_bytes / (ms * 1e-3) / 1e9
            busbw = algbw * (world_size - 1) / world_size
            rows.append({"op": "all_to_all", "dtype": dtype_name, "size_mb": total_mb, "ms": round(ms, 3), "algbw_gbps": round(algbw, 2), "busbw_gbps": round(busbw, 2)})

            del full_buf, shard_buf, a2a_in, a2a_out
            torch.cuda.empty_cache()

    if rank == 0:
        for r in rows:
            print(f"[rccl_bw] {r}")
    return rows


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class VarlenTransformerLayer(nn.Module):
    def __init__(self, dim: int = 1024, hq: int = 16, hkv: int = 4, ffn_dim: int = 2816):
        super().__init__()
        self.hq = hq
        self.hkv = hkv
        self.hd = dim // hq
        self.norm1 = RMSNorm(dim)
        self.wq = nn.Linear(dim, hq * self.hd, bias=False)
        self.wk = nn.Linear(dim, hkv * self.hd, bias=False)
        self.wv = nn.Linear(dim, hkv * self.hd, bias=False)
        self.wo = nn.Linear(hq * self.hd, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.w1 = nn.Linear(dim, ffn_dim, bias=False)
        self.w2 = nn.Linear(dim, ffn_dim, bias=False)
        self.w3 = nn.Linear(ffn_dim, dim, bias=False)

    def _body(self, x: torch.Tensor, cu: torch.Tensor, max_s: int) -> torch.Tensor:
        t, d = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(t, self.hq, self.hd)
        k = self.wk(h).view(t, self.hkv, self.hd)
        v = self.wv(h).view(t, self.hkv, self.hd)
        attn_out = varlen_attn(q, k, v, cu, cu, max_s, max_s, window_size=(-1, 0), enable_gqa=True).view(t, d)
        x = x + self.wo(attn_out)
        h2 = self.norm2(x)
        x = x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
        return x

    def forward(self, x: torch.Tensor, cu: torch.Tensor, max_s: int) -> torch.Tensor:
        return remat.checkpoint(region_name="layer", preserve_rng_state=False)(self._body)(x, cu, max_s)


class SyntheticVarlenLLM(nn.Module):
    def __init__(self, vocab_size: int = 4096, dim: int = 1024, n_layers: int = 6):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([VarlenTransformerLayer(dim=dim) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, cu: torch.Tensor, max_s: int) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x, cu, max_s)
        return self.lm_head(self.norm(x))


def build_fsdp_model(seed: int = 2026):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = SyntheticVarlenLLM(vocab_size=4096, dim=1024, n_layers=6).cuda()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    return model


def run_stability_regression(rank: int, world_size: int, n_steps: int = 150):
    seqlens = [512, 512, 512, 512]
    total_t = sum(seqlens)  # 2048 tokens per rank -> 16384 tokens/step across 8 ranks
    max_s = max(seqlens)
    cu = torch.tensor([0, 512, 1024, 1536, 2048], dtype=torch.int32, device="cuda")

    model = build_fsdp_model(seed=2026)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    step_times_ms = []
    losses = []
    grad_norms = []
    mem_step10_mb = None
    mem_last_mb = None

    gen = torch.Generator(device="cuda")
    gen.manual_seed(1000 + rank)

    for step in range(n_steps):
        # Deterministic synthetic repeating pattern so loss visibly converges
        base = torch.randint(0, 64, (total_t,), generator=gen, device="cuda")
        input_ids = (base + (step % 4)) % 4096
        targets = torch.roll(input_ids, shifts=-1)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(input_ids, cu, max_s)
        loss = F.cross_entropy(logits.float(), targets)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        loss_val = float(loss.detach().item())
        gnorm_val = float(gnorm.item())
        assert math.isfinite(loss_val), f"Non-finite loss at step {step}: {loss_val}"
        assert math.isfinite(gnorm_val), f"Non-finite grad norm at step {step}: {gnorm_val}"

        if step >= 5:  # skip warmup
            step_times_ms.append(dt_ms)
        losses.append(loss_val)
        grad_norms.append(gnorm_val)

        if step == 10:
            mem_step10_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        if step == n_steps - 1:
            mem_last_mb = torch.cuda.memory_allocated() / (1024 ** 2)

        if rank == 0 and step in (0, 10, 50, 100, n_steps - 1):
            print(f"[stability] step={step:3d} loss={loss_val:.4f} gnorm={gnorm_val:.4f} dt={dt_ms:.2f}ms alloc={torch.cuda.memory_allocated()/(1024**2):.1f}MB")

    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    sorted_t = sorted(step_times_ms)
    med_ms = sorted_t[len(sorted_t) // 2]
    p95_ms = sorted_t[int(len(sorted_t) * 0.95)]
    tok_per_sec = (total_t * world_size) / (med_ms * 1e-3)
    mem_drift_mb = mem_last_mb - mem_step10_mb

    assert abs(mem_drift_mb) < 32.0, f"Potential memory leak: step10={mem_step10_mb:.2f}MB, last={mem_last_mb:.2f}MB"
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    del model, opt
    torch.cuda.empty_cache()

    return {
        "world_size": world_size,
        "steps": n_steps,
        "tokens_per_step_global": total_t * world_size,
        "loss_step0": round(losses[0], 4),
        "loss_step50": round(losses[50], 4),
        "loss_step100": round(losses[100], 4),
        "loss_last": round(losses[-1], 4),
        "median_step_ms": round(med_ms, 2),
        "p95_step_ms": round(p95_ms, 2),
        "global_tokens_per_sec": round(tok_per_sec, 1),
        "mem_step10_mb": round(mem_step10_mb, 2),
        "mem_last_mb": round(mem_last_mb, 2),
        "mem_drift_mb": round(mem_drift_mb, 2),
        "peak_allocated_mb": round(peak_alloc_mb, 2),
        "peak_reserved_mb": round(peak_res_mb, 2),
        "nan_inf_count": 0,
        "pass": True,
    }


def run_determinism_check(rank: int, world_size: int, n_steps: int = 10):
    seqlens = [512, 512, 512, 512]
    total_t = sum(seqlens)
    max_s = max(seqlens)
    cu = torch.tensor([0, 512, 1024, 1536, 2048], dtype=torch.int32, device="cuda")

    def _run_once():
        model = build_fsdp_model(seed=777)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        gen = torch.Generator(device="cuda")
        gen.manual_seed(555 + rank)
        run_losses = []
        for step in range(n_steps):
            input_ids = torch.randint(0, 64, (total_t,), generator=gen, device="cuda")
            targets = torch.roll(input_ids, shifts=-1)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(input_ids, cu, max_s).float(), targets)
            loss.backward()
            opt.step()
            run_losses.append(float(loss.detach().item()))
        # Snapshot first layer wq local shard
        w_snap = model.layers[0].wq.weight.to_local().detach().float().clone()
        del model, opt
        torch.cuda.empty_cache()
        return run_losses, w_snap

    losses_a, w_a = _run_once()
    losses_b, w_b = _run_once()
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_a, losses_b))
    w_diff = (w_a - w_b).abs().max().item()
    w_rel = ((w_a - w_b).norm() / (w_a.norm() + 1e-12)).item()
    res = {
        "steps": n_steps,
        "max_loss_abs_diff": round(max_loss_diff, 8),
        "weight_max_abs_diff": round(w_diff, 8),
        "weight_l2_rel_diff": round(w_rel, 8),
        "pass": max_loss_diff < 1e-3 and w_rel < 1e-3,
    }
    if rank == 0:
        print(f"[determinism] {res}")
    assert res["pass"], f"Determinism/repeatability check failed: {res}"
    return res


def main():
    apply_dcu_compat()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    t0 = time.time()
    rccl_bw = bench_rccl_bandwidth(rank, world_size)
    dist.barrier()
    stability = run_stability_regression(rank, world_size, n_steps=150)
    dist.barrier()
    determinism = run_determinism_check(rank, world_size, n_steps=10)
    dist.barrier()

    if rank == 0:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = {
            "world_size": world_size,
            "device": torch.cuda.get_device_name(0),
            "elapsed_sec": round(time.time() - t0, 2),
            "rccl_bandwidth": rccl_bw,
            "stability_150steps": stability,
            "determinism_10steps": determinism,
        }
        out_file = OUT_DIR / "stage5_dist_stability.json"
        out_file.write_text(json.dumps(out, indent=2))
        print(f"\n=== Stage 5 8-GPU RCCL & Stability COMPLETE ({out['elapsed_sec']}s) -> {out_file} ===")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
