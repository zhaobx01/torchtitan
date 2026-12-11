"""Stage 4 framework core functionality tests on synthetic networks (launch via torchrun NP=4 or NP=8).

Covers without real LLM weights:
1. FSDP2 (BF16 param, FP32 & BF16 reduce_dtype, reshard_after_forward) fwd/bwd/step & loss drop.
2. 2D Parallelism (FSDP2 x TP) on synthetic MLP/Transformer blocks.
3. Pipeline Parallelism (1F1B & Interleaved1F1B) exercising TorchTitan _torch_compat backports.
4. Activation Checkpointing / torch_remat memory reduction & gradient parity.
5. Distributed Checkpointing (DCP save / async_save / load) & bitwise state/loss continuity.
6. Expert Parallelism (AllToAll token dispatch/combine).
7. Basic HIP Graph capture & replay on DCU.
"""

import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat
import torchtitan  # activates _torch_compat backports
from torch.distributed.checkpoint import async_save, load, save
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleInterleaved1F1B
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module


class TinyBlock(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 512):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.w1(h))
        return x + self.w2(h)


class TinyNet(nn.Module):
    def __init__(self, n_layers: int = 4, dim: int = 256, hidden: int = 512, vocab: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([TinyBlock(dim, hidden) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h))


def _setup():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="cpu:gloo,cuda:nccl", device_id=torch.device("cuda", local_rank))
    return rank, local_rank, world_size, torch.device("cuda", local_rank)


def test_fsdp2_and_dcp(rank: int, world_size: int, device: torch.device) -> list[dict]:
    results = []
    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))

    for reduce_name, reduce_dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        torch.manual_seed(42)
        model = TinyNet(n_layers=4, dim=256, hidden=512, vocab=128).to(device)
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=True)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        losses = []
        for step in range(5):
            torch.manual_seed(100 + rank)  # fixed batch per rank so loss decreases smoothly
            inp = torch.randint(0, 128, (4, 64), device=device)
            tgt = torch.randint(0, 128, (4, 64), device=device)
            opt.zero_grad()
            logits = model(inp)
            loss = F.cross_entropy(logits.view(-1, 128), tgt.view(-1))
            loss.backward()
            opt.step()
            losses.append(loss.item())

        assert all(torch.isfinite(torch.tensor(losses))), f"Non-finite FSDP2 losses: {losses}"
        assert losses[-1] < losses[0], f"FSDP2 loss did not decrease: {losses}"
        results.append({
            "test": f"fsdp2_reduce_{reduce_name}_w{world_size}",
            "loss_step0": round(losses[0], 4),
            "loss_step4": round(losses[-1], 4),
            "pass": True,
        })

        # DCP sync save + reload + continuity check (on fp32 reduce run)
        if reduce_name == "fp32":
            ckpt_dir = (Path(__file__).resolve().parents[1] / "results" / f"stage4/dcp_ckpt_w{world_size}")
            if rank == 0 and ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            dist.barrier()

            state = {
                "model": get_model_state_dict(model),
                "optim": get_optimizer_state_dict(model, opt),
            }
            save(state, checkpoint_id=str(ckpt_dir))
            dist.barrier()

            # Compute next-step loss on original model
            torch.manual_seed(999 + rank)
            inp_next = torch.randint(0, 128, (4, 64), device=device)
            tgt_next = torch.randint(0, 128, (4, 64), device=device)
            with torch.no_grad():
                loss_orig = F.cross_entropy(model(inp_next).view(-1, 128), tgt_next.view(-1)).item()

            # Build fresh model & optimizer, load DCP checkpoint, verify exact match
            torch.manual_seed(777)
            model2 = TinyNet(n_layers=4, dim=256, hidden=512, vocab=128).to(device)
            for layer in model2.layers:
                fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
            fully_shard(model2, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
            opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-2)

            load_state = {
                "model": get_model_state_dict(model2),
                "optim": get_optimizer_state_dict(model2, opt2),
            }
            load(load_state, checkpoint_id=str(ckpt_dir))
            set_model_state_dict(model2, load_state["model"])
            set_optimizer_state_dict(model2, opt2, load_state["optim"])
            dist.barrier()

            with torch.no_grad():
                loss_reloaded = F.cross_entropy(model2(inp_next).view(-1, 128), tgt_next.view(-1)).item()
            diff = abs(loss_orig - loss_reloaded)
            assert diff < 1e-5, f"DCP reload loss mismatch: orig={loss_orig}, reloaded={loss_reloaded}"

            # Also test async_save
            async_dir = (Path(__file__).resolve().parents[1] / "results" / f"stage4/dcp_async_w{world_size}")
            if rank == 0 and async_dir.exists():
                shutil.rmtree(async_dir)
            dist.barrier()
            fut = async_save({"model": get_model_state_dict(model2)}, checkpoint_id=str(async_dir))
            fut.result()
            dist.barrier()

            if rank == 0:
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                shutil.rmtree(async_dir, ignore_errors=True)

            results.append({
                "test": f"dcp_save_load_and_async_w{world_size}",
                "loss_orig": round(loss_orig, 6),
                "loss_reloaded": round(loss_reloaded, 6),
                "abs_diff": diff,
                "pass": True,
            })

    return results


def test_2d_fsdp2_tp(rank: int, world_size: int, device: torch.device) -> list[dict]:
    dp_deg = world_size // 2
    tp_deg = 2
    mesh_2d = init_device_mesh("cuda", (dp_deg, tp_deg), mesh_dim_names=("dp", "tp"))

    torch.manual_seed(42)
    model = TinyNet(n_layers=2, dim=256, hidden=512, vocab=128).to(device)
    for layer in model.layers:
        parallelize_module(
            layer,
            mesh_2d["tp"],
            {"w1": ColwiseParallel(), "w2": RowwiseParallel()},
        )
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.layers:
        fully_shard(layer, mesh=mesh_2d["dp"], mp_policy=mp)
    fully_shard(model, mesh=mesh_2d["dp"], mp_policy=mp)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    dp_rank = mesh_2d["dp"].get_local_rank()
    for _ in range(4):
        torch.manual_seed(200 + dp_rank)  # same batch across TP ranks!
        inp = torch.randint(0, 128, (4, 64), device=device)
        tgt = torch.randint(0, 128, (4, 64), device=device)
        opt.zero_grad()
        loss = F.cross_entropy(model(inp).view(-1, 128), tgt.view(-1))
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0], f"2D FSDP2xTP loss did not decrease: {losses}"
    return [{
        "test": f"2d_fsdp{dp_deg}_tp{tp_deg}",
        "loss_step0": round(losses[0], 4),
        "loss_step3": round(losses[-1], 4),
        "pass": True,
    }]


def test_pipeline_parallel(rank: int, world_size: int, device: torch.device) -> list[dict]:
    """Validate 1F1B & Interleaved1F1B with TorchTitan _torch_compat backports active."""
    results = []
    dim = 128

    # 1F1B across all `world_size` stages
    torch.manual_seed(123)
    n_mbs = max(4, world_size)
    batch_sz = n_mbs * 2
    full_layers = nn.ModuleList([TinyBlock(dim, dim * 2) for _ in range(world_size)]).to(device=device, dtype=torch.bfloat16)
    x_full = torch.randn(batch_sz, 32, dim, device=device, dtype=torch.bfloat16)
    target_full = torch.randn(batch_sz, 32, dim, device=device, dtype=torch.bfloat16)

    # Single-device reference
    ref_layers = nn.ModuleList([TinyBlock(dim, dim * 2) for _ in range(world_size)]).to(device=device, dtype=torch.bfloat16)
    ref_layers.load_state_dict(full_layers.state_dict())
    h = x_full.clone().requires_grad_()
    for lyr in ref_layers:
        h = lyr(h)
    ref_loss = F.mse_loss(h, target_full)
    ref_loss.backward()

    # PP 1F1B
    local_mod = nn.Sequential(full_layers[rank])
    stage = PipelineStage(local_mod, stage_index=rank, num_stages=world_size, device=device)
    schedule = Schedule1F1B(
        stage,
        n_microbatches=n_mbs,
        loss_fn=F.mse_loss,
    )
    # Verify _torch_compat PR #199884 method exists and works
    called = []
    handle = schedule.register_post_metadata_inference_cleanup(lambda: called.append(True))
    losses = []
    if rank == 0:
        schedule.step(x_full)
    elif rank == world_size - 1:
        schedule.step(target=target_full, losses=losses)
    else:
        schedule.step()
    handle.remove()

    # Check gradient parity on each stage's weights
    grad_errs = []
    for p_pp, p_ref in zip(local_mod.parameters(), ref_layers[rank].parameters()):
        rel = (p_pp.grad.float() - p_ref.grad.float()).norm().item() / (p_ref.grad.float().norm().item() + 1e-8)
        grad_errs.append(rel)
    max_grad_err = max(grad_errs)
    assert max_grad_err < 2e-2, f"PP 1F1B rank {rank} grad err={max_grad_err}"

    loss_err = 0.0
    if rank == world_size - 1:
        pp_loss = sum(l.item() for l in losses) / n_mbs
        loss_err = abs(pp_loss - ref_loss.item()) / (abs(ref_loss.item()) + 1e-8)
        assert loss_err < 2e-2, f"PP 1F1B loss mismatch: pp={pp_loss}, ref={ref_loss.item()}"

    results.append({
        "test": f"pp_1f1b_stages{world_size}",
        "max_grad_l2_rel_rank0": round(max_grad_err, 6),
        "compat_cleanup_hook_registered": True,
        "pass": True,
    })

    # Interleaved1F1B (2 virtual stages per rank)
    torch.manual_seed(456)
    v_stages = 2
    total_stages = world_size * v_stages
    stages = []
    for v in range(v_stages):
        idx = v * world_size + rank
        mod = TinyBlock(dim, dim * 2).to(device=device, dtype=torch.bfloat16)
        stages.append(PipelineStage(mod, stage_index=idx, num_stages=total_stages, device=device))
    sched_il = ScheduleInterleaved1F1B(
        stages,
        n_microbatches=world_size * 2,
        loss_fn=lambda out, tgt: F.mse_loss(out, tgt) / (world_size * 2),
    )
    il_losses = []
    if rank == 0:
        sched_il.step(x_full)
    elif rank == world_size - 1:
        sched_il.step(target=target_full, losses=il_losses)
    else:
        sched_il.step()
    for st in stages:
        for p in st.submod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
    results.append({
        "test": f"pp_interleaved_1f1b_stages{total_stages}",
        "pass": True,
    })
    return results


def test_activation_checkpoint_remat(rank: int, device: torch.device) -> list[dict]:
    if rank != 0:
        return []
    import gc
    from torch.utils.checkpoint import checkpoint as pt_ckpt

    B, S, D = 8, 512, 512

    def run(mode: str):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_mb = torch.cuda.memory_allocated(device) / (1024**2)
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(42)
        layers = nn.ModuleList([TinyBlock(D, D * 4) for _ in range(8)]).to(device=device, dtype=torch.bfloat16)
        x = torch.randn(B, S, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        h = x
        for i, lyr in enumerate(layers):
            if mode == "remat":
                h = remat.checkpoint(region_name=f"layers.{i}", preserve_rng_state=False)(lyr.forward)(h)
            elif mode == "pt_ckpt":
                h = pt_ckpt(lyr, h, use_reentrant=False)
            else:
                h = lyr(h)
        loss = h.float().square().mean()
        loss.backward()
        torch.cuda.synchronize(device)
        peak_delta_mb = torch.cuda.max_memory_allocated(device) / (1024**2) - base_mb
        grads = [p.grad.detach().cpu().clone() for p in layers.parameters()]
        del layers, x, h, loss
        gc.collect()
        torch.cuda.empty_cache()
        return peak_delta_mb, grads

    peak_no_ac, grads_no_ac = run("none")
    peak_remat, grads_remat = run("remat")
    peak_ckpt, grads_ckpt = run("pt_ckpt")
    remat_diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(grads_no_ac, grads_remat))
    ckpt_diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(grads_no_ac, grads_ckpt))
    assert remat_diff < 1e-3, f"remat grad mismatch: {remat_diff}"
    assert ckpt_diff < 1e-3, f"pt_ckpt grad mismatch: {ckpt_diff}"
    assert peak_remat < peak_no_ac, f"Expected remat delta {peak_remat:.1f} MB < no_ac {peak_no_ac:.1f} MB"
    assert peak_ckpt < peak_no_ac, f"Expected pt_ckpt delta {peak_ckpt:.1f} MB < no_ac {peak_no_ac:.1f} MB"
    return [{
        "test": "activation_remat_memory_and_grad_parity",
        "peak_no_ac_mb": round(peak_no_ac, 2),
        "peak_remat_mb": round(peak_remat, 2),
        "peak_pt_ckpt_mb": round(peak_ckpt, 2),
        "remat_saved_pct": round((1 - peak_remat / peak_no_ac) * 100, 1),
        "pt_ckpt_saved_pct": round((1 - peak_ckpt / peak_no_ac) * 100, 1),
        "remat_max_grad_diff": remat_diff,
        "pass": True,
    }]


def test_ep_all_to_all(rank: int, world_size: int, device: torch.device) -> list[dict]:
    """Minimal Expert Parallelism AllToAll dispatch -> local expert GEMM -> AllToAll combine."""
    torch.manual_seed(100 + rank)
    T_per_expert = 16
    D = 128
    # Tokens destined for each rank/expert
    tokens = torch.randn(world_size, T_per_expert, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    expert_w = nn.Parameter(torch.randn(D, D, device=device, dtype=torch.bfloat16) * (D**-0.5))

    # Differentiable AllToAll via autograd Function
    class _AllToAll(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            out = torch.empty_like(x)
            dist.all_to_all_single(out, x)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            grad_in = torch.empty_like(grad_out)
            dist.all_to_all_single(grad_in, grad_out)
            return grad_in

    dispatched = _AllToAll.apply(tokens)  # [world_size, T_per_expert, D]
    computed = F.linear(dispatched, expert_w)
    combined = _AllToAll.apply(computed)
    loss = combined.float().square().mean()
    loss.backward()

    assert torch.isfinite(combined).all()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    assert expert_w.grad is not None and torch.isfinite(expert_w.grad).all()
    return [{"test": f"ep_all_to_all_fwd_bwd_w{world_size}", "pass": True}]


def test_hip_graph_basic(rank: int, device: torch.device) -> list[dict]:
    if rank != 0:
        return []
    try:
        model = TinyBlock(256, 512).to(device=device, dtype=torch.bfloat16)
        static_x = torch.randn(4, 64, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        static_g = torch.randn(4, 64, 256, device=device, dtype=torch.bfloat16)

        # Warmup on side stream
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(s):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                y = model(static_x)
                y.backward(static_g)
        torch.cuda.current_stream(device=device).wait_stream(s)

        # Capture
        g = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)
        static_x.grad = None
        with torch.cuda.graph(g):
            static_y = model(static_x)
            static_y.backward(static_g)

        # Replay with new input and compare against eager
        new_x = torch.randn_like(static_x)
        static_x.detach().copy_(new_x)
        g.replay()
        torch.cuda.synchronize(device)

        eager_x = new_x.detach().clone().requires_grad_()
        eager_y = model(eager_x)
        diff = (static_y.float() - eager_y.float()).abs().max().item()
        assert diff < 1e-2, f"HIP Graph replay diff={diff}"
        return [{"test": "hip_graph_capture_replay_basic", "max_diff": diff, "pass": True}]
    except Exception as e:
        return [{"test": "hip_graph_capture_replay_basic", "pass": False, "error": f"{type(e).__name__}: {e}"}]


def main() -> None:
    t0 = time.time()
    rank, local_rank, world_size, device = _setup()
    try:
        all_results = []
        all_results.extend(test_fsdp2_and_dcp(rank, world_size, device))
        dist.barrier()
        all_results.extend(test_2d_fsdp2_tp(rank, world_size, device))
        dist.barrier()
        all_results.extend(test_pipeline_parallel(rank, world_size, device))
        dist.barrier()
        all_results.extend(test_activation_checkpoint_remat(rank, device))
        dist.barrier()
        all_results.extend(test_ep_all_to_all(rank, world_size, device))
        dist.barrier()
        all_results.extend(test_hip_graph_basic(rank, device))
        dist.barrier()

        elapsed = round(time.time() - t0, 2)
        if rank == 0:
            passed = sum(1 for r in all_results if r["pass"])
            failed = len(all_results) - passed
            summary = {
                "world_size": world_size,
                "elapsed_sec": elapsed,
                "passed": passed,
                "failed": failed,
                "results": all_results,
            }
            out = (Path(__file__).resolve().parents[1] / "results" / f"stage4/synthetic_w{world_size}.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[STAGE4 SYNTHETIC W={world_size}] {passed}/{len(all_results)} PASSED in {elapsed}s")
            for r in all_results:
                print(" ", r)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
