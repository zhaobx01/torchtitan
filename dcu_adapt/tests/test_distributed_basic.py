"""Stage 3 distributed foundation tests on Hygon BW1000 (launch with torchrun --nproc_per_node={2,4,8}).

Covers:
1. RCCL collectives (all_reduce SUM/AVG/MAX, all_gather, reduce_scatter SUM/AVG,
   all_to_all, broadcast, P2P send/recv) in FP32 and BF16.
2. DeviceMesh (1D, 2D, 3D, submesh slicing, and DeviceMesh._concatenate used by TorchTitan FSDP2).
3. DTensor (Shard/Replicate/Partial placement, redistribute, and Colwise+Rowwise TP fwd+bwd numerics).
"""

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor


def _setup():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    return rank, local_rank, world_size, torch.device("cuda", local_rank)


def test_collectives(rank: int, world_size: int, device: torch.device) -> list[dict]:
    results = []
    N = 4096

    for dtype in (torch.float32, torch.bfloat16):
        dname = "fp32" if dtype == torch.float32 else "bf16"
        tol = 1e-5 if dtype == torch.float32 else 2e-2

        # 1. all_reduce SUM / AVG / MAX
        for op_name, op in (
            ("SUM", dist.ReduceOp.SUM),
            ("AVG", dist.ReduceOp.AVG),
            ("MAX", dist.ReduceOp.MAX),
        ):
            t = torch.full((N,), float(rank + 1), device=device, dtype=dtype)
            dist.all_reduce(t, op=op)
            if op_name == "SUM":
                exp = sum(range(1, world_size + 1))
            elif op_name == "AVG":
                exp = sum(range(1, world_size + 1)) / world_size
            else:
                exp = float(world_size)
            max_err = (t.float() - exp).abs().max().item()
            assert max_err <= tol, f"all_reduce {op_name} {dname} err={max_err} > {tol}"
            results.append({"test": f"all_reduce_{op_name}_{dname}", "max_err": max_err, "pass": True})

        # 2. broadcast
        t = torch.full((N,), 3.5 if rank == 0 else -1.0, device=device, dtype=dtype)
        dist.broadcast(t, src=0)
        max_err = (t.float() - 3.5).abs().max().item()
        assert max_err == 0.0, f"broadcast {dname} err={max_err}"
        results.append({"test": f"broadcast_{dname}", "max_err": max_err, "pass": True})

        # 3. all_gather
        local = torch.full((N,), float(rank + 1), device=device, dtype=dtype)
        gathered = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(gathered, local)
        max_err = max((gathered[r].float() - float(r + 1)).abs().max().item() for r in range(world_size))
        assert max_err == 0.0, f"all_gather {dname} err={max_err}"
        results.append({"test": f"all_gather_{dname}", "max_err": max_err, "pass": True})

        # 4. reduce_scatter SUM & AVG
        for op_name, op in (("SUM", dist.ReduceOp.SUM), ("AVG", dist.ReduceOp.AVG)):
            inputs = [
                torch.full((N,), float((rank + 1) + 0.25 * r), device=device, dtype=dtype)
                for r in range(world_size)
            ]
            out = torch.empty((N,), device=device, dtype=dtype)
            dist.reduce_scatter(out, inputs, op=op)
            s = sum((k + 1) + 0.25 * rank for k in range(world_size))
            exp = s if op_name == "SUM" else s / world_size
            max_err = (out.float() - exp).abs().max().item()
            assert max_err <= tol, f"reduce_scatter {op_name} {dname} err={max_err} > {tol}"
            results.append({"test": f"reduce_scatter_{op_name}_{dname}", "max_err": max_err, "pass": True})

        # 5. all_to_all_single
        chunk = 1024
        send = torch.cat(
            [torch.full((chunk,), float(rank * 10 + dst), device=device, dtype=dtype) for dst in range(world_size)]
        )
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        exp_t = torch.cat(
            [torch.full((chunk,), float(src * 10 + rank), device=device, dtype=torch.float32) for src in range(world_size)]
        )
        max_err = (recv.float() - exp_t).abs().max().item()
        assert max_err <= tol, f"all_to_all_single {dname} err={max_err}"
        results.append({"test": f"all_to_all_single_{dname}", "max_err": max_err, "pass": True})

        # 6. P2P ring send/recv via batch_isend_irecv
        next_rank = (rank + 1) % world_size
        prev_rank = (rank - 1) % world_size
        send_t = torch.full((N,), float(rank + 100), device=device, dtype=dtype)
        recv_t = torch.empty((N,), device=device, dtype=dtype)
        ops = [
            dist.P2POp(dist.isend, send_t, next_rank),
            dist.P2POp(dist.irecv, recv_t, prev_rank),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        max_err = (recv_t.float() - float(prev_rank + 100)).abs().max().item()
        assert max_err == 0.0, f"p2p_ring {dname} err={max_err}"
        results.append({"test": f"p2p_ring_{dname}", "max_err": max_err, "pass": True})

    return results


def test_device_mesh(rank: int, world_size: int) -> list[dict]:
    results = []

    # 1D mesh
    m1 = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
    assert m1.get_local_rank("dp") == rank
    results.append({"test": f"mesh_1d_{world_size}", "pass": True})

    # 2D meshes & DeviceMesh._concatenate (required by TorchTitan fsdp.py)
    if world_size == 4:
        m2 = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp", "tp"))
        cat = DeviceMesh._concatenate([m2["dp"], m2["tp"]])
        assert cat.shape == (2, 2)
        results.append({"test": "mesh_2d_2x2_and_concatenate", "pass": True})
    elif world_size == 8:
        for shape in ((2, 4), (4, 2)):
            m2 = init_device_mesh("cuda", shape, mesh_dim_names=("dp", "tp"))
            cat = DeviceMesh._concatenate([m2["dp"], m2["tp"]])
            assert cat.shape == shape
            results.append({"test": f"mesh_2d_{shape[0]}x{shape[1]}_and_concatenate", "pass": True})
        m3 = init_device_mesh("cuda", (2, 2, 2), mesh_dim_names=("pp", "dp", "tp"))
        cat3 = DeviceMesh._concatenate([m3["dp"], m3["tp"]])
        assert cat3.shape == (2, 2)
        results.append({"test": "mesh_3d_2x2x2_and_concatenate", "pass": True})

    return results


def test_dtensor(rank: int, world_size: int, device: torch.device) -> list[dict]:
    results = []
    mesh_1d = init_device_mesh("cuda", (world_size,), mesh_dim_names=("tp",))

    # 1. Shard <-> Replicate <-> Shard(1) redistribute roundtrip
    torch.manual_seed(1234)
    full = torch.randn(64, 128, device=device, dtype=torch.float32)
    dt_s0 = distribute_tensor(full, mesh_1d, [Shard(0)])
    dt_s1 = dt_s0.redistribute(mesh_1d, [Shard(1)])
    dt_rep = dt_s1.redistribute(mesh_1d, [Replicate()])
    err = (dt_rep.to_local() - full).abs().max().item()
    assert err == 0.0, f"DTensor redistribute roundtrip err={err}"
    results.append({"test": "dtensor_redistribute_1d", "max_err": err, "pass": True})

    # 2. Colwise + Rowwise TP MLP (produces Partial -> Replicate) fwd + bwd vs single-device ref
    for dtype in (torch.float32, torch.bfloat16):
        dname = "fp32" if dtype == torch.float32 else "bf16"
        torch.manual_seed(42)
        B, D, H = 32, 256, 512
        x_full = torch.randn(B, D, device=device, dtype=dtype)
        w1_full = torch.randn(H, D, device=device, dtype=dtype) * (D**-0.5)
        w2_full = torch.randn(D, H, device=device, dtype=dtype) * (H**-0.5)
        grad_out = torch.randn(B, D, device=device, dtype=dtype)

        # Single-device reference
        rx = x_full.detach().clone().requires_grad_()
        rw1 = w1_full.detach().clone().requires_grad_()
        rw2 = w2_full.detach().clone().requires_grad_()
        ry = torch.nn.functional.gelu(rx @ rw1.T) @ rw2.T
        rdx, rdw1, rdw2 = torch.autograd.grad(ry, (rx, rw1, rw2), grad_out)

        # DTensor TP: x=Replicate, w1=Shard(0) (colwise), w2=Shard(1) (rowwise -> Partial -> Replicate)
        dx_in = distribute_tensor(x_full.detach().clone(), mesh_1d, [Replicate()]).requires_grad_()
        dw1_in = distribute_tensor(w1_full.detach().clone(), mesh_1d, [Shard(0)]).requires_grad_()
        dw2_in = distribute_tensor(w2_full.detach().clone(), mesh_1d, [Shard(1)]).requires_grad_()
        dgrad = distribute_tensor(grad_out.detach().clone(), mesh_1d, [Replicate()])

        hidden = torch.nn.functional.gelu(dx_in @ dw1_in.T)  # Shard(1)
        dy_partial = hidden @ dw2_in.T  # Partial
        assert any(isinstance(p, Partial) for p in dy_partial.placements)
        dy = dy_partial.redistribute(mesh_1d, [Replicate()])
        ddx, ddw1, ddw2 = torch.autograd.grad(dy, (dx_in, dw1_in, dw2_in), dgrad)

        out_err = (dy.to_local().float() - ry.float()).norm().item() / ry.float().norm().item()
        dx_err = (ddx.full_tensor().float() - rdx.float()).norm().item() / rdx.float().norm().item()
        dw1_err = (ddw1.full_tensor().float() - rdw1.float()).norm().item() / rdw1.float().norm().item()
        dw2_err = (ddw2.full_tensor().float() - rdw2.float()).norm().item() / rdw2.float().norm().item()

        tol = 1e-4 if dtype == torch.float32 else 2e-2
        assert max(out_err, dx_err, dw1_err, dw2_err) < tol, (
            f"DTensor TP {dname} err: out={out_err}, dx={dx_err}, dw1={dw1_err}, dw2={dw2_err}"
        )
        results.append({
            "test": f"dtensor_tp_colwise_rowwise_{dname}",
            "out_l2_rel": out_err,
            "dx_l2_rel": dx_err,
            "dw1_l2_rel": dw1_err,
            "dw2_l2_rel": dw2_err,
            "pass": True,
        })

    # 3. 2D Mesh DTensor redistribute when world_size >= 4
    if world_size in (4, 8):
        dp_deg = 2
        tp_deg = world_size // 2
        mesh_2d = init_device_mesh("cuda", (dp_deg, tp_deg), mesh_dim_names=("dp", "tp"))
        torch.manual_seed(99)
        t2 = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        dt2 = distribute_tensor(t2, mesh_2d, [Shard(0), Shard(1)])
        dt2_rep = dt2.redistribute(mesh_2d, [Replicate(), Replicate()])
        err2 = (dt2_rep.to_local().float() - t2.float()).abs().max().item()
        assert err2 == 0.0, f"DTensor 2D redistribute err={err2}"
        results.append({"test": f"dtensor_2d_{dp_deg}x{tp_deg}_redistribute", "max_err": err2, "pass": True})

    return results


def main() -> None:
    t0 = time.time()
    rank, local_rank, world_size, device = _setup()
    try:
        res_comm = test_collectives(rank, world_size, device)
        dist.barrier()
        res_mesh = test_device_mesh(rank, world_size)
        dist.barrier()
        res_dt = test_dtensor(rank, world_size, device)
        dist.barrier()

        elapsed = round(time.time() - t0, 2)
        if rank == 0:
            summary = {
                "world_size": world_size,
                "elapsed_sec": elapsed,
                "collectives": res_comm,
                "device_mesh": res_mesh,
                "dtensor": res_dt,
                "total_passed": len(res_comm) + len(res_mesh) + len(res_dt),
            }
            out_path = (Path(__file__).resolve().parents[1] / "results" / f"stage3_dist_w{world_size}.json")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[WORLD_SIZE={world_size}] ALL {summary['total_passed']} CHECKS PASSED in {elapsed}s")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
