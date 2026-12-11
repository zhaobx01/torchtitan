"""Stage 2 supplemental DCU core operator tests: GEMM, RMSNorm, RoPE, and FlexAttention."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from torchtitan.models.common import CosSinRoPE
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.nn_modules import RMSNorm


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires DCU/CUDA")

METRICS_LOG = (Path(__file__).resolve().parents[1] / "results" / "stage2_core_ops_metrics.jsonl")


def _record(entry: dict) -> None:
    METRICS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _err(actual: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = (actual.double() - ref.double()).abs()
    return {
        "l2_rel": (diff.norm() / ref.double().norm()).item(),
        "mae": diff.mean().item(),
        "max_ae": diff.max().item(),
    }


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M,K,N", [(1024, 4096, 4096), (2048, 4096, 12288)])
def test_gemm_forward_backward_precision(dtype, M, K, N):
    torch.manual_seed(42)
    scale = K**-0.5
    x = (torch.randn(M, K, device="cuda", dtype=dtype) * scale).detach().requires_grad_()
    w = (torch.randn(N, K, device="cuda", dtype=dtype) * scale).detach().requires_grad_()

    rx = x.detach().double().requires_grad_()
    rw = w.detach().double().requires_grad_()

    y = F.linear(x, w)
    ry = F.linear(rx, rw)

    gy = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, w), gy)
    rdx, rdw = torch.autograd.grad(ry, (rx, rw), gy.double())

    stats = {
        "op": "GEMM",
        "dtype": str(dtype).replace("torch.", ""),
        "shape": [M, K, N],
        "out": _err(y, ry),
        "dx": _err(dx, rdx),
        "dw": _err(dw, rdw),
    }
    _record(stats)

    tol = 0.002 if dtype == torch.float16 else 0.015
    for k_name in ("out", "dx", "dw"):
        assert stats[k_name]["l2_rel"] < tol, f"GEMM {k_name} err={stats[k_name]}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rmsnorm_forward_backward_precision(dtype):
    torch.manual_seed(42)
    dim = 4096
    eps = 1e-6
    norm = RMSNorm.Config(normalized_shape=dim, eps=eps).build().to(device="cuda", dtype=dtype)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)

    x = torch.randn(2048, dim, device="cuda", dtype=dtype, requires_grad=True)
    y = norm(x)
    gy = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, norm.weight), gy)

    rx = x.detach().double().requires_grad_()
    rw = norm.weight.detach().double().requires_grad_()
    ry = rx * torch.rsqrt(rx.pow(2).mean(dim=-1, keepdim=True) + eps) * rw
    rdx, rdw = torch.autograd.grad(ry, (rx, rw), gy.double())

    stats = {
        "op": "RMSNorm",
        "dtype": str(dtype).replace("torch.", ""),
        "out": _err(y, ry),
        "dx": _err(dx, rdx),
        "dw": _err(dw, rdw),
    }
    _record(stats)

    tol = 1e-5 if dtype == torch.float32 else 0.01
    for k_name in ("out", "dx", "dw"):
        assert stats[k_name]["l2_rel"] < tol, f"RMSNorm {k_name} err={stats[k_name]}"


def test_rope_forward_backward_precision():
    torch.manual_seed(42)
    head_dim = 128
    seq_len = 2048
    rope = CosSinRoPE.Config(dim=head_dim, max_context_length=seq_len, theta=1000000.0).build().to("cuda")
    rope.init_states()

    q = torch.randn(seq_len, 32, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(seq_len, 8, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    positions = torch.arange(seq_len, device="cuda", dtype=torch.int64)

    q_out, k_out = rope(q, k, positions=positions)
    gq = torch.randn_like(q_out)
    gk = torch.randn_like(k_out)
    dq, dk = torch.autograd.grad((q_out, k_out), (q, k), (gq, gk))

    assert torch.isfinite(q_out).all() and torch.isfinite(k_out).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    # RoPE is an orthogonal rotation: norm must be preserved within BF16 precision
    q_norm_rel = ((q_out.double().norm(dim=-1) - q.double().norm(dim=-1)).abs() / q.double().norm(dim=-1)).mean().item()
    k_norm_rel = ((k_out.double().norm(dim=-1) - k.double().norm(dim=-1)).abs() / k.double().norm(dim=-1)).mean().item()
    _record({"op": "CosSinRoPE", "q_norm_rel": q_norm_rel, "k_norm_rel": k_norm_rel})
    assert q_norm_rel < 0.01 and k_norm_rel < 0.01


@pytest.mark.parametrize("head_dim", [64, 128])
def test_flex_inner_attention_bf16_precision(head_dim):
    """Test TorchTitan FlexInnerAttention (compiled Triton path) on DCU."""
    torch.manual_seed(42)
    seq_len = 256
    n_heads = 8
    attn_cfg = FlexInnerAttention.Config()
    attn = attn_cfg.build()

    positions = torch.cat([torch.arange(128), torch.arange(128)]).to("cuda")
    block_mask = attn_cfg.build_attention_metadata(positions)

    q = torch.randn(seq_len, n_heads, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(seq_len, n_heads, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(seq_len, n_heads, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    out = attn(q, k, v, attention_metadata=block_mask)
    grad_out = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)

    # Exact FP64 reference per 128-token document
    rq = q.detach().double().requires_grad_()
    rk = k.detach().double().requires_grad_()
    rv = v.detach().double().requires_grad_()
    ref_parts = []
    for s in (0, 128):
        with sdpa_kernel(SDPBackend.MATH):
            part = F.scaled_dot_product_attention(
                rq[s : s + 128].transpose(0, 1).unsqueeze(0),
                rk[s : s + 128].transpose(0, 1).unsqueeze(0),
                rv[s : s + 128].transpose(0, 1).unsqueeze(0),
                is_causal=True,
            ).squeeze(0).transpose(0, 1)
        ref_parts.append(part)
    ref_out = torch.cat(ref_parts, dim=0)
    rdq, rdk, rdv = torch.autograd.grad(ref_out, (rq, rk, rv), grad_out.double())

    stats = {
        "op": "FlexInnerAttention",
        "head_dim": head_dim,
        "dtype": "bfloat16",
        "out": _err(out, ref_out),
        "dq": _err(dq, rdq),
        "dk": _err(dk, rdk),
        "dv": _err(dv, rdv),
    }
    _record(stats)

    for k_name in ("out", "dq", "dk", "dv"):
        assert stats[k_name]["l2_rel"] < 0.01, f"FlexAttention {k_name} err={stats[k_name]}"
