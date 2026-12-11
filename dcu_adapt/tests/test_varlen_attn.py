"""Stage 2 supplemental DCU tests for varlen_attn: head_dim=64/128, MHA & GQA, multi-doc packing,
and diagnostic comparison against preinstalled flash_attn 2.8.4+dtk2610.
"""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from torchtitan.models.common.attention import (
    VarlenAttentionMetadata,
    VarlenInnerAttention,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires DCU/CUDA")

METRICS_LOG = (Path(__file__).resolve().parents[1] / "results" / "stage2_varlen_metrics.jsonl")


def _record_metric(entry: dict) -> None:
    METRICS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _reference_packed_sdpa_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    doc_lens: list[int],
    causal: bool,
    enable_gqa: bool,
) -> torch.Tensor:
    """Per-document exact FP64 MATH SDPA reference on packed [T, H, D] inputs."""
    outs = []
    offset = 0
    for L in doc_lens:
        q_doc = q[offset : offset + L].transpose(0, 1).unsqueeze(0)  # [1, Hq, L, D]
        k_doc = k[offset : offset + L].transpose(0, 1).unsqueeze(0)  # [1, Hkv, L, D]
        v_doc = v[offset : offset + L].transpose(0, 1).unsqueeze(0)
        with sdpa_kernel(SDPBackend.MATH):
            out_doc = F.scaled_dot_product_attention(
                q_doc, k_doc, v_doc, is_causal=causal, enable_gqa=enable_gqa
            )
        outs.append(out_doc.squeeze(0).transpose(0, 1))  # [L, Hq, D]
        offset += L
    return torch.cat(outs, dim=0)


def _err_stats(actual: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = (actual.double() - ref.double()).abs()
    l2_rel = (diff.norm() / ref.double().norm()).item()
    return {
        "l2_rel": l2_rel,
        "mae": diff.mean().item(),
        "max_ae": diff.max().item(),
    }


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "n_heads,n_kv_heads,head_dim",
    [
        (8, 8, 64),    # MHA head_dim=64
        (8, 8, 128),   # MHA head_dim=128
        (32, 8, 128),  # Qwen3-8B GQA head_dim=128
    ],
)
@pytest.mark.parametrize("causal", [True, False])
def test_varlen_inner_attention_packed_mha_gqa(dtype, n_heads, n_kv_heads, head_dim, causal):
    torch.manual_seed(42)
    doc_lens = [37, 128, 63, 28]  # total T = 256, uneven packed documents
    total_tokens = sum(doc_lens)
    cu_seqlens = torch.tensor(
        [0, 37, 165, 228, 256], device="cuda", dtype=torch.int32
    )
    metadata = VarlenAttentionMetadata(cu_seqlens, cu_seqlens, max(doc_lens), max(doc_lens))
    enable_gqa = n_heads != n_kv_heads

    attn = VarlenInnerAttention.Config(
        window_size=(-1, 0) if causal else (-1, -1)
    ).build()

    q = torch.randn(total_tokens, n_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(total_tokens, n_kv_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(total_tokens, n_kv_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    ref_q = q.detach().double().requires_grad_()
    ref_k = k.detach().double().requires_grad_()
    ref_v = v.detach().double().requires_grad_()

    out = attn(q, k, v, attention_metadata=metadata, enable_gqa=enable_gqa)
    ref_out = _reference_packed_sdpa_fp64(ref_q, ref_k, ref_v, doc_lens, causal, enable_gqa)

    grad_out = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
    ref_dq, ref_dk, ref_dv = torch.autograd.grad(
        ref_out, (ref_q, ref_k, ref_v), grad_out.double()
    )

    stats = {
        "op": "VarlenInnerAttention",
        "dtype": str(dtype).replace("torch.", ""),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "causal": causal,
        "doc_lens": doc_lens,
        "out": _err_stats(out, ref_out),
        "dq": _err_stats(dq, ref_dq),
        "dk": _err_stats(dk, ref_dk),
        "dv": _err_stats(dv, ref_dv),
    }
    _record_metric(stats)

    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(g).all() for g in (dq, dk, dv))

    # Match official TorchTitan test_varlen_attention.py strict tolerance
    tol = 0.001 if dtype == torch.float16 else 0.01
    for name in ("out", "dq", "dk", "dv"):
        assert stats[name]["l2_rel"] < tol, (
            f"{name} L2 rel err {stats[name]['l2_rel']:.6f} >= {tol} "
            f"(stats={stats[name]})"
        )


def test_varlen_vs_flash_attn_284_qwen3_8b_shape():
    """Diagnostic comparison on Qwen3-8B shape (T=2048, 32Q/8KV, head_dim=128, BF16, causal)."""
    from flash_attn import flash_attn_varlen_func

    torch.manual_seed(123)
    doc_lens = [512, 1024, 512]  # total T = 2048
    total_tokens = sum(doc_lens)
    cu_seqlens = torch.tensor([0, 512, 1536, 2048], device="cuda", dtype=torch.int32)
    max_seqlen = max(doc_lens)
    metadata = VarlenAttentionMetadata(cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)

    q_base = torch.randn(total_tokens, 32, 128, device="cuda", dtype=torch.bfloat16)
    k_base = torch.randn(total_tokens, 8, 128, device="cuda", dtype=torch.bfloat16)
    v_base = torch.randn(total_tokens, 8, 128, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn_like(q_base)

    # 1. Exact FP64 reference
    rq = q_base.detach().double().requires_grad_()
    rk = k_base.detach().double().requires_grad_()
    rv = v_base.detach().double().requires_grad_()
    ref_out = _reference_packed_sdpa_fp64(rq, rk, rv, doc_lens, causal=True, enable_gqa=True)
    ref_dq, ref_dk, ref_dv = torch.autograd.grad(ref_out, (rq, rk, rv), grad_out.double())

    # 2. TorchTitan VarlenInnerAttention (ATen _flash_attention_forward)
    attn = VarlenInnerAttention.Config(window_size=(-1, 0)).build()
    q1 = q_base.detach().clone().requires_grad_()
    k1 = k_base.detach().clone().requires_grad_()
    v1 = v_base.detach().clone().requires_grad_()
    out1 = attn(q1, k1, v1, attention_metadata=metadata, enable_gqa=True)
    dq1, dk1, dv1 = torch.autograd.grad(out1, (q1, k1, v1), grad_out)

    # 3. Preinstalled flash_attn 2.8.4+dtk2610
    q2 = q_base.detach().clone().requires_grad_()
    k2 = k_base.detach().clone().requires_grad_()
    v2 = v_base.detach().clone().requires_grad_()
    out2 = flash_attn_varlen_func(
        q2, k2, v2, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True
    )
    dq2, dk2, dv2 = torch.autograd.grad(out2, (q2, k2, v2), grad_out)

    comparison = {
        "op": "varlen_vs_flash_attn_284_qwen3_8b",
        "shape": "T=2048, 32Q/8KV, D=128, BF16, causal",
        "torchtitan_varlen_vs_fp64": {
            "out": _err_stats(out1, ref_out),
            "dq": _err_stats(dq1, ref_dq),
            "dk": _err_stats(dk1, ref_dk),
            "dv": _err_stats(dv1, ref_dv),
        },
        "flash_attn_284_vs_fp64": {
            "out": _err_stats(out2, ref_out),
            "dq": _err_stats(dq2, ref_dq),
            "dk": _err_stats(dk2, ref_dk),
            "dv": _err_stats(dv2, ref_dv),
        },
        "varlen_vs_flash_attn_284_diff": {
            "out": _err_stats(out1, out2),
            "dq": _err_stats(dq1, dq2),
            "dk": _err_stats(dk1, dk2),
            "dv": _err_stats(dv1, dv2),
        },
    }
    _record_metric(comparison)

    for key in ("out", "dq", "dk", "dv"):
        assert comparison["torchtitan_varlen_vs_fp64"][key]["l2_rel"] < 0.01
        assert comparison["flash_attn_284_vs_fp64"][key]["l2_rel"] < 0.01
