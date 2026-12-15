# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reduced-layer DeepSeek-V3 671B baseline recipes for 8x Hygon BW1000 DCU.

The full 671B model needs roughly 16 bytes per parameter for FSDP2 + AdamW
training (bf16 param/grad, fp32 master weight, two fp32 Adam moments), i.e.
about 10.5 TB, while 8x64G provides 512 GB. Since routed experts hold ~98% of
the parameters, the baseline is built by shrinking two axes at once:

    A: 2 layers (1 dense + 1 MoE) x 256 experts   -> ~13.8 B params
    B: 8 layers (1 dense + 7 MoE) x 32 experts    -> ~13.9 B params

Both keep the 671B MLA geometry, group-limited routing, shared expert and
aux loss, so the MoE/EP code paths stay on the critical path.

This module is a zero-invasion add-on: it only composes config builders that
already live in ``torchtitan-v0.4.0`` and never patches upstream files.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.common import ComplexRoPE, Sigmoid
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.deepseek_v3 import build_model_config
from torchtitan.models.deepseek_v3.flavors import _build_dsv3_layers
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity

from .debug_patches import patch_grouped_mm_empty_input_fix

# Unconditional fix for a confirmed DCU/ROCm backend bug: torch._grouped_mm
# raises "unsupported layout in 2d/3d" when an EP rank's local expert shard
# receives zero dispatched tokens for a microbatch. See debug_patches.py for
# the full root-cause writeup and the evidence run under
# dcu_adapt/deepseek_v3/results/A/20261212_224731/.
patch_grouped_mm_empty_input_fix()

__all__ = [
    "build_reduced_dsv3",
    "estimate_params",
    "dsv3_a_2l_256e_ep8",
    "dsv3_b_8l_32e_ep8",
    "dsv3_a_2l_256e_ep1",
    "dsv3_b_8l_32e_ep1",
    "dsv3_3d1m_256e_ep8",
    "dsv3_3d2m_256e_ep8",
    "dsv3_3d1m_256e_ep8_bf16mom",
    "dsv3_3d2m_256e_ep8_bf16mom",
    "dsv3_3d1m_256e_ep8_remat",
    "dsv3_3d2m_256e_ep8_remat",
    "dsv3_3d1m_256e_ep8_bf16mom_remat",
    "dsv3_3d2m_256e_ep8_bf16mom_remat",
    "dsv3_3d1m_256e_ep8_bf16mom_fullremat",
    "dsv3_3d2m_256e_ep8_bf16mom_fullremat",
    "dsv3_b1_1d1m_256e_ep8",
    "dsv3_b2_1d7m_32e_ep8",
    "dsv3_b3_3d1m_256e_ep8",
    "dsv3_b3_3d1m_256e_ep8_bf16mom",
    "dsv3_b4_3d2m_256e_ep8",
    "dsv3_b4_3d2m_256e_ep8_bf16mom",
    "dsv3_b4_3d2m_256e_ep8_bf16mom_remat",
]

# Architecture constants copied from ``_671b`` in
# torchtitan/models/deepseek_v3/flavors.py:726. Only layer count, dense-layer
# count and expert count are varied by this module.
_DSV3_671B_ARCH = dict(
    dim=7168,
    n_heads=128,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    mscale=1.0,
    dense_hidden_dim=18432,
    moe_hidden_dim=2048,
    num_shared_experts=1,
    router_top_k=8,
)
_DSV3_671B_VOCAB = 129280
_DSV3_671B_ROPE_DIM = 64
_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error


def _build_yarn_rope(seq_len: int) -> ComplexRoPE.Config:
    """Same YaRN rope settings as the 671B flavor."""
    return ComplexRoPE.Config(
        dim=_DSV3_671B_ROPE_DIM,
        max_context_length=seq_len,
        theta=10000.0,
        scaling="yarn",
        rope_factor=40.0,
        beta_fast=32.0,
        beta_slow=1.0,
        original_seq_len=4096,
    )


def build_reduced_dsv3(
    *,
    n_layers: int,
    n_dense_layers: int,
    num_experts: int,
    seq_len: int,
    parallelism: ParallelismConfig,
    attn_backend: str = "varlen",
):
    """Rebuild the 671B layer list at a smaller depth/expert count.

    Embedding, final norm, lm_head and the sharding declarations are taken from
    the stock ``671B`` flavor; only ``layers`` is replaced so that the layer
    count and expert count stay the single degree of freedom.
    """
    if n_dense_layers < 0 or n_dense_layers > n_layers:
        raise ValueError(
            f"n_dense_layers ({n_dense_layers}) must be within [0, n_layers "
            f"({n_layers})]"
        )
    if num_experts % 8 != 0:
        # Group-limited routing uses 8 expert groups; keep every group equal.
        raise ValueError(f"num_experts ({num_experts}) must be divisible by 8")
    if _DSV3_671B_ARCH["router_top_k"] > (num_experts // 8) * 4:
        raise ValueError(
            f"router_top_k ({_DSV3_671B_ARCH['router_top_k']}) must be <= the "
            f"number of candidates kept by group-limited routing for "
            f"num_experts={num_experts}"
        )

    base = build_model_config(
        "671B",
        seq_len=seq_len,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )
    enable_sp = parallelism.enable_sequence_parallel
    layers = _build_dsv3_layers(
        n_layers=n_layers,
        n_dense_layers=n_dense_layers,
        num_experts=num_experts,
        router_score_func=Sigmoid.Config(),
        router_num_expert_groups=8,
        router_num_limited_groups=4,
        router_route_scale=2.5,
        router_route_norm=True,
        aux_loss_coeff=1e-3,
        attn_backend=attn_backend,
        rope=_build_yarn_rope(seq_len),
        enable_sp=enable_sp,
        enable_ep=parallelism.expert_parallel_degree > 1,
        **_DSV3_671B_ARCH,
    )
    return dataclasses.replace(base, layers=layers)


def estimate_params(
    *, n_layers: int, n_dense_layers: int, num_experts: int
) -> dict[str, int]:
    """Analytic parameter count, used by the offline config check.

    Counting analytically avoids materializing a 14 B-parameter module just to
    print a number. The formulas mirror the module shapes built by
    ``build_mla_moe_layers``.
    """
    a = _DSV3_671B_ARCH
    dim = a["dim"]
    heads = a["n_heads"]
    qk_head = a["qk_nope_head_dim"] + a["qk_rope_head_dim"]
    v_head = a["v_head_dim"]

    mla = (
        dim * a["q_lora_rank"]  # q_a_proj
        + a["q_lora_rank"] * heads * qk_head  # q_b_proj
        + dim * (a["kv_lora_rank"] + a["qk_rope_head_dim"])  # kv_a_proj_with_mqa
        + a["kv_lora_rank"] * heads * (a["qk_nope_head_dim"] + v_head)  # kv_b_proj
        + heads * v_head * dim  # o_proj
        + a["q_lora_rank"]
        + a["kv_lora_rank"]
        + 2 * dim  # attention/ffn norms
    )
    dense_ffn = 3 * dim * a["dense_hidden_dim"]
    moe = (
        (num_experts + a["num_shared_experts"])
        * 3
        * dim
        * a["moe_hidden_dim"]
        + dim * num_experts  # router gate
        + 2 * dim  # attention/ffn norms
    )

    n_moe_layers = n_layers - n_dense_layers
    layer_params = mla * n_layers + dense_ffn * n_dense_layers + moe * n_moe_layers
    embed = _DSV3_671B_VOCAB * dim
    head = _DSV3_671B_VOCAB * dim
    total = layer_params + embed + head + dim
    return {
        "per_mla": mla,
        "per_dense_ffn": dense_ffn,
        "per_moe": moe,
        "layers": layer_params,
        "embed_and_head": embed + head + dim,
        "total": total,
    }


_UNSET = object()


def _build_baseline(
    *,
    n_layers: int,
    n_dense_layers: int,
    num_experts: int,
    expert_parallel_degree: int,
    tag: str,
    seq_len: int | None = None,
    tokens_per_rank_multiplier: int = 4,
    moment_dtype: str = "parameter",
    activation_remat: ActivationRematConfig | None | object = _UNSET,
) -> Trainer.Config:
    seq_len = seq_len or 2048
    if activation_remat is _UNSET:
        activation_remat_cfg: ActivationRematConfig | None = (
            DefaultActivationRematConfig()
        )
    else:
        activation_remat_cfg = activation_remat  # type: ignore[assignment]

    parallelism = ParallelismConfig(
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
        expert_parallel_degree=expert_parallel_degree,
    )
    model_config = build_reduced_dsv3(
        n_layers=n_layers,
        n_dense_layers=n_dense_layers,
        num_experts=num_experts,
        seq_len=seq_len,
        parallelism=parallelism,
    )

    steps = _env_int("TITAN_STEPS", 200)
    log_freq = _env_int("TITAN_LOG_FREQ", 10 if steps >= 100 else 1)
    tokens_per_rank = tokens_per_rank_multiplier * model_config.max_context_length
    # The stock all-to-all EP dispatcher syncs with the CPU, so CUDA graphs and
    # the document-capacity heuristic are both disabled under EP.
    disable_cuda_graphs = parallelism.expert_parallel_degree > 1

    dump_folder = os.environ.get("TITAN_DUMP_FOLDER") or str(_RESULTS_DIR / tag)
    enable_profiler = os.environ.get("TITAN_ENABLE_PROFILER") == "1"
    if enable_profiler:
        profiler_cfg = Profiler.Config(
            enable_profiling=True,
            profile_freq=_env_int("TITAN_PROFILE_FREQ", 14),
            profiler_warmup=_env_int("TITAN_PROFILE_WARMUP", 3),
            profiler_active=_env_int("TITAN_PROFILE_ACTIVE", 1),
            profiler_repeat=_env_int("TITAN_PROFILE_REPEAT", 1),
            save_traces_folder="profiling/traces",
        )
    else:
        profiler_cfg = Profiler.Config(enable_profiling=False)

    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=log_freq),
        model=model_config,
        dataloader=GrainDataLoader.Config(
            max_num_documents=(
                None
                if disable_cuda_graphs
                else c4_document_capacity(tokens_per_rank)
            ),
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=2.2e-4,
                        fused=True,
                        moment_dtype=moment_dtype,
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            disable_cuda_graphs=disable_cuda_graphs,
            num_tokens_per_microbatch_per_dp_rank=tokens_per_rank,
            max_context_length=model_config.max_context_length,
            steps=steps,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=activation_remat_cfg,
        profiler=profiler_cfg,
        debug=DebugConfig(save_config_file="resolved_config.json"),
        dump_folder=dump_folder,
    )


def dsv3_a_2l_256e_ep8(seq_len: int | None = None) -> Trainer.Config:
    """Stage A: 2 layers x 256 experts, expert-parallel over all 8 ranks."""
    return _build_baseline(
        n_layers=2,
        n_dense_layers=1,
        num_experts=256,
        expert_parallel_degree=8,
        tag="stage_a_2l_256e_ep8",
        seq_len=seq_len,
    )


def dsv3_b_8l_32e_ep8(seq_len: int | None = None) -> Trainer.Config:
    """Stage B: 8 layers x 32 experts, expert-parallel over all 8 ranks.

    Uses a 1x (not 4x) tokens-per-microbatch multiplier: with 7 MoE layers
    the per-step activation/runtime overhead (recompute buffers, grouped-mm
    intermediates, EP all-to-all buffers) was observed to roughly match the
    static weight+optimizer budget at 4x, causing an OOM at step 1
    (54.74 GiB/85.55% used, then an allocation failure). 1x keeps the same
    model/EP geometry while cutting that overhead roughly proportionally.
    """
    return _build_baseline(
        n_layers=8,
        n_dense_layers=1,
        num_experts=32,
        expert_parallel_degree=8,
        tag="stage_b_8l_32e_ep8",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
    )


def dsv3_a_2l_256e_ep1(seq_len: int | None = None) -> Trainer.Config:
    """Fallback for stage A: pure FSDP2, no expert all-to-all."""
    return _build_baseline(
        n_layers=2,
        n_dense_layers=1,
        num_experts=256,
        expert_parallel_degree=1,
        tag="stage_a_2l_256e_ep1",
        seq_len=seq_len,
    )


def dsv3_b_8l_32e_ep1(seq_len: int | None = None) -> Trainer.Config:
    """Fallback for stage B: pure FSDP2, no expert all-to-all."""
    return _build_baseline(
        n_layers=8,
        n_dense_layers=1,
        num_experts=32,
        expert_parallel_degree=1,
        tag="stage_b_8l_32e_ep1",
        seq_len=seq_len,
    )


def dsv3_3d1m_256e_ep8(seq_len: int | None = None) -> Trainer.Config:
    """Tier 0: 3 Dense + 1 MoE (4 layers) x 256 experts, EP=8, FP32 AdamW, no remat, 1x2048."""
    return _build_baseline(
        n_layers=4,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d1m_256e_ep8_t0",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="parameter",
        activation_remat=None,
    )


def dsv3_3d2m_256e_ep8(seq_len: int | None = None) -> Trainer.Config:
    """Tier 0: 3 Dense + 2 MoE (5 layers) x 256 experts, EP=8, FP32 AdamW, no remat, 1x2048."""
    return _build_baseline(
        n_layers=5,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d2m_256e_ep8_t0",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="parameter",
        activation_remat=None,
    )


def dsv3_3d1m_256e_ep8_bf16mom(seq_len: int | None = None) -> Trainer.Config:
    """Tier 1: 3 Dense + 1 MoE x 256 experts, EP=8, BF16 moments, no remat, 1x2048."""
    return _build_baseline(
        n_layers=4,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d1m_256e_ep8_t1_bf16mom",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="bfloat16",
        activation_remat=None,
    )


def dsv3_3d2m_256e_ep8_bf16mom(seq_len: int | None = None) -> Trainer.Config:
    """Tier 1: 3 Dense + 2 MoE x 256 experts, EP=8, BF16 moments, no remat, 1x2048."""
    return _build_baseline(
        n_layers=5,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d2m_256e_ep8_t1_bf16mom",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="bfloat16",
        activation_remat=None,
    )


def dsv3_3d1m_256e_ep8_remat(seq_len: int | None = None) -> Trainer.Config:
    """Tier 2a: 3 Dense + 1 MoE x 256 experts, EP=8, FP32 AdamW, default remat, 1x2048."""
    return _build_baseline(
        n_layers=4,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d1m_256e_ep8_t2_remat",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="parameter",
        activation_remat=DefaultActivationRematConfig(),
    )


def dsv3_3d2m_256e_ep8_remat(seq_len: int | None = None) -> Trainer.Config:
    """Tier 2a: 3 Dense + 2 MoE x 256 experts, EP=8, FP32 AdamW, default remat, 1x2048."""
    return _build_baseline(
        n_layers=5,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d2m_256e_ep8_t2_remat",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="parameter",
        activation_remat=DefaultActivationRematConfig(),
    )


def dsv3_3d1m_256e_ep8_bf16mom_remat(seq_len: int | None = None) -> Trainer.Config:
    """Tier 2b: 3 Dense + 1 MoE x 256 experts, EP=8, BF16 moments + default remat, 1x2048."""
    return _build_baseline(
        n_layers=4,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d1m_256e_ep8_t2_bf16mom_remat",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="bfloat16",
        activation_remat=DefaultActivationRematConfig(),
    )


def dsv3_3d2m_256e_ep8_bf16mom_remat(seq_len: int | None = None) -> Trainer.Config:
    """Tier 2b: 3 Dense + 2 MoE x 256 experts, EP=8, BF16 moments + default remat, 1x2048."""
    return _build_baseline(
        n_layers=5,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d2m_256e_ep8_t2_bf16mom_remat",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="bfloat16",
        activation_remat=DefaultActivationRematConfig(),
    )


def dsv3_3d1m_256e_ep8_bf16mom_fullremat(seq_len: int | None = None) -> Trainer.Config:
    """Tier 2c: 3 Dense + 1 MoE x 256 experts, EP=8, BF16 moments + full remat, 1x2048."""
    return _build_baseline(
        n_layers=4,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d1m_256e_ep8_t2_bf16mom_fullremat",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="bfloat16",
        activation_remat=FullActivationRematConfig(),
    )


def dsv3_3d2m_256e_ep8_bf16mom_fullremat(seq_len: int | None = None) -> Trainer.Config:
    """Tier 2c: 3 Dense + 2 MoE x 256 experts, EP=8, BF16 moments + full remat, 1x2048."""
    return _build_baseline(
        n_layers=5,
        n_dense_layers=3,
        num_experts=256,
        expert_parallel_degree=8,
        tag="3d2m_256e_ep8_t2_bf16mom_fullremat",
        seq_len=seq_len,
        tokens_per_rank_multiplier=1,
        moment_dtype="bfloat16",
        activation_remat=FullActivationRematConfig(),
    )


# Unified B1-B4 aliases (backward-compatible with legacy stage_a/b & 3d1m/3d2m names)
dsv3_b1_1d1m_256e_ep8 = dsv3_a_2l_256e_ep8
dsv3_b2_1d7m_32e_ep8 = dsv3_b_8l_32e_ep8
dsv3_b3_3d1m_256e_ep8 = dsv3_3d1m_256e_ep8
dsv3_b3_3d1m_256e_ep8_bf16mom = dsv3_3d1m_256e_ep8_bf16mom
dsv3_b4_3d2m_256e_ep8 = dsv3_3d2m_256e_ep8
dsv3_b4_3d2m_256e_ep8_bf16mom = dsv3_3d2m_256e_ep8_bf16mom
dsv3_b4_3d2m_256e_ep8_bf16mom_remat = dsv3_3d2m_256e_ep8_bf16mom_remat


def _check() -> None:
    """Build every config without touching the accelerators and report sizes.

    Used as the pre-flight configuration gate before any GPU run.
    """
    configs = {
        "dsv3_a_2l_256e_ep8": (2, 1, 256),
        "dsv3_b_8l_32e_ep8": (8, 1, 32),
        "dsv3_a_2l_256e_ep1": (2, 1, 256),
        "dsv3_b_8l_32e_ep1": (8, 1, 32),
        "dsv3_3d1m_256e_ep8": (4, 3, 256),
        "dsv3_3d2m_256e_ep8": (5, 3, 256),
        "dsv3_3d1m_256e_ep8_bf16mom": (4, 3, 256),
        "dsv3_3d2m_256e_ep8_bf16mom": (5, 3, 256),
        "dsv3_3d1m_256e_ep8_remat": (4, 3, 256),
        "dsv3_3d2m_256e_ep8_remat": (5, 3, 256),
        "dsv3_3d1m_256e_ep8_bf16mom_remat": (4, 3, 256),
        "dsv3_3d2m_256e_ep8_bf16mom_remat": (5, 3, 256),
        "dsv3_3d1m_256e_ep8_bf16mom_fullremat": (4, 3, 256),
        "dsv3_3d2m_256e_ep8_bf16mom_fullremat": (5, 3, 256),
    }
    for name, (n_layers, n_dense, experts) in configs.items():
        cfg = globals()[name]()
        assert len(cfg.model.layers) == n_layers, (
            f"{name}: built {len(cfg.model.layers)} layers, expected {n_layers}"
        )
        est = estimate_params(
            n_layers=n_layers, n_dense_layers=n_dense, num_experts=experts
        )
        ep = cfg.parallelism.expert_parallel_degree
        opt_cfg = cfg.optim.optimizer.optimizers[0]
        bytes_per_param = 12 if opt_cfg.moment_dtype == "bfloat16" else 16
        per_rank = est["total"] * bytes_per_param / 8 / 1e9
        remat_name = (
            type(cfg.activation_remat).__name__
            if cfg.activation_remat is not None
            else "None"
        )
        print(
            f"{name:38s} L={n_layers}({n_dense}D+{n_layers-n_dense}M) E={experts:3d} ep={ep} "
            f"total={est['total'] / 1e9:5.2f}B "
            f"mom={opt_cfg.moment_dtype:9s} remat={remat_name:28s} "
            f"static/rank={per_rank:5.1f}GB "
            f"tok/rank={cfg.training.num_tokens_per_microbatch_per_dp_rank}"
        )


if __name__ == "__main__":
    _check()
