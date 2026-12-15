"""Isolated TorchTitan v0.4.0 framework-level tuning recipes for DeepSeek-V3 B3.

Base reference: B3 (3 Dense + 1 MoE, 256 experts, EP=8, MBS=1, GBS=8, BF16-Mom,
no remat) -> 780.5 ms median step time, 2624.0 tok/s/DCU, 18.16% MFU, 46.27 GiB.

Strictly zero-invasion: reuses ``build_reduced_dsv3`` and ``debug_patches`` from
the parent package without modifying any upstream ``torchtitan-v0.4.0`` files or
existing baseline artifacts.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Literal

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import CommConfig, DebugConfig, OverrideConfig, TrainingConfig
from torchtitan.config.parallelism import FSDPSymmMemScope, ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe import MoE
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler
from torchtitan.tools.garbage_collector import GarbageCollector
from torchtitan.trainer import Trainer
from torchtitan_recipes.models.deepseek_v3 import (
    deepseek_v3_mxfp8_linear_converter_config,
)

from ..debug_patches import patch_grouped_mm_empty_input_fix
from ..reduced_recipe import build_reduced_dsv3
from .patches import configure_tuning_hooks

# Required DCU/ROCm R=0 empty-expert correctness patch (same as B3 baseline).
patch_grouped_mm_empty_input_fix()

_TUNING_RESULTS = Path(__file__).resolve().parent / "results"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _build_tuned_config(
    *,
    tag: str,
    n_layers: int = 4,
    n_dense_layers: int = 3,
    num_experts: int = 256,
    seq_len: int | None = None,
    # Parallelism & FSDP2
    fsdp_reshard_after_forward: Literal["default", "always", "never"] = "default",
    fsdp_defer_gradient_reduction: bool = False,
    fsdp_symm_mem_scope: FSDPSymmMemScope = None,
    fsdp_prefetch_depth: int = 1,
    # Precision & Quantization
    mixed_precision_reduce: Literal["bfloat16", "float32"] = "float32",
    moment_dtype: str = "bfloat16",
    enable_mxfp8: bool = False,
    # Loss & Operators
    loss_num_chunks: int | None = 8,
    override_imports: list[str] | None = None,
    attn_backend: str = "varlen",
    # Compile
    local_compile_regions: list[str] | None = None,  # None => keep model default 6 regions
    per_block_compile: bool = False,
    # MoE
    load_balance_coeff: float | None = None,  # None => keep default 1e-3
    # Batching & Memory
    tokens_per_rank_multiplier: int = 1,
    grad_accum_steps: int = 1,
    activation_remat: ActivationRematConfig | None = None,
    gc_freq: int = 50,
    # Runtime diagnostics
    enable_structured_logging: bool = True,
    comm_trace_buf_size: int = 20000,
) -> Trainer.Config:
    seq_len = seq_len or 2048
    configure_tuning_hooks(
        fsdp_prefetch_depth=fsdp_prefetch_depth,
        per_block_compile=per_block_compile,
    )

    parallelism = ParallelismConfig(
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
        expert_parallel_degree=8,
        fsdp_reshard_after_forward=fsdp_reshard_after_forward,
        fsdp_defer_gradient_reduction=fsdp_defer_gradient_reduction,
        fsdp_symm_mem_scope=fsdp_symm_mem_scope,
    )
    model_config = build_reduced_dsv3(
        n_layers=n_layers,
        n_dense_layers=n_dense_layers,
        num_experts=num_experts,
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=attn_backend,
    )

    if local_compile_regions is not None:
        model_config = dataclasses.replace(
            model_config, local_compile_regions=list(local_compile_regions)
        )

    if load_balance_coeff is not None:
        for _, moe_cfg, _, _ in model_config.traverse(MoE.Config):
            moe_cfg.load_balance_coeff = load_balance_coeff

    steps = _env_int("TITAN_STEPS", 80)
    log_freq = _env_int("TITAN_LOG_FREQ", 1)
    tokens_per_rank = tokens_per_rank_multiplier * model_config.max_context_length
    global_tokens = (
        tokens_per_rank * 8 * grad_accum_steps if grad_accum_steps > 1 else -1
    )

    dump_folder = os.environ.get("TITAN_DUMP_FOLDER") or str(_TUNING_RESULTS / tag)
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

    ce_loss = CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model_config))
    if loss_num_chunks is None:
        loss_cfg = ce_loss
    else:
        loss_cfg = ChunkedLossWrapper.Config(num_chunks=loss_num_chunks, loss_fn=ce_loss)

    trainer_cfg = Trainer.Config(
        loss=loss_cfg,
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=log_freq),
        model=model_config,
        dataloader=GrainDataLoader.Config(
            max_num_documents=None,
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
            disable_cuda_graphs=True,
            num_tokens_per_microbatch_per_dp_rank=tokens_per_rank,
            num_tokens_per_train_step=global_tokens,
            max_context_length=model_config.max_context_length,
            steps=steps,
            mixed_precision_param="bfloat16",
            mixed_precision_reduce=mixed_precision_reduce,
        ),
        parallelism=parallelism,
        comm=CommConfig(trace_buf_size=comm_trace_buf_size),
        garbage_collector=GarbageCollector.Config(gc_freq=gc_freq),
        override=OverrideConfig(imports=list(override_imports or [])),
        checkpointer=None,
        activation_remat=activation_remat,
        profiler=profiler_cfg,
        debug=DebugConfig(
            save_config_file="resolved_config.json",
            enable_structured_logging=enable_structured_logging,
        ),
        dump_folder=dump_folder,
    )
    if enable_mxfp8:
        trainer_cfg = apply_transforms(
            trainer_cfg,
            [deepseek_v3_mxfp8_linear_converter_config(include_lm_head=False)],
        )
    return trainer_cfg


# ---------------------------------------------------------------------------
# Phase 1: B3 Strict Same-BS (MBS=1, GBS=8, 2048 tok/rank) Single-Variable
# ---------------------------------------------------------------------------

def b3_t1_zero2(seq_len: int | None = None) -> Trainer.Config:
    """T1: FSDP2 ZeRO-2 (fsdp_reshard_after_forward='never')."""
    return _build_tuned_config(tag="b3_t1_zero2", seq_len=seq_len, fsdp_reshard_after_forward="never")


def b3_t2_bf16reduce(seq_len: int | None = None) -> Trainer.Config:
    """T2: BF16 FSDP2 ReduceScatter (mixed_precision_reduce='bfloat16')."""
    return _build_tuned_config(tag="b3_t2_bf16reduce", seq_len=seq_len, mixed_precision_reduce="bfloat16")


def b3_t3_loss_unchunked(seq_len: int | None = None) -> Trainer.Config:
    """T3a: Direct CrossEntropyLoss (no 8-chunk M=256 lm_head splitting)."""
    return _build_tuned_config(tag="b3_t3_loss_unchunked", seq_len=seq_len, loss_num_chunks=None)


def b3_t3_loss_chunk2(seq_len: int | None = None) -> Trainer.Config:
    """T3b: ChunkedLossWrapper(num_chunks=2) (M=1024 lm_head GEMMs)."""
    return _build_tuned_config(tag="b3_t3_loss_chunk2", seq_len=seq_len, loss_num_chunks=2)


def b3_t4_fused_mla(seq_len: int | None = None) -> Trainer.Config:
    """T4a: Triton fused MLA Q/KV RoPE & backward pack."""
    return _build_tuned_config(
        tag="b3_t4_fused_mla",
        seq_len=seq_len,
        override_imports=["torchtitan_recipes.overrides.fused_mla.fused_mla"],
    )


def b3_t4_fused_swiglu(seq_len: int | None = None) -> Trainer.Config:
    """T4b: Triton fused SwiGLU (dense + shared + grouped experts)."""
    return _build_tuned_config(
        tag="b3_t4_fused_swiglu",
        seq_len=seq_len,
        override_imports=["torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"],
    )


def b3_t4_fused_all(seq_len: int | None = None) -> Trainer.Config:
    """T4c: Both Triton fused_mla and fused_swiglu."""
    return _build_tuned_config(
        tag="b3_t4_fused_all",
        seq_len=seq_len,
        override_imports=[
            "torchtitan_recipes.overrides.fused_mla.fused_mla",
            "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu",
        ],
    )


def b3_t5_nodiag(seq_len: int | None = None) -> Trainer.Config:
    """T5: Disable structured logging & Flight Recorder ring buffer."""
    return _build_tuned_config(
        tag="b3_t5_nodiag",
        seq_len=seq_len,
        enable_structured_logging=False,
        comm_trace_buf_size=0,
    )


def b3_t6_nocompile(seq_len: int | None = None) -> Trainer.Config:
    """T6a: Reverse ablation disabling default 6 local_compile_regions."""
    return _build_tuned_config(tag="b3_t6_nocompile", seq_len=seq_len, local_compile_regions=[])


def b3_t6_block_compile(seq_len: int | None = None) -> Trainer.Config:
    """T6b: Per-block torch.compile(fullgraph=False) before FSDP2."""
    return _build_tuned_config(
        tag="b3_t6_block_compile",
        seq_len=seq_len,
        local_compile_regions=[],
        per_block_compile=True,
    )


def b3_t7_prefetch2(seq_len: int | None = None) -> Trainer.Config:
    """T7a: FSDP2 explicit 2-layer forward/backward prefetch."""
    return _build_tuned_config(tag="b3_t7_prefetch2", seq_len=seq_len, fsdp_prefetch_depth=2)


def b3_t7_symm_mem(seq_len: int | None = None) -> Trainer.Config:
    """T7b: FSDP2 symmetric-memory communication probe (dense scope)."""
    return _build_tuned_config(tag="b3_t7_symm_mem", seq_len=seq_len, fsdp_symm_mem_scope="dense")


def b3_t8_flex_attn(seq_len: int | None = None) -> Trainer.Config:
    """T8a: FlexAttention backend vs default FlashAttn varlen."""
    return _build_tuned_config(tag="b3_t8_flex_attn", seq_len=seq_len, attn_backend="flex")


def b3_t8_lb001(seq_len: int | None = None) -> Trainer.Config:
    """T8b: Stronger MoE dynamic bias update (load_balance_coeff=0.01)."""
    return _build_tuned_config(tag="b3_t8_lb001", seq_len=seq_len, load_balance_coeff=0.01)


# ---------------------------------------------------------------------------
# Phase 2: B3 Same-BS Optimal Combination (populated / tuned after Phase 1)
# ---------------------------------------------------------------------------

def b3_combo_same_bs(seq_len: int | None = None) -> Trainer.Config:
    """Phase 2 combined B3 recipe (strictly MBS=1, GBS=8); flags overrideable via env."""
    use_zero2 = os.environ.get("COMBO_ZERO2", "1") == "1"
    use_bf16red = os.environ.get("COMBO_BF16_REDUCE", "1") == "1"
    chunks_env = os.environ.get("COMBO_LOSS_CHUNKS", "none")
    loss_chunks = None if chunks_env == "none" else int(chunks_env)
    overrides: list[str] = []
    if os.environ.get("COMBO_FUSED_MLA", "1") == "1":
        overrides.append("torchtitan_recipes.overrides.fused_mla.fused_mla")
    if os.environ.get("COMBO_FUSED_SWIGLU", "1") == "1":
        overrides.append("torchtitan_recipes.overrides.fused_swiglu.fused_swiglu")
    prefetch_depth = _env_int("COMBO_PREFETCH_DEPTH", 1)
    block_compile = os.environ.get("COMBO_BLOCK_COMPILE", "0") == "1"
    lb_env = os.environ.get("COMBO_LB_COEFF", "")
    lb_coeff = float(lb_env) if lb_env else None
    return _build_tuned_config(
        tag="b3_combo_same_bs",
        seq_len=seq_len,
        fsdp_reshard_after_forward="never" if use_zero2 else "default",
        mixed_precision_reduce="bfloat16" if use_bf16red else "float32",
        loss_num_chunks=loss_chunks,
        override_imports=overrides,
        enable_structured_logging=False,
        comm_trace_buf_size=0,
        fsdp_prefetch_depth=prefetch_depth,
        per_block_compile=block_compile,
        local_compile_regions=[] if block_compile else None,
        load_balance_coeff=lb_coeff,
    )


# ---------------------------------------------------------------------------
# Phase 3A: Memory-Headroom & Batch-Scale Track
# ---------------------------------------------------------------------------

def b3_scale_mbs2(seq_len: int | None = None) -> Trainer.Config:
    """Phase 3A: B3 combo + MBS=2 (4096 tok/rank), no remat."""
    cfg = b3_combo_same_bs(seq_len=seq_len)
    cfg.training.num_tokens_per_microbatch_per_dp_rank = 2 * cfg.model.max_context_length
    return cfg


def b3_scale_mbs4_remat(seq_len: int | None = None) -> Trainer.Config:
    """Phase 3A: B3 combo + MBS=4 (8192 tok/rank) + lightweight w13 remat."""
    cfg = b3_combo_same_bs(seq_len=seq_len)
    cfg.training.num_tokens_per_microbatch_per_dp_rank = 4 * cfg.model.max_context_length
    cfg.activation_remat = DefaultActivationRematConfig()
    return cfg


def b3_scale_ga4_defer(seq_len: int | None = None) -> Trainer.Config:
    """Phase 3A: B3 combo + MBS=1, GA=4 (8192 tok/rank/step) + fsdp_defer_gradient_reduction."""
    cfg = b3_combo_same_bs(seq_len=seq_len)
    cfg.parallelism.fsdp_defer_gradient_reduction = True
    cfg.training.num_tokens_per_train_step = 4 * 8 * cfg.model.max_context_length
    return cfg


# ---------------------------------------------------------------------------
# Phase 3B: B4 Lightweight w13 Remat Closure Verification
# ---------------------------------------------------------------------------

def b4_remat_w13(seq_len: int | None = None) -> Trainer.Config:
    """Phase 3B: B4 (3D2M-256E) + DefaultActivationRematConfig (w13 only) + P0 safe optimizations."""
    use_bf16red = os.environ.get("COMBO_BF16_REDUCE", "1") == "1"
    overrides: list[str] = []
    if os.environ.get("COMBO_FUSED_MLA", "1") == "1":
        overrides.append("torchtitan_recipes.overrides.fused_mla.fused_mla")
    if os.environ.get("COMBO_FUSED_SWIGLU", "1") == "1":
        overrides.append("torchtitan_recipes.overrides.fused_swiglu.fused_swiglu")
    return _build_tuned_config(
        tag="b4_remat_w13",
        n_layers=5,
        n_dense_layers=3,
        num_experts=256,
        seq_len=seq_len,
        fsdp_reshard_after_forward="default",  # keep ZeRO-3 on B4 to stay well below 80% VRAM
        mixed_precision_reduce="bfloat16" if use_bf16red else "float32",
        loss_num_chunks=8,
        override_imports=overrides,
        enable_structured_logging=False,
        comm_trace_buf_size=0,
        activation_remat=DefaultActivationRematConfig(),
    )


# ---------------------------------------------------------------------------
# Phase 3C: MXFP8 Independent Compatibility Probe
# ---------------------------------------------------------------------------

def b3_fp8_mxfp8(seq_len: int | None = None) -> Trainer.Config:
    """Phase 3C: MXFP8 dense linear converter probe on B3 (independent of BF16 combo)."""
    return _build_tuned_config(
        tag="b3_fp8_mxfp8",
        seq_len=seq_len,
        enable_mxfp8=True,
        enable_structured_logging=False,
        comm_trace_buf_size=0,
    )


ALL_RECIPES = [
    b3_t1_zero2,
    b3_t2_bf16reduce,
    b3_t3_loss_unchunked,
    b3_t3_loss_chunk2,
    b3_t4_fused_mla,
    b3_t4_fused_swiglu,
    b3_t4_fused_all,
    b3_t5_nodiag,
    b3_t6_nocompile,
    b3_t6_block_compile,
    b3_t7_prefetch2,
    b3_t7_symm_mem,
    b3_t8_flex_attn,
    b3_t8_lb001,
    b3_combo_same_bs,
    b3_scale_mbs2,
    b3_scale_mbs4_remat,
    b3_scale_ga4_defer,
    b4_remat_w13,
    b3_fp8_mxfp8,
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--check-all", action="store_true")
    args = parser.parse_args()
    if args.check_all:
        ok = 0
        for fn in ALL_RECIPES:
            try:
                cfg = fn()
                print(
                    f"[OK] {fn.__name__:22s} layers={len(cfg.model.layers)} "
                    f"reshard={cfg.parallelism.fsdp_reshard_after_forward:7s} "
                    f"red={cfg.training.mixed_precision_reduce:8s} "
                    f"tok/r={cfg.training.num_tokens_per_microbatch_per_dp_rank:4d} "
                    f"ovr={len(cfg.override.imports)}"
                )
                ok += 1
            except Exception as exc:
                print(f"[FAIL] {fn.__name__:22s} -> {type(exc).__name__}: {exc}")
        print(f"\nChecked {ok}/{len(ALL_RECIPES)} tuning recipes.")
