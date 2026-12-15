"""Zero-invasion TorchTitan v0.4.0 official-config-only tuning recipes for 8x Hygon BW1000 (bw45).

Strict rules (locked via /grill-me):
  - ZERO modifications to upstream TorchTitan v0.4.0 source code.
  - Official native TorchTitan v0.4.0 config fields ONLY (no custom PerBlockCompileHook).
  - Strictly retain FP32 master weights (training.dtype="float32", mixed_precision_param="bfloat16");
    NO Full BF16 (training.dtype="bfloat16").
  - Allowed official precision knobs: mixed_precision_reduce="bfloat16", AdamW(moment_dtype="bfloat16", fused=True).
  - Fixed workload: Qwen3-8B, SEQ=2048, fixed_2048.jsonl.
"""

from __future__ import annotations

import os
from pathlib import Path
import grain

from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import CommConfig, DebugConfig, OverrideConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform.async_tensor_parallel import AsyncTensorParallelTransform
from torchtitan.distributed.activation_remat import ActivationRematConfig, FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler
from torchtitan.tools.garbage_collector import GarbageCollector
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity

_FIXED_2048_JSONL = os.environ.get("TITAN_FIXED_2048_JSONL", str(Path(__file__).resolve().parent / "results/fixed_2048/fixed_2048.jsonl"))


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name, "").strip()
    return int(val) if val else default


def _build_tuning_config(
    *,
    case_name: str,
    tp: int = 1,
    dp_replicate: int = 1,
    dp_shard: int = -1,
    enable_sp: bool = True,
    fsdp_reshard: str = "default",
    fsdp_defer_grad_reduce: bool = False,
    fsdp_symm_mem_scope: str | None = None,
    async_tp: bool = False,
    tokens_per_mb_per_dp: int = 2048,
    global_tokens_per_step: int = -1,
    seq_len: int = 2048,
    reduce_dtype: str = "float32",
    moment_dtype: str = "parameter",
    chunked_loss: bool = False,
    local_compile: bool = True,
    fused_swiglu_override: bool = False,
    attn_backend: str = "varlen",
    remat_mode: str = "none",
    structured_logging: bool = True,
    comm_trace_buf: int = 20000,
    gc_freq: int = 50,
    prefetch_mbs: int = 0,
    enable_profiler: bool = False,
    prof_freq: int = 35,
    prof_warmup: int = 3,
    prof_active: int = 2,
) -> Trainer.Config:
    steps = _env_int("TITAN_STEPS", 40)
    log_freq = _env_int("TITAN_LOG_FREQ", 5 if steps < 100 else 10)
    dump_base = os.environ.get("TITAN_DUMP_BASE", str(Path(__file__).resolve().parent / "results/titan_tuning_dump"))

    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=dp_replicate,
        data_parallel_shard_degree=dp_shard,
        tensor_parallel_degree=tp,
        enable_sequence_parallel=enable_sp,
        fsdp_reshard_after_forward=fsdp_reshard,  # type: ignore[arg-type]
        fsdp_defer_gradient_reduction=fsdp_defer_grad_reduce,
        fsdp_symm_mem_scope=fsdp_symm_mem_scope,  # type: ignore[arg-type]
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
    )

    model_config = build_model_config(
        "8B",
        seq_len=seq_len,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )
    if not local_compile:
        model_config.local_compile_regions = []
    if async_tp and tp > 1:
        model_config = AsyncTensorParallelTransform(
            enable_sequence_parallel=enable_sp,
            disable_inplace_wgrad_accum=True,
        ).transform(model_config)

    ce_cfg = CrossEntropyLoss.Config(
        global_vocab_size=decoder_vocab_size(model_config),
    )
    loss_cfg = ChunkedLossWrapper.Config(loss_fn=ce_cfg) if chunked_loss else ce_cfg

    dataset_cfg = SingleDatasetConfig(
        source=HuggingFaceRandomAccessSource.Config(
            path="json",
            split="train",
            load_dataset_kwargs={"data_files": _FIXED_2048_JSONL},
        ),
        processor=TextProcessor.Config(),
        post_filters=(lambda sample: sample is not None,),
    )

    if remat_mode == "none":
        remat_cfg = None
    elif remat_mode == "full":
        remat_cfg = FullActivationRematConfig()
    elif remat_mode == "sel_attn":
        remat_cfg = ActivationRematConfig(
            save_regions=["*"],
            recompute_regions=["*.inner_attention"],
        )
    elif remat_mode == "sel_w13":
        remat_cfg = ActivationRematConfig(
            save_regions=["*"],
            recompute_regions=["*.w13.linear"],
        )
    elif remat_mode == "sel_attn_w13":
        remat_cfg = ActivationRematConfig(
            save_regions=["*"],
            recompute_regions=["*.inner_attention", "*.w13.linear"],
        )
    elif remat_mode == "save_attn_only":
        remat_cfg = ActivationRematConfig(
            save_regions=["*.inner_attention"],
            recompute_regions=[],
        )
    else:
        raise ValueError(f"Unsupported remat_mode={remat_mode!r}")

    override_imports = (
        ["torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"]
        if fused_swiglu_override
        else []
    )

    warmup_steps = 5 if steps >= 20 else 2
    prof_cfg = (
        Profiler.Config(
            enable_profiling=True,
            profile_freq=prof_freq,
            profiler_warmup=prof_warmup,
            profiler_active=prof_active,
        )
        if enable_profiler
        else Profiler.Config()
    )

    return Trainer.Config(
        loss=loss_cfg,
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=log_freq),
        model=model_config,
        dataloader=GrainDataLoader.Config(
            max_num_documents=c4_document_capacity(tokens_per_mb_per_dp),
            dataset=ConcatThenSplitPackingConfig(dataset=dataset_cfg),
            shuffle=False,
            read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=2),
            num_prefetch_microbatches=prefetch_mbs,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=3e-4,
                        fused=True,
                        moment_dtype=moment_dtype,  # type: ignore[arg-type]
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=warmup_steps,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=tokens_per_mb_per_dp,
            num_tokens_per_train_step=global_tokens_per_step,
            max_context_length=seq_len,
            steps=steps,
            disable_cuda_graphs=True,
            dtype="float32",  # Strictly retain FP32 master weights
            mixed_precision_param="bfloat16",
            mixed_precision_reduce=reduce_dtype,  # type: ignore[arg-type]
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=remat_cfg,
        garbage_collector=GarbageCollector.Config(gc_freq=gc_freq),
        comm=CommConfig(trace_buf_size=comm_trace_buf),
        debug=DebugConfig(enable_structured_logging=structured_logging),
        override=OverrideConfig(imports=override_imports),
        profiler=prof_cfg,
        dump_folder=f"{dump_base}/{case_name}",
    )


# =====================================================================
# Stage 1A: Parallelism, FSDP2 Policy & Precision (Track A: GBS=8 = 16384 tok)
# =====================================================================

def T1A_1_ref_t3(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1A_1_ref_t3",
        tp=1, dp_shard=-1, tokens_per_mb_per_dp=2048, global_tokens_per_step=16384,
        reduce_dtype="float32", moment_dtype="parameter",
    )


def T1A_2_fsdp2_bf16opt(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1A_2_fsdp2_bf16opt",
        tp=1, dp_shard=-1, tokens_per_mb_per_dp=2048, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1A_3_fsdp2_reshard_never(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1A_3_fsdp2_reshard_never",
        tp=1, dp_shard=-1, fsdp_reshard="never",
        tokens_per_mb_per_dp=2048, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1A_4_hsdp_2x4(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1A_4_hsdp_2x4",
        tp=1, dp_replicate=2, dp_shard=4,
        tokens_per_mb_per_dp=2048, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1A_5_tp2_sp_ga2(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1A_5_tp2_sp_ga2",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_defer_grad_reduce=True,
        tokens_per_mb_per_dp=2048, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1A_6_tp2_sp_ga1_mb4k(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1A_6_tp2_sp_ga1_mb4k",
        tp=2, dp_shard=-1, enable_sp=True,
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


# =====================================================================
# Stage 1B: Single-Knob Ablations on top of T1A_6 (Track A: GBS=8)
# =====================================================================

def T1B_1_tp2_reshard_never(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_1_tp2_reshard_never",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1B_2_runtime_clean(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_2_runtime_clean",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        structured_logging=False, comm_trace_buf=0, gc_freq=100, prefetch_mbs=2,
    )


def T1B_3_fused_swiglu(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_3_fused_swiglu",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        fused_swiglu_override=True,
    )


def T1B_4_symm_mem(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_4_symm_mem",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        fsdp_symm_mem_scope="all",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1B_5_async_tp(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_5_async_tp",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        async_tp=True,
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1B_6_tp2_no_sp(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_6_tp2_no_sp",
        tp=2, dp_shard=-1, enable_sp=False, fsdp_reshard="never",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
    )


def T1B_7_tp2_chunked_loss(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_7_tp2_chunked_loss",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        chunked_loss=True,
    )


def T1B_8_tp1_reshard_never_clean(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_8_tp1_reshard_never_clean",
        tp=1, dp_shard=-1, fsdp_reshard="never",
        tokens_per_mb_per_dp=2048, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        structured_logging=False, comm_trace_buf=0, gc_freq=100, prefetch_mbs=2,
    )


def T1B_10_combo_all(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_10_combo_all",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        fsdp_symm_mem_scope="all",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        fused_swiglu_override=True,
        structured_logging=False, comm_trace_buf=0, gc_freq=100, prefetch_mbs=2,
    )


def T1B_11_tp4_sp_combo(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1B_11_tp4_sp_combo",
        tp=4, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        fsdp_symm_mem_scope="all",
        tokens_per_mb_per_dp=8192, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        fused_swiglu_override=True,
        structured_logging=False, comm_trace_buf=0, gc_freq=100, prefetch_mbs=2,
    )


# =====================================================================
# Stage 1C: Track B Peak Throughput & GBS=120 Fair Alignment (TP=2 vs TP=1)
# =====================================================================

_TRACK_B_COMMON = dict(
    fsdp_defer_grad_reduce=True,
    fsdp_symm_mem_scope="all",
    reduce_dtype="bfloat16",
    moment_dtype="bfloat16",
    fused_swiglu_override=True,
    structured_logging=False,
    comm_trace_buf=0,
    gc_freq=100,
    prefetch_mbs=2,
)


def T1C_1_tp2_m3_g120_nore_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_1_tp2_m3_g120_nore_fullce",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=12288, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C_2_tp2_m5_g120_def_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_2_tp2_m5_g120_def_fullce",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=20480, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C_3_tp2_m5_g120_def_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_3_tp2_m5_g120_def_chunk",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=20480, global_tokens_per_step=245760,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C_4_tp2_m5_g120_nore_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_4_tp2_m5_g120_nore_chunk",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=20480, global_tokens_per_step=245760,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C_5_tp1_m3_g120_def_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_5_tp1_m3_g120_def_fullce",
        tp=1, dp_shard=-1, fsdp_reshard="default",
        tokens_per_mb_per_dp=6144, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C_6_tp1_m3_g120_nore_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_6_tp1_m3_g120_nore_chunk",
        tp=1, dp_shard=-1, fsdp_reshard="never",
        tokens_per_mb_per_dp=6144, global_tokens_per_step=245760,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C_7_tp1_m5_g120_def_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_7_tp1_m5_g120_def_chunk",
        tp=1, dp_shard=-1, fsdp_reshard="default",
        tokens_per_mb_per_dp=10240, global_tokens_per_step=245760,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C_8_tp2_m5_g240_def_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_8_tp2_m5_g240_def_chunk",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=20480, global_tokens_per_step=491520,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C_9_tp2_m6_g144_selattn(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C_9_tp2_m6_g144_selattn",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=24576, global_tokens_per_step=294912,
        chunked_loss=True, remat_mode="sel_attn", **_TRACK_B_COMMON,
    )


# =====================================================================
# Stage 1C-2: Calibrated Track B Peak & GBS=120 Sweep (Memory-Fitted)
# =====================================================================

def T1C2_1_tp2_m3_g120_def_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_1_tp2_m3_g120_def_fullce",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=12288, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C2_2_tp2_m3_g120_nore_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_2_tp2_m3_g120_nore_chunk",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=12288, global_tokens_per_step=245760,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C2_3_tp2_m3_g120_nore_nodefer(seq_len: int | None = None) -> Trainer.Config:
    cfg = dict(_TRACK_B_COMMON)
    cfg["fsdp_defer_grad_reduce"] = False
    return _build_tuning_config(
        case_name="T1C2_3_tp2_m3_g120_nore_nodefer",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=12288, global_tokens_per_step=245760,
        chunked_loss=False, **cfg,
    )


def T1C2_4_tp2_m4_g128_def_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_4_tp2_m4_g128_def_chunk",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=16384, global_tokens_per_step=262144,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C2_5_tp1_m2_g128_nore_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_5_tp1_m2_g128_nore_fullce",
        tp=1, dp_shard=-1, fsdp_reshard="never",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=262144,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C2_6_tp1_m3_g120_def_chunk(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_6_tp1_m3_g120_def_chunk",
        tp=1, dp_shard=-1, fsdp_reshard="default",
        tokens_per_mb_per_dp=6144, global_tokens_per_step=245760,
        chunked_loss=True, **_TRACK_B_COMMON,
    )


def T1C2_7_tp2_m5_g120_selw13(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_7_tp2_m5_g120_selw13",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=20480, global_tokens_per_step=245760,
        chunked_loss=True, remat_mode="sel_w13", **_TRACK_B_COMMON,
    )


def T1C2_8_tp2_m5_g120_fullac(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_8_tp2_m5_g120_fullac",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=20480, global_tokens_per_step=245760,
        chunked_loss=False, remat_mode="full", **_TRACK_B_COMMON,
    )


def T1C2_9_tp2_m8_g128_fullac(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C2_9_tp2_m8_g128_fullac",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=32768, global_tokens_per_step=262144,
        chunked_loss=True, remat_mode="full", **_TRACK_B_COMMON,
    )


# =====================================================================
# Stage 1C-3: AC=OFF MBS=2/2.5 Sweet Spot (Zero Recompute + Full CE) & Selective AC
# =====================================================================

def T1C3_1_tp2_m2_g128_nore_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C3_1_tp2_m2_g128_nore_fullce",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=8192, global_tokens_per_step=262144,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C3_2_tp2_m2p5_g120_nore_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C3_2_tp2_m2p5_g120_nore_fullce",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=10240, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C3_3_tp2_m2p5_g120_def_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C3_3_tp2_m2p5_g120_def_fullce",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=10240, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C3_4_tp1_m2_g128_def_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C3_4_tp1_m2_g128_def_fullce",
        tp=1, dp_shard=-1, fsdp_reshard="default",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=262144,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T1C3_5_tp1_m5_g120_fullac_fullce(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C3_5_tp1_m5_g120_fullac_fullce",
        tp=1, dp_shard=-1, fsdp_reshard="never",
        tokens_per_mb_per_dp=10240, global_tokens_per_step=245760,
        chunked_loss=False, remat_mode="full", **_TRACK_B_COMMON,
    )


def T1C3_6_tp2_m4_g128_saveattn(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T1C3_6_tp2_m4_g128_saveattn",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=16384, global_tokens_per_step=262144,
        chunked_loss=False, remat_mode="save_attn_only", **_TRACK_B_COMMON,
    )


# =====================================================================
# Stage 2: Official 200-step Verification Champions + Profiler Recipes
# =====================================================================

def T_opt_A_gbs8(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T_opt_A_gbs8",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        fsdp_symm_mem_scope="all",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        fused_swiglu_override=True,
        structured_logging=False, comm_trace_buf=0, gc_freq=100, prefetch_mbs=2,
    )


def T_opt_B_g120(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T_opt_B_g120",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="default",
        tokens_per_mb_per_dp=10240, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T_probe_g120_nore(seq_len: int | None = None) -> Trainer.Config:
    """Isolation probe: T_opt_B_g120 with fsdp_reshard=never, everything else identical.

    Single-variable A/B against T_opt_B_g120, used to separate the cost of
    reshard_after_forward from the cost of the per-step allocator retries.
    """
    return _build_tuning_config(
        case_name="T_probe_g120_nore",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=10240, global_tokens_per_step=245760,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T_opt_B_peak_g128(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T_opt_B_peak_g128",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=8192, global_tokens_per_step=262144,
        chunked_loss=False, **_TRACK_B_COMMON,
    )


def T_opt_A_gbs8_prof(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T_opt_A_gbs8_prof",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        fsdp_symm_mem_scope="all",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=16384,
        reduce_dtype="bfloat16", moment_dtype="bfloat16",
        fused_swiglu_override=True,
        structured_logging=False, comm_trace_buf=0, gc_freq=100, prefetch_mbs=2,
        enable_profiler=True, prof_freq=35, prof_warmup=3, prof_active=2,
    )


def T_opt_B_m1_g64_prof(seq_len: int | None = None) -> Trainer.Config:
    return _build_tuning_config(
        case_name="T_opt_B_m1_g64_prof",
        tp=2, dp_shard=-1, enable_sp=True, fsdp_reshard="never",
        tokens_per_mb_per_dp=4096, global_tokens_per_step=131072,
        chunked_loss=False, **_TRACK_B_COMMON,
        enable_profiler=True, prof_freq=11, prof_warmup=2, prof_active=2,
    )






