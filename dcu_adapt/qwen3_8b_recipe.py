"""Zero-invasion Qwen3-8B TorchTitan v0.4.0 training recipe for 8x Hygon BW1000 DCU.

Usage (inside container, from torchtitan-v0.4.0):
  TORCHTITAN_DCU_COMPAT=1 PYTHONPATH=.. \
  MODULE=dcu_adapt.qwen3_8b_recipe CONFIG=qwen3_8b_dcu_no_ac \
  NGPU=8 ./run_train.sh
"""

import grain
import os
from pathlib import Path

from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import DATASETS, TextProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity


def _build_qwen3_8b_dcu(
    *,
    seq_len: int = 2048,
    tokens_per_microbatch: int = 2048,
    steps: int = 30,
    use_ac: bool = False,
    log_freq: int = 1,
    chunked_loss: bool = True,
    enable_local_compile: bool = True,
    dump_subdir: str = "qwen3_8b_smoke",
    local_jsonl_path: str | None = None,
) -> Trainer.Config:
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
    )
    model_config = build_model_config(
        "8B",
        seq_len=seq_len,
        attn_backend="varlen",
        parallelism=parallelism,
    )
    if not enable_local_compile:
        model_config.local_compile_regions = []
    ce_cfg = CrossEntropyLoss.Config(
        global_vocab_size=decoder_vocab_size(model_config),
    )
    loss_cfg = ChunkedLossWrapper.Config(loss_fn=ce_cfg) if chunked_loss else ce_cfg
    dataset_cfg = (
        SingleDatasetConfig(
            source=HuggingFaceRandomAccessSource.Config(
                path="json",
                split="train",
                load_dataset_kwargs={"data_files": local_jsonl_path},
            ),
            processor=TextProcessor.Config(),
            post_filters=(lambda sample: sample is not None,),
        )
        if local_jsonl_path is not None
        else DATASETS["c4_test"]
    )
    return Trainer.Config(
        loss=loss_cfg,
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=log_freq),
        model=model_config,
        dataloader=GrainDataLoader.Config(
            max_num_documents=c4_document_capacity(tokens_per_microbatch),
            dataset=ConcatThenSplitPackingConfig(dataset=dataset_cfg),
            shuffle=False,
            read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=2),
            num_prefetch_microbatches=0,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=5,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
            max_context_length=seq_len,
            steps=steps,
            disable_cuda_graphs=True,
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=FullActivationRematConfig() if use_ac else None,
        dump_folder=str(Path(__file__).resolve().parent / "results" / dump_subdir),
    )


def qwen3_8b_dcu_no_ac(seq_len: int | None = None) -> Trainer.Config:
    """Aligned with v0.2.0 bw45 baseline: seq_len=2048, 2048 tok/rank, FSDP2 BF16/FP32, no AC."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(seq_len=sl, tokens_per_microbatch=sl, steps=30, use_ac=False)


def qwen3_8b_dcu_ac(seq_len: int | None = None) -> Trainer.Config:
    """Qwen3-8B with Full Activation Remat (supports larger microbatch/context)."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(seq_len=sl, tokens_per_microbatch=2 * sl, steps=30, use_ac=True)


def qwen3_8b_ab_log10(seq_len: int | None = None) -> Trainer.Config:
    """A: log_freq=10, ChunkedLoss(8), local_compile=ON."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=30, use_ac=False,
        log_freq=10, chunked_loss=True, enable_local_compile=True,
        dump_subdir="qwen3_8b_ab/A_log10",
    )


def qwen3_8b_ab_full_ce(seq_len: int | None = None) -> Trainer.Config:
    """B: log_freq=10, full CrossEntropyLoss, local_compile=ON."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=30, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=True,
        dump_subdir="qwen3_8b_ab/B_full_ce",
    )


def qwen3_8b_ab_eager(seq_len: int | None = None) -> Trainer.Config:
    """C: log_freq=10, full CrossEntropyLoss, local_compile=OFF (strictest v0.2.0 alignment)."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=30, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=False,
        dump_subdir="qwen3_8b_ab/C_eager",
    )


def qwen3_8b_200steps_full_ce(seq_len: int | None = None) -> Trainer.Config:
    """200-step aligned sampling run (steps 30-200 median/mean), optimal B config."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=200, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=True,
        dump_subdir="qwen3_8b_200steps",
    )


def qwen3_8b_200steps_eager(seq_len: int | None = None) -> Trainer.Config:
    """200-step aligned sampling run (steps 30-200 median/mean), pure eager (local_compile=OFF)."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=200, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=False,
        dump_subdir="qwen3_8b_200steps_eager",
    )


_FIXED_2048_JSONL = os.environ.get("TITAN_FIXED_2048_JSONL", str(Path(__file__).resolve().parent / "results/fixed_2048/fixed_2048.jsonl"))


def qwen3_8b_same_img_eager(seq_len: int | None = None) -> Trainer.Config:
    """Group 2: same-image v0.4.0 pure eager (local_compile=OFF) on fixed 2048 single-doc JSONL."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=200, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=False,
        dump_subdir="same_image_ab/v040_eager_out",
        local_jsonl_path=_FIXED_2048_JSONL,
    )


def qwen3_8b_same_img_compile(seq_len: int | None = None) -> Trainer.Config:
    """Group 3: same-image v0.4.0 local_compile=ON on fixed 2048 single-doc JSONL."""
    sl = seq_len or 2048
    return _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=200, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=True,
        dump_subdir="same_image_ab/v040_compile_out",
        local_jsonl_path=_FIXED_2048_JSONL,
    )


def qwen3_8b_same_img_eager_prof(seq_len: int | None = None) -> Trainer.Config:
    """Group 2 Profiler (36 steps, active steps 34-35) for kernel/comm attribution vs v0.2.0."""
    from torchtitan.observability.profiler import Profiler

    sl = seq_len or 2048
    cfg = _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=36, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=False,
        dump_subdir="same_image_ab/prof_g2_v040_eager",
        local_jsonl_path=_FIXED_2048_JSONL,
    )
    cfg.profiler = Profiler.Config(
        enable_profiling=True,
        profile_freq=35,
        profiler_warmup=3,
        profiler_active=2,
    )
    return cfg


def qwen3_8b_same_img_compile_prof(seq_len: int | None = None) -> Trainer.Config:
    """Group 3 Profiler (36 steps, active steps 34-35, local_compile=ON) for fusion verification."""
    from torchtitan.observability.profiler import Profiler

    sl = seq_len or 2048
    cfg = _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=36, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=True,
        dump_subdir="same_image_ab/prof_g3_v040_compile",
        local_jsonl_path=_FIXED_2048_JSONL,
    )
    cfg.profiler = Profiler.Config(
        enable_profiling=True,
        profile_freq=35,
        profiler_warmup=3,
        profiler_active=2,
    )
    return cfg


def qwen3_8b_same_img_full_compile(seq_len: int | None = None) -> Trainer.Config:
    """Group 5: v0.4.0 per-TransformerBlock full torch.compile + loss compile (200 steps, matching v0.2.0 compile=ON)."""
    from dataclasses import dataclass, field
    import torch
    from torchtitan.distributed.activation_remat import ActivationRematConfig

    @dataclass(kw_only=True, slots=True)
    class _PerBlockCompileHook(ActivationRematConfig):
        save_regions: list[str] = field(default_factory=list)

        def apply(self, model) -> None:
            for layer_id, block in model.layers.named_children():
                compiled = torch.compile(block, backend="inductor", fullgraph=False)
                model.layers.register_module(layer_id, compiled)

    sl = seq_len or 2048
    cfg = _build_qwen3_8b_dcu(
        seq_len=sl, tokens_per_microbatch=sl, steps=200, use_ac=False,
        log_freq=10, chunked_loss=False, enable_local_compile=False,
        dump_subdir="same_image_ab/v040_full_compile_out",
        local_jsonl_path=_FIXED_2048_JSONL,
    )
    cfg.model.local_compile_regions = ["loss"]
    cfg.activation_remat = _PerBlockCompileHook()
    return cfg
