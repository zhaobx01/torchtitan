"""Zero-invasion tuning hooks for TorchTitan v0.4.0 DeepSeek-V3 on Hygon BW1000.

All hooks live strictly under ``dcu_adapt/deepseek_v3/tuning/`` and are only
activated when explicitly enabled by a tuning recipe. Upstream
``torchtitan-v0.4.0`` files remain completely untouched.
"""

from __future__ import annotations

import logging
import torch

logger = logging.getLogger(__name__)

_PREFETCH_PATCHED = False
_BLOCK_COMPILE_PATCHED = False
_DESIRED_PREFETCH_DEPTH: int = 1
_DESIRED_BLOCK_COMPILE: bool = False


def configure_tuning_hooks(
    *,
    fsdp_prefetch_depth: int = 1,
    per_block_compile: bool = False,
) -> None:
    """Register zero-invasion hooks on ``Decoder._apply_fsdp`` if requested."""
    global _DESIRED_PREFETCH_DEPTH, _DESIRED_BLOCK_COMPILE
    _DESIRED_PREFETCH_DEPTH = fsdp_prefetch_depth
    _DESIRED_BLOCK_COMPILE = per_block_compile

    if fsdp_prefetch_depth <= 1 and not per_block_compile:
        return

    from torchtitan.models.common.decoder import Decoder

    global _PREFETCH_PATCHED, _BLOCK_COMPILE_PATCHED
    if getattr(Decoder._apply_fsdp, "_dcu_tuning_wrapped", False):
        return

    orig_apply_fsdp = Decoder._apply_fsdp

    def _wrapped_apply_fsdp(self, *args, **kwargs):
        if _DESIRED_BLOCK_COMPILE:
            for layer_id, block in self.layers.items():
                self.layers[layer_id] = torch.compile(block, fullgraph=False)
            logger.info(
                "[dcu_tuning] Applied per-block torch.compile(fullgraph=False) "
                "to %d transformer blocks before FSDP2.",
                len(self.layers),
            )

        res = orig_apply_fsdp(self, *args, **kwargs)

        depth = _DESIRED_PREFETCH_DEPTH
        if depth > 1 and hasattr(self, "layers") and len(self.layers) > 1:
            blocks = list(self.layers.values())
            if self.tok_embeddings is not None:
                self.tok_embeddings.set_modules_to_forward_prefetch(blocks[:depth])
            for idx, blk in enumerate(blocks):
                nxt = blocks[idx + 1 : idx + 1 + depth]
                if len(nxt) < depth and self.norm is not None and self.lm_head is not None:
                    nxt = nxt + [self.norm, self.lm_head]
                if nxt:
                    blk.set_modules_to_forward_prefetch(nxt)

            rev_blocks = list(reversed(blocks))
            if self.norm is not None and self.lm_head is not None:
                self.lm_head.set_modules_to_backward_prefetch(rev_blocks[:depth])
            for idx, blk in enumerate(rev_blocks):
                prv = rev_blocks[idx + 1 : idx + 1 + depth]
                if len(prv) < depth and self.tok_embeddings is not None:
                    prv = prv + [self.tok_embeddings]
                if prv:
                    blk.set_modules_to_backward_prefetch(prv)
            logger.info(
                "[dcu_tuning] Configured FSDP2 explicit forward/backward prefetch depth=%d.",
                depth,
            )

        return res

    _wrapped_apply_fsdp._dcu_tuning_wrapped = True  # type: ignore[attr-defined]
    Decoder._apply_fsdp = _wrapped_apply_fsdp  # type: ignore[method-assign]
    _PREFETCH_PATCHED = True
    _BLOCK_COMPILE_PATCHED = True
