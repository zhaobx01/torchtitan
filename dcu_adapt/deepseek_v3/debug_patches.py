# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Process-local DCU/ROCm fix for the grouped-mm "unsupported layout in 2d/3d"
crash observed during Stage A (``dsv3_a_2l_256e_ep8``) on 8x BW1000 DCU.

Root cause (confirmed by an instrumented run, see
``dcu_adapt/deepseek_v3/results/A/20261212_224731/dsv3_a_2l_256e_ep8.log``,
grep ``CRASH``): ``torch._grouped_mm`` on this DCU/ROCm backend raises
``RuntimeError: unsupported layout in 2d/3d`` only when its ``input_RI`` has
*zero total rows* -- i.e. this EP rank's entire local expert shard received no
dispatched tokens for that microbatch (``input_shape: (0, 7168)``,
``zero_size_groups: 32`` out of 32). Individual experts receiving zero tokens
within an otherwise nonempty batch are completely routine -- the same run saw
hundreds of calls with 1 to 31 (out of 32) empty groups and none of them
raised. Only the fully-empty (R=0) case is broken.

This can happen because routing uses group-limited top-k (8 expert groups,
top-4 kept per token) and EP maps each rank's expert shard to one routing
group; once the router's gate weights (updated after a few training steps)
make a group unattractive to every token in a given microbatch, that EP
rank's shard can receive zero tokens entirely.

The fix below monkeypatches ``GroupedLinear._grouped_mm``
(``torchtitan/models/common/linear/linear.py``) at the class level,
process-locally, so it never touches ``torchtitan/`` source: when
``input_RI`` has zero rows, it short-circuits to the trivially correct
``(0, out_features)`` output instead of calling the broken op. The result
stays connected to every element of ``weight_EOI`` through the autograd
graph (via a zero-valued product), so this parameter's ``.grad`` is a real
zero tensor rather than ``None`` on a microbatch where the whole local
expert shard went unused -- matching what a working ``torch._grouped_mm``
would produce for R=0, and avoiding any asymmetry in FSDP2's
gradient-reduction bookkeeping across ranks.
"""

from __future__ import annotations

import atexit
import itertools
import os

import torch

_DEBUG = os.environ.get("TITAN_DEBUG_GROUPED_MM") == "1"
# Escape hatch for A/B runs: set to 1 to restore the stock (crashing) behaviour.
_DISABLED = os.environ.get("TITAN_DISABLE_GROUPED_MM_EMPTY_FIX") == "1"
# Set to 1 to print on every single R=0 short-circuit (verbose; may affect timing).
_VERBOSE = os.environ.get("TITAN_VERBOSE_GROUPED_MM_FIX") == "1"
_call_counter = itertools.count()
_empty_short_circuit_count = 0
_summary_registered = False


def _print_empty_summary() -> None:
    print(
        f"[dcu_compat] grouped_mm summary: rank={_rank()} "
        f"empty_short_circuits={_empty_short_circuit_count}",
        flush=True,
    )


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return -1


def _describe(input_RI: torch.Tensor, weight_EOI: torch.Tensor, offsets_E: torch.Tensor) -> dict:
    """Full tensor diagnostics, used only for unexpected (non-empty-input)
    failures when ``TITAN_DEBUG_GROUPED_MM=1``. Not on the normal call path.
    """
    offs = offsets_E.detach().to("cpu", dtype=torch.int64).tolist()
    sizes = []
    prev = 0
    for end in offs:
        sizes.append(end - prev)
        prev = end
    weight_t = weight_EOI.detach().to(torch.bfloat16).transpose(-2, -1)
    return {
        "input_shape": tuple(input_RI.shape),
        "input_dtype": str(input_RI.dtype),
        "input_stride": tuple(input_RI.stride()),
        "input_contiguous": input_RI.is_contiguous(),
        "weight_shape": tuple(weight_EOI.shape),
        "weight_t_shape": tuple(weight_t.shape),
        "weight_t_stride": tuple(weight_t.stride()),
        "weight_t_contiguous": weight_t.is_contiguous(),
        "offsets": offs,
        "group_sizes": sizes,
        "num_groups": len(sizes),
        "min_group_size": min(sizes) if sizes else None,
        "max_group_size": max(sizes) if sizes else None,
        "zero_size_groups": sum(1 for s in sizes if s == 0),
    }


def _grouped_mm_with_empty_guard(
    self,
    *,
    input_RI: torch.Tensor,
    weight_EOI: torch.Tensor,
    offsets_E: torch.Tensor,
) -> torch.Tensor:
    global _empty_short_circuit_count
    if input_RI.shape[0] == 0:
        _empty_short_circuit_count += 1
        if _VERBOSE or _empty_short_circuit_count == 1:
            print(
                f"[dcu_compat] grouped_mm: rank={_rank()} short-circuited an "
                f"empty (0-row) expert-group input (num_groups={weight_EOI.shape[0]}, "
                f"count={_empty_short_circuit_count})",
                flush=True,
            )
        out_features = weight_EOI.shape[-2]
        # Keep the (0, out_features) result connected to BOTH operands, exactly
        # like the real op does. Connecting only the weight is not enough: with
        # no autograd path back to input_RI, the token dispatcher's combine
        # node never runs its backward, so its all_to_all is never enqueued and
        # the collective sequence diverges from the non-empty ranks -- the whole
        # job then deadlocks in NCCL instead of training.
        zero_col = input_RI.to(torch.bfloat16).sum(dim=-1, keepdim=True)
        weight_touch_O = weight_EOI.to(torch.bfloat16).sum(dim=(0, 2))
        return zero_col * weight_touch_O

    if _DEBUG:
        call_idx = next(_call_counter)
        try:
            return torch._grouped_mm(
                input_RI,
                weight_EOI.bfloat16().transpose(-2, -1),
                offs=offsets_E,
            )
        except Exception as error:
            info = _describe(input_RI, weight_EOI, offsets_E)
            print(
                f"[grouped_mm_debug] rank={_rank()} call={call_idx} CRASH "
                f"{info} error={error!r}",
                flush=True,
            )
            raise

    return torch._grouped_mm(
        input_RI,
        weight_EOI.bfloat16().transpose(-2, -1),
        offs=offsets_E,
    )


_FIX_APPLIED = False


def patch_grouped_mm_empty_input_fix() -> None:
    """Install the empty-input short-circuit on ``GroupedLinear._grouped_mm``.

    Idempotent. Unconditional fix (not gated by any debug flag) -- any MoE
    model on this DCU stack using the stock all-to-all EP dispatcher can hit
    the same zero-dispatched-tokens edge case.
    """
    global _FIX_APPLIED, _summary_registered
    if _FIX_APPLIED:
        return
    if _DISABLED:
        print(
            "[dcu_compat] grouped_mm: empty-input fix DISABLED via "
            "TITAN_DISABLE_GROUPED_MM_EMPTY_FIX=1 (stock crashing behaviour)",
            flush=True,
        )
        _FIX_APPLIED = True
        return
    from torchtitan.models.common.linear.linear import GroupedLinear

    GroupedLinear._grouped_mm = _grouped_mm_with_empty_guard
    if not _summary_registered:
        atexit.register(_print_empty_summary)
        _summary_registered = True
    _FIX_APPLIED = True
    print(
        "[dcu_compat] grouped_mm: empty-input (R=0) short-circuit installed "
        "on GroupedLinear._grouped_mm",
        flush=True,
    )
