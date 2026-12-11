"""Process-local DCU/HIP compatibility patches for PyTorch 2.15.0 + DTK 26.10.

Does NOT modify any installed PyTorch files or TorchTitan upstream source code.
"""

import logging

logger = logging.getLogger(__name__)

_APPLIED = False


def apply_dcu_compat() -> list[str]:
    """Apply minimal process-local HIP compatibility fixes for TorchTitan v0.4.0 on BW1000."""
    global _APPLIED
    if _APPLIED:
        return ["varlen_attn_backward_hip_rng_state"]

    import torch

    if torch.version.hip is None:
        return []

    import torch.nn.attention.varlen as vl

    # Fix: PyTorch 2.15 torch/nn/attention/varlen.py passes CUDA-format
    # rng_state shape (2,) uint64 + unused shape (0,) to aten._flash_attention_backward,
    # whereas HCU/ROCm cutlassfa_adapter expects 0-D scalar int64 (philox_seed, philox_offset)
    # matching what aten._flash_attention_forward returns on HIP.
    @torch.library.register_kernel("torch_attn::_varlen_attn_backward", "cuda")
    def _varlen_attn_backward_hip(
        grad_out: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seq_q: torch.Tensor,
        cu_seq_k: torch.Tensor,
        max_q: int,
        max_k: int,
        is_causal: bool,
        rng_state: torch.Tensor,
        scale: float | None = None,
        window_size: list[int] | None = None,
        backend: int = vl._FLASH_ATTENTION_BACKEND,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        window_size = vl._normalize_window_size(window_size)
        if backend == vl._FLASH_ATTENTION_BACKEND:
            philox_seed = torch.zeros((), dtype=torch.int64, device=query.device)
            philox_offset = torch.zeros((), dtype=torch.int64, device=query.device)
            dq, dk, dv = torch.ops.aten._flash_attention_backward(
                grad_out,
                query,
                key,
                value,
                out,
                lse,
                cu_seq_q,
                cu_seq_k,
                max_q,
                max_k,
                0.0,
                is_causal,
                philox_seed,
                philox_offset,
                scale=scale,
                window_size_left=window_size[0],
                window_size_right=window_size[1],
            )
            return dq, dk, dv
        raise AssertionError(f"Unsupported HIP varlen attention backend: {backend}")

    _APPLIED = True
    logger.warning(
        "Applied DCU process-local HIP compatibility patch: varlen_attn_backward_hip_rng_state"
    )
    return ["varlen_attn_backward_hip_rng_state"]
