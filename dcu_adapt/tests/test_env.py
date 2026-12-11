"""Stage 1 acceptance tests: base environment, HCU package integrity, device access, and TorchTitan import."""

import importlib.metadata as md
import os
import sys


def test_python_and_venv():
    assert sys.version_info >= (3, 11)
    assert sys.prefix != sys.base_prefix, f"Expected isolated venv, got sys.prefix={sys.prefix}"


def test_hcu_packages_not_overwritten():
    for pkg in ("torch", "triton", "flash_attn"):
        ver = md.version(pkg)
        assert "dtk" in ver.lower() or "rocm" in ver.lower(), (
            f"{pkg} looks overwritten by upstream PyPI build: {ver}"
        )


def test_torch_hip_and_dcu_devices():
    import torch

    expected_gpus = int(os.environ.get("EXPECTED_DCU_COUNT", "8"))
    assert torch.version.hip is not None, "Expected HIP/ROCm build of PyTorch"
    assert torch.version.cuda is None
    assert torch.cuda.is_available(), "DCU devices must be visible via torch.cuda"
    assert torch.cuda.device_count() == expected_gpus, (
        f"Expected {expected_gpus} DCU devices, got {torch.cuda.device_count()}"
    )

    a = torch.randn(64, 64, device="cuda:0", dtype=torch.bfloat16)
    b = torch.randn(64, 64, device="cuda:0", dtype=torch.bfloat16)
    c = a @ b
    torch.cuda.synchronize(0)
    assert c.shape == (64, 64)
    assert torch.isfinite(c).all()


def test_core_packages_importable():
    import flash_attn
    import grain.python as grain
    import renderers
    import spmd_types
    import torch_checkpointing
    import torch_remat
    import torchao
    import triton

    for mod in (flash_attn, grain, renderers, spmd_types, torch_remat, torch_checkpointing, torchao, triton):
        assert mod is not None


def test_torchtitan_import_and_torch_compat_patches():
    assert os.environ.get("TORCHTITAN_DISABLE_TORCH_COMPAT") != "1"
    import torchtitan
    import torchtitan_recipes

    assert torchtitan.__version__ == "0.4.0"
    assert torchtitan_recipes is not None


def test_torchtitan_device_utils_on_dcu():
    from torchtitan.tools.utils import (
        device_type,
        get_cuda_flash_attention_impl,
        has_cuda_capability,
    )

    assert device_type == "cuda"
    assert has_cuda_capability(9, 0) is False
    assert get_cuda_flash_attention_impl() is None
