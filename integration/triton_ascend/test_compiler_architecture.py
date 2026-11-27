"""Run explicitly on an Ascend device with the candidate bishengir-compile.

Set ASCENDNPU_IR_COMPILER to its absolute path and use a fresh TRITON_CACHE_DIR.
"""

import os
from pathlib import Path

import pytest
import torch
import torch_npu
import triton
import triton.language as tl


@pytest.fixture(scope="module", autouse=True)
def candidate_compiler():
    from triton.backends.ascend.utils import _get_npucompiler_path

    expected = Path(os.environ["ASCENDNPU_IR_COMPILER"]).resolve(strict=True)
    actual = Path(_get_npucompiler_path()[0]).resolve(strict=True)
    assert actual == expected, f"Triton selected {actual}, expected {expected}"
    assert torch.npu.is_available()
    torch.manual_seed(2026)


@triton.jit
def add_kernel(x, y, z, n: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < n
    total = tl.load(x + offset, mask=valid, other=0.0) + tl.load(y + offset, mask=valid, other=0.0)
    tl.store(z + offset, total, mask=valid)


@triton.jit
def row_sum_kernel(x, out, cols: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    value = tl.load(x + row * cols + col, mask=col < cols, other=0.0)
    tl.store(out + row, tl.sum(value, axis=0))


@triton.jit
def softmax_kernel(x, out, cols: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    value = tl.load(x + row * cols + col, mask=col < cols, other=-float("inf"))
    exponent = tl.exp(value - tl.max(value, axis=0))
    result = exponent / tl.sum(exponent, axis=0)
    tl.store(out + row * cols + col, result, mask=col < cols)


@triton.jit
def dot_kernel(x, y, out, n: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    col = tl.program_id(1) * block + tl.arange(0, block)
    k = tl.arange(0, block)
    acc = tl.full((block, block), 0.0, tl.float32)
    for tile in range(n // block):
        pos = k + tile * block
        a = tl.load(x + row[:, None] * n + pos[None, :])
        b = tl.load(y + pos[:, None] * n + col[None, :])
        acc += tl.dot(a, b)
    tl.store(out + row[:, None] * n + col[None, :], acc)


def test_masked_add():
    x, y = torch.randn(4099), torch.randn(4099)
    out = torch.empty_like(x, device="npu")
    add_kernel[(triton.cdiv(x.numel(), 256),)](x.npu(), y.npu(), out, x.numel(), 256)
    torch.testing.assert_close(out.cpu(), x + y)


def test_row_sum():
    x = torch.randn(53, 300)
    out = torch.empty(53, device="npu")
    row_sum_kernel[(53,)](x.npu(), out, 300, 512)
    torch.testing.assert_close(out.cpu(), x.sum(dim=1), rtol=1e-4, atol=1e-4)


def test_softmax():
    x = torch.randn(37, 200)
    out = torch.empty_like(x, device="npu")
    softmax_kernel[(37,)](x.npu(), out, 200, 256)
    torch.testing.assert_close(out.cpu(), x.softmax(dim=1), rtol=1e-4, atol=1e-5)


def test_gemm():
    x, y = torch.randn(128, 128).half(), torch.randn(128, 128).half()
    out = torch.empty((128, 128), device="npu")
    dot_kernel[(4, 4)](x.npu(), y.npu(), out, 128, 32)
    torch.testing.assert_close(out.cpu(), x.float() @ y.float(), rtol=2e-3, atol=2e-2)
