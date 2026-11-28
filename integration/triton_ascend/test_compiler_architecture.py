"""Run explicitly on an Ascend device with the candidate bishengir-compile.

Set ASCENDNPU_IR_COMPILER to the absolute path selected by Triton.
"""

import os
from pathlib import Path

import pytest
import torch
import torch_npu
import triton
import triton.language as tl


@pytest.fixture(scope="module", autouse=True)
def candidate_compiler(tmp_path_factory):
    from triton.backends.ascend.utils import _get_npucompiler_path

    expected = Path(os.environ["ASCENDNPU_IR_COMPILER"]).resolve(strict=True)
    actual = Path(_get_npucompiler_path()[0]).resolve(strict=True)
    assert actual == expected, f"Triton selected {actual}, expected {expected}"
    assert torch.npu.is_available()
    torch.manual_seed(2026)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton-cache")))
        env.setenv("TRITON_ALWAYS_COMPILE", "1")
        yield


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
def argmax_kernel(x, out, cols: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    value = tl.load(x + row * cols + col, mask=col < cols, other=-2147483648)
    tl.store(out + row, tl.argmax(value, axis=0, tie_break_left=True))


@triton.jit
def adjacent_rows_kernel(x, count, out, cols: tl.constexpr, block: tl.constexpr):
    col = tl.program_id(0) * block + tl.arange(0, block)
    valid = col < cols
    previous = tl.load(x + col, mask=valid, other=0)
    total = tl.full((block,), 0, tl.int32)
    for row in range(1, tl.load(count)):
        current = tl.load(x + row * cols + col, mask=valid, other=0)
        total += previous * current
        previous = current
    tl.store(out + col, total, mask=valid)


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


@triton.jit
def fp8_splat_kernel(x, out, dtype: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    offsets = row * block + tl.arange(0, block)
    value = tl.load(x + row)
    # Triton represents FP8 conversion on a ranked tile. All lanes still
    # depend on the same scalar load, as in the device compiler regression.
    tile = tl.broadcast_to(value, (block,))
    bits = tile.to(dtype).to(tl.uint8, bitcast=True)
    tl.store(out + offsets, bits)


@pytest.mark.parametrize(("dtype", "expected"), [
    (tl.float8e4nv, [0x3C, 0xBC, 0x40, 0xC0, 0x00, 0x38]),
    (tl.float8e5, [0x3E, 0xBE, 0x40, 0xC0, 0x00, 0x3C]),
], ids=["e4m3fn", "e5m2"])
def test_fp8_scalar_splat_bits(dtype, expected):
    target = torch.npu.get_device_name().lower()
    if not target.startswith(("ascend950", "ascend910_95", "ascend960")):
        pytest.skip(f"{target} has no register-based FP8 vector conversion")
    values = torch.tensor([1.5, -1.5, 2.0, -2.0, 0.0, 1.0625], device="npu")
    block = 64
    out = torch.full((len(expected), block), 0xC7, dtype=torch.uint8, device="npu")
    fp8_splat_kernel[(len(expected),)](values, out, dtype, block)
    reference = torch.tensor(expected, dtype=torch.uint8)[:, None].expand(-1, block)
    torch.testing.assert_close(out.cpu(), reference)


def test_masked_add():
    x, y = torch.randn(4099), torch.randn(4099)
    block = 256
    programs = triton.cdiv(x.numel(), block)
    sentinel = 12345.25
    out = torch.full((programs * block,), sentinel, dtype=x.dtype, device="npu")
    add_kernel[(programs,)](x.npu(), y.npu(), out, x.numel(), block)
    actual = out.cpu()
    torch.testing.assert_close(actual[:x.numel()], x + y)
    assert torch.all(actual[x.numel():] == sentinel)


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


def test_argmax_ties_and_negative_values():
    x = torch.tensor([[-9, -2, -2, -7, -3], [-4, -7, -3, -1, -1]], dtype=torch.int32)
    out = torch.empty(2, dtype=torch.int32, device="npu")
    argmax_kernel[(2,)](x.npu(), out, 5, 8)
    torch.testing.assert_close(out.cpu(), x.argmax(dim=1).int())


def test_argmax_all_nan_returns_an_input_index():
    n = 16
    data = torch.full((n,), float("nan"), device="npu")
    out = torch.full((1,), -1, dtype=torch.int32, device="npu")
    argmax_kernel[(1,)](data, out, n, n)
    assert 0 <= out.cpu().item() < n


def test_loop_carried_values_on_zero_and_multiple_iterations():
    rows, cols, block = 5, 137, 128
    x = ((torch.arange(rows * cols, dtype=torch.int32) * 7) % 19 - 9).reshape(rows, cols)
    data = x.npu()
    for count in (1, rows):
        out = torch.full(
            (cols,), torch.iinfo(torch.int32).min, dtype=torch.int32, device="npu"
        )
        actual_count = torch.tensor([count], dtype=torch.int32, device="npu")
        adjacent_rows_kernel[(triton.cdiv(cols, block),)](data, actual_count, out, cols, block)
        expected = (x[:count - 1] * x[1:count]).sum(dim=0, dtype=torch.int32)
        torch.testing.assert_close(out.cpu(), expected)


def test_gemm():
    x, y = torch.randn(128, 128).half(), torch.randn(128, 128).half()
    out = torch.empty((128, 128), device="npu")
    dot_kernel[(4, 4)](x.npu(), y.npu(), out, 128, 32)
    torch.testing.assert_close(out.cpu(), x.float() @ y.float(), rtol=2e-3, atol=2e-2)
