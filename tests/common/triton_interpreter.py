"""The interpreted kernel tests' preflight: one kernel with a runtime loop bound, the pattern the route-sort and fused
AdamWBF16 kernels take, run under ``TRITON_INTERPRET=1`` set before Triton is imported; and stand-ins for the libdevice
calls, which the interpreter does not run."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

INTERPRETER_MESSAGE = (
    "the CPU tier needs the image's Triton build (make test-cpu): this Triton's interpreter cannot run a kernel with a "
    "runtime loop bound, so the interpreted tests of such kernels fail"
)
_LENGTH = 10
_CHUNK = 4


@triton.jit
def _count_chunks(out_ptr, length, CHUNK: tl.constexpr):
    chunks = 0
    for _ in range(0, length, CHUNK):
        chunks += 1
    tl.store(out_ptr, chunks)


def interpreter_findings() -> list[str]:
    """Empty when the interpreter counts the ``ceil(10 / 4) = 3`` chunks of a runtime bound; else what it did."""
    out = torch.zeros(1, dtype=torch.int32)
    try:
        _count_chunks[(1,)](out, _LENGTH, CHUNK=_CHUNK)
    except Exception as exc:
        return [f"{INTERPRETER_MESSAGE} ({type(exc).__name__}: {exc})"]
    expected = -(-_LENGTH // _CHUNK)
    if out.item() != expected:
        return [f"{INTERPRETER_MESSAGE} (counted {out.item()} chunks, expected {expected})"]
    return []


@triton.jit
def _exp(x):
    return tl.exp(x)


@triton.jit
def _log(x):
    return tl.log(x)


@triton.jit
def _rsqrt(x):
    return tl.rsqrt(x)


@triton.jit
def _tanh(x):
    decay = tl.exp(-2.0 * tl.abs(x))
    magnitude = (1.0 - decay) / (1.0 + decay)
    return tl.where(x < 0, -magnitude, magnitude)


def install_libdevice_stand_ins() -> None:
    """Bind the libdevice functions the layer kernels call to ``tl.math`` forms the interpreter runs, accurate to fp32
    rounding. Call before importing a kernel module, which may bind them at import."""
    libdevice.exp, libdevice.log, libdevice.rsqrt, libdevice.tanh = _exp, _log, _rsqrt, _tanh
