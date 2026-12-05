"""A fatal CUDA failure must abort the index run, not become a
per-file error.

The 2026-11-28 prod rebuild hit "CUDA error: unspecified launch
failure" / "Sticky error detected" - the fingerprint of a VRAM
exhaustion that landed inside a kernel launch instead of an
allocation. The text does NOT contain "out of memory", so the OOM
guard did not match it, the generic per-file handler swallowed it,
and the run indexed 181,456 photos and then failed the next 165,083
over 14 hours while still reporting as alive.

A sticky CUDA error poisons the context: every later batch fails
identically. Continuing produces a corpus with holes in it and calls
it success. The run must stop.
"""
from __future__ import annotations

import pytest

from indexer.local_sync import (
    _describe_oom,
    _is_cuda_oom,
    _is_fatal_cuda,
    _is_vram_exhaustion,
)


class _AcceleratorError(Exception):
    """Stand-in for torch.cuda.AcceleratorError."""


def test_sticky_launch_failure_is_fatal() -> None:
    """The exact text prod produced must be recognised as fatal."""
    exc = RuntimeError(
        "CUDA error: unspecified launch failure\n"
        "CUDA kernel errors might be asynchronously reported at some "
        "other API call, so the stacktrace below might be incorrect.\n"
        "Sticky error detected"
    )
    assert _is_fatal_cuda(exc) is True


def test_sticky_launch_failure_is_not_a_plain_oom() -> None:
    """It is NOT the clean OOM signature — that is the whole point.

    The old guard matched "out of memory" + cuda/gpu. A sticky
    launch failure carries neither, which is why it slipped through.
    """
    exc = RuntimeError("CUDA error: unspecified launch failure")
    assert _is_cuda_oom(exc) is False
    assert _is_fatal_cuda(exc) is True


def test_accelerator_error_type_is_fatal() -> None:
    """torch raises AcceleratorError for a sticky context failure."""
    assert _is_fatal_cuda(_AcceleratorError("CUDA error: launch failed")) is True


def test_plain_oom_is_still_fatal() -> None:
    """The original case must keep working."""
    assert _is_fatal_cuda(RuntimeError("CUDA out of memory")) is True
    assert _is_fatal_cuda(RuntimeError("CUDA out of memory. Tried to allocate")) is True


def test_ordinary_errors_are_not_fatal() -> None:
    """A corrupt JPEG is still a per-file error, not a run-level one."""
    assert _is_fatal_cuda(ValueError("cannot identify image file")) is False
    assert _is_fatal_cuda(OSError("no such file")) is False
    assert _is_fatal_cuda(MemoryError("host RAM exhausted")) is False


@pytest.mark.parametrize(
    "text",
    [
        "CUDA error: unspecified launch failure",
        "CUDA error: launch failed",
        "Sticky error detected",
        "CUDA error: cudaErrorLaunchFailure",
        "cudaErrorLaunchFailure",
    ],
)
def test_fatal_markers_are_recognised(text: str) -> None:
    assert _is_fatal_cuda(RuntimeError(text)) is True


def test_a_sticky_launch_failure_is_not_a_vram_exhaustion() -> None:
    """The two failures need OPPOSITE responses.

    A VRAM exhaustion is fixed by a smaller batch. A sticky launch
    failure is not: the card's driver has stopped answering and no
    batch size will help.
    """
    exc = RuntimeError("CUDA error: unspecified launch failure")
    assert _is_vram_exhaustion(exc) is False


def test_a_real_oom_is_a_vram_exhaustion() -> None:
    exc = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    assert _is_vram_exhaustion(exc) is True


def test_the_sticky_failure_message_does_not_say_lower_the_batch() -> None:
    """The message that sent the operator down the wrong path.

    On 2026-12-05 the sticky launch failure was described as "the
    batch does not fit in VRAM - lower INDEXER_BATCH_SIZE". The batch
    was 4 with 4.2 GB of headroom. The operator lowered the batch and
    the card fell off again.
    """
    exc = RuntimeError(
        "AcceleratorError: CUDA error: unspecified launch failure\n"
        "Sticky error detected"
    )
    desc = _describe_oom(exc)
    assert "lower INDEXER_BATCH_SIZE" not in desc
    assert "power cycle" in desc


def test_a_real_oom_still_says_lower_the_batch() -> None:
    exc = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    desc = _describe_oom(exc)
    assert "lower INDEXER_BATCH_SIZE" in desc
