"""Tests for vibewhl.core.faust_util.make_faust_processor_quiet."""

from __future__ import annotations

import concurrent.futures
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from vibewhl.core.faust_util import make_faust_processor_quiet


class _DummyEngine:
    def __init__(self, fn=None) -> None:
        self.calls: list[str] = []
        self._fn = fn

    def make_faust_processor(self, name: str) -> object:
        self.calls.append(name)
        if self._fn is not None:
            return self._fn(name)
        return f"proc:{name}"


@contextmanager
def _capture_fd2() -> Iterator[list[bytes]]:
    """Temporarily redirect fd 2 to a pipe drained by a background reader thread."""
    read_fd, write_fd = os.pipe()
    saved_fd = os.dup(2)
    chunks: list[bytes] = []

    def _reader() -> None:
        while True:
            data = os.read(read_fd, 4096)
            if not data:
                break
            chunks.append(data)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    os.dup2(write_fd, 2)
    os.close(write_fd)
    try:
        yield chunks
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        reader.join(timeout=5.0)
        os.close(read_fd)


def test_default_mode_does_not_mutate_fd2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIBEWHL_SILENCE_FAUST_STDERR", raising=False)

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("fd mutation syscall should not be called in default mode")

    engine = _DummyEngine()
    with monkeypatch.context() as scoped:
        scoped.setattr(os, "dup", _forbid)
        scoped.setattr(os, "dup2", _forbid)
        result = make_faust_processor_quiet(engine, "lead_synth")

    assert result == "proc:lead_synth"
    assert engine.calls == ["lead_synth"]


@pytest.mark.parametrize("env_value", ["", "0", "false", "true", "yes"])
def test_non_one_env_values_do_not_redirect(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
) -> None:
    monkeypatch.setenv("VIBEWHL_SILENCE_FAUST_STDERR", env_value)

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "fd mutation syscall should not be called unless env var is '1'"
        )

    engine = _DummyEngine()
    with monkeypatch.context() as scoped:
        scoped.setattr(os, "dup", _forbid)
        scoped.setattr(os, "dup2", _forbid)
        result = make_faust_processor_quiet(engine, "pad")

    assert result == "proc:pad"


def test_default_mode_propagates_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIBEWHL_SILENCE_FAUST_STDERR", raising=False)

    def _boom(_name: str) -> object:
        raise RuntimeError("faust init failed")

    engine = _DummyEngine(_boom)
    with pytest.raises(RuntimeError, match="faust init failed"):
        make_faust_processor_quiet(engine, "broken")


def test_default_mode_concurrent_stderr_zero_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Background stderr writer loses 0 lines across 100 parallel calls in default mode."""
    monkeypatch.delenv("VIBEWHL_SILENCE_FAUST_STDERR", raising=False)

    def _slow_make(name: str) -> str:
        time.sleep(0.001)
        return f"proc:{name}"

    engine = _DummyEngine(_slow_make)
    stop_writer = threading.Event()
    written_lines: list[str] = []

    with _capture_fd2() as chunks:

        def _writer() -> None:
            idx = 0
            while not stop_writer.is_set() or idx < 200:
                line = f"stderr-line-{idx}\n"
                os.write(2, line.encode())
                written_lines.append(line)
                idx += 1
                time.sleep(0.0002)

        writer = threading.Thread(target=_writer)
        writer.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futures = [
                    pool.submit(make_faust_processor_quiet, engine, f"p{i}")
                    for i in range(100)
                ]
                results = [f.result() for f in futures]
        finally:
            stop_writer.set()
            writer.join(timeout=5.0)

    captured = b"".join(chunks).decode()
    captured_lines = captured.splitlines(keepends=True)

    assert len(results) == 100
    assert len(written_lines) >= 200
    assert captured_lines == written_lines


def test_opt_in_mode_silences_fd2_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIBEWHL_SILENCE_FAUST_STDERR", "1")

    def _noisy_make(name: str) -> str:
        os.write(2, b"which: no faust in (/usr/bin)\n")
        return f"proc:{name}"

    engine = _DummyEngine(_noisy_make)

    with _capture_fd2() as chunks:
        os.write(2, b"before\n")
        result = make_faust_processor_quiet(engine, "reverb")
        os.write(2, b"after\n")

    assert result == "proc:reverb"
    assert b"".join(chunks) == b"before\nafter\n"


def test_opt_in_mode_restores_fd2_and_propagates_error_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIBEWHL_SILENCE_FAUST_STDERR", "1")

    def _noisy_boom(_name: str) -> object:
        os.write(2, b"which: no faust\n")
        raise ValueError("bad processor")

    engine = _DummyEngine(_noisy_boom)

    with _capture_fd2() as chunks:
        with pytest.raises(ValueError, match="bad processor"):
            make_faust_processor_quiet(engine, "broken")
        os.write(2, b"still-alive\n")

    assert b"".join(chunks) == b"still-alive\n"


def test_opt_in_mode_multithreaded_stress_never_mutes_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent opt-in calls serialize fd 2 redirection and never leave stderr at /dev/null."""
    monkeypatch.setenv("VIBEWHL_SILENCE_FAUST_STDERR", "1")

    active_count = 0
    max_concurrent = 0
    counter_lock = threading.Lock()

    def _contended_make(name: str) -> str:
        nonlocal active_count, max_concurrent
        with counter_lock:
            active_count += 1
            max_concurrent = max(max_concurrent, active_count)
        try:
            os.write(2, b"which: no faust\n")
            time.sleep(0.001)
            return f"proc:{name}"
        finally:
            with counter_lock:
                active_count -= 1

    engine = _DummyEngine(_contended_make)

    with _capture_fd2() as chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(make_faust_processor_quiet, engine, f"stress_{i}")
                for i in range(100)
            ]
            results = [f.result() for f in futures]
        os.write(2, b"sentinel-after-stress\n")

    assert len(results) == 100
    assert max_concurrent == 1
    assert b"".join(chunks) == b"sentinel-after-stress\n"


def test_opt_in_mode_falls_back_when_os_dup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIBEWHL_SILENCE_FAUST_STDERR", "1")

    def _fail_dup(_fd: int) -> int:
        raise OSError("bad file descriptor")

    monkeypatch.setattr(os, "dup", _fail_dup)
    engine = _DummyEngine()

    assert make_faust_processor_quiet(engine, "fallback") == "proc:fallback"
    assert engine.calls == ["fallback"]


def test_real_dawdreamer_engine_default_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dawdreamer as daw

    engine = daw.RenderEngine(48000, 512)

    monkeypatch.delenv("VIBEWHL_SILENCE_FAUST_STDERR", raising=False)
    proc_default = make_faust_processor_quiet(engine, "default_proc")
    assert proc_default is not None

    monkeypatch.setenv("VIBEWHL_SILENCE_FAUST_STDERR", "1")
    proc_opt_in = make_faust_processor_quiet(engine, "opt_in_proc")
    assert proc_opt_in is not None
