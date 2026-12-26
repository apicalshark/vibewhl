"""Unified parallel, thread-safe, memory-bounded rendering engine for vibewhl.

Shared by :class:`vibewhl.assembly.Session` wave execution and standalone
multi-stem composition scripts. Enforces:

- Safe max-CPU-core parallelism (``os.cpu_count()`` / ``VIBEWHL_RENDER_WORKERS``)
  without BLAS/OpenMP/Numba thread oversubscription.
- Strict DawDreamer/Faust main-thread serialization and ADR 0005 preloading.
- True multi-core ``spawn`` process-pool parallelism for GIL-bound pure-Python
  ``SoundFont`` (``py-meltysynth``) renders when 2+ SF2 jobs are scheduled.
- Deterministic output ordering matching input task order.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import multiprocessing
import os
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError

if TYPE_CHECKING:
    from vibewhl.core.timeline import NoteEvent

_DEFAULT_MAX_WORKERS_CAP = 8
_DEFAULT_GC_RECLAIM_THRESHOLD_BYTES = 128 * 1024 * 1024  # 128 MiB
_LIBC: Any | None = None
_LIBC_PROBED: bool = False


def resolve_gc_reclaim_threshold_bytes(threshold_bytes: int | None = None) -> int:
    """Return accumulated reclaimed buffer bytes threshold before calling ``release_process_memory()``."""
    if threshold_bytes is not None:
        return max(0, int(threshold_bytes))
    env_val = os.environ.get("VIBEWHL_GC_RECLAIM_THRESHOLD_MB", "").strip()
    if env_val:
        try:
            mb = float(env_val)
            if mb >= 0.0:
                return int(mb * 1024 * 1024)
        except ValueError:
            pass
    return _DEFAULT_GC_RECLAIM_THRESHOLD_BYTES


def estimate_reclaimed_buffer_bytes(container: Any) -> int:
    """Sum ``data.nbytes`` for temporary ``AudioBuffer`` objects held in a wave result mapping."""
    total_bytes = 0
    seen_ids: set[int] = set()
    stack: list[Any] = [container]
    while stack:
        obj = stack.pop()
        if isinstance(obj, AudioBuffer):
            oid = id(obj.data)
            if oid not in seen_ids:
                seen_ids.add(oid)
                total_bytes += int(obj.data.nbytes)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
    return total_bytes


def release_process_memory() -> None:
    """Reclaim Python cycles and return freed glibc malloc arena pages to the OS on Linux."""
    global _LIBC, _LIBC_PROBED
    gc.collect()
    if sys.platform.startswith("linux"):
        if not _LIBC_PROBED:
            _LIBC_PROBED = True
            with contextlib.suppress(OSError):
                _LIBC = ctypes.CDLL("libc.so.6")
        if _LIBC is not None:
            with contextlib.suppress(AttributeError, OSError):
                _LIBC.malloc_trim(0)


_FAUST_MODULES = frozenset(
    {
        "vibewhl.instruments.faust_synths",
        "vibewhl.instruments.faust_sfx",
        "vibewhl.instruments.parameterized_synths",
        "vibewhl.instruments.electric_piano",
        "vibewhl.instruments.physical_synth",
    }
)


def resolve_render_workers(max_workers: int | None = None) -> int:
    """Resolve safe parallel render worker count from arg, env, and CPU count."""
    if max_workers is not None:
        return max(1, int(max_workers))
    env_val = os.environ.get("VIBEWHL_RENDER_WORKERS", "").strip()
    if env_val:
        try:
            parsed = int(env_val)
            if parsed >= 1:
                return parsed
        except ValueError:
            pass
    cpu = os.cpu_count() or 1
    return max(1, min(cpu, _DEFAULT_MAX_WORKERS_CAP))


def ensure_dawdreamer_preloaded() -> None:
    """Preload dawdreamer on the main thread before spawning worker threads (ADR 0005)."""
    if (
        "dawdreamer" not in sys.modules
        and threading.current_thread() is threading.main_thread()
    ):
        with contextlib.suppress(ImportError):
            importlib.import_module("dawdreamer")


def object_requires_main_thread(obj: Any, _seen: set[int] | None = None) -> bool:
    """Return True if an instrument or processor invokes DawDreamer/Faust."""
    from vibewhl.core.faust_util import object_uses_dawdreamer

    return object_uses_dawdreamer(obj, _seen)


def is_meltysynth_soundfont(obj: Any) -> bool:
    """Return True if *obj* is a pure-Python ``SoundFont`` using ``meltysynth``."""
    return (
        obj is not None
        and type(obj).__name__ == "SoundFont"
        and type(obj).__module__ == "vibewhl.instruments.soundfont"
        and getattr(obj, "backend", None) == "meltysynth"
    )


@contextlib.contextmanager
def single_threaded_blas_guard() -> Iterator[None]:
    """Limit BLAS/OpenMP threadpools to 1 thread per worker to prevent oversubscription."""
    try:
        import threadpoolctl  # type: ignore[import-not-found,import-untyped]

        with threadpoolctl.threadpool_limits(limits=1):
            yield
    except (ImportError, OSError, RuntimeError):
        yield


def _spawn_worker_initializer() -> None:
    """Initialize a ``spawn`` worker with single-threaded BLAS/OpenMP settings."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


@dataclass(frozen=True)
class RenderTask:
    """Declarative render job for :func:`render_tasks_parallel`.

    Provide either ``fn`` (a zero-arg callable returning an :class:`AudioBuffer`),
    or ``instrument`` + ``notes`` (optionally with ``render_kwargs`` and
    ``postprocess``) to enable automatic main-thread Faust detection and
    multi-process ``SoundFont`` dispatch.
    """

    name: str
    fn: Callable[[], AudioBuffer] | None = None
    instrument: Any | None = None
    notes: Sequence[NoteEvent] | None = None
    render_kwargs: Mapping[str, Any] | None = None
    postprocess: Callable[[AudioBuffer], AudioBuffer] | None = None
    requires_main_thread: bool | None = None

    def resolve_requires_main_thread(self) -> bool:
        if self.requires_main_thread is not None:
            return bool(self.requires_main_thread)
        return object_requires_main_thread(self.instrument)

    def can_use_sf2_process_pool(self) -> bool:
        return (
            self.fn is None
            and self.notes is not None
            and is_meltysynth_soundfont(self.instrument)
            and not self.resolve_requires_main_thread()
        )

    def run_direct(self) -> AudioBuffer:
        if self.fn is not None:
            buf = self.fn()
        elif self.instrument is not None and self.notes is not None:
            kwargs = dict(self.render_kwargs or {})
            buf = self.instrument.render(self.notes, **kwargs)
        else:
            raise ParameterValidationError(
                f"RenderTask '{self.name}' requires either 'fn' or ('instrument' and 'notes')."
            )
        if self.postprocess is not None:
            buf = self.postprocess(buf)
        return buf


def render_tasks_parallel(
    tasks: Sequence[RenderTask],
    *,
    max_workers: int | None = None,
    on_complete: Callable[[str, AudioBuffer], None] | None = None,
) -> dict[str, AudioBuffer]:
    """Execute independent render tasks using the unified parallel engine.

    - DawDreamer/Faust tasks run deterministically on the main thread.
    - 2+ pure-Python ``SoundFont`` (``py-meltysynth``) tasks run across a
      ``spawn`` :class:`ProcessPoolExecutor` to bypass the Python GIL.
    - SFZ, DrumKit, Sampler, and NumPy/SciPy/Pedalboard tasks run in a bounded
      :class:`ThreadPoolExecutor` under a BLAS/OpenMP single-thread guard.
    - Returns results ordered identically to ``tasks``. If ``on_complete`` is
      provided, it is invoked on the caller thread in task order as results
      become available.
    """
    if not tasks:
        return {}

    workers = resolve_render_workers(max_workers)
    sf2_tasks: list[RenderTask] = []
    thread_tasks: list[RenderTask] = []
    main_tasks: list[RenderTask] = []

    for task in tasks:
        if task.resolve_requires_main_thread():
            main_tasks.append(task)
        elif task.can_use_sf2_process_pool():
            sf2_tasks.append(task)
        else:
            thread_tasks.append(task)

    # Only pay spawn ProcessPool overhead when 2+ pure-Python SF2 tasks can overlap.
    if len(sf2_tasks) < 2 or workers <= 1:
        thread_tasks.extend(sf2_tasks)
        sf2_tasks = []

    raw_results: dict[str, AudioBuffer] = {}

    can_overlap_threads = (
        bool(thread_tasks)
        and workers > 1
        and (len(thread_tasks) > 1 or bool(main_tasks))
    )
    if sf2_tasks or can_overlap_threads:
        ensure_dawdreamer_preloaded()

    # 1. Dispatch GIL-bound MeltySynth SF2 tasks to spawn ProcessPoolExecutor.
    sf2_futures: list[tuple[RenderTask, Any]] = []
    proc_pool: ProcessPoolExecutor | None = None
    if sf2_tasks:
        from vibewhl.instruments.soundfont import _render_soundfont_process_worker

        ctx = multiprocessing.get_context("spawn")
        proc_workers = min(workers, len(sf2_tasks))
        proc_pool = ProcessPoolExecutor(
            max_workers=proc_workers,
            mp_context=ctx,
            initializer=_spawn_worker_initializer,
        )
        for task in sf2_tasks:
            inst = task.instrument
            assert inst is not None
            sf2_futures.append(
                (
                    task,
                    proc_pool.submit(
                        _render_soundfont_process_worker,
                        str(inst.sf2_path),
                        dict(inst.programs) if inst.programs else None,
                        dict(inst.banks) if inst.banks else None,
                        float(inst.gain),
                        list(task.notes or ()),
                        dict(task.render_kwargs or {}),
                    ),
                )
            )

    # 2. Run thread-safe tasks concurrently WITH main-thread Faust tasks and SF2 processes.
    try:
        if can_overlap_threads:
            worker_cap = max(1, workers - 1) if main_tasks else workers
            t_workers = min(worker_cap, len(thread_tasks))
            with (
                single_threaded_blas_guard(),
                ThreadPoolExecutor(max_workers=t_workers) as tpool,
            ):
                tfuts = [(t, tpool.submit(t.run_direct)) for t in thread_tasks]
                try:
                    for t in main_tasks:
                        raw_results[t.name] = t.run_direct()
                except BaseException:
                    for _, fut in tfuts:
                        fut.cancel()
                    raise
                for t, fut in tfuts:
                    raw_results[t.name] = fut.result()
        else:
            for t in thread_tasks:
                raw_results[t.name] = t.run_direct()
            for t in main_tasks:
                raw_results[t.name] = t.run_direct()

        if len(main_tasks) >= 4:
            from vibewhl.core.faust_util import clear_faust_engine_pool

            clear_faust_engine_pool()

        # 3. Collect SF2 process-pool results and apply any postprocess hooks.
        for task, fut in sf2_futures:
            arr = fut.result()
            buf = AudioBuffer._from_trusted(arr)
            if task.postprocess is not None:
                buf = task.postprocess(buf)
            raw_results[task.name] = buf
    finally:
        if proc_pool is not None:
            proc_pool.shutdown(wait=True)

    ordered: dict[str, AudioBuffer] = {}
    for task in tasks:
        buf = raw_results.pop(task.name)
        if on_complete is not None:
            on_complete(task.name, buf)
        ordered[task.name] = buf
    if len(tasks) >= 2:
        release_process_memory()
    return ordered


def chunk_render_waves(
    render_waves: Sequence[Sequence[tuple[str, str]]],
    max_workers: int,
) -> list[list[tuple[str, str]]]:
    """Split large topological waves into bounded sub-waves of size ``max_workers``.

    Nodes within a topological wave are independent, so sub-wave chunking preserves
    full ``max_workers`` parallelism and deterministic commit order while bounding
    peak per-wave intermediate buffer RAM.
    """
    step = max(1, int(max_workers))
    out: list[list[tuple[str, str]]] = []
    for wave in render_waves:
        w = list(wave)
        for i in range(0, len(w), step):
            out.append(w[i : i + step])
    return out


def compute_mix_graph_retention_sets(
    session: Any,
    mod_entries: Sequence[tuple[str | None, str | None, Any]],
    out_cache: dict[str, Any] | None,
) -> tuple[bool, set[str], set[str]]:
    """Determine which tracks require ``source_cache`` or ``rendered_post_fx`` retention.

    Returns ``(retain_all, needed_source_tracks, needed_post_fx_tracks)``.
    When ``out_cache`` is ``None`` and no modulation or sidechain route reads a
    track's pre-FX/post-FX buffer, skipping retention saves 2x full-song RAM per track.
    """
    if out_cache is not None:
        return True, set(), set()

    needed_source: set[str] = set()
    needed_post_fx: set[str] = set()
    parse_trigger = getattr(session, "_parse_trigger_spec", None)
    modulators = getattr(session, "modulators", None)

    def _record_trigger(
        trig: str,
        trig_tap: str | None,
        *,
        default_track_tap: str,
    ) -> None:
        kind: str | None = None
        val: Any = None
        if callable(parse_trigger):
            kind, val = parse_trigger(
                trig,
                trigger_tap=trig_tap,
                default_track_tap=default_track_tap,
            )
        else:
            raw = trig.strip()
            if ":" in raw:
                pfx, rest = raw.split(":", 1)
                pfx_l = pfx.lower().strip()
                val = rest.strip()
                if pfx_l in ("pre_fx", "post_fx", "bus"):
                    kind = pfx_l
                elif pfx_l == "aux":
                    kind = "bus"
                elif pfx_l == "track":
                    kind = (
                        trig_tap
                        if trig_tap in ("pre_fx", "post_fx")
                        else default_track_tap
                    )
                else:
                    kind = default_track_tap
            else:
                kind = (
                    trig_tap if trig_tap in ("pre_fx", "post_fx") else default_track_tap
                )
                val = raw

        tname = str(val) if val is not None else ""
        if kind == "pre_fx" and tname in session.tracks:
            needed_source.add(tname)
        elif kind == "post_fx" and tname in session.tracks:
            needed_post_fx.add(tname)
        elif trig in session.tracks:
            if trig_tap == "post_fx" or (
                trig_tap is None and default_track_tap == "post_fx"
            ):
                needed_post_fx.add(trig)
            else:
                needed_source.add(trig)

    for _, _, route in mod_entries:
        if not getattr(route, "enabled", True):
            continue
        raw_src = getattr(route, "source", None)
        if raw_src is None:
            continue
        src = (
            modulators.get(raw_src, raw_src)
            if isinstance(raw_src, str) and isinstance(modulators, Mapping)
            else raw_src
        )
        trig = getattr(route, "trigger", None)
        trig_tap = getattr(route, "trigger_tap", None)
        if isinstance(trig, str):
            _record_trigger(trig, trig_tap, default_track_tap="pre_fx")

        # Keep legacy source_track / track support on modulator objects.
        track_name = getattr(src, "source_track", None) or getattr(src, "track", None)
        if isinstance(track_name, str) and track_name in session.tracks:
            needed_source.add(track_name)
            needed_post_fx.add(track_name)
        elif trig is None and getattr(src, "kind", None) in (
            "envelope_follower",
            "audio",
            "sidechain",
        ):
            # Conservative fallback if an audio-reactive modulator doesn't expose trigger/source_track.
            return True, set(), set()

    for sc in getattr(session, "sidechains", ()):
        trig = getattr(sc, "trigger", None)
        if isinstance(trig, str):
            base = trig.split(":", 1)[1] if ":" in trig else trig
            if base in session.tracks:
                needed_source.add(base)
                needed_post_fx.add(base)

    return False, needed_source, needed_post_fx
