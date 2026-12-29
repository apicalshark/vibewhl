"""Utilities and bounded LRU engine pool for DawDreamer Faust processors."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import platform
import sys
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.errors import DSPExecutionError

DEFAULT_POOL_MAX_SIZE: int = 24
_POOL_MAX_SIZE_ENV = "VIBEWHL_FAUST_POOL_MAX_SIZE"


def _resolve_default_pool_max_size() -> int:
    raw = os.environ.get(_POOL_MAX_SIZE_ENV, "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return DEFAULT_POOL_MAX_SIZE


@functools.lru_cache(maxsize=256)
def _hash_dsp_code(dsp_code: str) -> str:
    """Bounded cache for SHA-256 hashing of Faust DSP source strings."""
    return hashlib.sha256(dsp_code.encode("utf-8")).hexdigest()


_EMPTY_STEREO: np.ndarray = np.zeros((2, 1), dtype=np.float32)
_SILENCE_FAUST_STDERR_ENV = "VIBEWHL_SILENCE_FAUST_STDERR"
_STDERR_REDIRECT_LOCK = threading.RLock()
_WAVE_EXECUTION_LOCK = threading.Lock()
_WAVE_EXECUTION_DEPTH: int = 0

_FAUST_OBJECT_MODULES: frozenset[str] = frozenset(
    {
        "vibewhl.instruments.faust_synths",
        "vibewhl.instruments.faust_sfx",
        "vibewhl.instruments.parameterized_synths",
        "vibewhl.instruments.electric_piano",
        "vibewhl.instruments.physical_synth",
        "vibewhl.fx.reverb",
        "vibewhl.fx.studio_reverb",
    }
)


def is_wave_execution_active() -> bool:
    """Return True while parallel wave execution is dispatching worker threads."""
    return _WAVE_EXECUTION_DEPTH > 0


@contextmanager
def wave_execution_guard() -> Iterator[None]:
    """Mark parallel wave execution active so worker-thread Faust acquires fail fast."""
    global _WAVE_EXECUTION_DEPTH
    with _WAVE_EXECUTION_LOCK:
        _WAVE_EXECUTION_DEPTH += 1
    try:
        yield
    finally:
        with _WAVE_EXECUTION_LOCK:
            _WAVE_EXECUTION_DEPTH = max(0, _WAVE_EXECUTION_DEPTH - 1)


def object_uses_dawdreamer(obj: Any, _seen: set[int] | None = None) -> bool:
    """Recursively return True if *obj* (instrument, FX, or container) may invoke DawDreamer/Faust."""
    if obj is None:
        return False
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return False
    _seen.add(oid)

    hook = getattr(obj, "uses_dawdreamer", None)
    if callable(hook):
        try:
            return bool(hook(_seen))
        except TypeError:
            return bool(hook())

    explicit = getattr(obj, "_uses_dawdreamer", None)
    if explicit is not None:
        return bool(explicit)

    if getattr(obj, "_worker_safe", False):
        return False

    if any(cls.__module__ in _FAUST_OBJECT_MODULES for cls in type(obj).__mro__):
        return True
    obj_mod = getattr(obj, "__module__", "")
    if obj_mod in _FAUST_OBJECT_MODULES:
        return True

    for attr in (
        "instrument",
        "_synth",
        "_inner",
        "fx",
        "generator",
        "post_fx",
        "mid_chain",
        "side_chain",
        "fn",
    ):
        sub = getattr(obj, attr, None)
        if sub is not None and object_uses_dawdreamer(sub, _seen):
            return True

    for attr in ("layers", "instruments", "children", "chains"):
        sub = getattr(obj, attr, None)
        if isinstance(sub, (list, tuple)):
            for item in sub:
                if object_uses_dawdreamer(item, _seen):
                    return True

    if callable(obj) and not isinstance(obj, type):
        mod_name = obj_mod or type(obj).__module__
        if not (
            mod_name.startswith(("vibewhl.", "pedalboard"))
            or mod_name in ("builtins", "functools")
        ):
            return True

    return False


def make_faust_processor_quiet(engine: Any, name: str) -> Any:
    """Create a DawDreamer FaustProcessor.

    Calls ``engine.make_faust_processor(name)`` directly by default without
    mutating process-global file descriptor 2. Set
    ``VIBEWHL_SILENCE_FAUST_STDERR=1`` to opt in to lock-protected fd 2
    redirection for noisy legacy environments.
    """
    if os.environ.get(_SILENCE_FAUST_STDERR_ENV) != "1":
        return engine.make_faust_processor(name)

    with _STDERR_REDIRECT_LOCK:
        try:
            saved_fd = os.dup(2)
        except OSError:
            return engine.make_faust_processor(name)

        try:
            with Path(os.devnull).open("w", encoding="utf-8") as devnull:
                os.dup2(devnull.fileno(), 2)
                return engine.make_faust_processor(name)
        finally:
            try:
                os.dup2(saved_fd, 2)
            finally:
                os.close(saved_fd)


@dataclass(frozen=True)
class FaustEngineKey:
    """Cache key uniquely identifying a compiled DawDreamer RenderEngine + FaustProcessor."""

    dsp_hash: str
    sample_rate: int
    block_size: int
    num_voices: int
    group_voices: bool
    playback_names: tuple[str, ...] = ()


@dataclass
class PooledFaustEngine:
    """Compiled DawDreamer RenderEngine, FaustProcessor, and cached parameter metadata."""

    key: FaustEngineKey
    engine: Any
    processor: Any
    playback_processors: dict[str, Any] = field(default_factory=dict)
    params_desc: tuple[dict[str, Any], ...] = ()
    default_params: tuple[tuple[str, float], ...] = ()

    def _reset_static_voices(self) -> None:
        """Reset static polyphonic voice-table frequencies to a canonical state.

        When ``dynamic_voices`` is disabled (required at >96 kHz to prevent
        DawDreamer's premature dynamic-voice release cutoff), ``mydsp_poly``
        retains each voice's last MIDI frequency across ``render()`` calls.
        Priming every voice with a deterministic 1-block sequence guarantees
        bit-for-bit identical output across repeated renders.
        """
        if not (self.key.num_voices > 0 and self.key.sample_rate > 96000):
            return
        if not (
            hasattr(self.processor, "add_midi_note")
            and hasattr(self.engine, "load_graph")
            and hasattr(self.engine, "render")
        ):
            return
        self.processor.clear_midi()
        for i in range(self.key.num_voices):
            self.processor.add_midi_note(60 + (i % 48), 1, 0.0, 1e-5)
        self.engine.load_graph([(self.processor, [])])
        self.engine.render(self.key.block_size / self.key.sample_rate)
        self.processor.clear_midi()

    def reset(self) -> None:
        """Reset MIDI events, automation arrays, and parameter values to compiled defaults."""
        self._reset_static_voices()
        self.processor.clear_midi()
        for name, default_val in self.default_params:
            self.processor.set_parameter(name, default_val)

    def clear_playback_buffers(self) -> None:
        """Release references to large input audio buffers while idle in the pool."""
        for pb in self.playback_processors.values():
            pb.set_data(_EMPTY_STEREO)

    def set_playback_data(self, name: str, data: np.ndarray) -> Any:
        """Swap the audio buffer on a named PlaybackProcessor without recompiling."""
        pb = self.playback_processors[name]
        arr = np.ascontiguousarray(data, dtype=np.float32)
        if not arr.flags.writeable:
            arr = arr.copy()
        pb.set_data(arr)
        return pb


_FAUST_CACHE_SCHEMA_VERSION: int = 1
_FAUST_CACHE_ENV = "VIBEWHL_FAUST_CACHE"
_FAUST_CACHE_DIR_ENV = "VIBEWHL_FAUST_CACHE_DIR"
_FAUST_CACHE_DISABLE_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def _resolve_faust_bitcode_cache_dir() -> Path | None:
    """Return the Faust LLVM bitcode disk cache directory, or None if disabled."""
    raw_flag = os.environ.get(_FAUST_CACHE_ENV, "").strip().lower()
    if raw_flag in _FAUST_CACHE_DISABLE_VALUES:
        return None
    override = os.environ.get(_FAUST_CACHE_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    try:
        from platformdirs import user_cache_dir

        return Path(user_cache_dir("vibewhl")) / "faust_bitcode"
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def _bitcode_cache_key(
    dsp_code: str,
    *,
    sample_rate: int,
    compile_flags: tuple[str, ...],
    daw_module: Any,
) -> str:
    """Compute a stable, environment-scoped SHA-256 key for Faust LLVM bitcode."""
    daw_ver = str(getattr(daw_module, "__version__", "unknown"))
    faust_ver = str(
        getattr(
            daw_module, "FAUST_VERSION", getattr(daw_module, "__faust_version__", "")
        )
    )
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    plat = f"{sys.platform}-{platform.machine()}"
    payload = json.dumps(
        {
            "v": _FAUST_CACHE_SCHEMA_VERSION,
            "dsp": dsp_code,
            "sr": int(sample_rate),
            "flags": list(compile_flags),
            "daw": daw_ver,
            "faust": faust_ver,
            "py": py_ver,
            "plat": plat,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_bitcode_from_disk(cache_path: Path) -> str | None:
    """Read and validate cached LLVM bitcode from disk, returning None on miss or error."""
    try:
        raw = cache_path.read_text(encoding="utf-8")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None
        if obj.get("v") != _FAUST_CACHE_SCHEMA_VERSION:
            return None
        bc = obj.get("bitcode")
        if isinstance(bc, str) and bc:
            return bc
    except (OSError, ValueError, TypeError, UnicodeDecodeError):
        return None
    return None


def _save_bitcode_to_disk(cache_path: Path, bitcode: str) -> None:
    """Atomically persist LLVM bitcode to disk (mkstemp + fsync + Path.replace)."""
    tmp_path: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"v": _FAUST_CACHE_SCHEMA_VERSION, "bitcode": bitcode},
            separators=(",", ":"),
        ).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=".faust_bc_", suffix=".tmp", dir=str(cache_path.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            tmp_path.replace(cache_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
    except (OSError, ValueError, TypeError):
        return


class FaustEnginePool:
    """Bounded, thread-safe LRU pool of compiled DawDreamer Faust engines."""

    def __init__(self, max_size: int = DEFAULT_POOL_MAX_SIZE) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self._max_size = int(max_size)
        self._pool_lock = threading.RLock()
        self._idle: OrderedDict[FaustEngineKey, list[PooledFaustEngine]] = OrderedDict()
        self._idle_count: int = 0
        self._hits: int = 0
        self._misses: int = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    def clear(self) -> None:
        """Remove all cached engines and reset hit/miss counters."""
        with self._pool_lock:
            self._idle.clear()
            self._idle_count = 0
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, int]:
        """Return current pool size, capacity, hit count, and miss count."""
        with self._pool_lock:
            return {
                "size": self._idle_count,
                "max_size": self._max_size,
                "hits": self._hits,
                "misses": self._misses,
            }

    @staticmethod
    def _make_key(
        dsp_code: str,
        *,
        sample_rate: int,
        block_size: int,
        num_voices: int,
        group_voices: bool,
        playback_names: tuple[str, ...],
    ) -> FaustEngineKey:
        voices = int(num_voices)
        norm_group = bool(group_voices) if voices > 0 else False
        dsp_hash = _hash_dsp_code(dsp_code)
        return FaustEngineKey(
            dsp_hash=dsp_hash,
            sample_rate=int(sample_rate),
            block_size=int(block_size),
            num_voices=voices,
            group_voices=norm_group,
            playback_names=tuple(playback_names),
        )

    def _compile_entry(
        self,
        key: FaustEngineKey,
        dsp_code: str,
        processor_name: str,
    ) -> PooledFaustEngine:
        import dawdreamer as daw

        engine = daw.RenderEngine(key.sample_rate, key.block_size)
        playback_processors = {
            pb_name: engine.make_playback_processor(pb_name, _EMPTY_STEREO)
            for pb_name in key.playback_names
        }
        proc = make_faust_processor_quiet(engine, processor_name)
        proc.set_dsp_string(dsp_code)
        proc.num_voices = key.num_voices
        if key.num_voices > 0:
            proc.group_voices = key.group_voices
            if key.sample_rate > 96000:
                proc.dynamic_voices = False
        compile_flags = ("-ftz", "2")
        if hasattr(proc, "compile_flags"):
            proc.compile_flags = list(compile_flags)

        # Transparent on-demand LLVM bitcode disk cache for non-polyphonic DSPs.
        cache_path: Path | None = None
        compiled_from_cache = False
        if (
            key.num_voices == 0
            and hasattr(proc, "compile_from_bitcode")
            and hasattr(proc, "__getstate__")
        ):
            cache_dir = _resolve_faust_bitcode_cache_dir()
            if cache_dir is not None:
                cache_key = _bitcode_cache_key(
                    dsp_code,
                    sample_rate=key.sample_rate,
                    compile_flags=compile_flags,
                    daw_module=daw,
                )
                cache_path = (
                    cache_dir / f"v{_FAUST_CACHE_SCHEMA_VERSION}_{cache_key}.json"
                )
                cached_bc = _load_bitcode_from_disk(cache_path)
                if cached_bc is not None:
                    orig_opt_level = getattr(proc, "opt_level", None)
                    try:
                        # Exported bitcode is already LLVM-optimized from proc.compile().
                        # Skip redundant re-optimization during deserialization so cached
                        # renders stay bit-exact with cold proc.compile() and load faster.
                        if hasattr(proc, "opt_level"):
                            proc.opt_level = 0
                        compiled_from_cache = bool(proc.compile_from_bitcode(cached_bc))
                    except (RuntimeError, ValueError, TypeError, OSError):
                        compiled_from_cache = False
                    if not compiled_from_cache and orig_opt_level is not None:
                        proc.opt_level = orig_opt_level

        if not compiled_from_cache:
            proc.set_dsp_string(dsp_code)
            proc.num_voices = key.num_voices
            if key.num_voices > 0:
                proc.group_voices = key.group_voices
                if key.sample_rate > 96000:
                    proc.dynamic_voices = False
            if hasattr(proc, "compile_flags"):
                proc.compile_flags = list(compile_flags)
            proc.compile()
            if cache_path is not None:
                try:
                    state = proc.__getstate__()
                    if isinstance(state, dict):
                        bc = state.get("bitcode")
                        if isinstance(bc, str) and bc:
                            _save_bitcode_to_disk(cache_path, bc)
                except (RuntimeError, ValueError, TypeError, OSError, AttributeError):
                    return_bc_err = True
                    _ = return_bc_err
        raw_descs = proc.get_parameters_description()
        params_desc = tuple(dict(d) for d in raw_descs)
        default_params = tuple((str(d["name"]), float(d["value"])) for d in params_desc)
        entry = PooledFaustEngine(
            key=key,
            engine=engine,
            processor=proc,
            playback_processors=playback_processors,
            params_desc=params_desc,
            default_params=default_params,
        )
        entry._reset_static_voices()
        return entry

    def _checkout(self, key: FaustEngineKey) -> PooledFaustEngine | None:
        with self._pool_lock:
            bucket = self._idle.get(key)
            if bucket:
                entry = bucket.pop()
                self._idle_count -= 1
                if not bucket:
                    del self._idle[key]
                else:
                    self._idle.move_to_end(key)
                self._hits += 1
                return entry
            self._misses += 1
            return None

    def _checkin(self, entry: PooledFaustEngine) -> None:
        entry.clear_playback_buffers()
        with self._pool_lock:
            bucket = self._idle.get(entry.key)
            if bucket is None:
                self._idle[entry.key] = [entry]
            else:
                bucket.append(entry)
                self._idle.move_to_end(entry.key)
            self._idle_count += 1
            while self._idle_count > self._max_size:
                oldest_key, oldest_bucket = next(iter(self._idle.items()))
                oldest_bucket.pop(0)
                self._idle_count -= 1
                if not oldest_bucket:
                    del self._idle[oldest_key]

    @contextmanager
    def acquire(
        self,
        dsp_code: str,
        *,
        sample_rate: int,
        block_size: int = 512,
        num_voices: int = 0,
        group_voices: bool = False,
        release_length: float = 0.0,
        playback_names: tuple[str, ...] = (),
        processor_name: str = "faust",
    ) -> Iterator[PooledFaustEngine]:
        """Acquire a compiled Faust engine from the pool, resetting state before reuse."""
        if (
            is_wave_execution_active()
            and threading.current_thread() is not threading.main_thread()
        ):
            raise DSPExecutionError(
                "FaustEnginePool.acquire() cannot run on a worker thread during "
                "parallel wave execution (ADR 0005 / JUCE main-thread rule).",
                code="dawdreamer_worker_thread",
            )
        key = self._make_key(
            dsp_code,
            sample_rate=sample_rate,
            block_size=block_size,
            num_voices=num_voices,
            group_voices=group_voices,
            playback_names=playback_names,
        )
        # DawDreamer/JUCE RenderEngine is not safe for concurrent multi-thread rendering;
        # holding the re-entrant pool lock across acquire prevents JUCE deadlocks while
        # still permitting nested acquires (e.g. parameter probing) on the same thread.
        with self._pool_lock:
            entry = self._checkout(key)
            if entry is None:
                entry = self._compile_entry(key, dsp_code, processor_name)
            else:
                entry.reset()
            if key.num_voices > 0:
                entry.processor.release_length = float(release_length)
            try:
                yield entry
            finally:
                self._checkin(entry)


_DEFAULT_POOL = FaustEnginePool(max_size=_resolve_default_pool_max_size())


@contextmanager
def acquire_faust_engine(
    dsp_code: str,
    *,
    sample_rate: int,
    block_size: int = 512,
    num_voices: int = 0,
    group_voices: bool = False,
    release_length: float = 0.0,
    playback_names: tuple[str, ...] = (),
    processor_name: str = "faust",
) -> Iterator[PooledFaustEngine]:
    """Acquire a compiled Faust engine from the shared process-wide LRU pool."""
    with _DEFAULT_POOL.acquire(
        dsp_code,
        sample_rate=sample_rate,
        block_size=block_size,
        num_voices=num_voices,
        group_voices=group_voices,
        release_length=release_length,
        playback_names=playback_names,
        processor_name=processor_name,
    ) as entry:
        yield entry


def clear_faust_engine_pool() -> None:
    """Clear the shared process-wide Faust engine pool and reset its stats."""
    _DEFAULT_POOL.clear()


def get_faust_engine_pool_stats() -> dict[str, int]:
    """Return size, capacity, hit count, and miss count for the shared Faust engine pool."""
    return _DEFAULT_POOL.stats()
