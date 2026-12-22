"""Thread-safe DawDreamer Faust processor creation and bounded LRU processor cache."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_FAUST_POOL_MAX_SIZE = 128

_FAUST_CREATE_LOCK = threading.RLock()


def make_faust_processor_quiet(engine: Any, name: str) -> Any:
    """Create a DawDreamer FaustProcessor without mutating process-wide stderr (fd 2)."""
    with _FAUST_CREATE_LOCK:
        return engine.make_faust_processor(name)


@dataclass(frozen=True)
class FaustCacheKey:
    """Cache key uniquely identifying a compiled Faust engine + processor configuration."""

    dsp_hash: str
    sample_rate: int
    block_size: int
    num_voices: int
    group_voices: bool
    release_length: float | None


@dataclass
class _CachedFaustEntry:
    """Compiled `(RenderEngine, FaustProcessor)` entry with immutable default parameter state."""

    key: FaustCacheKey
    engine: Any
    processor: Any
    param_descriptions: list[dict[str, Any]]
    default_params: tuple[tuple[str, float], ...]
    playback_processors: dict[str, Any] = field(default_factory=dict)

    def reset_state(self) -> None:
        """Deterministically clear MIDI events and restore default parameter values/automations."""
        if hasattr(self.processor, "clear_midi"):
            self.processor.clear_midi()
        for param_name, default_val in self.default_params:
            self.processor.set_parameter(param_name, default_val)

    def set_playback(self, name: str, data: np.ndarray) -> Any:
        """Create or update a named playback processor on this entry's RenderEngine."""
        arr = np.ascontiguousarray(data, dtype=np.float32)
        existing = self.playback_processors.get(name)
        if existing is not None:
            existing.set_data(arr)
            return existing
        pb = self.engine.make_playback_processor(name, arr)
        self.playback_processors[name] = pb
        return pb


@dataclass(frozen=True)
class FaustProcessorLease:
    """Active lease returned by `lease_faust_processor`."""

    engine: Any
    processor: Any
    param_descriptions: list[dict[str, Any]]
    _entry: _CachedFaustEntry

    def set_playback(self, name: str, data: np.ndarray) -> Any:
        """Bind stereo float32 audio data to a reusable named PlaybackProcessor."""
        return self._entry.set_playback(name, data)


class FaustProcessorPool:
    """Bounded, thread-safe LRU pool of compiled DawDreamer `(RenderEngine, FaustProcessor)` pairs."""

    def __init__(self, max_size: int = DEFAULT_FAUST_POOL_MAX_SIZE) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self._max_size = int(max_size)
        self._lock = threading.RLock()
        self._entries: OrderedDict[FaustCacheKey, _CachedFaustEntry] = OrderedDict()
        self._in_use: set[FaustCacheKey] = set()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    def set_max_size(self, max_size: int) -> None:
        """Update the maximum number of cached compiled processors and evict excess LRU entries."""
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        with self._lock:
            self._max_size = int(max_size)
            self._evict_if_needed()

    def clear(self) -> None:
        """Clear all cached processors and reset cache statistics."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def stats(self) -> dict[str, int]:
        """Return cache hit/miss/eviction counters and current/max pool size."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "size": len(self._entries),
                "max_size": self._max_size,
            }

    @staticmethod
    def make_key(
        dsp_code: str,
        *,
        sample_rate: int,
        block_size: int,
        num_voices: int = 0,
        group_voices: bool = False,
        release_length: float | None = None,
    ) -> FaustCacheKey:
        dsp_hash = hashlib.sha256(dsp_code.encode()).hexdigest()
        rel = None if release_length is None else float(release_length)
        return FaustCacheKey(
            dsp_hash=dsp_hash,
            sample_rate=int(sample_rate),
            block_size=int(block_size),
            num_voices=int(num_voices),
            group_voices=bool(group_voices),
            release_length=rel,
        )

    def _compile_entry(self, key: FaustCacheKey, dsp_code: str, name: str) -> _CachedFaustEntry:
        import dawdreamer as daw

        engine = daw.RenderEngine(key.sample_rate, key.block_size)
        proc = make_faust_processor_quiet(engine, name)
        proc.set_dsp_string(dsp_code)
        proc.num_voices = key.num_voices
        if key.num_voices > 0:
            proc.group_voices = key.group_voices
            if key.release_length is not None:
                proc.release_length = key.release_length
        proc.compile()

        descs = list(proc.get_parameters_description())
        defaults = tuple((str(d["name"]), float(d["value"])) for d in descs)
        return _CachedFaustEntry(
            key=key,
            engine=engine,
            processor=proc,
            param_descriptions=descs,
            default_params=defaults,
        )

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self._max_size:
            evict_key = next((k for k in self._entries if k not in self._in_use), None)
            if evict_key is None:
                break
            del self._entries[evict_key]
            self._evictions += 1

    @contextmanager
    def lease(
        self,
        dsp_code: str,
        *,
        name: str,
        sample_rate: int,
        block_size: int,
        num_voices: int = 0,
        group_voices: bool = False,
        release_length: float | None = None,
    ) -> Iterator[FaustProcessorLease]:
        """Lease a reset, compiled `(RenderEngine, FaustProcessor)` for exclusive use."""
        key = self.make_key(
            dsp_code,
            sample_rate=sample_rate,
            block_size=block_size,
            num_voices=num_voices,
            group_voices=group_voices,
            release_length=release_length,
        )
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._hits += 1
                self._entries.move_to_end(key)
                entry.reset_state()
            else:
                self._misses += 1
                entry = self._compile_entry(key, dsp_code, name)
                self._entries[key] = entry
                self._evict_if_needed()

            self._in_use.add(key)
            try:
                yield FaustProcessorLease(
                    engine=entry.engine,
                    processor=entry.processor,
                    param_descriptions=entry.param_descriptions,
                    _entry=entry,
                )
            finally:
                self._in_use.discard(key)


_DEFAULT_FAUST_POOL = FaustProcessorPool()


def lease_faust_processor(
    dsp_code: str,
    *,
    name: str,
    sample_rate: int,
    block_size: int,
    num_voices: int = 0,
    group_voices: bool = False,
    release_length: float | None = None,
) -> Any:
    """Lease a compiled `(RenderEngine, FaustProcessor)` from the process-wide LRU pool."""
    return _DEFAULT_FAUST_POOL.lease(
        dsp_code,
        name=name,
        sample_rate=sample_rate,
        block_size=block_size,
        num_voices=num_voices,
        group_voices=group_voices,
        release_length=release_length,
    )


def clear_faust_processor_cache() -> None:
    """Clear the process-wide compiled Faust processor cache."""
    _DEFAULT_FAUST_POOL.clear()


def get_faust_processor_cache_stats() -> dict[str, int]:
    """Return hit/miss/eviction statistics for the process-wide Faust processor cache."""
    return _DEFAULT_FAUST_POOL.stats()
