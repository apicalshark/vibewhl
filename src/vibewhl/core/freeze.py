"""Track freeze state, deterministic value serialization, and atomic disk stem cache.

Layer 1 (`vibewhl.core`) owns the canonical deterministic serializer, asset content
hashing, and atomic float32 WAV + JSON sidecar cache I/O without coupling upward to
``vibewhl.assembly.session``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import re
import stat
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf

from vibewhl.core._chain_protocol import FreezeSerializable
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError

FreezeMode = Literal["source_only", "pre_fader"]
VALID_FREEZE_MODES: tuple[FreezeMode, ...] = ("source_only", "pre_fader")
FREEZE_CACHE_VERSION = 7
_MAX_SERIALIZE_DEPTH = 64


class FreezeSerializationError(ParameterValidationError):
    """Raised when deterministic freeze serialization exceeds maximum nesting depth."""


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_FILE_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks
_FILE_HASH_CACHE_MAX_SIZE = 512
_FILE_HASH_CACHE: OrderedDict[tuple[str, int, int, int, int, int], dict[str, Any]] = (
    OrderedDict()
)
_FILE_HASH_CACHE_LOCK = threading.RLock()
_IGNORED_COUNTER_NAMES: frozenset[str] = frozenset(
    {
        "calls",
        "count",
        "render_count",
        "call_count",
        "render_calls",
        "invocations",
    }
)


@dataclass
class TrackFreezeState:
    """In-memory and optional on-disk freeze state attached to a :class:`Track`."""

    mode: FreezeMode
    audio: AudioBuffer
    num_samples: int
    fingerprint: str | None = None
    cache_path: Path | None = None
    metadata_path: Path | None = None
    timeline_signature: str | None = None
    cache_dir: Path | None = None


def validate_freeze_mode(mode: str) -> FreezeMode:
    """Validate and return a normalized :data:`FreezeMode`."""
    if mode not in VALID_FREEZE_MODES:
        valid = ", ".join(repr(m) for m in VALID_FREEZE_MODES)
        raise ValueError(f"Unsupported freeze mode {mode!r}; expected one of: {valid}")
    return mode  # type: ignore[return-value]


def _sanitize_track_name(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(name)).strip("._")
    return cleaned or "track"


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_json(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode()
    return _hash_bytes(encoded)


def clear_file_hash_cache() -> None:
    """Clear the bounded in-process stat-keyed file content hash cache."""
    with _FILE_HASH_CACHE_LOCK:
        _FILE_HASH_CACHE.clear()


def _hash_file_content(
    path: Path,
    *,
    chunk_size: int = _FILE_HASH_CHUNK_BYTES,
) -> dict[str, Any]:
    """Compute a streaming SHA-256 content hash and byte size for ``path`` (stat-cached)."""
    resolved = str(path.resolve())
    st = path.stat()
    cache_key = (
        resolved,
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )
    with _FILE_HASH_CACHE_LOCK:
        cached = _FILE_HASH_CACHE.get(cache_key)
        if cached is not None:
            _FILE_HASH_CACHE.move_to_end(cache_key)
            return dict(cached)

    hasher = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
    result: dict[str, Any] = {
        "size": total_bytes,
        "sha256": hasher.hexdigest(),
    }
    with _FILE_HASH_CACHE_LOCK:
        _FILE_HASH_CACHE[cache_key] = result
        _FILE_HASH_CACHE.move_to_end(cache_key)
        while len(_FILE_HASH_CACHE) > _FILE_HASH_CACHE_MAX_SIZE:
            _FILE_HASH_CACHE.popitem(last=False)
    return dict(result)


def _serialize_path(path: Path) -> dict[str, Any]:
    """Serialize a filesystem ``Path`` with streaming content SHA-256 + size when readable.

    Omits host-specific ``str(path)`` when the file exists so freeze cache keys
    are portable across directories and machines for identical asset content.
    """
    if path.exists() and path.is_file():
        return _hash_file_content(path)
    return {"path": str(path)}


def _hash_audio_buffer(buf: AudioBuffer | None) -> dict[str, Any] | None:
    if buf is None:
        return None
    return {
        "shape": [int(buf.data.shape[0]), int(buf.data.shape[1])],
        "sample_rate": int(buf.sample_rate),
        "sha256": buf.content_sha256(),
    }


def _is_ignored_field_name(name: str) -> bool:
    return (
        name.startswith("_")
        or name in _IGNORED_COUNTER_NAMES
        or name.endswith(("_count", "_calls", "_invocations"))
    )


def _qualified_type_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _serialize_value(
    value: Any,
    *,
    _depth: int = 0,
    _ancestors: frozenset[int] = frozenset(),
) -> Any:
    """Deterministically serialize an arbitrary Python/DSP value for freeze hashing.

    Serializes primitive and leaf types before checking container depth. Tracks
    active ancestor object IDs per branch so cyclic references emit deterministic
    cycle markers without truncating shared sibling references, and raises
    :class:`FreezeSerializationError` beyond ``_MAX_SERIALIZE_DEPTH``.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not np.isfinite(fval):
            return str(fval)
        return round(fval, 9)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Enum):
        return f"{_qualified_type_name(value)}.{value.name}"
    if isinstance(value, Path):
        return _serialize_path(value)
    if isinstance(value, AudioBuffer):
        return _hash_audio_buffer(value)
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        return {
            "ndarray_shape": list(arr.shape),
            "ndarray_dtype": str(arr.dtype),
            "ndarray_sha256": hashlib.sha256(memoryview(arr)).hexdigest(),
        }

    obj_id = id(value)
    if obj_id in _ancestors:
        return {"type": _qualified_type_name(value), "cycle": True}
    if _depth >= _MAX_SERIALIZE_DEPTH:
        raise FreezeSerializationError(
            f"Freeze serialization exceeded maximum depth ({_MAX_SERIALIZE_DEPTH}) "
            f"at {_qualified_type_name(value)}."
        )
    next_depth = _depth + 1
    next_ancestors = _ancestors | {obj_id}

    if isinstance(value, Mapping):
        return {
            str(k): _serialize_value(v, _depth=next_depth, _ancestors=next_ancestors)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [
            _serialize_value(v, _depth=next_depth, _ancestors=next_ancestors)
            for v in value
        ]
    if isinstance(value, (set, frozenset)):
        return sorted(
            [
                _serialize_value(v, _depth=next_depth, _ancestors=next_ancestors)
                for v in value
            ],
            key=lambda item: json.dumps(item, sort_keys=True),
        )
    if not isinstance(value, type) and isinstance(value, FreezeSerializable):
        return _normalize_path_fields(
            _serialize_value(
                value.freeze_payload(), _depth=next_depth, _ancestors=next_ancestors
            )
        )

    # Inspect dataclass instances before callable() so callable dataclasses (e.g. LFO)
    # include all public parameters rather than collapsing to their class name.
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        dc_fields: dict[str, Any] = {}
        for f in sorted(dataclasses.fields(value), key=lambda item: item.name):
            if _is_ignored_field_name(f.name):
                continue
            dc_fields[f.name] = _serialize_value(
                getattr(value, f.name), _depth=next_depth, _ancestors=next_ancestors
            )
        # Also include any additional public __dict__ attributes not declared as fields.
        raw_dict = getattr(value, "__dict__", None)
        if isinstance(raw_dict, Mapping):
            for k in sorted(raw_dict, key=str):
                ks = str(k)
                if ks in dc_fields or _is_ignored_field_name(ks):
                    continue
                v = raw_dict[k]
                if callable(v) and not hasattr(v, "__dict__"):
                    continue
                dc_fields[ks] = _serialize_value(
                    v, _depth=next_depth, _ancestors=next_ancestors
                )
        return {
            "type": _qualified_type_name(value),
            "fields": dc_fields,
        }

    # Inspect non-function/non-class instances with __dict__ before callable() so
    # callable stateful objects (e.g. MacroKnob) serialize all public fields.
    if (
        not isinstance(value, type)
        and not inspect.isroutine(value)
        and isinstance(getattr(value, "__dict__", None), Mapping)
    ):
        obj_dict: Mapping[Any, Any] = value.__dict__
        fields: dict[str, Any] = {}
        for k in sorted(obj_dict, key=str):
            ks = str(k)
            if _is_ignored_field_name(ks):
                continue
            v = obj_dict[k]
            if callable(v) and not hasattr(v, "__dict__"):
                continue
            fields[ks] = _serialize_value(
                v, _depth=next_depth, _ancestors=next_ancestors
            )
        return {
            "type": _qualified_type_name(value),
            "fields": fields,
        }

    if callable(value):
        return {
            "callable_module": getattr(value, "__module__", ""),
            "callable_qualname": getattr(
                value, "__qualname__", getattr(value, "__name__", type(value).__name__)
            ),
        }

    # Slotted non-dataclass objects without __dict__: serialize public slot values
    # deterministically without leaking heap addresses via repr().
    slot_fields: dict[str, Any] = {}
    for cls in type(value).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if _is_ignored_field_name(slot) or slot in slot_fields:
                continue
            if hasattr(value, slot):
                slot_fields[slot] = _serialize_value(
                    getattr(value, slot), _depth=next_depth, _ancestors=next_ancestors
                )
    return {
        "type": _qualified_type_name(value),
        "fields": dict(sorted(slot_fields.items())),
    }


_INSTRUMENT_PATH_ATTRS: frozenset[str] = frozenset(
    {"source", "source_path", "sf2_path", "sfz_path", "sample_path", "path"}
)


def _normalize_path_fields(obj: Any) -> Any:
    """Replace existing file path strings under known path keys with host-independent _serialize_path()."""
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _INSTRUMENT_PATH_ATTRS and isinstance(v, (str, Path)):
                p = Path(v)
                out[str(k)] = _serialize_path(p) if p.is_file() else _serialize_value(v)
            else:
                out[str(k)] = _normalize_path_fields(v)
        return out
    if isinstance(obj, list):
        return [_normalize_path_fields(item) for item in obj]
    return obj


def serialize_instrument_state(
    inst: Any,
    *,
    details: Any = None,
) -> dict[str, Any] | None:
    """Serialize an instrument's public configuration and asset file content hashes."""
    if inst is None:
        return None
    payload: dict[str, Any] = {
        "module": type(inst).__module__,
        "class": type(inst).__qualname__,
        "details": _normalize_path_fields(_serialize_value(details)),
    }
    try:
        raw_vars = vars(inst)
    except TypeError:
        raw_vars = {}
    attrs: dict[str, Any] = {}
    for k, v in sorted(raw_vars.items()):
        if _is_ignored_field_name(k):
            continue
        if k in _INSTRUMENT_PATH_ATTRS and isinstance(v, (str, Path)):
            p = Path(v)
            attrs[k] = _serialize_path(p) if p.is_file() else _serialize_value(v)
            continue
        if isinstance(
            v, (bool, int, float, str, Path, np.integer, np.floating, AudioBuffer)
        ) or (isinstance(v, (Mapping, list, tuple)) and len(v) <= 256):
            attrs[k] = _serialize_value(v)
    if attrs:
        payload["attrs"] = attrs

    for path_attr in ("sf2_path", "sfz_path", "sample_path", "path"):
        p_val = getattr(inst, path_attr, None)
        if isinstance(p_val, (str, Path)):
            prev_serialized = attrs.get(path_attr)
            if (
                isinstance(prev_serialized, dict)
                and "size" in prev_serialized
                and "sha256" in prev_serialized
            ):
                payload[f"{path_attr}_content"] = {
                    "size": prev_serialized["size"],
                    "sha256": prev_serialized["sha256"],
                }
            else:
                p = Path(p_val)
                if p.exists() and p.is_file():
                    payload[f"{path_attr}_content"] = _hash_file_content(p)
    return payload


_IGNORED_CLIP_FIELDS: dict[str, frozenset[str]] = {}


_FALLBACK_NOTE_FIELDS: tuple[tuple[str, Any], ...] = (
    ("pitch", 0),
    ("start_beat", 0.0),
    ("duration_beats", 0.0),
    ("velocity", 100),
    ("channel", 0),
    ("fine_pitch_cents", 0.0),
    ("pan", 0.0),
    ("slide", False),
    ("porta", False),
    ("chance", 1.0),
    ("velocity_range", 0),
    ("mod_x", 0.5),
    ("mod_y", 0.5),
    ("expression", None),
    ("articulation", None),
)


def _serialize_pattern_note(n: Any) -> dict[str, Any]:
    model_fields = getattr(type(n), "model_fields", None)
    if isinstance(model_fields, Mapping):
        return {
            field_name: _serialize_value(getattr(n, field_name))
            for field_name in sorted(model_fields)
        }
    out: dict[str, Any] = {
        field_name: _serialize_value(getattr(n, field_name, default))
        for field_name, default in _FALLBACK_NOTE_FIELDS
    }
    raw_dict = getattr(n, "__dict__", None)
    if isinstance(raw_dict, Mapping):
        for k in sorted(raw_dict):
            if not str(k).startswith("_") and k not in out:
                out[str(k)] = _serialize_value(raw_dict[k])
    return out


def _serialize_pattern_for_freeze(pat: Any) -> dict[str, Any]:
    if pat is None:
        return {}
    pat_tracks = getattr(pat, "tracks", None) or {}
    return {
        "pattern_length_beats": _serialize_value(getattr(pat, "length_beats", None)),
        "notes": [_serialize_pattern_note(n) for n in getattr(pat, "notes", [])],
        "tracks": {
            str(lane): [_serialize_pattern_note(n) for n in lane_notes]
            for lane, lane_notes in sorted(pat_tracks.items())
        }
        if pat_tracks
        else {},
        "cc_events": [
            {
                "cc": int(getattr(e, "cc", getattr(e, "controller", 0))),
                "value": _serialize_value(getattr(e, "value", 0)),
                "beat": _serialize_value(
                    getattr(e, "beat", getattr(e, "start_beat", 0.0))
                ),
                "channel": int(getattr(e, "channel", 0)),
            }
            for e in getattr(pat, "cc_events", [])
        ],
        "pitch_bends": [
            {
                "semitones": _serialize_value(
                    getattr(b, "semitones", getattr(b, "value", 0.0))
                ),
                "bend_range": _serialize_value(getattr(b, "bend_range", 2.0)),
                "beat": _serialize_value(
                    getattr(b, "beat", getattr(b, "start_beat", 0.0))
                ),
                "channel": int(getattr(b, "channel", 0)),
            }
            for b in getattr(pat, "pitch_bends", [])
        ],
        "aftertouch_events": [
            {
                "value": _serialize_value(getattr(e, "value", 0)),
                "beat": _serialize_value(getattr(e, "beat", 0.0)),
                "channel": int(getattr(e, "channel", 0)),
            }
            for e in getattr(pat, "aftertouch_events", [])
        ],
        "polytouch_events": [
            {
                "pitch": int(getattr(e, "pitch", 0)),
                "value": _serialize_value(getattr(e, "value", 0)),
                "beat": _serialize_value(getattr(e, "beat", 0.0)),
                "channel": int(getattr(e, "channel", 0)),
            }
            for e in getattr(pat, "polytouch_events", [])
        ],
    }


def _serialize_clip_source(source: Any) -> Any:
    if isinstance(source, str) and Path(source).is_file():
        return _serialize_path(Path(source))
    if isinstance(source, Path):
        return _serialize_path(source)
    if isinstance(source, AudioBuffer):
        return _hash_audio_buffer(source)
    return _serialize_value(source)


def _serialize_automation_lane(lane: Any) -> dict[str, Any]:
    if lane is None:
        return {"curve": None, "points": []}
    return {
        "curve": _serialize_value(getattr(lane, "curve", None)),
        "points": [
            {
                "beat": _serialize_value(p.beat),
                "value": _serialize_value(p.value),
                "curve": _serialize_value(getattr(p, "curve", None)),
                "tension": _serialize_value(getattr(p, "tension", 0.0)),
            }
            for p in getattr(lane, "points", [])
        ],
    }


def serialize_clip(clip: Any) -> dict[str, Any]:
    """Serialize a ``PatternClip``, ``AudioClip``, or ``AutomationClip`` for freeze hashing.

    Introspects all public dataclass fields via :func:`dataclasses.fields` so future clip
    fields automatically participate in cache invalidation, while applying custom canonical
    handlers for audio sources, patterns, MIDI FX chains, and automation lanes.
    """
    from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip

    cls_name = type(clip).__name__
    ignored = _IGNORED_CLIP_FIELDS.get(cls_name, frozenset())
    payload: dict[str, Any] = {"type": cls_name}

    if dataclasses.is_dataclass(clip) and not isinstance(clip, type):
        for f in sorted(dataclasses.fields(clip), key=lambda item: item.name):
            name = f.name
            if _is_ignored_field_name(name) or name in ignored:
                continue
            val = getattr(clip, name)
            if isinstance(clip, PatternClip) and name == "pattern":
                payload.update(_serialize_pattern_for_freeze(val))
            elif isinstance(clip, PatternClip) and name == "midi_fx":
                payload["midi_fx"] = serialize_midi_fx(val)
            elif isinstance(clip, AudioClip) and name == "source":
                payload["source"] = _serialize_clip_source(val)
            elif isinstance(clip, AutomationClip) and name == "lane":
                payload.update(_serialize_automation_lane(val))
            else:
                payload[name] = _serialize_value(val)
        return payload

    payload["value"] = _serialize_value(clip)
    return payload


def serialize_midi_fx(chain: Any) -> Any:
    """Serialize a ``MidiFXChain`` or ``MidiFXRack`` for freeze hashing."""
    if chain is None:
        return None
    if not isinstance(chain, type) and isinstance(chain, FreezeSerializable):
        return _normalize_path_fields(_serialize_value(chain.freeze_payload()))
    stages = getattr(chain, "stages", [])
    out: list[dict[str, Any]] = []
    for st in stages:
        out.append(
            {
                "name": str(getattr(st, "name", type(st).__name__)),
                "enabled": bool(getattr(st, "enabled", True)),
                "params": _serialize_value(getattr(st, "params", {})),
            }
        )
    return out


def cache_paths_for(
    cache_dir: Path,
    track_name: str,
    mode: FreezeMode,
    fingerprint: str,
) -> tuple[Path, Path]:
    """Return ``(wav_path, metadata_path)`` for a frozen stem in ``cache_dir``."""
    safe = _sanitize_track_name(track_name)
    short = fingerprint[:16]
    stem = f"{safe}.{mode}.{short}"
    return cache_dir / f"{stem}.wav", cache_dir / f"{stem}.json"


def _atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}-",
        suffix=target_path.suffix or ".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if target_path.exists():
            tmp_path.chmod(stat.S_IMODE(target_path.stat().st_mode))
        tmp_path.replace(target_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def save_cached_freeze(
    cache_dir: Path,
    track_name: str,
    mode: FreezeMode,
    fingerprint: str,
    audio: AudioBuffer,
    *,
    bpm: float,
    bars: float,
    beats_per_bar: int,
) -> tuple[Path, Path]:
    """Atomically write a float32 WAV frozen stem and its JSON metadata sidecar."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path, meta_path = cache_paths_for(cache_dir, track_name, mode, fingerprint)

    # Atomic WAV write (float32 lossless)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{wav_path.stem}-",
        suffix=".wav",
        dir=str(cache_dir),
    )
    os.close(tmp_fd)
    tmp_wav = Path(tmp_name)
    try:
        audio.save_wav(tmp_wav, subtype="FLOAT", clip_guard="none", dither="none")
        if wav_path.exists():
            tmp_wav.chmod(stat.S_IMODE(wav_path.stat().st_mode))
        tmp_wav.replace(wav_path)
    finally:
        tmp_wav.unlink(missing_ok=True)

    metadata = {
        "version": FREEZE_CACHE_VERSION,
        "track_name": track_name,
        "mode": mode,
        "fingerprint": fingerprint,
        "num_samples": int(audio.num_samples),
        "sample_rate": int(audio.sample_rate),
        "bpm": float(bpm),
        "bars": float(bars),
        "beats_per_bar": int(beats_per_bar),
        "wav_file": wav_path.name,
    }
    _atomic_write_bytes(
        meta_path,
        (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode(),
    )
    return wav_path, meta_path


def load_cached_freeze(
    cache_dir: Path,
    track_name: str,
    mode: FreezeMode,
    fingerprint: str,
    expected_samples: int,
) -> tuple[AudioBuffer, Path, Path] | None:
    """Load and validate a disk-cached frozen stem if present and matching."""
    wav_path, meta_path = cache_paths_for(cache_dir, track_name, mode, fingerprint)
    if not wav_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    if (
        meta.get("version") != FREEZE_CACHE_VERSION
        or meta.get("mode") != mode
        or meta.get("fingerprint") != fingerprint
        or meta.get("num_samples") != int(expected_samples)
        or meta.get("sample_rate") != SAMPLE_RATE
    ):
        return None
    try:
        audio = AudioBuffer.load_wav(wav_path)
    except (OSError, ValueError, sf.LibsndfileError):
        return None
    if audio.num_samples != int(expected_samples):
        return None
    return audio, wav_path, meta_path


def slice_frozen_buffer(
    buf: AudioBuffer,
    render_start_sample: int,
    window_total_samples: int,
) -> AudioBuffer:
    """Slice a full-session frozen buffer into a preview window of exact length."""
    if window_total_samples <= 0:
        return AudioBuffer.silence(0)
    out = np.zeros((2, int(window_total_samples)), dtype=np.float32)
    rel_offset = -int(render_start_sample)
    if rel_offset < window_total_samples and rel_offset + buf.num_samples > 0:
        src_start = max(0, -rel_offset)
        dst_start = max(0, rel_offset)
        count = min(buf.num_samples - src_start, window_total_samples - dst_start)
        if count > 0:
            out[:, dst_start : dst_start + count] = buf.data[
                :, src_start : src_start + count
            ]
    return AudioBuffer(out)


__all__ = [
    "FREEZE_CACHE_VERSION",
    "VALID_FREEZE_MODES",
    "FreezeMode",
    "FreezeSerializationError",
    "TrackFreezeState",
    "cache_paths_for",
    "load_cached_freeze",
    "save_cached_freeze",
    "serialize_clip",
    "serialize_instrument_state",
    "serialize_midi_fx",
    "slice_frozen_buffer",
    "validate_freeze_mode",
]
