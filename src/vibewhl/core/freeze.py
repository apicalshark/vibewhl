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
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

FreezeMode = Literal["source_only", "pre_fader"]
VALID_FREEZE_MODES: tuple[FreezeMode, ...] = ("source_only", "pre_fader")
FREEZE_CACHE_VERSION = 3

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_FILE_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks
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


def _hash_file_content(
    path: Path,
    *,
    chunk_size: int = _FILE_HASH_CHUNK_BYTES,
) -> dict[str, Any]:
    """Compute a streaming SHA-256 content hash and byte size for ``path``."""
    hasher = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
    return {
        "size": total_bytes,
        "sha256": hasher.hexdigest(),
    }


def _serialize_path(path: Path) -> dict[str, Any]:
    """Serialize a filesystem ``Path`` with streaming content SHA-256 + size when readable."""
    if path.exists() and path.is_file():
        return {"path": str(path), **_hash_file_content(path)}
    return {"path": str(path)}


def _hash_audio_buffer(buf: AudioBuffer | None) -> dict[str, Any] | None:
    if buf is None:
        return None
    arr = np.ascontiguousarray(buf.data, dtype=np.float32)
    return {
        "shape": list(arr.shape),
        "sample_rate": int(buf.sample_rate),
        "sha256": _hash_bytes(arr.tobytes()),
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


def _serialize_value(value: Any, *, _depth: int = 0) -> Any:
    """Deterministically serialize an arbitrary Python/DSP value for freeze hashing.

    Inspects dataclass fields and public ``__dict__`` attributes before falling back
    to ``callable(value)`` so callable stateful objects such as ``LFO`` and
    ``MacroKnob`` include all parameters. Never falls back to ``repr(value)`` so
    heap addresses (``0x...``) can never leak into fingerprints.
    """
    if _depth > 6:
        return {"type": _qualified_type_name(value), "truncated": True}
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
            "ndarray_sha256": _hash_bytes(arr.tobytes()),
        }
    if isinstance(value, Mapping):
        return {
            str(k): _serialize_value(v, _depth=_depth + 1)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_serialize_value(v, _depth=_depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            [_serialize_value(v, _depth=_depth + 1) for v in value],
            key=lambda item: json.dumps(item, sort_keys=True),
        )

    # Inspect dataclass instances before callable() so callable dataclasses (e.g. LFO)
    # include all public parameters rather than collapsing to their class name.
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        dc_fields: dict[str, Any] = {}
        for f in sorted(dataclasses.fields(value), key=lambda item: item.name):
            if _is_ignored_field_name(f.name):
                continue
            dc_fields[f.name] = _serialize_value(
                getattr(value, f.name), _depth=_depth + 1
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
                dc_fields[ks] = _serialize_value(v, _depth=_depth + 1)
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
            fields[ks] = _serialize_value(v, _depth=_depth + 1)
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
                    getattr(value, slot), _depth=_depth + 1
                )
    return {
        "type": _qualified_type_name(value),
        "fields": dict(sorted(slot_fields.items())),
    }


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
        "details": _serialize_value(details),
    }
    try:
        raw_vars = vars(inst)
    except TypeError:
        raw_vars = {}
    attrs: dict[str, Any] = {}
    for k, v in sorted(raw_vars.items()):
        if _is_ignored_field_name(k):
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
            p = Path(p_val)
            if p.exists() and p.is_file():
                payload[f"{path_attr}_content"] = _hash_file_content(p)
    return payload


def serialize_clip(clip: Any) -> dict[str, Any]:
    """Serialize a ``PatternClip``, ``AudioClip``, or ``AutomationClip`` for freeze hashing."""
    from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip

    base: dict[str, Any] = {
        "type": type(clip).__name__,
        "start_beat": _serialize_value(getattr(clip, "start_beat", 0.0)),
        "length_beats": _serialize_value(getattr(clip, "length_beats", None)),
        "mute": bool(getattr(clip, "mute", False)),
    }
    if isinstance(clip, PatternClip):
        pat = clip.pattern

        def _serialize_note(n: Any) -> dict[str, Any]:
            return {
                "pitch": int(n.pitch),
                "start_beat": _serialize_value(n.start_beat),
                "duration_beats": _serialize_value(n.duration_beats),
                "velocity": int(n.velocity),
                "channel": int(getattr(n, "channel", 0)),
                "fine_pitch_cents": _serialize_value(
                    getattr(n, "fine_pitch_cents", 0.0)
                ),
                "pan": _serialize_value(getattr(n, "pan", 0.0)),
                "slide": bool(getattr(n, "slide", False)),
                "porta": bool(getattr(n, "porta", False)),
                "chance": _serialize_value(getattr(n, "chance", 1.0)),
                "velocity_range": int(getattr(n, "velocity_range", 0)),
                "mod_x": _serialize_value(getattr(n, "mod_x", 0.5)),
                "mod_y": _serialize_value(getattr(n, "mod_y", 0.5)),
                "expression": _serialize_value(getattr(n, "expression", None)),
            }

        pat_tracks = getattr(pat, "tracks", None) or {}
        base.update(
            {
                "offset_beats": _serialize_value(getattr(clip, "offset_beats", 0.0)),
                "follow_chords": bool(getattr(clip, "follow_chords", False)),
                "follow_key": bool(getattr(clip, "follow_key", False)),
                "key_mode": str(getattr(clip, "key_mode", "snap")),
                "loop": bool(getattr(clip, "loop", False)),
                "transpose": int(getattr(clip, "transpose", 0)),
                "velocity_scale": _serialize_value(
                    getattr(clip, "velocity_scale", 1.0)
                ),
                "gain_db": _serialize_value(getattr(clip, "gain_db", 0.0)),
                "seed": int(getattr(clip, "seed", 0)),
                "track_lane": _serialize_value(getattr(clip, "track_lane", None)),
                "groove": _serialize_value(getattr(clip, "groove", None)),
                "groove_amount": _serialize_value(getattr(clip, "groove_amount", 1.0)),
                "groove_quantize": _serialize_value(
                    getattr(clip, "groove_quantize", 0.0)
                ),
                "midi_fx": serialize_midi_fx(getattr(clip, "midi_fx", None)),
                "pattern_length_beats": _serialize_value(
                    getattr(pat, "length_beats", None)
                ),
                "notes": [_serialize_note(n) for n in getattr(pat, "notes", [])],
                "tracks": {
                    str(lane): [_serialize_note(n) for n in lane_notes]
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
            }
        )
    elif isinstance(clip, AudioClip):
        source = getattr(clip, "source", None)
        if isinstance(source, str) and Path(source).is_file():
            source_serialized: Any = _serialize_path(Path(source))
        elif isinstance(source, Path):
            source_serialized = _serialize_path(source)
        elif isinstance(source, AudioBuffer):
            source_serialized = _hash_audio_buffer(source)
        else:
            source_serialized = _serialize_value(source)
        base.update(
            {
                "trim_start_sec": _serialize_value(
                    getattr(clip, "trim_start_sec", 0.0)
                ),
                "trim_end_sec": _serialize_value(getattr(clip, "trim_end_sec", None)),
                "gain_db": _serialize_value(getattr(clip, "gain_db", 0.0)),
                "pan": _serialize_value(getattr(clip, "pan", 0.0)),
                "fade_in_ms": _serialize_value(getattr(clip, "fade_in_ms", 2.0)),
                "fade_out_ms": _serialize_value(getattr(clip, "fade_out_ms", 4.0)),
                "declick": bool(getattr(clip, "declick", True)),
                "fade_curve": _serialize_value(getattr(clip, "fade_curve", "cosine")),
                "stretch_rate": _serialize_value(getattr(clip, "stretch_rate", 1.0)),
                "reverse": bool(getattr(clip, "reverse", False)),
                "loop": bool(getattr(clip, "loop", False)),
                "loop_start_beats": _serialize_value(
                    getattr(clip, "loop_start_beats", None)
                ),
                "loop_end_beats": _serialize_value(
                    getattr(clip, "loop_end_beats", None)
                ),
                "loop_crossfade_ms": _serialize_value(
                    getattr(clip, "loop_crossfade_ms", 2.0)
                ),
                "pitch_semitones": _serialize_value(
                    getattr(clip, "pitch_semitones", 0.0)
                ),
                "source_bpm": _serialize_value(getattr(clip, "source_bpm", None)),
                "tempo_sync": bool(getattr(clip, "tempo_sync", False)),
                "beat_warp_markers": _serialize_value(
                    getattr(clip, "beat_warp_markers", None)
                ),
                "follow_tempo": bool(getattr(clip, "follow_tempo", False)),
                "warp_mode": _serialize_value(getattr(clip, "warp_mode", "complex")),
                "warp_markers": _serialize_value(getattr(clip, "warp_markers", None)),
                "warp_units": _serialize_value(getattr(clip, "warp_units", "seconds")),
                "transpose_semitones": _serialize_value(
                    getattr(clip, "transpose_semitones", 0.0)
                ),
                "detune_cents": _serialize_value(getattr(clip, "detune_cents", 0.0)),
                "formant_shift": _serialize_value(getattr(clip, "formant_shift", None)),
                "fx": _serialize_value(getattr(clip, "fx", None)),
                "fx_tail_sec": _serialize_value(getattr(clip, "fx_tail_sec", 0.0)),
                "gain_envelope": _serialize_value(getattr(clip, "gain_envelope", None)),
                "pan_envelope": _serialize_value(getattr(clip, "pan_envelope", None)),
                "source": source_serialized,
            }
        )
    elif isinstance(clip, AutomationClip):
        lane = getattr(clip, "lane", None)
        base.update(
            {
                "target": str(getattr(clip, "target", "")),
                "curve": getattr(lane, "curve", None),
                "points": [
                    {
                        "beat": _serialize_value(p.beat),
                        "value": _serialize_value(p.value),
                    }
                    for p in getattr(lane, "points", [])
                ],
            }
        )
    return base


def serialize_midi_fx(chain: Any) -> list[dict[str, Any]] | None:
    """Serialize a ``MidiFXChain`` for freeze hashing."""
    if chain is None:
        return None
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
        os.replace(tmp_path, target_path)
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
        os.replace(tmp_wav, wav_path)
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
