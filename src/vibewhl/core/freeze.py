"""Track freeze state, deterministic source fingerprinting, and atomic disk stem cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import soundfile as sf

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session, Track

FreezeMode = Literal["source_only", "pre_fader"]
VALID_FREEZE_MODES: tuple[FreezeMode, ...] = ("source_only", "pre_fader")
FREEZE_CACHE_VERSION = 1

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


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


def _hash_audio_buffer(buf: AudioBuffer | None) -> dict[str, Any] | None:
    if buf is None:
        return None
    arr = np.ascontiguousarray(buf.data, dtype=np.float32)
    return {
        "shape": list(arr.shape),
        "sample_rate": int(buf.sample_rate),
        "sha256": _hash_bytes(arr.tobytes()),
    }


def _serialize_value(value: Any, *, _depth: int = 0) -> Any:
    if _depth > 6:
        return repr(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not np.isfinite(fval):
            return str(fval)
        return round(fval, 9)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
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
    if callable(value):
        return {
            "callable_module": getattr(value, "__module__", ""),
            "callable_qualname": getattr(
                value, "__qualname__", getattr(value, "__name__", type(value).__name__)
            ),
        }
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value),
    }


def _serialize_instrument(session: Session, track: Track) -> dict[str, Any] | None:
    inst = track.instrument
    if inst is None:
        return None
    details: dict[str, Any] = {
        "module": type(inst).__module__,
        "class": type(inst).__qualname__,
        "details": session._instrument_details(track),
    }
    # Capture public scalar/config attributes (e.g. custom or parameterized synths).
    try:
        raw_vars = vars(inst)
    except TypeError:
        raw_vars = {}
    _ignored_counter_names = {
        "calls",
        "count",
        "render_count",
        "call_count",
        "render_calls",
        "invocations",
    }
    attrs: dict[str, Any] = {}
    for k, v in sorted(raw_vars.items()):
        if k.startswith("_"):
            continue
        if k in _ignored_counter_names or k.endswith(
            ("_count", "_calls", "_invocations")
        ):
            continue
        if isinstance(
            v, (bool, int, float, str, Path, np.integer, np.floating, AudioBuffer)
        ) or (isinstance(v, (Mapping, list, tuple)) and len(v) <= 256):
            attrs[k] = _serialize_value(v)
    if attrs:
        details["attrs"] = attrs

    for path_attr in ("sf2_path", "sfz_path", "sample_path", "path"):
        p_val = getattr(inst, path_attr, None)
        if isinstance(p_val, (str, Path)):
            p = Path(p_val)
            if p.exists() and p.is_file():
                st = p.stat()
                details[f"{path_attr}_stat"] = {
                    "size": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                }
    return details


def _serialize_clip(clip: Any) -> dict[str, Any]:
    from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip

    base: dict[str, Any] = {
        "type": type(clip).__name__,
        "start_beat": _serialize_value(getattr(clip, "start_beat", 0.0)),
        "length_beats": _serialize_value(getattr(clip, "length_beats", None)),
        "mute": bool(getattr(clip, "mute", False)),
    }
    if isinstance(clip, PatternClip):
        pat = clip.pattern
        base.update(
            {
                "offset_beats": _serialize_value(getattr(clip, "offset_beats", 0.0)),
                "follow_chords": bool(getattr(clip, "follow_chords", False)),
                "loop": bool(getattr(clip, "loop", False)),
                "transpose": int(getattr(clip, "transpose", 0)),
                "velocity_scale": _serialize_value(
                    getattr(clip, "velocity_scale", 1.0)
                ),
                "pattern_length_beats": _serialize_value(
                    getattr(pat, "length_beats", None)
                ),
                "notes": [
                    {
                        "pitch": int(n.pitch),
                        "start_beat": _serialize_value(n.start_beat),
                        "duration_beats": _serialize_value(n.duration_beats),
                        "velocity": int(n.velocity),
                        "channel": int(getattr(n, "channel", 0)),
                    }
                    for n in getattr(pat, "notes", [])
                ],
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
                        "value": _serialize_value(getattr(b, "value", 0)),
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
        base.update(
            {
                "offset_beats": _serialize_value(getattr(clip, "offset_beats", 0.0)),
                "gain_db": _serialize_value(getattr(clip, "gain_db", 0.0)),
                "fade_in_beats": _serialize_value(getattr(clip, "fade_in_beats", 0.0)),
                "fade_out_beats": _serialize_value(
                    getattr(clip, "fade_out_beats", 0.0)
                ),
                "audio": _hash_audio_buffer(getattr(clip, "audio", None)),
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


def _serialize_fx_chain(session: Session, chain: Any) -> dict[str, Any] | None:
    if chain is None:
        return None
    return {
        "stages": session._fx_stage_names(chain),
        "details": _serialize_value(session._fx_stage_details(chain)),
    }


def _serialize_midi_fx(chain: Any) -> list[dict[str, Any]] | None:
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


def timeline_signature(session: Session) -> str:
    """Compute a deterministic SHA-256 signature of session timeline & tuning state."""
    tl = session.timeline
    meter_changes = (
        [
            {
                "bar": int(mc.bar),
                "numerator": int(mc.numerator),
                "denominator": int(mc.denominator),
                "beats_per_bar": _serialize_value(float(mc.beats_per_bar)),
                "accent_grouping": list(mc.accent_grouping)
                if mc.accent_grouping is not None
                else None,
            }
            for mc in tl.meter_map.changes
        ]
        if tl.meter_map is not None
        else []
    )
    payload = {
        "version": FREEZE_CACHE_VERSION,
        "sample_rate": SAMPLE_RATE,
        "bpm": _serialize_value(session.bpm),
        "bars": _serialize_value(session.bars),
        "beats_per_bar": int(session.beats_per_bar),
        "total_samples": int(session.total_samples),
        "tempo_points": [
            [_serialize_value(p[0]), _serialize_value(p[1])]
            for p in session.tempo_points
        ],
        "meter_map": meter_changes,
        "tuning": _serialize_value(
            session._tuning_for_inspect(
                session.tuning if session.tuning is not None else session.tuning_system
            )
        ),
    }
    return _hash_json(payload)


def track_freeze_fingerprint(
    session: Session,
    track: Track,
    mode: FreezeMode,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for a track's frozen audio."""
    from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip

    clips = session._merged_clips(track)
    source_clips = [
        _serialize_clip(c) for c in clips if isinstance(c, (PatternClip, AudioClip))
    ]
    uses_chords = bool(track.follow_chords) or any(
        isinstance(c, PatternClip) and bool(c.follow_chords) for c in clips
    )
    chord_lane = (
        [
            {
                "start_beat": _serialize_value(b.start_beat),
                "duration_beats": _serialize_value(b.duration_beats),
                "chord": b.chord.symbol if hasattr(b.chord, "symbol") else str(b.chord),
            }
            for b in session.playlist.chord_lane.blocks
        ]
        if uses_chords
        else []
    )
    muted_sections = [
        {
            "start_beat": _serialize_value(s.start_beat),
            "length_beats": _serialize_value(s.length_beats),
            "mute": bool(s.mute),
        }
        for s in session.playlist.sections.sections
        if s.mute
    ]

    # Collect modulation routes relevant to the frozen boundary.
    relevant_categories = (
        {"synth"} if mode == "source_only" else {"synth", "trim_db", "gain_db", "fx"}
    )
    relevant_mods: list[dict[str, Any]] = []
    for ctx_kind, ctx_owner, route in session._collect_modulation_entries(
        session.timeline
    ):
        if not route.enabled:
            continue
        try:
            okind, owner, cat, extra = session._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
            )
        except ValueError:
            continue
        if okind == "track" and owner == track.name and cat in relevant_categories:
            relevant_mods.append(
                {
                    "target": route.target,
                    "category": cat,
                    "extra": _serialize_value(extra),
                    "source": _serialize_value(route.source),
                    "depth": _serialize_value(route.depth),
                    "base": _serialize_value(route.base),
                    "mode": route.mode,
                    "min_value": _serialize_value(route.min_value),
                    "max_value": _serialize_value(route.max_value),
                    "trigger": _serialize_value(route.trigger),
                    "trigger_tap": route.trigger_tap,
                }
            )

    relevant_auto_clips = [
        _serialize_clip(c) for c in clips if isinstance(c, AutomationClip)
    ]

    payload: dict[str, Any] = {
        "version": FREEZE_CACHE_VERSION,
        "mode": mode,
        "timeline_signature": timeline_signature(session),
        "audio": _hash_audio_buffer(track.audio),
        "offset_samples": int(track.offset_samples),
        "instrument": _serialize_instrument(session, track),
        "follow_chords": bool(track.follow_chords),
        "chord_lane": chord_lane,
        "muted_sections": muted_sections,
        "midi_fx": _serialize_midi_fx(track.midi_fx),
        "clips": source_clips,
        "modulations": relevant_mods,
    }
    if mode == "pre_fader":
        payload.update(
            {
                "trim_db": _serialize_value(track.trim_db),
                "phase_invert": bool(track.phase_invert),
                "fx": _serialize_fx_chain(session, track.fx),
                "automation_clips": relevant_auto_clips,
            }
        )
    return _hash_json(payload)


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


def find_unfrozen_pre_fader_trigger_deps(
    session: Session,
    track_name: str,
) -> list[str]:
    """Return unfrozen upstream track names referenced by ``track_name``'s pre-fader FX/trim modulations."""
    unfrozen: list[str] = []
    seen: set[str] = set()
    tl = session.timeline
    for ctx_kind, ctx_owner, route in session._collect_modulation_entries(tl):
        if not route.enabled or route.trigger is None:
            continue
        try:
            okind, owner, cat, _ = session._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
            )
        except ValueError:
            continue
        if (
            okind != "track"
            or owner != track_name
            or cat not in ("fx", "trim_db", "gain_db")
        ):
            continue
        kind, val = session._parse_trigger_spec(
            route.trigger, trigger_tap=route.trigger_tap
        )
        if kind in ("pre_fx", "post_fx"):
            trig_track_name = str(val)
            if (
                trig_track_name != track_name
                and trig_track_name in session.tracks
                and not session.tracks[trig_track_name].is_frozen
                and trig_track_name not in seen
            ):
                seen.add(trig_track_name)
                unfrozen.append(trig_track_name)
    return unfrozen


def prune_track_modulations(
    session: Session,
    track_name: str,
    categories: Sequence[str],
) -> None:
    """Remove modulation routes targeting ``track_name`` in the given categories."""
    cat_set = set(categories)
    tl = session.timeline

    def _keep(
        routes: list[Any],
        *,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
    ) -> list[Any]:
        kept: list[Any] = []
        for r in routes:
            try:
                okind, owner, cat, _ = session._resolve_target(
                    r.target,
                    default_owner_kind=default_owner_kind,
                    default_owner=default_owner,
                )
            except ValueError:
                kept.append(r)
                continue
            if okind == "track" and owner == track_name and cat in cat_set:
                continue
            kept.append(r)
        return kept

    _ = tl  # timeline not required for target resolution
    session.modulations = _keep(session.modulations)
    for tname, t in session.tracks.items():
        t.modulations = _keep(
            t.modulations, default_owner_kind="track", default_owner=tname
        )
    for bname, b in session.buses.items():
        b.modulations = _keep(
            b.modulations, default_owner_kind="bus", default_owner=bname
        )
