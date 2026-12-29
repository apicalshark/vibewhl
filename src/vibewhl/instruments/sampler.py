"""Sample playback, Multi-Zone Sampler, and Beat Slicer instruments."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import soxr

from vibewhl.core._asset_resolver import (
    AssetReference,
    looks_like_filesystem_path,
    resolve_asset_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (  # noqa: F401
    VALID_WARP_MODES,
    WarpMode,
    _varispeed_stretch,
    adsr_envelope,
    time_stretch,
)
from vibewhl.core.params import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.core.warp import (
    detect_onsets_cached,
    pitch_shift_buffer,
    time_stretch_buffer,
    validate_warp_mode,
)
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz
from vibewhl.instruments.protocol import (
    ChannelMidiCache,
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_block_lowpass,
    apply_note_expression_post,
    build_note_glide_semitones,
    extend_for_sustain,
    max_sustain_end_seconds,
    resolve_render_timeline,
)
from vibewhl.instruments.sfz import (
    _apply_pitch_bend_resample,
    _apply_sfz_filter,
)

if TYPE_CHECKING:
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.presets import Preset
    from vibewhl.theory.groove import GrooveTemplate

_RUBBERBAND_WARP_PRESETS: dict[str, dict[str, Any]] = {
    "beats": {
        "transient_mode": "crisp",
        "transient_detector": "percussive",
        "use_long_fft_window": False,
        "retain_phase_continuity": True,
        "preserve_formants": False,
    },
    "tones": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "use_long_fft_window": True,
        "retain_phase_continuity": True,
        "preserve_formants": True,
    },
    "texture": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "use_long_fft_window": True,
        "retain_phase_continuity": False,
        "preserve_formants": False,
    },
    "complex": {
        "transient_mode": "mixed",
        "transient_detector": "compound",
        "use_long_fft_window": None,
        "retain_phase_continuity": True,
        "preserve_formants": True,
    },
}


def reverse_buffer(buf: AudioBuffer) -> AudioBuffer:
    """Return a time-reversed copy of `buf` (built-in `reverseBuffer`)."""
    return buf.reverse()


def _resolve_audio_path_if_exists(source: str | Path | AudioBuffer) -> Path | None:
    """Resolve `source` to an existing local file path when possible, else return None."""
    if isinstance(source, AudioBuffer):
        return None
    from vibewhl.core._hooks import get_asset_resolver_handlers

    resolve_asset, _, _ = get_asset_resolver_handlers()
    resolved = resolve_asset(
        source,
        asset_type="audio",
        source_surface="SampleInstrument",
        must_exist=False,
    )
    if resolved is not None and resolved.is_file():
        return resolved
    return None


def _read_wav_sampler_metadata(
    path: Path | None,
) -> tuple[int | None, tuple[int, int] | None]:
    """Read `(root_note, (loop_start, loop_end))` from WAV `smpl`/`acid` chunks if present."""
    if path is None or path.suffix.lower() not in (".wav", ".wave", ".rf64"):
        return None, None
    from vibewhl.core._wav_chunks import read_wav_riff_chunks

    try:
        chunks = read_wav_riff_chunks(path)
    except OSError:
        return None, None
    if not chunks:
        return None, None

    root_note: int | None = None
    loop_pts: tuple[int, int] | None = None

    smpl = chunks.get("smpl")
    if isinstance(smpl, dict):
        unity = smpl.get("midi_unity_note")
        if isinstance(unity, int) and 0 <= unity <= 127:
            root_note = unity
        loops = smpl.get("loops")
        if isinstance(loops, list) and loops:
            first = loops[0]
            ls = first.get("start_sample")
            le = first.get("end_sample")
            if isinstance(ls, int) and isinstance(le, int) and 0 <= ls < le:
                src_sr = SAMPLE_RATE
                period_ns = smpl.get("sample_period_ns")
                if isinstance(period_ns, int) and period_ns > 0:
                    est_sr = round(1_000_000_000 / period_ns)
                    if 8000 <= est_sr <= 384000:
                        src_sr = est_sr
                else:
                    try:
                        import soundfile as sf

                        src_sr = int(sf.info(str(path)).samplerate)
                    except (OSError, RuntimeError, ValueError):
                        src_sr = SAMPLE_RATE
                if src_sr != SAMPLE_RATE and src_sr > 0:
                    ratio = float(SAMPLE_RATE) / float(src_sr)
                    ls = max(0, round(ls * ratio))
                    le = max(ls + 1, round(le * ratio))
                loop_pts = (ls, le)

    if root_note is None:
        acid = chunks.get("acid")
        if isinstance(acid, dict) and acid.get("root_note_set", True):
            a_root = acid.get("root_note")
            if isinstance(a_root, int) and 0 <= a_root <= 127:
                root_note = a_root

    return root_note, loop_pts


_FILENAME_NOTE_PCS: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}


def _parse_note_from_filename(stem: str) -> int | None:
    """Parse a MIDI note number from a sample filename stem (e.g. `piano_C#3`, `pad_n060`)."""
    import re

    m = re.search(r"(?<![A-Za-z])([A-Ga-g])([#b]?)(-?[0-9])(?![A-Za-z0-9])", stem)
    if m is not None:
        letter = m.group(1).upper()
        acc = m.group(2)
        octave = int(m.group(3))
        pc = _FILENAME_NOTE_PCS[letter] + (
            1 if acc == "#" else (-1 if acc == "b" else 0)
        )
        midi = (octave + 1) * 12 + pc
        if 0 <= midi <= 127:
            return midi

    m_num = re.search(r"(?<![A-Za-z])n(\d{2,3})(?![A-Za-z0-9])", stem)
    if m_num is not None:
        midi = int(m_num.group(1))
        if 0 <= midi <= 127:
            return midi
    return None


def _detect_pitch_yin(
    buf: AudioBuffer,
    *,
    fmin_hz: float = 32.7,
    fmax_hz: float = 2093.0,
) -> int | None:
    """Estimate fundamental MIDI pitch using lazy-imported ``librosa.yin``."""
    import librosa

    if buf.num_samples < 64:
        return None
    mono = (0.5 * (buf.data[0] + buf.data[1])).astype(np.float32, copy=False)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        return None

    # Trim leading near-silence so YIN locks onto the steady pitched body
    above = np.flatnonzero(np.abs(mono) >= peak * 0.05)
    if above.size > 0:
        mono = mono[int(above[0]) :]
    if mono.size < 64:
        return None

    min_win = max(
        256, math.ceil(2.0 * float(buf.sample_rate) / max(1.0, float(fmin_hz)))
    )
    pow2 = 1 << (min_win - 1).bit_length()
    frame_length = min(4096, max(pow2, 2048))
    # Cap analysis window to ~1.0s (at least 2*frame_length) so long stems don't
    # spend seconds running YIN across the entire file.
    max_analysis_samples = max(frame_length * 2, round(1.0 * float(buf.sample_rate)))
    if mono.size > max_analysis_samples:
        mono = mono[:max_analysis_samples]
    if mono.size < frame_length:
        mono = np.pad(mono, (0, frame_length - mono.size))
    hop_length = max(64, frame_length // 4)
    if (
        isinstance(fmin_hz, bool)
        or not isinstance(fmin_hz, (int, float))
        or not math.isfinite(float(fmin_hz))
        or float(fmin_hz) <= 0.0
    ):
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"fmin_hz must be finite and > 0, got {fmin_hz!r}",
            parameter="fmin_hz",
            value=fmin_hz,
        )
    if (
        isinstance(fmax_hz, bool)
        or not isinstance(fmax_hz, (int, float))
        or not math.isfinite(float(fmax_hz))
        or float(fmax_hz) <= float(fmin_hz)
    ):
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"fmax_hz must be finite and > fmin_hz ({fmin_hz}), got {fmax_hz!r}",
            parameter="fmax_hz",
            value=fmax_hz,
        )
    try:
        f0 = librosa.yin(
            mono,
            fmin=float(fmin_hz),
            fmax=float(fmax_hz),
            sr=int(buf.sample_rate),
            frame_length=frame_length,
            hop_length=hop_length,
        )
    except Exception as exc:
        from vibewhl.core.errors import DSPExecutionError, VibewhlError

        if isinstance(exc, VibewhlError):
            raise
        raise DSPExecutionError(
            f"Pitch estimation via librosa.yin failed: {exc}",
            hint="Verify fmin_hz < fmax_hz < sample_rate/2 and that audio is valid float32 PCM.",
        ) from exc
    valid = f0[
        np.isfinite(f0) & (f0 > float(fmin_hz) * 1.02) & (f0 < float(fmax_hz) * 0.98)
    ]
    if valid.size == 0:
        valid = f0[np.isfinite(f0) & (f0 > 0.0)]
    if valid.size == 0:
        return None
    med_hz = float(np.median(valid))
    if med_hz <= 0.0:
        return None
    midi = round(69.0 + 12.0 * math.log2(med_hz / 440.0))
    return int(np.clip(midi, 0, 127))


def _detect_sample_pitch(
    buf: AudioBuffer,
    path: Path | None = None,
    *,
    parse_filename: bool = True,
    use_wav_chunks: bool = True,
    fmin_hz: float = 32.7,
    fmax_hz: float = 2093.0,
) -> tuple[int, tuple[int, int] | None]:
    """Detect `(root_note, loop_points)` via WAV `smpl`/`acid` -> filename -> `librosa.yin`."""
    chunk_root: int | None = None
    loop_pts: tuple[int, int] | None = None
    if use_wav_chunks and path is not None:
        chunk_root, loop_pts = _read_wav_sampler_metadata(path)
    if chunk_root is not None:
        return chunk_root, loop_pts
    if parse_filename and path is not None:
        fn_note = _parse_note_from_filename(path.stem)
        if fn_note is not None:
            return fn_note, loop_pts
    yin_note = _detect_pitch_yin(buf, fmin_hz=fmin_hz, fmax_hz=fmax_hz)
    if yin_note is not None:
        return yin_note, loop_pts
    return 60, loop_pts


def _resolve_audio_source(
    source: str | Path | AudioBuffer,
    *,
    allow_filesystem: bool = True,
) -> AudioBuffer:
    if isinstance(source, AudioBuffer):
        return source
    if allow_filesystem:
        from vibewhl.core._asset_resolver import looks_like_filesystem_path
        from vibewhl.core._hooks import get_asset_resolver_handlers
        from vibewhl.core.errors import AssetNotFoundError

        resolve_asset, _, is_audit = get_asset_resolver_handlers()
        resolved = resolve_asset(
            source,
            asset_type="audio",
            source_surface="SampleInstrument",
            must_exist=False,
        )
        if resolved is not None and resolved.is_file():
            if resolved.suffix.lower() == ".ds":
                from vibewhl.instruments.drumsynth import render_drumsynth

                return render_drumsynth(resolved)
            return AudioBuffer.load_wav(resolved)
        if is_audit() and looks_like_filesystem_path(source):
            return AudioBuffer.silence(256)
    key = str(source)
    from vibewhl.instruments.drum_kit import DRUM_PRESETS, render_drum_preset

    if key in DRUM_PRESETS:
        return render_drum_preset(key)
    from vibewhl.instruments.sample_library import load_sample

    try:
        return load_sample(key)
    except (KeyError, LookupError, FileNotFoundError, ValueError):
        if allow_filesystem:
            from vibewhl.core._asset_resolver import looks_like_filesystem_path
            from vibewhl.core.errors import AssetNotFoundError

            if looks_like_filesystem_path(source):
                raise AssetNotFoundError(
                    f"SampleInstrument asset file not found: '{source}'",
                    path=str(source),
                    hint=(
                        "Check the file path, set VIBEWHL_ASSET_DIRS, or run "
                        "`vibewhl relink` to locate moved assets."
                    ),
                    location="SampleInstrument",
                ) from None
        raise


def _adsr_envelope(
    total_samples: int,
    note_samples: int,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float,
) -> np.ndarray:
    """Compute a click-free ADSR amplitude envelope of length `total_samples`."""
    return adsr_envelope(
        total_samples,
        max(1, note_samples),
        attack_s=attack_s,
        decay_s=decay_s,
        sustain=sustain,
        release_s=release_s,
        decay_curve="linear",
        release_curve="power",
    )


def _apply_declick_fadeout(seg: np.ndarray, max_fade: int = 96) -> None:
    """Apply a short in-place raised-cosine fade-out to prevent truncation clicks."""
    n = seg.shape[1]
    f = min(max_fade, n // 4)
    if f > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
        seg[:, -f:] *= ramp[np.newaxis, :]


def _loop_with_crossfade(
    src: np.ndarray,
    target_len: int,
    *,
    loop_start: int = 0,
    loop_end: int | None = None,
    crossfade_samples: int = 0,
) -> np.ndarray:
    """Loop stereo `(2, N)` array to `target_len` with equal-power sine/cosine boundary crossfades."""
    from vibewhl.core.dsp import loop_with_crossfade

    return loop_with_crossfade(
        src,
        target_len,
        loop_start=loop_start,
        loop_end=loop_end,
        crossfade_samples=crossfade_samples,
    )


def _eval_note_expression_curve(
    points: Sequence[tuple[float, float]] | None,
    note_start_beat: float,
    start_idx: int,
    voice_len: int,
    tl: Timeline,
    *,
    clip_range: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Interpolate a per-note `(beat_offset, value)` expression curve over `[0, voice_len)`."""
    if not points or voice_len <= 0:
        return None
    sorted_pts = sorted(points, key=lambda pt: pt[0])
    xs = np.array(
        [
            tl.beats_to_samples(note_start_beat + float(b_off)) - start_idx
            for b_off, _ in sorted_pts
        ],
        dtype=np.float64,
    )
    ys = np.array([float(val) for _, val in sorted_pts], dtype=np.float64)
    if clip_range is not None:
        ys = np.clip(ys, clip_range[0], clip_range[1])
    idx = np.arange(voice_len, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def _cc10_to_pan(cc10_seg: np.ndarray) -> np.ndarray:
    """Map normalized MIDI CC10 (`0..1`, center `64/127`) to `[-1.0, 1.0]` stereo pan."""
    return np.clip((cc10_seg.astype(np.float32) * 127.0 - 64.0) / 63.0, -1.0, 1.0)


def _apply_equal_power_pan(voice: np.ndarray, pan: float | np.ndarray) -> None:
    """Apply constant-power stereo panning in-place to `(2, N)` float32 `voice`."""
    if isinstance(pan, np.ndarray):
        p_norm = np.clip(pan, -1.0, 1.0).astype(np.float32, copy=False)
        if float(np.max(np.abs(p_norm))) <= 1e-3:
            return
        angle = (p_norm + 1.0) * (np.pi / 4.0)
        sqrt2 = np.float32(math.sqrt(2.0))
        voice[0] *= np.cos(angle) * sqrt2
        voice[1] *= np.sin(angle) * sqrt2
    else:
        if abs(pan) <= 1e-3:
            return
        p_norm_f = float(np.clip(pan, -1.0, 1.0))
        angle_f = (p_norm_f + 1.0) * (np.pi / 4.0)
        voice[0] *= float(np.cos(angle_f)) * math.sqrt(2.0)
        voice[1] *= float(np.sin(angle_f)) * math.sqrt(2.0)


def _pitch_resample_stereo(
    stereo: np.ndarray,
    semitones: float,
    *,
    max_output_frames: int | None = None,
) -> np.ndarray:
    """Resample `(2, N)` float32 stereo audio by `semitones` using soxr VHQ float rates."""
    if abs(semitones) < 1e-4 or stereo.shape[1] == 0:
        return stereo
    ratio = float(2.0 ** (semitones / 12.0))
    src = stereo
    if max_output_frames is not None and max_output_frames > 0:
        in_need = math.ceil(max_output_frames * ratio) + 256
        if in_need < src.shape[1]:
            src = src[:, :in_need]
    # Resample from effective rate `SAMPLE_RATE * ratio` to `SAMPLE_RATE` -> plays faster (higher pitch)
    src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
    pitched_fc = soxr.resample(
        np.ascontiguousarray(src.T), src_rate, float(SAMPLE_RATE), quality="VHQ"
    )
    return np.ascontiguousarray(pitched_fc.T, dtype=np.float32)


def _apply_voice_filter(
    voice: np.ndarray,
    *,
    note_n: int,
    filter_type: str,
    cutoff_hz: float | None,
    resonance_db: float,
    flt_env_amount: float,
    flt_attack_s: float,
    flt_decay_s: float,
    flt_sustain: float,
    flt_release_s: float,
    cc74_seg: np.ndarray | None,
    timbre_seg: np.ndarray | None = None,
) -> np.ndarray:
    """Apply optional multi-mode filter with filter ADSR envelope, CC74, and per-note timbre modulation."""
    has_env = abs(flt_env_amount) > 1e-4
    has_cc74 = cc74_seg is not None
    has_timbre = timbre_seg is not None
    if cutoff_hz is None and not has_env and not has_cc74 and not has_timbre:
        return voice

    voice_len = voice.shape[1]
    if cutoff_hz is None and has_timbre and timbre_seg is not None and not has_env:
        fc_curve = 250.0 * np.power(
            18000.0 / 250.0, np.clip(timbre_seg.astype(np.float64), 0.0, 1.0)
        )
    else:
        base_fc = float(cutoff_hz) if cutoff_hz is not None else 18000.0
        fc_curve = np.full(voice_len, base_fc, dtype=np.float64)
        if has_timbre and timbre_seg is not None:
            fc_curve = fc_curve * np.power(
                2.0, (np.clip(timbre_seg.astype(np.float64), 0.0, 1.0) - 0.5) * 4.0
            )

    if has_env:
        flt_env = _adsr_envelope(
            voice_len,
            note_n,
            flt_attack_s,
            flt_decay_s,
            flt_sustain,
            flt_release_s,
        ).astype(np.float64)
        if abs(flt_env_amount) <= 10.0:
            fc_curve = fc_curve * np.power(2.0, flt_env_amount * flt_env)
        else:
            fc_curve = fc_curve + flt_env_amount * flt_env

    if has_cc74 and cc74_seg is not None:
        fc_curve = fc_curve * np.power(2.0, (cc74_seg.astype(np.float64) - 0.5) * 4.0)

    fc_curve = np.clip(fc_curve, 25.0, SAMPLE_RATE * 0.45)
    return _apply_sfz_filter(
        voice,
        fil_type=filter_type,
        cutoff_hz=float(fc_curve[0]),
        resonance_db=resonance_db,
        cutoff_curve_hz=fc_curve,
    )


def _render_sampler_voice(
    src: np.ndarray,
    *,
    start_idx: int,
    end_idx: int,
    total_samples: int,
    ratio: float,
    velocity: int,
    pan: float,
    one_shot: bool,
    loop: bool,
    loop_start: int | None,
    loop_end: int | None,
    loop_crossfade_samples: int,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float,
    filter_type: str,
    cutoff_hz: float | None,
    resonance_db: float,
    flt_env_amount: float,
    flt_attack_s: float,
    flt_decay_s: float,
    flt_sustain: float,
    flt_release_s: float,
    sustain_downs: Sequence[int],
    sustain_ups: Sequence[int],
    pb_curve: np.ndarray | None,
    pb_min_ratio: float,
    cc74_full: np.ndarray | None,
    cc11_full: np.ndarray | None,
    cc7_full: np.ndarray | None = None,
    cc10_full: np.ndarray | None = None,
    expr: Any | None = None,
    note_start_beat: float = 0.0,
    tl: Timeline | None = None,
    gain_db: float = 0.0,
    note: NoteEvent | None = None,
    prev_pitch: float | None = None,
) -> np.ndarray | None:
    """Render a single pitched sampler voice with sustain, loop crossfade, pitch bend, ADSR, filter, expression, CC7/10/11/74, and pan."""
    src_len = src.shape[1]
    if not one_shot:
        end_idx = extend_for_sustain(end_idx, sustain_downs, sustain_ups, total_samples)
    note_n = max(1, end_idx - start_idx)
    rel_n = round(release_s * SAMPLE_RATE)

    expr_pitch_pts = expr.pitch if expr is not None and expr.pitch else None
    has_glide = (
        note is not None
        and prev_pitch is not None
        and (note.slide or note.porta)
        and abs(float(prev_pitch) - float(note.pitch)) > 1e-4
    )
    eff_min_ratio = pb_min_ratio
    if expr_pitch_pts:
        min_expr_cents = min(float(c) for _, c in expr_pitch_pts)
        eff_min_ratio = min(eff_min_ratio, float(2.0 ** (min_expr_cents / 1200.0)))
    if has_glide and note is not None and prev_pitch is not None:
        glide_delta = float(prev_pitch) - float(note.pitch)
        if glide_delta < 0.0:
            eff_min_ratio = min(eff_min_ratio, float(2.0 ** (glide_delta / 12.0)))

    max_frames = total_samples - start_idx
    if one_shot:
        voice_len = (
            min(max_frames, math.ceil(src_len / max(1e-6, eff_min_ratio)) + 2)
            if (pb_curve is not None or expr_pitch_pts or has_glide)
            else min(src_len, max_frames)
        )
    else:
        voice_len = min(note_n + rel_n, max_frames)
    if voice_len <= 0:
        return None

    pb_seg: np.ndarray | None = (
        pb_curve[start_idx : start_idx + voice_len].copy()
        if pb_curve is not None
        else None
    )
    if expr_pitch_pts and tl is not None:
        expr_pitch_cents = _eval_note_expression_curve(
            expr_pitch_pts, note_start_beat, start_idx, voice_len, tl
        )
        if expr_pitch_cents is not None:
            expr_semis = expr_pitch_cents / np.float32(100.0)
            pb_seg = expr_semis if pb_seg is None else (pb_seg + expr_semis)
    if has_glide and note is not None:
        glide_seg = build_note_glide_semitones(note, prev_pitch, voice_len)
        if glide_seg is not None:
            pb_seg = glide_seg if pb_seg is None else (pb_seg + glide_seg)

    has_pb = (
        pb_seg is not None and pb_seg.size > 0 and float(np.max(np.abs(pb_seg))) > 1e-4
    )

    need_src_len = voice_len
    if has_pb and pb_seg is not None:
        pb_ratios = np.power(2.0, pb_seg.astype(np.float64) / 12.0)
        need_src_len = max(voice_len, math.ceil(float(np.sum(pb_ratios))) + 4)

    if loop:
        ls = round(loop_start / ratio) if loop_start is not None else 0
        le = round(loop_end / ratio) if loop_end is not None else None
        eff_le = src_len if le is None or le <= ls else min(le, src_len)
        if need_src_len > eff_le:
            src_ready = _loop_with_crossfade(
                src,
                need_src_len,
                loop_start=ls,
                loop_end=le,
                crossfade_samples=loop_crossfade_samples,
            )
        else:
            src_ready = src
    else:
        src_ready = src

    if has_pb and pb_seg is not None:
        voice = _apply_pitch_bend_resample(src_ready, pb_seg, voice_len)
        voice_len = voice.shape[1]
    else:
        take = min(voice_len, src_ready.shape[1])
        voice = src_ready[:, :take].copy()
        voice_len = take

    if voice_len <= 0:
        return None

    if not one_shot:
        env = _adsr_envelope(voice_len, note_n, attack_s, decay_s, sustain, release_s)
        voice *= env[np.newaxis, :]
        if voice_len <= note_n and voice_len == max_frames:
            _apply_declick_fadeout(voice)
    elif voice_len < src_len:
        _apply_declick_fadeout(voice)

    timbre_seg = (
        _eval_note_expression_curve(
            expr.timbre,
            note_start_beat,
            start_idx,
            voice_len,
            tl,
            clip_range=(0.0, 1.0),
        )
        if expr is not None and expr.timbre and tl is not None
        else None
    )
    voice = _apply_voice_filter(
        voice,
        note_n=note_n,
        filter_type=filter_type,
        cutoff_hz=cutoff_hz,
        resonance_db=resonance_db,
        flt_env_amount=flt_env_amount,
        flt_attack_s=flt_attack_s,
        flt_decay_s=flt_decay_s,
        flt_sustain=flt_sustain,
        flt_release_s=flt_release_s,
        cc74_seg=cc74_full[start_idx : start_idx + voice_len]
        if cc74_full is not None
        else None,
        timbre_seg=timbre_seg,
    )

    vel_gain = float(np.clip(velocity, 1, 127)) / 127.0
    voice_gain = (
        float(10.0 ** (gain_db / 20.0)) * vel_gain if gain_db != 0.0 else vel_gain
    )
    voice *= voice_gain
    if note is not None:
        mx_off = float(note.mod_x) - 0.5 if abs(float(note.mod_x) - 0.5) > 1e-4 else 0.0
        my_off = float(note.mod_y) - 0.5 if abs(float(note.mod_y) - 0.5) > 1e-4 else 0.0
        if abs(mx_off) > 1e-4 or abs(my_off) > 1e-4:
            voice = apply_note_expression_post(
                voice,
                mod_x_offset=mx_off,
                mod_y_offset=my_off,
                resample_pitch=False,
            )

    if expr is not None and expr.pressure and tl is not None:
        pres_seg = _eval_note_expression_curve(
            expr.pressure,
            note_start_beat,
            start_idx,
            voice_len,
            tl,
            clip_range=(0.0, 1.0),
        )
        if pres_seg is not None:
            voice *= pres_seg[np.newaxis, :]

    if cc7_full is not None:
        voice *= cc7_full[start_idx : start_idx + voice_len][np.newaxis, :]

    if cc11_full is not None:
        voice *= cc11_full[start_idx : start_idx + voice_len][np.newaxis, :]

    if cc10_full is not None:
        pan_curve = np.clip(
            float(pan) + _cc10_to_pan(cc10_full[start_idx : start_idx + voice_len]),
            -1.0,
            1.0,
        )
        _apply_equal_power_pan(voice, pan_curve)
    else:
        _apply_equal_power_pan(voice, float(pan))

    return voice


def _apply_sampler_post_automation(
    out: np.ndarray,
    auto: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Apply post-render gain and block low-pass automation curves to ``(2, N)`` audio."""
    if "gain" in auto:
        out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)
    if "cutoff_hz" in auto:
        out = apply_block_lowpass(out, auto["cutoff_hz"])
    return out


class SampleInstrument(ExpressiveInstrumentMixin):
    """Pitched / one-shot / crossfade-looped audio sampler with filter, CC, pitch bend, and tuning."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        root_note: Annotated[
            int | None,
            Param(
                min=0,
                max=127,
                unit="MIDI note",
                description="Unity-pitch MIDI root note (auto-read from WAV smpl/acid chunks when None, defaulting to 60)",
            ),
        ] = None,
        start_frac: Annotated[
            float,
            Param(
                min=0.0,
                max=0.99,
                unit="ratio",
                description="Normalized sample trim start",
            ),
        ] = 0.0,
        end_frac: Annotated[
            float,
            Param(
                min=0.01,
                max=1.0,
                unit="ratio",
                description="Normalized sample trim end",
            ),
        ] = 1.0,
        reverse: bool = False,
        loop: bool | None = None,
        loop_start: Annotated[
            int | None,
            Param(
                min=0, unit="samples", description="Optional loop start sample index"
            ),
        ] = None,
        loop_end: Annotated[
            int | None,
            Param(min=1, unit="samples", description="Optional loop end sample index"),
        ] = None,
        loop_crossfade_ms: Annotated[
            float,
            Param(min=0.0, unit="ms", description="Loop boundary crossfade duration"),
        ] = 10.0,
        loop_crossfade_samples: Annotated[
            int | None,
            Param(
                min=0,
                unit="samples",
                description="Optional loop crossfade length in samples (overrides loop_crossfade_ms)",
            ),
        ] = None,
        attack_s: Annotated[
            float, Param(min=0.0, unit="s", description="Envelope attack time")
        ] = 0.003,
        decay_s: Annotated[
            float, Param(min=0.0, unit="s", description="Envelope decay time")
        ] = 0.1,
        sustain: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Envelope sustain level"),
        ] = 1.0,
        release_s: Annotated[
            float, Param(min=0.0, unit="s", description="Envelope release time")
        ] = 0.08,
        one_shot: bool = False,
        filter_type: Annotated[
            str,
            Param(
                choices=(
                    "lpf_1p",
                    "hpf_1p",
                    "lpf_2p",
                    "lpf_4p",
                    "hpf_2p",
                    "hpf_4p",
                    "bpf_2p",
                    "brf_2p",
                ),
                description="Voice filter topology",
            ),
        ] = "lpf_2p",
        cutoff_hz: Annotated[
            float | None,
            Param(
                min=25.0,
                max=21600.0,
                unit="Hz",
                description="Optional voice filter cutoff frequency",
            ),
        ] = None,
        resonance_db: Annotated[
            float,
            Param(
                min=0.0, max=24.0, unit="dB", description="Voice filter resonance gain"
            ),
        ] = 0.0,
        flt_env_amount: Annotated[
            float,
            Param(
                min=-10.0,
                max=10.0,
                unit="octaves",
                description="Filter envelope modulation depth",
            ),
        ] = 0.0,
        flt_attack_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope attack time"),
        ] = None,
        flt_decay_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope decay time"),
        ] = None,
        flt_sustain: Annotated[
            float | None,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Filter envelope sustain level",
            ),
        ] = None,
        flt_release_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope release time"),
        ] = None,
        preserve_duration: bool = False,
        formant_shift: float | None = None,
        warp_mode: str = "complex",
        read_wav_metadata: bool = True,
    ) -> None:
        resolved_path = (
            _resolve_audio_path_if_exists(source) if read_wav_metadata else None
        )
        wav_root: int | None = None
        wav_loop: tuple[int, int] | None = None
        if resolved_path is not None:
            wav_root, wav_loop = _read_wav_sampler_metadata(resolved_path)

        buf = _resolve_audio_source(source)
        self.source: str | None = (
            str(source) if isinstance(source, (str, Path)) else None
        )
        self.start_frac = float(np.clip(start_frac, 0.0, 0.99))
        self.end_frac = float(np.clip(end_frac, 0.01, 1.0))
        self.reverse = bool(reverse)
        s_idx = round(self.start_frac * buf.num_samples)
        e_idx = round(self.end_frac * buf.num_samples)
        e_idx = max(s_idx + 1, min(buf.num_samples, e_idx))
        trimmed = AudioBuffer(buf.data[:, s_idx:e_idx].copy())
        self.buffer: AudioBuffer = reverse_buffer(trimmed) if self.reverse else trimmed

        eff_root = (
            int(root_note)
            if root_note is not None
            else (wav_root if wav_root is not None else 60)
        )
        self.root_note = int(np.clip(eff_root, 0, 127))

        eff_loop_start = int(loop_start) if loop_start is not None else None
        eff_loop_end = int(loop_end) if loop_end is not None else None
        has_wav_loop = False
        if (
            eff_loop_start is None
            and eff_loop_end is None
            and wav_loop is not None
            and not self.reverse
        ):
            w_ls = max(0, wav_loop[0] - s_idx)
            w_le = min(self.buffer.num_samples, wav_loop[1] - s_idx)
            if w_le > w_ls:
                eff_loop_start = w_ls
                eff_loop_end = w_le
                has_wav_loop = True

        self.loop = bool(loop) if loop is not None else has_wav_loop
        self.loop_start = eff_loop_start
        self.loop_end = eff_loop_end
        self.loop_crossfade_ms = max(0.0, float(loop_crossfade_ms))
        self.loop_crossfade_samples: int | None = (
            max(0, int(loop_crossfade_samples))
            if loop_crossfade_samples is not None
            else None
        )
        self.attack_s = float(attack_s)
        self.decay_s = float(decay_s)
        self.sustain = float(sustain)
        self.release_s = float(release_s)
        self.one_shot = bool(one_shot)
        self.filter_type = str(filter_type).lower()
        self.cutoff_hz = float(cutoff_hz) if cutoff_hz is not None else None
        self.resonance_db = max(0.0, float(resonance_db))
        self.flt_env_amount = float(flt_env_amount)
        self.flt_attack_s = (
            self.attack_s if flt_attack_s is None else float(flt_attack_s)
        )
        self.flt_decay_s = self.decay_s if flt_decay_s is None else float(flt_decay_s)
        self.flt_sustain = self.sustain if flt_sustain is None else float(flt_sustain)
        self.flt_release_s = (
            self.release_s if flt_release_s is None else float(flt_release_s)
        )
        self.preserve_duration = bool(preserve_duration)
        self.formant_shift: float | None = (
            float(formant_shift) if formant_shift is not None else None
        )
        self.warp_mode: str = validate_warp_mode(warp_mode)
        from collections import OrderedDict

        self._pitch_cache: OrderedDict[tuple[float, str], np.ndarray] = OrderedDict()
        self._pitch_cache_max_size: int = 32
        self._pitch_cache_state: tuple[int, bool, float | None] = (
            id(self.buffer.data),
            self.preserve_duration,
            self.formant_shift,
        )

    def _sync_pitch_cache(self) -> None:
        state = (
            id(self.buffer.data),
            bool(self.preserve_duration),
            self.formant_shift,
        )
        if state != self._pitch_cache_state:
            self._pitch_cache.clear()
            self._pitch_cache_state = state

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for SampleInstrument."""
        return {
            "source": self.source,
            "root_note": int(self.root_note),
            "start_frac": float(self.start_frac),
            "end_frac": float(self.end_frac),
            "reverse": bool(self.reverse),
            "loop": bool(self.loop),
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "loop_crossfade_ms": float(self.loop_crossfade_ms),
            "attack_s": float(self.attack_s),
            "decay_s": float(self.decay_s),
            "sustain": float(self.sustain),
            "release_s": float(self.release_s),
            "filter_type": str(self.filter_type),
            "cutoff_hz": float(self.cutoff_hz) if self.cutoff_hz is not None else None,
            "resonance_db": float(self.resonance_db),
            "preserve_duration": bool(self.preserve_duration),
            "formant_shift": self.formant_shift,
            "warp_mode": str(self.warp_mode),
            "num_samples": int(self.buffer.num_samples),
        }

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "attack_s": ParameterSpec(
                "attack_s", 0.003, min_value=0.0, max_value=None, unit="s"
            ),
            "decay_s": ParameterSpec(
                "decay_s", 0.1, min_value=0.0, max_value=None, unit="s"
            ),
            "sustain": ParameterSpec("sustain", 1.0, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec(
                "release_s", 0.08, min_value=0.0, max_value=None, unit="s"
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                self.cutoff_hz if self.cutoff_hz is not None else SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "attack_s": ParameterSpec(
                "attack_s", self.attack_s, min_value=0.0, max_value=None, unit="s"
            ),
            "decay_s": ParameterSpec(
                "decay_s", self.decay_s, min_value=0.0, max_value=None, unit="s"
            ),
            "sustain": ParameterSpec(
                "sustain", self.sustain, min_value=0.0, max_value=1.0
            ),
            "release_s": ParameterSpec(
                "release_s", self.release_s, min_value=0.0, max_value=None, unit="s"
            ),
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this SampleInstrument configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        if self.source is None:
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(
                "Cannot serialize SampleInstrument constructed from an in-memory AudioBuffer without a source path/ID.",
                parameter="source",
            )
        params: dict[str, Any] = {
            "root_note": self.root_note,
            "start_frac": self.start_frac,
            "end_frac": self.end_frac,
            "reverse": self.reverse,
            "loop": self.loop,
            "attack_s": self.attack_s,
            "decay_s": self.decay_s,
            "sustain": self.sustain,
            "release_s": self.release_s,
            "one_shot": self.one_shot,
        }
        if self.loop_start is not None:
            params["loop_start"] = self.loop_start
        if self.loop_end is not None:
            params["loop_end"] = self.loop_end
        if abs(self.loop_crossfade_ms - 10.0) > 1e-6:
            params["loop_crossfade_ms"] = self.loop_crossfade_ms
        if self.loop_crossfade_samples is not None:
            params["loop_crossfade_samples"] = self.loop_crossfade_samples
        if self.filter_type != "lpf_2p":
            params["filter_type"] = self.filter_type
        if self.cutoff_hz is not None:
            params["cutoff_hz"] = self.cutoff_hz
        if self.resonance_db > 0.0:
            params["resonance_db"] = self.resonance_db
        if abs(self.flt_env_amount) > 1e-6:
            params["flt_env_amount"] = self.flt_env_amount
        if self.preserve_duration:
            params["preserve_duration"] = True
        if self.formant_shift is not None:
            params["formant_shift"] = self.formant_shift
        if self.warp_mode != "complex":
            params["warp_mode"] = self.warp_mode
        return Preset(
            name=name or Path(self.source).stem,
            kind="sampler",
            tags=list(tags or []),
            instrument=self.source,
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> SampleInstrument:
        """Reconstruct a ``SampleInstrument`` from a ``Preset`` preserving all settings."""
        from vibewhl.instruments._preset_helpers import (
            build_sample_backed_instrument_from_preset,
        )

        return build_sample_backed_instrument_from_preset(
            cls,
            preset,
            resolve_audio_source=_resolve_audio_source,
            missing_message=(
                f"Sampler preset '{preset.name}' requires `instrument` sample ID/path."
            ),
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

    def _pitch_sample(
        self,
        pitch: int,
        fine_pitch_cents: float = 0.0,
        *,
        semitones: float | None = None,
        max_output_frames: int | None = None,
    ) -> np.ndarray:
        if semitones is not None:
            semis = float(semitones)
        else:
            semis = float(pitch - self.root_note) + (float(fine_pitch_cents) / 100.0)
        if self.preserve_duration or self.formant_shift is not None:
            return pitch_shift_buffer(
                self.buffer,
                semis,
                formant_shift=self.formant_shift,
                warp_mode=self.warp_mode,
            ).data
        return _pitch_resample_stereo(
            self.buffer.data, semis, max_output_frames=max_output_frames
        )

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Render pitched/looped `NoteEvent`s to a canonical stereo AudioBuffer."""
        tl, total_samples = resolve_render_timeline(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_seconds=self.release_s,
            cc_events=cc_events,
        )
        if total_samples <= 0 or self.buffer.num_samples == 0:
            return AudioBuffer.silence(max(0, total_samples))

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )
        att_full = auto.get("attack_s")
        dec_full = auto.get("decay_s")
        sus_full = auto.get("sustain")
        rel_full = auto.get("release_s")

        midi_cache = ChannelMidiCache(cc_events, pitch_bends, tl, total_samples)

        out = np.zeros((2, total_samples), dtype=np.float32)
        self._sync_pitch_cache()
        warp_key = str(self.warp_mode)
        render_pitches: dict[tuple[float, str], np.ndarray] = {}
        missing_pitches: dict[tuple[float, str], tuple[int, float]] = {}
        note_pitch_keys: list[tuple[int, tuple[float, str]]] = []
        can_bound_repitch = not (
            self.preserve_duration or self.formant_shift is not None
        ) and not (self.loop and self.loop_end is None)
        key_req_frames: dict[tuple[float, str], int | None] = {}
        for idx_n, note in enumerate(notes):
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                semis = hz_to_semitone_offset(target_hz, self.root_note)
            else:
                semis = float(note.pitch - self.root_note)
            key = (round(semis, 4), warp_key)
            note_pitch_keys.append((idx_n, key))

            req_n: int | None = None
            if can_bound_repitch and abs(semis) >= 1e-4:
                ch = int(note.channel)
                pb_curve_n, _ = midi_cache.pitch_bend(ch)
                has_expr_p = (
                    (note.expression is not None and bool(note.expression.pitch))
                    or note.slide
                    or note.porta
                    or pb_curve_n is not None
                )
                if not has_expr_p:
                    max_f = total_samples - start_idx
                    if self.one_shot:
                        req_n = max_f
                    else:
                        end_i = tl.beats_to_samples(
                            note.start_beat + note.duration_beats
                        )
                        s_downs, s_ups = midi_cache.sustain(ch)
                        end_i = extend_for_sustain(end_i, s_downs, s_ups, total_samples)
                        rel_s_n = (
                            float(rel_full[start_idx])
                            if rel_full is not None
                            else self.release_s
                        )
                        req_n = min(
                            max(1, end_i - start_idx)
                            + round(rel_s_n * SAMPLE_RATE)
                            + 64,
                            max_f,
                        )
                        if self.loop and self.loop_end is not None:
                            ratio_n = float(2.0 ** (semis / 12.0))
                            req_n = max(req_n, math.ceil(self.loop_end / ratio_n) + 64)
            prev_req = key_req_frames.get(key, 0)
            if prev_req is None or req_n is None:
                key_req_frames[key] = None
            else:
                key_req_frames[key] = max(prev_req, req_n)

            if key not in missing_pitches:
                missing_pitches[key] = (int(note.pitch), semis)

        # Resolve cache hits (growing cached prefix if a longer note arrives)
        to_compute: dict[tuple[float, str], tuple[int, float, int | None]] = {}
        for key, (p_int, s_val) in missing_pitches.items():
            req_k = key_req_frames.get(key)
            ratio_k = float(2.0 ** (s_val / 12.0))
            full_len_k = (
                self.buffer.num_samples
                if (
                    self.preserve_duration
                    or self.formant_shift is not None
                    or abs(s_val) < 1e-4
                )
                else max(1, round(self.buffer.num_samples / ratio_k))
            )
            if req_k is not None and req_k >= full_len_k - 256:
                req_k = None
            min_cached_k = (
                max(1, full_len_k - 8)
                if req_k is None
                else min(req_k, max(1, full_len_k - 8))
            )
            cached_arr = self._pitch_cache.get(key)
            if cached_arr is not None and cached_arr.shape[1] >= min_cached_k:
                self._pitch_cache.move_to_end(key)
                render_pitches[key] = cached_arr
            else:
                to_compute[key] = (p_int, s_val, req_k)

        if to_compute:
            use_parallel = len(to_compute) >= 2 and (
                self.preserve_duration or self.formant_shift is not None
            )
            if use_parallel:
                import os
                from concurrent.futures import ThreadPoolExecutor

                max_workers = min(len(to_compute), os.cpu_count() or 4, 4)
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {
                        k: pool.submit(
                            self._pitch_sample,
                            p,
                            semitones=s,
                            max_output_frames=req_k,
                        )
                        for k, (p, s, req_k) in to_compute.items()
                    }
                    computed = {k: fut.result() for k, fut in futures.items()}
            else:
                computed = {
                    k: self._pitch_sample(p, semitones=s, max_output_frames=req_k)
                    for k, (p, s, req_k) in to_compute.items()
                }
            for k, arr in computed.items():
                render_pitches[k] = arr
                self._pitch_cache[k] = arr
                self._pitch_cache.move_to_end(k)
                while len(self._pitch_cache) > self._pitch_cache_max_size:
                    self._pitch_cache.popitem(last=False)

        pitch_key_by_idx = dict(note_pitch_keys)
        prev_pitch_by_ch: dict[int, float] = {}
        xf_samples_base = (
            self.loop_crossfade_samples
            if self.loop_crossfade_samples is not None
            else round(self.loop_crossfade_ms * 0.001 * SAMPLE_RATE)
        )

        for idx_n, note in enumerate(notes):
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue

            ch = int(note.channel)
            src = render_pitches[pitch_key_by_idx[idx_n]]
            if src.shape[1] == 0:
                continue

            att_s = (
                float(att_full[start_idx]) if att_full is not None else self.attack_s
            )
            dec_s = float(dec_full[start_idx]) if dec_full is not None else self.decay_s
            sus_v = float(sus_full[start_idx]) if sus_full is not None else self.sustain
            rel_s = (
                float(rel_full[start_idx]) if rel_full is not None else self.release_s
            )

            pb_curve, pb_min_ratio = midi_cache.pitch_bend(ch)
            sustain_downs, sustain_ups = (
                midi_cache.sustain(ch) if not self.one_shot else ([], [])
            )
            loop_ratio = (
                1.0
                if (self.preserve_duration or self.formant_shift is not None)
                else float(2.0 ** (semis / 12.0))
            )
            voice = _render_sampler_voice(
                src,
                start_idx=start_idx,
                end_idx=tl.beats_to_samples(note.start_beat + note.duration_beats),
                total_samples=total_samples,
                ratio=loop_ratio,
                velocity=note.velocity,
                pan=note.pan,
                one_shot=self.one_shot,
                loop=self.loop,
                loop_start=self.loop_start,
                loop_end=self.loop_end,
                loop_crossfade_samples=xf_samples_base,
                attack_s=att_s,
                decay_s=dec_s,
                sustain=sus_v,
                release_s=rel_s,
                filter_type=self.filter_type,
                cutoff_hz=self.cutoff_hz,
                resonance_db=self.resonance_db,
                flt_env_amount=self.flt_env_amount,
                flt_attack_s=self.flt_attack_s,
                flt_decay_s=self.flt_decay_s,
                flt_sustain=self.flt_sustain,
                flt_release_s=self.flt_release_s,
                sustain_downs=sustain_downs,
                sustain_ups=sustain_ups,
                pb_curve=pb_curve,
                pb_min_ratio=pb_min_ratio,
                cc74_full=midi_cache.cc74(ch),
                cc11_full=midi_cache.cc11(ch),
                cc7_full=midi_cache.cc_curve(ch, 7, 100),
                cc10_full=midi_cache.cc_curve(
                    ch, 10, 64, hold_default_before_first=True
                ),
                expr=note.expression,
                note_start_beat=note.start_beat,
                tl=tl,
                note=note,
                prev_pitch=prev_pitch_by_ch.get(ch),
            )
            prev_pitch_by_ch[ch] = float(note.pitch)
            if voice is not None:
                out[:, start_idx : start_idx + voice.shape[1]] += voice

        return AudioBuffer(_apply_sampler_post_automation(out, auto))

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external filesystem audio source when this sampler is file-backed."""
        src = getattr(self, "source", None)
        if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
            resolved = resolve_asset_path(
                src,
                asset_type="audio",
                source_surface="SampleInstrument",
                must_exist=False,
            )
            yield AssetReference(
                original_path=str(src),
                asset_type="audio",
                source_surface="SampleInstrument",
                resolved_path=resolved,
            )


@dataclass
class SampleZone:
    """A single key/velocity/round-robin zone inside a `MultiZoneSampler`."""

    source: str | Path | AudioBuffer
    lokey: int = 0
    hikey: int = 127
    root_note: int = 60
    lovel: int = 0
    hivel: int = 127
    rr_group: int | None = None
    loop: bool = False
    loop_start: int | None = None
    loop_end: int | None = None
    loop_crossfade_ms: float = 15.0
    one_shot: bool = False
    start_frac: float = 0.0
    end_frac: float = 1.0
    reverse: bool = False
    gain_db: float = 0.0
    pan: float = 0.0
    tune_cents: float = 0.0
    attack_s: float | None = None
    decay_s: float | None = None
    sustain: float | None = None
    release_s: float | None = None
    warp_mode: str = "repitch"
    preserve_duration: bool = False
    warp_markers: tuple[tuple[float, float], ...] = ()
    lo_key_xfade: int = 0
    hi_key_xfade: int = 0
    lo_vel_xfade: int = 0
    hi_vel_xfade: int = 0
    choke_group: int | None = None
    trigger_mode: str = "attack"
    _preloaded_buffer: AudioBuffer | None = field(
        default=None, repr=False, compare=False
    )
    buffer: AudioBuffer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        buf = (
            self._preloaded_buffer
            if self._preloaded_buffer is not None
            else _resolve_audio_source(self.source)
        )
        self._preloaded_buffer = None
        s_idx = round(float(np.clip(self.start_frac, 0.0, 0.99)) * buf.num_samples)
        e_idx = round(float(np.clip(self.end_frac, 0.01, 1.0)) * buf.num_samples)
        e_idx = max(s_idx + 1, min(buf.num_samples, e_idx))
        trimmed = AudioBuffer(buf.data[:, s_idx:e_idx].copy())
        self.buffer = reverse_buffer(trimmed) if self.reverse else trimmed
        self.lokey = int(np.clip(self.lokey, 0, 127))
        self.hikey = int(np.clip(self.hikey, 0, 127))
        self.root_note = int(np.clip(self.root_note, 0, 127))
        self.lovel = int(np.clip(self.lovel, 0, 127))
        self.hivel = int(np.clip(self.hivel, 0, 127))
        self.loop_crossfade_ms = max(0.0, float(self.loop_crossfade_ms))
        self.lo_key_xfade = max(0, int(self.lo_key_xfade))
        self.hi_key_xfade = max(0, int(self.hi_key_xfade))
        self.lo_vel_xfade = max(0, int(self.lo_vel_xfade))
        self.hi_vel_xfade = max(0, int(self.hi_vel_xfade))
        self.trigger_mode = str(self.trigger_mode).strip().lower()
        if self.trigger_mode not in ("attack", "release"):
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(
                f"SampleZone.trigger_mode must be 'attack' or 'release', got {self.trigger_mode!r}",
                parameter="trigger_mode",
                value=self.trigger_mode,
            )
        wm = str(self.warp_mode).strip().lower()
        self.warp_mode = "repitch" if wm == "repitch" else validate_warp_mode(wm)
        self.preserve_duration = bool(self.preserve_duration)
        self.warp_markers = tuple(
            (float(a), float(b)) for a, b in (self.warp_markers or ())
        )
        if self.choke_group is not None:
            self.choke_group = int(self.choke_group)


class MultiZoneSampler(ExpressiveInstrumentMixin):
    """Programmatic in-memory multi-zone sampler with key/velocity splits, round-robin, crossfaded loops, and multi-mode filter."""

    def __init__(
        self,
        zones: Sequence[SampleZone] = (),
        *,
        attack_s: Annotated[
            float,
            Param(
                min=0.001,
                max=10.0,
                unit="s",
                description="Default voice envelope attack time",
            ),
        ] = 0.005,
        decay_s: Annotated[
            float,
            Param(
                min=0.0,
                max=10.0,
                unit="s",
                description="Default voice envelope decay time",
            ),
        ] = 0.15,
        sustain: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Default voice envelope sustain level",
            ),
        ] = 0.85,
        release_s: Annotated[
            float,
            Param(
                min=0.005,
                max=10.0,
                unit="s",
                description="Default voice envelope release time",
            ),
        ] = 0.2,
        filter_type: Annotated[
            str,
            Param(
                choices=(
                    "lpf_1p",
                    "hpf_1p",
                    "lpf_2p",
                    "lpf_4p",
                    "hpf_2p",
                    "hpf_4p",
                    "bpf_2p",
                    "brf_2p",
                ),
                description="Voice filter topology",
            ),
        ] = "lpf_2p",
        cutoff_hz: Annotated[
            float | None,
            Param(
                min=25.0,
                max=21600.0,
                unit="Hz",
                description="Optional voice filter cutoff frequency",
            ),
        ] = None,
        resonance_db: Annotated[
            float,
            Param(
                min=0.0, max=24.0, unit="dB", description="Voice filter resonance gain"
            ),
        ] = 0.0,
        flt_env_amount: Annotated[
            float,
            Param(
                min=-10.0,
                max=10.0,
                unit="octaves",
                description="Filter envelope modulation depth",
            ),
        ] = 0.0,
        flt_attack_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope attack time"),
        ] = None,
        flt_decay_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope decay time"),
        ] = None,
        flt_sustain: Annotated[
            float | None,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Filter envelope sustain level",
            ),
        ] = None,
        flt_release_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope release time"),
        ] = None,
        lfo1_rate: float = 4.0,
        lfo1_waveform: str = "sine",
        lfo2_rate: float = 0.8,
        lfo2_waveform: str = "triangle",
        aux_attack_s: float = 0.01,
        aux_decay_s: float = 0.25,
        aux_sustain: float = 0.0,
        aux_release_s: float = 0.2,
        mod_routes: Sequence[Any] | None = None,
        choke_fade_ms: float = 5.0,
    ) -> None:
        from vibewhl.instruments._voice_mod import parse_mod_routes

        self.zones: list[SampleZone] = list(zones)
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.0, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.005, float(release_s))
        self.filter_type = str(filter_type).lower()
        self.cutoff_hz = float(cutoff_hz) if cutoff_hz is not None else None
        self.resonance_db = max(0.0, float(resonance_db))
        self.flt_env_amount = float(flt_env_amount)
        self.flt_attack_s = (
            self.attack_s if flt_attack_s is None else float(flt_attack_s)
        )
        self.flt_decay_s = self.decay_s if flt_decay_s is None else float(flt_decay_s)
        self.flt_sustain = self.sustain if flt_sustain is None else float(flt_sustain)
        self.flt_release_s = (
            self.release_s if flt_release_s is None else float(flt_release_s)
        )
        self.lfo1_rate = max(0.01, float(lfo1_rate))
        self.lfo1_waveform = str(lfo1_waveform).strip().lower()
        self.lfo2_rate = max(0.01, float(lfo2_rate))
        self.lfo2_waveform = str(lfo2_waveform).strip().lower()
        self.aux_attack_s = max(0.0005, float(aux_attack_s))
        self.aux_decay_s = max(0.001, float(aux_decay_s))
        self.aux_sustain = float(np.clip(aux_sustain, 0.0, 1.0))
        self.aux_release_s = max(0.002, float(aux_release_s))
        self.mod_routes = parse_mod_routes(mod_routes)
        self.choke_fade_ms = max(0.5, float(choke_fade_ms))
        self._pitched_cache: dict[tuple[int, float], np.ndarray] = {}

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "attack_s": ParameterSpec(
                "attack_s", 0.005, min_value=0.001, max_value=10.0, unit="s"
            ),
            "decay_s": ParameterSpec(
                "decay_s", 0.15, min_value=0.0, max_value=10.0, unit="s"
            ),
            "sustain": ParameterSpec(
                "sustain", 0.85, min_value=0.0, max_value=1.0, unit="ratio"
            ),
            "release_s": ParameterSpec(
                "release_s", 0.2, min_value=0.005, max_value=10.0, unit="s"
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        """Return automatable parameter specifications matching render() param_automation hooks."""
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                float(self.cutoff_hz)
                if self.cutoff_hz is not None
                else float(SAMPLE_RATE * 0.45),
                min_value=25.0,
                max_value=float(SAMPLE_RATE * 0.45),
                unit="Hz",
            ),
            "attack_s": ParameterSpec(
                "attack_s", self.attack_s, min_value=0.001, max_value=None, unit="s"
            ),
            "decay_s": ParameterSpec(
                "decay_s", self.decay_s, min_value=0.0, max_value=None, unit="s"
            ),
            "sustain": ParameterSpec(
                "sustain", self.sustain, min_value=0.0, max_value=1.0
            ),
            "release_s": ParameterSpec(
                "release_s", self.release_s, min_value=0.005, max_value=None, unit="s"
            ),
        }

    def parameter_defaults(self) -> dict[str, float]:
        """Return effective numeric defaults for automatable MultiZoneSampler parameters."""
        return {
            name: float(spec.default) for name, spec in self.parameter_specs().items()
        }

    def inspect(self) -> dict[str, Any]:
        """Return read-only zone definitions and filter/envelope metadata."""
        zones_info: list[dict[str, Any]] = []
        for idx, z in enumerate(self.zones):
            zones_info.append(
                {
                    "index": idx,
                    "source": str(z.source)
                    if isinstance(z.source, (str, Path))
                    else type(z.source).__name__,
                    "lokey": int(z.lokey),
                    "hikey": int(z.hikey),
                    "root_note": int(z.root_note),
                    "lovel": int(z.lovel),
                    "hivel": int(z.hivel),
                    "rr_group": int(z.rr_group) if z.rr_group is not None else None,
                    "loop": bool(z.loop),
                    "loop_start": int(z.loop_start)
                    if z.loop_start is not None
                    else None,
                    "loop_end": int(z.loop_end) if z.loop_end is not None else None,
                    "loop_crossfade_ms": float(z.loop_crossfade_ms),
                    "one_shot": bool(z.one_shot),
                    "start_frac": float(z.start_frac),
                    "end_frac": float(z.end_frac),
                    "reverse": bool(z.reverse),
                    "gain_db": float(z.gain_db),
                    "pan": float(z.pan),
                    "tune_cents": float(z.tune_cents),
                    "attack_s": float(z.attack_s) if z.attack_s is not None else None,
                    "decay_s": float(z.decay_s) if z.decay_s is not None else None,
                    "sustain": float(z.sustain) if z.sustain is not None else None,
                    "release_s": float(z.release_s)
                    if z.release_s is not None
                    else None,
                    "warp_mode": str(z.warp_mode),
                    "preserve_duration": bool(z.preserve_duration),
                    "lo_key_xfade": int(z.lo_key_xfade),
                    "hi_key_xfade": int(z.hi_key_xfade),
                    "lo_vel_xfade": int(z.lo_vel_xfade),
                    "hi_vel_xfade": int(z.hi_vel_xfade),
                    "choke_group": z.choke_group,
                    "trigger_mode": str(z.trigger_mode),
                }
            )
        return {
            "num_zones": len(self.zones),
            "zones": zones_info,
            "filter_type": str(self.filter_type),
            "cutoff_hz": float(self.cutoff_hz) if self.cutoff_hz is not None else None,
            "resonance_db": float(self.resonance_db),
            "flt_env_amount": float(self.flt_env_amount),
            "flt_attack_s": float(self.flt_attack_s),
            "flt_decay_s": float(self.flt_decay_s),
            "flt_sustain": float(self.flt_sustain),
            "flt_release_s": float(self.flt_release_s),
            "attack_s": float(self.attack_s),
            "decay_s": float(self.decay_s),
            "sustain": float(self.sustain),
            "release_s": float(self.release_s),
            "lfo1_rate": float(self.lfo1_rate),
            "lfo1_waveform": str(self.lfo1_waveform),
            "lfo2_rate": float(self.lfo2_rate),
            "lfo2_waveform": str(self.lfo2_waveform),
            "mod_route_count": len(self.mod_routes),
            "choke_fade_ms": float(self.choke_fade_ms),
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this MultiZoneSampler configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        serialized_zones: list[dict[str, Any]] = []
        for idx, z in enumerate(self.zones):
            source_ref = str(z.source) if isinstance(z.source, (str, Path)) else None
            if source_ref is None:
                from vibewhl.core.errors import ParameterValidationError

                raise ParameterValidationError(
                    f"Cannot serialize MultiZoneSampler zone {idx} constructed from an in-memory "
                    "AudioBuffer without a source path/ID.",
                    parameter=f"zones[{idx}].source",
                )
            z_dict: dict[str, Any] = {
                "source": source_ref,
                "lokey": z.lokey,
                "hikey": z.hikey,
                "root_note": z.root_note,
                "lovel": z.lovel,
                "hivel": z.hivel,
                "loop": z.loop,
                "loop_crossfade_ms": z.loop_crossfade_ms,
                "one_shot": z.one_shot,
                "start_frac": z.start_frac,
                "end_frac": z.end_frac,
                "reverse": z.reverse,
                "gain_db": z.gain_db,
                "pan": z.pan,
                "tune_cents": z.tune_cents,
            }
            if z.rr_group is not None:
                z_dict["rr_group"] = z.rr_group
            if z.loop_start is not None:
                z_dict["loop_start"] = z.loop_start
            if z.loop_end is not None:
                z_dict["loop_end"] = z.loop_end
            if z.attack_s is not None:
                z_dict["attack_s"] = z.attack_s
            if z.decay_s is not None:
                z_dict["decay_s"] = z.decay_s
            if z.sustain is not None:
                z_dict["sustain"] = z.sustain
            if z.release_s is not None:
                z_dict["release_s"] = z.release_s
            if z.warp_mode != "repitch":
                z_dict["warp_mode"] = z.warp_mode
            if z.preserve_duration:
                z_dict["preserve_duration"] = z.preserve_duration
            if z.warp_markers:
                z_dict["warp_markers"] = [list(m) for m in z.warp_markers]
            if z.lo_key_xfade:
                z_dict["lo_key_xfade"] = z.lo_key_xfade
            if z.hi_key_xfade:
                z_dict["hi_key_xfade"] = z.hi_key_xfade
            if z.lo_vel_xfade:
                z_dict["lo_vel_xfade"] = z.lo_vel_xfade
            if z.hi_vel_xfade:
                z_dict["hi_vel_xfade"] = z.hi_vel_xfade
            if z.choke_group is not None:
                z_dict["choke_group"] = z.choke_group
            if z.trigger_mode != "attack":
                z_dict["trigger_mode"] = z.trigger_mode
            serialized_zones.append(z_dict)

        from vibewhl.instruments._voice_mod import serialize_mod_routes

        params: dict[str, Any] = {
            "zones": serialized_zones,
            "attack_s": self.attack_s,
            "decay_s": self.decay_s,
            "sustain": self.sustain,
            "release_s": self.release_s,
            "filter_type": self.filter_type,
            "resonance_db": self.resonance_db,
            "flt_env_amount": self.flt_env_amount,
            "flt_attack_s": self.flt_attack_s,
            "flt_decay_s": self.flt_decay_s,
            "flt_sustain": self.flt_sustain,
            "flt_release_s": self.flt_release_s,
            "lfo1_rate": self.lfo1_rate,
            "lfo1_waveform": self.lfo1_waveform,
            "lfo2_rate": self.lfo2_rate,
            "lfo2_waveform": self.lfo2_waveform,
            "aux_attack_s": self.aux_attack_s,
            "aux_decay_s": self.aux_decay_s,
            "aux_sustain": self.aux_sustain,
            "aux_release_s": self.aux_release_s,
            "choke_fade_ms": self.choke_fade_ms,
        }
        if self.mod_routes:
            params["mod_routes"] = serialize_mod_routes(self.mod_routes)
        if self.cutoff_hz is not None:
            params["cutoff_hz"] = self.cutoff_hz

        return Preset(
            name=name or "multi_zone_sampler",
            kind="multi_zone_sampler",
            tags=list(tags or []),
            instrument="multi_zone_sampler",
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> MultiZoneSampler:
        """Reconstruct a ``MultiZoneSampler`` from a ``Preset`` preserving all zones and settings."""
        from vibewhl.core.errors import ParameterValidationError, TypeValidationError

        if preset.kind != "multi_zone_sampler":
            raise ParameterValidationError(
                f"MultiZoneSampler.from_preset() requires kind='multi_zone_sampler', got '{preset.kind}'.",
                parameter="preset.kind",
                value=preset.kind,
            )
        from vibewhl.instruments._preset_validation import (
            _validate_preset_paths,
            _validate_preset_source,
        )

        _validate_preset_paths(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        raw = dict(preset.params)
        zones_raw = raw.pop("zones", [])
        if not isinstance(zones_raw, list):
            raise TypeValidationError(
                f"MultiZoneSampler preset '{preset.name}' field 'zones' must be a list.",
                parameter="zones",
                expected_type="list",
                actual_type=type(zones_raw).__name__,
            )
        zones: list[SampleZone] = []
        for idx, item in enumerate(zones_raw):
            if not isinstance(item, Mapping):
                raise TypeValidationError(
                    f"MultiZoneSampler preset '{preset.name}' zone {idx} must be a mapping.",
                    parameter=f"zones[{idx}]",
                    expected_type="Mapping",
                    actual_type=type(item).__name__,
                )
            zone_kwargs = dict(item)
            src = zone_kwargs.get("source")
            if src is not None and not isinstance(src, AudioBuffer):
                validated_source, is_bundled = _validate_preset_source(
                    str(src),
                    kind=preset.kind,
                    preset_name=preset.name,
                    field_name=f"params.zones[{idx}].source",
                    allow_external_paths=allow_external_paths,
                    allowed_root=allowed_root,
                )
                if is_bundled:
                    buf = _resolve_audio_source(
                        validated_source, allow_filesystem=False
                    )
                    zone_kwargs["source"] = buf
                    zone = SampleZone(**zone_kwargs)
                    zone.source = validated_source
                    zones.append(zone)
                    continue
                zone_kwargs["source"] = validated_source
            zones.append(SampleZone(**zone_kwargs))
        return cls(zones, **raw)

    def add_zone(self, zone: SampleZone) -> MultiZoneSampler:
        """Append a `SampleZone` to this sampler."""
        self.zones.append(zone)
        return self

    def validate(self, *, location: str = "sampler") -> list[Any]:
        """Preflight-validate sampler zones without synthesizing audio."""
        from vibewhl.core.validation import ValidationIssue

        issues: list[ValidationIssue] = []
        if not self.zones:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="empty_sampler_zones",
                    location=f"{location}.zones",
                    message=(
                        "MultiZoneSampler has zero sample zones and will render silence."
                    ),
                    hint=(
                        "Add at least one SampleZone via MultiZoneSampler([...]) "
                        "or sampler.add_zone(...)."
                    ),
                )
            )
            return issues
        for idx, z in enumerate(self.zones):
            if z.lokey > z.hikey:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="invalid_sampler_zone_range",
                        location=f"{location}.zones[{idx}]",
                        message=(
                            f"SampleZone[{idx}] has lokey ({z.lokey}) > hikey ({z.hikey}) "
                            "and will never trigger."
                        ),
                        hint="Ensure 0 <= lokey <= hikey <= 127.",
                    )
                )
            if z.lovel > z.hivel:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="invalid_sampler_zone_range",
                        location=f"{location}.zones[{idx}]",
                        message=(
                            f"SampleZone[{idx}] has lovel ({z.lovel}) > hivel ({z.hivel}) "
                            "and will never trigger."
                        ),
                        hint="Ensure 0 <= lovel <= hivel <= 127.",
                    )
                )
        return issues

    def _select_zones(
        self,
        pitch: int,
        velocity: int,
        rr_counters: dict[tuple[int, int], int],
    ) -> list[tuple[int, SampleZone]]:
        """Select matching `(zone_idx, SampleZone)` pairs applying round-robin per `rr_group`."""
        direct: list[tuple[int, SampleZone]] = []
        grouped: dict[int, list[tuple[int, SampleZone]]] = {}
        for idx, z in enumerate(self.zones):
            if z.lokey <= pitch <= z.hikey and z.lovel <= velocity <= z.hivel:
                if z.rr_group is None:
                    direct.append((idx, z))
                else:
                    grouped.setdefault(int(z.rr_group), []).append((idx, z))

        selected = list(direct)
        for grp_id, members in grouped.items():
            key = (pitch, grp_id)
            rr_idx = rr_counters.get(key, 0)
            rr_counters[key] = rr_idx + 1
            selected.append(members[rr_idx % len(members)])
        return selected

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Render `notes` across matching key/velocity/round-robin zones."""
        max_rel = max(
            [
                self.release_s,
                *(z.release_s for z in self.zones if z.release_s is not None),
            ],
            default=self.release_s,
        )
        tl, total_samples = resolve_render_timeline(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_seconds=max_rel,
            cc_events=cc_events,
        )
        if total_samples <= 0 or not self.zones:
            return AudioBuffer.silence(max(0, total_samples))

        midi_cache = ChannelMidiCache(cc_events, pitch_bends, tl, total_samples)
        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )

        out = np.zeros((2, total_samples), dtype=np.float32)
        rr_counters: dict[tuple[int, int], int] = {}
        prev_pitch_by_ch: dict[int, float] = {}
        choke_fade_n = max(1, round(self.choke_fade_ms * 0.001 * SAMPLE_RATE))

        # Collect rendered voice instances so zone choke_groups can cleanly fade prior voices
        # Format: (choke_group | None, start_idx, voice_array)
        rendered_voices: list[tuple[int | None, int, np.ndarray]] = []

        from vibewhl.instruments._voice_mod import evaluate_voice_mod_matrix

        for note in sorted(notes, key=lambda n: (n.start_beat, n.pitch)):
            note_start_idx = tl.beats_to_samples(note.start_beat)
            if note_start_idx >= total_samples:
                continue
            vel = int(np.clip(note.velocity, 1, 127))
            matched = self._select_zones(int(note.pitch), vel, rr_counters)
            if not matched:
                continue

            ch = int(note.channel)
            pb_curve, pb_min_ratio = midi_cache.pitch_bend(ch)
            sustain_downs, sustain_ups = midi_cache.sustain(ch)
            cc74_full = midi_cache.cc74(ch)
            cc11_full = midi_cache.cc11(ch)
            cc1_full = midi_cache.cc1(ch)
            note_end_idx = tl.beats_to_samples(note.start_beat + note.duration_beats)

            # Per-note automated ADSR overrides (sampled at note onset)
            auto_att = (
                max(0.001, float(auto["attack_s"][note_start_idx]))
                if "attack_s" in auto
                else None
            )
            auto_dec = (
                max(0.0, float(auto["decay_s"][note_start_idx]))
                if "decay_s" in auto
                else None
            )
            auto_sus = (
                float(np.clip(auto["sustain"][note_start_idx], 0.0, 1.0))
                if "sustain" in auto
                else None
            )
            auto_rel = (
                max(0.005, float(auto["release_s"][note_start_idx]))
                if "release_s" in auto
                else None
            )

            for z_idx, zone in matched:
                if zone.buffer.num_samples == 0:
                    continue

                is_release_trig = zone.trigger_mode == "release"
                start_idx = (
                    extend_for_sustain(
                        note_end_idx, sustain_downs, sustain_ups, total_samples
                    )
                    if is_release_trig
                    else note_start_idx
                )
                if start_idx >= total_samples:
                    continue
                end_idx = (
                    min(total_samples, start_idx + zone.buffer.num_samples)
                    if is_release_trig
                    else note_end_idx
                )

                # Compute key & velocity crossfade gain
                xf_gain = 1.0
                if (
                    zone.lo_key_xfade > 0
                    and note.pitch < zone.lokey + zone.lo_key_xfade
                ):
                    xf_gain *= float(
                        np.clip(
                            (note.pitch - zone.lokey + 1) / (zone.lo_key_xfade + 1),
                            0.0,
                            1.0,
                        )
                    )
                if (
                    zone.hi_key_xfade > 0
                    and note.pitch > zone.hikey - zone.hi_key_xfade
                ):
                    xf_gain *= float(
                        np.clip(
                            (zone.hikey - note.pitch + 1) / (zone.hi_key_xfade + 1),
                            0.0,
                            1.0,
                        )
                    )
                if zone.lo_vel_xfade > 0 and vel < zone.lovel + zone.lo_vel_xfade:
                    xf_gain *= float(
                        np.clip(
                            (vel - zone.lovel + 1) / (zone.lo_vel_xfade + 1),
                            0.0,
                            1.0,
                        )
                    )
                if zone.hi_vel_xfade > 0 and vel > zone.hivel - zone.hi_vel_xfade:
                    xf_gain *= float(
                        np.clip(
                            (zone.hivel - vel + 1) / (zone.hi_vel_xfade + 1),
                            0.0,
                            1.0,
                        )
                    )

                if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                    target_hz = resolve_note_hz(
                        note.pitch, note.fine_pitch_cents, tuning
                    )
                    semis = (
                        hz_to_semitone_offset(target_hz, zone.root_note)
                        + zone.tune_cents / 100.0
                    )
                else:
                    semis = float(note.pitch - zone.root_note) + zone.tune_cents / 100.0

                eff_att = (
                    zone.attack_s
                    if zone.attack_s is not None
                    else (auto_att if auto_att is not None else self.attack_s)
                )
                eff_dec = (
                    zone.decay_s
                    if zone.decay_s is not None
                    else (auto_dec if auto_dec is not None else self.decay_s)
                )
                eff_sus = (
                    zone.sustain
                    if zone.sustain is not None
                    else (auto_sus if auto_sus is not None else self.sustain)
                )
                eff_rel = (
                    zone.release_s
                    if zone.release_s is not None
                    else (auto_rel if auto_rel is not None else self.release_s)
                )

                use_warp_pitch = (
                    zone.preserve_duration or zone.warp_mode != "repitch"
                ) and abs(semis) > 1e-4
                z_one_shot = True if is_release_trig else zone.one_shot
                z_loop = False if is_release_trig else zone.loop
                z_ratio = 1.0 if use_warp_pitch else float(2.0 ** (semis / 12.0))
                z_full_len = (
                    zone.buffer.num_samples
                    if (use_warp_pitch or abs(semis) < 1e-4)
                    else max(1, round(zone.buffer.num_samples / z_ratio))
                )
                z_req: int | None = None
                if (
                    not use_warp_pitch
                    and abs(semis) >= 1e-4
                    and not (z_loop and zone.loop_end is None)
                    and pb_curve is None
                    and not (
                        (note.expression is not None and bool(note.expression.pitch))
                        or note.slide
                        or note.porta
                    )
                ):
                    z_max_f = total_samples - start_idx
                    if z_one_shot:
                        z_req = z_max_f
                    else:
                        z_end_i = (
                            end_idx
                            if is_release_trig
                            else extend_for_sustain(
                                end_idx, sustain_downs, sustain_ups, total_samples
                            )
                        )
                        z_req = min(
                            max(1, z_end_i - start_idx)
                            + round(eff_rel * SAMPLE_RATE)
                            + 64,
                            z_max_f,
                        )
                        if z_loop and zone.loop_end is not None:
                            z_req = max(z_req, math.ceil(zone.loop_end / z_ratio) + 64)
                    if z_req >= z_full_len - 256:
                        z_req = None
                z_min_cached = (
                    max(1, z_full_len - 8)
                    if z_req is None
                    else min(z_req, max(1, z_full_len - 8))
                )
                pkey = (z_idx, round(semis, 4))
                src = self._pitched_cache.get(pkey)
                if src is None or src.shape[1] < z_min_cached:
                    if use_warp_pitch:
                        wm = (
                            "complex" if zone.warp_mode == "repitch" else zone.warp_mode
                        )
                        src = pitch_shift_buffer(zone.buffer, semis, warp_mode=wm).data
                    else:
                        src = _pitch_resample_stereo(
                            zone.buffer.data, semis, max_output_frames=z_req
                        )
                    self._pitched_cache[pkey] = src
                if src.shape[1] == 0:
                    continue

                voice = _render_sampler_voice(
                    src,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    total_samples=total_samples,
                    ratio=1.0 if use_warp_pitch else float(2.0 ** (semis / 12.0)),
                    velocity=vel,
                    pan=zone.pan + note.pan,
                    one_shot=True if is_release_trig else zone.one_shot,
                    loop=False if is_release_trig else zone.loop,
                    loop_start=zone.loop_start,
                    loop_end=zone.loop_end,
                    loop_crossfade_samples=round(
                        zone.loop_crossfade_ms * 0.001 * SAMPLE_RATE
                    ),
                    attack_s=eff_att,
                    decay_s=eff_dec,
                    sustain=eff_sus,
                    release_s=eff_rel,
                    filter_type=self.filter_type,
                    cutoff_hz=self.cutoff_hz,
                    resonance_db=self.resonance_db,
                    flt_env_amount=self.flt_env_amount,
                    flt_attack_s=self.flt_attack_s,
                    flt_decay_s=self.flt_decay_s,
                    flt_sustain=self.flt_sustain,
                    flt_release_s=self.flt_release_s,
                    sustain_downs=[] if is_release_trig else sustain_downs,
                    sustain_ups=[] if is_release_trig else sustain_ups,
                    pb_curve=pb_curve,
                    pb_min_ratio=pb_min_ratio,
                    cc74_full=cc74_full,
                    cc11_full=cc11_full,
                    cc7_full=midi_cache.cc_curve(ch, 7, 100),
                    cc10_full=midi_cache.cc_curve(
                        ch, 10, 64, hold_default_before_first=True
                    ),
                    expr=note.expression,
                    note_start_beat=note.start_beat,
                    tl=tl,
                    gain_db=zone.gain_db,
                    note=note,
                    prev_pitch=prev_pitch_by_ch.get(ch),
                )
                if voice is not None:
                    if abs(xf_gain - 1.0) > 1e-6:
                        voice *= np.float32(xf_gain)
                    if self.mod_routes:
                        vlen = voice.shape[1]
                        v_note_n = max(1, min(vlen, end_idx - start_idx))
                        expr = note.expression
                        p_seg = (
                            _eval_note_expression_curve(
                                expr.pressure,
                                note.start_beat,
                                start_idx,
                                vlen,
                                tl,
                                clip_range=(0.0, 1.0),
                            )
                            if expr is not None and expr.pressure
                            else None
                        )
                        t_seg = (
                            _eval_note_expression_curve(
                                expr.timbre,
                                note.start_beat,
                                start_idx,
                                vlen,
                                tl,
                                clip_range=(0.0, 1.0),
                            )
                            if expr is not None and expr.timbre
                            else None
                        )
                        mods = evaluate_voice_mod_matrix(
                            self.mod_routes,
                            num_samples=vlen,
                            note_n=v_note_n,
                            velocity=vel / 127.0,
                            pitch_midi=int(note.pitch),
                            lfo1_rate=self.lfo1_rate,
                            lfo1_waveform=self.lfo1_waveform,
                            lfo2_rate=self.lfo2_rate,
                            lfo2_waveform=self.lfo2_waveform,
                            aux_attack_s=self.aux_attack_s,
                            aux_decay_s=self.aux_decay_s,
                            aux_sustain=self.aux_sustain,
                            aux_release_s=self.aux_release_s,
                            pressure_curve=p_seg,
                            timbre_curve=t_seg,
                            cc1_curve=cc1_full[start_idx : start_idx + vlen]
                            if cc1_full is not None
                            else None,
                            cc74_curve=cc74_full[start_idx : start_idx + vlen]
                            if cc74_full is not None
                            else None,
                            cc11_curve=cc11_full[start_idx : start_idx + vlen]
                            if cc11_full is not None
                            else None,
                        )
                        if "cutoff" in mods:
                            base_fc = (
                                self.cutoff_hz if self.cutoff_hz is not None else 8000.0
                            )
                            fc_mod = np.clip(
                                base_fc
                                * np.power(
                                    2.0, mods["cutoff"].astype(np.float64) * 3.0
                                ),
                                25.0,
                                SAMPLE_RATE * 0.45,
                            )
                            voice = _apply_sfz_filter(
                                voice,
                                fil_type=self.filter_type,
                                cutoff_hz=float(fc_mod[0]),
                                resonance_db=self.resonance_db,
                                cutoff_curve_hz=fc_mod,
                            )
                        amp_m = mods.get("amp")
                        if amp_m is None:
                            amp_m = mods.get("level")
                        if amp_m is not None:
                            voice *= np.clip(1.0 + amp_m, 0.0, 2.5)[np.newaxis, :]
                        if "pan" in mods:
                            _apply_equal_power_pan(
                                voice, np.clip(mods["pan"], -1.0, 1.0)
                            )
                    rendered_voices.append((zone.choke_group, start_idx, voice))
            prev_pitch_by_ch[ch] = float(note.pitch)

        # Apply choke group cutoffs to earlier voices in the same choke group
        for idx, (cg, s_idx, v_arr) in enumerate(rendered_voices):
            if cg is not None:
                cut_at: int | None = None
                for cg2, s2, _ in rendered_voices[idx + 1 :]:
                    if cg2 == cg and s2 > s_idx:
                        cut_at = s2
                        break
                if cut_at is not None:
                    rel_cut = cut_at - s_idx
                    if 0 <= rel_cut < v_arr.shape[1]:
                        f_end = min(v_arr.shape[1], rel_cut + choke_fade_n)
                        f_len = f_end - rel_cut
                        if f_len > 1:
                            ramp = 0.5 * (
                                1.0
                                + np.cos(
                                    np.linspace(0.0, np.pi, f_len, dtype=np.float32)
                                )
                            )
                            v_arr[:, rel_cut:f_end] *= ramp[np.newaxis, :]
                        v_arr[:, f_end:] = 0.0
            out[:, s_idx : s_idx + v_arr.shape[1]] += v_arr

        return AudioBuffer(_apply_sampler_post_automation(out, auto))

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external filesystem audio sources referenced by sample zones."""
        for idx, zone in enumerate(self.zones):
            src = getattr(zone, "source", None)
            if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
                surface = f"MultiZoneSampler.zones[{idx}]"
                resolved = resolve_asset_path(
                    src,
                    asset_type="audio",
                    source_surface=surface,
                    must_exist=False,
                )
                yield AssetReference(
                    original_path=str(src),
                    asset_type="audio",
                    source_surface=surface,
                    resolved_path=resolved,
                )

    @classmethod
    def from_multisample(
        cls,
        path: str | Path,
        *,
        return_report: bool = False,
    ) -> MultiZoneSampler | tuple[MultiZoneSampler, Any]:
        """Load a :class:`MultiZoneSampler` from a Bitwig ``.multisample`` archive."""
        from vibewhl.instruments._multisample_codec import read_multisample_zones

        zone_records, report = read_multisample_zones(path)
        sampler = cls(
            zones=[
                SampleZone(
                    source=z.buffer,
                    lokey=z.lokey,
                    hikey=z.hikey,
                    root_note=z.root_note,
                    lovel=z.lovel,
                    hivel=z.hivel,
                    rr_group=z.rr_group,
                    gain_db=z.gain_db,
                    tune_cents=z.tune_cents,
                    loop=z.loop,
                    loop_start=z.loop_start,
                    loop_end=z.loop_end,
                )
                for z in zone_records
            ]
        )
        return (sampler, report) if return_report else sampler

    def to_multisample(
        self,
        path: str | Path,
        *,
        name: str = "",
        category: str = "Synth",
        creator: str = "vibewhl",
    ) -> Any:
        """Export this sampler to a Bitwig ``.multisample`` archive."""
        from vibewhl.instruments._multisample_codec import write_multisample_zones

        return write_multisample_zones(
            self.zones, path, name=name, category=category, creator=creator
        )

    @classmethod
    def from_dspreset(
        cls,
        path: str | Path,
        *,
        allow_external_paths: bool = False,
        return_report: bool = False,
    ) -> MultiZoneSampler | tuple[MultiZoneSampler, Any]:
        """Load a :class:`MultiZoneSampler` from a DecentSampler ``.dspreset`` file."""
        from vibewhl.instruments._multisample_codec import read_dspreset_zones

        zone_records, report = read_dspreset_zones(
            path, allow_external_paths=allow_external_paths
        )
        sampler = cls(
            zones=[
                SampleZone(
                    source=z.buffer,
                    lokey=z.lokey,
                    hikey=z.hikey,
                    root_note=z.root_note,
                    lovel=z.lovel,
                    hivel=z.hivel,
                    rr_group=z.rr_group,
                    gain_db=z.gain_db,
                    tune_cents=z.tune_cents,
                    loop=z.loop,
                    loop_start=z.loop_start,
                    loop_end=z.loop_end,
                )
                for z in zone_records
            ]
        )
        return (sampler, report) if return_report else sampler

    def to_dspreset(
        self,
        path: str | Path,
        *,
        samples_dir: str = "Samples",
        name: str = "",
    ) -> Any:
        """Export this sampler to a DecentSampler ``.dspreset`` XML preset + WAVs."""
        from vibewhl.instruments._multisample_codec import write_dspreset_zones

        return write_dspreset_zones(
            self.zones, path, samples_dir=samples_dir, name=name
        )

    @classmethod
    def auto_map(
        cls,
        sources: Sequence[str | Path | AudioBuffer],
        *,
        parse_filename: bool = True,
        detect_velocity_layers: bool = True,
        use_smpl_loops: bool = True,
        lokey: int = 0,
        hikey: int = 127,
        fmin_hz: float = 32.7,
        fmax_hz: float = 2093.0,
        **sampler_kwargs: Any,
    ) -> MultiZoneSampler:
        """Auto-map audio files or buffers into contiguous pitch/velocity ``SampleZone``s.

        Pitch detection follows ``WAV smpl/acid chunk -> filename note -> librosa.yin``.
        When multiple samples share the same detected root note and
        ``detect_velocity_layers=True``, they are ordered by RMS loudness and
        partitioned into contiguous non-overlapping velocity layers across ``0..127``.
        """
        from vibewhl.core.errors import (
            ParameterValidationError,
            TypeValidationError,
            VibewhlError,
        )

        if isinstance(sources, (str, bytes, Path)) or not isinstance(sources, Sequence):
            raise TypeValidationError(
                f"MultiZoneSampler.auto_map() requires a sequence of audio sources, got {type(sources).__name__}.",
                parameter="sources",
                expected_type="Sequence[str | Path | AudioBuffer]",
                actual_type=type(sources).__name__,
            )
        if not sources:
            raise ParameterValidationError(
                "MultiZoneSampler.auto_map() requires at least one audio source.",
                parameter="sources",
                value=sources,
            )
        for flag_name, flag_val in (
            ("parse_filename", parse_filename),
            ("detect_velocity_layers", detect_velocity_layers),
            ("use_smpl_loops", use_smpl_loops),
        ):
            if not isinstance(flag_val, bool):
                raise TypeValidationError(
                    f"{flag_name} must be a bool, got {type(flag_val).__name__}.",
                    parameter=flag_name,
                    expected_type="bool",
                    actual_type=type(flag_val).__name__,
                )
        if isinstance(lokey, bool) or not isinstance(lokey, int):
            raise TypeValidationError(
                f"lokey must be an integer, got {type(lokey).__name__}.",
                parameter="lokey",
                expected_type="int",
                actual_type=type(lokey).__name__,
            )
        if isinstance(hikey, bool) or not isinstance(hikey, int):
            raise TypeValidationError(
                f"hikey must be an integer, got {type(hikey).__name__}.",
                parameter="hikey",
                expected_type="int",
                actual_type=type(hikey).__name__,
            )
        lo_k = int(lokey)
        hi_k = int(hikey)
        if not (0 <= lo_k <= hi_k <= 127):
            raise ParameterValidationError(
                f"MultiZoneSampler.auto_map() requires 0 <= lokey ({lo_k}) <= hikey ({hi_k}) <= 127.",
                parameter="lokey",
                value=(lo_k, hi_k),
                valid_range="0..127",
            )

        analyzed: list[
            tuple[
                int,
                float,
                str | Path | AudioBuffer,
                AudioBuffer,
                tuple[int, int] | None,
            ]
        ] = []
        for idx, src in enumerate(sources):
            if not isinstance(src, (str, Path, AudioBuffer)):
                raise TypeValidationError(
                    f"sources[{idx}] must be a path, sample ID string, or AudioBuffer, got {type(src).__name__}.",
                    parameter=f"sources[{idx}]",
                    expected_type="str | Path | AudioBuffer",
                    actual_type=type(src).__name__,
                )
            try:
                path = _resolve_audio_path_if_exists(src)
                buf = _resolve_audio_source(src)
            except VibewhlError:
                raise
            except (TypeError, AttributeError) as exc:
                raise TypeValidationError(
                    f"Invalid audio source at sources[{idx}]: {exc}",
                    parameter=f"sources[{idx}]",
                    expected_type="str | Path | AudioBuffer",
                    actual_type=type(src).__name__,
                ) from exc
            except ValueError as exc:
                raise ParameterValidationError(
                    f"Invalid audio source at sources[{idx}]: {exc}",
                    parameter=f"sources[{idx}]",
                    value=src,
                ) from exc
            root_note, loop_pts = _detect_sample_pitch(
                buf,
                path,
                parse_filename=parse_filename,
                use_wav_chunks=True,
                fmin_hz=fmin_hz,
                fmax_hz=fmax_hz,
            )
            rms = float(np.sqrt(np.mean(np.square(buf.data, dtype=np.float64))))
            analyzed.append((root_note, rms, src, buf, loop_pts))

        by_note: dict[
            int,
            list[
                tuple[
                    float,
                    str | Path | AudioBuffer,
                    AudioBuffer,
                    tuple[int, int] | None,
                ]
            ],
        ] = {}
        for root_note, rms, src, buf, loop_pts in analyzed:
            by_note.setdefault(root_note, []).append((rms, src, buf, loop_pts))

        sorted_roots = sorted(by_note.keys())
        key_ranges: list[tuple[int, int, int]] = []
        for i, root in enumerate(sorted_roots):
            if i == 0:
                z_lo = lo_k
            else:
                prev = sorted_roots[i - 1]
                z_lo = max(lo_k, prev + (root - prev) // 2 + 1)
            if i == len(sorted_roots) - 1:
                z_hi = hi_k
            else:
                nxt = sorted_roots[i + 1]
                z_hi = min(hi_k, root + (nxt - root) // 2)
            z_lo = max(lo_k, min(hi_k, z_lo))
            z_hi = max(z_lo, min(hi_k, z_hi))
            key_ranges.append((z_lo, z_hi, root))

        zones: list[SampleZone] = []
        for z_lo, z_hi, root in key_ranges:
            group = by_note[root]
            if len(group) == 1:
                _rms, src, buf, loop_pts = group[0]
                has_loop = bool(use_smpl_loops and loop_pts is not None)
                zones.append(
                    SampleZone(
                        source=src,
                        lokey=z_lo,
                        hikey=z_hi,
                        root_note=root,
                        lovel=0,
                        hivel=127,
                        loop=has_loop,
                        loop_start=loop_pts[0] if has_loop and loop_pts else None,
                        loop_end=loop_pts[1] if has_loop and loop_pts else None,
                        _preloaded_buffer=buf,
                    )
                )
            elif detect_velocity_layers:
                group_sorted = sorted(group, key=lambda item: item[0])
                n_layers = len(group_sorted)
                prev_hi = -1
                for idx, (_rms, src, buf, loop_pts) in enumerate(group_sorted):
                    v_lo = 0 if idx == 0 else prev_hi + 1
                    v_hi = (
                        127
                        if idx == n_layers - 1
                        else max(v_lo, round((idx + 1) * 128.0 / n_layers) - 1)
                    )
                    v_hi = min(127, v_hi)
                    prev_hi = v_hi
                    has_loop = bool(use_smpl_loops and loop_pts is not None)
                    zones.append(
                        SampleZone(
                            source=src,
                            lokey=z_lo,
                            hikey=z_hi,
                            root_note=root,
                            lovel=v_lo,
                            hivel=v_hi,
                            loop=has_loop,
                            loop_start=loop_pts[0] if has_loop and loop_pts else None,
                            loop_end=loop_pts[1] if has_loop and loop_pts else None,
                            _preloaded_buffer=buf,
                        )
                    )
            else:
                for rr_idx, (_rms, src, buf, loop_pts) in enumerate(group, start=1):
                    has_loop = bool(use_smpl_loops and loop_pts is not None)
                    zones.append(
                        SampleZone(
                            source=src,
                            lokey=z_lo,
                            hikey=z_hi,
                            root_note=root,
                            lovel=0,
                            hivel=127,
                            rr_group=rr_idx,
                            loop=has_loop,
                            loop_start=loop_pts[0] if has_loop and loop_pts else None,
                            loop_end=loop_pts[1] if has_loop and loop_pts else None,
                            _preloaded_buffer=buf,
                        )
                    )
        return cls(zones=zones, **sampler_kwargs)

    @classmethod
    def from_folder(
        cls,
        folder: str | Path,
        *,
        pattern: str = "*.wav",
        recursive: bool = False,
        **kwargs: Any,
    ) -> MultiZoneSampler:
        """Scan ``folder`` for matching audio files and build an auto-mapped ``MultiZoneSampler``."""
        from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError

        root = Path(folder)
        if not root.exists() or not root.is_dir():
            raise AssetNotFoundError(
                f"MultiZoneSampler.from_folder() directory not found: '{folder}'",
                path=str(folder),
                location="MultiZoneSampler.from_folder",
            )
        paths = sorted(
            p
            for p in (root.rglob(pattern) if recursive else root.glob(pattern))
            if p.is_file()
        )
        if not paths:
            raise ParameterValidationError(
                f"No files matching {pattern!r} found in '{folder}'.",
                parameter="pattern",
                value=pattern,
            )
        return cls.auto_map(paths, **kwargs)

    @classmethod
    def from_recording(
        cls,
        source: str | Path | AudioBuffer,
        *,
        threshold_db: float = -36.0,
        min_note_sec: float = 0.08,
        min_gap_ms: float = 60.0,
        trim_silence: bool = True,
        **kwargs: Any,
    ) -> MultiZoneSampler:
        """Segment a single multi-note recording into isolated samples and auto-map them."""
        from vibewhl.core.errors import (
            ParameterValidationError,
            TypeValidationError,
            validate_finite_float,
        )

        if not isinstance(trim_silence, bool):
            raise TypeValidationError(
                f"trim_silence must be a bool, got {type(trim_silence).__name__}",
                parameter="trim_silence",
                expected_type="bool",
                actual_type=type(trim_silence).__name__,
            )
        thresh_db_val = validate_finite_float("threshold_db", threshold_db)
        min_note_val = validate_finite_float(
            "min_note_sec", min_note_sec, strictly_positive=True
        )
        min_gap_val = validate_finite_float("min_gap_ms", min_gap_ms, min_value=0.0)

        buf = _resolve_audio_source(source)
        sr = int(buf.sample_rate)
        if buf.num_samples == 0:
            raise ParameterValidationError(
                "MultiZoneSampler.from_recording() received an empty audio buffer.",
                parameter="source",
            )
        thresh_lin = float(10.0 ** (thresh_db_val / 20.0))
        win = max(16, round(0.01 * sr))  # 10 ms RMS window
        hop = max(8, win // 2)
        mono = 0.5 * (buf.data[0] + buf.data[1])
        n = mono.size
        n_frames = max(1, (n - win) // hop + 1)
        rms_env = np.empty(n_frames, dtype=np.float32)
        for i in range(n_frames):
            seg = mono[i * hop : i * hop + win]
            rms_env[i] = float(np.sqrt(np.mean(seg * seg)))

        active = rms_env >= thresh_lin
        min_gap_frames = max(1, round((min_gap_val / 1000.0) * sr / hop))
        min_note_samples = max(64, round(min_note_val * sr))

        # Close brief dips shorter than min_gap_frames
        closed = active.copy()
        gap_start: int | None = None
        for i in range(n_frames):
            if not closed[i]:
                if gap_start is None:
                    gap_start = i
            else:
                if gap_start is not None:
                    if i - gap_start < min_gap_frames and gap_start > 0:
                        closed[gap_start:i] = True
                    gap_start = None

        segments: list[AudioBuffer] = []
        in_seg = False
        seg_start = 0
        for i in range(n_frames):
            if closed[i] and not in_seg:
                in_seg = True
                seg_start = i * hop
            elif not closed[i] and in_seg:
                in_seg = False
                seg_end = min(n, i * hop + win)
                if seg_end - seg_start >= min_note_samples:
                    segments.append(
                        AudioBuffer(
                            buf.data[:, seg_start:seg_end].copy(), sample_rate=sr
                        )
                    )
        if in_seg:
            seg_end = n
            if seg_end - seg_start >= min_note_samples:
                segments.append(
                    AudioBuffer(buf.data[:, seg_start:seg_end].copy(), sample_rate=sr)
                )

        if trim_silence and segments:
            trimmed: list[AudioBuffer] = []
            trim_thresh = thresh_lin * 0.5
            for sbuf in segments:
                env = np.max(np.abs(sbuf.data), axis=0)
                idx = np.flatnonzero(env >= trim_thresh)
                if idx.size >= min_note_samples:
                    s0 = int(idx[0])
                    s1 = int(idx[-1]) + 1
                    trimmed.append(
                        AudioBuffer(sbuf.data[:, s0:s1].copy(), sample_rate=sr)
                    )
                else:
                    trimmed.append(sbuf)
            segments = trimmed

        if not segments:
            raise ParameterValidationError(
                f"MultiZoneSampler.from_recording() detected no note segments above {threshold_db} dBFS.",
                parameter="threshold_db",
                value=threshold_db,
            )
        return cls.auto_map(segments, parse_filename=False, **kwargs)


@dataclass
class SliceConfig:
    """Per-slice gain, pan, and pitch tuning overrides for `BeatSlicer`."""

    gain_db: float = 0.0
    pan: float = 0.0
    tune_semitones: float = 0.0


class BeatSlicer(ExpressiveInstrumentMixin):
    """Transient or grid-based audio beat slicer with one-shot mode, choke groups, and per-slice FX."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        num_slices: Annotated[
            int | None,
            Param(
                min=1,
                unit="slices",
                description="Optional equal-grid slice count (None = transient detection)",
            ),
        ] = None,
        base_note: Annotated[
            int,
            Param(
                min=0,
                max=127,
                unit="MIDI note",
                description="MIDI note mapped to slice 0",
            ),
        ] = 48,
        fade_ms: Annotated[
            float,
            Param(
                min=0.0, unit="ms", description="Edge de-click fade duration per slice"
            ),
        ] = 4.0,
        one_shot: bool = False,
        choke_groups: dict[int, Sequence[int]] | None = None,
        choke_fade_ms: Annotated[
            float, Param(min=0.5, unit="ms", description="Choke fade-out duration")
        ] = 4.0,
        exclusive: bool = False,
        slice_fx: dict[int, Any] | None = None,
        slice_configs: Mapping[int, SliceConfig | Mapping[str, float]] | None = None,
        source_bpm: Annotated[
            float | None,
            Param(
                min=20.0,
                max=400.0,
                unit="BPM",
                description="Optional loop source tempo in BPM",
            ),
        ] = None,
        tempo_sync: bool = False,
        warp_mode: str = "beats",
    ) -> None:
        self.source: str | None = (
            str(source) if isinstance(source, (str, Path)) else None
        )
        self.num_slices: int | None = (
            int(num_slices) if num_slices is not None else None
        )
        self.fade_ms: float = float(fade_ms)
        self.buffer = _resolve_audio_source(source)
        self.base_note = int(base_note)
        self._fade_n = max(1, round(self.fade_ms * 0.001 * SAMPLE_RATE))
        self.one_shot = bool(one_shot)
        self.choke_groups: dict[int, list[int]] = (
            {int(k): [int(t) for t in v] for k, v in choke_groups.items()}
            if choke_groups is not None
            else {}
        )
        self.choke_fade_ms: float = max(0.5, float(choke_fade_ms))
        self.exclusive: bool = bool(exclusive)
        self.slice_fx: dict[int, Any] = {int(k): v for k, v in (slice_fx or {}).items()}
        self.slice_configs: dict[int, SliceConfig] = {}
        if slice_configs:
            for k, cfg in slice_configs.items():
                if isinstance(cfg, SliceConfig):
                    self.slice_configs[int(k)] = SliceConfig(
                        gain_db=float(cfg.gain_db),
                        pan=float(np.clip(cfg.pan, -1.0, 1.0)),
                        tune_semitones=float(cfg.tune_semitones),
                    )
                else:
                    self.slice_configs[int(k)] = SliceConfig(
                        gain_db=float(cfg.get("gain_db", 0.0)),
                        pan=float(np.clip(cfg.get("pan", 0.0), -1.0, 1.0)),
                        tune_semitones=float(cfg.get("tune_semitones", 0.0)),
                    )
        resolved_bpm: float | None = (
            float(source_bpm) if source_bpm is not None else None
        )
        if resolved_bpm is not None and (
            not math.isfinite(resolved_bpm) or resolved_bpm <= 0.0
        ):
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(
                f"BeatSlicer.source_bpm must be finite and > 0, got {source_bpm}",
                parameter="source_bpm",
                value=source_bpm,
            )
        if resolved_bpm is None and isinstance(source, (str, Path)):
            from vibewhl.instruments.sample_library import (
                parse_bpm_from_name,
                resolve_sample,
            )

            p = Path(source)
            if p.is_file():
                resolved_bpm = parse_bpm_from_name(p.stem)
            else:
                try:
                    resolved_bpm = resolve_sample(str(source)).bpm
                except (KeyError, ValueError):
                    resolved_bpm = parse_bpm_from_name(str(source))
        self.source_bpm: float | None = resolved_bpm
        self.tempo_sync: bool = bool(tempo_sync)
        self.warp_mode: str = validate_warp_mode(warp_mode)
        self.boundaries: list[int] = []
        self.slices: list[AudioBuffer] = self._build_slices(
            self.num_slices, self.fade_ms
        )

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "pitch_semitones": ParameterSpec(
                "pitch_semitones",
                0.0,
                min_value=-24.0,
                max_value=24.0,
                unit="semitones",
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return self.default_parameter_specs()

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for BeatSlicer."""
        return {
            "source": self.source,
            "num_slices": self.num_slices,
            "slice_count": len(getattr(self, "slices", ())),
            "base_note": int(self.base_note),
            "fade_ms": float(self.fade_ms),
            "one_shot": bool(self.one_shot),
            "exclusive": bool(self.exclusive),
            "choke_fade_ms": float(self.choke_fade_ms),
            "choke_groups": {
                str(k): [int(t) for t in v]
                for k, v in sorted(self.choke_groups.items())
            },
            "source_bpm": getattr(self, "source_bpm", None),
            "tempo_sync": bool(getattr(self, "tempo_sync", False)),
            "warp_mode": str(getattr(self, "warp_mode", "beats")),
            "num_samples": int(self.buffer.num_samples),
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this BeatSlicer configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        if self.source is None:
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(
                "Cannot serialize BeatSlicer constructed from an in-memory AudioBuffer without a source path/ID.",
                parameter="source",
            )
        params: dict[str, Any] = {
            "base_note": self.base_note,
            "fade_ms": self.fade_ms,
        }
        if self.num_slices is not None:
            params["num_slices"] = self.num_slices
        if self.one_shot:
            params["one_shot"] = True
        if self.choke_groups:
            params["choke_groups"] = {
                str(k): [int(t) for t in v]
                for k, v in sorted(self.choke_groups.items())
            }
        if abs(self.choke_fade_ms - 4.0) > 1e-6:
            params["choke_fade_ms"] = self.choke_fade_ms
        if self.exclusive:
            params["exclusive"] = True
        if self.slice_configs:
            params["slice_configs"] = {
                str(k): {
                    "gain_db": cfg.gain_db,
                    "pan": cfg.pan,
                    "tune_semitones": cfg.tune_semitones,
                }
                for k, cfg in sorted(self.slice_configs.items())
            }
        if self.source_bpm is not None:
            params["source_bpm"] = self.source_bpm
        if self.tempo_sync:
            params["tempo_sync"] = True
        if self.warp_mode != "beats":
            params["warp_mode"] = self.warp_mode
        return Preset(
            name=name or Path(self.source).stem,
            kind="beat_slicer",
            tags=list(tags or []),
            instrument=self.source,
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> BeatSlicer:
        """Reconstruct a ``BeatSlicer`` from a ``Preset`` preserving all settings."""
        from vibewhl.instruments._preset_helpers import (
            build_sample_backed_instrument_from_preset,
        )

        def _normalize_slicer_params(slicer_params: dict[str, Any]) -> None:
            if isinstance(slicer_params.get("choke_groups"), Mapping):
                slicer_params["choke_groups"] = {
                    int(k): [int(t) for t in v]
                    for k, v in slicer_params["choke_groups"].items()
                }
            if isinstance(slicer_params.get("slice_configs"), Mapping):
                slicer_params["slice_configs"] = {
                    int(k): v for k, v in slicer_params["slice_configs"].items()
                }

        return build_sample_backed_instrument_from_preset(
            cls,
            preset,
            resolve_audio_source=_resolve_audio_source,
            missing_message=(
                f"BeatSlicer preset '{preset.name}' requires `instrument` sample ID/path."
            ),
            normalize_params=_normalize_slicer_params,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

    def set_choke_group(
        self, trigger_note: int, target_notes: Sequence[int]
    ) -> BeatSlicer:
        """Configure `trigger_note` (MIDI note) to cleanly choke `target_notes` on hit."""
        self.choke_groups[int(trigger_note)] = [int(n) for n in target_notes]
        return self

    def set_slice(
        self,
        slice_index: int,
        *,
        gain_db: float | None = None,
        pan: float | None = None,
        tune_semitones: float | None = None,
        fx: Any | None = None,
    ) -> BeatSlicer:
        """Configure per-slice `gain_db`, `pan`, `tune_semitones`, and optional `fx` for `slice_index` (0-based)."""
        idx = int(slice_index)
        cfg = self.slice_configs.get(idx)
        if cfg is None:
            cfg = SliceConfig()
            self.slice_configs[idx] = cfg
        if gain_db is not None:
            cfg.gain_db = float(gain_db)
        if pan is not None:
            cfg.pan = float(np.clip(pan, -1.0, 1.0))
        if tune_semitones is not None:
            cfg.tune_semitones = float(tune_semitones)
        if fx is not None:
            self.set_slice_fx(idx, fx)
        return self

    def set_slice_fx(self, slice_index: int, fx: Any | None) -> BeatSlicer:
        """Assign or clear an `FXChain` for `slice_index` (0-based)."""
        idx = int(slice_index)
        if fx is None:
            self.slice_fx.pop(idx, None)
        else:
            self.slice_fx[idx] = fx
        return self

    def _build_slices(
        self, num_slices: int | None, fade_ms: float
    ) -> list[AudioBuffer]:
        n = self.buffer.num_samples
        if n == 0:
            self.boundaries = []
            return []

        is_grid = num_slices is not None and num_slices > 0
        if is_grid:
            assert num_slices is not None
            boundaries = np.linspace(0, n, int(num_slices) + 1, dtype=int).tolist()
        else:
            onsets = detect_onsets_cached(
                self.buffer.data,
                sample_rate=SAMPLE_RATE,
                backtrack=True,
                hop_length=256,
            )
            mono = 0.5 * (
                self.buffer.data[0].astype(np.float32)
                + self.buffer.data[1].astype(np.float32)
            )
            zc_win = round(0.0015 * SAMPLE_RATE)
            snapped: list[int] = [0]
            for raw_x in sorted(int(x) for x in onsets if 256 < int(x) < n - 256):
                lo = max(257, raw_x - zc_win)
                hi = min(n - 257, raw_x + zc_win)
                cand = raw_x
                if hi > lo:
                    seg_m = mono[lo : hi + 1]
                    sign_changes = np.flatnonzero(
                        (seg_m[:-1] <= 0.0) & (seg_m[1:] > 0.0)
                        | (seg_m[:-1] >= 0.0) & (seg_m[1:] < 0.0)
                    )
                    if sign_changes.size > 0:
                        zc_indices = lo + sign_changes + 1
                        best_pos = int(np.argmin(np.abs(zc_indices - raw_x)))
                        cand = int(zc_indices[best_pos])
                if cand - snapped[-1] >= 256 and n - cand >= 256:
                    snapped.append(cand)
            snapped.append(n)
            boundaries = snapped if len(snapped) >= 2 else [0, n]

        fade_n = max(1, round(fade_ms * 0.001 * SAMPLE_RATE))
        attack_cap = max(1, round(0.0005 * SAMPLE_RATE))
        kept_boundaries: list[int] = []
        result: list[AudioBuffer] = []
        for s, e in pairwise(boundaries):
            if e <= s:
                continue
            if not kept_boundaries:
                kept_boundaries.append(int(s))
            kept_boundaries.append(int(e))
            seg = self.buffer.data[:, s:e].copy()
            f_out = min(fade_n, seg.shape[1] // 4)
            f_in = min(fade_n, attack_cap, seg.shape[1] // 4)
            if f_in > 1:
                fade_in = 0.5 * (
                    1.0 - np.cos(np.linspace(0.0, np.pi, f_in, dtype=np.float32))
                )
                seg[:, :f_in] *= fade_in[np.newaxis, :]
            if f_out > 1:
                fade_out = 0.5 * (
                    1.0 + np.cos(np.linspace(0.0, np.pi, f_out, dtype=np.float32))
                )
                seg[:, -f_out:] *= fade_out[np.newaxis, :]
            result.append(AudioBuffer(seg))
        self.boundaries = kept_boundaries
        return result

    def to_pattern(
        self,
        timeline: Timeline | None = None,
        bpm: float | None = None,
        *,
        name: str | None = None,
        velocity: int | None = None,
    ) -> Pattern:
        """Export a slice-trigger ``Pattern`` reproducing the original slice timing."""
        from vibewhl.core.pattern import Pattern
        from vibewhl.core.transcription import (
            resolve_analysis_timeline,
            to_mono_float32,
        )

        pat_name = (
            name
            if name is not None
            else (Path(self.source).stem if self.source else "beat_slicer")
        )
        if not self.slices or len(self.boundaries) < 2:
            return Pattern(notes=[], name=pat_name, length_beats=0.0)

        mono = to_mono_float32(self.buffer)
        tl = resolve_analysis_timeline(
            mono, sample_rate=self.buffer.sample_rate, timeline=timeline, bpm=bpm
        )

        # Compute per-slice RMS energy for musical velocity dynamics when velocity is not fixed.
        slice_rms = [
            float(np.sqrt(np.mean(sl.data.astype(np.float64) ** 2)))
            if sl.num_samples > 0
            else 0.0
            for sl in self.slices
        ]
        max_rms = max(slice_rms, default=0.0)

        notes: list[NoteEvent] = []
        for idx, (s, e) in enumerate(pairwise(self.boundaries)):
            if idx >= len(self.slices):
                break
            b0 = tl.samples_to_beats(s)
            b1 = tl.samples_to_beats(e)
            dur = max(1e-4, b1 - b0)
            pitch = int(np.clip(self.base_note + idx, 0, 127))
            if velocity is not None:
                vel = int(np.clip(int(velocity), 1, 127))
            elif max_rms > 1e-12:
                ratio = float(np.clip(slice_rms[idx] / max_rms, 0.0, 1.0))
                vel = int(np.clip(round(36.0 + 91.0 * (ratio**0.65)), 1, 127))
            else:
                vel = 100
            notes.append(
                NoteEvent(
                    pitch=pitch,
                    start_beat=max(0.0, float(b0)),
                    duration_beats=float(dur),
                    velocity=vel,
                )
            )

        length_beats = tl.samples_to_beats(self.buffer.num_samples)
        return Pattern(notes=notes, name=pat_name, length_beats=length_beats)

    def to_groove_template(
        self,
        name: str | None = None,
        timeline: Timeline | None = None,
        bpm: float | None = None,
        *,
        grid_beats: float = 0.25,
        beats_per_bar: int = 4,
    ) -> GrooveTemplate:
        """Extract a ``GrooveTemplate`` from this slicer's detected slice boundaries and energies."""
        from vibewhl.theory.groove import GrooveTemplate, extract_groove

        groove_name = (
            name
            if name is not None
            else (Path(self.source).stem if self.source else "beat_slicer")
        )
        if not self.slices or len(self.boundaries) < 2:
            return GrooveTemplate(
                name=groove_name, timing_jitter_beats=0.0, velocity_jitter=0
            )

        pat = self.to_pattern(timeline=timeline, bpm=bpm, name=groove_name)
        return extract_groove(
            pat.notes,
            name=groove_name,
            grid_beats=grid_beats,
            beats_per_bar=beats_per_bar,
        )

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Trigger slices via MIDI notes (`base_note + slice_index`)."""
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_sec = max_sustain_end_seconds(notes, cc_events, tl)
            if self.one_shot and self.slices:
                for n in notes:
                    idx = int(n.pitch) - self.base_note
                    if 0 <= idx < len(self.slices):
                        sl_end = tl.beats_to_seconds(n.start_beat) + (
                            self.slices[idx].num_samples / float(SAMPLE_RATE)
                        )
                        end_sec = max(end_sec, sl_end)
            total_sec = end_sec + max(0.25, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or not self.slices:
            return AudioBuffer.silence(max(0, total_samples))

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )
        pitch_auto = auto.get("pitch_semitones")

        pb_by_ch: dict[int, np.ndarray | None] = {}
        if pitch_bends:
            for ch in {int(n.channel) for n in notes}:
                ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == ch]
                if ch_pbs:
                    curve = self._build_pitch_bend_curve(ch_pbs, tl, total_samples)
                    pb_by_ch[ch] = (
                        curve if float(np.max(np.abs(curve))) > 1e-4 else None
                    )
                else:
                    pb_by_ch[ch] = None

        sustain_by_ch: dict[int, tuple[list[int], list[int]]] = {}
        cc10_by_ch: dict[int, np.ndarray | None] = {}
        expr_gain_by_ch: dict[int, np.ndarray | None] = {}
        if cc_events:
            for ch in {int(n.channel) for n in notes}:
                sustain_by_ch[ch] = self._extract_sustain_windows(
                    cc_events, tl, channel=ch
                )
                expr_gain_by_ch[ch] = self._build_expression_gain_curve(
                    cc_events, tl, total_samples, channel=ch
                )
                ch_cc10 = [
                    c
                    for c in cc_events
                    if int(c.controller) == 10 and int(c.channel) == ch
                ]
                cc10_by_ch[ch] = (
                    self._build_cc_curve(
                        ch_cc10,
                        10,
                        64,
                        tl,
                        total_samples,
                        channel=ch,
                        hold_default_before_first=True,
                    )
                    if ch_cc10
                    else None
                )

        sorted_notes = sorted(notes, key=lambda n: n.start_beat)
        present_pitches = {int(n.pitch) for n in sorted_notes}
        chokable_pitches = {
            target
            for trig, targets in self.choke_groups.items()
            if trig in present_pitches
            for target in targets
        }
        fade_n = max(8, round((self.choke_fade_ms / 1000.0) * SAMPLE_RATE))

        # Pre-process slices with any configured per-slice FXChain and optional tempo_sync stretch
        processed_slices: dict[int, AudioBuffer] = {}
        synced_slices: dict[tuple[int, float], AudioBuffer] = {}
        prev_pitch_by_ch_bs: dict[int, float] = {}

        def _local_bpm_at(beat: float) -> float:
            if not tl.tempo_points:
                return float(tl.bpm)
            eps_b = 0.01
            dt = tl.beats_to_seconds(beat + eps_b) - tl.beats_to_seconds(beat)
            return (60.0 * eps_b / dt) if dt > 1e-9 else float(tl.bpm)

        def _get_slice(idx: int, beat: float) -> AudioBuffer:
            if idx not in processed_slices:
                sl = self.slices[idx]
                fx = self.slice_fx.get(idx)
                processed_slices[idx] = fx.process(sl) if fx is not None else sl
            base_sl = processed_slices[idx]
            if (
                self.tempo_sync
                and self.source_bpm is not None
                and self.source_bpm > 0.0
            ):
                rate = _local_bpm_at(beat) / self.source_bpm
                if abs(rate - 1.0) > 1e-4:
                    rkey = (idx, round(rate, 4))
                    if rkey not in synced_slices:
                        synced_slices[rkey] = time_stretch_buffer(
                            base_sl, rate=rate, mode=self.warp_mode
                        )
                    return synced_slices[rkey]
            return base_sl

        out = np.zeros((2, total_samples), dtype=np.float32)
        # Retained ringing slices that may be choked: [pitch, start_idx, seg_copy]
        scheduled: list[list[Any]] = []

        for note in sorted_notes:
            pitch = int(note.pitch)
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue

            # Flush finished retained slices
            if scheduled:
                still_active: list[list[Any]] = []
                for voice in scheduled:
                    v_start = voice[1]
                    v_seg = voice[2]
                    if v_start + v_seg.shape[1] <= start_idx:
                        out[:, v_start : v_start + v_seg.shape[1]] += v_seg
                    else:
                        still_active.append(voice)
                scheduled = still_active

            idx = pitch - self.base_note
            valid_slice = 0 <= idx < len(self.slices)

            # Choke target ringing slices (explicit choke_groups or exclusive mono-slice mode)
            choke_targets = self.choke_groups.get(pitch)
            choke_all = self.exclusive and valid_slice
            if (choke_targets or choke_all) and scheduled:
                target_set = set(choke_targets) if choke_targets else set()
                for voice in scheduled:
                    v_pitch, v_start, v_seg = voice
                    if (choke_all or v_pitch in target_set) and v_start < start_idx:
                        v_end = v_start + v_seg.shape[1]
                        if v_end > start_idx:
                            cut_offset = start_idx - v_start
                            rem = v_seg.shape[1] - cut_offset
                            f_len = min(fade_n, rem)
                            if f_len > 0:
                                ramp = 0.5 * (
                                    1.0
                                    + np.cos(
                                        np.linspace(0.0, np.pi, f_len, dtype=np.float32)
                                    )
                                )
                                v_seg[:, cut_offset : cut_offset + f_len] *= ramp[
                                    np.newaxis, :
                                ]
                            if cut_offset + f_len < v_seg.shape[1]:
                                voice[2] = v_seg[:, : cut_offset + f_len]

            if not valid_slice:
                continue
            sl = _get_slice(idx, float(note.start_beat))
            slice_cfg = self.slice_configs.get(idx)
            ch = int(note.channel)

            tuning_semis = self._resolve_semitone_offset(
                note.pitch, note.pitch, note.fine_pitch_cents, tuning
            )
            if slice_cfg is not None:
                tuning_semis += slice_cfg.tune_semitones
            pb_curve = pb_by_ch.get(ch)
            prev_p = prev_pitch_by_ch_bs.get(ch)
            prev_pitch_by_ch_bs[ch] = float(note.pitch)
            has_glide_bs = (
                prev_p is not None
                and (note.slide or note.porta)
                and abs(float(prev_p) - float(note.pitch)) > 1e-4
            )
            expr = note.expression
            expr_pitch_pts = expr.pitch if expr is not None and expr.pitch else None
            has_pitch_mod = (
                abs(tuning_semis) > 1e-4
                or pb_curve is not None
                or pitch_auto is not None
                or bool(expr_pitch_pts)
                or has_glide_bs
            )

            if self.one_shot:
                if has_pitch_mod:
                    min_semis = tuning_semis
                    if pb_curve is not None and start_idx < pb_curve.size:
                        min_semis += float(np.min(pb_curve[start_idx:]))
                    if pitch_auto is not None and start_idx < pitch_auto.size:
                        min_semis += float(np.min(pitch_auto[start_idx:]))
                    if expr_pitch_pts:
                        min_semis += min(float(c) for _, c in expr_pitch_pts) / 100.0
                    if has_glide_bs and prev_p is not None:
                        min_semis += min(0.0, float(prev_p) - float(note.pitch))
                    min_ratio = float(2.0 ** (min(0.0, min_semis) / 12.0))
                    max_len = min(
                        math.ceil(sl.num_samples / max(1e-6, min_ratio)) + 2,
                        total_samples - start_idx,
                    )
                else:
                    max_len = min(sl.num_samples, total_samples - start_idx)
            else:
                dur_n = tl.note_duration_samples(note)
                if ch in sustain_by_ch:
                    s_downs, s_ups = sustain_by_ch[ch]
                    s_off = self._extend_for_sustain(
                        start_idx + dur_n, s_downs, s_ups, total_samples
                    )
                    dur_n = max(dur_n, s_off - start_idx)
                max_len = min(dur_n, total_samples - start_idx)
            if max_len <= 0:
                continue

            if has_pitch_mod:
                shift_curve = np.full(max_len, tuning_semis, dtype=np.float32)
                if pb_curve is not None:
                    shift_curve += pb_curve[start_idx : start_idx + max_len]
                if pitch_auto is not None:
                    shift_curve += pitch_auto[start_idx : start_idx + max_len]
                if expr_pitch_pts:
                    expr_cents = _eval_note_expression_curve(
                        expr_pitch_pts, note.start_beat, start_idx, max_len, tl
                    )
                    if expr_cents is not None:
                        shift_curve += expr_cents / np.float32(100.0)
                if has_glide_bs:
                    glide_bs = build_note_glide_semitones(note, prev_p, max_len)
                    if glide_bs is not None:
                        shift_curve += glide_bs
                seg = self._apply_pitch_bend_resample(sl.data, shift_curve, max_len)
                seg_len = seg.shape[1]
            else:
                seg_len = min(sl.num_samples, max_len)
                seg = sl.data[:, :seg_len].copy()

            if seg_len <= 0:
                continue
            if (seg_len < sl.num_samples and not has_pitch_mod) or (
                not self.one_shot and has_pitch_mod and seg_len == max_len
            ):
                _apply_declick_fadeout(seg, max_fade=self._fade_n)

            mx_off = (
                float(note.mod_x) - 0.5 if abs(float(note.mod_x) - 0.5) > 1e-4 else 0.0
            )
            my_off = (
                float(note.mod_y) - 0.5 if abs(float(note.mod_y) - 0.5) > 1e-4 else 0.0
            )
            if abs(mx_off) > 1e-4 or abs(my_off) > 1e-4:
                seg = apply_note_expression_post(
                    seg,
                    mod_x_offset=mx_off,
                    mod_y_offset=my_off,
                    resample_pitch=False,
                )

            if expr is not None and expr.timbre:
                timbre_seg = _eval_note_expression_curve(
                    expr.timbre,
                    note.start_beat,
                    start_idx,
                    seg_len,
                    tl,
                    clip_range=(0.0, 1.0),
                )
                if timbre_seg is not None:
                    fc_curve = 250.0 * np.power(
                        18000.0 / 250.0,
                        np.clip(timbre_seg.astype(np.float64), 0.0, 1.0),
                    )
                    seg = _apply_sfz_filter(
                        seg,
                        fil_type="lpf_2p",
                        cutoff_hz=float(fc_curve[0]),
                        resonance_db=0.0,
                        cutoff_curve_hz=fc_curve,
                    )

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            if slice_cfg is not None and abs(slice_cfg.gain_db) > 1e-6:
                vel_gain *= float(10.0 ** (slice_cfg.gain_db / 20.0))
            seg *= vel_gain
            if expr is not None and expr.pressure:
                pres_seg = _eval_note_expression_curve(
                    expr.pressure,
                    note.start_beat,
                    start_idx,
                    seg_len,
                    tl,
                    clip_range=(0.0, 1.0),
                )
                if pres_seg is not None:
                    seg *= pres_seg[np.newaxis, :]

            base_pan = float(note.pan) + (
                slice_cfg.pan if slice_cfg is not None else 0.0
            )
            cc10_full = cc10_by_ch.get(ch)
            if cc10_full is not None:
                pan_curve = np.clip(
                    base_pan + _cc10_to_pan(cc10_full[start_idx : start_idx + seg_len]),
                    -1.0,
                    1.0,
                )
                _apply_equal_power_pan(seg, pan_curve)
            else:
                _apply_equal_power_pan(seg, float(np.clip(base_pan, -1.0, 1.0)))

            expr_gain = expr_gain_by_ch.get(ch)
            if expr_gain is not None:
                seg *= expr_gain[start_idx : start_idx + seg_len][np.newaxis, :]

            if self.exclusive or pitch in chokable_pitches:
                scheduled.append([pitch, start_idx, seg])
            else:
                out[:, start_idx : start_idx + seg_len] += seg

        for _, v_start, v_seg in scheduled:
            out[:, v_start : v_start + v_seg.shape[1]] += v_seg

        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)
        if "cutoff_hz" in auto:
            out = self._apply_block_lowpass(out, auto["cutoff_hz"])

        return AudioBuffer(out)

    def to_drum_kit(
        self,
        *,
        start_note: int | None = None,
        midi_notes: Sequence[int] | None = None,
        mapping: str = "chromatic",
        pad_names: Sequence[str] | None = None,
        gain_db: float | Sequence[float] | Mapping[int, float] | None = None,
        pan: float | Sequence[float] | Mapping[int, float] | None = None,
        tune_semitones: float | Sequence[float] | Mapping[int, float] | None = None,
        vel_to_gain_db: float = 0.0,
        choke_groups: Mapping[int, Sequence[int]] | None = None,
        exclusive: bool | None = None,
        choke_fade_ms: float | None = None,
        include_fx: bool = True,
        skip_empty: bool = True,
    ) -> Any:
        """Convert this slicer's slices into a playable :class:`DrumKit`.

        Inherits per-slice gain, pan, tuning, FX, choke groups, and exclusivity
        from the :class:`BeatSlicer` unless explicitly overridden.
        """
        from typing import cast

        from vibewhl.instruments.drum_kit import DrumKit, _process_pad_buffer

        eff_start = self.base_note if start_note is None else int(start_note)
        eff_exclusive = self.exclusive if exclusive is None else bool(exclusive)
        eff_choke_fade = (
            self.choke_fade_ms if choke_fade_ms is None else float(choke_fade_ms)
        )
        eff_gain: float | Sequence[float] | Mapping[int, float] = (
            {idx: cfg.gain_db for idx, cfg in self.slice_configs.items()}
            if gain_db is None
            else gain_db
        )
        eff_pan: float | Sequence[float] | Mapping[int, float] = (
            {idx: cfg.pan for idx, cfg in self.slice_configs.items()}
            if pan is None
            else pan
        )
        eff_tune: float | Sequence[float] | Mapping[int, float] = (
            {idx: cfg.tune_semitones for idx, cfg in self.slice_configs.items()}
            if tune_semitones is None
            else tune_semitones
        )
        eff_choke = self.choke_groups if choke_groups is None else choke_groups
        kit = DrumKit.from_audio_slices(
            self.slices,
            start_note=eff_start,
            midi_notes=midi_notes,
            mapping=cast(Any, mapping),
            pad_names=pad_names,
            gain_db=eff_gain,
            pan=eff_pan,
            tune_semitones=eff_tune,
            vel_to_gain_db=vel_to_gain_db,
            choke_groups=eff_choke,
            exclusive=eff_exclusive,
            choke_fade_ms=eff_choke_fade,
            skip_empty=skip_empty,
        )
        if include_fx and self.slice_fx:
            pad_notes = sorted(kit._pad_configs)
            for idx, sl in enumerate(self.slices):
                if skip_empty and sl.num_samples == 0:
                    continue
                fx_chain = self.slice_fx.get(idx)
                if fx_chain is None:
                    continue
                target_note = (
                    int(midi_notes[idx])
                    if midi_notes is not None and idx < len(midi_notes)
                    else (pad_notes[idx] if idx < len(pad_notes) else eff_start + idx)
                )
                pad = kit._pad_configs.get(target_note)
                if pad is not None and pad.layers and pad.layers[0].buffer is not None:
                    pad.fx = fx_chain
                    pad.layers[0].buffer = _process_pad_buffer(
                        sl,
                        gain_db=pad.gain_db,
                        pan=pad.pan,
                        tune_semitones=pad.tune_semitones,
                        fx=fx_chain,
                    )
        return kit

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external filesystem audio source and any per-slice FX assets."""
        src = getattr(self, "source", None)
        if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
            resolved = resolve_asset_path(
                src,
                asset_type="audio",
                source_surface="BeatSlicer",
                must_exist=False,
            )
            yield AssetReference(
                original_path=str(src),
                asset_type="audio",
                source_surface="BeatSlicer",
                resolved_path=resolved,
            )
        if self.slice_fx:
            from vibewhl.core._asset_resolver import iter_fx_assets

            for slice_idx, fx_chain in sorted(self.slice_fx.items()):
                yield from iter_fx_assets(
                    fx_chain, surface_prefix=f"BeatSlicer.slice_fx[{slice_idx}]"
                )
