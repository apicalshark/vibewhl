"""Tempo- and meter-aware metronome / click track synthesizer with count-in (F7).

Uses the bundled ``metronome01.ogg`` (accented downbeat) and ``metronome02.ogg``
(regular beat / subdivision) samples when available, with a deterministic
pure-NumPy woodblock synthesis fallback.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import Timeline
from vibewhl.theory.meter import MeterMap

_METRONOME_DIR = Path(__file__).resolve().parent.parent / "data" / "samples" / "misc"
_SAMPLE_CACHE: dict[str, AudioBuffer] = {}


def _synthesize_woodblock(freq_hz: float, *, duration_s: float = 0.035) -> AudioBuffer:
    n = max(64, round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    env = np.exp(-t / 0.007)
    att = min(n, max(1, int(0.0005 * SAMPLE_RATE)))
    env[:att] *= np.linspace(0.0, 1.0, att)
    sig = (
        0.75 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * freq_hz * 2.71 * t)
    ) * env
    arr = np.vstack([sig, sig]).astype(np.float32) * np.float32(0.8)
    return AudioBuffer(arr, SAMPLE_RATE)


def _load_click_sample(accent: bool) -> AudioBuffer:
    key = "accent" if accent else "regular"
    if key in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[key]
    filename = "metronome02.ogg" if accent else "metronome01.ogg"
    path = _METRONOME_DIR / filename
    if path.is_file():
        try:
            from vibewhl.core.stream import read_audio_file

            buf = read_audio_file(path)
            _SAMPLE_CACHE[key] = buf
            return buf
        except (OSError, ValueError, RuntimeError):  # fallback to woodblock
            buf = _synthesize_woodblock(1650.0 if accent else 1100.0)
            _SAMPLE_CACHE[key] = buf
            return buf
    buf = _synthesize_woodblock(1650.0 if accent else 1100.0)
    _SAMPLE_CACHE[key] = buf
    return buf


def _beat_events(
    timeline: Timeline,
    meter_map: MeterMap | None,
    total_beats: float,
    *,
    count_in_bars: int = 0,
) -> tuple[list[tuple[float, bool]], float]:
    """Return ``([(beat_pos, is_downbeat), ...], count_in_beats)`` across count-in + song."""
    ci_bars = int(count_in_bars)
    if ci_bars < 0:
        raise ParameterValidationError(
            f"count_in_bars must be >= 0, got {count_in_bars}"
        )

    if meter_map is not None:
        m0 = meter_map.meter_at_beat(0.0)
        bar0_beats = float(m0.beats_per_bar)
    else:
        bar0_beats = float(timeline.beats_per_bar)

    count_in_beats = ci_bars * bar0_beats
    events: list[tuple[float, bool]] = []

    # Count-in beats (0 .. count_in_beats)
    if ci_bars > 0:
        step = 1.0
        if meter_map is not None:
            m0 = meter_map.meter_at_beat(0.0)
            step = 4.0 / float(m0.denominator)
        b = 0.0
        bar_idx = 0
        while b < count_in_beats - 1e-6:
            is_down = abs(b - bar_idx * bar0_beats) < 1e-4
            events.append((b, is_down))
            b += step
            while (bar_idx + 1) * bar0_beats <= b + 1e-4:
                bar_idx += 1

    # Song beats shifted by count_in_beats
    if meter_map is not None:
        b = 0.0
        while b < total_beats - 1e-6:
            mc = meter_map.meter_at_beat(b)
            bar_len = float(mc.beats_per_bar)
            beat_step = 4.0 / float(mc.denominator)
            bar_start = b
            # Emit clicks for this bar
            pos = bar_start
            first = True
            while pos < min(total_beats - 1e-6, bar_start + bar_len - 1e-6):
                events.append((count_in_beats + pos, first))
                first = False
                pos += beat_step
            b = bar_start + bar_len
    else:
        bpb = max(1, round(float(timeline.beats_per_bar)))
        b = 0.0
        idx = 0
        while b < total_beats - 1e-6:
            events.append((count_in_beats + b, (idx % bpb) == 0))
            b += 1.0
            idx += 1

    return events, count_in_beats


def render_click_track(
    timeline: Timeline,
    total_beats: float,
    *,
    meter_map: MeterMap | None = None,
    gain_db: float = -6.0,
    count_in_bars: int = 0,
    total_samples: int | None = None,
) -> tuple[AudioBuffer, int]:
    """Synthesize a stereo tempo/meter-aware click track.

    Returns ``(click_buffer, count_in_samples)`` where ``count_in_samples`` is
    the exact sample offset by which the song audio should be delayed when
    ``count_in_bars > 0``.
    """
    if not math.isfinite(float(total_beats)) or float(total_beats) < 0.0:
        raise ParameterValidationError(
            f"total_beats must be finite and >= 0, got {total_beats}",
            parameter="total_beats",
            value=total_beats,
        )
    if not math.isfinite(float(gain_db)):
        raise ParameterValidationError(
            f"gain_db must be finite, got {gain_db}",
            parameter="gain_db",
            value=gain_db,
        )
    if total_samples is not None and int(total_samples) < 0:
        raise ParameterValidationError(
            f"total_samples must be >= 0, got {total_samples}",
            parameter="total_samples",
            value=total_samples,
        )
    tb = max(0.0, float(total_beats))
    mm = meter_map if meter_map is not None else getattr(timeline, "meter_map", None)
    events, count_in_beats = _beat_events(
        timeline, mm, tb, count_in_bars=int(count_in_bars)
    )

    # Compute count-in duration using initial tempo at beat 0
    bpm0 = (
        float(timeline.bpm_at(0.0))
        if hasattr(timeline, "bpm_at")
        else float(timeline.bpm)
    )
    count_in_sec = count_in_beats * 60.0 / max(1e-6, bpm0)
    count_in_samples = max(0, round(count_in_sec * SAMPLE_RATE))

    song_samples = (
        int(total_samples)
        if total_samples is not None
        else max(1, int(timeline.beats_to_samples(tb)))
    )
    out_len = count_in_samples + song_samples
    out = np.zeros((2, out_len), dtype=np.float32)

    accent_buf = _load_click_sample(True)
    regular_buf = _load_click_sample(False)
    gain_lin = np.float32(10.0 ** (float(gain_db) / 20.0))

    for beat_pos, is_down in events:
        if beat_pos < count_in_beats - 1e-6:
            sample_pos = round((beat_pos * 60.0 / max(1e-6, bpm0)) * SAMPLE_RATE)
        else:
            song_beat = beat_pos - count_in_beats
            sample_pos = count_in_samples + int(timeline.beats_to_samples(song_beat))
        if sample_pos < 0 or sample_pos >= out_len:
            continue
        src = accent_buf if is_down else regular_buf
        seg_n = min(out_len - sample_pos, src.num_samples)
        if seg_n > 0:
            out[:, sample_pos : sample_pos + seg_n] += src.data[:, :seg_n] * gain_lin

    return AudioBuffer(out, SAMPLE_RATE), count_in_samples


def prepend_count_in(
    buf: AudioBuffer,
    count_in_samples: int,
) -> AudioBuffer:
    """Prepend ``count_in_samples`` of silence to ``buf``."""
    validate_audio_buffer(buf, parameter="buf")
    if isinstance(count_in_samples, bool) or not isinstance(count_in_samples, int):
        raise ParameterValidationError(
            f"count_in_samples must be an integer, got {count_in_samples!r}",
            parameter="count_in_samples",
            value=count_in_samples,
        )
    if count_in_samples < 0:
        raise ParameterValidationError(
            f"count_in_samples must be >= 0, got {count_in_samples}",
            parameter="count_in_samples",
            value=count_in_samples,
        )
    if count_in_samples == 0:
        return buf
    pad = np.zeros((2, int(count_in_samples)), dtype=np.float32)
    return AudioBuffer(np.concatenate([pad, buf.data], axis=1), buf.sample_rate)


def mix_click_track_into_audio(
    buf: AudioBuffer,
    timeline: Timeline,
    total_beats: float,
    *,
    meter_map: MeterMap | None = None,
    click_track: bool = False,
    click_gain_db: float = -6.0,
    count_in_bars: int = 0,
) -> tuple[AudioBuffer, int]:
    """Mix a tempo/meter-aware click track and/or prepend count-in onto ``buf``."""
    validate_audio_buffer(buf, parameter="buf")
    if not math.isfinite(float(total_beats)) or float(total_beats) < 0.0:
        raise ParameterValidationError(
            f"total_beats must be finite and >= 0, got {total_beats}",
            parameter="total_beats",
            value=total_beats,
        )
    if not math.isfinite(float(click_gain_db)):
        raise ParameterValidationError(
            f"click_gain_db must be finite, got {click_gain_db}",
            parameter="click_gain_db",
            value=click_gain_db,
        )
    if int(count_in_bars) < 0:
        raise ParameterValidationError(
            f"count_in_bars must be >= 0, got {count_in_bars}",
            parameter="count_in_bars",
            value=count_in_bars,
        )
    if not click_track and int(count_in_bars) <= 0:
        return buf, 0
    click_buf, ci_samples = render_click_track(
        timeline,
        total_beats,
        meter_map=meter_map,
        gain_db=click_gain_db,
        count_in_bars=count_in_bars,
        total_samples=buf.num_samples,
    )
    shifted = prepend_count_in(buf, ci_samples)
    out = shifted.data.copy()
    if click_track:
        n = min(out.shape[1], click_buf.num_samples)
        out[:, :n] += click_buf.data[:, :n]
    elif ci_samples > 0:
        # Count-in clicks only during the count-in region when click_track=False
        n = min(ci_samples, click_buf.num_samples)
        out[:, :n] += click_buf.data[:, :n]
    return AudioBuffer(out, buf.sample_rate), ci_samples


__all__ = [
    "mix_click_track_into_audio",
    "prepend_count_in",
    "render_click_track",
]
