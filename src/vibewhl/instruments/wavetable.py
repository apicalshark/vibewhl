"""Polyphonic bandlimited Wavetable Synthesizer powered by .bin mipmap wavetables."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.sample_library import load_wavetable


def _select_mipmap(mipmaps: tuple[np.ndarray, ...], freq_hz: float) -> np.ndarray:
    """Pick the highest-resolution bandlimited mipmap whose period fits `SAMPLE_RATE / freq_hz`."""
    period = SAMPLE_RATE / max(15.0, freq_hz)
    # Pick the largest table with length <= period * 2 (or finest table for very low notes)
    chosen = mipmaps[0]
    for tbl in mipmaps:
        if tbl.size <= period * 2.0:
            chosen = tbl
        else:
            break
    return chosen


def _sample_table(table: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Linearly interpolate a periodic 1D wavetable at normalized phase in [0, 1)."""
    n = table.size
    pos = (phase % 1.0) * n
    idx0 = np.floor(pos).astype(np.int64) % n
    idx1 = (idx0 + 1) % n
    frac = (pos - np.floor(pos)).astype(np.float32)
    return table[idx0] * (1.0 - frac) + table[idx1] * frac


class WavetableSynth:
    """Polyphonic bandlimited wavetable synth using `moog`/`saw`/`sqr`/`tri` mipmaps."""

    def __init__(
        self,
        wavetable: str = "moog",
        *,
        wavetable_b: str | None = None,
        morph: float = 0.0,
        unison_detune_cents: float = 10.0,
        cutoff_hz: float = 4200.0,
        attack_s: float = 0.01,
        decay_s: float = 0.22,
        sustain: float = 0.72,
        release_s: float = 0.25,
    ) -> None:
        self.wavetable = wavetable
        self.wavetable_b = wavetable_b
        self.morph = float(np.clip(morph, 0.0, 1.0))
        self.unison_detune_cents = float(unison_detune_cents)
        self.cutoff_hz = float(cutoff_hz)
        self.attack_s = float(attack_s)
        self.decay_s = float(decay_s)
        self.sustain = float(sustain)
        self.release_s = float(release_s)

        self._mipmaps_a = load_wavetable(wavetable)
        self._mipmaps_b = load_wavetable(wavetable_b) if wavetable_b else None

    def _render_voice(self, freq_hz: float, note_n: int, voice_n: int) -> np.ndarray:
        t = np.arange(voice_n, dtype=np.float64) / SAMPLE_RATE
        det = float(2.0 ** (self.unison_detune_cents / 1200.0))
        tbl_a = _select_mipmap(self._mipmaps_a, freq_hz)
        tbl_b = _select_mipmap(self._mipmaps_b, freq_hz) if self._mipmaps_b is not None else None

        def _osc(f: float) -> np.ndarray:
            ph = (f * t) % 1.0
            sig = _sample_table(tbl_a, ph)
            if tbl_b is not None and self.morph > 1e-4:
                sig = sig * (1.0 - self.morph) + _sample_table(tbl_b, ph) * self.morph
            return sig

        left = 0.6 * _osc(freq_hz) + 0.4 * _osc(freq_hz / det)
        right = 0.6 * _osc(freq_hz) + 0.4 * _osc(freq_hz * det)

        # ADSR envelope
        env = np.zeros(voice_n, dtype=np.float32)
        att_n = max(1, round(self.attack_s * SAMPLE_RATE))
        dec_n = max(1, round(self.decay_s * SAMPLE_RATE))
        rel_n = max(1, round(self.release_s * SAMPLE_RATE))
        gate_end = min(voice_n, max(1, note_n))
        a_end = min(gate_end, att_n)
        env[:a_end] = np.linspace(0.0, 1.0, a_end, dtype=np.float32)
        d_end = min(gate_end, a_end + dec_n)
        if d_end > a_end:
            env[a_end:d_end] = np.linspace(1.0, self.sustain, d_end - a_end, dtype=np.float32)
        if gate_end > d_end:
            env[d_end:gate_end] = self.sustain
        r_end = min(voice_n, gate_end + rel_n)
        if r_end > gate_end:
            start_v = float(env[gate_end - 1])
            env[gate_end:r_end] = np.linspace(start_v, 0.0, r_end - gate_end, dtype=np.float32)

        stereo = np.vstack([left, right]).astype(np.float32) * env[np.newaxis, :]
        if self.cutoff_hz < SAMPLE_RATE * 0.45:
            fc = float(np.clip(self.cutoff_hz, 40.0, SAMPLE_RATE * 0.45))
            sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
            stereo = signal.sosfilt(sos, stereo, axis=1).astype(np.float32)
        return stereo * 0.45

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
    ) -> AudioBuffer:
        """Render polyphonic `NoteEvent`s using bandlimited mipmap wavetables."""
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + max(self.release_s, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return AudioBuffer.silence(0)

        out = np.zeros((2, total_samples), dtype=np.float32)
        rel_n = round(self.release_s * SAMPLE_RATE)

        for note in notes:
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            note_n = tl.beats_to_samples(note.duration_beats)
            voice_n = min(note_n + rel_n, total_samples - start_idx)
            if voice_n <= 0:
                continue
            freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            out[:, start_idx : start_idx + voice_n] += (
                self._render_voice(freq, note_n, voice_n) * vel
            )

        return AudioBuffer(np.clip(out, -1.0, 1.0))
