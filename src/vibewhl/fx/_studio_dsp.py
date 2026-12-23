"""Leaf studio DSP primitives (`transient_shaper`, `ducked_dark_echo`, `de_harsh_eq`).

Extracted out of ``vibewhl.fx.studio_chains`` so ``vibewhl.fx.chain`` can wrap
these stages without forming a cycle with ``vibewhl.fx.studio_chains``.
"""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
from pedalboard import PeakFilter, Pedalboard


class _LazyScipySignal:
    def __getattr__(self, name: str) -> Any:
        from scipy import signal as _sig

        return getattr(_sig, name)


signal: Any = _LazyScipySignal()

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import safe_sosfilt
from vibewhl.core.params import Param
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.effects import note_value_to_seconds
from vibewhl.fx.reverb import ping_pong_delay

__all__ = [
    "de_harsh_eq",
    "ducked_dark_echo",
    "transient_shaper",
]


# ------------------------------------------------------------------ Anti-Harshness & Studio Primitives


def transient_shaper(
    buf: AudioBuffer,
    *,
    attack: Annotated[
        float,
        Param(
            min=-1.0,
            max=1.0,
            unit="ratio",
            description="Attack transient boost (>0) or soften (<0)",
        ),
    ] = 0.35,
    sustain: Annotated[
        float,
        Param(
            min=-1.0,
            max=1.0,
            unit="ratio",
            description="Sustain tail boost (>0) or tighten (<0)",
        ),
    ] = 0.0,
    ceiling_db: Annotated[
        float | None,
        Param(unit="dBFS", description="Optional output peak guard ceiling"),
    ] = None,
) -> AudioBuffer:
    """Level-independent differential-envelope transient shaper.

    - `attack` in `[-1.0, +1.0]`: boost (>0) or soften (<0) percussive attack transients.
    - `sustain` in `[-1.0, +1.0]`: boost (>0) or tighten (<0) body/sustain tail.
    - `ceiling_db`, when provided, applies a uniform output guard after shaping.
      The default leaves level-independent shaping unclamped.

    The transient/sustain detector is a *relative* fast-vs-slow envelope ratio
    with a tiny scale-relative denominator, so identical waveforms at ``-36``
    and ``-3 dBFS`` receive the same attack/tail gain (within numerical noise).
    A neutral setting (``attack=0, sustain=0``) passes the input bit-identically.
    """
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    if abs(float(attack)) < 1e-12 and abs(float(sustain)) < 1e-12:
        return AudioBuffer(buf.data.copy())

    mono_abs = 0.5 * (np.abs(x[0]) + np.abs(x[1]))

    # Fast (~4 ms) vs slow (~35 ms) one-pole followers.  Both are linear, so
    # their ratio is scale-invariant across the full working dynamic range.
    sos_fast = signal.butter(1, 40.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_slow = signal.butter(1, 4.5, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    env_fast = safe_sosfilt(sos_fast, mono_abs)
    env_slow = safe_sosfilt(sos_slow, mono_abs)

    # Scale-relative epsilon preserves exact level independence at -36 dBFS.
    peak_level = float(np.max(mono_abs)) if mono_abs.size else 0.0
    eps = max(1e-12, 1e-6 * peak_level)
    diff = (env_fast - env_slow) / (env_slow + eps)

    # 3% dead zone (matching LYNX Strike-style neutral band) rejects steady tones.
    dead = 0.03
    att_sig = np.clip((diff - dead) / (1.0 - dead), 0.0, 2.0)
    sus_sig = np.clip((-diff - dead) / (1.0 - dead), 0.0, 1.5)

    gain_db = (
        float(np.clip(attack, -1.0, 1.0)) * 5.0 * att_sig
        + float(np.clip(sustain, -1.0, 1.0)) * 6.0 * sus_sig
    )
    gain_lin = np.power(10.0, np.clip(gain_db, -12.0, 12.0) / 20.0)
    shaped = x * gain_lin[np.newaxis, :]
    if ceiling_db is not None:
        peak = float(np.max(np.abs(shaped))) if shaped.size else 0.0
        ceiling = float(10.0 ** (float(ceiling_db) / 20.0))
        if peak > ceiling > 0.0:
            shaped *= ceiling / peak
    return AudioBuffer(shaped.astype(np.float32))


def ducked_dark_echo(
    buf: AudioBuffer,
    *,
    bpm: Annotated[
        float, Param(min=1.0, unit="BPM", description="Tempo in beats per minute")
    ] = 120.0,
    note: str = "4n",
    feedback: Annotated[
        float,
        Param(min=0.0, max=0.85, unit="ratio", description="Ping-pong feedback amount"),
    ] = 0.35,
    mix: Annotated[
        float,
        Param(min=0.0, max=1.0, unit="ratio", description="Echo return wet level"),
    ] = 0.25,
    hp_hz: Annotated[
        float,
        Param(
            min=20.0, max=21600.0, unit="Hz", description="Wet high-pass filter cutoff"
        ),
    ] = 280.0,
    lp_hz: Annotated[
        float,
        Param(
            min=20.0, max=21600.0, unit="Hz", description="Wet low-pass filter cutoff"
        ),
    ] = 6000.0,
    duck_amount: Annotated[
        float,
        Param(
            min=0.0,
            max=0.85,
            unit="ratio",
            description="Dry-signal envelope ducking depth",
        ),
    ] = 0.40,
    wet_only: bool = False,
) -> AudioBuffer:
    """Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal.

    Set `wet_only=True` for shared Send/Return Aux buses so zero dry signal bleeds through.
    """
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if mix <= 0.0:
        return (
            AudioBuffer.silence(buf.num_samples)
            if wet_only
            else AudioBuffer(buf.data.copy())
        )
    delay_sec = note_value_to_seconds(note, bpm)
    # Render 100% wet dark filtered ping-pong delay
    wet_full = ping_pong_delay(
        buf,
        delay_seconds=delay_sec,
        feedback=feedback,
        mix=1.0,
        hp_hz=hp_hz,
        lp_hz=lp_hz,
    )
    wet_sig = wet_full.data.astype(np.float64)

    # Envelope follower on dry signal ducks the echo return so leads stay crystal clear.
    # Level-normalized: duck depth is relative to program RMS, not an absolute threshold
    # (the old fixed x4 gain barely ducked quiet sources).
    env_sig = 0.5 * (
        np.abs(buf.data[0].astype(np.float64)) + np.abs(buf.data[1].astype(np.float64))
    )
    dry_env = safe_sosfilt(
        signal.butter(1, 12.0, btype="lowpass", fs=SAMPLE_RATE, output="sos"),
        env_sig,
    )
    ref_rms = float(np.sqrt(np.mean(env_sig**2))) + 1e-12
    duck_clamped = float(np.clip(duck_amount, 0.0, 0.85))
    duck_gain = 1.0 - duck_clamped * np.clip(dry_env / (1.2 * ref_rms), 0.0, 1.0)
    m = float(np.clip(mix, 0.0, 1.0))
    wet_ducked = wet_sig * duck_gain[np.newaxis, :] * m
    out = wet_ducked if wet_only else (buf.data.astype(np.float64) + wet_ducked)
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def de_harsh_eq(
    buf: AudioBuffer,
    *,
    harsh_cut_db: Annotated[
        float, Param(unit="dB", description="2.8 kHz ear-fatigue peak adjustment")
    ] = -3.0,
    mud_cut_db: Annotated[
        float, Param(unit="dB", description="300 Hz low-mid mud adjustment")
    ] = -1.8,
    cymbal_tame_db: Annotated[
        float, Param(unit="dB", description="9.5 kHz high-frequency sizzle adjustment")
    ] = -2.0,
) -> AudioBuffer:
    """Studio anti-harshness EQ: carves 2.8 kHz ear-fatigue peak, 300 Hz mud, and 9.5 kHz fizz."""

    board = Pedalboard(
        [
            PeakFilter(cutoff_frequency_hz=300.0, gain_db=float(mud_cut_db), q=1.2),
            PeakFilter(cutoff_frequency_hz=2800.0, gain_db=float(harsh_cut_db), q=2.0),
            PeakFilter(
                cutoff_frequency_hz=9500.0, gain_db=float(cymbal_tame_db), q=1.4
            ),
        ]
    )
    return AudioBuffer(
        run_pedalboard(board, buf.data, buf.sample_rate, reset=True),
        buf.sample_rate,
    )
