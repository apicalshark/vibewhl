"""LYNX-inspired one-knob mixing macros (Goal Knobs), Channel Chain Presets, and anti-harshness FX.

Clean-room Python/NumPy/SciPy/Pedalboard implementations operating on canonical
stereo (2, N) float32 @ 48 kHz AudioBuffers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.dsp import safe_sosfilt
from vibewhl.fx.chain import FXChain
from vibewhl.fx.console import console_strip
from vibewhl.fx.effects import note_value_to_seconds
from vibewhl.fx.reverb import ping_pong_delay

GOAL_KNOB_NAMES: tuple[str, ...] = (
    "warm",
    "brighter",
    "bass",
    "punch",
    "level",
    "dirty",
    "room",
    "echo",
    "de_harsh",
)

__all__ = [
    "CHANNEL_CHAIN_PRESETS",
    "GOAL_KNOB_NAMES",
    "console_strip",
    "de_harsh_eq",
    "ducked_dark_echo",
    "get_channel_chain",
    "goal_knob",
    "transient_shaper",
]

# ------------------------------------------------------------------ Anti-Harshness & Studio Primitives


def transient_shaper(
    buf: AudioBuffer,
    *,
    attack: Annotated[
        float, Param(min=-1.0, max=1.0, unit="ratio", description="Attack transient boost (>0) or soften (<0)")
    ] = 0.35,
    sustain: Annotated[
        float, Param(min=-1.0, max=1.0, unit="ratio", description="Sustain tail boost (>0) or tighten (<0)")
    ] = 0.0,
    ceiling_db: Annotated[
        float | None, Param(unit="dBFS", description="Optional output peak guard ceiling")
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

    gain_db = float(np.clip(attack, -1.0, 1.0)) * 5.0 * att_sig + float(
        np.clip(sustain, -1.0, 1.0)
    ) * 6.0 * sus_sig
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
    bpm: Annotated[float, Param(min=1.0, unit="BPM", description="Tempo in beats per minute")] = 120.0,
    note: str = "4n",
    feedback: Annotated[float, Param(min=0.0, max=0.85, unit="ratio", description="Ping-pong feedback amount")] = 0.35,
    mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Echo return wet level")] = 0.25,
    hp_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="Wet high-pass filter cutoff")] = 280.0,
    lp_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="Wet low-pass filter cutoff")] = 6000.0,
    duck_amount: Annotated[float, Param(min=0.0, max=0.85, unit="ratio", description="Dry-signal envelope ducking depth")] = 0.40,
    wet_only: bool = False,
) -> AudioBuffer:
    """Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal.

    Set `wet_only=True` for shared Send/Return Aux buses so zero dry signal bleeds through.
    """
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if mix <= 0.0:
        return AudioBuffer.silence(buf.num_samples) if wet_only else AudioBuffer(buf.data.copy())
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
    env_sig = 0.5 * (np.abs(buf.data[0].astype(np.float64)) + np.abs(buf.data[1].astype(np.float64)))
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
    harsh_cut_db: Annotated[float, Param(unit="dB", description="2.8 kHz ear-fatigue peak adjustment")] = -3.0,
    mud_cut_db: Annotated[float, Param(unit="dB", description="300 Hz low-mid mud adjustment")] = -1.8,
    cymbal_tame_db: Annotated[float, Param(unit="dB", description="9.5 kHz high-frequency sizzle adjustment")] = -2.0,
) -> AudioBuffer:
    """Studio anti-harshness EQ: carves 2.8 kHz ear-fatigue peak, 300 Hz mud, and 9.5 kHz fizz."""
    chain = (
        FXChain()
        .peak_eq(300.0, float(mud_cut_db), q=1.2)
        .peak_eq(2800.0, float(harsh_cut_db), q=2.0)
        .peak_eq(9500.0, float(cymbal_tame_db), q=1.4)
    )
    return chain.process(buf)


# ------------------------------------------------------------------ 9 One-Knob Mixing Macros (Goal Knobs)


def goal_knob(
    name: Literal["warm", "brighter", "bass", "punch", "level", "dirty", "room", "echo", "de_harsh"],
    amount: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="One-knob macro intensity")] = 0.5,
    *,
    bpm: Annotated[float, Param(min=1.0, unit="BPM", description="Tempo for tempo-synced echo macro")] = 120.0,
) -> FXChain:
    """Return an FXChain implementing one of the 9 LYNX-inspired one-knob mixing macros.

    Available knobs (`amount` in `0.0..1.0`):
    - `warm`: Tube/tape saturation + dark tone tilt + 12.6–15.9 kHz LPF + auto-gain.
    - `brighter`: Smooth air shelf (capped cleanly) + output trim so it never gets harsh.
    - `bass`: +90 Hz low shelf, -300 Hz mud carve, mono sub tighten, auto-trim.
    - `punch`: Level-independent transient shaper with -3.1 dBFS soft guard.
    - `level`: Smooth opto-style compression (10ms attack, gentle makeup <= +2.7 dB).
    - `dirty`: Parallel gritty saturation blended with 20%+ dry signal.
    - `room`: Dark HPF/LPF convolution room reverb (0.4–2.0s RT60, 200 Hz HPF, 5.2 kHz LPF).
    - `echo`: Tempo-synced 1/4 dark ducked ping-pong echo (280 Hz–6 kHz).
    - `de_harsh`: Ear-fatigue tame at 2.8 kHz, 300 Hz mud cut, and 9.5 kHz sizzle control.
    """
    a = float(np.clip(amount, 0.0, 1.0))
    key = name.strip().lower()
    chain = FXChain()
    if a <= 1e-4:
        return chain

    if key == "warm":
        drive_db = 2.0 + 10.0 * a
        lp_hz = 15900.0 - 3300.0 * a
        chain.saturate(drive_db=drive_db, mix=0.25 + 0.55 * a)
        chain.lowpass(lp_hz).high_shelf(4500.0, -1.5 * a).gain(-0.8 * a)
    elif key == "brighter":
        chain.high_shelf(8500.0, 3.2 * a).peak_eq(2800.0, -1.0 * a, q=2.0).gain(-1.3 * a)
    elif key == "bass":
        chain.low_shelf(90.0, 4.5 * a).peak_eq(300.0, -2.5 * a, q=1.2).mono_below(120.0).gain(-1.2 * a)
    elif key == "punch":
        chain.transient_shaper(attack=0.75 * a, sustain=-0.15 * a, ceiling_db=-3.1)
    elif key == "level":
        chain.compressor(
            threshold_db=-12.0 - 12.0 * a,
            ratio=2.2 + 2.3 * a,
            attack_ms=10.0,
            release_ms=110.0,
        ).gain(min(2.7, 2.7 * a))
    elif key == "dirty":
        chain.waveshaper(drive=0.3 + 0.9 * a, mode="asym", mix=min(0.8, 0.25 + 0.55 * a)).lowpass(
            9500.0 - 2500.0 * a
        )
    elif key == "room":
        rt60 = 0.45 + 1.55 * a
        chain.convolution_reverb(
            preset="tight_room",
            rt60_sec=rt60,
            pre_delay_ms=16.0,
            wet=0.15 + 0.35 * a,
            dry=1.0,
            hp_hz=200.0,
            lp_hz=5200.0,
        )
    elif key == "echo":
        chain.ducked_dark_echo(
            bpm=bpm,
            note="4n",
            feedback=0.20 + 0.35 * a,
            mix=0.12 + 0.30 * a,
            hp_hz=280.0,
            lp_hz=6000.0,
            duck_amount=0.40,
        )
    elif key == "de_harsh":
        chain.de_harsh_eq(
            harsh_cut_db=-4.0 * a,
            mud_cut_db=-2.2 * a,
            cymbal_tame_db=-3.5 * a,
        )
    else:
        valid = ", ".join(GOAL_KNOB_NAMES)
        raise ValueError(f"Unknown goal knob '{name}'. Valid: {valid}")
    return chain


# ------------------------------------------------------------------ 12 Channel Chain Presets


def _build_tight_kit(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(32.0)
        .transient_shaper(attack=0.45, sustain=-0.20)
        .peak_eq(300.0, -2.0, q=1.3)
        .peak_eq(2800.0, -1.8, q=2.0)
        .lowpass(15500.0)
        .compressor(threshold_db=-14.0, ratio=3.0, attack_ms=12.0, release_ms=70.0)
    )


def _build_smash_room(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(45.0)
        .compressor(threshold_db=-22.0, ratio=6.0, attack_ms=5.0, release_ms=90.0)
        .saturate(drive_db=6.0, mix=0.35)
        .convolution_reverb(preset="tight_room", wet=0.22, dry=1.0, hp_hz=220.0, lp_hz=4800.0)
    )


def _build_round_low(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(28.0)
        .low_shelf(85.0, 2.5)
        .peak_eq(280.0, -2.5, q=1.2)
        .lowpass(2200.0)
        .mono_below(140.0)
        .saturate(drive_db=4.5, mix=0.30)
    )


def _build_growl(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(90.0)
        .saturate(drive_db=9.0, mix=0.50)
        .peak_eq(320.0, -2.2, q=1.3)
        .peak_eq(2800.0, -2.8, q=2.0)
        .lowpass(4200.0)
    )


def _build_sub_glue(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(26.0)
        .lowpass(180.0)
        .mono_below(180.0)
        .compressor(threshold_db=-16.0, ratio=3.5, attack_ms=8.0, release_ms=85.0)
    )


def _build_soft_felt(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(85.0)
        .peak_eq(2800.0, -3.0, q=1.8)
        .lowpass(5500.0)
        .saturate(drive_db=3.5, mix=0.22)
        .convolution_reverb(preset="tight_room", wet=0.18, dry=1.0, hp_hz=220.0, lp_hz=4200.0)
    )


def _build_glass_keys(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(105.0)
        .peak_eq(300.0, -2.0, q=1.2)
        .peak_eq(2800.0, -2.5, q=2.0)
        .high_shelf(7500.0, 1.5)
        .lowpass(13500.0)
        .stereo_width(1.18)
    )


def _build_wide_stage(bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(130.0)
        .peak_eq(300.0, -2.2, q=1.3)
        .peak_eq(2800.0, -3.0, q=2.0)
        .lowpass(12500.0)
        .stereo_width(1.30)
        .ducked_dark_echo(
            bpm=bpm, note="8n.", feedback=0.28, mix=0.18, hp_hz=300.0, lp_hz=5500.0
        )
    )


def _build_old_tape(_bpm: float) -> FXChain:
    return (
        FXChain()
        .lofi(wow=0.28, tone=0.45, noise=0.04, mix=0.75)
        .peak_eq(2800.0, -2.5, q=1.8)
        .lowpass(9500.0)
    )


def _build_clear_voice(bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(120.0)
        .peak_eq(300.0, -2.5, q=1.3)
        .peak_eq(2800.0, -2.2, q=2.2)
        .lowpass(13500.0)
        .compressor(threshold_db=-16.0, ratio=3.0, attack_ms=8.0, release_ms=90.0)
        .ducked_dark_echo(
            bpm=bpm, note="4n", feedback=0.25, mix=0.16, hp_hz=320.0, lp_hz=5200.0
        )
    )


def _build_canyon(bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(180.0)
        .lowpass(6200.0)
        .convolution_reverb(preset="concert_hall", wet=0.42, dry=0.9, hp_hz=240.0, lp_hz=4800.0)
        .ducked_dark_echo(
            bpm=bpm, note="4n", feedback=0.42, mix=0.26, hp_hz=300.0, lp_hz=5000.0
        )
    )


def _build_night_hall(_bpm: float) -> FXChain:
    return (
        FXChain()
        .highpass(200.0)
        .lowpass(4800.0)
        .convolution_reverb(
            preset="cinema_cathedral",
            rt60_sec=2.8,
            pre_delay_ms=28.0,
            wet=0.55,
            dry=0.85,
            hp_hz=220.0,
            lp_hz=4200.0,
        )
    )


def _build_vocal_cleanup(_bpm: float) -> FXChain:
    return (
        FXChain()
        .de_hum(base_hz=60.0, harmonics=4, q=35.0, depth_db=24.0)
        .de_plosive(cutoff_hz=120.0, threshold_db=-18.0, max_cut_db=12.0)
        .spectral_denoise(reduction_db=10.0, floor_db=-24.0, smoothing=0.65)
        .de_reverb(amount=0.35, decay_ms=220.0, floor_db=-16.0)
        .highpass(80.0)
        .de_esser(freq_hz=6500.0, threshold_db=-24.0, ratio=5.0)
        .compressor(threshold_db=-18.0, ratio=3.0, attack_ms=8.0, release_ms=90.0)
    )


def _build_field_restore(_bpm: float) -> FXChain:
    return (
        FXChain()
        .de_hum(base_hz=60.0, harmonics=5, q=40.0, depth_db=24.0)
        .de_click(sensitivity=0.55, max_click_ms=2.0)
        .spectral_denoise(reduction_db=12.0, floor_db=-24.0, smoothing=0.6)
        .de_reverb(amount=0.25, decay_ms=250.0, floor_db=-18.0)
        .highpass(40.0)
    )


CHANNEL_CHAIN_PRESETS: dict[str, Callable[[float], FXChain]] = {
    "tight_kit": _build_tight_kit,
    "smash_room": _build_smash_room,
    "round_low": _build_round_low,
    "growl": _build_growl,
    "sub_glue": _build_sub_glue,
    "soft_felt": _build_soft_felt,
    "glass_keys": _build_glass_keys,
    "wide_stage": _build_wide_stage,
    "old_tape": _build_old_tape,
    "clear_voice": _build_clear_voice,
    "canyon": _build_canyon,
    "night_hall": _build_night_hall,
    "vocal_cleanup": _build_vocal_cleanup,
    "field_restore": _build_field_restore,
}


def get_channel_chain(
    name: str,
    *,
    bpm: Annotated[float, Param(min=1.0, unit="BPM", description="Tempo for tempo-synced stages in the preset")] = 120.0,
) -> FXChain:
    """Build one of the built-in LYNX-inspired anti-harshness and restoration channel/bus FX chains."""
    key = name.strip().lower().replace(" ", "_")
    if key not in CHANNEL_CHAIN_PRESETS:
        valid = ", ".join(sorted(CHANNEL_CHAIN_PRESETS))
        raise ValueError(f"Unknown channel chain preset '{name}'. Available: {valid}")
    return CHANNEL_CHAIN_PRESETS[key](float(bpm))
