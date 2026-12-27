"""LYNX-inspired one-knob mixing macros (Goal Knobs), Channel Chain Presets, and anti-harshness FX.

Clean-room Python/NumPy/SciPy/Pedalboard implementations operating on canonical
stereo (2, N) float32 @ 48 kHz AudioBuffers.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np

from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.params import Param
from vibewhl.fx._studio_dsp import de_harsh_eq, ducked_dark_echo, transient_shaper
from vibewhl.fx.chain import FXChain
from vibewhl.fx.console import console_strip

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
    "GOAL_KNOB_NAMES",
    "TRACK_CHAIN_PRESETS",
    "console_strip",
    "de_harsh_eq",
    "ducked_dark_echo",
    "get_track_chain",
    "goal_knob",
    "transient_shaper",
]

# ------------------------------------------------------------------ 9 One-Knob Mixing Macros (Goal Knobs)


def goal_knob(
    name: Literal[
        "warm",
        "brighter",
        "bass",
        "punch",
        "level",
        "dirty",
        "room",
        "echo",
        "de_harsh",
    ],
    amount: Annotated[
        float,
        Param(min=0.0, max=1.0, unit="ratio", description="One-knob macro intensity"),
    ] = 0.5,
    *,
    bpm: Annotated[
        float,
        Param(min=1.0, unit="BPM", description="Tempo for tempo-synced echo macro"),
    ] = 120.0,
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
        chain.high_shelf(8500.0, 3.2 * a).peak_eq(2800.0, -1.0 * a, q=2.0).gain(
            -1.3 * a
        )
    elif key == "bass":
        chain.low_shelf(90.0, 4.5 * a).peak_eq(300.0, -2.5 * a, q=1.2).mono_below(
            120.0
        ).gain(-1.2 * a)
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
        chain.waveshaper(
            drive=0.3 + 0.9 * a, mode="asym", mix=min(0.8, 0.25 + 0.55 * a)
        ).lowpass(9500.0 - 2500.0 * a)
    elif key == "room":
        rt60 = 0.45 + 1.55 * a
        wet = 0.15 + 0.35 * a
        total = wet + 1.0
        chain.convolution_reverb(
            preset="tight_room",
            rt60_sec=rt60,
            pre_delay_ms=16.0,
            mix=wet / total,
            hp_hz=200.0,
            lp_hz=5200.0,
        ).gain(20.0 * math.log10(total))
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
        .convolution_reverb(
            preset="tight_room", mix=0.22 / 1.22, hp_hz=220.0, lp_hz=4800.0
        )
        .gain(20.0 * math.log10(1.22))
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
        .convolution_reverb(
            preset="tight_room", mix=0.18 / 1.18, hp_hz=220.0, lp_hz=4200.0
        )
        .gain(20.0 * math.log10(1.18))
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
        .convolution_reverb(
            preset="concert_hall", mix=0.42 / 1.32, hp_hz=240.0, lp_hz=4800.0
        )
        .gain(20.0 * math.log10(1.32))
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
            mix=0.55 / 1.40,
            hp_hz=220.0,
            lp_hz=4200.0,
        )
        .gain(20.0 * math.log10(1.40))
    )


def _build_vocal_cleanup(_bpm: float) -> FXChain:
    return (
        FXChain()
        .de_hum(base_hz=60.0, harmonics=4, q=35.0, depth_db=24.0)
        .de_plosive(cutoff_hz=120.0, threshold_db=-18.0, max_cut_db=12.0)
        .de_breath(threshold_db=-28.0, reduction_db=10.0)
        .spectral_denoise(reduction_db=10.0, floor_db=-24.0, smoothing=0.65)
        .de_reverb(amount=0.35, decay_ms=220.0, floor_db=-16.0)
        .highpass(80.0)
        .de_esser(freq_hz=6500.0, threshold_db=-24.0, ratio=5.0)
        .compressor(threshold_db=-18.0, ratio=3.0, attack_ms=8.0, release_ms=90.0)
    )


def _build_field_restore(_bpm: float) -> FXChain:
    return (
        FXChain()
        .de_clip(threshold=0.98, max_clip_samples=64)
        .de_hum(base_hz=60.0, harmonics=5, q=40.0, depth_db=24.0)
        .de_click(sensitivity=0.55, max_click_ms=2.0)
        .spectral_denoise(reduction_db=12.0, floor_db=-24.0, smoothing=0.6)
        .de_reverb(amount=0.25, decay_ms=250.0, floor_db=-18.0)
        .highpass(40.0)
    )


TRACK_CHAIN_PRESETS: dict[str, Callable[[float], FXChain]] = {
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


def get_track_chain(
    name: str,
    *,
    bpm: Annotated[
        float,
        Param(
            min=1.0,
            unit="BPM",
            description="Tempo for tempo-synced stages in the preset",
        ),
    ] = 120.0,
) -> FXChain:
    """Build one of the built-in LYNX-inspired anti-harshness and restoration Track/Bus FX chains."""
    key = name.strip().lower().replace(" ", "_")
    if key not in TRACK_CHAIN_PRESETS:
        valid = ", ".join(sorted(TRACK_CHAIN_PRESETS))
        raise ValueError(f"Unknown Track FX chain preset '{name}'. Available: {valid}")
    return TRACK_CHAIN_PRESETS[key](float(bpm))


def get_channel_chain(
    name: str,
    *,
    bpm: Annotated[
        float,
        Param(
            min=1.0,
            unit="BPM",
            description="Tempo for tempo-synced stages in the preset",
        ),
    ] = 120.0,
) -> FXChain:
    """Deprecated alias for :func:`get_track_chain`."""
    warnings.warn(
        "get_channel_chain() is deprecated; use get_track_chain() instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return get_track_chain(name, bpm=bpm)


if TYPE_CHECKING:
    CHANNEL_CHAIN_PRESETS: dict[str, Callable[[float], FXChain]]


def __getattr__(name: str) -> Any:
    if name == "CHANNEL_CHAIN_PRESETS":
        warnings.warn(
            "CHANNEL_CHAIN_PRESETS is deprecated; use TRACK_CHAIN_PRESETS instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        return TRACK_CHAIN_PRESETS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        name
        for name in globals()
        if name not in {"CHANNEL_CHAIN_PRESETS", "get_channel_chain"}
    )
