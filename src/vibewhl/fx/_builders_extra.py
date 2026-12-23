"""Fluent FXChain stage builder methods (part 4)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from vibewhl.fx import effects as _ext_fx
from vibewhl.fx.validation import (
    validate_hz,
    validate_int_range,
    validate_range,
)

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


class _FXBuilders3Mixin:
    """Mixin providing fluent FXChain stage builder methods."""

    def de_click(
        self,
        *,
        sensitivity: float = 0.5,
        max_click_ms: float = 2.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Impulse click/pop detector and smooth interpolator preserving musical transients."""
        from vibewhl.fx.restoration import de_click as _de_click

        sens = validate_range("sensitivity", sensitivity, min_value=0.0, max_value=1.0)
        max_ms = validate_range(
            "max_click_ms", max_click_ms, min_value=0.1, max_value=20.0, unit="ms"
        )
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_click(
                b,
                sensitivity=sens,
                max_click_ms=max_ms,
                mix=m,
            ),
            name="de_click",
        )

    def de_reverb(
        self,
        *,
        amount: float = 0.5,
        decay_ms: float = 250.0,
        floor_db: float = -18.0,
        n_fft: int = 2048,
        hop_length: int = 512,
        mix: float = 1.0,
    ) -> FXChain:
        """STFT late-reverberation suppressor attenuating room decay tails while preserving direct onsets."""
        from vibewhl.fx.restoration import de_reverb as _de_reverb

        amt = validate_range("amount", amount, min_value=0.0, max_value=1.0)
        decay = validate_range(
            "decay_ms", decay_ms, min_value=20.0, max_value=2000.0, unit="ms"
        )
        fl_db = validate_range(
            "floor_db", floor_db, min_value=-48.0, max_value=0.0, unit="dB"
        )
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        hop = validate_int_range(
            "hop_length", hop_length, min_value=32, max_value=fft_size // 2
        )
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_reverb(
                b,
                amount=amt,
                decay_ms=decay,
                floor_db=fl_db,
                n_fft=fft_size,
                hop_length=hop,
                mix=m,
            ),
            name="de_reverb",
        )

    def de_plosive(
        self,
        *,
        cutoff_hz: float = 120.0,
        threshold_db: float = -18.0,
        max_cut_db: float = 12.0,
        attack_ms: float = 2.0,
        release_ms: float = 60.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Dynamic low-band plosive tamer attenuating P/B vocal pops while preserving vocal body."""
        from vibewhl.fx.restoration import de_plosive as _de_plosive

        fc = validate_hz("cutoff_hz", cutoff_hz, min_hz=40.0, max_hz=400.0)
        thresh = validate_range(
            "threshold_db", threshold_db, min_value=-60.0, max_value=0.0, unit="dB"
        )
        max_cut = validate_range(
            "max_cut_db", max_cut_db, min_value=0.0, max_value=30.0, unit="dB"
        )
        att = validate_range(
            "attack_ms", attack_ms, min_value=0.2, max_value=50.0, unit="ms"
        )
        rel = validate_range(
            "release_ms", release_ms, min_value=5.0, max_value=500.0, unit="ms"
        )
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_plosive(
                b,
                cutoff_hz=fc,
                threshold_db=thresh,
                max_cut_db=max_cut,
                attack_ms=att,
                release_ms=rel,
                mix=m,
            ),
            name="de_plosive",
        )

    def tape_delay(
        self,
        delay_seconds: float = 0.35,
        feedback: float = 0.45,
        *,
        wow: float = 0.25,
        flutter: float = 0.15,
        saturation: float = 0.35,
        lp_hz: float = 4800.0,
        hp_hz: float = 160.0,
        mix: float = 0.35,
    ) -> FXChain:
        """Analog tape delay with wow/flutter LFOs, feedback saturation, and LP/HP damping."""
        return self.add_stage(
            lambda b: _ext_fx.tape_delay(
                b,
                delay_seconds=delay_seconds,
                feedback=feedback,
                wow=wow,
                flutter=flutter,
                saturation=saturation,
                lp_hz=lp_hz,
                hp_hz=hp_hz,
                mix=mix,
            ),
            name="tape_delay",
        )

    def rotary_speaker(
        self,
        speed: Literal["slow", "fast"] | float = "fast",
        *,
        horn_rate_hz: float | None = None,
        drum_rate_hz: float | None = None,
        crossover_hz: float = 800.0,
        doppler_depth: float = 0.5,
        am_depth: float = 0.45,
        stereo_width: float = 0.85,
        mix: float = 1.0,
    ) -> FXChain:
        """Split-band Leslie-style rotary speaker with horn/drum Doppler and AM stereo panning."""
        return self.add_stage(
            lambda b: _ext_fx.rotary_speaker(
                b,
                speed=speed,
                horn_rate_hz=horn_rate_hz,
                drum_rate_hz=drum_rate_hz,
                crossover_hz=crossover_hz,
                doppler_depth=doppler_depth,
                am_depth=am_depth,
                stereo_width=stereo_width,
                mix=mix,
            ),
            name="rotary_speaker",
        )

    def vibrato(
        self,
        rate_hz: float = 5.5,
        depth_cents: float = 25.0,
        *,
        stereo_phase_deg: float = 0.0,
        mix: float = 1.0,
    ) -> FXChain:
        """LFO fractional-delay pitch vibrato."""
        return self.add_stage(
            lambda b: _ext_fx.vibrato(
                b,
                rate_hz=rate_hz,
                depth_cents=depth_cents,
                stereo_phase_deg=stereo_phase_deg,
                mix=mix,
            ),
            name="vibrato",
        )
