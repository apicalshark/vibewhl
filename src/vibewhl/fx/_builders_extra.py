"""Fluent FXChain stage builder methods (part 4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.params import Param
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx import modular as _modular
from vibewhl.fx.reverb import mono_below_hz
from vibewhl.fx.validation import (
    validate_hz,
    validate_int_range,
    validate_non_negative,
    validate_range,
)

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


if TYPE_CHECKING:
    from vibewhl.fx._chain_typing import _FXChainMixinHost
else:
    _FXChainMixinHost = object


class _FXBuilders3Mixin(_FXChainMixinHost):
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
        preserve_tail: bool = False,
        tail_sec: Annotated[
            float | None,
            Param(
                min=0.0,
                max=60.0,
                unit="s",
                description="Optional tail length override in seconds",
            ),
        ] = None,
    ) -> FXChain:
        """Analog tape delay with wow/flutter LFOs, feedback saturation, and LP/HP damping."""
        from vibewhl.fx.reverb import _validate_tail_sec

        _validate_tail_sec(tail_sec)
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
                preserve_tail=preserve_tail,
                tail_sec=tail_sec,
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

    def mono_below(
        self,
        cutoff_hz: Annotated[
            float,
            Param(
                min=30.0,
                max=500.0,
                unit="Hz",
                description="Frequency below which stereo is collapsed to mono",
            ),
        ] = 120.0,
    ) -> FXChain:
        """Collapse low frequencies below `cutoff_hz` to mono for tight sub phase coherence."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        return self.add_stage(lambda b: mono_below_hz(b, cutoff_hz=cutoff_hz))

    def stereo_width(
        self,
        width: Annotated[
            float,
            Param(
                min=0.0,
                unit="ratio",
                description="Mid/Side stereo width (0.0=mono, 1.0=original)",
            ),
        ] = 1.2,
        *,
        mono_below_hz: float | None = None,
    ) -> FXChain:
        """Adjust Mid/Side stereo width (`0.0`=mono, `1.0`=original, `1.5`=wide)."""
        width = validate_non_negative("width", width)
        return self.add_stage(
            lambda b: b.apply_width(width, mono_below_hz=mono_below_hz)
        )

    def multiband_comp(
        self,
        *,
        ratio_lo: float = 2.0,
        ratio_mid: float = 2.2,
        ratio_hi: float = 2.5,
        thresh_lo: float = 0.22,
        thresh_mid: float = 0.18,
        thresh_hi: float = 0.12,
        low_hz: float = 200.0,
        high_hz: float = 4000.0,
    ) -> FXChain:
        """3-band LR4 mastering multiband compressor."""
        from vibewhl.fx._master_dsp import apply_3band_mbc

        return self.add_stage(
            lambda b: apply_3band_mbc(
                b,
                ratio_lo=ratio_lo,
                ratio_mid=ratio_mid,
                ratio_hi=ratio_hi,
                thresh_lo=thresh_lo,
                thresh_mid=thresh_mid,
                thresh_hi=thresh_hi,
                low_hz=low_hz,
                high_hz=high_hz,
            ),
            name="multiband_comp",
        )

    def tape_warmth(self, warmth: float = 0.0, *, oversample: int = 4) -> FXChain:
        """Gentle even-harmonic warm tape saturation with HF roll-off and DC blocker."""
        from vibewhl.fx._master_dsp import apply_tape_warmth

        return self.add_stage(
            lambda b: apply_tape_warmth(b, warmth=warmth, oversample=oversample),
            name="tape_warmth",
        )

    def ultrasonic_lowpass(self, cutoff_hz: float = 18500.0, order: int = 4) -> FXChain:
        """Butterworth ultrasonic lowpass filter to clean dense HF peaks before limiting."""
        from vibewhl.fx._master_dsp import apply_ultrasonic_lowpass

        return self.add_stage(
            lambda b: apply_ultrasonic_lowpass(b, cutoff_hz=cutoff_hz, order=order),
            name="ultrasonic_lowpass",
        )

    def soft_clipper(
        self,
        ceiling_db: float = -0.9,
        oversample: int = 4,
        drive_db: float = 0.0,
    ) -> FXChain:
        """Oversampled tanh soft-clipper to tame transients without aliasing."""
        from vibewhl.fx._master_dsp import apply_soft_clipper

        return self.add_stage(
            lambda b: apply_soft_clipper(
                b,
                ceiling_db=ceiling_db,
                oversample=oversample,
                drive_db=drive_db,
            ),
            name="soft_clipper",
        )

    def mid_side_eq(
        self,
        *,
        mid_hp_hz: float | None = None,
        mid_low_hz: float = 120.0,
        mid_low_db: float = 0.0,
        mid_peak_hz: float = 1000.0,
        mid_peak_db: float = 0.0,
        mid_peak_q: float = 1.0,
        mid_high_hz: float = 8000.0,
        mid_high_db: float = 0.0,
        side_hp_hz: float | None = None,
        side_low_hz: float = 120.0,
        side_low_db: float = 0.0,
        side_peak_hz: float = 2500.0,
        side_peak_db: float = 0.0,
        side_peak_q: float = 1.0,
        side_high_hz: float = 8000.0,
        side_high_db: float = 0.0,
    ) -> FXChain:
        """Independent Mid/Side EQ with high-pass, low-shelf, peak, and high-shelf filters."""
        return self.add_stage(
            lambda b: _modular.mid_side_eq(
                b,
                mid_hp_hz=mid_hp_hz,
                mid_low_hz=mid_low_hz,
                mid_low_db=mid_low_db,
                mid_peak_hz=mid_peak_hz,
                mid_peak_db=mid_peak_db,
                mid_peak_q=mid_peak_q,
                mid_high_hz=mid_high_hz,
                mid_high_db=mid_high_db,
                side_hp_hz=side_hp_hz,
                side_low_hz=side_low_hz,
                side_low_db=side_low_db,
                side_peak_hz=side_peak_hz,
                side_peak_db=side_peak_db,
                side_peak_q=side_peak_q,
                side_high_hz=side_high_hz,
                side_high_db=side_high_db,
            )
        )

    def multiband_imager(
        self,
        crossovers: Sequence[float] = (140.0, 3500.0),
        widths: Sequence[float] = (0.0, 1.0, 1.25),
        *,
        linear_phase: bool = False,
    ) -> FXChain:
        """Multiband stereo imager applying per-band width across configurable crossovers."""
        return self.add_stage(
            lambda b: _modular.multiband_imager(
                b, crossovers=crossovers, widths=widths, linear_phase=linear_phase
            )
        )

    def vocoder(
        self,
        *,
        carrier: AudioBuffer | Literal["saw", "noise", "saw_noise"] = "saw",
        bands: int = 24,
        low_hz: float = 80.0,
        high_hz: float = 8000.0,
        attack_ms: float = 5.0,
        release_ms: float = 30.0,
        formant_shift_bands: float = 0.0,
        carrier_freq_hz: float = 110.0,
        mix: float = 1.0,
        sidechain: AudioBuffer | str | None = None,
    ) -> FXChain:
        """16-to-32-band Linkwitz-Riley (LR4) channel vocoder with external or internal carrier."""
        from vibewhl.fx.vocal_dsp import vocoder as _vocoder

        eff_sc = sidechain if isinstance(sidechain, AudioBuffer) else None
        return self.add_stage(
            lambda b: _vocoder(
                b,
                carrier=carrier,
                bands=bands,
                low_hz=low_hz,
                high_hz=high_hz,
                attack_ms=attack_ms,
                release_ms=release_ms,
                formant_shift_bands=formant_shift_bands,
                carrier_freq_hz=carrier_freq_hz,
                mix=mix,
                sidechain=eff_sc,
            ),
            name="vocoder",
        )

    def pitch_correct(
        self,
        *,
        key: str = "C",
        scale: str = "major",
        retune_speed: float = 0.8,
        humanize: float = 0.0,
        fmin: float = 65.0,
        fmax: float = 1000.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Scale-quantized vocal pitch correction using `librosa.pyin` F0 tracking."""
        from vibewhl.fx.vocal_dsp import pitch_correct as _pitch_correct

        return self.add_stage(
            lambda b: _pitch_correct(
                b,
                key=key,
                scale=scale,
                retune_speed=retune_speed,
                humanize=humanize,
                fmin=fmin,
                fmax=fmax,
                mix=mix,
            ),
            name="pitch_correct",
        )

    def formant_shift(
        self,
        semitones: float = 0.0,
        *,
        n_fft: int = 2048,
        hop_length: int = 512,
        cepstral_order: int = max(32, round(SAMPLE_RATE / 480.0)),
        mix: float = 1.0,
    ) -> FXChain:
        """Cepstral spectral-envelope formant shifter preserving fundamental pitch."""
        from vibewhl.fx.vocal_dsp import formant_shift as _formant_shift

        return self.add_stage(
            lambda b: _formant_shift(
                b,
                semitones=semitones,
                n_fft=n_fft,
                hop_length=hop_length,
                cepstral_order=cepstral_order,
                mix=mix,
            ),
            name="formant_shift",
        )

    def spectral_denoise(
        self,
        *,
        noise_profile: AudioBuffer | None = None,
        reduction_db: float = 12.0,
        floor_db: float = -24.0,
        smoothing: float = 0.6,
        n_fft: int = 2048,
        hop_length: int = 512,
        mix: float = 1.0,
    ) -> FXChain:
        """STFT Wiener-style broadband spectral denoiser with explicit or automatic noise-floor estimation."""
        from vibewhl.fx.restoration import spectral_denoise as _spectral_denoise

        red_db = validate_range(
            "reduction_db", reduction_db, min_value=0.0, max_value=48.0, unit="dB"
        )
        fl_db = validate_range(
            "floor_db", floor_db, min_value=-60.0, max_value=0.0, unit="dB"
        )
        smooth = validate_range("smoothing", smoothing, min_value=0.0, max_value=0.98)
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        hop = validate_int_range(
            "hop_length", hop_length, min_value=32, max_value=fft_size // 2
        )
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _spectral_denoise(
                b,
                noise_profile=noise_profile,
                reduction_db=red_db,
                floor_db=fl_db,
                smoothing=smooth,
                n_fft=fft_size,
                hop_length=hop,
                mix=m,
            ),
            name="spectral_denoise",
        )

    def de_hum(
        self,
        *,
        base_hz: float = 60.0,
        harmonics: int = 5,
        q: float = 35.0,
        depth_db: float = 24.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Cascaded narrow-Q IIR notch filter bank removing 50/60 Hz mains hum and harmonics."""
        from vibewhl.fx.restoration import de_hum as _de_hum

        f0 = validate_hz("base_hz", base_hz, min_hz=20.0, max_hz=500.0)
        n_harm = validate_int_range("harmonics", harmonics, min_value=1, max_value=16)
        q_val = validate_range("q", q, min_value=2.0, max_value=120.0)
        depth = validate_range(
            "depth_db", depth_db, min_value=0.0, max_value=60.0, unit="dB"
        )
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_hum(
                b,
                base_hz=f0,
                harmonics=n_harm,
                q=q_val,
                depth_db=depth,
                mix=m,
            ),
            name="de_hum",
        )

    def linear_phase_eq(
        self,
        bands: Sequence[dict[str, Any]] | None = None,
        *,
        curve: tuple[Sequence[float], Sequence[float]] | None = None,
        mode: Annotated[
            Literal["stereo", "mid", "side"],
            Param(description="Channel targeting mode (stereo, mid, or side)"),
        ] = "stereo",
        taps: Annotated[
            int,
            Param(
                min=33,
                max=32769,
                unit="samples",
                description="Odd FIR tap length trading low-end resolution against pre-ringing",
            ),
        ] = 4097,
        transition_oct: Annotated[
            float | None,
            Param(
                min=0.05,
                max=4.0,
                unit="oct",
                description="Optional transition width in octaves for HP/LP bands",
            ),
        ] = None,
    ) -> FXChain:
        """Apply a single-pass zero-phase linear-phase parametric or curve EQ."""
        from vibewhl.fx import linear_eq as _linear_eq

        return self.add_stage(
            lambda b: _linear_eq.linear_phase_eq(
                b,
                bands=bands,
                curve=curve,
                mode=mode,
                taps=taps,
                transition_oct=transition_oct,
            ),
            name="linear_phase_eq",
        )

    def match_eq(
        self,
        *,
        reference: Any = None,
        genre: str | None = None,
        comparison: Any = None,
        amount: Annotated[
            float,
            Param(min=0.0, max=1.0, description="Match EQ correction intensity (0..1)"),
        ] = 0.65,
        smoothing_oct: Annotated[
            float,
            Param(
                min=0.0,
                max=4.0,
                unit="oct",
                description="Octave smoothing width for the 31-band correction curve",
            ),
        ] = 0.33,
        max_boost_db: Annotated[
            float,
            Param(
                min=0.0,
                max=24.0,
                unit="dB",
                description="Maximum upward EQ boost clamp",
            ),
        ] = 6.0,
        max_cut_db: Annotated[
            float,
            Param(
                min=-24.0,
                max=0.0,
                unit="dB",
                description="Maximum downward EQ cut clamp",
            ),
        ] = -6.0,
        low_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=20000.0,
                unit="Hz",
                description="Lower active frequency bound for match correction",
            ),
        ] = 30.0,
        high_hz: Annotated[
            float,
            Param(
                min=21.0,
                max=23999.0,
                unit="Hz",
                description="Upper active frequency bound for match correction",
            ),
        ] = 18000.0,
        phase_mode: Annotated[
            Literal["linear", "minimum"],
            Param(description="Filter phase response mode (linear or minimum)"),
        ] = "linear",
        taps: Annotated[
            int,
            Param(
                min=33,
                max=32769,
                unit="samples",
                description="FIR filter tap length",
            ),
        ] = 4097,
    ) -> FXChain:
        """Match tonal balance to a reference WAV, AudioBuffer, report, comparison, or genre."""
        from vibewhl.fx import linear_eq as _linear_eq

        return self.add_stage(
            lambda b: _linear_eq.match_eq(
                b,
                reference=reference,
                genre=genre,
                comparison=comparison,
                amount=amount,
                smoothing_oct=smoothing_oct,
                max_boost_db=max_boost_db,
                max_cut_db=max_cut_db,
                low_hz=low_hz,
                high_hz=high_hz,
                phase_mode=phase_mode,
                taps=taps,
            ),
            name="match_eq",
        )

    def parametric_eq(
        self,
        bands: Sequence[Any] = (),
        *,
        phase_mode: Literal[
            "zero_latency", "minimum_phase", "linear_phase"
        ] = "zero_latency",
        taps: int = 1025,
        output_gain_db: float = 0.0,
        mix: float = 1.0,
        sidechain: AudioBuffer | None = None,
    ) -> FXChain:
        """Unified multi-band parametric EQ (9 shapes, M/S/L/R, dynamic, zero/min/linear phase)."""
        from vibewhl.fx.parametric_eq import parametric_eq as _parametric_eq

        return self.add_stage(
            lambda b: _parametric_eq(
                b,
                bands,
                phase_mode=phase_mode,
                taps=taps,
                output_gain_db=output_gain_db,
                mix=mix,
                sidechain=sidechain,
            ),
            name="parametric_eq",
        )
