"""Fluent FXChain stage builder methods (part 3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.params import Param
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx.oversample import validate_oversample
from vibewhl.fx.reverb import (
    validate_shimmer_reverb_preset,
)
from vibewhl.fx.validation import (
    MAX_THRESHOLD_DB,
    MIN_THRESHOLD_DB,
    validate_db,
    validate_drive_db,
    validate_finite,
    validate_hz,
    validate_int_range,
    validate_non_negative,
    validate_positive,
    validate_range,
    validate_ratio,
    validate_time,
)

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


class _FXBuilders2Mixin:
    """Mixin providing fluent FXChain stage builder methods."""

    def console_strip(
        self,
        *,
        hpf_hz: Annotated[
            float,
            Param(
                min=20.0, max=21600.0, unit="Hz", description="High-pass filter cutoff"
            ),
        ] = 20.0,
        lpf_hz: Annotated[
            float,
            Param(
                min=20.0, max=21600.0, unit="Hz", description="Low-pass filter cutoff"
            ),
        ] = 20000.0,
        low_db: Annotated[
            float, Param(unit="dB", description="Low shelf EQ gain")
        ] = 0.0,
        low_mid_db: Annotated[
            float, Param(unit="dB", description="Low-mid peaking EQ gain")
        ] = 0.0,
        high_mid_db: Annotated[
            float, Param(unit="dB", description="High-mid peaking EQ gain")
        ] = 0.0,
        high_db: Annotated[
            float, Param(unit="dB", description="High shelf EQ gain")
        ] = 0.0,
        low_hz: Annotated[
            float,
            Param(min=20.0, max=21600.0, unit="Hz", description="Low shelf frequency"),
        ] = 80.0,
        low_mid_hz: Annotated[
            float,
            Param(
                min=20.0, max=21600.0, unit="Hz", description="Low-mid band frequency"
            ),
        ] = 250.0,
        high_mid_hz: Annotated[
            float,
            Param(
                min=20.0, max=21600.0, unit="Hz", description="High-mid band frequency"
            ),
        ] = 2500.0,
        high_hz: Annotated[
            float,
            Param(min=20.0, max=21600.0, unit="Hz", description="High shelf frequency"),
        ] = 10000.0,
        low_mid_q: Annotated[
            float, Param(min=0.1, unit="Q", description="Low-mid peaking Q")
        ] = 0.9,
        high_mid_q: Annotated[
            float, Param(min=0.1, unit="Q", description="High-mid peaking Q")
        ] = 1.1,
        threshold_db: Annotated[
            float, Param(unit="dB", description="VCA compressor threshold")
        ] = -18.0,
        ratio: Annotated[
            float, Param(min=1.0, unit="ratio", description="VCA compressor ratio")
        ] = 2.0,
        attack_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="VCA compressor attack time")
        ] = 10.0,
        release_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="VCA compressor release time")
        ] = 100.0,
        knee_db: Annotated[
            float, Param(min=0.0, unit="dB", description="Soft-knee width")
        ] = 6.0,
        makeup_db: Annotated[
            float, Param(unit="dB", description="Post-compressor makeup gain")
        ] = 0.0,
        warmth: Annotated[
            float,
            Param(
                min=-1.0,
                max=1.0,
                unit="ratio",
                description="Console harmonic warmth/saturation",
            ),
        ] = 0.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet strip mix"),
        ] = 1.0,
        oversample: Annotated[
            int,
            Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor"),
        ] = 4,
    ) -> FXChain:
        """Clean-room SSL/Harrison-style channel/bus strip."""
        from vibewhl.fx.console import console_strip

        hpf_hz = validate_hz("hpf_hz", hpf_hz, allow_zero=True)
        lpf_hz = validate_hz("lpf_hz", lpf_hz, allow_zero=False)
        low_db = validate_db("low_db", low_db)
        low_mid_db = validate_db("low_mid_db", low_mid_db)
        high_mid_db = validate_db("high_mid_db", high_mid_db)
        high_db = validate_db("high_db", high_db)
        low_hz = validate_hz("low_hz", low_hz)
        low_mid_hz = validate_hz("low_mid_hz", low_mid_hz)
        high_mid_hz = validate_hz("high_mid_hz", high_mid_hz)
        high_hz = validate_hz("high_hz", high_hz)
        low_mid_q = validate_positive("low_mid_q", low_mid_q)
        high_mid_q = validate_positive("high_mid_q", high_mid_q)
        threshold_db = validate_db(
            "threshold_db",
            threshold_db,
            min_db=MIN_THRESHOLD_DB,
            max_db=MAX_THRESHOLD_DB,
        )
        ratio = validate_ratio("ratio", ratio)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
        release_ms = validate_time(
            "release_ms", release_ms, allow_zero=False, unit="ms"
        )
        knee_db = validate_non_negative("knee_db", knee_db, unit="dB")
        makeup_db = validate_db("makeup_db", makeup_db)
        warmth = validate_finite("warmth", warmth)

        return self.add_stage(
            lambda b: console_strip(
                b,
                hpf_hz=hpf_hz,
                lpf_hz=lpf_hz,
                low_db=low_db,
                low_mid_db=low_mid_db,
                high_mid_db=high_mid_db,
                high_db=high_db,
                low_hz=low_hz,
                low_mid_hz=low_mid_hz,
                high_mid_hz=high_mid_hz,
                high_hz=high_hz,
                low_mid_q=low_mid_q,
                high_mid_q=high_mid_q,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                knee_db=knee_db,
                makeup_db=makeup_db,
                warmth=warmth,
                mix=mix,
                oversample=oversample,
            ),
            name="console_strip",
        )

    def optical_leveler(
        self,
        *,
        threshold_db: Annotated[
            float, Param(unit="dB", description="Optical leveler threshold")
        ] = -18.0,
        ratio: Annotated[
            float, Param(min=1.0, unit="ratio", description="Compression ratio")
        ] = 3.0,
        attack_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Opto cell attack time")
        ] = 10.0,
        release_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Fast initial release time")
        ] = 120.0,
        slow_release_ms: Annotated[
            float,
            Param(
                min=0.0, unit="ms", description="Program-dependent slow tail release"
            ),
        ] = 1500.0,
        makeup_db: Annotated[
            float, Param(unit="dB", description="Output makeup gain")
        ] = 0.0,
        mode: Literal["compress", "limit"] = "compress",
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet parallel mix"),
        ] = 1.0,
        harmonics: Annotated[
            float,
            Param(
                min=0.0,
                max=0.5,
                unit="ratio",
                description="Tube/transformer harmonic sheen",
            ),
        ] = 0.15,
        oversample: Annotated[
            int,
            Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor"),
        ] = 4,
    ) -> FXChain:
        """Program-dependent LA-2A-style optical leveler."""
        from vibewhl.fx.dynamics import optical_leveler, validate_optical_leveler_params

        validate_optical_leveler_params(mode=mode)
        return self.add_stage(
            lambda b: optical_leveler(
                b,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                slow_release_ms=slow_release_ms,
                makeup_db=makeup_db,
                mode=mode,
                mix=mix,
                harmonics=harmonics,
                oversample=oversample,
            ),
            name="optical_leveler",
        )

    def multiband_saturator(
        self,
        *,
        crossover_hz: Sequence[float] = (120.0, 800.0, 4000.0),
        style: Literal["tube", "tape", "transistor", "fuzz"] = "tube",
        drive_db: Annotated[
            float, Param(unit="dB", description="Per-band saturation drive")
        ] = 6.0,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")
        ] = 1.0,
        oversample: Annotated[
            int,
            Param(
                min=1,
                max=8,
                choices=(1, 2, 4, 8),
                unit="x",
                description="Oversampling factor (1, 2, 4, or 8)",
            ),
        ] = 4,
        auto_gain: bool = True,
    ) -> FXChain:
        """4-band Linkwitz-Riley crossover saturator with soxr oversampling."""
        from vibewhl.fx.saturation import (
            multiband_saturator,
            validate_multiband_saturator_params,
        )

        drive_db = validate_drive_db("drive_db", drive_db)
        oversample = validate_oversample(oversample)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        validate_multiband_saturator_params(
            crossover_hz=crossover_hz, style=style, oversample=oversample
        )
        return self.add_stage(
            lambda b: multiband_saturator(
                b,
                crossover_hz=crossover_hz,
                style=style,
                drive_db=drive_db,
                mix=mix,
                oversample=oversample,
                auto_gain=auto_gain,
            ),
            name="multiband_saturator",
        )

    def shimmer_reverb(
        self,
        *,
        preset: str = "shimmer",
        wet: Annotated[
            float | None,
            Param(min=0.0, unit="ratio", description="Wet shimmer reverb level"),
        ] = None,
        dry: Annotated[
            float | None,
            Param(min=0.0, unit="ratio", description="Dry pass-through level"),
        ] = None,
        mix: Annotated[
            float | None,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend"),
        ] = None,
        rt60_sec: Annotated[
            float,
            Param(min=0.5, max=30.0, unit="s", description="Reverb decay time (RT60)"),
        ] = 4.0,
        shift_semitones: Annotated[
            float,
            Param(
                min=-24.0,
                max=24.0,
                unit="semitones",
                description="Feedback pitch shift interval",
            ),
        ] = 12.0,
        feedback: Annotated[
            float,
            Param(
                min=0.0, max=0.78, unit="ratio", description="Shimmer feedback amount"
            ),
        ] = 0.55,
        hp_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=2000.0,
                unit="Hz",
                description="Wet high-pass filter cutoff",
            ),
        ] = 180.0,
        lp_hz: Annotated[
            float,
            Param(
                min=500.0,
                max=20000.0,
                unit="Hz",
                description="Wet low-pass filter cutoff",
            ),
        ] = 8500.0,
    ) -> FXChain:
        """Shimmer / supermassive lush pitch-shifted feedback reverb."""
        from vibewhl.fx.reverb import shimmer_reverb

        if mix is not None and (wet is not None or dry is not None):
            raise ValueError(
                "FXChain.shimmer_reverb: cannot specify both 'mix' and legacy 'wet'/'dry' parameters"
            )
        validate_shimmer_reverb_preset(preset)
        return self.add_stage(
            lambda b: shimmer_reverb(
                b,
                preset=preset,
                wet=wet,
                dry=dry,
                mix=mix,
                rt60_sec=rt60_sec,
                shift_semitones=shift_semitones,
                feedback=feedback,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
            ),
            name="shimmer_reverb",
        )

    def supermassive_reverb(
        self,
        *,
        preset: str = "supermassive",
        wet: Annotated[
            float | None, Param(min=0.0, unit="ratio", description="Wet reverb level")
        ] = None,
        dry: Annotated[
            float | None,
            Param(min=0.0, unit="ratio", description="Dry pass-through level"),
        ] = None,
        mix: Annotated[
            float | None,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend"),
        ] = None,
        rt60_sec: Annotated[
            float,
            Param(min=0.5, max=30.0, unit="s", description="Reverb decay time (RT60)"),
        ] = 8.0,
        shift_semitones: Annotated[
            float,
            Param(
                min=-24.0,
                max=24.0,
                unit="semitones",
                description="Feedback pitch shift interval",
            ),
        ] = 12.0,
        feedback: Annotated[
            float,
            Param(
                min=0.0, max=0.85, unit="ratio", description="Feedback density amount"
            ),
        ] = 0.55,
        hp_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=2000.0,
                unit="Hz",
                description="Wet high-pass filter cutoff",
            ),
        ] = 180.0,
        lp_hz: Annotated[
            float,
            Param(
                min=500.0,
                max=20000.0,
                unit="Hz",
                description="Wet low-pass filter cutoff",
            ),
        ] = 8500.0,
    ) -> FXChain:
        """Supermassive wall-of-sound shimmer reverb."""
        from vibewhl.fx.reverb import supermassive_reverb as _supermassive_reverb

        if mix is not None and (wet is not None or dry is not None):
            raise ValueError(
                "FXChain.supermassive_reverb: cannot specify both 'mix' and legacy 'wet'/'dry' parameters"
            )
        validate_shimmer_reverb_preset(preset)
        return self.add_stage(
            lambda b: _supermassive_reverb(
                b,
                preset=preset,
                wet=wet,
                dry=dry,
                mix=mix,
                rt60_sec=rt60_sec,
                shift_semitones=shift_semitones,
                feedback=feedback,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
            ),
            name="supermassive_reverb",
        )

    def future_bass_wobble(
        self,
        *,
        segments: Sequence[tuple[float, float, float, str, float, float, float]],
        timeline: Timeline,
        q: float = 1.1,
        hop: int = 64,
    ) -> FXChain:
        """Tempo-synced future-bass LFO lowpass wobble filter."""
        segs = list(segments)
        return self.add_stage(
            lambda b: _ext_fx.future_bass_wobble(
                b, segments=segs, timeline=timeline, q=float(q), hop=int(hop)
            ),
            name="future_bass_wobble",
        )

    def sidechain_duck(
        self,
        trigger: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 5.0,
        release_ms: float = 120.0,
    ) -> FXChain:
        """Duck audio using an explicit ``trigger`` or ``process(..., sidechain_trigger=...)`` key."""
        from vibewhl.fx.routing import sidechain_duck as _sidechain_duck

        def _run(buf: AudioBuffer) -> AudioBuffer:
            if trigger is None:
                return AudioBuffer(buf.data.copy())
            return _sidechain_duck(
                buf,
                trigger,
                threshold_db=float(threshold_db),
                ratio=float(ratio),
                attack_ms=float(attack_ms),
                release_ms=float(release_ms),
            )

        return self.add_stage(_run, name="sidechain_duck")

    def parallel_saturate(
        self,
        drive_db: float = 14.0,
        mix: float = 0.25,
    ) -> FXChain:
        """Blend unity-RMS soft-clipped parallel saturation back into the signal."""
        from vibewhl.fx.routing import parallel_saturate as _parallel_saturate

        return self.add_stage(
            lambda b: _parallel_saturate(b, drive_db=float(drive_db), mix=float(mix)),
            name="parallel_saturate",
        )

    def dynamic_vocal_pocket(
        self,
        vocal: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 3.0,
        attack_ms: float = 10.0,
        release_ms: float = 140.0,
    ) -> FXChain:
        """Gently duck an instrumental bus whenever a vocal key buffer is active."""
        from vibewhl.fx.routing import dynamic_vocal_pocket as _dynamic_vocal_pocket

        def _run(buf: AudioBuffer) -> AudioBuffer:
            if vocal is None:
                return AudioBuffer(buf.data.copy())
            return _dynamic_vocal_pocket(
                buf,
                vocal,
                threshold_db=float(threshold_db),
                ratio=float(ratio),
                attack_ms=float(attack_ms),
                release_ms=float(release_ms),
            )

        return self.add_stage(_run, name="dynamic_vocal_pocket")

    def multiband_sidechain_duck(
        self,
        trigger: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 4.0,
        max_depth_db: float = 9.0,
        attack_ms: float = 3.0,
        release_ms: float = 95.0,
        low_hz: float | None = None,
        high_hz: float | None = None,
        key_hp_hz: float | None = None,
        key_lp_hz: float | None = None,
    ) -> FXChain:
        """Full-band or multiband envelope-follower sidechain ducker with optional key filtering."""
        from vibewhl.fx.routing import (
            multiband_sidechain_duck as _multiband_sidechain_duck,
        )

        def _run(buf: AudioBuffer) -> AudioBuffer:
            if trigger is None:
                return AudioBuffer(buf.data.copy())
            return _multiband_sidechain_duck(
                buf,
                trigger,
                threshold_db=float(threshold_db),
                ratio=float(ratio),
                max_depth_db=float(max_depth_db),
                attack_ms=float(attack_ms),
                release_ms=float(release_ms),
                low_hz=low_hz,
                high_hz=high_hz,
                key_hp_hz=key_hp_hz,
                key_lp_hz=key_lp_hz,
            )

        return self.add_stage(_run, name="multiband_sidechain_duck")

    def master_bus(
        self,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        tolerance_lufs: float = 0.15,
        max_iters: int = 16,
        look: str | Any | None = None,
    ) -> FXChain:
        """Iterative LUFS + 4x oversampled true-peak mastering bus."""
        from vibewhl.fx._master_dsp import get_master_bus

        _master_bus = get_master_bus()

        return self.add_stage(
            lambda b: _master_bus(
                b,
                target_lufs=float(target_lufs),
                ceiling_dbtp=float(ceiling_dbtp),
                tolerance_lufs=float(tolerance_lufs),
                max_iters=int(max_iters),
                look=look,
            ),
            name="master_bus",
        )

    def ducked_dark_echo(
        self,
        *,
        bpm: float = 120.0,
        note: str = "4n",
        feedback: float = 0.35,
        mix: float = 0.25,
        hp_hz: float = 280.0,
        lp_hz: float = 6000.0,
        duck_amount: float = 0.40,
        wet_only: bool = False,
    ) -> FXChain:
        """Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal."""
        from vibewhl.fx._studio_dsp import ducked_dark_echo as _ducked_dark_echo

        return self.add_stage(
            lambda b: _ducked_dark_echo(
                b,
                bpm=float(bpm),
                note=str(note),
                feedback=float(feedback),
                mix=float(mix),
                hp_hz=float(hp_hz),
                lp_hz=float(lp_hz),
                duck_amount=float(duck_amount),
                wet_only=bool(wet_only),
            ),
            name="ducked_dark_echo",
        )

    def de_harsh_eq(
        self,
        *,
        harsh_cut_db: float = -3.0,
        mud_cut_db: float = -1.8,
        cymbal_tame_db: float = -2.0,
    ) -> FXChain:
        """Studio anti-harshness EQ carving 300 Hz mud, 2.8 kHz fatigue, and 9.5 kHz fizz."""
        from vibewhl.fx._studio_dsp import de_harsh_eq as _de_harsh_eq

        return self.add_stage(
            lambda b: _de_harsh_eq(
                b,
                harsh_cut_db=float(harsh_cut_db),
                mud_cut_db=float(mud_cut_db),
                cymbal_tame_db=float(cymbal_tame_db),
            ),
            name="de_harsh_eq",
        )

    def guitar_amp(
        self,
        model: Literal[
            "clean_twin", "british_crunch", "modern_high_gain", "bass_tube"
        ] = "british_crunch",
        *,
        gain: float = 0.5,
        bass: float = 0.5,
        mid: float = 0.5,
        treble: float = 0.5,
        presence: float = 0.5,
        sag: float = 0.25,
        output_db: float = 0.0,
        mix: float = 1.0,
        oversample: int = 4,
    ) -> FXChain:
        """Standalone guitar/bass tube amp with 4x oversampled waveshaping and 3-band tone stack."""
        from vibewhl.fx.amp_cab import guitar_amp as _guitar_amp

        return self.add_stage(
            lambda b: _guitar_amp(
                b,
                model=model,
                gain=gain,
                bass=bass,
                mid=mid,
                treble=treble,
                presence=presence,
                sag=sag,
                output_db=output_db,
                mix=mix,
                oversample=oversample,
            ),
            name="guitar_amp",
        )

    def cabinet_ir(
        self,
        preset: Annotated[
            str,
            Param(
                choices=("1x12_open", "2x12_combo", "4x12_vintage", "8x10_bass"),
                description="Built-in speaker cabinet IR preset",
            ),
        ] = "4x12_vintage",
        *,
        ir_path: str | Path | None = None,
        mix: float = 1.0,
        output_db: float = 0.0,
    ) -> FXChain:
        """Minimum-phase speaker cabinet IR convolution with built-in presets or custom WAV IR."""
        from vibewhl.fx.amp_cab import cabinet_ir as _cabinet_ir

        return self.add_stage(
            lambda b: _cabinet_ir(
                b,
                preset=preset,
                ir_path=ir_path,
                mix=mix,
                output_db=output_db,
            ),
            name="cabinet_ir",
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
    ) -> FXChain:
        """16-to-32-band Linkwitz-Riley (LR4) channel vocoder with external or internal carrier."""
        from vibewhl.fx.vocal_dsp import vocoder as _vocoder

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
