"""Phase 4 FXChain builders: extended dynamics, restoration, phase align, reverb, and creative FX."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.params import Param
from vibewhl.fx.validation import (
    MAX_THRESHOLD_DB,
    MIN_THRESHOLD_DB,
    validate_db,
    validate_hz,
    validate_int_range,
    validate_range,
    validate_ratio,
    validate_time,
)

if TYPE_CHECKING:
    from vibewhl.fx._chain_typing import _FXChainMixinHost
    from vibewhl.fx.chain import FXChain
else:
    _FXChainMixinHost = object


_DEFAULT_STEP_FILTER_STEPS = (0.25, 0.75, 0.4, 0.9, 0.3, 0.8, 0.5, 1.0)


class _FXBuilders7Mixin(_FXChainMixinHost):
    """Mixin providing Phase 4 FXChain stage builders."""

    def compressor(
        self,
        threshold_db: Annotated[
            float, Param(unit="dB", description="Compression threshold level")
        ] = -18.0,
        ratio: Annotated[
            float,
            Param(min=1.0, unit="ratio", description="Compression ratio (>= 1.0)"),
        ] = 3.5,
        attack_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Compressor attack time")
        ] = 8.0,
        release_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Compressor release time")
        ] = 90.0,
        *,
        stereo_link: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Stereo detector linking (1.0=fully linked, 0.0=dual mono)",
            ),
        ] = 1.0,
        model: Literal["clean", "vca_glue", "fet", "vari_mu", "opto"] = "clean",
        knee_db: float = 0.0,
        detector: Literal["peak", "rms"] = "peak",
        sc_hpf_hz: float = 0.0,
        auto_release: bool = False,
        auto_gain: bool = False,
        mid_side: bool = False,
        makeup_db: float = 0.0,
        mix: float = 1.0,
        sidechain: AudioBuffer | None = None,
    ) -> FXChain:
        """Apply a stateful stereo-linked dynamic range compressor with optional character models."""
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
        stereo_link = validate_range(
            "stereo_link", stereo_link, min_value=0.0, max_value=1.0
        )
        knee_db = validate_range("knee_db", knee_db, min_value=0.0, max_value=24.0)
        sc_hpf_hz = validate_hz("sc_hpf_hz", sc_hpf_hz, allow_zero=True)
        makeup_db = validate_db("makeup_db", makeup_db, min_db=-24.0, max_db=24.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        from vibewhl.fx._dynamics import StereoCompressor

        return self.add_stage(
            StereoCompressor(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                stereo_link=stereo_link,
                model=model,
                knee_db=knee_db,
                detector=detector,
                sc_hpf_hz=sc_hpf_hz,
                auto_release=auto_release,
                auto_gain=auto_gain,
                mid_side=mid_side,
                makeup_db=makeup_db,
                mix=mix,
                sidechain=sidechain,
            ),
            stream_safe=sidechain is None,
        )

    def noise_gate(
        self,
        threshold_db: float = -40.0,
        ratio: float = 10.0,
        attack_ms: float = 1.0,
        release_ms: float = 100.0,
        *,
        stereo_link: float = 1.0,
        range_db: float = -120.0,
        hold_ms: float = 0.0,
        hysteresis_db: float = 0.0,
        sc_hpf_hz: float = 0.0,
        sc_lpf_hz: float = 0.0,
        sidechain: AudioBuffer | None = None,
    ) -> FXChain:
        """Stateful stereo-linked noise gate attenuating signal below ``threshold_db``."""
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
        stereo_link = validate_range(
            "stereo_link", stereo_link, min_value=0.0, max_value=1.0
        )
        range_db = validate_range("range_db", range_db, min_value=-120.0, max_value=0.0)
        hold_ms = validate_time("hold_ms", hold_ms, allow_zero=True, unit="ms")
        hysteresis_db = validate_range(
            "hysteresis_db", hysteresis_db, min_value=0.0, max_value=24.0
        )
        sc_hpf_hz = validate_hz("sc_hpf_hz", sc_hpf_hz, allow_zero=True)
        sc_lpf_hz = validate_hz("sc_lpf_hz", sc_lpf_hz, allow_zero=True)
        from vibewhl.fx._dynamics import StereoNoiseGate

        return self.add_stage(
            StereoNoiseGate(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                stereo_link=stereo_link,
                range_db=range_db,
                hold_ms=hold_ms,
                hysteresis_db=hysteresis_db,
                sc_hpf_hz=sc_hpf_hz,
                sc_lpf_hz=sc_lpf_hz,
                sidechain=sidechain,
            ),
            stream_safe=sidechain is None,
        )

    def upward_compressor(
        self,
        threshold_db: float = -30.0,
        ratio: float = 2.0,
        attack_ms: float = 10.0,
        release_ms: float = 120.0,
        *,
        max_boost_db: float = 12.0,
        floor_db: float = -72.0,
        knee_db: float = 4.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Lift quiet detail below ``threshold_db`` toward the threshold up to ``max_boost_db``."""
        threshold_db = validate_db(
            "threshold_db", threshold_db, min_db=-80.0, max_db=0.0
        )
        ratio = validate_ratio("ratio", ratio)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
        release_ms = validate_time(
            "release_ms", release_ms, allow_zero=False, unit="ms"
        )
        max_boost_db = validate_range(
            "max_boost_db", max_boost_db, min_value=0.0, max_value=36.0
        )
        floor_db = validate_db("floor_db", floor_db, min_db=-100.0, max_db=-12.0)
        knee_db = validate_range("knee_db", knee_db, min_value=0.0, max_value=24.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        from vibewhl.fx import dynamics as _dyn

        return self.add_stage(
            lambda b: _dyn.upward_compressor(
                b,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                max_boost_db=max_boost_db,
                floor_db=floor_db,
                knee_db=knee_db,
                mix=mix,
            ),
            name="upward_compressor",
        )

    def maximizer(
        self,
        threshold_db: float = -1.0,
        ceiling_db: float = -1.0,
        *,
        release_ms: float = 80.0,
        lookahead_ms: float = 4.0,
        character: Literal["transparent", "punchy", "modern"] = "transparent",
        transient_emphasis: float = 0.0,
        true_peak: bool = True,
        stereo_link: float = 1.0,
    ) -> FXChain:
        """Apply a lookahead adaptive mastering maximizer with dual-stage release."""
        threshold_db = validate_db(
            "threshold_db", threshold_db, min_db=-36.0, max_db=0.0
        )
        ceiling_db = validate_db("ceiling_db", ceiling_db, min_db=-18.0, max_db=0.0)
        release_ms = validate_time(
            "release_ms", release_ms, allow_zero=False, unit="ms"
        )
        lookahead_ms = validate_range(
            "lookahead_ms", lookahead_ms, min_value=0.5, max_value=20.0
        )
        transient_emphasis = validate_range(
            "transient_emphasis", transient_emphasis, min_value=0.0, max_value=1.0
        )
        stereo_link = validate_range(
            "stereo_link", stereo_link, min_value=0.0, max_value=1.0
        )
        from vibewhl.fx import dynamics as _dyn

        if str(character).strip().lower() not in _dyn.MAXIMIZER_CHARACTERS:
            raise ValueError(
                f"maximizer character must be one of {sorted(_dyn.MAXIMIZER_CHARACTERS)}, got {character!r}"
            )
        return self.add_stage(
            lambda b: _dyn.adaptive_maximizer(
                b,
                threshold_db=threshold_db,
                ceiling_db=ceiling_db,
                release_ms=release_ms,
                lookahead_ms=lookahead_ms,
                character=character,
                transient_emphasis=transient_emphasis,
                true_peak=true_peak,
                stereo_link=stereo_link,
            ),
            name="maximizer",
        )

    def de_clip(
        self,
        threshold: float = 0.98,
        *,
        max_clip_samples: int = 64,
        order: int = 12,
        mix: float = 1.0,
    ) -> FXChain:
        """Reconstruct flat-topped clipped waveform peaks via Hermite interpolation."""
        threshold = validate_range("threshold", threshold, min_value=0.1, max_value=1.0)
        max_clip_samples = validate_int_range(
            "max_clip_samples", max_clip_samples, min_value=2, max_value=1024
        )
        order = validate_int_range("order", order, min_value=2, max_value=64)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        from vibewhl.fx import restoration as _rest

        return self.add_stage(
            lambda b: _rest.de_clip(
                b,
                threshold=threshold,
                max_clip_samples=max_clip_samples,
                order=order,
                mix=mix,
            ),
            name="de_clip",
        )

    def de_breath(
        self,
        threshold_db: float = -28.0,
        reduction_db: float = 12.0,
        *,
        min_freq_hz: float = 1200.0,
        max_freq_hz: float = 8000.0,
        attack_ms: float = 10.0,
        release_ms: float = 80.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Attenuate unvoiced vocal breath noises while preserving voiced singing/speech."""
        threshold_db = validate_range(
            "threshold_db", threshold_db, min_value=-72.0, max_value=0.0
        )
        reduction_db = validate_range(
            "reduction_db", reduction_db, min_value=0.0, max_value=48.0
        )
        min_freq_hz = validate_hz("min_freq_hz", min_freq_hz)
        max_freq_hz = validate_hz("max_freq_hz", max_freq_hz)
        if max_freq_hz <= min_freq_hz:
            raise ValueError("de_breath max_freq_hz must be greater than min_freq_hz")
        attack_ms = validate_range(
            "attack_ms", attack_ms, min_value=0.5, max_value=200.0
        )
        release_ms = validate_range(
            "release_ms", release_ms, min_value=5.0, max_value=1000.0
        )
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        from vibewhl.fx import restoration as _rest

        return self.add_stage(
            lambda b: _rest.de_breath(
                b,
                threshold_db=threshold_db,
                reduction_db=reduction_db,
                min_freq_hz=min_freq_hz,
                max_freq_hz=max_freq_hz,
                attack_ms=attack_ms,
                release_ms=release_ms,
                mix=mix,
            ),
            name="de_breath",
        )

    def phase_align(
        self,
        reference: AudioBuffer | None = None,
        *,
        max_shift_ms: float = 20.0,
        polarity_check: bool = True,
        sub_sample: bool = True,
        mix: float = 1.0,
    ) -> FXChain:
        """Time- and polarity-align audio to a reference buffer via GCC-PHAT cross-correlation."""
        max_shift_ms = validate_range(
            "max_shift_ms", max_shift_ms, min_value=0.1, max_value=100.0
        )
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        from vibewhl.fx import modular as _mod

        return self.add_stage(
            lambda b: _mod.phase_align(
                b,
                reference=reference,
                max_shift_ms=max_shift_ms,
                polarity_check=polarity_check,
                sub_sample=sub_sample,
                mix=mix,
            ),
            name="phase_align",
        )

    def studio_reverb(
        self,
        mode: Literal[
            "room", "chamber", "hall", "plate", "cathedral", "ambient"
        ] = "hall",
        *,
        rt60_sec: float = 1.8,
        pre_delay_ms: float = 20.0,
        damping: float = 0.45,
        mod_rate_hz: float = 0.4,
        mod_depth: float = 0.25,
        low_cut_hz: float = 120.0,
        high_cut_hz: float = 8500.0,
        duck_amount: float = 0.0,
        width: float = 1.0,
        wet: float = 0.32,
        dry: float = 1.0,
        mix: float | None = None,
    ) -> FXChain:
        """Faust algorithmic studio reverb with 6 modes, modulation, wet EQ, and ducking."""
        from vibewhl.fx.studio_reverb import STUDIO_REVERB_MODES
        from vibewhl.fx.studio_reverb import studio_reverb as _studio_reverb

        if str(mode).strip().lower() not in STUDIO_REVERB_MODES:
            raise ValueError(
                f"studio_reverb mode must be one of {sorted(STUDIO_REVERB_MODES)}, got {mode!r}"
            )
        rt60_sec = validate_range("rt60_sec", rt60_sec, min_value=0.05, max_value=20.0)
        pre_delay_ms = validate_range(
            "pre_delay_ms", pre_delay_ms, min_value=0.0, max_value=200.0
        )
        damping = validate_range("damping", damping, min_value=0.0, max_value=1.0)
        mod_rate_hz = validate_range(
            "mod_rate_hz", mod_rate_hz, min_value=0.05, max_value=5.0
        )
        mod_depth = validate_range("mod_depth", mod_depth, min_value=0.0, max_value=1.0)
        low_cut_hz = validate_hz("low_cut_hz", low_cut_hz, allow_zero=True)
        high_cut_hz = validate_hz("high_cut_hz", high_cut_hz)
        duck_amount = validate_range(
            "duck_amount", duck_amount, min_value=0.0, max_value=1.0
        )
        width = validate_range("width", width, min_value=0.0, max_value=2.0)
        if mix is not None:
            mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _studio_reverb(
                b,
                mode=mode,
                rt60_sec=rt60_sec,
                pre_delay_ms=pre_delay_ms,
                damping=damping,
                mod_rate_hz=mod_rate_hz,
                mod_depth=mod_depth,
                low_cut_hz=low_cut_hz,
                high_cut_hz=high_cut_hz,
                duck_amount=duck_amount,
                width=width,
                wet=wet,
                dry=dry,
                mix=mix,
            ),
            name="studio_reverb",
        )

    def spring_reverb(
        self,
        *,
        decay_sec: float = 1.6,
        tension: float = 0.5,
        drip: float = 0.45,
        tone_hz: float = 4500.0,
        pre_delay_ms: float = 8.0,
        wet: float = 0.35,
        dry: float = 1.0,
        mix: float | None = None,
    ) -> FXChain:
        """Faust dispersive spring-tank reverb with tension and metallic drip controls."""
        from vibewhl.fx.studio_reverb import spring_reverb as _spring_reverb

        decay_sec = validate_range("decay_sec", decay_sec, min_value=0.1, max_value=8.0)
        tension = validate_range("tension", tension, min_value=0.0, max_value=1.0)
        drip = validate_range("drip", drip, min_value=0.0, max_value=1.0)
        tone_hz = validate_range("tone_hz", tone_hz, min_value=800.0, max_value=14000.0)
        pre_delay_ms = validate_range(
            "pre_delay_ms", pre_delay_ms, min_value=0.0, max_value=100.0
        )
        if mix is not None:
            mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _spring_reverb(
                b,
                decay_sec=decay_sec,
                tension=tension,
                drip=drip,
                tone_hz=tone_hz,
                pre_delay_ms=pre_delay_ms,
                wet=wet,
                dry=dry,
                mix=mix,
            ),
            name="spring_reverb",
        )

    def gated_reverb(
        self,
        *,
        rt60_sec: float = 1.4,
        gate_ms: float = 220.0,
        release_ms: float = 40.0,
        threshold_db: float = -26.0,
        pre_delay_ms: float = 10.0,
        high_cut_hz: float = 6500.0,
        wet: float = 0.45,
        dry: float = 1.0,
        mix: float | None = None,
    ) -> FXChain:
        """Faust dense plate reverb with dry-keyed abrupt 80s-style gate envelope."""
        from vibewhl.fx.studio_reverb import gated_reverb as _gated_reverb

        rt60_sec = validate_range("rt60_sec", rt60_sec, min_value=0.1, max_value=10.0)
        gate_ms = validate_time("gate_ms", gate_ms, allow_zero=False, unit="ms")
        release_ms = validate_time(
            "release_ms", release_ms, allow_zero=False, unit="ms"
        )
        threshold_db = validate_range(
            "threshold_db", threshold_db, min_value=-72.0, max_value=0.0
        )
        pre_delay_ms = validate_range(
            "pre_delay_ms", pre_delay_ms, min_value=0.0, max_value=150.0
        )
        high_cut_hz = validate_hz("high_cut_hz", high_cut_hz)
        if mix is not None:
            mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _gated_reverb(
                b,
                rt60_sec=rt60_sec,
                gate_ms=gate_ms,
                release_ms=release_ms,
                threshold_db=threshold_db,
                pre_delay_ms=pre_delay_ms,
                high_cut_hz=high_cut_hz,
                wet=wet,
                dry=dry,
                mix=mix,
            ),
            name="gated_reverb",
        )

    def auto_wah(
        self,
        *,
        sensitivity: float = 0.65,
        min_hz: float = 300.0,
        max_hz: float = 3200.0,
        resonance: float = 4.0,
        attack_ms: float = 8.0,
        release_ms: float = 120.0,
        mode: Literal["bandpass", "lowpass"] = "bandpass",
        mix: float = 1.0,
    ) -> FXChain:
        """Envelope-following resonant auto-wah stompbox."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.auto_wah(
                b,
                sensitivity=sensitivity,
                min_hz=min_hz,
                max_hz=max_hz,
                resonance=resonance,
                attack_ms=attack_ms,
                release_ms=release_ms,
                mode=mode,
                mix=mix,
            ),
            name="auto_wah",
        )

    def wah_wah(
        self,
        *,
        position: float = 0.5,
        min_hz: float = 350.0,
        max_hz: float = 2600.0,
        resonance: float = 5.0,
        lfo_rate_hz: float = 0.0,
        lfo_depth: float = 0.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Resonant pedal wah-wah stompbox with optional LFO sweep."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.wah_wah(
                b,
                position=position,
                min_hz=min_hz,
                max_hz=max_hz,
                resonance=resonance,
                lfo_rate_hz=lfo_rate_hz,
                lfo_depth=lfo_depth,
                mix=mix,
            ),
            name="wah_wah",
        )

    def octaver(
        self,
        *,
        sub1_level: float = 0.6,
        sub2_level: float = 0.2,
        up1_level: float = 0.0,
        dry_level: float = 1.0,
        tone_hz: float = 1200.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Analog-style sub-1, sub-2, and octave-up stompbox."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.octaver(
                b,
                sub1_level=sub1_level,
                sub2_level=sub2_level,
                up1_level=up1_level,
                dry_level=dry_level,
                tone_hz=tone_hz,
                mix=mix,
            ),
            name="octaver",
        )

    def stompbox_drive(
        self,
        *,
        model: Literal["overdrive", "distortion", "fuzz"] = "overdrive",
        drive: float = 0.5,
        tone: float = 0.5,
        level_db: float = 0.0,
        oversample: int = 4,
        mix: float = 1.0,
    ) -> FXChain:
        """Oversampled overdrive, distortion, and fuzz stompbox."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.stompbox_drive(
                b,
                model=model,
                drive=drive,
                tone=tone,
                level_db=level_db,
                oversample=oversample,
                mix=mix,
            ),
            name="stompbox_drive",
        )

    def granular_delay(
        self,
        *,
        delay_ms: float = 250.0,
        grain_ms: float = 60.0,
        density: float = 12.0,
        pitch_semitones: float = 0.0,
        feedback: float = 0.4,
        spread: float = 0.7,
        seed: int = 42,
        mix: float = 0.45,
    ) -> FXChain:
        """Deterministic seeded granular feedback delay cloud."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.granular_delay(
                b,
                delay_ms=delay_ms,
                grain_ms=grain_ms,
                density=density,
                pitch_semitones=pitch_semitones,
                feedback=feedback,
                spread=spread,
                seed=seed,
                mix=mix,
            ),
            name="granular_delay",
        )

    def reverse_delay(
        self,
        *,
        delay_ms: float = 320.0,
        feedback: float = 0.35,
        crossfade_ms: float = 20.0,
        high_cut_hz: float = 7000.0,
        mix: float = 0.45,
    ) -> FXChain:
        """Windowed reverse-chunk feedback delay."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.reverse_delay(
                b,
                delay_ms=delay_ms,
                feedback=feedback,
                crossfade_ms=crossfade_ms,
                high_cut_hz=high_cut_hz,
                mix=mix,
            ),
            name="reverse_delay",
        )

    def bbd_delay(
        self,
        *,
        delay_ms: float = 280.0,
        feedback: float = 0.45,
        mod_rate_hz: float = 0.6,
        mod_depth_ms: float = 1.5,
        clock_noise: float = 0.002,
        tone_hz: float = 3200.0,
        seed: int = 42,
        mix: float = 0.4,
    ) -> FXChain:
        """Analog Bucket-Brigade Device delay with dark LPF and chorus modulation."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.bbd_delay(
                b,
                delay_ms=delay_ms,
                feedback=feedback,
                mod_rate_hz=mod_rate_hz,
                mod_depth_ms=mod_depth_ms,
                clock_noise=clock_noise,
                tone_hz=tone_hz,
                seed=seed,
                mix=mix,
            ),
            name="bbd_delay",
        )

    def step_filter(
        self,
        *,
        bpm: float = 120.0,
        steps: tuple[float, ...] | list[float] = _DEFAULT_STEP_FILTER_STEPS,
        rate: str = "16n",
        min_hz: float = 220.0,
        max_hz: float = 5500.0,
        resonance: float = 3.5,
        glide: float = 0.15,
        mix: float = 1.0,
    ) -> FXChain:
        """Tempo-synced stepped resonant filter sequencer."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.step_filter(
                b,
                bpm=bpm,
                steps=steps,
                rate=rate,
                min_hz=min_hz,
                max_hz=max_hz,
                resonance=resonance,
                glide=glide,
                mix=mix,
            ),
            name="step_filter",
        )

    def tape_machine(
        self,
        *,
        speed_ips: float = 15.0,
        drive: float = 0.35,
        saturation: float = 0.4,
        wow_depth: float = 0.15,
        flutter_depth: float = 0.1,
        hiss_db: float = -65.0,
        head_bump_db: float = 1.5,
        oversample: int = 4,
        seed: int = 42,
        mix: float = 1.0,
    ) -> FXChain:
        """Analog magnetic tape machine with oversampled saturation, head bump, wow/flutter, and hiss."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.tape_machine(
                b,
                speed_ips=speed_ips,
                drive=drive,
                saturation=saturation,
                wow_depth=wow_depth,
                flutter_depth=flutter_depth,
                hiss_db=hiss_db,
                head_bump_db=head_bump_db,
                oversample=oversample,
                seed=seed,
                mix=mix,
            ),
            name="tape_machine",
        )

    def vinyl_emulator(
        self,
        *,
        wear: float = 0.35,
        crackle: float = 0.3,
        dust: float = 0.25,
        warp_depth: float = 0.15,
        rumble_db: float = -48.0,
        rpm: float = 33.33,
        seed: int = 42,
        mix: float = 1.0,
    ) -> FXChain:
        """Deterministic vinyl record emulator with wear EQ, crackle, dust, warp, and rumble."""
        from vibewhl.fx import creative_media as _cm

        return self.add_stage(
            lambda b: _cm.vinyl_emulator(
                b,
                wear=wear,
                crackle=crackle,
                dust=dust,
                warp_depth=warp_depth,
                rumble_db=rumble_db,
                rpm=rpm,
                seed=seed,
                mix=mix,
            ),
            name="vinyl_emulator",
        )
