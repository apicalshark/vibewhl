"""Phase 3 FXChain builders: 3D spatial, creative spectral, AudioEffectRack, and vocal harmonizer/doubler."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.catalog import Param

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


class _FXBuilders5Mixin:
    """Fluent FXChain stage builders for spatial, spectral, rack, and vocal harmony FX."""

    def binaural_pan(
        self,
        *,
        azimuth_deg: Annotated[
            float,
            Param(
                min=-180.0,
                max=180.0,
                unit="deg",
                description="Horizontal azimuth (-180..+180 deg, +right)",
            ),
        ] = 0.0,
        elevation_deg: Annotated[
            float,
            Param(
                min=-90.0,
                max=90.0,
                unit="deg",
                description="Vertical elevation (-90..+90 deg, +up)",
            ),
        ] = 0.0,
        distance_m: Annotated[
            float,
            Param(
                min=0.1, max=100.0, unit="m", description="Source distance in meters"
            ),
        ] = 1.0,
        head_radius_m: Annotated[
            float,
            Param(
                min=0.04,
                max=0.2,
                unit="m",
                description="Spherical head radius in meters",
            ),
        ] = 0.0875,
        mono_below_hz: Annotated[
            float,
            Param(
                min=0.0,
                max=500.0,
                unit="Hz",
                description="Keep bass mono below this frequency (0 disables)",
            ),
        ] = 120.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Parametric 3D binaural panner (Woodworth ITD, head-shadow ILD, pinna cues, distance)."""
        from vibewhl.fx import spatial as _spatial

        _spatial._validate_binaural_params(
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            distance_m=distance_m,
            head_radius_m=head_radius_m,
            mono_below_hz=mono_below_hz,
            mix=mix,
        )
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spatial.binaural_pan(
                b,
                azimuth_deg=azimuth_deg,
                elevation_deg=elevation_deg,
                distance_m=distance_m,
                head_radius_m=head_radius_m,
                mono_below_hz=mono_below_hz,
                mix=mix,
            ),
            name="binaural_pan",
        )

    def spatial_room(
        self,
        *,
        room_dims_m: Sequence[float] = (6.0, 4.5, 3.0),
        source_pos_m: Sequence[float] = (3.5, 3.0, 1.6),
        listener_pos_m: Sequence[float] = (3.0, 1.5, 1.5),
        absorption: Annotated[
            float,
            Param(
                min=0.05,
                max=0.98,
                unit="ratio",
                description="Wall acoustic absorption coefficient",
            ),
        ] = 0.35,
        head_radius_m: Annotated[
            float,
            Param(
                min=0.04,
                max=0.2,
                unit="m",
                description="Spherical head radius in meters",
            ),
        ] = 0.0875,
        mono_below_hz: Annotated[
            float,
            Param(
                min=0.0,
                max=500.0,
                unit="Hz",
                description="Keep bass mono below this frequency",
            ),
        ] = 120.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 0.5,
    ) -> FXChain:
        """First-order image-source 3D room spatializer rendered through the binaural engine."""
        from vibewhl.fx import spatial as _spatial
        from vibewhl.fx.validation import validate_range

        dims = tuple(float(v) for v in room_dims_m)
        if len(dims) != 3 or any(d <= 0.5 for d in dims):
            raise ValueError(
                f"room_dims_m must be 3 floats > 0.5 m, got {room_dims_m!r}"
            )
        if len(tuple(source_pos_m)) != 3 or len(tuple(listener_pos_m)) != 3:
            raise ValueError(
                "source_pos_m and listener_pos_m must be 3-element coordinates"
            )
        validate_range("absorption", absorption, min_value=0.05, max_value=0.98)
        validate_range(
            "head_radius_m", head_radius_m, min_value=0.04, max_value=0.2, unit="m"
        )
        validate_range(
            "mono_below_hz", mono_below_hz, min_value=0.0, max_value=500.0, unit="Hz"
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spatial.spatial_room(
                b,
                room_dims_m=room_dims_m,
                source_pos_m=source_pos_m,
                listener_pos_m=listener_pos_m,
                absorption=absorption,
                head_radius_m=head_radius_m,
                mono_below_hz=mono_below_hz,
                mix=mix,
            ),
            name="spatial_room",
        )

    def binaural_orbit(
        self,
        *,
        rate_hz: Annotated[
            float | None,
            Param(
                min=0.001,
                max=20.0,
                unit="Hz",
                description="Orbit rate in Hz (overrides bpm/bars_per_orbit)",
            ),
        ] = None,
        bpm: Annotated[
            float | None,
            Param(
                min=20.0,
                max=400.0,
                unit="BPM",
                description="Tempo for bar-synced orbit",
            ),
        ] = None,
        bars_per_orbit: Annotated[
            float,
            Param(
                min=0.0625,
                max=64.0,
                unit="bars",
                description="Bars per full 360-degree orbit",
            ),
        ] = 2.0,
        radius_x_m: Annotated[
            float,
            Param(
                min=0.1,
                max=50.0,
                unit="m",
                description="Horizontal X orbit semi-axis in meters",
            ),
        ] = 1.5,
        radius_y_m: Annotated[
            float,
            Param(
                min=0.1,
                max=50.0,
                unit="m",
                description="Depth Y orbit semi-axis in meters",
            ),
        ] = 1.5,
        elevation_deg: Annotated[
            float,
            Param(
                min=-90.0, max=90.0, unit="deg", description="Base elevation in degrees"
            ),
        ] = 0.0,
        elevation_depth_deg: Annotated[
            float,
            Param(
                min=0.0,
                max=90.0,
                unit="deg",
                description="Sinusoidal elevation sweep depth in degrees",
            ),
        ] = 0.0,
        phase_deg: Annotated[
            float,
            Param(
                min=-360.0,
                max=360.0,
                unit="deg",
                description="Initial orbital phase in degrees",
            ),
        ] = 0.0,
        direction: Annotated[
            float,
            Param(
                min=-1.0,
                max=1.0,
                description="Orbit direction (+1 clockwise, -1 counter-clockwise)",
            ),
        ] = 1.0,
        head_radius_m: Annotated[
            float,
            Param(
                min=0.04,
                max=0.2,
                unit="m",
                description="Spherical head radius in meters",
            ),
        ] = 0.0875,
        mono_below_hz: Annotated[
            float,
            Param(
                min=0.0,
                max=500.0,
                unit="Hz",
                description="Keep bass mono below this frequency",
            ),
        ] = 120.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Tempo-synced or Hz-based 3D circular/elliptical binaural orbital motion."""
        from vibewhl.fx import spatial as _spatial
        from vibewhl.fx.validation import validate_range

        if rate_hz is not None:
            validate_range(
                "rate_hz", rate_hz, min_value=0.001, max_value=20.0, unit="Hz"
            )
        else:
            validate_range(
                "bpm", 120.0 if bpm is None else bpm, min_value=20.0, max_value=400.0
            )
            validate_range(
                "bars_per_orbit", bars_per_orbit, min_value=0.0625, max_value=64.0
            )
        validate_range(
            "radius_x_m", radius_x_m, min_value=0.1, max_value=50.0, unit="m"
        )
        validate_range(
            "radius_y_m", radius_y_m, min_value=0.1, max_value=50.0, unit="m"
        )
        validate_range(
            "elevation_deg", elevation_deg, min_value=-90.0, max_value=90.0, unit="deg"
        )
        validate_range(
            "elevation_depth_deg",
            elevation_depth_deg,
            min_value=0.0,
            max_value=90.0,
            unit="deg",
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spatial.binaural_orbit(
                b,
                rate_hz=rate_hz,
                bpm=bpm,
                bars_per_orbit=bars_per_orbit,
                radius_x_m=radius_x_m,
                radius_y_m=radius_y_m,
                elevation_deg=elevation_deg,
                elevation_depth_deg=elevation_depth_deg,
                phase_deg=phase_deg,
                direction=direction,
                head_radius_m=head_radius_m,
                mono_below_hz=mono_below_hz,
                mix=mix,
            ),
            name="binaural_orbit",
        )

    def spectral_freeze(
        self,
        *,
        position: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Normalized buffer position (0..1) of frame to freeze",
            ),
        ] = 0.25,
        phase_randomize: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Phase randomization amount for lush diffuse pad",
            ),
        ] = 0.35,
        n_fft: Annotated[
            int,
            Param(
                min=256, max=16384, unit="samples", description="STFT FFT window size"
            ),
        ] = 2048,
        hop_length: Annotated[
            int,
            Param(min=32, max=8192, unit="samples", description="STFT hop size"),
        ] = 512,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
        seed: int = 42,
    ) -> FXChain:
        """Freeze a single STFT frame into a sustained spectral pad."""
        from vibewhl.fx import spectral as _spectral
        from vibewhl.fx.validation import validate_int_range, validate_range

        validate_range("position", position, min_value=0.0, max_value=1.0)
        validate_range("phase_randomize", phase_randomize, min_value=0.0, max_value=1.0)
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        validate_int_range(
            "hop_length", hop_length, min_value=32, max_value=fft_size // 2
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spectral.spectral_freeze(
                b,
                position=position,
                phase_randomize=phase_randomize,
                n_fft=n_fft,
                hop_length=hop_length,
                mix=mix,
                seed=seed,
            ),
            name="spectral_freeze",
        )

    def spectral_blur(
        self,
        *,
        time_blur: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Temporal magnitude smearing amount",
            ),
        ] = 0.5,
        freq_blur: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Frequency-bin magnitude smearing amount",
            ),
        ] = 0.2,
        n_fft: Annotated[
            int,
            Param(
                min=256, max=16384, unit="samples", description="STFT FFT window size"
            ),
        ] = 2048,
        hop_length: Annotated[
            int,
            Param(min=32, max=8192, unit="samples", description="STFT hop size"),
        ] = 512,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Smear STFT magnitudes across time frames and frequency bins."""
        from vibewhl.fx import spectral as _spectral
        from vibewhl.fx.validation import validate_int_range, validate_range

        validate_range("time_blur", time_blur, min_value=0.0, max_value=1.0)
        validate_range("freq_blur", freq_blur, min_value=0.0, max_value=1.0)
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        validate_int_range(
            "hop_length", hop_length, min_value=32, max_value=fft_size // 2
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spectral.spectral_blur(
                b,
                time_blur=time_blur,
                freq_blur=freq_blur,
                n_fft=n_fft,
                hop_length=hop_length,
                mix=mix,
            ),
            name="spectral_blur",
        )

    def spectral_resonator(
        self,
        *,
        fundamental_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=4000.0,
                unit="Hz",
                description="Fundamental resonant frequency",
            ),
        ] = 220.0,
        harmonics: Annotated[
            int,
            Param(min=1, max=64, description="Number of harmonic comb overtones"),
        ] = 12,
        resonance: Annotated[
            float,
            Param(
                min=0.0, max=0.99, unit="ratio", description="Comb resonance sharpness"
            ),
        ] = 0.85,
        decay: Annotated[
            float,
            Param(
                min=0.0,
                max=0.98,
                unit="ratio",
                description="Spectral frame feedback decay",
            ),
        ] = 0.5,
        n_fft: Annotated[
            int,
            Param(
                min=256, max=16384, unit="samples", description="STFT FFT window size"
            ),
        ] = 2048,
        hop_length: Annotated[
            int,
            Param(min=32, max=8192, unit="samples", description="STFT hop size"),
        ] = 512,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Harmonic comb-resonator in the STFT domain."""
        from vibewhl.fx import spectral as _spectral
        from vibewhl.fx.validation import (
            validate_hz,
            validate_int_range,
            validate_range,
        )

        validate_hz("fundamental_hz", fundamental_hz, min_hz=20.0, max_hz=4000.0)
        validate_int_range("harmonics", harmonics, min_value=1, max_value=64)
        validate_range("resonance", resonance, min_value=0.0, max_value=0.99)
        validate_range("decay", decay, min_value=0.0, max_value=0.98)
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        validate_int_range(
            "hop_length", hop_length, min_value=32, max_value=fft_size // 2
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spectral.spectral_resonator(
                b,
                fundamental_hz=fundamental_hz,
                harmonics=harmonics,
                resonance=resonance,
                decay=decay,
                n_fft=n_fft,
                hop_length=hop_length,
                mix=mix,
            ),
            name="spectral_resonator",
        )

    def spectral_gate(
        self,
        *,
        threshold_db: Annotated[
            float,
            Param(
                min=-90.0,
                max=0.0,
                unit="dB",
                description="Per-bin spectral gate threshold in dB",
            ),
        ] = -30.0,
        ratio: Annotated[
            float,
            Param(
                min=1.0,
                max=100.0,
                description="Downward expansion ratio below threshold",
            ),
        ] = 8.0,
        smoothing: Annotated[
            float,
            Param(
                min=0.0,
                max=0.98,
                unit="ratio",
                description="Temporal gain smoothing factor",
            ),
        ] = 0.4,
        n_fft: Annotated[
            int,
            Param(
                min=256, max=16384, unit="samples", description="STFT FFT window size"
            ),
        ] = 2048,
        hop_length: Annotated[
            int,
            Param(min=32, max=8192, unit="samples", description="STFT hop size"),
        ] = 512,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Per-bin STFT spectral gate attenuating quiet time-frequency bins."""
        from vibewhl.fx import spectral as _spectral
        from vibewhl.fx.validation import validate_int_range, validate_range

        validate_range(
            "threshold_db", threshold_db, min_value=-90.0, max_value=0.0, unit="dB"
        )
        validate_range("ratio", ratio, min_value=1.0, max_value=100.0)
        validate_range("smoothing", smoothing, min_value=0.0, max_value=0.98)
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        validate_int_range(
            "hop_length", hop_length, min_value=32, max_value=fft_size // 2
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spectral.spectral_gate(
                b,
                threshold_db=threshold_db,
                ratio=ratio,
                smoothing=smoothing,
                n_fft=n_fft,
                hop_length=hop_length,
                mix=mix,
            ),
            name="spectral_gate",
        )

    def spectral_sidechain_duck(
        self,
        *,
        sidechain: Any = None,
        threshold_db: Annotated[
            float,
            Param(min=-80.0, max=0.0, unit="dB", description="Sidechain bin threshold"),
        ] = -24.0,
        ratio: Annotated[
            float,
            Param(
                min=1.0, max=20.0, unit="ratio", description="Spectral ducking ratio"
            ),
        ] = 4.0,
        max_reduction_db: Annotated[
            float,
            Param(
                min=0.0, max=48.0, unit="dB", description="Maximum per-bin attenuation"
            ),
        ] = 12.0,
        min_hz: Annotated[
            float,
            Param(
                min=20.0, max=20000.0, unit="Hz", description="Lower frequency bound"
            ),
        ] = 200.0,
        max_hz: Annotated[
            float,
            Param(
                min=40.0, max=22000.0, unit="Hz", description="Upper frequency bound"
            ),
        ] = 8000.0,
        attack_ms: Annotated[
            float,
            Param(min=0.5, max=500.0, unit="ms", description="Attack smoothing time"),
        ] = 10.0,
        release_ms: Annotated[
            float,
            Param(min=5.0, max=2000.0, unit="ms", description="Release smoothing time"),
        ] = 80.0,
        n_fft: Annotated[
            int,
            Param(min=512, max=4096, unit="samples", description="STFT FFT size"),
        ] = 1024,
        hop_length: Annotated[
            int,
            Param(min=64, max=256, unit="samples", description="STFT hop size"),
        ] = 256,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Frequency-selective STFT sidechain ducker carving space for a sidechain signal."""
        from vibewhl.fx import spectral_dynamics as _sd
        from vibewhl.fx.validation import validate_int_range, validate_range

        validate_range(
            "threshold_db", threshold_db, min_value=-80.0, max_value=0.0, unit="dB"
        )
        validate_range("ratio", ratio, min_value=1.0, max_value=20.0)
        validate_range(
            "max_reduction_db",
            max_reduction_db,
            min_value=0.0,
            max_value=48.0,
            unit="dB",
        )
        validate_range("min_hz", min_hz, min_value=20.0, max_value=20000.0, unit="Hz")
        validate_range("max_hz", max_hz, min_value=40.0, max_value=22000.0, unit="Hz")
        validate_range(
            "attack_ms", attack_ms, min_value=0.5, max_value=500.0, unit="ms"
        )
        validate_range(
            "release_ms", release_ms, min_value=5.0, max_value=2000.0, unit="ms"
        )
        fft_size = validate_int_range("n_fft", n_fft, min_value=512, max_value=4096)
        validate_int_range(
            "hop_length", hop_length, min_value=64, max_value=min(256, fft_size // 2)
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        eff_sc = sidechain if isinstance(sidechain, AudioBuffer) else None
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _sd.spectral_sidechain_duck(
                b,
                sidechain=eff_sc,
                threshold_db=threshold_db,
                ratio=ratio,
                max_reduction_db=max_reduction_db,
                min_hz=min_hz,
                max_hz=max_hz,
                attack_ms=attack_ms,
                release_ms=release_ms,
                n_fft=n_fft,
                hop_length=hop_length,
                mix=mix,
            ),
            name="spectral_sidechain_duck",
        )

    def vocal_rider(
        self,
        *,
        sidechain: Any = None,
        target_db: Annotated[
            float,
            Param(
                min=-48.0, max=0.0, unit="dBFS", description="Target vocal RMS level"
            ),
        ] = -18.0,
        sensitivity: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Riding responsiveness"),
        ] = 0.7,
        max_boost_db: Annotated[
            float,
            Param(
                min=0.0, max=24.0, unit="dB", description="Maximum upward fader boost"
            ),
        ] = 6.0,
        max_cut_db: Annotated[
            float,
            Param(
                min=0.0, max=24.0, unit="dB", description="Maximum downward fader cut"
            ),
        ] = 6.0,
        speed_ms: Annotated[
            float,
            Param(
                min=5.0,
                max=2000.0,
                unit="ms",
                description="Fader smoothing time constant",
            ),
        ] = 80.0,
        silence_threshold_db: Annotated[
            float,
            Param(min=-96.0, max=-10.0, unit="dBFS", description="Silence gate floor"),
        ] = -50.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Automatic vocal fader rider with optional backing-mix sidechain target tracking."""
        from vibewhl.fx import spectral_dynamics as _sd
        from vibewhl.fx.validation import validate_range

        validate_range(
            "target_db", target_db, min_value=-48.0, max_value=0.0, unit="dB"
        )
        validate_range("sensitivity", sensitivity, min_value=0.0, max_value=1.0)
        validate_range(
            "max_boost_db", max_boost_db, min_value=0.0, max_value=24.0, unit="dB"
        )
        validate_range(
            "max_cut_db", max_cut_db, min_value=0.0, max_value=24.0, unit="dB"
        )
        validate_range("speed_ms", speed_ms, min_value=5.0, max_value=2000.0, unit="ms")
        validate_range(
            "silence_threshold_db",
            silence_threshold_db,
            min_value=-96.0,
            max_value=-10.0,
            unit="dB",
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        eff_sc = sidechain if isinstance(sidechain, AudioBuffer) else None
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _sd.vocal_rider(
                b,
                sidechain=eff_sc,
                target_db=target_db,
                sensitivity=sensitivity,
                max_boost_db=max_boost_db,
                max_cut_db=max_cut_db,
                speed_ms=speed_ms,
                silence_threshold_db=silence_threshold_db,
                mix=mix,
            ),
            name="vocal_rider",
        )
