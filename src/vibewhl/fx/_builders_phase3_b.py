"""Phase 3 FXChain builders (part B): ring_modulator, effect_rack, vocal_harmonizer, vocal_doubler."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

from vibewhl.core.catalog import Param

if TYPE_CHECKING:
    from vibewhl.core._rack_primitives import MacroBinding
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.fx.chain import FXChain
    from vibewhl.fx.effect_rack import AudioEffectRack, EffectChain


class _FXBuilders6Mixin:
    """Fluent FXChain stage builders for ring_modulator, effect_rack, and vocal harmony FX."""

    def ring_modulator(
        self,
        *,
        freq_hz: Annotated[
            float,
            Param(
                min=0.1,
                max=12000.0,
                unit="Hz",
                description="Carrier oscillator frequency",
            ),
        ] = 120.0,
        depth: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Ring modulation depth"),
        ] = 1.0,
        stereo_phase_deg: Annotated[
            float,
            Param(
                min=-360.0,
                max=360.0,
                unit="deg",
                description="Right-channel carrier phase offset in degrees",
            ),
        ] = 0.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Stereo sine-carrier ring modulator."""
        from vibewhl.fx import spectral as _spectral
        from vibewhl.fx.validation import validate_hz, validate_range

        validate_hz("freq_hz", freq_hz, min_hz=0.1, max_hz=12000.0)
        validate_range("depth", depth, min_value=0.0, max_value=1.0)
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _spectral.ring_modulator(
                b,
                freq_hz=freq_hz,
                depth=depth,
                stereo_phase_deg=stereo_phase_deg,
                mix=mix,
            ),
            name="ring_modulator",
        )

    def effect_rack(
        self,
        rack: AudioEffectRack | None = None,
        *,
        chains: Sequence[EffectChain] = (),
        post_fx: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        macros: Mapping[str, float] | None = None,
        macro_bindings: Sequence[MacroBinding] = (),
        chain_selector: Annotated[
            float,
            Param(min=0.0, max=127.0, description="MIDI chain selector value (0..127)"),
        ] = 0.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> FXChain:
        """Embed a parallel multi-chain :class:`AudioEffectRack` with 8 automatable macros."""
        from vibewhl.fx.effect_rack import AudioEffectRack as _AudioEffectRack

        if rack is None:
            rack_obj = _AudioEffectRack(
                chains=chains,
                post_fx=post_fx,
                macros=macros,
                macro_bindings=macro_bindings,
                chain_selector=chain_selector,
                mix=mix,
            )
        elif isinstance(rack, _AudioEffectRack):
            rack_obj = rack
        else:
            raise TypeError(
                f"effect_rack expects an AudioEffectRack or None, got {type(rack).__name__}"
            )
        self.add_stage(rack_obj, name="effect_rack")  # type: ignore[attr-defined]
        slot = self._stages[-1]  # type: ignore[attr-defined]
        slot.method_name = "effect_rack"
        slot.params = {
            "chain_selector": float(rack_obj.chain_selector),
            "mix": float(rack_obj.mix),
            **{k: float(v) for k, v in rack_obj.macros.items()},
        }
        return self  # type: ignore[return-value]

    def vocal_harmonizer(
        self,
        *,
        voices: tuple[int | float, ...] | list[int | float] = (3, -3),
        mode: Annotated[
            Literal["diatonic", "chromatic"],
            Param(
                description="Harmony interval mode ('diatonic' scale degrees or 'chromatic' semitones)"
            ),
        ] = "diatonic",
        key: str = "C",
        scale: str = "major",
        pans: tuple[float, ...] | list[float] | None = None,
        gains_db: tuple[float, ...] | list[float] | None = None,
        formant_shifts: tuple[float, ...] | list[float] | None = None,
        humanize_ms: Annotated[
            float,
            Param(
                min=0.0,
                max=40.0,
                unit="ms",
                description="Max per-voice micro-timing offset in ms",
            ),
        ] = 8.0,
        humanize_cents: Annotated[
            float,
            Param(
                min=0.0,
                max=50.0,
                unit="cents",
                description="Max per-voice pitch detune in cents",
            ),
        ] = 6.0,
        fmin: Annotated[
            float,
            Param(
                min=40.0,
                max=500.0,
                unit="Hz",
                description="Minimum vocal F0 tracking frequency",
            ),
        ] = 65.0,
        fmax: Annotated[
            float,
            Param(
                min=200.0,
                max=2000.0,
                unit="Hz",
                description="Maximum vocal F0 tracking frequency",
            ),
        ] = 1000.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 0.5,
        seed: int = 42,
    ) -> FXChain:
        """Multi-voice (1..4) diatonic/chromatic vocal harmonizer with formant preservation."""
        from vibewhl.fx import vocal_dsp as _vocal_dsp
        from vibewhl.fx.validation import validate_range

        if not (1 <= len(voices) <= 4):
            raise ValueError(
                f"vocal_harmonizer requires 1..4 voices, got {len(voices)}"
            )
        if str(mode).strip().lower() not in ("diatonic", "chromatic"):
            raise ValueError(
                f"vocal_harmonizer mode must be 'diatonic' or 'chromatic', got {mode!r}"
            )
        validate_range(
            "humanize_ms", humanize_ms, min_value=0.0, max_value=40.0, unit="ms"
        )
        validate_range(
            "humanize_cents",
            humanize_cents,
            min_value=0.0,
            max_value=50.0,
            unit="cents",
        )
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _vocal_dsp.vocal_harmonizer(
                b,
                voices=voices,
                mode=mode,
                key=key,
                scale=scale,
                pans=pans,
                gains_db=gains_db,
                formant_shifts=formant_shifts,
                humanize_ms=humanize_ms,
                humanize_cents=humanize_cents,
                fmin=fmin,
                fmax=fmax,
                mix=mix,
                seed=seed,
            ),
            name="vocal_harmonizer",
        )

    def vocal_doubler(
        self,
        *,
        voices: Annotated[
            Literal[2, 4],
            Param(description="Number of decorrelated double voices (2 or 4)"),
        ] = 2,
        delay_ms: Annotated[
            float,
            Param(
                min=5.0, max=45.0, unit="ms", description="Base ADT double delay in ms"
            ),
        ] = 20.0,
        detune_cents: Annotated[
            float,
            Param(
                min=0.0,
                max=35.0,
                unit="cents",
                description="Pitch detune modulation depth in cents",
            ),
        ] = 12.0,
        mod_rate_hz: Annotated[
            float,
            Param(
                min=0.05,
                max=8.0,
                unit="Hz",
                description="Delay LFO modulation rate in Hz",
            ),
        ] = 0.65,
        formant_offset: Annotated[
            float,
            Param(
                min=-12.0,
                max=12.0,
                unit="st",
                description="Optional wet cepstral formant offset in semitones",
            ),
        ] = 0.0,
        spread: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Stereo pan spread across double voices",
            ),
        ] = 0.85,
        wet_hp_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=4000.0,
                unit="Hz",
                description="Wet highpass filter cutoff",
            ),
        ] = 180.0,
        wet_lp_hz: Annotated[
            float,
            Param(
                min=500.0,
                max=21600.0,
                unit="Hz",
                description="Wet lowpass filter cutoff",
            ),
        ] = 12000.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 0.45,
    ) -> FXChain:
        """Automatic Double Tracking (ADT) vocal doubler (2 or 4 stereo voices, no librosa)."""
        from vibewhl.fx import vocal_dsp as _vocal_dsp
        from vibewhl.fx.validation import validate_range

        if int(voices) not in (2, 4):
            raise ValueError(f"vocal_doubler voices must be 2 or 4, got {voices!r}")
        validate_range("delay_ms", delay_ms, min_value=5.0, max_value=45.0, unit="ms")
        validate_range(
            "detune_cents", detune_cents, min_value=0.0, max_value=35.0, unit="cents"
        )
        validate_range(
            "mod_rate_hz", mod_rate_hz, min_value=0.05, max_value=8.0, unit="Hz"
        )
        validate_range("spread", spread, min_value=0.0, max_value=1.0)
        validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: _vocal_dsp.vocal_doubler(
                b,
                voices=voices,
                delay_ms=delay_ms,
                detune_cents=detune_cents,
                mod_rate_hz=mod_rate_hz,
                formant_offset=formant_offset,
                spread=spread,
                wet_hp_hz=wet_hp_hz,
                wet_lp_hz=wet_lp_hz,
                mix=mix,
            ),
            name="vocal_doubler",
        )

    def resonance_suppressor(
        self,
        *,
        threshold_db: float = -18.0,
        depth: float = 0.65,
        min_hz: float = 800.0,
        max_hz: float = 12000.0,
        mix: float = 1.0,
        sidechain: Any | None = None,
        attack_ms: float = 10.0,
        release_ms: float = 80.0,
        sharpness: float = 0.5,
        selectivity: float = 0.5,
        max_reduction_db: float = 18.0,
        stereo_link: float = 0.5,
        stereo_mode: Literal["lr", "ms"] = "lr",
        stereo_balance: float = 0.0,
        delta: bool = False,
        emphasis_bands: Any | None = None,
        n_fft: int = 2048,
        hop_length: int = 512,
    ) -> FXChain:
        """Studio-grade Hann-STFT dynamic harsh-resonance suppressor."""
        from vibewhl.fx.aquanode_filters_eq import ResonanceSuppressor

        proc = ResonanceSuppressor(
            threshold_db=threshold_db,
            depth=depth,
            min_hz=min_hz,
            max_hz=max_hz,
            mix=mix,
            sidechain=sidechain,
            attack_ms=attack_ms,
            release_ms=release_ms,
            sharpness=sharpness,
            selectivity=selectivity,
            max_reduction_db=max_reduction_db,
            stereo_link=stereo_link,
            stereo_mode=stereo_mode,  # type: ignore[arg-type]
            stereo_balance=stereo_balance,
            delta=delta,
            emphasis_bands=emphasis_bands,
            n_fft=n_fft,
            hop_length=hop_length,
        )
        return self.add_stage(  # type: ignore[attr-defined, no-any-return]
            lambda b: proc.process(b),
            name="resonance_suppressor",
        )
