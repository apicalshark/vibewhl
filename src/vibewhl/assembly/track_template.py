"""Dedicated Pydantic TrackTemplate schema for reusable track definitions (F3)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, model_validator

from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.presets import (
    FXStageSpec,
    MidiFXStageSpec,
    Preset,
    SendRouteSpec,
    _build_midi_fx_chain_from_specs,
    _midi_fx_chain_to_specs,
    build_midi_fx_rack_from_preset,
    preset_from_instrument,
    preset_from_midi_fx_rack,
)
from vibewhl.core.routing_types import SendRoute
from vibewhl.fx.presets import build_fx_chain_from_preset, fx_chain_to_specs

if TYPE_CHECKING:
    from vibewhl.assembly._session_models import Track


class TrackTemplate(BaseModel):
    """Portable, validated template capturing a Track's instrument, MIDI FX, FX chain, and mixer routing."""

    name: str
    tags: list[str] = Field(default_factory=list)
    instrument: Preset | None = None
    midi_fx: list[MidiFXStageSpec] = Field(default_factory=list)
    midi_fx_seed: int = 0
    midi_fx_rack: Preset | None = None
    effects: list[FXStageSpec] = Field(default_factory=list)
    gain_db: float | None = None
    trim_db: float = 0.0
    fader_db: float = 0.0
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    width: float = Field(default=1.0, ge=0.0, le=2.0)
    phase_invert: bool = False
    delay_ms: float = 0.0
    output_bus: str | None = None
    sends: dict[str, float | SendRouteSpec] = Field(default_factory=dict)
    solo_safe: bool = False

    @model_validator(mode="after")
    def _migrate_legacy_gain_db(self) -> TrackTemplate:
        if self.gain_db is not None and "trim_db" not in self.model_fields_set:
            self.trim_db = float(self.gain_db)
        return self

    @classmethod
    def from_track(
        cls,
        track: Track,
        name: str | None = None,
        *,
        tags: list[str] | None = None,
    ) -> TrackTemplate:
        """Capture a ``TrackTemplate`` from a live ``Session`` ``Track``."""
        inst_preset = (
            preset_from_instrument(track.instrument, name=f"{track.name}_inst")
            if track.instrument is not None
            else None
        )
        mfx_specs: list[MidiFXStageSpec] = []
        mfx_rack_preset: Preset | None = None
        mfx_seed = 0
        if isinstance(track.midi_fx, MidiFXRack):
            mfx_rack_preset = preset_from_midi_fx_rack(
                track.midi_fx, name=track.midi_fx.name or f"{track.name}_midi_fx_rack"
            )
            mfx_seed = int(track.midi_fx.seed)
        elif track.midi_fx is not None and len(track.midi_fx) > 0:
            mfx_specs = _midi_fx_chain_to_specs(track.midi_fx)
            mfx_seed = int(getattr(track.midi_fx, "seed", 0))
        fx_specs = fx_chain_to_specs(track.fx) if track.fx is not None else []
        sends_out: dict[str, float | SendRouteSpec] = {}
        raw_sends = track.sends

        def _encode_send(val: Any) -> float | SendRouteSpec:
            if isinstance(val, SendRoute):
                return SendRouteSpec(
                    gain_db=float(val.gain_db),
                    tap=val.tap or ("pre_fader" if val.pre_fader else "post_fader"),
                    mute=bool(val.mute),
                    sidechain_only=bool(val.sidechain_only),
                    pan=None if val.pan is None else float(val.pan),
                    pan_mode=val.pan_mode,
                    pan_law=val.pan_law,
                    pan_l=None if val.pan_l is None else float(val.pan_l),
                    pan_r=None if val.pan_r is None else float(val.pan_r),
                )
            return float(val)

        if isinstance(raw_sends, dict):
            for bus_name, val in raw_sends.items():
                sends_out[str(bus_name)] = _encode_send(val)
        elif isinstance(raw_sends, list):
            for sr_item in raw_sends:
                sends_out[str(sr_item.target)] = _encode_send(sr_item)
        return cls(
            name=name or track.name,
            tags=list(tags or []),
            instrument=inst_preset,
            midi_fx=mfx_specs,
            midi_fx_seed=mfx_seed,
            midi_fx_rack=mfx_rack_preset,
            effects=fx_specs,
            trim_db=float(track.trim_db),
            fader_db=float(track.fader_db),
            pan=float(track.pan),
            width=float(track.width),
            phase_invert=bool(getattr(track, "phase_invert", False)),
            delay_ms=float(getattr(track, "delay_ms", 0.0)),
            output_bus=track.bus,
            sends=sends_out,
            solo_safe=bool(getattr(track, "solo_safe", False)),
        )

    def to_track_kwargs(
        self,
        *,
        allow_custom_dsp: bool = False,
        allow_external_paths: bool = False,
    ) -> dict[str, Any]:
        """Materialize keyword arguments suitable for ``Session.add_track(...)``."""
        from vibewhl.assembly.presets import build_instrument_from_preset

        inst = (
            build_instrument_from_preset(
                self.instrument,
                allow_custom_dsp=allow_custom_dsp,
                allow_external_paths=allow_external_paths,
            )
            if self.instrument is not None
            else None
        )
        mfx: Any = None
        if self.midi_fx_rack is not None:
            mfx = build_midi_fx_rack_from_preset(self.midi_fx_rack)
        elif self.midi_fx:
            mfx = _build_midi_fx_chain_from_specs(
                self.midi_fx, self.name, seed=int(self.midi_fx_seed)
            )
        fx = (
            build_fx_chain_from_preset(
                Preset(name=self.name, kind="fx_chain", effects=self.effects)
            )
            if self.effects
            else None
        )
        sends_materialized: dict[str, Any] = {}
        for bus_name, spec in self.sends.items():
            if isinstance(spec, SendRouteSpec):
                sends_materialized[bus_name] = SendRoute(
                    target=bus_name,
                    gain_db=float(spec.gain_db),
                    tap=spec.tap,
                    mute=bool(spec.mute),
                    sidechain_only=bool(spec.sidechain_only),
                    pan=spec.pan,
                    pan_mode=spec.pan_mode,
                    pan_law=spec.pan_law,  # type: ignore[arg-type]
                    pan_l=spec.pan_l,
                    pan_r=spec.pan_r,
                )
            else:
                sends_materialized[bus_name] = float(spec)
        return {
            "instrument": inst,
            "midi_fx": mfx,
            "fx": fx,
            "trim_db": float(self.trim_db),
            "fader_db": float(self.fader_db),
            "pan": float(self.pan),
            "width": float(self.width),
            "phase_invert": bool(self.phase_invert),
            "delay_ms": float(self.delay_ms),
            "bus": self.output_bus,
            "sends": sends_materialized,
            "solo_safe": bool(self.solo_safe),
        }

    def save(self, path: str | Path) -> Path:
        """Write this TrackTemplate to a UTF-8 JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> TrackTemplate:
        """Load and validate a TrackTemplate from a JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


__all__ = ["TrackTemplate"]
