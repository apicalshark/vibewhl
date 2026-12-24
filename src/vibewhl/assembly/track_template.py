"""Dedicated Pydantic TrackTemplate schema for reusable track definitions (F3)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from vibewhl.core.presets import (
    FXStageSpec,
    MidiFXStageSpec,
    Preset,
    _build_midi_fx_chain_from_specs,
    _midi_fx_chain_to_specs,
    preset_from_instrument,
)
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
    effects: list[FXStageSpec] = Field(default_factory=list)
    gain_db: float = 0.0
    trim_db: float = 0.0
    fader_db: float = 0.0
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    width: float = Field(default=1.0, ge=0.0, le=2.0)
    output_bus: str | None = None
    sends: dict[str, float] = Field(default_factory=dict)
    solo_safe: bool = False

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
        mfx_specs = (
            _midi_fx_chain_to_specs(track.midi_fx)
            if track.midi_fx is not None and len(track.midi_fx) > 0
            else []
        )
        fx_specs = fx_chain_to_specs(track.fx) if track.fx is not None else []
        sends_flat: dict[str, float] = {}
        raw_sends = track.sends
        if isinstance(raw_sends, dict):
            for bus_name, val in raw_sends.items():
                sends_flat[str(bus_name)] = (
                    float(val.gain_db) if hasattr(val, "gain_db") else float(val)
                )
        elif isinstance(raw_sends, list):
            for sr_item in raw_sends:
                sends_flat[str(sr_item.target)] = float(sr_item.gain_db)
        return cls(
            name=name or track.name,
            tags=list(tags or []),
            instrument=inst_preset,
            midi_fx=mfx_specs,
            midi_fx_seed=int(getattr(track.midi_fx, "seed", 0))
            if track.midi_fx is not None
            else 0,
            effects=fx_specs,
            gain_db=float(track.gain_db),
            trim_db=float(track.trim_db),
            fader_db=float(track.fader_db),
            pan=float(track.pan),
            width=float(track.width),
            output_bus=track.bus,
            sends=sends_flat,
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
        mfx = (
            _build_midi_fx_chain_from_specs(
                self.midi_fx, self.name, seed=int(self.midi_fx_seed)
            )
            if self.midi_fx
            else None
        )
        fx = (
            build_fx_chain_from_preset(
                Preset(name=self.name, kind="fx_chain", effects=self.effects)
            )
            if self.effects
            else None
        )
        return {
            "instrument": inst,
            "midi_fx": mfx,
            "fx": fx,
            "gain_db": float(self.gain_db),
            "trim_db": float(self.trim_db),
            "fader_db": float(self.fader_db),
            "pan": float(self.pan),
            "width": float(self.width),
            "bus": self.output_bus,
            "sends": dict(self.sends),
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
