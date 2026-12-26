"""Session mixin: channel strip and bus strip preset save/apply (E7)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.presets import (
    MidiFXStageSpec,
    Preset,
    _build_midi_fx_chain_from_specs,
    _midi_fx_chain_to_specs,
    build_midi_fx_rack_from_preset,
    load_preset,
    preset_from_instrument,
    preset_from_midi_fx_rack,
    save_preset,
)
from vibewhl.fx.presets import build_fx_chain_from_preset, fx_chain_to_specs

if TYPE_CHECKING:
    from vibewhl.assembly._session_models import Bus, Track
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


def _load_or_validate_preset(
    preset_or_path: Preset | str | Path, expected_kind: str
) -> Preset:
    preset = (
        preset_or_path
        if isinstance(preset_or_path, Preset)
        else load_preset(preset_or_path)
    )
    if preset.kind != expected_kind:
        raise ParameterValidationError(
            f"Expected Preset(kind={expected_kind!r}), got kind={preset.kind!r}"
        )
    return preset


class _SessionStripsMixin(_SessionMixinHost):
    """Save and recall complete track channel strips and bus strips as portable JSON Presets."""

    def save_channel_strip(
        self,
        track_name: str,
        name: str | None = None,
        *,
        tags: list[str] | None = None,
        path: str | Path | None = None,
    ) -> Preset:
        """Serialize a Track's instrument, MIDI FX, FX chain, and mixer strip to a ``channel_strip`` Preset."""
        track = self.tracks.get(track_name)
        if track is None:
            raise LookupValidationError(f"Unknown track {track_name!r}")

        inst_dict: dict[str, Any] | None = None
        if track.instrument is not None:
            inst_dict = preset_from_instrument(
                track.instrument, name=f"{track_name}_instrument"
            ).model_dump()

        midi_fx_rack_dict: dict[str, Any] | None = None
        if isinstance(track.midi_fx, MidiFXRack):
            midi_fx_rack_dict = preset_from_midi_fx_rack(
                track.midi_fx, name=track.midi_fx.name or f"{track_name}_midi_fx_rack"
            ).model_dump()
            midi_fx_specs = []
        else:
            midi_fx_specs = (
                _midi_fx_chain_to_specs(track.midi_fx)
                if track.midi_fx is not None and len(track.midi_fx) > 0
                else []
            )
        fx_specs = fx_chain_to_specs(track.fx) if track.fx is not None else []
        sends_map: dict[str, Any] = {}
        raw_sends = track.sends
        if isinstance(raw_sends, dict):
            for k, v in raw_sends.items():
                if hasattr(v, "gain_db"):
                    sends_map[str(k)] = {
                        "gain_db": float(v.gain_db),
                        "pre_fader": bool(getattr(v, "pre_fader", False)),
                        "sidechain_only": bool(getattr(v, "sidechain_only", False)),
                    }
                else:
                    sends_map[str(k)] = float(v)
        elif isinstance(raw_sends, list):
            for sr_item in raw_sends:
                sends_map[str(sr_item.target)] = {
                    "gain_db": float(sr_item.gain_db),
                    "pre_fader": bool(getattr(sr_item, "pre_fader", False)),
                    "sidechain_only": bool(getattr(sr_item, "sidechain_only", False)),
                }
        preset = Preset(
            name=name or f"{track_name}_channel_strip",
            kind="channel_strip",
            tags=list(tags or ["channel_strip"]),
            effects=fx_specs,
            midi_fx=midi_fx_specs,
            midi_fx_seed=int(getattr(track.midi_fx, "seed", 0))
            if track.midi_fx is not None
            else 0,
            params={
                "instrument_preset": inst_dict,
                "midi_fx_rack_preset": midi_fx_rack_dict,
                "trim_db": float(track.trim_db),
                "fader_db": float(track.fader_db),
                "pan": float(track.pan),
                "width": float(track.width),
                "output_bus": track.bus,
                "solo_safe": bool(getattr(track, "solo_safe", False)),
                "sends": sends_map,
            },
        )
        if path is not None:
            save_preset(preset, path)
        return preset

    def apply_channel_strip(
        self,
        track_name: str,
        preset_or_path: Preset | str | Path,
        *,
        replace_instrument: bool = True,
        replace_fx: bool = True,
        replace_midi_fx: bool = True,
        replace_mixer: bool = True,
        allow_custom_dsp: bool = False,
        allow_external_paths: bool = False,
    ) -> Track:
        """Apply a ``channel_strip`` Preset onto an existing Track."""
        track = self.tracks.get(track_name)
        if track is None:
            raise LookupValidationError(f"Unknown track {track_name!r}")
        preset = _load_or_validate_preset(preset_or_path, "channel_strip")
        raw = dict(preset.params)

        if replace_instrument and isinstance(raw.get("instrument_preset"), dict):
            from vibewhl.assembly.presets import build_instrument_from_preset

            inst_p = Preset.model_validate(raw["instrument_preset"])
            track.instrument = build_instrument_from_preset(
                inst_p,
                allow_custom_dsp=allow_custom_dsp,
                allow_external_paths=allow_external_paths,
            )
        if replace_midi_fx:
            if isinstance(raw.get("midi_fx_rack_preset"), dict):
                rack_p = Preset.model_validate(raw["midi_fx_rack_preset"])
                track.midi_fx = build_midi_fx_rack_from_preset(rack_p)
            elif preset.midi_fx:
                specs = [
                    s
                    if isinstance(s, MidiFXStageSpec)
                    else MidiFXStageSpec.model_validate(s)
                    for s in preset.midi_fx
                ]
                track.midi_fx = _build_midi_fx_chain_from_specs(
                    specs, preset.name, seed=int(preset.midi_fx_seed)
                )
            else:
                track.midi_fx = None
        if replace_fx:
            track.fx = (
                build_fx_chain_from_preset(
                    Preset(name=preset.name, kind="fx_chain", effects=preset.effects)
                )
                if preset.effects
                else None
            )
        if replace_mixer:
            if "trim_db" in raw:
                track.trim_db = float(raw["trim_db"])
            elif "gain_db" in raw:
                track.trim_db = float(raw["gain_db"])
            if "fader_db" in raw:
                track.fader_db = float(raw["fader_db"])
            if "pan" in raw:
                track.pan = float(raw["pan"])
            if "width" in raw:
                track.width = float(raw["width"])
            if "solo_safe" in raw:
                track.solo_safe = bool(raw["solo_safe"])
        return track

    def save_bus_strip(
        self,
        bus_name: str,
        name: str | None = None,
        *,
        tags: list[str] | None = None,
        path: str | Path | None = None,
    ) -> Preset:
        """Serialize a Bus's FX chain and mixer strip to a ``bus_strip`` Preset."""
        bus = self.buses.get(bus_name)
        if bus is None:
            raise LookupValidationError(f"Unknown bus {bus_name!r}")
        fx_specs = fx_chain_to_specs(bus.fx) if bus.fx is not None else []
        preset = Preset(
            name=name or f"{bus_name}_bus_strip",
            kind="bus_strip",
            tags=list(tags or ["bus_strip"]),
            effects=fx_specs,
            params={
                "gain_db": float(getattr(bus, "gain_db", 0.0)),
                "trim_db": float(bus.trim_db),
                "fader_db": float(bus.fader_db),
                "pan": float(bus.pan),
                "width": float(bus.width),
                "output_bus": bus.output_bus,
                "solo_safe": bool(getattr(bus, "solo_safe", False)),
            },
        )
        if path is not None:
            save_preset(preset, path)
        return preset

    def apply_bus_strip(
        self,
        bus_name: str,
        preset_or_path: Preset | str | Path,
        *,
        replace_fx: bool = True,
        replace_mixer: bool = True,
    ) -> Bus:
        """Apply a ``bus_strip`` Preset onto an existing Bus."""
        bus = self.buses.get(bus_name)
        if bus is None:
            raise LookupValidationError(f"Unknown bus {bus_name!r}")
        preset = _load_or_validate_preset(preset_or_path, "bus_strip")
        raw = dict(preset.params)
        if replace_fx:
            bus.fx = (
                build_fx_chain_from_preset(
                    Preset(name=preset.name, kind="fx_chain", effects=preset.effects)
                )
                if preset.effects
                else None
            )
        if replace_mixer:
            if "trim_db" in raw:
                bus.trim_db = float(raw["trim_db"])
            elif "gain_db" in raw:
                bus.trim_db = float(raw["gain_db"])
            if "fader_db" in raw:
                bus.fader_db = float(raw["fader_db"])
            if "pan" in raw:
                bus.pan = float(raw["pan"])
            if "width" in raw:
                bus.width = float(raw["width"])
            if "solo_safe" in raw:
                bus.solo_safe = bool(raw["solo_safe"])
        return bus
