"""Session inspection and serialization helpers."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core._session_models import (
    SendRoute,
    Track,
)
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.playlist import (
    clip_summary,
)
from vibewhl.fx.chain import FXChain, FXStage, ParallelFX


class _SessionInspectMixin:
    """Session inspection and serialization helpers."""

    @staticmethod
    def _sends_for_inspect(sends: Any) -> Any:
        if isinstance(sends, Mapping):
            out: dict[str, Any] = {}
            for key, val in sends.items():
                if isinstance(val, SendRoute):
                    out[str(key)] = {
                        "target": val.target or str(key),
                        "gain_db": val.gain_db,
                        "pre_fader": val.pre_fader,
                        "sidechain_only": val.sidechain_only,
                    }
                elif hasattr(val, "target") and hasattr(val, "gain_db"):
                    out[str(key)] = {
                        "target": str(val.target),
                        "gain_db": float(val.gain_db),
                        "pre_fader": bool(getattr(val, "pre_fader", False)),
                        "sidechain_only": bool(getattr(val, "sidechain_only", False)),
                    }
                else:
                    out[str(key)] = copy.deepcopy(val)
            return out
        if isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
            return [
                {
                    "target": getattr(val, "target", ""),
                    "gain_db": float(getattr(val, "gain_db", 0.0)),
                    "pre_fader": bool(getattr(val, "pre_fader", False)),
                    "sidechain_only": bool(getattr(val, "sidechain_only", False)),
                }
                for val in sends
            ]
        return sends

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """Convert arbitrary Python/NumPy values into strict JSON-safe primitives."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            fval = float(value)
            return fval if math.isfinite(fval) else None
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, str):
            return value
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Enum):
            return _SessionInspectMixin._json_safe(value.value)
        if isinstance(value, np.ndarray):
            return {
                "type": "ndarray",
                "shape": [int(dim) for dim in value.shape],
                "dtype": str(value.dtype),
            }
        if isinstance(value, Mapping):
            return {str(k): _SessionInspectMixin._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [_SessionInspectMixin._json_safe(v) for v in value]
        return type(value).__name__

    @staticmethod
    def _fx_stage_names(chain: FXChain | MidiFXChain | None) -> list[str]:
        if chain is None:
            return []
        names: list[str] = []
        for stage in getattr(chain, "_stages", []):
            nm = getattr(stage, "name", None)
            if not nm:
                raw_nm = getattr(stage, "__name__", None)
                nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(stage).__name__
            names.append(str(nm))
        return names

    @classmethod
    def _serialize_parallel_branch(
        cls,
        branch_index: int,
        branch: Any,
        weight: float,
    ) -> dict[str, Any]:
        safe_weight = cls._json_safe(float(weight))
        if branch is None:
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "dry",
                "stages": [],
            }
        if isinstance(branch, FXChain):
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "FXChain",
                "stages": cls._fx_stage_details(branch),
            }
        if isinstance(branch, ParallelFX):
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "ParallelFX",
                "enabled": bool(branch.enabled),
                "mix": cls._json_safe(float(branch.mix)),
                "weights": [cls._json_safe(float(w)) for w in branch.weights],
                "branches": [
                    cls._serialize_parallel_branch(idx, sub, w)
                    for idx, (sub, w) in enumerate(
                        zip(branch.chains, branch.weights, strict=True)
                    )
                ],
            }
        if isinstance(branch, FXStage):
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "FXStage",
                "stages": [cls._serialize_fx_stage(0, branch)],
            }
        raw_nm = getattr(branch, "__name__", None)
        nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(branch).__name__
        return {
            "index": branch_index,
            "weight": safe_weight,
            "type": "callable",
            "name": str(nm),
        }

    @classmethod
    def _serialize_fx_stage(cls, idx: int, stage: Any) -> dict[str, Any]:
        nm = getattr(stage, "name", None)
        if not nm:
            raw_nm = getattr(stage, "__name__", None)
            nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(stage).__name__
        processor = getattr(stage, "processor", None)
        is_parallel = isinstance(processor, ParallelFX)
        raw_params = getattr(stage, "params", None)
        params_dict: dict[str, Any] = {}
        if isinstance(raw_params, Mapping):
            for k, v in raw_params.items():
                if is_parallel and str(k) == "chains":
                    continue
                params_dict[str(k)] = cls._json_safe(v)
        enabled = bool(getattr(stage, "enabled", True))
        mix = float(getattr(stage, "mix", 1.0))
        if is_parallel:
            enabled = bool(enabled and getattr(processor, "enabled", True))
            mix = mix * float(getattr(processor, "mix", 1.0))
        entry: dict[str, Any] = {
            "index": int(idx),
            "name": str(nm),
            "method_name": getattr(stage, "method_name", None),
            "enabled": enabled,
            "mix": cls._json_safe(mix),
            "params": params_dict,
        }
        if is_parallel:
            assert isinstance(processor, ParallelFX)
            entry["weights"] = [cls._json_safe(float(w)) for w in processor.weights]
            entry["branches"] = [
                cls._serialize_parallel_branch(b_idx, branch, weight)
                for b_idx, (branch, weight) in enumerate(
                    zip(processor.chains, processor.weights, strict=True)
                )
            ]
        return entry

    @classmethod
    def _fx_stage_details(cls, chain: FXChain | None) -> list[dict[str, Any]]:
        if chain is None:
            return []
        return [
            cls._serialize_fx_stage(idx, stage)
            for idx, stage in enumerate(getattr(chain, "_stages", []))
        ]

    @classmethod
    def _instrument_details(cls, track: Track) -> dict[str, Any] | None:
        inst = track.instrument
        if inst is None:
            return None
        details: dict[str, Any] = {"class": type(inst).__name__}

        preset = getattr(inst, "preset", None)
        if isinstance(preset, str) and preset:
            details["preset"] = preset

        num_voices = getattr(inst, "num_voices", None)
        if num_voices is None:
            num_voices = getattr(inst, "voices", None)
        if isinstance(num_voices, (int, np.integer)) and not isinstance(
            num_voices, bool
        ):
            details["num_voices"] = int(num_voices)

        oversample = getattr(inst, "oversample", None)
        if isinstance(oversample, (int, np.integer)) and not isinstance(
            oversample, bool
        ):
            details["oversample"] = int(oversample)

        wavetable = getattr(inst, "wavetable", None)
        if wavetable is not None:
            details["wavetable"] = cls._json_safe(wavetable)
        if hasattr(inst, "wavetable_b"):
            details["wavetable_b"] = cls._json_safe(getattr(inst, "wavetable_b", None))
        if hasattr(inst, "morph"):
            details["morph"] = cls._json_safe(getattr(inst, "morph", None))

        sf2_path = getattr(inst, "sf2_path", None)
        if sf2_path is not None:
            details["sf2_path"] = cls._json_safe(sf2_path)
        backend = getattr(inst, "backend", None)
        if isinstance(backend, str) and backend:
            details["backend"] = backend

        live_params: dict[str, Any] = {}
        defaults = cls._synth_parameter_defaults(track)
        for k, v in defaults.items():
            live_params[str(k)] = cls._json_safe(v)
        inst_params = getattr(inst, "params", None)
        if isinstance(inst_params, Mapping):
            for k, v in inst_params.items():
                live_params[str(k)] = cls._json_safe(v)

        for attr in (
            "morph",
            "unison_detune_cents",
            "cutoff_hz",
            "resonance",
            "env_amount",
            "attack_s",
            "decay_s",
            "sustain",
            "release_s",
            "flt_attack_s",
            "flt_decay_s",
            "flt_sustain",
            "flt_release_s",
            "root_note",
            "start_frac",
            "end_frac",
        ):
            if hasattr(inst, attr) and attr not in live_params:
                val = getattr(inst, attr)
                if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
                    val, bool
                ):
                    live_params[attr] = cls._json_safe(val)

        if live_params:
            details["params"] = live_params

        return details

    @classmethod
    def _tuning_for_inspect(cls, tuning_system: Any | None) -> dict[str, Any]:
        if tuning_system is None:
            return {"name": "12-TET", "status": "default"}
        if isinstance(tuning_system, str):
            return {"name": tuning_system, "status": "configured"}
        name = getattr(tuning_system, "name", None)
        is_plain_callable = callable(tuning_system) and name is None and getattr(tuning_system, "cents", None) is None
        if not name:
            fn_name = getattr(tuning_system, "__name__", None)
            name = (
                fn_name
                if fn_name and fn_name != "<lambda>"
                else type(tuning_system).__name__
            )
        out: dict[str, Any] = {
            "name": str(name),
            "status": "custom" if is_plain_callable else "configured",
        }
        description = getattr(tuning_system, "description", None)
        if isinstance(description, str) and description:
            out["description"] = description
        cents = getattr(tuning_system, "cents", None)
        if isinstance(cents, Sequence) and not isinstance(cents, (str, bytes)):
            cents_list = [cls._json_safe(float(c)) for c in cents]
            out["cents"] = cents_list
            steps = getattr(tuning_system, "steps_per_period", len(cents_list))
            out["steps_per_period"] = int(steps)
            out["scale_size"] = int(steps)
            if cents_list:
                period = getattr(tuning_system, "period_cents", cents_list[-1])
                out["period_cents"] = cls._json_safe(float(period))
        for attr in ("root_midi", "reference_midi"):
            val = getattr(tuning_system, attr, None)
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                out[attr] = int(val)
        ref_hz = getattr(tuning_system, "reference_hz", None)
        if isinstance(ref_hz, (int, float, np.integer, np.floating)) and not isinstance(
            ref_hz, bool
        ):
            out["reference_hz"] = cls._json_safe(float(ref_hz))
        unmapped_policy = getattr(tuning_system, "unmapped_policy", None)
        if isinstance(unmapped_policy, str) and unmapped_policy:
            out["unmapped_policy"] = unmapped_policy
        kbm = getattr(tuning_system, "kbm", None)
        if kbm is not None:
            out["kbm"] = {
                "map_size": int(getattr(kbm, "map_size", 0)),
                "first_midi": int(getattr(kbm, "first_midi", 0)),
                "last_midi": int(getattr(kbm, "last_midi", 127)),
                "middle_midi": int(getattr(kbm, "middle_midi", 60)),
                "reference_midi": int(getattr(kbm, "reference_midi", 69)),
                "reference_hz": cls._json_safe(float(getattr(kbm, "reference_hz", 440.0))),
                "formal_octave": int(getattr(kbm, "formal_octave", 0)),
                "mapping": [
                    int(deg) if deg is not None else None
                    for deg in getattr(kbm, "mapping", ())
                ],
            }
        return out

    def inspect(self, include_targets: bool = False) -> dict[str, Any]:
        """Return a structured, read-only session summary (ADR 0008 introspection).

        Covers Timeline/tempo, Meter Map, Tuning System, Tracks with
        instruments/clips/FX stages and structured details, Playlist
        clips/Sections/Chord Lane, and Bus/Aux routing with sidechains.
        Existing keys and types are preserved; pass ``include_targets=True``
        to embed ``self.list_targets()``.
        """
        tl = self.timeline
        tracks: dict[str, Any] = {}
        for name, t in self.tracks.items():
            tracks[name] = {
                "trim_db": self._json_safe(t.trim_db),
                "gain_db": self._json_safe(t.gain_db),
                "fader_db": self._json_safe(t.fader_db),
                "pan": self._json_safe(t.pan),
                "width": self._json_safe(t.width),
                "bus": t.bus,
                "sends": self._json_safe(self._sends_for_inspect(t.sends)),
                "mute": t.mute,
                "solo": t.solo,
                "has_volume_automation": t.volume_automation is not None,
                "has_pan_automation": t.pan_automation is not None,
                "has_width_automation": t.width_automation is not None,
                "has_modulations": bool(t.modulations),
                "offset_samples": t.offset_samples,
                "phase_invert": t.phase_invert,
                "fx_stages": self._fx_stage_names(t.fx),
                "fx_stage_details": self._fx_stage_details(t.fx),
                "midi_fx_stages": self._fx_stage_names(t.midi_fx),
                "instrument": type(t.instrument).__name__
                if t.instrument is not None
                else None,
                "instrument_details": self._instrument_details(t),
                "has_audio": t.audio is not None,
                "follow_chords": t.follow_chords,
                "clips": [clip_summary(c, tl) for c in self._merged_clips(t)],
            }
        playlist_clips: dict[str, Any] = {
            track_name: [clip_summary(c, tl) for c in clips]
            for track_name, clips in self.playlist.clips_by_track.items()
        }
        # Tracks may own clips not registered on the playlist (direct Track.clips appends).
        for name, t in self.tracks.items():
            merged = [clip_summary(c, tl) for c in self._merged_clips(t)]
            if merged:
                playlist_clips[name] = merged
        summary: dict[str, Any] = {
            "title": self.title,
            "bpm": self._json_safe(self.bpm),
            "bars": self._json_safe(self.bars),
            "beats_per_bar": self.beats_per_bar,
            "duration_seconds": self._json_safe(tl.bars_to_seconds(self.bars)),
            "tempo_points": [
                [self._json_safe(p[0]), self._json_safe(p[1])]
                for p in self.tempo_points
            ],
            "total_samples": self.total_samples,
            "timeline": {
                "bpm": self._json_safe(self.bpm),
                "beats_per_bar": self.beats_per_bar,
                "tempo_points": [
                    [self._json_safe(p[0]), self._json_safe(p[1])]
                    for p in self.tempo_points
                ],
                "duration_seconds": self._json_safe(tl.bars_to_seconds(self.bars)),
                "total_samples": self.total_samples,
            },
            "meter_map": (
                {
                    "beats_per_bar": self.beats_per_bar,
                    "changes": [
                        {
                            "bar": int(mc.bar),
                            "numerator": int(mc.numerator),
                            "denominator": int(mc.denominator),
                            "label": mc.label,
                            "beats_per_bar": self._json_safe(float(mc.beats_per_bar)),
                            "accent_grouping": list(mc.accent_grouping)
                            if mc.accent_grouping is not None
                            else None,
                        }
                        for mc in tl.meter_map.changes
                    ],
                }
                if tl.meter_map is not None
                else {"beats_per_bar": self.beats_per_bar, "changes": []}
            ),
            "tuning_system": self._tuning_for_inspect(
                self.tuning if self.tuning is not None else self.tuning_system
            ),
            "tracks": tracks,
            "buses": {
                name: {
                    "is_aux": b.is_aux,
                    "trim_db": self._json_safe(b.trim_db),
                    "gain_db": self._json_safe(b.gain_db),
                    "fader_db": self._json_safe(b.fader_db),
                    "pan": self._json_safe(b.pan),
                    "width": self._json_safe(b.width),
                    "phase_invert": b.phase_invert,
                    "sends": self._json_safe(self._sends_for_inspect(b.sends)),
                    "output_bus": b.output_bus,
                    "mute": b.mute,
                    "solo": b.solo,
                    "has_volume_automation": b.volume_automation is not None,
                    "has_pan_automation": b.pan_automation is not None,
                    "has_width_automation": b.width_automation is not None,
                    "has_modulations": bool(b.modulations),
                    "fx_stages": self._fx_stage_names(b.fx),
                    "fx_stage_details": self._fx_stage_details(b.fx),
                }
                for name, b in self.buses.items()
            },
            "sidechains": [
                {
                    "target": s.target,
                    "trigger": s.trigger,
                    "ratio": self._json_safe(s.ratio),
                    "mode": s.mode,
                }
                for s in self.sidechains
            ],
            "modulations": [
                *[
                    {
                        "owner": "session",
                        "target": r.target,
                        "source": type(r.source).__name__
                        if r.source is not None
                        else None,
                        "depth": self._json_safe(r.depth),
                        "mode": r.mode or "auto",
                        "enabled": r.enabled,
                    }
                    for r in self.modulations
                ],
                *[
                    {
                        "owner": f"track:{t.name}",
                        "target": r.target,
                        "source": type(r.source).__name__
                        if r.source is not None
                        else None,
                        "depth": self._json_safe(r.depth),
                        "mode": r.mode or "auto",
                        "enabled": r.enabled,
                    }
                    for t in self.tracks.values()
                    for r in t.modulations
                ],
                *[
                    {
                        "owner": f"bus:{b.name}",
                        "target": r.target,
                        "source": type(r.source).__name__
                        if r.source is not None
                        else None,
                        "depth": self._json_safe(r.depth),
                        "mode": r.mode or "auto",
                        "enabled": r.enabled,
                    }
                    for b in self.buses.values()
                    for r in b.modulations
                ],
            ],
            "master_fx_stages": self._fx_stage_names(self.master_fx),
            "master_fx_stage_details": self._fx_stage_details(self.master_fx),
            "post_master_fx_stages": self._fx_stage_names(self.post_master_fx),
            "post_master_fx_stage_details": self._fx_stage_details(self.post_master_fx),
            "playlist": {
                "clips": playlist_clips,
                "sections": [
                    {
                        "name": s.name,
                        "start_beat": self._json_safe(float(s.start_beat)),
                        "length_beats": self._json_safe(float(s.length_beats)),
                        "end_beat": self._json_safe(float(s.end_beat)),
                        "mute": bool(s.mute),
                    }
                    for s in self.playlist.sections.sections
                ],
                "chord_lane": [
                    {
                        "start_beat": self._json_safe(float(b.start_beat)),
                        "duration_beats": self._json_safe(float(b.duration_beats)),
                        "end_beat": self._json_safe(float(b.end_beat)),
                        "chord": b.chord.symbol
                        if hasattr(b.chord, "symbol")
                        else str(b.chord),
                    }
                    for b in self.playlist.chord_lane.blocks
                ],
            },
        }
        if include_targets:
            summary["targets"] = self.list_targets()
        return summary

    @staticmethod
    def _format_fx_stages_text(
        stage_names: list[str],
        stage_details: list[dict[str, Any]],
    ) -> list[str]:
        if not stage_details:
            return stage_names
        return [
            f"{st['name']}(bypassed)" if not st.get("enabled", True) else str(st["name"])
            for st in stage_details
        ]

    def inspect_text(self) -> str:
        """Return a compact, human-readable text summary of ``self.inspect()``."""
        info = self.inspect()
        meter_changes = info["meter_map"]["changes"]
        if not meter_changes:
            meter_s = f"{info['beats_per_bar']}/4"
        elif len(meter_changes) == 1 and meter_changes[0]["bar"] == 0:
            mc = meter_changes[0]
            meter_s = f"{mc['numerator']}/{mc['denominator']}"
        else:
            meter_s = ", ".join(
                f"{mc['numerator']}/{mc['denominator']}@bar{mc['bar']}"
                for mc in meter_changes
            )
        lines = [
            (
                f"Session '{info['title']}' | {info['bpm']:.1f} BPM | {info['bars']} bars "
                f"({meter_s}, {info['duration_seconds']:.2f}s)"
            )
        ]
        tuning_info = info["tuning_system"]
        if tuning_info.get("status") != "default":
            details = []
            if "scale_size" in tuning_info:
                details.append(f"{tuning_info['scale_size']}-note")
            if "reference_hz" in tuning_info:
                details.append(f"ref={tuning_info['reference_hz']:.1f}Hz")
            detail_s = f" ({', '.join(details)})" if details else ""
            lines.append(f"Tuning: {tuning_info['name']}{detail_s}")
        if info["tracks"]:
            lines.append(f"Tracks ({len(info['tracks'])}):")
            for name, t in info["tracks"].items():
                flags = []
                if t["mute"]:
                    flags.append("M")
                if t["solo"]:
                    flags.append("S")
                flag_s = f" [{','.join(flags)}]" if flags else ""
                fx_labels = self._format_fx_stages_text(
                    t["fx_stages"], t.get("fx_stage_details", [])
                )
                fx_s = f" fx={fx_labels}" if fx_labels else ""
                lines.append(
                    f"  - {name}: bus={t['bus']} trim={t['trim_db']:+.1f}dB "
                    f"fader={t['fader_db']:+.1f}dB pan={t['pan']:+.2f}{flag_s}{fx_s}"
                )
        if info["buses"]:
            lines.append(f"Buses ({len(info['buses'])}):")
            for name, b in info["buses"].items():
                kind = "aux" if b["is_aux"] else "bus"
                out_b = b["output_bus"] or "master"
                fx_labels = self._format_fx_stages_text(
                    b["fx_stages"], b.get("fx_stage_details", [])
                )
                fx_s = f" fx={fx_labels}" if fx_labels else ""
                lines.append(
                    f"  - {name} ({kind} -> {out_b}): trim={b['trim_db']:+.1f}dB "
                    f"fader={b['fader_db']:+.1f}dB pan={b['pan']:+.2f}{fx_s}"
                )
        if info["sidechains"]:
            lines.append(
                "Sidechains: "
                + ", ".join(
                    f"{s['trigger']}->{s['target']} ({s['ratio']}:1)"
                    for s in info["sidechains"]
                )
            )
        if info["modulations"]:
            lines.append(f"Modulations ({len(info['modulations'])}):")
            for m in info["modulations"]:
                lines.append(
                    f"  - [{m['owner']}] {m['source']} -> {m['target']} "
                    f"(depth={m['depth']}, mode={m['mode']})"
                )
        if info["playlist"]["sections"]:
            lines.append(
                "Sections: "
                + ", ".join(
                    f"{s['name']}@{s['start_beat']:.1f}..{s['end_beat']:.1f}"
                    for s in info["playlist"]["sections"]
                )
            )
        if info["master_fx_stages"]:
            master_labels = self._format_fx_stages_text(
                info["master_fx_stages"], info.get("master_fx_stage_details", [])
            )
            lines.append(f"Master FX: {master_labels}")
        if info["post_master_fx_stages"]:
            post_labels = self._format_fx_stages_text(
                info["post_master_fx_stages"],
                info.get("post_master_fx_stage_details", []),
            )
            lines.append(f"Post-Master FX: {post_labels}")
        return "\n".join(lines)

