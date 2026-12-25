"""Session mixin: _SessionInspectMixin."""

import copy
import math
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.assembly._session_models import (
    SendRoute,
    Track,
)
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import _PARAM_ALIASES, FXChain
from vibewhl.fx.modular import _is_chain_like_param

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionInspectMixin(_SessionMixinHost):
    """Internal Session mixin."""

    @staticmethod
    def _sends_for_inspect(sends: Any) -> Any:
        if isinstance(sends, Mapping):
            out: dict[str, Any] = {}
            for key, val in sends.items():
                if isinstance(val, SendRoute) or (
                    hasattr(val, "target") and hasattr(val, "gain_db")
                ):
                    pf = bool(getattr(val, "pre_fader", False))
                    entry: dict[str, Any] = {
                        "target": str(val.target) if val.target else str(key),
                        "gain_db": float(val.gain_db),
                        "pre_fader": pf,
                        "tap": getattr(val, "tap", None)
                        or ("pre_fader" if pf else "post_fader"),
                        "mute": bool(getattr(val, "mute", False)),
                        "sidechain_only": bool(getattr(val, "sidechain_only", False)),
                        "pan": getattr(val, "pan", None),
                    }
                    if getattr(val, "pan_mode", "balance") != "balance":
                        entry["pan_mode"] = val.pan_mode
                    if getattr(val, "pan_law", None) is not None:
                        entry["pan_law"] = val.pan_law
                    if getattr(val, "pan_l", None) is not None:
                        entry["pan_l"] = val.pan_l
                    if getattr(val, "pan_r", None) is not None:
                        entry["pan_r"] = val.pan_r
                    out[str(key)] = entry
                else:
                    out[str(key)] = copy.deepcopy(val)
            return out
        if isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
            seq_out: list[dict[str, Any]] = []
            for val in sends:
                pf = bool(getattr(val, "pre_fader", False))
                seq_out.append(
                    {
                        "target": getattr(val, "target", ""),
                        "gain_db": float(getattr(val, "gain_db", 0.0)),
                        "pre_fader": pf,
                        "tap": getattr(val, "tap", None)
                        or ("pre_fader" if pf else "post_fader"),
                        "mute": bool(getattr(val, "mute", False)),
                        "sidechain_only": bool(getattr(val, "sidechain_only", False)),
                        "pan": getattr(val, "pan", None),
                    }
                )
            return seq_out
        return sends

    @classmethod
    def _modulators_for_inspect(
        cls, modulators: Mapping[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """Serialize registered modulators with class name and JSON-safe parameter defaults."""
        from vibewhl.core.modulation import _modulator_params

        out: dict[str, dict[str, Any]] = {}
        for mname, mod in modulators.items():
            entry: dict[str, Any] = {"class": type(mod).__name__}
            params: dict[str, Any] = {}
            for param_name, base_val, _aliases in _modulator_params(mod):
                params[param_name] = cls._json_safe(base_val)
            if params:
                entry["params"] = params
            for attr in (
                "rate_hz",
                "rate_beats",
                "shape",
                "value",
                "steps",
                "attack_ms",
                "release_ms",
            ):
                if hasattr(mod, attr):
                    entry[attr] = cls._json_safe(getattr(mod, attr))
            out[mname] = entry
        return out

    @staticmethod
    def _format_sends_text(sends: Any) -> str:
        """Format track/bus sends for ``inspect_text()``."""
        if not sends:
            return ""
        parts: list[str] = []
        if isinstance(sends, Mapping):
            for key, val in sends.items():
                if isinstance(val, Mapping):
                    tgt = val.get("target") or str(key)
                    gain = val.get("gain_db", 0.0)
                    tags: list[str] = []
                    tap = val.get("tap")
                    if tap == "pre_fx":
                        tags.append("pre_fx")
                    elif val.get("pre_fader") or tap == "pre_fader":
                        tags.append("pre")
                    if val.get("mute"):
                        tags.append("M")
                    if val.get("sidechain_only"):
                        tags.append("sc")
                    tag_s = f"({','.join(tags)})" if tags else ""
                    parts.append(f"{tgt}:{float(gain):+.1f}dB{tag_s}")
                else:
                    parts.append(f"{key}:{float(val):+.1f}dB")
        elif isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
            for val in sends:
                if isinstance(val, Mapping):
                    tgt = val.get("target", "")
                    gain = val.get("gain_db", 0.0)
                    parts.append(f"{tgt}:{float(gain):+.1f}dB")
        return f" sends=[{', '.join(parts)}]" if parts else ""

    @staticmethod
    def _format_automation_flags_text(entry: Mapping[str, Any]) -> str:
        """Format attached volume/pan/width automation indicators for ``inspect_text()``."""
        auto_flags: list[str] = []
        if entry.get("has_volume_automation"):
            auto_flags.append("vol")
        if entry.get("has_pan_automation"):
            auto_flags.append("pan")
        if entry.get("has_width_automation"):
            auto_flags.append("width")
        if entry.get("has_mute_automation"):
            auto_flags.append("mute")
        return f" auto=[{','.join(auto_flags)}]" if auto_flags else ""

    @staticmethod
    def _format_pan_text(entry: Mapping[str, Any]) -> str:
        pan_mode = entry.get("pan_mode", "balance")
        if pan_mode == "dual":
            pan_s = f"pan=dual({entry.get('pan_l', -1.0):+.2f},{entry.get('pan_r', 1.0):+.2f})"
        elif pan_mode != "balance":
            pan_s = f"pan={entry['pan']:+.2f}({pan_mode})"
        else:
            pan_s = f"pan={entry['pan']:+.2f}"
        if entry.get("pan_law"):
            pan_s += f" pan_law={entry['pan_law']}"
        return pan_s

    @classmethod
    def _format_track_line_text(
        cls, name: str, t: Mapping[str, Any], fx_fmt: Any
    ) -> str:
        flags = [
            lbl
            for cond, lbl in (
                (t["mute"], "M"),
                (t["solo"], "S"),
                (t.get("phase_invert"), "phase_inv"),
                (
                    t.get("is_frozen"),
                    "F:pre" if t.get("freeze_mode") == "pre_fader" else "F",
                ),
            )
            if cond
        ]
        flag_s = f" [{','.join(flags)}]" if flags else ""
        w = t.get("width", 1.0)
        width_s = (
            f" width={float(w):.2f}"
            if w is not None and abs(float(w) - 1.0) > 1e-6
            else ""
        )
        dly = t.get("delay_ms", 0.0)
        delay_s = (
            f" delay={float(dly):+.2f}ms"
            if dly is not None and abs(float(dly)) > 1e-6
            else ""
        )
        inst_s = cls._format_instrument_text(t)
        sends_s = cls._format_sends_text(t.get("sends"))
        auto_s = cls._format_automation_flags_text(t)
        fx_labels = fx_fmt(t["fx_stages"], t.get("fx_stage_details", []))
        fx_s = f" fx={fx_labels}" if fx_labels else ""
        tuning_s = f" tuning={t['tuning']}" if t.get("tuning") else ""
        mfx_rack = t.get("midi_fx_rack")
        if isinstance(mfx_rack, Mapping):
            mfx_s = f" midi_fx=MidiFXRack({mfx_rack.get('name', 'rack')}, chains={len(mfx_rack.get('chains', []))})"
        else:
            mfx = fx_fmt(
                t.get("midi_fx_stages", []), t.get("midi_fx_stage_details", [])
            )
            mfx_s = f" midi_fx={mfx}" if mfx else ""
        pan_s = cls._format_pan_text(t)
        key_s = (
            f" follow_key({t.get('key_mode', 'transpose')})"
            if t.get("follow_key")
            else ""
        )
        ov_s = (
            f" overlap={t['overlap_mode']}"
            if t.get("overlap_mode") and t["overlap_mode"] != "overlap"
            else ""
        )
        mo = t.get("multiout")
        mo_s = (
            f" multiout={mo['targets']}"
            if isinstance(mo, dict) and mo.get("targets")
            else ""
        )
        return (
            f"  - {name}: bus={t['bus']} trim={t['trim_db']:+.1f}dB "
            f"fader={t['fader_db']:+.1f}dB {pan_s}{width_s}{delay_s}"
            f"{flag_s}{inst_s}{mo_s}{sends_s}{auto_s}{key_s}{ov_s}{tuning_s}{fx_s}{mfx_s}"
        )

    @classmethod
    def _format_bus_line_text(cls, name: str, b: Mapping[str, Any], fx_fmt: Any) -> str:
        kind = "aux" if b["is_aux"] else "bus"
        out_b = b["output_bus"] or "master"
        bflags = [
            lbl
            for cond, lbl in (
                (b.get("mute"), "M"),
                (b.get("solo"), "S"),
                (b.get("phase_invert"), "phase_inv"),
            )
            if cond
        ]
        bflag_s = f" [{','.join(bflags)}]" if bflags else ""
        bw = b.get("width", 1.0)
        bwidth_s = (
            f" width={float(bw):.2f}"
            if bw is not None and abs(float(bw) - 1.0) > 1e-6
            else ""
        )
        bdly = b.get("delay_ms", 0.0)
        bdelay_s = (
            f" delay={float(bdly):+.2f}ms"
            if bdly is not None and abs(float(bdly)) > 1e-6
            else ""
        )
        bsends_s = cls._format_sends_text(b.get("sends"))
        bauto_s = cls._format_automation_flags_text(b)
        fx_labels = fx_fmt(b["fx_stages"], b.get("fx_stage_details", []))
        fx_s = f" fx={fx_labels}" if fx_labels else ""
        bpan_s = cls._format_pan_text(b)
        return (
            f"  - {name} ({kind} -> {out_b}): trim={b['trim_db']:+.1f}dB "
            f"fader={b['fader_db']:+.1f}dB {bpan_s}{bwidth_s}{bdelay_s}"
            f"{bflag_s}{bsends_s}{bauto_s}{fx_s}"
        )

    @staticmethod
    def _format_instrument_text(entry: Mapping[str, Any]) -> str:
        """Format track instrument name and preset when present."""
        inst = entry.get("instrument")
        if not inst:
            return ""
        details = entry.get("instrument_details")
        preset = details.get("preset") if isinstance(details, Mapping) else None
        if preset:
            return f" inst={inst}({preset})"
        return f" inst={inst}"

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
            return {
                str(k): _SessionInspectMixin._json_safe(v) for k, v in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [_SessionInspectMixin._json_safe(v) for v in value]
        return type(value).__name__

    @staticmethod
    def _fx_stage_names(chain: FXChain | MidiFXChain | MidiFXRack | None) -> list[str]:
        if chain is None:
            return []
        if isinstance(chain, MidiFXRack):
            rack_names: list[str] = []
            for c in chain.chains:
                sub = _SessionInspectMixin._fx_stage_names(c.midi_fx)
                if sub:
                    rack_names.extend(f"{c.name}:{s}" for s in sub)
                else:
                    rack_names.append(c.name)
            return rack_names or [f"MidiFXRack({chain.name})"]
        names: list[str] = []
        for stage in getattr(chain, "_stages", []):
            nm = getattr(stage, "name", None)
            if not nm:
                raw_nm = getattr(stage, "__name__", None)
                nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(stage).__name__
            names.append(str(nm))
        return names

    @classmethod
    def _serialize_fx_stage(cls, idx: int, stage: Any) -> dict[str, Any]:
        nm = getattr(stage, "name", None)
        if not nm:
            raw_nm = getattr(stage, "__name__", None)
            nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(stage).__name__
        processor = getattr(stage, "processor", None)
        inspect_fn = getattr(processor, "inspect", None)
        proc_info: Mapping[str, Any] | None = None
        if callable(inspect_fn):
            try:
                res = inspect_fn()
            except Exception:  # noqa: BLE001 - custom processor probe
                res = None
            if isinstance(res, Mapping):
                proc_info = res
        has_inspect = proc_info is not None

        raw_params = getattr(stage, "params", None)
        params_dict: dict[str, Any] = {}
        if isinstance(raw_params, Mapping):
            for k, v in raw_params.items():
                key = str(k)
                if _is_chain_like_param(key, v, has_inspect=has_inspect):
                    continue
                params_dict[key] = cls._json_safe(v)

        enabled = bool(getattr(stage, "enabled", True))
        mix = float(getattr(stage, "mix", 1.0))
        if proc_info is not None:
            if isinstance(proc_info.get("enabled"), bool):
                enabled = bool(enabled and proc_info["enabled"])
            proc_mix = proc_info.get("mix")
            if isinstance(
                proc_mix, (int, float, np.integer, np.floating)
            ) and not isinstance(proc_mix, bool):
                mix = mix * float(proc_mix)

        entry: dict[str, Any] = {
            "index": int(idx),
            "name": str(nm),
            "method_name": getattr(stage, "method_name", None),
            "enabled": enabled,
            "mix": cls._json_safe(mix),
            "params": params_dict,
        }
        if proc_info is not None:
            for k, v in proc_info.items():
                key = str(k)
                if key in ("index", "name", "method_name", "enabled", "mix", "params"):
                    continue
                entry[key] = cls._json_safe(v)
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
    def _midi_fx_stage_details(
        cls, chain: MidiFXChain | MidiFXRack | None
    ) -> list[dict[str, Any]]:
        if chain is None:
            return []
        if isinstance(chain, MidiFXRack):
            return [
                {
                    "kind": "midi_fx_rack_chain",
                    "rack": chain.name,
                    "name": c.name,
                    "enabled": bool(c.enabled),
                    "low_note": int(c.low_note),
                    "high_note": int(c.high_note),
                    "low_vel": int(c.low_vel),
                    "high_vel": int(c.high_vel),
                    "stages": cls._midi_fx_stage_details(c.midi_fx),
                }
                for c in chain.chains
            ]
        inspect_fn = getattr(chain, "inspect", None)
        if callable(inspect_fn):
            raw = inspect_fn()
            safe = cls._json_safe(raw)
            return safe if isinstance(safe, list) else []
        return []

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
                if isinstance(
                    val, (int, float, np.integer, np.floating)
                ) and not isinstance(val, bool):
                    live_params[attr] = cls._json_safe(val)

        inspect_fn = getattr(inst, "inspect", None)
        if callable(inspect_fn):
            try:
                inst_extra = inspect_fn()
            except Exception:  # noqa: BLE001 - custom instrument probe
                inst_extra = None
            if isinstance(inst_extra, Mapping):
                for k, v in inst_extra.items():
                    key = str(k)
                    if key == "params" and isinstance(v, Mapping):
                        for pk, pv in v.items():
                            live_params[str(pk)] = cls._json_safe(pv)
                    elif key != "class":
                        details[key] = cls._json_safe(v)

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
        is_plain_callable = (
            callable(tuning_system)
            and name is None
            and getattr(tuning_system, "cents", None) is None
        )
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
                "reference_hz": cls._json_safe(
                    float(getattr(kbm, "reference_hz", 440.0))
                ),
                "formal_octave": int(getattr(kbm, "formal_octave", 0)),
                "mapping": [
                    int(deg) if deg is not None else None
                    for deg in getattr(kbm, "mapping", ())
                ],
            }
        return out

    def _canonical_owner_prefix(self, owner_kind: str, owner: str) -> str:
        if owner_kind == "bus":
            return f"bus:{owner}"
        if owner_kind == "master":
            if "master" in self.tracks or "master" in self.buses:
                return "master:"
            return "master"
        low = owner.lower()
        if low == "master" or low.startswith(("track:", "bus:", "aux:", "master:")):
            return f"track:{owner}"
        return owner

    @staticmethod
    def _stage_param_aliases(stage: Any, canon: str) -> list[str]:
        alias_map = _PARAM_ALIASES.get(
            getattr(stage, "method_name", None) or getattr(stage, "name", ""), {}
        )
        if not alias_map:
            return []
        candidates = set(alias_map.keys()) | set(alias_map.values())
        aliases: list[str] = []
        param_name_fn = getattr(stage, "param_name", None)
        for cand in sorted(candidates):
            if cand == canon:
                continue
            resolved = (
                param_name_fn(cand)
                if callable(param_name_fn)
                else alias_map.get(cand, cand)
            )
            if resolved == canon:
                aliases.append(str(cand))
        return aliases

    def _collect_fx_targets(
        self,
        owner_kind: str,
        owner: str,
        chain: FXChain | None,
        *,
        include_aliases: bool,
    ) -> list[dict[str, Any]]:
        if chain is None:
            return []
        if owner_kind == "post_master":
            fx_prefix = "post_master_fx:"
        else:
            prefix = self._canonical_owner_prefix(owner_kind, owner)
            sep = "" if prefix.endswith(":") else "."
            fx_prefix = f"{prefix}{sep}fx:"
        entries: list[dict[str, Any]] = []
        for stage_idx, stage in enumerate(getattr(chain, "_stages", [])):
            stage_params = getattr(stage, "params", None)
            if not isinstance(stage_params, Mapping):
                continue
            seen_params: set[str] = set()
            for raw_param, raw_val in stage_params.items():
                if isinstance(raw_val, bool):
                    continue
                canon = (
                    stage.param_name(str(raw_param))
                    if callable(getattr(stage, "param_name", None))
                    else str(raw_param)
                )
                if canon in seen_params:
                    continue
                try:
                    base_val = float(stage.get_param(canon))
                except (KeyError, ValueError, TypeError):
                    continue
                if not math.isfinite(base_val):
                    continue
                seen_params.add(canon)
                target_str = f"{fx_prefix}{stage_idx}.{canon}"
                entry: dict[str, Any] = {
                    "target": target_str,
                    "owner_kind": owner_kind,
                    "owner": owner,
                    "category": "fx",
                    "param": canon,
                    "stage_index": int(stage_idx),
                    "stage_name": str(getattr(stage, "name", f"stage_{stage_idx}")),
                    "base": base_val,
                }
                if include_aliases:
                    aliases = self._stage_param_aliases(stage, canon)
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [
                        f"{fx_prefix}{stage_idx}.{alias}" for alias in aliases
                    ]
                entries.append(entry)
        return entries

    @staticmethod
    def _compact_inspect_summary(summary: dict[str, Any]) -> dict[str, Any]:
        """Return a deduplicated, compact session summary suitable for < 2 KB agent prompts."""
        compact_tracks: dict[str, Any] = {}
        for name, t in summary.get("tracks", {}).items():
            ct: dict[str, Any] = {
                "bus": t["bus"],
                "fader_db": t["fader_db"],
                "pan": t["pan"],
            }
            if t.get("trim_db"):
                ct["trim_db"] = t["trim_db"]
            if t.get("mute"):
                ct["mute"] = True
            if t.get("solo"):
                ct["solo"] = True
            if t.get("instrument"):
                ct["instrument"] = t["instrument"]
            if t.get("fx_stages"):
                ct["fx_stages"] = t["fx_stages"]
            if t.get("midi_fx_stages"):
                ct["midi_fx_stages"] = t["midi_fx_stages"]
            if isinstance(t.get("midi_fx_rack"), Mapping):
                ct["midi_fx_rack"] = {
                    "name": t["midi_fx_rack"].get("name"),
                    "chains": [
                        c.get("name") for c in t["midi_fx_rack"].get("chains", [])
                    ],
                }
            if t.get("sends"):
                ct["sends"] = {
                    k: (v["gain_db"] if isinstance(v, Mapping) else v)
                    for k, v in t["sends"].items()
                }
            if t.get("clips"):
                ct["clip_count"] = len(t["clips"])
            compact_tracks[name] = ct

        compact_buses: dict[str, Any] = {}
        for name, b in summary.get("buses", {}).items():
            cb: dict[str, Any] = {
                "is_aux": b["is_aux"],
                "fader_db": b["fader_db"],
                "output_bus": b["output_bus"] or "master",
            }
            if b.get("mute"):
                cb["mute"] = True
            if b.get("fx_stages"):
                cb["fx_stages"] = b["fx_stages"]
            compact_buses[name] = cb

        cr = summary.get("control_room", {})
        compact_cr = {k: v for k, v in cr.items() if k != "fx_stage_details"}

        out: dict[str, Any] = {
            "title": summary["title"],
            "bpm": summary["bpm"],
            "bars": summary["bars"],
            "beats_per_bar": summary["beats_per_bar"],
            "duration_seconds": summary["duration_seconds"],
            "tracks": compact_tracks,
            "buses": compact_buses,
            "master_gain_db": summary["master_gain_db"],
            "master_fx_stages": summary["master_fx_stages"],
            "control_room": compact_cr,
            "reference": summary["reference"],
        }
        if summary.get("vca_groups"):
            out["vca_groups"] = {
                k: {"members": v["members"], "fader_db": v["fader_db"]}
                for k, v in summary["vca_groups"].items()
            }
        if summary.get("link_groups"):
            out["link_groups"] = {
                k: {"members": v["members"], "enabled": v["enabled"]}
                for k, v in summary["link_groups"].items()
            }
        if summary.get("mix_snapshots"):
            out["mix_snapshots"] = sorted(summary["mix_snapshots"].keys())
        if summary.get("sidechains"):
            out["sidechains"] = summary["sidechains"]
        if summary.get("post_master_fx_stages"):
            out["post_master_fx_stages"] = summary["post_master_fx_stages"]
        pl = summary.get("playlist", {})
        compact_pl: dict[str, Any] = {}
        if pl.get("sections"):
            compact_pl["sections"] = [s["name"] for s in pl["sections"]]
        if pl.get("markers"):
            compact_pl["markers"] = [
                {"beat": m["beat"], "name": m["name"]} for m in pl["markers"]
            ]
        if pl.get("key_map"):
            compact_pl["key_map"] = pl["key_map"]
        if pl.get("chord_lane"):
            compact_pl["chord_count"] = len(pl["chord_lane"])
        if compact_pl:
            out["playlist"] = compact_pl
        if "targets" in summary:
            out["targets"] = summary["targets"]
        if "pagination" in summary:
            out["pagination"] = summary["pagination"]
        return out
