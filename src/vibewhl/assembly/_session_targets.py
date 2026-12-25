"""Session mixin: _SessionTargetsMixin."""

import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from vibewhl.assembly._session_models import (
    _normalize_sends,
)
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.modulation import (
    _modulator_base_param,
    _resolve_modulator_param,
)
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


_UNIVERSAL_TARGET_PREFIXES: tuple[str, ...] = (
    "track:",
    "bus:",
    "aux:",
    "vca:",
    "post_master_fx:",
    "post_master:",
    "master:",
    "mod:",
    "modulator:",
)
_BARE_UNIVERSAL_OWNERS: tuple[str, ...] = (
    "master",
    "post_master",
    "post_master_fx",
)


def _midi_fx_numeric_params(stage: Any) -> dict[str, float]:
    """Return modulatable finite numeric parameters (excluding bools) on a MidiFXStage."""
    stage_params = getattr(stage, "params", None)
    if not isinstance(stage_params, Mapping):
        return {}
    out: dict[str, float] = {}
    for raw_param, raw_val in stage_params.items():
        if isinstance(raw_val, bool):
            continue
        if not isinstance(raw_val, (int, float)):
            continue
        val = float(raw_val)
        if not math.isfinite(val):
            continue
        out[str(raw_param)] = val
    return out


def _has_universal_target_prefix(target: str) -> bool:
    """Return True if ``target`` already carries a universal namespace prefix or bare master owner."""
    low = str(target).strip().lower()
    if low.startswith(_UNIVERSAL_TARGET_PREFIXES):
        return True
    return any(
        low == owner or low.startswith((owner + ".", owner + ":"))
        for owner in _BARE_UNIVERSAL_OWNERS
    )


class _SessionTargetsMixin(_SessionMixinHost):
    """Internal Session mixin."""

    _PARAM_GAIN: ClassVar[frozenset[str]] = frozenset({"gain_db", "gain"})
    _PARAM_TRIM: ClassVar[frozenset[str]] = frozenset({"trim_db", "trim"})
    _PARAM_FADER: ClassVar[frozenset[str]] = frozenset(
        {"fader_db", "fader", "volume", "volume_db", "level"}
    )
    _PARAM_PAN: ClassVar[frozenset[str]] = frozenset({"pan"})
    _PARAM_PAN_L: ClassVar[frozenset[str]] = frozenset({"pan_l", "pan_left"})
    _PARAM_PAN_R: ClassVar[frozenset[str]] = frozenset({"pan_r", "pan_right"})
    _PARAM_WIDTH: ClassVar[frozenset[str]] = frozenset({"width", "stereo_width"})
    _PARAM_MUTE: ClassVar[frozenset[str]] = frozenset({"mute"})

    def _stage_names(
        self,
        owner_kind: str,
        owner: str,
        *,
        post_master_fx: FXChain | None = None,
    ) -> list[str]:
        if owner_kind == "master":
            chain = self.master_fx
        elif owner_kind == "post_master":
            chain = (
                post_master_fx if post_master_fx is not None else self.post_master_fx
            )
        else:
            obj = (
                self.tracks.get(owner)
                if owner_kind == "track"
                else self.buses.get(owner)
            )
            chain = getattr(obj, "fx", None) if obj is not None else None
        if chain is None:
            return []
        names: list[str] = []
        for st in chain._stages:
            names.append(str(st.name))
            if st.method_name:
                names.append(str(st.method_name))
        return names

    @staticmethod
    def _synth_parameter_defaults(
        obj: Any, *, allow_compile: bool = True
    ) -> dict[str, float]:
        inst = getattr(obj, "instrument", None)
        if inst is None:
            return {}
        if not allow_compile:
            defaults: dict[str, float] = {}
            dsp_code = getattr(inst, "dsp_code", None)
            if isinstance(dsp_code, str) and dsp_code:
                for raw_name in re.findall(
                    r'\b(?:hslider|vslider|nentry|button|checkbox)\s*\(\s*"([^"]+)"',
                    dsp_code,
                ):
                    short = raw_name.split("[", 1)[0].strip()
                    if short:
                        defaults[short] = 0.0
            inst_params = getattr(inst, "params", None)
            if isinstance(inst_params, Mapping):
                for k, v in inst_params.items():
                    if isinstance(v, (int, float, np.integer, np.floating)):
                        defaults[str(k)] = float(v)
            if not defaults and not (isinstance(dsp_code, str) and dsp_code):
                spec_getter = getattr(inst, "parameter_specs", None)
                if callable(spec_getter):
                    try:
                        defaults = {
                            str(k): float(v.default) for k, v in spec_getter().items()
                        }
                    except Exception:  # noqa: BLE001 - custom instrument probe
                        defaults = {}
            return defaults
        getter = getattr(inst, "parameter_defaults", None)
        if callable(getter):
            try:
                defaults = {str(k): float(v) for k, v in getter().items()}
                if defaults:
                    return defaults
            except Exception:  # noqa: BLE001 - custom instrument probe
                defaults = {}
        spec_getter = getattr(inst, "parameter_specs", None)
        if callable(spec_getter):
            try:
                return {str(k): float(v.default) for k, v in spec_getter().items()}
            except Exception:  # noqa: BLE001 - custom instrument probe
                return {}
        return {}

    def _resolve_synth_parameter(
        self, owner: str, param: str, *, allow_compile: bool = True
    ) -> str | None:
        obj = self.tracks.get(owner)
        if obj is None:
            return None
        defaults = self._synth_parameter_defaults(obj, allow_compile=allow_compile)
        raw = str(param).strip()
        if raw in defaults:
            return raw
        low = raw.lower()
        for name in defaults:
            if name.lower() == low:
                return name
        if low == "cutoff" and "cutoff_hz" in defaults:
            return "cutoff_hz"
        if low == "cutoff_hz" and "cutoff" in defaults:
            return "cutoff"
        return None

    def _resolve_fx_target(
        self,
        owner_kind: str,
        owner: str,
        *,
        stage_spec: str | None,
        param: str | None,
        post_master_fx: FXChain | None = None,
    ) -> tuple[int, str]:
        if owner_kind == "master":
            chain = self.master_fx
            if chain is None:
                raise ParameterValidationError(
                    "Target owner 'master' has no master_fx FXChain to target"
                )
        elif owner_kind == "post_master":
            chain = (
                post_master_fx if post_master_fx is not None else self.post_master_fx
            )
            if chain is None:
                raise ParameterValidationError(
                    "Target owner 'post_master' has no post_master_fx FXChain to target"
                )
        else:
            obj = (
                self.tracks.get(owner)
                if owner_kind == "track"
                else self.buses.get(owner)
            )
            if obj is None or obj.fx is None:
                raise ParameterValidationError(
                    f"Target owner '{owner}' has no FXChain to target"
                )
            chain = obj.fx
        if param is None or not str(param).strip():
            raise ParameterValidationError(
                f"FX target on '{owner}' must include a parameter, e.g. 'fx:0.feedback'"
            )
        if stage_spec is None:
            for idx, st in enumerate(chain._stages):
                try:
                    canon = st.param_name(param)
                    st.get_param(canon)
                    return idx, canon
                except (KeyError, ValueError, TypeError):
                    continue
            raise ParameterValidationError(
                f"FXChain on '{owner}' has no stage exposing modulatable parameter '{param}'"
            )
        try:
            if str(stage_spec).lstrip("-").isdigit():
                stage_idx = chain._resolve_stage_index(int(stage_spec))
            else:
                stage_idx = chain._resolve_stage_index(str(stage_spec))
        except (KeyError, IndexError, ValueError) as exc:
            raise ParameterValidationError(
                f"FX stage '{stage_spec}' not found on '{owner}'. "
                + ", ".join(f"{i}:{st.name}" for i, st in enumerate(chain._stages))
            ) from exc
        stage = chain._stages[stage_idx]
        canon = stage.param_name(str(param))
        try:
            stage.get_param(canon)
        except (KeyError, ValueError, TypeError) as exc:
            avail = ", ".join(stage.params) or "(none)"
            raise ParameterValidationError(
                f"FX stage {stage_idx}:{stage.name} on '{owner}' has no numeric parameter "
                f"'{param}'. Available: {avail}"
            ) from exc
        return stage_idx, canon

    def _resolve_target(
        self,
        raw_target: str,
        *,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
        allow_faust_compile: bool = True,
        post_master_fx: FXChain | None = None,
    ) -> tuple[str, str, str, Any]:
        """Resolve a universal target string to ``(owner_kind, owner, category, extra)``.

        ``category`` is one of ``gain_db``, ``pan``, ``width``, ``send`` or
        ``fx`` (with ``extra=(stage_index, param_name)``).
        """
        raw = str(raw_target).strip()
        if not raw:
            raise ParameterValidationError("Universal target cannot be empty")
        forced: str | None = None
        owner_kind: str | None = None
        owner: str | None = None
        rest = raw
        m = re.match(
            r"^(track|bus|aux|vca|post_master_fx|post_master|master|mod|modulator):",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            tag = m.group(1).lower()
            if tag == "master":
                owner_kind, owner, rest = "master", "master", raw[m.end() :]
            elif tag in ("post_master", "post_master_fx"):
                owner_kind, owner, rest = "post_master", "post_master", raw[m.end() :]
            elif tag == "vca":
                vca_tail = raw[m.end() :].strip()
                vca_name: str | None = None
                vca_rest = ""
                for cand in sorted(self.vca_groups, key=len, reverse=True):
                    if vca_tail == cand:
                        vca_name, vca_rest = cand, ""
                        break
                    if vca_tail.startswith((cand + ".", cand + ":")):
                        vca_name, vca_rest = cand, vca_tail[len(cand) + 1 :]
                        break
                if vca_name is None:
                    parts = re.split(r"[.:]", vca_tail, maxsplit=1)
                    vca_name = parts[0].strip()
                    vca_rest = parts[1].strip() if len(parts) > 1 else ""
                if vca_name not in self.vca_groups:
                    raise ParameterValidationError(
                        f"Unknown VCA group '{vca_name}' in target '{raw_target}'. "
                        "Register it with add_vca_group() first."
                    )
                vca_low = vca_rest.strip().lower()
                if (
                    vca_low == ""
                    or vca_low in self._PARAM_FADER
                    or vca_low in self._PARAM_GAIN
                ):
                    return "vca", vca_name, "fader_db", None
                raise ParameterValidationError(
                    f"Unsupported VCA target '{raw_target}': VCA groups support 'fader_db' "
                    f"(e.g. 'vca:{vca_name}.fader_db')"
                )
            elif tag in ("mod", "modulator"):
                mod_tail = raw[m.end() :]
                sep_idxs = [idx for idx, ch in enumerate(mod_tail) if ch in ".:"]
                if not sep_idxs:
                    raise ParameterValidationError(
                        f"Modulator target '{raw_target}' must include a parameter, e.g. 'mod:lfo1.depth'"
                    )
                idx = sep_idxs[0]
                mod_name = mod_tail[:idx].strip()
                mod_param = mod_tail[idx + 1 :].strip()
                if mod_name not in self.modulators:
                    raise ParameterValidationError(
                        f"Unknown modulator '{mod_name}' in target '{raw_target}'. "
                        "Register it with add_modulator() first."
                    )
                if not mod_param:
                    raise ParameterValidationError(
                        f"Modulator target '{raw_target}' is missing a parameter name"
                    )
                canonical_param = _resolve_modulator_param(
                    self.modulators[mod_name], mod_param
                )
                return "mod", mod_name, "param", canonical_param
            else:
                forced = "bus" if tag == "aux" else tag
                raw = raw[m.end() :]
                rest = raw
        if owner is None:
            candidates: list[tuple[str, str]] = []
            if forced in (None, "track"):
                candidates.extend(("track", n) for n in self.tracks)
            if forced in (None, "bus"):
                candidates.extend(("bus", n) for n in self.buses)
            candidates.sort(key=lambda item: len(item[1]), reverse=True)
            for kind, nm in candidates:
                if raw == nm:
                    owner_kind, owner, rest = kind, nm, ""
                    break
                if raw.startswith((nm + ".", nm + ":")):
                    owner_kind, owner, rest = kind, nm, raw[len(nm) + 1 :]
                    break
            if owner is None and forced is None:
                m_pm = re.match(
                    r"^(post_master_fx|post_master)(\.|:|$)",
                    raw,
                    flags=re.IGNORECASE,
                )
                if m_pm:
                    owner_kind, owner = "post_master", "post_master"
                    rest = raw[m_pm.end() :]
                else:
                    m_m = re.match(r"^master(\.|:|$)", raw, flags=re.IGNORECASE)
                    if m_m:
                        owner_kind, owner = "master", "master"
                        rest = raw[m_m.end() :]
        if owner is None:
            first = re.split(r"[.:]", raw, maxsplit=1)[0].lower()
            param_tokens = {
                "fx",
                "midi_fx",
                "send",
                "sends",
                "send_pan",
                "gain_db",
                "gain",
                "trim_db",
                "trim",
                "fader_db",
                "fader",
                "volume",
                "volume_db",
                "level",
                "pan",
                "pan_l",
                "pan_left",
                "pan_r",
                "pan_right",
                "width",
                "stereo_width",
                "mute",
            }
            default_stage_names = (
                set(
                    self._stage_names(
                        default_owner_kind or "track",
                        default_owner,
                        post_master_fx=post_master_fx,
                    )
                )
                if default_owner is not None
                else set()
            )
            if default_owner is not None and (
                first in param_tokens or first in default_stage_names or "." not in raw
            ):
                owner_kind, owner, rest = default_owner_kind, default_owner, raw
            else:
                parts = re.split(r"[.:]", raw, maxsplit=1)
                owner = parts[0]
                rest = parts[1] if len(parts) > 1 else ""
                if forced is not None:
                    owner_kind = forced
                elif owner in self.tracks:
                    owner_kind = "track"
                elif owner in self.buses:
                    owner_kind = "bus"
                else:
                    raise ParameterValidationError(
                        f"Unknown target '{raw_target}': no Track or Bus named '{owner}'"
                    )
        assert owner_kind is not None and owner is not None
        if owner_kind == "track" and owner not in self.tracks:
            raise ParameterValidationError(
                f"Unknown Track '{owner}' in target '{raw_target}'"
            )
        if owner_kind == "bus" and owner not in self.buses:
            raise ParameterValidationError(
                f"Unknown Bus '{owner}' in target '{raw_target}'"
            )

        r = rest.strip()
        if owner_kind == "master":
            m_post = re.match(
                r"^(post_master_fx|post_master|post_fx|post)[.:]",
                r,
                flags=re.IGNORECASE,
            )
            if m_post:
                owner_kind, owner = "post_master", "post_master"
                r = r[m_post.end() :].strip()
        low = r.lower()
        if owner_kind == "master":
            if low == "" or low in self._PARAM_GAIN:
                return owner_kind, owner, "gain_db", None
            if low in self._PARAM_WIDTH:
                return owner_kind, owner, "width", None
            if (
                low in self._PARAM_FADER
                or low in self._PARAM_PAN
                or low.startswith(
                    (
                        "send:",
                        "send.",
                        "sends:",
                        "synth:",
                        "synth.",
                        "inst:",
                        "inst.",
                        "instrument:",
                        "instrument.",
                    )
                )
            ):
                raise ParameterValidationError(
                    f"Master target '{raw_target}' supports master gain_db, width, "
                    "master_fx, or post_master_fx stage parameters, e.g. 'master.gain_db', "
                    "'master.width', 'master.fx:0.gain_db', or 'post_master.fx:0.cutoff_hz'"
                )
        elif owner_kind == "post_master":
            if (
                low == ""
                or low in self._PARAM_GAIN
                or low in self._PARAM_TRIM
                or low in self._PARAM_FADER
                or low in self._PARAM_PAN
                or low in self._PARAM_WIDTH
                or low.startswith(
                    (
                        "send:",
                        "send.",
                        "sends:",
                        "synth:",
                        "synth.",
                        "inst:",
                        "inst.",
                        "instrument:",
                        "instrument.",
                    )
                )
            ):
                raise ParameterValidationError(
                    f"Post-master target '{raw_target}' requires a post_master_fx stage "
                    "parameter, e.g. 'post_master.fx:0.cutoff_hz'"
                )
        elif low == "" or low in self._PARAM_GAIN:
            return owner_kind, owner, "gain_db", None
        if low in self._PARAM_TRIM:
            return owner_kind, owner, "trim_db", None
        if low in self._PARAM_FADER:
            return owner_kind, owner, "fader_db", None
        if low in self._PARAM_PAN:
            return owner_kind, owner, "pan", None
        if low in self._PARAM_PAN_L:
            return owner_kind, owner, "pan_l", None
        if low in self._PARAM_PAN_R:
            return owner_kind, owner, "pan_r", None
        if low in self._PARAM_WIDTH:
            return owner_kind, owner, "width", None
        if low in self._PARAM_MUTE:
            return owner_kind, owner, "mute", None
        if low.startswith(("send_pan:", "send_pan.")):
            sep_pos = min(idx for idx, ch in enumerate(r) if ch in ".:")
            send_target = r[sep_pos + 1 :].strip()
            if not send_target:
                raise ParameterValidationError(
                    f"Send pan target '{raw_target}' is missing the destination bus name"
                )
            return owner_kind, owner, "send_pan", send_target
        if low.startswith(("send:", "send.", "sends:")):
            sep_pos = min(idx for idx, ch in enumerate(r) if ch in ".:")
            send_target = r[sep_pos + 1 :].strip()
            if not send_target:
                raise ParameterValidationError(
                    f"Send target '{raw_target}' is missing the destination bus name"
                )
            return owner_kind, owner, "send", send_target

        # Faust Synth hslider parameter target, e.g. "synth:cutoff" / "synth.cutoff".
        if low.startswith(
            ("synth:", "synth.", "inst:", "inst.", "instrument:", "instrument.")
        ):
            sep_pos = min(idx for idx, ch in enumerate(r) if ch in ".:")
            synth_param = r[sep_pos + 1 :].strip()
            if owner_kind != "track" or self.tracks[owner].instrument is None:
                raise ParameterValidationError(
                    f"Synth parameter target '{raw_target}' requires a Track with an instrument"
                )
            defaults = self._synth_parameter_defaults(
                self.tracks[owner], allow_compile=allow_faust_compile
            )
            if defaults:
                resolved = self._resolve_synth_parameter(
                    owner, synth_param, allow_compile=allow_faust_compile
                )
                if resolved is None:
                    raise ParameterValidationError(
                        f"Synth on track '{owner}' has no Faust hslider parameter '{synth_param}'. "
                        f"Available: {', '.join(sorted(defaults))}"
                    )
                return owner_kind, owner, "synth", resolved
            if not synth_param:
                raise ParameterValidationError(
                    f"Synth target '{raw_target}' is missing a parameter name"
                )
            return owner_kind, owner, "synth", synth_param

        # Track MidiFXChain stage parameter target, e.g. "midi_fx:0.rate" or "midi_fx:arpeggiator.rate".
        if low.startswith(("midi_fx:", "midi_fx.")):
            if owner_kind != "track" or self.tracks[owner].midi_fx is None:
                raise ParameterValidationError(
                    f"MIDI FX target '{raw_target}' requires a Track with a midi_fx chain"
                )
            mchain = self.tracks[owner].midi_fx
            assert mchain is not None
            tail = r[8:].strip()
            sep_idxs = [idx for idx, ch in enumerate(tail) if ch in ".:"]
            if not sep_idxs:
                raise ParameterValidationError(
                    f"MIDI FX target '{raw_target}' must include stage and parameter, e.g. 'midi_fx:0.rate'"
                )
            s_idx = sep_idxs[0]
            m_stage_spec = tail[:s_idx].strip()
            m_param = tail[s_idx + 1 :].strip()
            stages = list(mchain.stages)
            resolved_idx: int | None = None
            if m_stage_spec.lstrip("-").isdigit():
                ci = int(m_stage_spec)
                if -len(stages) <= ci < len(stages):
                    resolved_idx = ci if ci >= 0 else len(stages) + ci
            else:
                for i, st in enumerate(stages):
                    if st.name == m_stage_spec or st.method_name == m_stage_spec:
                        resolved_idx = i
                        break
            if resolved_idx is None:
                raise ParameterValidationError(
                    f"MIDI FX stage '{m_stage_spec}' not found on track '{owner}'"
                )
            stage = stages[resolved_idx]
            numeric_params = _midi_fx_numeric_params(stage)
            avail_hint = ", ".join(sorted(numeric_params)) or "(none)"
            if not m_param:
                raise ParameterValidationError(
                    f"MIDI FX target '{raw_target}' is missing a parameter name for stage "
                    f"'{stage.name}' on track '{owner}'. Available numeric parameters: {avail_hint}"
                )
            if m_param not in numeric_params:
                stage_params = getattr(stage, "params", None)
                if isinstance(stage_params, Mapping) and m_param in stage_params:
                    raise ParameterValidationError(
                        f"MIDI FX stage '{stage.name}' parameter '{m_param}' on track '{owner}' "
                        f"is not a finite numeric modulatable parameter. Available: {avail_hint}"
                    )
                raise ParameterValidationError(
                    f"MIDI FX stage '{stage.name}' on track '{owner}' has no numeric parameter "
                    f"'{m_param}'. Available: {avail_hint}"
                )
            return owner_kind, owner, "midi_fx", (resolved_idx, m_param)

        # FX stage parameter target.
        chain_names = set(
            self._stage_names(owner_kind, owner, post_master_fx=post_master_fx)
        )
        stage_spec: str | None = None
        param: str | None = None
        if low.startswith("fx"):
            tail = r[2:]
            if tail and tail[0] in ".:":
                tail = tail[1:]
            if not tail:
                raise ParameterValidationError(
                    f"FX target '{raw_target}' must include a parameter, e.g. 'fx:0.feedback'"
                )
            sep_idxs = [idx for idx, ch in enumerate(tail) if ch in ".:"]
            if sep_idxs:
                idx = sep_idxs[0]
                stage_spec = tail[:idx]
                param = tail[idx + 1 :]
            else:
                stage_spec = None
                param = tail
        else:
            sep_idxs = [idx for idx, ch in enumerate(r) if ch in ".:"]
            if sep_idxs:
                idx = sep_idxs[0]
                left = r[:idx]
                right = r[idx + 1 :]
                if left.lstrip("-").isdigit() or left in chain_names:
                    stage_spec, param = left, right
                else:
                    stage_spec, param = None, r
            else:
                stage_spec, param = None, r
        try:
            stage_idx, canon = self._resolve_fx_target(
                owner_kind,
                owner,
                stage_spec=stage_spec,
                param=param,
                post_master_fx=post_master_fx,
            )
        except ValueError as exc:
            # Unprefixed ``bass.cutoff`` may target a Faust Synth hslider when
            # the owner is an instrument track without a matching FX stage.
            if owner_kind == "track" and not low.startswith("fx"):
                resolved = self._resolve_synth_parameter(
                    owner, r, allow_compile=allow_faust_compile
                )
                if resolved is not None:
                    return owner_kind, owner, "synth", resolved
            raise ParameterValidationError(
                f"Unsupported target '{raw_target}' on {owner_kind} '{owner}': {exc}"
            ) from exc
        return owner_kind, owner, "fx", (stage_idx, canon)

    def _target_base(
        self,
        owner_kind: str,
        owner: str,
        category: str,
        extra: Any,
        *,
        post_master_fx: FXChain | None = None,
    ) -> float:
        if owner_kind == "mod":
            mod = self.modulators.get(owner)
            if mod is None:
                raise ParameterValidationError(f"Unknown modulator '{owner}'")
            return _modulator_base_param(mod, str(extra))
        if owner_kind == "vca":
            vca = self.vca_groups.get(owner)
            if vca is None:
                raise ParameterValidationError(f"Unknown VCA group '{owner}'")
            return float(vca.fader_db)
        if owner_kind == "master":
            if category == "gain_db":
                return float(self.master_gain_db)
            if category == "width":
                return float(self.master_width)
            if category != "fx" or self.master_fx is None:
                raise ParameterValidationError(
                    "Master target requires master gain_db/width or master_fx stage parameter"
                )
            stage_idx, param = extra
            return float(self.master_fx.get_stage(int(stage_idx)).get_param(str(param)))
        if owner_kind == "post_master":
            post_chain = (
                post_master_fx if post_master_fx is not None else self.post_master_fx
            )
            if category != "fx" or post_chain is None:
                raise ParameterValidationError(
                    "Post-master target requires post_master_fx and an FX stage parameter"
                )
            stage_idx, param = extra
            return float(post_chain.get_stage(int(stage_idx)).get_param(str(param)))
        obj = self.tracks.get(owner) if owner_kind == "track" else self.buses.get(owner)
        if obj is None:
            raise ParameterValidationError(f"Unknown {owner_kind} '{owner}'")
        if category == "mute":
            return 1.0 if bool(getattr(obj, "mute", False)) else 0.0
        if category in (
            "gain_db",
            "trim_db",
            "fader_db",
            "pan",
            "pan_l",
            "pan_r",
            "width",
        ):
            return float(getattr(obj, category))
        if category == "send":
            sends = _normalize_sends(obj.sends)
            route = sends.get(str(extra))
            if route is None:
                # case-insensitive fallback
                for key, candidate in sends.items():
                    if key.lower() == str(extra).lower():
                        route = candidate
                        break
            return float(route.gain_db) if route is not None else 0.0
        if category == "send_pan":
            sends = _normalize_sends(obj.sends)
            route = sends.get(str(extra))
            if route is None:
                for key, candidate in sends.items():
                    if key.lower() == str(extra).lower():
                        route = candidate
                        break
            return (
                float(route.pan)
                if (route is not None and route.pan is not None)
                else 0.0
            )
        if category == "fx":
            stage_idx, param = extra
            assert obj.fx is not None
            return float(obj.fx.get_stage(int(stage_idx)).get_param(str(param)))
        if category == "midi_fx":
            stage_idx, param = extra
            mchain = getattr(obj, "midi_fx", None)
            if mchain is None:
                raise ParameterValidationError(
                    f"Track '{owner}' has no midi_fx chain for parameter '{param}'"
                )
            st = mchain.stages[int(stage_idx)]
            val = st.get_param(str(param))
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ParameterValidationError(
                    f"MIDI FX stage '{st.name}' parameter '{param}' is not numeric (got {type(val).__name__})"
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ParameterValidationError(
                    f"MIDI FX stage '{st.name}' parameter '{param}' is not finite ({fval})"
                )
            return fval
        if category == "synth":
            param = str(extra)
            defaults = self._synth_parameter_defaults(obj)
            inst_params = getattr(getattr(obj, "instrument", None), "params", None)
            if isinstance(inst_params, Mapping) and param in inst_params:
                return float(inst_params[param])
            return float(defaults.get(param, 0.0))
        raise ParameterValidationError(f"Unknown target category '{category}'")

    @staticmethod
    def _legacy_clip_category(track_name: str, raw_target: str) -> str | None:
        """Classify legacy bare volume/pan AutomationClip targets for ``track_name``.

        Only track-local legacy targets are treated as sample-rate volume/pan
        lanes. Qualified targets (``bus:...``, ``fx:...``, ``send:...``, other
        owners, ``gain_db``/``width``) flow through the universal routing path.
        """
        target = str(raw_target).strip()
        low = target.lower()
        tname = str(track_name).lower()
        if low in ("volume", "gain", "volume_db"):
            return "volume"
        if low == "pan":
            return "pan"
        if low in (
            tname,
            f"{tname}.volume",
            f"{tname}.gain",
            f"{tname}.volume_db",
            f"{tname}.pan",
        ):
            return "volume" if low != f"{tname}.pan" else "pan"
        if low in (
            f"track:{tname}.volume",
            f"track:{tname}.gain",
            f"track:{tname}.volume_db",
        ):
            return "volume"
        if low == f"track:{tname}.pan":
            return "pan"
        if not low.startswith(
            (
                "track:",
                "bus:",
                "aux:",
                "master:",
                "post_master:",
                "post_master_fx:",
                "fx:",
                "send:",
                "sends:",
            )
        ):
            if low.endswith("_volume"):
                return "volume"
            if low.endswith("_pan"):
                return "pan"
        return None
