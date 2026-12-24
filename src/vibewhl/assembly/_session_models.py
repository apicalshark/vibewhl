"""Data models and send/stem helper functions for Session."""

import copy
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vibewhl.core.analysis import (
    AudioAnalysisReport,
    ReportDiff,
    StemDiagnostics,
    StemMaskingEntry,
)
from vibewhl.core.automation import (
    AutomationLane,
)
from vibewhl.core.buffer import (
    AudioBuffer,
    PanLaw,
    PanMode,
    validate_pan_law,
    validate_pan_mode,
)
from vibewhl.core.errors import (
    ParameterValidationError,
    validate_finite_float,
    validate_optional_finite_float,
)
from vibewhl.core.freeze import (
    FreezeMode,
    TrackFreezeState,
)
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.playlist import (
    Clip,
    KeyMode,
    OverlapMode,
    Playlist,
    _validate_key_mode,
    _validate_overlap_mode,
)
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    master_bus,
)
from vibewhl.instruments._tuning import TuningProtocol, validate_tuning

_DEFAULT_MASTER_BUS = master_bus


SendTap = Literal["pre_fx", "pre_fader", "post_fader"]
_VALID_SEND_TAPS: frozenset[str] = frozenset({"pre_fx", "pre_fader", "post_fader"})


@dataclass
class SendRoute:
    """A Send from a Track/Bus to another Bus/Aux with 3-point tap & mute options.

    - ``tap`` selects ``'pre_fx'`` (before insert FX), ``'pre_fader'`` (after
      insert FX, before fader/pan), or ``'post_fader'`` (after fader/pan).
    - ``pre_fader=True`` is kept fully backward-compatible as shorthand for
      ``tap='pre_fader'`` when ``tap`` is omitted.
    - ``mute=True`` mutes this send without removing its routing.
    - ``sidechain_only=True`` routes the signal only into the target's
      sidechain/trigger path (level-0) without adding audible signal to the
      target bus.
    """

    target: str = ""
    gain_db: float = 0.0
    pre_fader: bool = False
    tap: SendTap | None = None
    mute: bool = False
    sidechain_only: bool = False
    pan: float | None = None
    pan_mode: PanMode = "balance"
    pan_law: PanLaw | None = None
    pan_l: float | None = None
    pan_r: float | None = None

    def __post_init__(self) -> None:
        self.target = str(self.target)
        self.gain_db = validate_finite_float("SendRoute.gain_db", self.gain_db)
        self.mute = bool(self.mute)
        if self.tap is None:
            self.pre_fader = bool(self.pre_fader)
            self.tap = "pre_fader" if self.pre_fader else "post_fader"
        else:
            tap_norm = str(self.tap).strip().lower()
            if tap_norm not in _VALID_SEND_TAPS:
                raise ParameterValidationError(
                    f"SendRoute.tap must be one of {sorted(_VALID_SEND_TAPS)}, got {self.tap!r}"
                )
            self.tap = tap_norm  # type: ignore[assignment]
            self.pre_fader = tap_norm in ("pre_fx", "pre_fader")
        self.sidechain_only = bool(self.sidechain_only)
        self.pan_mode = validate_pan_mode(self.pan_mode)
        if self.pan_law is not None:
            self.pan_law = validate_pan_law(self.pan_law)
        self.pan = validate_optional_finite_float(
            "SendRoute.pan", self.pan, min_value=-1.0, max_value=1.0
        )
        self.pan_l = validate_optional_finite_float(
            "SendRoute.pan_l", self.pan_l, min_value=-1.0, max_value=1.0
        )
        self.pan_r = validate_optional_finite_float(
            "SendRoute.pan_r", self.pan_r, min_value=-1.0, max_value=1.0
        )


@dataclass
class ModulationRoute:
    """Route an LFO/EnvelopeFollower/ADSR/Step/Macro/AutomationLane to a parameter.

    ``target`` follows the universal target grammar, e.g. ``"bass.gain_db"``,
    ``"bus:drums.pan"``, ``"bass.send:hall"``, ``"bass.fx:0.feedback"`` or
    ``"bass.fx.delay.feedback"``.
    """

    target: str
    source: Any = None
    depth: float = 1.0
    base: float | None = None
    mode: Literal["add", "replace", "multiply"] | None = None
    enabled: bool = True
    min_value: float | None = None
    max_value: float | None = None
    trigger: Any = None
    sample_range: tuple[int, int] | None = None
    trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None


SendsSpec = Mapping[str, float | SendRoute] | Sequence[SendRoute] | None

_SAFE_STEM_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


def _safe_stem_filename_map(
    names: Sequence[str], fallback_prefix: str
) -> dict[str, str]:
    """Map stem/bus names to safe, collision-free ``.wav`` filenames."""
    if not _SAFE_STEM_NAME_RE.fullmatch(fallback_prefix):
        raise ValueError(f"Invalid stem fallback_prefix: {fallback_prefix!r}")
    unique_names = list(dict.fromkeys(names))
    prefix_lower = fallback_prefix.lower()
    lower_counts: dict[str, int] = {}
    for name in unique_names:
        lk = name.lower()
        lower_counts[lk] = lower_counts.get(lk, 0) + 1

    mapping: dict[str, str] = {}
    for name in unique_names:
        lk = name.lower()
        if (
            _SAFE_STEM_NAME_RE.fullmatch(name)
            and not lk.startswith(prefix_lower)
            and lower_counts[lk] == 1
        ):
            mapping[name] = f"{name}.wav"
        else:
            mapping[name] = f"{fallback_prefix}{name.encode('utf-8').hex()}.wav"
    return mapping


def _resolve_contained_stem_path(base_dir: Path, filename: str) -> Path:
    """Resolve ``base_dir / filename`` and verify it stays strictly inside ``base_dir``."""
    base_resolved = base_dir.resolve()
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise ValueError(
            f"Stem output path {target!r} escapes staging directory {base_resolved!r}"
        )
    return target


def _normalize_sends(sends: SendsSpec) -> dict[str, SendRoute]:
    """Normalize dict/sequence send specifications into ordered SendRoutes."""
    out: dict[str, SendRoute] = {}
    if sends is None:
        return out
    if isinstance(sends, Mapping):
        for key, value in sends.items():
            key_s = str(key)
            if isinstance(value, SendRoute):
                out[value.target or key_s] = SendRoute(
                    target=value.target or key_s,
                    gain_db=value.gain_db,
                    pre_fader=value.pre_fader,
                    tap=value.tap,
                    mute=value.mute,
                    sidechain_only=value.sidechain_only,
                    pan=value.pan,
                    pan_mode=value.pan_mode,
                    pan_law=value.pan_law,
                    pan_l=value.pan_l,
                    pan_r=value.pan_r,
                )
            elif isinstance(value, (int, float, np.floating)):
                out[key_s] = SendRoute(target=key_s, gain_db=float(value))
            elif isinstance(value, (tuple, list)) and len(value) >= 1:
                # Convenience tuple form: (gain_db, pre_fader[, sidechain_only[, pan]])
                gain = float(value[0])
                pre = bool(value[1]) if len(value) > 1 else False
                sc = bool(value[2]) if len(value) > 2 else False
                send_pan = (
                    float(value[3]) if len(value) > 3 and value[3] is not None else None
                )
                out[key_s] = SendRoute(
                    target=key_s,
                    gain_db=gain,
                    pre_fader=pre,
                    sidechain_only=sc,
                    pan=send_pan,
                )
            elif isinstance(value, Mapping):
                raw_pan = value.get("pan")
                raw_pan_l = value.get("pan_l")
                raw_pan_r = value.get("pan_r")
                route = SendRoute(
                    target=str(value.get("target", key_s) or key_s),
                    gain_db=float(value.get("gain_db", value.get("gain", 0.0))),
                    pre_fader=bool(value.get("pre_fader", value.get("pre", False))),
                    tap=value.get("tap"),
                    mute=bool(value.get("mute", False)),
                    sidechain_only=bool(
                        value.get("sidechain_only", value.get("sidechain", False))
                    ),
                    pan=None if raw_pan is None else float(raw_pan),
                    pan_mode=value.get("pan_mode", "balance"),
                    pan_law=value.get("pan_law"),
                    pan_l=None if raw_pan_l is None else float(raw_pan_l),
                    pan_r=None if raw_pan_r is None else float(raw_pan_r),
                )
                out[route.target] = route
            else:
                raise TypeError(
                    f"Invalid send spec for '{key}': {type(value).__name__}"
                )
        return out
    for item in sends:
        if not isinstance(item, SendRoute):
            raise TypeError(
                f"sends sequence must contain SendRoute, got {type(item).__name__}"
            )
        route = SendRoute(
            target=item.target,
            gain_db=item.gain_db,
            pre_fader=item.pre_fader,
            tap=item.tap,
            mute=item.mute,
            sidechain_only=item.sidechain_only,
            pan=item.pan,
            pan_mode=item.pan_mode,
            pan_law=item.pan_law,
            pan_l=item.pan_l,
            pan_r=item.pan_r,
        )
        out[route.target] = route
    return out


def _snapshot_sends(sends: SendsSpec) -> Any:
    """Store sends in a user-friendly form: floats stay floats, routes stay SendRoute."""
    if sends is None:
        return {}
    if isinstance(sends, Mapping):
        return copy.deepcopy(dict(sends))
    return copy.deepcopy(list(sends))


def _remove_send_target(sends: Any, bus_name: str) -> Any:
    """Return `sends` with any route targeting `bus_name` removed."""
    if sends is None:
        return {}
    if isinstance(sends, Mapping):
        out: dict[str, Any] = {}
        for key, val in sends.items():
            target = (
                (val.target or str(key))
                if isinstance(val, SendRoute)
                else (
                    str(val.get("target", key) or key)
                    if isinstance(val, Mapping)
                    else str(key)
                )
            )
            if target == bus_name or str(key) == bus_name:
                continue
            out[str(key)] = val
        return out
    if isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
        return [
            item
            for item in sends
            if not (isinstance(item, SendRoute) and item.target == bus_name)
        ]
    return sends


def _rename_send_target(sends: Any, old_name: str, new_name: str) -> Any:
    """Return `sends` with any route targeting `old_name` rewritten to `new_name`."""
    if sends is None:
        return {}
    if isinstance(sends, Mapping):
        out: dict[str, Any] = {}
        for key, val in sends.items():
            key_s = str(key)
            if isinstance(val, SendRoute):
                target = val.target or key_s
                if target == old_name or key_s == old_name:
                    val.target = new_name
                    out[new_name] = val
                else:
                    out[key_s] = val
            elif isinstance(val, Mapping):
                target = str(val.get("target", key_s) or key_s)
                if target == old_name or key_s == old_name:
                    updated = dict(val)
                    if "target" in updated:
                        updated["target"] = new_name
                    out[new_name] = updated
                else:
                    out[key_s] = val
            else:
                out[new_name if key_s == old_name else key_s] = val
        return out
    if isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
        out_list: list[Any] = []
        for item in sends:
            if isinstance(item, SendRoute) and item.target == old_name:
                item.target = new_name
            out_list.append(item)
        return out_list
    return sends


@dataclass
class Track:
    """An isolated musical lane within a Session with a full studio channel strip.

    Source may be a pre-rendered `audio` buffer (v1/v2 backward compatible),
    an `instrument` rendered from PatternClips in `clips`, an audio-clip
    lane in `clips`, or any combination (summed). Always emits one Stem.
    """

    name: str
    audio: AudioBuffer | None = None
    trim_db: float = 0.0
    pan: float = 0.0
    pan_mode: PanMode = "balance"
    pan_law: PanLaw | None = None
    pan_l: float = -1.0
    pan_r: float = 1.0
    width: float = 1.0
    phase_invert: bool = False
    offset_samples: int = 0
    delay_ms: float = 0.0
    fx: FXChain | None = None
    bus: str = "master"
    sends: dict[str, float | SendRoute] | list[SendRoute] = field(default_factory=dict)
    volume_automation: AutomationLane | None = None
    pan_automation: AutomationLane | None = None
    mute: bool = False
    solo: bool = False
    width_automation: AutomationLane | None = None
    mute_automation: AutomationLane | None = None
    modulations: list[ModulationRoute] = field(default_factory=list)
    instrument: Any | None = None
    clips: list[Clip] = field(default_factory=list)
    follow_chords: bool = False
    follow_key: bool = False
    key_mode: KeyMode = "snap"
    fader_db: float = 0.0
    midi_fx: MidiFXChain | None = None
    tuning: TuningProtocol | Callable[[int], float] | None = None
    overlap_mode: OverlapMode = "crossfade"
    gain_db: InitVar[float | None] = None
    _playlist: Playlist | None = field(
        default=None, init=False, repr=False, compare=False
    )
    freeze_state: TrackFreezeState | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def is_frozen(self) -> bool:
        """True when the track has an attached frozen audio buffer."""
        return self.freeze_state is not None

    @property
    def freeze_mode(self) -> FreezeMode | None:
        """Freeze tap mode ('source_only' or 'pre_fader'), or None if unfrozen."""
        return self.freeze_state.mode if self.freeze_state is not None else None

    @property
    def freeze_include_fx(self) -> bool:
        """Whether insert FX/trim/phase were baked into the frozen audio."""
        return bool(
            self.freeze_state is not None and self.freeze_state.mode == "pre_fader"
        )

    @property
    def freeze_hash(self) -> str | None:
        """Deterministic SHA-256 content hash of the current freeze, or ``None``."""
        return self.freeze_state.fingerprint if self.freeze_state is not None else None

    @property
    def frozen_audio(self) -> AudioBuffer | None:
        """Cached frozen AudioBuffer, or None if unfrozen."""
        return self.freeze_state.audio if self.freeze_state is not None else None

    @property
    def frozen_samples(self) -> int | None:
        """Sample length of the frozen buffer, or None if unfrozen."""
        return self.freeze_state.num_samples if self.freeze_state is not None else None

    @property
    def freeze_cache_path(self) -> Path | None:
        """Optional on-disk WAV cache path for the frozen stem."""
        return self.freeze_state.cache_path if self.freeze_state is not None else None

    def __post_init__(self, gain_db: float | None) -> None:
        if self.fx is not None:
            from vibewhl.fx.effect_rack import normalize_fx_chain

            self.fx = normalize_fx_chain(self.fx)
        validate_tuning(self.tuning)
        self.overlap_mode = _validate_overlap_mode(self.overlap_mode)
        self.key_mode = _validate_key_mode(self.key_mode)
        self.pan_mode = validate_pan_mode(self.pan_mode)
        if self.pan_law is not None:
            self.pan_law = validate_pan_law(self.pan_law)
        self.trim_db = validate_finite_float("Track.trim_db", self.trim_db)
        self.fader_db = validate_finite_float("Track.fader_db", self.fader_db)
        self.width = validate_finite_float("Track.width", self.width, min_value=0.0)
        self.delay_ms = validate_finite_float("Track.delay_ms", self.delay_ms)
        for attr in ("pan", "pan_l", "pan_r"):
            val = validate_finite_float(
                f"Track.{attr}",
                getattr(self, attr),
                min_value=-1.0,
                max_value=1.0,
            )
            setattr(self, attr, val)
        if gain_db is not None:
            warnings.warn(
                "Track 'gain_db' is deprecated and applies pre-FX (input trim). "
                "Use 'trim_db' for pre-FX input trim or 'fader_db' for post-FX level.",
                DeprecationWarning,
                stacklevel=3,
            )
            gain_val = validate_finite_float("Track.gain_db", gain_db)
            if (
                abs(float(self.trim_db)) > 1e-12
                and abs(float(self.trim_db) - gain_val) > 1e-12
            ):
                raise ValueError(
                    "Track() received both 'trim_db' and deprecated 'gain_db' with different values."
                )
            self.trim_db = gain_val

    def clone(self) -> "Track":
        """Return an independent deep copy of this Track."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> "Track":
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        d = object.__getattribute__(self, "__dict__")
        src_playlist = d.get("_playlist")
        cloned_playlist = (
            memo.get(id(src_playlist)) if src_playlist is not None else None
        )
        object.__setattr__(cloned, "_playlist", cloned_playlist)
        for key, value in d.items():
            if key == "_playlist":
                continue
            if key == "clips":
                if cloned_playlist is not None:
                    object.__setattr__(cloned, "clips", [])
                else:
                    # Detach from original playlist when cloning a track standalone.
                    src_clips = list(self.clips)
                    object.__setattr__(cloned, "clips", copy.deepcopy(src_clips, memo))
                continue
            object.__setattr__(cloned, key, copy.deepcopy(value, memo))
        return cloned

    def __getattribute__(self, name: str) -> Any:
        if name == "clips":
            d = object.__getattribute__(self, "__dict__")
            pl = d.get("_playlist")
            if pl is not None:
                return pl.clips_by_track.setdefault(d["name"], [])
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "clips":
            pl = self.__dict__.get("_playlist")
            if pl is not None:
                pl.clips_by_track[self.__dict__["name"]] = sorted(
                    value, key=lambda c: float(c.start_beat)
                )
                return
        object.__setattr__(self, name, value)


def _track_get_gain_db(self: Track) -> float:
    return self.trim_db


def _track_set_gain_db(self: Track, value: float) -> None:
    warnings.warn(
        "Track.gain_db is deprecated and applies pre-FX (input trim). "
        "Use 'trim_db' for pre-FX input trim or 'fader_db' for post-FX level.",
        DeprecationWarning,
        stacklevel=2,
    )
    self.trim_db = validate_finite_float("Track.gain_db", value)


Track.gain_db = property(_track_get_gain_db, _track_set_gain_db)  # type: ignore[attr-defined]


@dataclass
class VCAGroup:
    """Voltage-Controlled Amplifier (VCA) fader group linking member Track/Bus faders.

    VCA gain is applied additively in dB at each member's fader stage (before
    post-fader sends and after pre-fader taps), so riding a VCA fader scales
    dry member stems and post-fader aux sends equally without shifting wet/dry
    balance.
    """

    name: str
    members: list[str] = field(default_factory=list)
    fader_db: float = 0.0
    mute: bool = False
    solo: bool = False
    volume_automation: AutomationLane | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("VCAGroup name cannot be empty")
        self.members = list(dict.fromkeys(str(m) for m in self.members))
        self.fader_db = validate_finite_float("VCAGroup.fader_db", self.fader_db)
        self.mute = bool(self.mute)
        self.solo = bool(self.solo)


@dataclass
class Bus:
    """A shared audio path that sums Tracks (submix) or Aux sends for collective processing."""

    name: str
    fx: FXChain | None = None
    trim_db: float = 0.0
    fader_db: float = 0.0
    pan: float = 0.0
    pan_mode: PanMode = "balance"
    pan_law: PanLaw | None = None
    pan_l: float = -1.0
    pan_r: float = 1.0
    width: float = 1.0
    sends: dict[str, float | SendRoute] | list[SendRoute] = field(default_factory=dict)
    volume_automation: AutomationLane | None = None
    is_aux: bool = False
    mute: bool = False
    pan_automation: AutomationLane | None = None
    width_automation: AutomationLane | None = None
    mute_automation: AutomationLane | None = None
    output_bus: str | None = None
    modulations: list[ModulationRoute] = field(default_factory=list)
    phase_invert: bool = False
    delay_ms: float = 0.0
    solo: bool = False
    gain_db: InitVar[float | None] = None

    def __post_init__(self, gain_db: float | None) -> None:
        if self.fx is not None:
            from vibewhl.fx.effect_rack import normalize_fx_chain

            self.fx = normalize_fx_chain(self.fx)
        self.pan_mode = validate_pan_mode(self.pan_mode)
        if self.pan_law is not None:
            self.pan_law = validate_pan_law(self.pan_law)
        self.trim_db = validate_finite_float("Bus.trim_db", self.trim_db)
        self.fader_db = validate_finite_float("Bus.fader_db", self.fader_db)
        self.width = validate_finite_float("Bus.width", self.width, min_value=0.0)
        self.delay_ms = validate_finite_float("Bus.delay_ms", self.delay_ms)
        for attr in ("pan", "pan_l", "pan_r"):
            val = validate_finite_float(
                f"Bus.{attr}",
                getattr(self, attr),
                min_value=-1.0,
                max_value=1.0,
            )
            setattr(self, attr, val)
        if gain_db is not None:
            warnings.warn(
                "Bus 'gain_db' is deprecated and applies post-FX (output fader). "
                "Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                DeprecationWarning,
                stacklevel=3,
            )
            gain_val = validate_finite_float("Bus.gain_db", gain_db)
            if (
                abs(float(self.fader_db)) > 1e-12
                and abs(float(self.fader_db) - gain_val) > 1e-12
            ):
                raise ValueError(
                    "Bus() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            self.fader_db = gain_val

    def clone(self) -> "Bus":
        """Return an independent deep copy of this Bus."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> "Bus":
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        for key, value in self.__dict__.items():
            object.__setattr__(cloned, key, copy.deepcopy(value, memo))
        return cloned


def _bus_get_gain_db(self: Bus) -> float:
    return self.fader_db


def _bus_set_gain_db(self: Bus, value: float) -> None:
    warnings.warn(
        "Bus.gain_db is deprecated and applies post-FX (output fader). "
        "Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
        DeprecationWarning,
        stacklevel=2,
    )
    self.fader_db = validate_finite_float("Bus.gain_db", value)


Bus.gain_db = property(_bus_get_gain_db, _bus_set_gain_db)  # type: ignore[attr-defined]


@dataclass
class SidechainRoute:
    """A Sidechain Route where `trigger` (Track or Bus) modulates `target` (Track or Bus)."""

    target: str
    trigger: str
    threshold_db: float = -24.0
    ratio: float = 6.0
    attack_ms: float = 5.0
    release_ms: float = 120.0
    mode: Literal["fullband", "multiband", "dynamic_eq"] = "fullband"
    trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None
    low_hz: float | None = None
    high_hz: float | None = None
    max_depth_db: float = 9.0
    key_hp_hz: float | None = None
    key_lp_hz: float | None = None
    freq_hz: float = 3200.0
    q: float = 1.4
    max_cut_db: float = 5.0

    def __post_init__(self) -> None:
        if self.mode not in ("fullband", "multiband", "dynamic_eq"):
            raise ParameterValidationError(
                f"Unknown SidechainRoute mode '{self.mode}'. "
                "Valid: fullband, multiband, dynamic_eq",
                parameter="SidechainRoute.mode",
                value=self.mode,
                valid_range="fullband, multiband, dynamic_eq",
            )
        if self.trigger_tap is not None and self.trigger_tap not in (
            "pre_fx",
            "post_fx",
            "bus",
        ):
            raise ParameterValidationError(
                f"Unknown SidechainRoute trigger_tap '{self.trigger_tap}'. "
                "Valid: pre_fx, post_fx, bus",
                parameter="SidechainRoute.trigger_tap",
                value=self.trigger_tap,
                valid_range="pre_fx, post_fx, bus",
            )
        self.threshold_db = validate_finite_float(
            "SidechainRoute.threshold_db", self.threshold_db
        )
        self.ratio = validate_finite_float(
            "SidechainRoute.ratio", self.ratio, strictly_positive=True
        )
        self.attack_ms = validate_finite_float(
            "SidechainRoute.attack_ms", self.attack_ms, strictly_positive=True
        )
        self.release_ms = validate_finite_float(
            "SidechainRoute.release_ms", self.release_ms, strictly_positive=True
        )
        self.max_depth_db = validate_finite_float(
            "SidechainRoute.max_depth_db", self.max_depth_db, min_value=0.0
        )
        self.freq_hz = validate_finite_float(
            "SidechainRoute.freq_hz", self.freq_hz, strictly_positive=True
        )
        self.q = validate_finite_float(
            "SidechainRoute.q", self.q, strictly_positive=True
        )
        self.max_cut_db = validate_finite_float(
            "SidechainRoute.max_cut_db", self.max_cut_db, min_value=0.0
        )
        self.low_hz = validate_optional_finite_float(
            "SidechainRoute.low_hz", self.low_hz, strictly_positive=True
        )
        self.high_hz = validate_optional_finite_float(
            "SidechainRoute.high_hz", self.high_hz, strictly_positive=True
        )
        self.key_hp_hz = validate_optional_finite_float(
            "SidechainRoute.key_hp_hz", self.key_hp_hz, strictly_positive=True
        )
        self.key_lp_hz = validate_optional_finite_float(
            "SidechainRoute.key_lp_hz", self.key_lp_hz, strictly_positive=True
        )


@dataclass(frozen=True)
class MixVariant:
    """Declarative mix variant rendered alongside the main Session mix."""

    name: str
    include_tracks: tuple[str, ...] | Sequence[str] | None = None
    exclude_tracks: tuple[str, ...] | Sequence[str] | None = None
    mute_buses: tuple[str, ...] | Sequence[str] | None = None
    delivery_preset: str | Any | None = None
    target_lufs: float | None = None
    ceiling_dbtp: float | None = None
    master_look: str | Any | None = None
    master_chain: Any | None = None
    post_master_fx: Any | None = None
    bypass_mastering: bool | None = None
    filename_template: str | None = None


@dataclass(frozen=True)
class RenderProgressEvent:
    """Ordered stage progress event emitted by ``Session.render`` / ``render_preview``."""

    stage: str
    message: str = ""
    completed: int = 0
    total: int = 0
    fraction: float | None = None
    item: str | None = None


@dataclass
class RenderBundle:
    """Audio output emitted by Session.render()."""

    mix: AudioBuffer
    stems: dict[str, AudioBuffer]
    mix_path: Path
    stems_dir: Path
    bus_stems: dict[str, AudioBuffer] = field(default_factory=dict)
    bus_stems_dir: Path | None = None
    report: AudioAnalysisReport | None = None
    report_path: Path | None = None
    mix_m4a_path: Path | None = None
    report_diff: ReportDiff | None = None
    report_diff_path: Path | None = None
    exports: dict[str, Path] = field(default_factory=dict)
    stem_exports: dict[str, dict[str, Path]] = field(default_factory=dict)
    stem_reports: dict[str, StemDiagnostics] = field(default_factory=dict)
    masking_matrix: list[StemMaskingEntry] = field(default_factory=list)
    stem_diagnostics_path: Path | None = None
    variants: dict[str, "RenderBundle"] = field(default_factory=dict)
    sections: dict[str, "RenderBundle"] = field(default_factory=dict)


@dataclass
class PreviewResult:
    """Audio output emitted by Session.render_preview()."""

    audio: AudioBuffer
    out_path: Path | None = None
    start_beat: float = 0.0
    end_beat: float = 0.0
    preroll_beats: float = 0.0
    tracks: list[str] = field(default_factory=list)
    mastered: bool = False

    @property
    def mix(self) -> AudioBuffer:
        """Alias for ``audio`` for parity with :class:`RenderBundle`."""
        return self.audio
