"""Standalone Session-View SceneMatrix & follow-action compiler (F8).

Compiles an Ableton/Bitwig-style matrix of ``Scene`` rows and per-track
``ClipSlot`` cells with deterministic follow-actions into a standard
``(Playlist, SectionsLane)`` pair without adding state to ``Session``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    PatternClip,
    Playlist,
    SectionsLane,
)
from vibewhl.core.validation import ValidationReport
from vibewhl.theory.events import NoteEvent
from vibewhl.theory.meter import MeterChange, MeterMap

FollowActionKind = Literal[
    "none",
    "stop",
    "play_again",
    "next",
    "previous",
    "first",
    "last",
    "any",
    "other",
]

_VALID_ACTIONS: frozenset[str] = frozenset(
    {"none", "stop", "play_again", "next", "previous", "first", "last", "any", "other"}
)


@dataclass
class FollowAction:
    """Deterministic clip/scene follow-action with optional weighted secondary branch."""

    action: str = "next"
    after_bars: float = 4.0
    chance: float = 1.0
    alt_action: str = "play_again"

    def __post_init__(self) -> None:
        if float(self.after_bars) <= 0.0:
            raise ParameterValidationError(
                f"FollowAction.after_bars must be > 0, got {self.after_bars}"
            )
        if not (0.0 <= float(self.chance) <= 1.0):
            raise ParameterValidationError(
                f"FollowAction.chance must be in [0, 1], got {self.chance}"
            )
        for act in (self.action, self.alt_action):
            if act not in _VALID_ACTIONS and not str(act).startswith("scene:"):
                raise ParameterValidationError(
                    f"Unknown FollowAction {act!r}. Valid: {sorted(_VALID_ACTIONS)} or 'scene:<index>'"
                )


@dataclass
class ClipSlot:
    """One cell in a ``SceneMatrix`` holding a ``Pattern``, ``PatternClip``, or ``AudioClip``."""

    clip: Pattern | PatternClip | AudioClip | None = None
    length_bars: float | None = None
    follow_action: FollowAction | None = None
    mute: bool = False

    def __post_init__(self) -> None:
        if self.length_bars is not None:
            lb = validate_finite_float("ClipSlot.length_bars", self.length_bars)
            if lb <= 0.0:
                raise ParameterValidationError(
                    f"ClipSlot.length_bars must be > 0, got {self.length_bars}",
                    parameter="length_bars",
                    value=self.length_bars,
                )
            self.length_bars = lb
        self.mute = bool(self.mute)


@dataclass
class Scene:
    """One horizontal row of ``ClipSlot`` cells triggered simultaneously."""

    name: str
    slots: dict[str, ClipSlot] = field(default_factory=dict)
    length_bars: float = 4.0
    tempo: float | None = None
    meter: tuple[int, int] | None = None
    follow_action: FollowAction | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip() or "Scene"
        if float(self.length_bars) <= 0.0:
            raise ParameterValidationError(
                f"Scene.length_bars must be > 0, got {self.length_bars}"
            )


@dataclass
class CompiledSceneMatrix:
    """Full arrangement compilation result from :meth:`SceneMatrix.compile_arrangement`."""

    playlist: Playlist
    sections: SectionsLane
    tempo_points: list[tuple[float, float]] = field(default_factory=list)
    meter_changes: list[tuple[int, tuple[int, int]]] = field(default_factory=list)
    total_bars: float = 0.0
    total_beats: float = 0.0
    scene_sequence: list[str] = field(default_factory=list)

    def to_meter_map(self) -> MeterMap | None:
        """Convert ``meter_changes`` into a :class:`MeterMap`, or ``None`` if empty."""
        if not self.meter_changes:
            return None
        dedup: dict[int, tuple[int, int]] = {}
        for bar_idx, (num, den) in self.meter_changes:
            dedup[max(0, int(bar_idx))] = (int(num), int(den))
        if 0 not in dedup:
            first_bar = min(dedup)
            dedup[0] = dedup[first_bar]
        changes = tuple(
            MeterChange(bar=bar, numerator=num, denominator=den)
            for bar, (num, den) in sorted(dedup.items())
        )
        return MeterMap(changes=changes)


def _add_slot_clip_to_playlist(
    playlist: Playlist,
    track_name: str,
    slot: ClipSlot,
    start_beat: float,
    max_length_beats: float,
    bpb: float,
) -> None:
    if slot.mute or slot.clip is None or max_length_beats <= 1e-9:
        return
    clip_len_beats = (
        float(slot.length_bars) * bpb
        if slot.length_bars is not None
        else max_length_beats
    )
    clip_len_beats = min(clip_len_beats, max_length_beats)
    if clip_len_beats <= 1e-9:
        return
    if isinstance(slot.clip, Pattern):
        pclip = PatternClip(
            pattern=copy.deepcopy(slot.clip),
            start_beat=start_beat,
            length_beats=clip_len_beats,
        )
        playlist.add_clip(track_name, pclip)
    elif isinstance(slot.clip, PatternClip):
        pclip = copy.deepcopy(slot.clip)
        pclip.start_beat = start_beat
        pclip.length_beats = clip_len_beats
        playlist.add_clip(track_name, pclip)
    elif isinstance(slot.clip, AudioClip):
        aclip = copy.deepcopy(slot.clip)
        aclip.start_beat = start_beat
        aclip.length_beats = clip_len_beats
        playlist.add_clip(track_name, aclip)


def _resolve_next_index(
    action: str, current_idx: int, total_scenes: int, rng: np.random.Generator
) -> int | None:
    if total_scenes <= 0 or action == "stop":
        return None
    if action in ("none", "play_again"):
        return current_idx
    if action == "next":
        return (current_idx + 1) % total_scenes
    if action == "previous":
        return (current_idx - 1) % total_scenes
    if action == "first":
        return 0
    if action == "last":
        return total_scenes - 1
    if action == "any":
        return int(rng.integers(0, total_scenes))
    if action == "other":
        if total_scenes == 1:
            return 0
        choices = [i for i in range(total_scenes) if i != current_idx]
        return int(choices[int(rng.integers(0, len(choices)))])
    if str(action).startswith("scene:"):
        target_i = int(str(action).split(":", 1)[1].strip())
        if 0 <= target_i < total_scenes:
            return target_i
        raise ParameterValidationError(
            f"FollowAction target {action!r} out of range for {total_scenes} scene(s)"
        )
    return current_idx


class SceneMatrix:
    """Standalone Session-View launcher compiling scenes and follow-actions to ``(Playlist, SectionsLane)``."""

    def __init__(
        self,
        scenes: Sequence[Scene] = (),
        *,
        beats_per_bar: float = 4.0,
    ) -> None:
        self.scenes: list[Scene] = list(scenes)
        self.beats_per_bar: float = float(beats_per_bar)
        if self.beats_per_bar <= 0.0:
            raise ParameterValidationError(
                f"SceneMatrix.beats_per_bar must be > 0, got {beats_per_bar}"
            )

    def add_scene(
        self,
        name: str,
        slots: Mapping[str, ClipSlot | Pattern | PatternClip | AudioClip | None]
        | None = None,
        *,
        length_bars: float = 4.0,
        tempo: float | None = None,
        meter: tuple[int, int] | None = None,
        follow_action: FollowAction | None = None,
    ) -> Scene:
        """Append a new ``Scene`` row to the matrix."""
        norm_slots: dict[str, ClipSlot] = {}
        for t_name, item in (slots or {}).items():
            if isinstance(item, ClipSlot):
                norm_slots[str(t_name)] = item
            else:
                norm_slots[str(t_name)] = ClipSlot(clip=item)
        scene = Scene(
            name=name,
            slots=norm_slots,
            length_bars=length_bars,
            tempo=tempo,
            meter=meter,
            follow_action=follow_action,
        )
        self.scenes.append(scene)
        return scene

    def compile(
        self,
        *,
        bars: float = 16.0,
        start_scene: int = 0,
        seed: int = 0,
    ) -> tuple[Playlist, SectionsLane]:
        """Compile scenes and follow-actions deterministically into ``(Playlist, SectionsLane)``."""
        total_bars = float(bars)
        if total_bars <= 0.0:
            raise ParameterValidationError(
                f"SceneMatrix.compile bars must be > 0, got {bars}"
            )
        playlist = Playlist()
        sections = SectionsLane()
        if not self.scenes:
            playlist.sections = sections
            return playlist, sections

        rng = np.random.default_rng(int(seed))
        cur_idx: int | None = max(0, min(len(self.scenes) - 1, int(start_scene)))
        cur_bar = 0.0
        bpb = self.beats_per_bar

        while cur_bar < total_bars - 1e-9 and cur_idx is not None:
            scene = self.scenes[cur_idx]
            step_bars = min(float(scene.length_bars), total_bars - cur_bar)
            start_beat = cur_bar * bpb
            length_beats = step_bars * bpb

            sec_name = scene.name
            if sec_name in sections:
                suffix = 2
                while f"{scene.name}_{suffix}" in sections:
                    suffix += 1
                sec_name = f"{scene.name}_{suffix}"
            sections.add_section(
                name=sec_name,
                start_beat=start_beat,
                length_beats=length_beats,
            )

            for track_name, slot in scene.slots.items():
                if slot.mute or slot.clip is None:
                    continue
                clip_len_beats = (
                    float(slot.length_bars) * bpb
                    if slot.length_bars is not None
                    else length_beats
                )
                clip_len_beats = min(clip_len_beats, length_beats)
                if isinstance(slot.clip, Pattern):
                    pclip = PatternClip(
                        pattern=copy.deepcopy(slot.clip),
                        start_beat=start_beat,
                        length_beats=clip_len_beats,
                    )
                    playlist.add_clip(track_name, pclip)
                elif isinstance(slot.clip, PatternClip):
                    pclip = copy.deepcopy(slot.clip)
                    pclip.start_beat = start_beat
                    pclip.length_beats = clip_len_beats
                    playlist.add_clip(track_name, pclip)
                elif isinstance(slot.clip, AudioClip):
                    aclip = copy.deepcopy(slot.clip)
                    aclip.start_beat = start_beat
                    aclip.length_beats = clip_len_beats
                    playlist.add_clip(track_name, aclip)

            cur_bar += step_bars
            fa = scene.follow_action
            if fa is None:
                cur_idx = (cur_idx + 1) % len(self.scenes)
            else:
                chosen = (
                    fa.action
                    if float(rng.random()) <= float(fa.chance)
                    else fa.alt_action
                )
                cur_idx = _resolve_next_index(chosen, cur_idx, len(self.scenes), rng)

        playlist.sections = sections
        return playlist, sections

    def compile_arrangement(
        self,
        *,
        bars: float = 16.0,
        start_scene: int = 0,
        seed: int = 0,
        default_bpm: float | None = None,
        default_meter: tuple[int, int] | None = None,
    ) -> CompiledSceneMatrix:
        """Compile scenes, per-scene tempo/meter, and clip/scene follow-actions into a :class:`CompiledSceneMatrix`."""
        total_bars = float(bars)
        if total_bars <= 0.0:
            raise ParameterValidationError(
                f"SceneMatrix.compile_arrangement bars must be > 0, got {bars}"
            )
        playlist = Playlist()
        sections = SectionsLane()
        if not self.scenes:
            playlist.sections = sections
            return CompiledSceneMatrix(playlist=playlist, sections=sections)

        rng = np.random.default_rng(int(seed))
        cur_idx: int | None = max(0, min(len(self.scenes) - 1, int(start_scene)))
        cur_bar = 0.0
        cur_beat = 0.0
        active_bpb = float(self.beats_per_bar)
        active_meter: tuple[int, int] | None = default_meter
        if active_meter is not None:
            num_d, den_d = int(active_meter[0]), int(active_meter[1])
            active_bpb = float(num_d) * (4.0 / float(den_d))

        tempo_points: list[tuple[float, float]] = []
        meter_changes: list[tuple[int, tuple[int, int]]] = []
        scene_sequence: list[str] = []

        while cur_bar < total_bars - 1e-9 and cur_idx is not None:
            scene = self.scenes[cur_idx]
            scene_fa = scene.follow_action
            raw_step_bars = (
                float(scene_fa.after_bars)
                if scene_fa is not None
                else float(scene.length_bars)
            )
            step_bars = min(raw_step_bars, total_bars - cur_bar)
            if step_bars <= 1e-9:
                break

            if scene.meter is not None:
                m_num, m_den = int(scene.meter[0]), int(scene.meter[1])
                if m_num < 1 or m_den not in (1, 2, 4, 8, 16, 32):
                    raise ParameterValidationError(
                        f"Invalid Scene.meter {scene.meter!r} on scene '{scene.name}'"
                    )
                if not meter_changes and cur_bar > 1e-9 and active_meter is not None:
                    meter_changes.append((0, active_meter))
                active_meter = (m_num, m_den)
                active_bpb = float(m_num) * (4.0 / float(m_den))
                bar_int = round(cur_bar)
                if not meter_changes or meter_changes[-1][1] != active_meter:
                    meter_changes.append((bar_int, active_meter))

            if scene.tempo is not None:
                bpm_val = float(scene.tempo)
                if bpm_val <= 0.0:
                    raise ParameterValidationError(
                        f"Scene.tempo must be > 0 on scene '{scene.name}', got {scene.tempo}"
                    )
                if (
                    not tempo_points
                    and cur_beat > 1e-9
                    and default_bpm is not None
                    and float(default_bpm) > 0.0
                ):
                    tempo_points.append((0.0, float(default_bpm)))
                if not tempo_points or abs(tempo_points[-1][1] - bpm_val) > 1e-9:
                    tempo_points.append((cur_beat, bpm_val))

            start_beat = cur_beat
            length_beats = step_bars * active_bpb

            sec_name = scene.name
            if sec_name in sections:
                suffix = 2
                while f"{scene.name}_{suffix}" in sections:
                    suffix += 1
                sec_name = f"{scene.name}_{suffix}"
            sections.add_section(
                name=sec_name,
                start_beat=start_beat,
                length_beats=length_beats,
            )
            scene_sequence.append(scene.name)

            for track_name, initial_slot in scene.slots.items():
                slot_bar_offset = 0.0
                active_slot_scene_idx: int | None = cur_idx
                cur_slot: ClipSlot | None = initial_slot

                while (
                    slot_bar_offset < step_bars - 1e-9
                    and cur_slot is not None
                    and active_slot_scene_idx is not None
                ):
                    rem_bars = step_bars - slot_bar_offset
                    slot_fa = cur_slot.follow_action
                    if slot_fa is None:
                        _add_slot_clip_to_playlist(
                            playlist,
                            track_name,
                            cur_slot,
                            start_beat + slot_bar_offset * active_bpb,
                            rem_bars * active_bpb,
                            active_bpb,
                        )
                        break

                    sub_bars = min(float(slot_fa.after_bars), rem_bars)
                    _add_slot_clip_to_playlist(
                        playlist,
                        track_name,
                        cur_slot,
                        start_beat + slot_bar_offset * active_bpb,
                        sub_bars * active_bpb,
                        active_bpb,
                    )
                    slot_bar_offset += sub_bars
                    if slot_bar_offset >= step_bars - 1e-9:
                        break
                    chosen_slot_act = (
                        slot_fa.action
                        if float(rng.random()) <= float(slot_fa.chance)
                        else slot_fa.alt_action
                    )
                    next_slot_idx = _resolve_next_index(
                        chosen_slot_act,
                        active_slot_scene_idx,
                        len(self.scenes),
                        rng,
                    )
                    if next_slot_idx is None:
                        break
                    active_slot_scene_idx = next_slot_idx
                    cur_slot = self.scenes[next_slot_idx].slots.get(track_name)

            cur_bar += step_bars
            cur_beat += length_beats
            if scene_fa is None:
                cur_idx = (cur_idx + 1) % len(self.scenes)
            else:
                chosen = (
                    scene_fa.action
                    if float(rng.random()) <= float(scene_fa.chance)
                    else scene_fa.alt_action
                )
                cur_idx = _resolve_next_index(chosen, cur_idx, len(self.scenes), rng)

        playlist.sections = sections
        return CompiledSceneMatrix(
            playlist=playlist,
            sections=sections,
            tempo_points=tempo_points,
            meter_changes=meter_changes,
            total_bars=cur_bar,
            total_beats=cur_beat,
            scene_sequence=scene_sequence,
        )

    def inspect(self) -> dict[str, Any]:
        """Return a read-only JSON-safe summary of this SceneMatrix."""
        track_names = sorted({t for sc in self.scenes for t in sc.slots})
        return {
            "beats_per_bar": float(self.beats_per_bar),
            "scene_count": len(self.scenes),
            "tracks": track_names,
            "scenes": [
                {
                    "name": sc.name,
                    "length_bars": float(sc.length_bars),
                    "tempo": float(sc.tempo) if sc.tempo is not None else None,
                    "meter": list(sc.meter) if sc.meter is not None else None,
                    "follow_action": (
                        {
                            "action": sc.follow_action.action,
                            "after_bars": float(sc.follow_action.after_bars),
                            "chance": float(sc.follow_action.chance),
                            "alt_action": sc.follow_action.alt_action,
                        }
                        if sc.follow_action is not None
                        else None
                    ),
                    "slots": {
                        tname: {
                            "clip_type": (
                                type(slot.clip).__name__
                                if slot.clip is not None
                                else None
                            ),
                            "length_bars": (
                                float(slot.length_bars)
                                if slot.length_bars is not None
                                else None
                            ),
                            "mute": bool(slot.mute),
                            "follow_action": (
                                {
                                    "action": slot.follow_action.action,
                                    "after_bars": float(slot.follow_action.after_bars),
                                    "chance": float(slot.follow_action.chance),
                                    "alt_action": slot.follow_action.alt_action,
                                }
                                if slot.follow_action is not None
                                else None
                            ),
                        }
                        for tname, slot in sc.slots.items()
                    },
                }
                for sc in self.scenes
            ],
        }

    def validate(self, *, location: str = "scene_matrix") -> ValidationReport:
        """Preflight-validate SceneMatrix structure, meters, tempos, and follow-action targets."""
        report = ValidationReport()
        if (
            not math.isfinite(float(self.beats_per_bar))
            or float(self.beats_per_bar) <= 0.0
        ):
            report.add_error(
                code="invalid_beats_per_bar",
                location=f"{location}.beats_per_bar",
                message=f"SceneMatrix.beats_per_bar must be > 0, got {self.beats_per_bar}.",
                hint="Set beats_per_bar to a positive finite number (e.g. 4.0).",
            )
        total = len(self.scenes)

        def _check_fa(fa: FollowAction | None, loc: str) -> None:
            if fa is None:
                return
            for act in (fa.action, fa.alt_action):
                if str(act).startswith("scene:"):
                    raw_idx = str(act).split(":", 1)[1].strip()
                    try:
                        idx_val = int(raw_idx)
                    except ValueError:
                        report.add_error(
                            code="invalid_follow_action_target",
                            location=loc,
                            message=f"FollowAction target {act!r} is not a valid integer scene index.",
                            hint="Use 'scene:<int>' where 0 <= index < len(scenes).",
                        )
                        continue
                    if not (0 <= idx_val < total):
                        report.add_error(
                            code="follow_action_target_out_of_range",
                            location=loc,
                            message=f"FollowAction target {act!r} out of range for {total} scene(s).",
                            hint=f"Choose a scene index in 0..{max(0, total - 1)}.",
                        )

        for idx, sc in enumerate(self.scenes):
            sloc = f"{location}.scenes[{idx}]"
            if not math.isfinite(float(sc.length_bars)) or float(sc.length_bars) <= 0.0:
                report.add_error(
                    code="invalid_scene_length",
                    location=f"{sloc}.length_bars",
                    message=f"Scene '{sc.name}' length_bars must be > 0, got {sc.length_bars}.",
                    hint="Set Scene.length_bars to a positive finite number.",
                )
            if sc.tempo is not None and (
                not math.isfinite(float(sc.tempo)) or float(sc.tempo) <= 0.0
            ):
                report.add_error(
                    code="invalid_scene_tempo",
                    location=f"{sloc}.tempo",
                    message=f"Scene '{sc.name}' tempo must be > 0, got {sc.tempo}.",
                    hint="Set Scene.tempo to a positive BPM or None.",
                )
            if sc.meter is not None and (
                len(sc.meter) != 2
                or int(sc.meter[0]) < 1
                or int(sc.meter[1]) not in (1, 2, 4, 8, 16, 32)
            ):
                report.add_error(
                    code="invalid_scene_meter",
                    location=f"{sloc}.meter",
                    message=f"Scene '{sc.name}' meter must be (numerator >= 1, power-of-2 denominator), got {sc.meter!r}.",
                    hint="Use a valid time signature tuple like (4, 4) or (3, 4).",
                )
            _check_fa(sc.follow_action, f"{sloc}.follow_action")
            for tname, slot in sc.slots.items():
                slot_loc = f"{sloc}.slots[{tname!r}]"
                if slot.length_bars is not None and (
                    not math.isfinite(float(slot.length_bars))
                    or float(slot.length_bars) <= 0.0
                ):
                    report.add_error(
                        code="invalid_slot_length",
                        location=f"{slot_loc}.length_bars",
                        message=f"ClipSlot '{tname}' length_bars must be > 0, got {slot.length_bars}.",
                        hint="Set ClipSlot.length_bars > 0 or None.",
                    )
                _check_fa(slot.follow_action, f"{slot_loc}.follow_action")
        return report

    def to_dict(self) -> dict[str, Any]:
        """Serialize this SceneMatrix (including Pattern notes and follow-actions) to a JSON-safe dict."""

        def _ser_fa(fa: FollowAction | None) -> dict[str, Any] | None:
            if fa is None:
                return None
            return {
                "action": fa.action,
                "after_bars": float(fa.after_bars),
                "chance": float(fa.chance),
                "alt_action": fa.alt_action,
            }

        def _ser_slot(slot: ClipSlot) -> dict[str, Any]:
            clip_data: dict[str, Any] | None = None
            if isinstance(slot.clip, Pattern):
                clip_data = {
                    "type": "Pattern",
                    "length_beats": slot.clip.length_beats,
                    "notes": [n.model_dump() for n in slot.clip.notes],
                }
            elif isinstance(slot.clip, PatternClip):
                clip_data = {
                    "type": "PatternClip",
                    "start_beat": float(slot.clip.start_beat),
                    "length_beats": slot.clip.length_beats,
                    "notes": [n.model_dump() for n in slot.clip.pattern.notes],
                }
            return {
                "clip": clip_data,
                "length_bars": (
                    float(slot.length_bars) if slot.length_bars is not None else None
                ),
                "follow_action": _ser_fa(slot.follow_action),
                "mute": bool(slot.mute),
            }

        return {
            "beats_per_bar": float(self.beats_per_bar),
            "scenes": [
                {
                    "name": sc.name,
                    "length_bars": float(sc.length_bars),
                    "tempo": float(sc.tempo) if sc.tempo is not None else None,
                    "meter": list(sc.meter) if sc.meter is not None else None,
                    "follow_action": _ser_fa(sc.follow_action),
                    "slots": {
                        tname: _ser_slot(slot) for tname, slot in sc.slots.items()
                    },
                }
                for sc in self.scenes
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SceneMatrix:
        """Reconstruct a :class:`SceneMatrix` from :meth:`to_dict` output."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"SceneMatrix.from_dict expects a mapping, got {type(data).__name__}."
            )

        def _deser_fa(raw: Any) -> FollowAction | None:
            if raw is None:
                return None
            if not isinstance(raw, Mapping):
                raise TypeValidationError("FollowAction entry must be a mapping.")
            return FollowAction(
                action=str(raw.get("action", "next")),
                after_bars=float(raw.get("after_bars", 4.0)),
                chance=float(raw.get("chance", 1.0)),
                alt_action=str(raw.get("alt_action", "play_again")),
            )

        matrix = cls(beats_per_bar=float(data.get("beats_per_bar", 4.0)))
        raw_scenes = data.get("scenes", [])
        if not isinstance(raw_scenes, list):
            raise TypeValidationError("SceneMatrix.scenes must be a list.")
        for sc_raw in raw_scenes:
            if not isinstance(sc_raw, Mapping):
                raise TypeValidationError("Scene entry must be a mapping.")
            raw_meter = sc_raw.get("meter")
            meter: tuple[int, int] | None = None
            if raw_meter is not None:
                if not isinstance(raw_meter, (list, tuple)) or len(raw_meter) != 2:
                    raise ParameterValidationError(
                        f"Scene meter must be a 2-element sequence, got {raw_meter!r}."
                    )
                meter = (int(raw_meter[0]), int(raw_meter[1]))
            raw_slots = sc_raw.get("slots", {})
            if not isinstance(raw_slots, Mapping):
                raise TypeValidationError("Scene.slots must be a mapping.")
            slots: dict[str, ClipSlot] = {}
            for tname, slot_raw in raw_slots.items():
                if not isinstance(slot_raw, Mapping):
                    raise TypeValidationError("ClipSlot entry must be a mapping.")
                clip_obj: Pattern | PatternClip | AudioClip | None = None
                clip_raw = slot_raw.get("clip")
                if isinstance(clip_raw, Mapping):
                    ctype = clip_raw.get("type")
                    notes = [
                        NoteEvent.model_validate(n) for n in clip_raw.get("notes", [])
                    ]
                    if ctype == "Pattern":
                        clip_obj = Pattern(
                            notes=notes,
                            length_beats=clip_raw.get("length_beats"),
                        )
                    elif ctype == "PatternClip":
                        clip_obj = PatternClip(
                            pattern=Pattern(
                                notes=notes,
                                length_beats=clip_raw.get("length_beats"),
                            ),
                            start_beat=float(clip_raw.get("start_beat", 0.0)),
                            length_beats=clip_raw.get("length_beats"),
                        )
                slots[str(tname)] = ClipSlot(
                    clip=clip_obj,
                    length_bars=slot_raw.get("length_bars"),
                    follow_action=_deser_fa(slot_raw.get("follow_action")),
                    mute=bool(slot_raw.get("mute", False)),
                )
            matrix.add_scene(
                name=str(sc_raw.get("name", "Scene")),
                slots=slots,
                length_bars=float(sc_raw.get("length_bars", 4.0)),
                tempo=(
                    float(sc_raw["tempo"]) if sc_raw.get("tempo") is not None else None
                ),
                meter=meter,
                follow_action=_deser_fa(sc_raw.get("follow_action")),
            )
        return matrix


__all__ = [
    "ClipSlot",
    "CompiledSceneMatrix",
    "FollowAction",
    "FollowActionKind",
    "Scene",
    "SceneMatrix",
]
