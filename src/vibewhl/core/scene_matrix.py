"""Standalone Session-View SceneMatrix & follow-action compiler (F8).

Compiles an Ableton/Bitwig-style matrix of ``Scene`` rows and per-track
``ClipSlot`` cells with deterministic follow-actions into a standard
``(Playlist, SectionsLane)`` pair without adding state to ``Session``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    PatternClip,
    Playlist,
    SectionsLane,
)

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


__all__ = [
    "ClipSlot",
    "FollowAction",
    "FollowActionKind",
    "Scene",
    "SceneMatrix",
]
