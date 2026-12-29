"""Core articulation mapping pipeline (keyswitches, CC switches, velocity/duration rules).

Lives in Layer 1 (``vibewhl.core``) with zero upward dependencies on ``fx``,
``instruments``, or ``assembly`` (ADR 0010).
"""

from __future__ import annotations

import plistlib
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vibewhl.core._archive_security import parse_xml_bytes_safe
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.timeline import CCEvent, NoteEvent
from vibewhl.theory.harmony import note_to_midi

__all__ = [
    "ArticulationMap",
    "ArticulationRule",
]

_SFZ_HEADER_RE = re.compile(
    r"<(control|global|group|region|master|curve)>", re.IGNORECASE
)
_SFZ_OPCODE_RE = re.compile(r"([a-zA-Z0-9_$]+)\s*=")


def _parse_sfz_note_value(raw: str) -> int | None:
    s = raw.strip()
    if not s:
        return None
    if s.lstrip("+-").isdigit():
        val = int(s)
        return val if 0 <= val <= 127 else None
    try:
        val = int(note_to_midi(s))
        return val if 0 <= val <= 127 else None
    except (ValueError, KeyError):
        return None


def _strip_sfz_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def _parse_opcodes_block(block: str) -> dict[str, str]:
    matches = list(_SFZ_OPCODE_RE.finditer(block))
    out: dict[str, str] = {}
    for i, m in enumerate(matches):
        key = m.group(1).lower()
        val_start = m.end()
        val_end = matches[i + 1].start() if i + 1 < len(matches) else len(block)
        out[key] = block[val_start:val_end].strip()
    return out


@dataclass(frozen=True)
class ArticulationRule:
    """Realization rule for a named articulation (keyswitch, CC, velocity/duration/transpose)."""

    name: str
    keyswitch: int | None = None
    keyswitch_velocity: int = 100
    keyswitch_lead_beats: float = 0.01
    keyswitch_duration_beats: float = 0.05
    cc: dict[int, int] = field(default_factory=dict)
    program: int | None = None
    channel: int | None = None
    velocity_scale: float = 1.0
    velocity_offset: int = 0
    duration_scale: float = 1.0
    transpose: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ParameterValidationError(
                "ArticulationRule.name must be a non-empty string",
                parameter="name",
                value=self.name,
                hint="Provide a non-empty articulation name such as 'staccato' or 'legato'.",
            )
        if self.keyswitch is not None:
            if isinstance(self.keyswitch, bool) or not isinstance(self.keyswitch, int):
                raise TypeValidationError(
                    f"ArticulationRule.keyswitch must be an int or None, got {type(self.keyswitch).__name__}",
                    parameter="keyswitch",
                    expected_type="int | None",
                    actual_type=type(self.keyswitch).__name__,
                )
            if not (0 <= self.keyswitch <= 127):
                raise ParameterValidationError(
                    f"ArticulationRule.keyswitch must be in 0..127, got {self.keyswitch}",
                    parameter="keyswitch",
                    value=self.keyswitch,
                    valid_range="0..127",
                )
        if isinstance(self.keyswitch_velocity, bool) or not isinstance(
            self.keyswitch_velocity, int
        ):
            raise TypeValidationError(
                f"ArticulationRule.keyswitch_velocity must be an int, got {type(self.keyswitch_velocity).__name__}",
                parameter="keyswitch_velocity",
                expected_type="int",
                actual_type=type(self.keyswitch_velocity).__name__,
            )
        if not (1 <= self.keyswitch_velocity <= 127):
            raise ParameterValidationError(
                f"ArticulationRule.keyswitch_velocity must be in 1..127, got {self.keyswitch_velocity}",
                parameter="keyswitch_velocity",
                value=self.keyswitch_velocity,
                valid_range="1..127",
            )
        lead = validate_finite_float(
            "keyswitch_lead_beats", self.keyswitch_lead_beats, min_value=0.0
        )
        dur = validate_finite_float(
            "keyswitch_duration_beats",
            self.keyswitch_duration_beats,
            strictly_positive=True,
        )
        object.__setattr__(self, "keyswitch_lead_beats", lead)
        object.__setattr__(self, "keyswitch_duration_beats", dur)
        if not isinstance(self.cc, Mapping):
            raise TypeValidationError(
                f"ArticulationRule.cc must be a mapping of int -> int, got {type(self.cc).__name__}",
                parameter="cc",
                expected_type="Mapping[int, int]",
                actual_type=type(self.cc).__name__,
            )
        for cc_num, cc_val in self.cc.items():
            if (
                isinstance(cc_num, bool)
                or not isinstance(cc_num, int)
                or isinstance(cc_val, bool)
                or not isinstance(cc_val, int)
            ):
                raise TypeValidationError(
                    f"ArticulationRule.cc entries must be int -> int, got ({cc_num!r}: {cc_val!r})",
                    parameter="cc",
                    expected_type="int",
                    actual_type=f"({type(cc_num).__name__}, {type(cc_val).__name__})",
                )
            if not (0 <= cc_num <= 127) or not (0 <= cc_val <= 127):
                raise ParameterValidationError(
                    f"ArticulationRule.cc entries must be in 0..127, got ({cc_num}: {cc_val})",
                    parameter="cc",
                    value=(cc_num, cc_val),
                    valid_range="0..127",
                )
        if self.program is not None:
            if isinstance(self.program, bool) or not isinstance(self.program, int):
                raise TypeValidationError(
                    f"ArticulationRule.program must be an int or None, got {type(self.program).__name__}",
                    parameter="program",
                    expected_type="int | None",
                    actual_type=type(self.program).__name__,
                )
            if not (0 <= self.program <= 127):
                raise ParameterValidationError(
                    f"ArticulationRule.program must be in 0..127, got {self.program}",
                    parameter="program",
                    value=self.program,
                    valid_range="0..127",
                    hint="Use a MIDI General MIDI program number between 0 and 127.",
                )
        if self.channel is not None:
            if isinstance(self.channel, bool) or not isinstance(self.channel, int):
                raise TypeValidationError(
                    f"ArticulationRule.channel must be an int or None, got {type(self.channel).__name__}",
                    parameter="channel",
                    expected_type="int | None",
                    actual_type=type(self.channel).__name__,
                )
            if not (0 <= self.channel <= 15):
                raise ParameterValidationError(
                    f"ArticulationRule.channel must be in 0..15, got {self.channel}",
                    parameter="channel",
                    value=self.channel,
                    valid_range="0..15",
                )
        vel_scale = validate_finite_float(
            "velocity_scale", self.velocity_scale, strictly_positive=True
        )
        dur_scale = validate_finite_float(
            "duration_scale", self.duration_scale, strictly_positive=True
        )
        object.__setattr__(self, "velocity_scale", vel_scale)
        object.__setattr__(self, "duration_scale", dur_scale)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this rule to a deterministic JSON-safe dictionary."""
        return {
            "name": str(self.name),
            "keyswitch": None if self.keyswitch is None else int(self.keyswitch),
            "keyswitch_velocity": int(self.keyswitch_velocity),
            "keyswitch_lead_beats": float(self.keyswitch_lead_beats),
            "keyswitch_duration_beats": float(self.keyswitch_duration_beats),
            "cc": {str(int(k)): int(v) for k, v in sorted(self.cc.items())},
            "program": None if self.program is None else int(self.program),
            "channel": None if self.channel is None else int(self.channel),
            "velocity_scale": float(self.velocity_scale),
            "velocity_offset": int(self.velocity_offset),
            "duration_scale": float(self.duration_scale),
            "transpose": int(self.transpose),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArticulationRule:
        """Reconstruct and validate an :class:`ArticulationRule` from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"ArticulationRule.from_dict expects a mapping, got {type(data).__name__}."
            )
        raw_cc = data.get("cc", {})
        if not isinstance(raw_cc, Mapping):
            raise TypeValidationError("ArticulationRule 'cc' must be a mapping.")
        cc_map: dict[int, int] = {}
        for k, v in raw_cc.items():
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeValidationError(
                    f"ArticulationRule.cc[{k!r}] must be an integer."
                )
            try:
                cc_num = int(k)
            except (TypeError, ValueError) as exc:
                raise ParameterValidationError(
                    f"ArticulationRule.cc key must be an integer, got {k!r}",
                    parameter="cc",
                    value=k,
                ) from exc
            cc_map[cc_num] = v

        def _opt_int(field_name: str) -> int | None:
            val = data.get(field_name)
            if val is None:
                return None
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeValidationError(
                    f"ArticulationRule.{field_name} must be an integer or None."
                )
            return val

        return cls(
            name=str(data.get("name", "")),
            keyswitch=_opt_int("keyswitch"),
            keyswitch_velocity=int(data.get("keyswitch_velocity", 100)),
            keyswitch_lead_beats=float(data.get("keyswitch_lead_beats", 0.01)),
            keyswitch_duration_beats=float(data.get("keyswitch_duration_beats", 0.05)),
            cc=cc_map,
            program=_opt_int("program"),
            channel=_opt_int("channel"),
            velocity_scale=float(data.get("velocity_scale", 1.0)),
            velocity_offset=int(data.get("velocity_offset", 0)),
            duration_scale=float(data.get("duration_scale", 1.0)),
            transpose=int(data.get("transpose", 0)),
        )


@dataclass
class ArticulationMap:
    """Maps articulation names on :class:`NoteEvent` to keyswitches, CC switches, and expressive transforms."""

    name: str = "default"
    rules: dict[str, ArticulationRule] = field(default_factory=dict)
    default_articulation: str | None = None

    def __post_init__(self) -> None:
        normalized: dict[str, ArticulationRule] = {}
        for k, rule in self.rules.items():
            normalized[str(k).strip().lower()] = rule
        self.rules = normalized
        if self.default_articulation is not None:
            self.default_articulation = (
                self.default_articulation.strip().lower() or None
            )

    def add_rule(self, rule: ArticulationRule) -> ArticulationMap:
        """Register ``rule`` under its normalized lowercase name and return ``self``."""
        self.rules[rule.name.strip().lower()] = rule
        return self

    def get_rule(self, name: str | None) -> ArticulationRule | None:
        """Look up an :class:`ArticulationRule` by case-insensitive name."""
        if not name:
            return None
        return self.rules.get(name.strip().lower())

    def realize_events(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] = (),
        *,
        clear_articulation: bool = False,
    ) -> tuple[list[NoteEvent], list[CCEvent]]:
        """Apply articulation rules to ``notes`` and ``cc_events``, emitting keyswitches and CC switches."""
        ordered_notes = sorted(
            notes, key=lambda n: (float(n.start_beat), int(n.pitch), int(n.channel))
        )
        out_notes: list[NoteEvent] = []
        out_cc: list[CCEvent] = [c.model_copy(deep=True) for c in cc_events]

        active_keyswitch: dict[int, int | None] = {}
        active_cc: dict[tuple[int, int], int] = {}

        for note in ordered_notes:
            art_name = note.articulation or self.default_articulation
            rule = self.get_rule(art_name)
            if rule is None:
                out_notes.append(note.model_copy(deep=True))
                continue

            eff_channel = (
                int(rule.channel) if rule.channel is not None else int(note.channel)
            )
            switch_beat = max(
                0.0, float(note.start_beat) - float(rule.keyswitch_lead_beats)
            )

            if rule.keyswitch is not None:
                ks_note = int(rule.keyswitch)
                if active_keyswitch.get(eff_channel) != ks_note:
                    out_notes.append(
                        NoteEvent(
                            pitch=ks_note,
                            start_beat=switch_beat,
                            duration_beats=float(rule.keyswitch_duration_beats),
                            velocity=int(rule.keyswitch_velocity),
                            channel=eff_channel,
                        )
                    )
                    active_keyswitch[eff_channel] = ks_note

            for cc_num, cc_val in sorted(rule.cc.items()):
                key = (eff_channel, int(cc_num))
                if active_cc.get(key) != int(cc_val):
                    out_cc.append(
                        CCEvent(
                            controller=int(cc_num),
                            value=int(cc_val),
                            beat=switch_beat,
                            channel=eff_channel,
                        )
                    )
                    active_cc[key] = int(cc_val)

            new_pitch = max(0, min(127, int(note.pitch) + int(rule.transpose)))
            new_vel = max(
                1,
                min(
                    127,
                    round(float(note.velocity) * float(rule.velocity_scale))
                    + int(rule.velocity_offset),
                ),
            )
            new_dur = max(1e-3, float(note.duration_beats) * float(rule.duration_scale))
            update: dict[str, object] = {
                "pitch": new_pitch,
                "velocity": new_vel,
                "duration_beats": new_dur,
                "channel": eff_channel,
            }
            if clear_articulation:
                update["articulation"] = None
            out_notes.append(note.model_copy(deep=True, update=update))

        out_notes.sort(
            key=lambda n: (float(n.start_beat), int(n.pitch), int(n.channel))
        )
        out_cc.sort(key=lambda c: (float(c.beat), int(c.controller), int(c.channel)))
        return out_notes, out_cc

    @classmethod
    def from_sfz(
        cls,
        sfz_path: str | Path,
        *,
        name: str | None = None,
    ) -> ArticulationMap:
        """Build an :class:`ArticulationMap` from keyswitch opcodes in an SFZ file (pure Layer 1 parser)."""
        path = Path(sfz_path)
        if not path.is_file():
            raise AssetNotFoundError(
                f"SFZ file not found for ArticulationMap.from_sfz: '{path}'",
                path=str(path),
                location="ArticulationMap.from_sfz",
            )
        text = _strip_sfz_comments(path.read_text(encoding="utf-8", errors="replace"))
        headers = list(_SFZ_HEADER_RE.finditer(text))

        global_ops: dict[str, str] = {}
        group_ops: dict[str, str] = {}
        sw_default: int | None = None
        ks_labels: dict[int, str] = {}
        discovered_ks: list[int] = []

        for idx, h_match in enumerate(headers):
            kind = h_match.group(1).lower()
            start = h_match.end()
            end = headers[idx + 1].start() if idx + 1 < len(headers) else len(text)
            ops = _parse_opcodes_block(text[start:end])

            if kind == "global":
                global_ops = dict(ops)
                group_ops = {}
            elif kind == "group":
                group_ops = dict(ops)
            elif kind == "region":
                merged: dict[str, str] = {**global_ops, **group_ops, **ops}
                if "sw_default" in merged:
                    parsed_def = _parse_sfz_note_value(merged["sw_default"])
                    if parsed_def is not None:
                        sw_default = parsed_def
                if "sw_last" in merged:
                    ks = _parse_sfz_note_value(merged["sw_last"])
                    if ks is not None:
                        if ks not in discovered_ks:
                            discovered_ks.append(ks)
                        label = (
                            merged.get("sw_label")
                            or merged.get("group_label")
                            or merged.get("region_label")
                        )
                        if label and ks not in ks_labels:
                            ks_labels[ks] = label.strip().lower()
            elif kind in ("control", "master") and "sw_default" in ops:
                parsed_def = _parse_sfz_note_value(ops["sw_default"])
                if parsed_def is not None:
                    sw_default = parsed_def

        rules: dict[str, ArticulationRule] = {}
        default_art: str | None = None
        for ks in discovered_ks:
            art_name = ks_labels.get(ks, f"ks_{ks}")
            base_name = art_name
            suffix = 2
            while art_name in rules:
                art_name = f"{base_name}_{suffix}"
                suffix += 1
            rules[art_name] = ArticulationRule(name=art_name, keyswitch=ks)
            if sw_default is not None and ks == sw_default:
                default_art = art_name

        return cls(
            name=name or path.stem or "sfz",
            rules=rules,
            default_articulation=default_art,
        )

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, ArticulationRule | Mapping[str, object]],
        *,
        name: str = "default",
        default_articulation: str | None = None,
    ) -> ArticulationMap:
        """Construct an :class:`ArticulationMap` from a dict of rule names to rules or kwargs dicts."""
        rules: dict[str, ArticulationRule] = {}
        for k, v in mapping.items():
            if isinstance(v, ArticulationRule):
                rules[str(k).strip().lower()] = v
            else:
                kw = dict(v)
                kw.setdefault("name", str(k))
                rules[str(k).strip().lower()] = ArticulationRule(**kw)  # type: ignore[arg-type]
        return cls(name=name, rules=rules, default_articulation=default_articulation)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this articulation map to a deterministic JSON-safe dictionary."""
        return {
            "name": str(self.name),
            "default_articulation": self.default_articulation,
            "rules": {k: rule.to_dict() for k, rule in sorted(self.rules.items())},
        }

    def inspect(self) -> dict[str, Any]:
        """Return a read-only JSON-safe summary of this ArticulationMap."""
        return {
            "name": str(self.name),
            "default_articulation": self.default_articulation,
            "rule_count": len(self.rules),
            "rules": {k: rule.to_dict() for k, rule in sorted(self.rules.items())},
        }

    def validate(self, *, location: str = "articulation_map") -> Any:
        """Preflight-validate rules and default articulation reference."""
        from vibewhl.core.validation import ValidationReport

        report = ValidationReport()
        if not str(self.name).strip():
            report.add_error(
                code="invalid_articulation_map_name",
                location=f"{location}.name",
                message="ArticulationMap.name must be a non-empty string.",
                hint="Provide a non-empty name for ArticulationMap.",
            )
        if (
            self.default_articulation is not None
            and self.default_articulation not in self.rules
        ):
            report.add_error(
                code="unknown_default_articulation",
                location=f"{location}.default_articulation",
                message=(
                    f"ArticulationMap default_articulation {self.default_articulation!r} "
                    f"is not in rules ({sorted(self.rules)})."
                ),
                hint="Register a matching ArticulationRule or set default_articulation=None.",
            )
        for key, rule in sorted(self.rules.items()):
            if not isinstance(rule, ArticulationRule):
                report.add_error(
                    code="invalid_articulation_rule",
                    location=f"{location}.rules[{key!r}]",
                    message=(
                        f"ArticulationMap rule {key!r} must be an ArticulationRule, "
                        f"got {type(rule).__name__}."
                    ),
                    hint="Use ArticulationRule instances in ArticulationMap.rules.",
                )
        return report

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArticulationMap:
        """Reconstruct and validate an :class:`ArticulationMap` from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"ArticulationMap.from_dict expects a mapping, got {type(data).__name__}."
            )
        name = data.get("name", "default")
        if not isinstance(name, str):
            raise TypeValidationError("ArticulationMap.name must be a string.")
        default_art = data.get("default_articulation")
        if default_art is not None and not isinstance(default_art, str):
            raise TypeValidationError(
                "ArticulationMap.default_articulation must be a string or None."
            )
        raw_rules = data.get("rules", {})
        if not isinstance(raw_rules, Mapping):
            raise TypeValidationError("ArticulationMap.rules must be a mapping.")
        rules: dict[str, ArticulationRule] = {}
        for k, raw_rule in raw_rules.items():
            if isinstance(raw_rule, ArticulationRule):
                rules[str(k).strip().lower()] = raw_rule
            elif isinstance(raw_rule, Mapping):
                rule_dict = dict(raw_rule)
                rule_dict.setdefault("name", str(k))
                rules[str(k).strip().lower()] = ArticulationRule.from_dict(rule_dict)
            else:
                raise TypeValidationError(
                    f"ArticulationMap.rules[{k!r}] must be a mapping."
                )
        return cls(name=name, rules=rules, default_articulation=default_art)

    # ------------------------------------------------------------------
    # Cubase .expressionmap XML & Logic Pro .plist I/O
    # ------------------------------------------------------------------

    @classmethod
    def from_expressionmap(
        cls,
        path_or_xml: str | Path | bytes,
        *,
        max_bytes: int = 8 * 1024 * 1024,
    ) -> ArticulationMap:
        """Load an :class:`ArticulationMap` from a Cubase ``.expressionmap`` XML file or payload."""
        if isinstance(path_or_xml, bytes):
            raw_bytes = path_or_xml
            ctx = "expressionmap"
        elif isinstance(path_or_xml, str) and path_or_xml.lstrip().startswith("<"):
            raw_bytes = path_or_xml.encode("utf-8")
            ctx = "expressionmap"
        else:
            p = Path(path_or_xml)
            if not p.is_file():
                raise AssetNotFoundError(
                    f"Expression map file not found: {p}", path=str(p)
                )
            if p.stat().st_size > max_bytes:
                raise ParameterValidationError(
                    f"Expression map file exceeds {max_bytes} bytes: {p}",
                    parameter="path",
                    value=str(p),
                )
            raw_bytes = p.read_bytes()
            ctx = p.name

        root = parse_xml_bytes_safe(
            raw_bytes,
            context=ctx,
            max_xml_bytes=max_bytes,
            error_cls=ParameterValidationError,
            reject_all_doctype=True,
            wrap_parse_error=True,
        )

        map_name = "expressionmap"
        for child in root:
            if child.tag == "string" and child.attrib.get("name") == "name":
                val = child.attrib.get("value", "").strip()
                if val:
                    map_name = val
                break

        rules: dict[str, ArticulationRule] = {}
        slots = [
            el
            for el in root.findall(".//obj")
            if el.attrib.get("class") == "PSoundSlot"
        ]
        for idx, slot in enumerate(slots):
            slot_name = ""
            name_member = slot.find("./member[@name='name']")
            if name_member is not None:
                s_el = name_member.find("./string[@name='s']")
                if s_el is not None:
                    slot_name = s_el.attrib.get("value", "").strip()
            if not slot_name:
                for s_el in slot.findall("./string"):
                    if s_el.attrib.get("name") in ("name", "s"):
                        slot_name = s_el.attrib.get("value", "").strip()
                        if slot_name:
                            break
            if not slot_name:
                slot_name = f"slot_{idx + 1}"

            keyswitch: int | None = None
            ks_vel = 100
            cc_map: dict[int, int] = {}
            program: int | None = None
            channel: int | None = None

            for ev in slot.findall(".//obj[@class='POutputEvent']"):
                ints: dict[str, int] = {}
                for i_el in ev.findall("./int"):
                    iname = i_el.attrib.get("name", "")
                    ival = i_el.attrib.get("value", "")
                    try:
                        ints[iname] = int(ival)
                    except ValueError:
                        continue
                status = ints.get("status", 0)
                data1 = ints.get("data1", 0)
                data2 = ints.get("data2", 100)
                status_hi = status & 0xF0
                if status_hi == 0x90:  # Note On keyswitch
                    if 0 <= data1 <= 127:
                        keyswitch = data1
                        ks_vel = max(1, min(127, data2 if data2 > 0 else 100))
                elif status_hi == 0xB0:  # Control Change
                    if 0 <= data1 <= 127 and 0 <= data2 <= 127:
                        cc_map[data1] = data2
                elif status_hi == 0xC0 and 0 <= data1 <= 127:  # Program Change
                    program = data1
                if status > 0 and (status & 0x0F) > 0:
                    channel = status & 0x0F

            key = slot_name.strip().lower()
            rules[key] = ArticulationRule(
                name=slot_name,
                keyswitch=keyswitch,
                keyswitch_velocity=ks_vel,
                cc=cc_map,
                program=program,
                channel=channel,
            )

        return cls(name=map_name, rules=rules)

    def to_expressionmap(self, path: str | Path | None = None) -> str:
        """Serialize this :class:`ArticulationMap` to Cubase ``.expressionmap`` XML."""
        root = ET.Element("InstrumentMap")
        ET.SubElement(root, "string", {"name": "name", "value": str(self.name)})
        slots_member = ET.SubElement(root, "member", {"name": "slots"})
        slots_list = ET.SubElement(slots_member, "list", {"name": "obj", "type": "obj"})

        for _, rule in sorted(self.rules.items()):
            slot_obj = ET.SubElement(slots_list, "obj", {"class": "PSoundSlot"})
            action = ET.SubElement(
                slot_obj,
                "obj",
                {"class": "PSlotMidiAction", "name": "midiaction"},
            )
            msgs_member = ET.SubElement(action, "member", {"name": "midiMessages"})
            msgs_list = ET.SubElement(
                msgs_member, "list", {"name": "obj", "type": "obj"}
            )
            ch_nib = int(rule.channel) & 0x0F if rule.channel is not None else 0

            if rule.keyswitch is not None:
                ev = ET.SubElement(msgs_list, "obj", {"class": "POutputEvent"})
                ET.SubElement(
                    ev, "int", {"name": "status", "value": str(0x90 | ch_nib)}
                )
                ET.SubElement(
                    ev, "int", {"name": "data1", "value": str(int(rule.keyswitch))}
                )
                ET.SubElement(
                    ev,
                    "int",
                    {"name": "data2", "value": str(int(rule.keyswitch_velocity))},
                )
            for cc_num, cc_val in sorted(rule.cc.items()):
                ev = ET.SubElement(msgs_list, "obj", {"class": "POutputEvent"})
                ET.SubElement(
                    ev, "int", {"name": "status", "value": str(0xB0 | ch_nib)}
                )
                ET.SubElement(ev, "int", {"name": "data1", "value": str(int(cc_num))})
                ET.SubElement(ev, "int", {"name": "data2", "value": str(int(cc_val))})
            if rule.program is not None:
                ev = ET.SubElement(msgs_list, "obj", {"class": "POutputEvent"})
                ET.SubElement(
                    ev, "int", {"name": "status", "value": str(0xC0 | ch_nib)}
                )
                ET.SubElement(
                    ev, "int", {"name": "data1", "value": str(int(rule.program))}
                )
                ET.SubElement(ev, "int", {"name": "data2", "value": "0"})

            name_mem = ET.SubElement(slot_obj, "member", {"name": "name"})
            ET.SubElement(name_mem, "string", {"name": "s", "value": str(rule.name)})

        xml_str = ET.tostring(root, encoding="unicode", xml_declaration=True)
        if path is not None:
            out_p = Path(path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(xml_str, encoding="utf-8")
        return xml_str

    @classmethod
    def from_logic_plist(
        cls,
        path_or_bytes: str | Path | bytes,
        *,
        max_bytes: int = 8 * 1024 * 1024,
    ) -> ArticulationMap:
        """Load an :class:`ArticulationMap` from a Logic Pro Articulation Set ``.plist``."""
        if isinstance(path_or_bytes, bytes):
            raw_bytes = path_or_bytes
        else:
            p = Path(path_or_bytes)
            if not p.is_file():
                raise AssetNotFoundError(
                    f"Logic Pro articulation plist not found: {p}", path=str(p)
                )
            if p.stat().st_size > max_bytes:
                raise ParameterValidationError(
                    f"Logic Pro plist exceeds {max_bytes} bytes: {p}",
                    parameter="path",
                    value=str(p),
                )
            raw_bytes = p.read_bytes()

        if len(raw_bytes) > max_bytes:
            raise ParameterValidationError(
                f"Logic Pro plist payload exceeds {max_bytes} bytes.",
                parameter="path_or_bytes",
            )

        # Guard XML plists against XXE / <!ENTITY / internal DTD subsets while allowing
        # the standard Apple plist DOCTYPE header.
        if not raw_bytes.startswith(b"bplist"):
            upper = raw_bytes.upper()
            if b"<!ENTITY" in upper or b"<!NOTATION" in upper:
                raise ParameterValidationError(
                    "Disallowed XML <!ENTITY or <!NOTATION declaration rejected in Logic Pro plist.",
                    parameter="path_or_bytes",
                )
            dt_idx = upper.find(b"<!DOCTYPE")
            if dt_idx != -1:
                dt_end = raw_bytes.find(b">", dt_idx)
                dt_slice = raw_bytes[
                    dt_idx : (dt_end + 1 if dt_end != -1 else len(raw_bytes))
                ]
                if b"[" in dt_slice or b"APPLE//DTD PLIST" not in dt_slice.upper():
                    raise ParameterValidationError(
                        "Disallowed XML <!DOCTYPE declaration rejected in Logic Pro plist.",
                        parameter="path_or_bytes",
                    )

        try:
            doc = plistlib.loads(raw_bytes)
        except Exception as exc:
            raise ParameterValidationError(
                f"Failed to parse Logic Pro articulation plist: {exc}",
                parameter="path_or_bytes",
            ) from exc

        if not isinstance(doc, Mapping):
            raise ParameterValidationError(
                "Logic Pro articulation plist root must be a dict.",
                parameter="path_or_bytes",
            )

        map_name = str(doc.get("Name", "logic_articulations") or "logic_articulations")
        art_list = doc.get("Articulations", [])
        if not isinstance(art_list, list):
            raise ParameterValidationError(
                "Logic Pro plist 'Articulations' must be a list.",
                parameter="path_or_bytes",
            )

        rules: dict[str, ArticulationRule] = {}
        for idx, entry in enumerate(art_list):
            if not isinstance(entry, Mapping):
                continue
            art_name = str(entry.get("Name", "") or f"articulation_{idx + 1}")
            outputs_raw = entry.get("Output", [])
            if isinstance(outputs_raw, Mapping):
                outputs: list[Mapping[str, Any]] = [outputs_raw]
            elif isinstance(outputs_raw, list):
                outputs = [o for o in outputs_raw if isinstance(o, Mapping)]
            else:
                outputs = []

            keyswitch: int | None = None
            ks_vel = 100
            cc_map: dict[int, int] = {}
            program: int | None = None
            channel: int | None = None

            for out_ev in outputs:
                status = str(out_ev.get("Status", "")).strip().lower()
                mb1 = out_ev.get("MB1")
                val_lo = out_ev.get("ValueLow", out_ev.get("MB2"))
                ch_raw = out_ev.get("Channel")
                if isinstance(ch_raw, int) and 1 <= ch_raw <= 16:
                    channel = ch_raw - 1

                if status in ("note on", "noteon", "144") and isinstance(mb1, int):
                    if 0 <= mb1 <= 127:
                        keyswitch = mb1
                        if isinstance(val_lo, int) and 1 <= val_lo <= 127:
                            ks_vel = val_lo
                elif status in (
                    "controller",
                    "control change",
                    "cc",
                    "176",
                ) and isinstance(mb1, int):
                    cc_v = int(val_lo) if isinstance(val_lo, int) else 0
                    if 0 <= mb1 <= 127 and 0 <= cc_v <= 127:
                        cc_map[mb1] = cc_v
                elif (
                    status in ("program", "program change", "192")
                    and isinstance(mb1, int)
                    and 0 <= mb1 <= 127
                ):
                    program = mb1

            rules[art_name.strip().lower()] = ArticulationRule(
                name=art_name,
                keyswitch=keyswitch,
                keyswitch_velocity=ks_vel,
                cc=cc_map,
                program=program,
                channel=channel,
            )

        return cls(name=map_name, rules=rules)

    def to_logic_plist(self, path: str | Path | None = None) -> bytes:
        """Serialize this :class:`ArticulationMap` to a Logic Pro Articulation Set ``.plist``."""
        articulations: list[dict[str, Any]] = []
        for idx, (_, rule) in enumerate(sorted(self.rules.items()), start=1):
            outputs: list[dict[str, Any]] = []
            ch_1based = int(rule.channel) + 1 if rule.channel is not None else 1
            if rule.keyswitch is not None:
                outputs.append(
                    {
                        "Status": "Note On",
                        "MB1": int(rule.keyswitch),
                        "ValueLow": int(rule.keyswitch_velocity),
                        "Channel": ch_1based,
                    }
                )
            for cc_num, cc_val in sorted(rule.cc.items()):
                outputs.append(
                    {
                        "Status": "Controller",
                        "MB1": int(cc_num),
                        "ValueLow": int(cc_val),
                        "Channel": ch_1based,
                    }
                )
            if rule.program is not None:
                outputs.append(
                    {
                        "Status": "Program",
                        "MB1": int(rule.program),
                        "Channel": ch_1based,
                    }
                )
            articulations.append(
                {
                    "ArticulationID": idx,
                    "Name": str(rule.name),
                    "Output": outputs,
                }
            )
        payload = {
            "Name": str(self.name),
            "Articulations": articulations,
        }
        raw = plistlib.dumps(payload, fmt=plistlib.FMT_XML)
        if path is not None:
            out_p = Path(path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(raw)
        return raw
