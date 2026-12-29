"""PRO music cue sheet data model and ASCAP/BMI RapidCue CSV + JSON exporter."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)

PRO_USAGE_CODES: dict[str, str] = {
    "BI": "Background Instrumental",
    "BV": "Background Vocal",
    "VI": "Visual Instrumental",
    "VV": "Visual Vocal",
    "MT": "Main Title",
    "ET": "End Title",
    "THEME": "Theme",
    "LOGO": "Logo / Bumper",
    "PROMO": "Promo",
}

CueCreditRole = Literal["composer", "lyricist", "arranger", "author", "publisher"]
_WRITER_ROLES = frozenset({"composer", "lyricist", "arranger", "author"})
_PUBLISHER_ROLES = frozenset({"publisher"})
_VALID_ROLES = _WRITER_ROLES | _PUBLISHER_ROLES
_IPI_RE = re.compile(r"^\d{9,11}$")
_SHARE_TOLERANCE = 0.05


def _normalize_ipi(ipi: str | None) -> str | None:
    if ipi is None or str(ipi).strip() == "":
        return None
    digits = re.sub(r"[\s\-._]+", "", str(ipi).strip())
    if not _IPI_RE.match(digits):
        raise ParameterValidationError(
            f"IPI/CAE number must contain 9 to 11 digits, got {ipi!r}",
            parameter="ipi",
            value=ipi,
        )
    return digits


def format_smpte_timecode(seconds: float, *, fps: float = 24.0) -> str:
    """Format non-negative seconds as SMPTE ``HH:MM:SS:FF``."""
    sec = validate_finite_float("seconds", seconds, min_value=0.0)
    rate = validate_finite_float("fps", fps, strictly_positive=True)
    nominal_fps = max(1, round(rate))
    total_frames = round(sec * nominal_fps)
    frames = total_frames % nominal_fps
    total_secs = total_frames // nominal_fps
    secs = total_secs % 60
    mins = (total_secs // 60) % 60
    hours = total_secs // 3600
    return f"{hours:02d}:{mins:02d}:{secs:02d}:{frames:02d}"


@dataclass(frozen=True)
class CueCredit:
    """Writer or publisher ownership credit on a PRO music cue."""

    name: str
    role: CueCreditRole
    pro: str = "NS"
    ipi: str | None = None
    share_pct: float = 100.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ParameterValidationError(
                "CueCredit.name must be a non-empty string.",
                parameter="name",
                value=self.name,
            )
        if self.role not in _VALID_ROLES:
            raise ParameterValidationError(
                f"CueCredit.role must be one of {sorted(_VALID_ROLES)}, got {self.role!r}",
                parameter="role",
                value=self.role,
            )
        if not isinstance(self.pro, str) or not self.pro.strip():
            raise ParameterValidationError(
                "CueCredit.pro must be a non-empty string (e.g. 'ASCAP', 'BMI', 'NS').",
                parameter="pro",
                value=self.pro,
            )
        norm_ipi = _normalize_ipi(self.ipi)
        object.__setattr__(self, "ipi", norm_ipi)
        share = validate_finite_float(
            "share_pct", self.share_pct, min_value=0.0, max_value=100.0
        )
        if share <= 0.0:
            raise ParameterValidationError(
                f"CueCredit.share_pct must be > 0 and <= 100, got {self.share_pct}",
                parameter="share_pct",
                value=self.share_pct,
                valid_range="(0, 100]",
            )
        object.__setattr__(self, "share_pct", round(share, 4))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "pro": self.pro,
            "ipi": self.ipi,
            "share_pct": self.share_pct,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CueCredit:
        """Deserialize a :class:`CueCredit` from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"CueCredit.from_dict() expected a mapping, got {type(data).__name__}",
                parameter="data",
                expected_type="Mapping[str, Any]",
                actual_type=type(data).__name__,
            )
        missing = [k for k in ("name", "role") if k not in data]
        if missing:
            raise ParameterValidationError(
                f"CueCredit.from_dict() missing required field(s): {', '.join(missing)}",
                parameter=missing[0],
            )
        return cls(
            name=data["name"],
            role=data["role"],
            pro=data.get("pro", "NS"),
            ipi=data.get("ipi"),
            share_pct=data.get("share_pct", 100.0),
        )

    @classmethod
    def from_json(cls, text: str) -> CueCredit:
        """Deserialize a :class:`CueCredit` from a JSON string."""
        if not isinstance(text, str):
            raise TypeValidationError(
                f"CueCredit.from_json() expected a JSON string, got {type(text).__name__}",
                parameter="text",
                expected_type="str",
                actual_type=type(text).__name__,
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParameterValidationError(
                f"Invalid JSON for CueCredit: {exc}",
                parameter="text",
            ) from exc
        return cls.from_dict(payload)


@dataclass(frozen=True)
class ProCueEntry:
    """Single music cue entry with usage code, timing, and validated ownership splits."""

    cue_number: int
    title: str
    usage: str
    start_sec: float
    end_sec: float
    credits: tuple[CueCredit, ...]
    isrc: str | None = None
    iswc: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if (
            isinstance(self.cue_number, bool)
            or not isinstance(self.cue_number, int)
            or self.cue_number < 1
        ):
            raise ParameterValidationError(
                f"ProCueEntry.cue_number must be an integer >= 1, got {self.cue_number!r}",
                parameter="cue_number",
                value=self.cue_number,
                valid_range=">= 1 (int)",
            )
        if not isinstance(self.title, str) or not self.title.strip():
            raise ParameterValidationError(
                "ProCueEntry.title must be a non-empty string.",
                parameter="title",
                value=self.title,
            )
        if not isinstance(self.usage, str):
            raise TypeValidationError(
                f"ProCueEntry.usage must be a string, got {type(self.usage).__name__}",
                parameter="usage",
                expected_type="str",
                actual_type=type(self.usage).__name__,
            )
        usage_norm = self.usage.strip().upper()
        if usage_norm not in PRO_USAGE_CODES:
            raise ParameterValidationError(
                f"Unknown PRO usage code {self.usage!r}. Valid codes: {sorted(PRO_USAGE_CODES)}",
                parameter="usage",
                value=self.usage,
            )
        object.__setattr__(self, "usage", usage_norm)
        s_sec = validate_finite_float("start_sec", self.start_sec, min_value=0.0)
        e_sec = validate_finite_float("end_sec", self.end_sec, min_value=0.0)
        if e_sec <= s_sec:
            raise ParameterValidationError(
                f"ProCueEntry.end_sec ({e_sec}) must be greater than start_sec ({s_sec}).",
                parameter="end_sec",
                value=self.end_sec,
            )
        object.__setattr__(self, "start_sec", round(s_sec, 6))
        object.__setattr__(self, "end_sec", round(e_sec, 6))
        if isinstance(self.credits, (str, bytes)) or not isinstance(
            self.credits, Sequence
        ):
            raise TypeValidationError(
                f"ProCueEntry.credits must be a sequence of CueCredit, got {type(self.credits).__name__}",
                parameter="credits",
                expected_type="Sequence[CueCredit]",
                actual_type=type(self.credits).__name__,
            )
        credits_tuple = tuple(self.credits)
        if not credits_tuple:
            raise ParameterValidationError(
                f"ProCueEntry '{self.title}' must include at least one CueCredit.",
                parameter="credits",
            )
        for idx, c in enumerate(credits_tuple):
            if not isinstance(c, CueCredit):
                raise TypeValidationError(
                    f"ProCueEntry.credits[{idx}] must be a CueCredit, got {type(c).__name__}",
                    parameter=f"credits[{idx}]",
                    expected_type="CueCredit",
                    actual_type=type(c).__name__,
                )
        object.__setattr__(self, "credits", credits_tuple)

        # Validate writer and publisher ownership splits sum to 100% each when present
        writer_shares = [c.share_pct for c in credits_tuple if c.role in _WRITER_ROLES]
        pub_shares = [c.share_pct for c in credits_tuple if c.role in _PUBLISHER_ROLES]
        if writer_shares and abs(sum(writer_shares) - 100.0) > _SHARE_TOLERANCE:
            raise ParameterValidationError(
                f"Writer ownership splits for cue '{self.title}' must sum to 100.0%, "
                f"got {sum(writer_shares):.2f}%.",
                parameter="credits",
                value=sum(writer_shares),
            )
        if pub_shares and abs(sum(pub_shares) - 100.0) > _SHARE_TOLERANCE:
            raise ParameterValidationError(
                f"Publisher ownership splits for cue '{self.title}' must sum to 100.0%, "
                f"got {sum(pub_shares):.2f}%.",
                parameter="credits",
                value=sum(pub_shares),
            )

    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 6)

    def to_dict(self, *, fps: float = 24.0) -> dict[str, Any]:
        return {
            "cue_number": self.cue_number,
            "title": self.title,
            "usage": self.usage,
            "usage_label": PRO_USAGE_CODES[self.usage],
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "duration_sec": self.duration_sec,
            "timecode_in": format_smpte_timecode(self.start_sec, fps=fps),
            "timecode_out": format_smpte_timecode(self.end_sec, fps=fps),
            "duration_timecode": format_smpte_timecode(self.duration_sec, fps=fps),
            "credits": [c.to_dict() for c in self.credits],
            "isrc": self.isrc,
            "iswc": self.iswc,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProCueEntry:
        """Deserialize a :class:`ProCueEntry` from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"ProCueEntry.from_dict() expected a mapping, got {type(data).__name__}",
                parameter="data",
                expected_type="Mapping[str, Any]",
                actual_type=type(data).__name__,
            )
        required = ("cue_number", "title", "usage", "start_sec", "end_sec", "credits")
        missing = [k for k in required if k not in data]
        if missing:
            raise ParameterValidationError(
                f"ProCueEntry.from_dict() missing required field(s): {', '.join(missing)}",
                parameter=missing[0],
            )
        raw_credits = data["credits"]
        if isinstance(raw_credits, (str, bytes)) or not isinstance(
            raw_credits, Sequence
        ):
            raise TypeValidationError(
                f"ProCueEntry.credits must be a sequence, got {type(raw_credits).__name__}",
                parameter="credits",
                expected_type="Sequence[CueCredit | Mapping]",
                actual_type=type(raw_credits).__name__,
            )
        parsed_credits = tuple(
            c if isinstance(c, CueCredit) else CueCredit.from_dict(c)
            for c in raw_credits
        )
        return cls(
            cue_number=data["cue_number"],
            title=data["title"],
            usage=data["usage"],
            start_sec=data["start_sec"],
            end_sec=data["end_sec"],
            credits=parsed_credits,
            isrc=data.get("isrc"),
            iswc=data.get("iswc"),
            notes=str(data.get("notes", "") or ""),
        )

    @classmethod
    def from_json(cls, text: str) -> ProCueEntry:
        """Deserialize a :class:`ProCueEntry` from a JSON string."""
        if not isinstance(text, str):
            raise TypeValidationError(
                f"ProCueEntry.from_json() expected a JSON string, got {type(text).__name__}",
                parameter="text",
                expected_type="str",
                actual_type=type(text).__name__,
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParameterValidationError(
                f"Invalid JSON for ProCueEntry: {exc}",
                parameter="text",
            ) from exc
        return cls.from_dict(payload)


@dataclass
class ProCueSheet:
    """ASCAP/BMI RapidCue-compatible PRO music cue sheet."""

    production_title: str
    cues: list[ProCueEntry] = field(default_factory=list)
    episode_title: str = ""
    production_company: str = ""
    fps: float = 24.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.production_title, str)
            or not self.production_title.strip()
        ):
            raise ParameterValidationError(
                "ProCueSheet.production_title must be a non-empty string.",
                parameter="production_title",
                value=self.production_title,
            )
        self.fps = validate_finite_float("fps", self.fps, strictly_positive=True)
        if isinstance(self.cues, (str, bytes)) or not isinstance(self.cues, Sequence):
            raise TypeValidationError(
                f"ProCueSheet.cues must be a sequence of ProCueEntry, got {type(self.cues).__name__}",
                parameter="cues",
                expected_type="Sequence[ProCueEntry]",
                actual_type=type(self.cues).__name__,
            )
        seen_cue_numbers: set[int] = set()
        validated_cues: list[ProCueEntry] = []
        for idx, cue in enumerate(self.cues):
            if not isinstance(cue, ProCueEntry):
                raise TypeValidationError(
                    f"ProCueSheet.cues[{idx}] must be a ProCueEntry, got {type(cue).__name__}",
                    parameter=f"cues[{idx}]",
                    expected_type="ProCueEntry",
                    actual_type=type(cue).__name__,
                )
            if cue.cue_number in seen_cue_numbers:
                raise ParameterValidationError(
                    f"Duplicate cue_number {cue.cue_number} in ProCueSheet '{self.production_title}'.",
                    parameter="cues",
                    value=cue.cue_number,
                    hint="Assign a unique positive integer cue_number to each ProCueEntry.",
                )
            seen_cue_numbers.add(cue.cue_number)
            validated_cues.append(cue)
        self.cues = sorted(validated_cues, key=lambda c: (c.start_sec, c.cue_number))

    @property
    def total_music_duration_sec(self) -> float:
        return round(sum(c.duration_sec for c in self.cues), 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "vibewhl.pro_cue_sheet.v1",
            "production_title": self.production_title,
            "episode_title": self.episode_title,
            "production_company": self.production_company,
            "fps": self.fps,
            "cue_count": len(self.cues),
            "total_music_duration_sec": self.total_music_duration_sec,
            "total_music_timecode": format_smpte_timecode(
                self.total_music_duration_sec, fps=self.fps
            ),
            "cues": [c.to_dict(fps=self.fps) for c in self.cues],
        }

    def to_json(
        self,
        path: str | Path | None = None,
        *,
        compact: bool = False,
        overwrite: bool = False,
        dry_run: bool = False,
    ) -> str:
        payload = self.to_dict()
        text = (
            json.dumps(payload, separators=(",", ":"), allow_nan=False)
            if compact
            else json.dumps(payload, indent=2, allow_nan=False)
        )
        if path is not None:
            dest = Path(path)
            if dest.exists() and not overwrite:
                raise FileExistsError(
                    f"PRO cue sheet JSON already exists: {dest} (pass overwrite=True to replace)."
                )
            if not dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProCueSheet:
        """Deserialize a :class:`ProCueSheet` from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"ProCueSheet.from_dict() expected a mapping, got {type(data).__name__}",
                parameter="data",
                expected_type="Mapping[str, Any]",
                actual_type=type(data).__name__,
            )
        if "production_title" not in data:
            raise ParameterValidationError(
                "ProCueSheet.from_dict() missing required field: production_title",
                parameter="production_title",
            )
        raw_cues = data.get("cues", [])
        if isinstance(raw_cues, (str, bytes)) or not isinstance(raw_cues, Sequence):
            raise TypeValidationError(
                f"ProCueSheet.cues must be a sequence, got {type(raw_cues).__name__}",
                parameter="cues",
                expected_type="Sequence[ProCueEntry | Mapping]",
                actual_type=type(raw_cues).__name__,
            )
        parsed_cues = [
            c if isinstance(c, ProCueEntry) else ProCueEntry.from_dict(c)
            for c in raw_cues
        ]
        return cls(
            production_title=data["production_title"],
            cues=parsed_cues,
            episode_title=str(data.get("episode_title", "") or ""),
            production_company=str(data.get("production_company", "") or ""),
            fps=data.get("fps", 24.0),
        )

    @classmethod
    def from_json(cls, source: str | Path) -> ProCueSheet:
        """Deserialize a :class:`ProCueSheet` from a JSON string or file path."""
        if isinstance(source, Path):
            if not source.is_file():
                from vibewhl.core.errors import AssetNotFoundError

                raise AssetNotFoundError(
                    f"PRO cue sheet JSON file not found: {source}",
                    path=str(source),
                )
            text = source.read_text(encoding="utf-8")
        elif isinstance(source, str):
            text = source
        else:
            raise TypeValidationError(
                f"ProCueSheet.from_json() expected str or Path, got {type(source).__name__}",
                parameter="source",
                expected_type="str | Path",
                actual_type=type(source).__name__,
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParameterValidationError(
                f"Invalid JSON for ProCueSheet: {exc}",
                parameter="source",
            ) from exc
        return cls.from_dict(payload)

    def to_rapidcue_csv(
        self,
        path: str | Path | None = None,
        *,
        overwrite: bool = False,
        dry_run: bool = False,
    ) -> str:
        """Export ASCAP/BMI RapidCue-compatible CSV (one row per credit per cue)."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "Production Title",
                "Episode Title",
                "Production Company",
                "Cue Number",
                "Cue Title",
                "Usage",
                "Timecode In",
                "Timecode Out",
                "Duration",
                "Role",
                "Name",
                "PRO",
                "IPI/CAE",
                "Share %",
                "ISRC",
                "ISWC",
                "Notes",
            ]
        )
        for cue in self.cues:
            tc_in = format_smpte_timecode(cue.start_sec, fps=self.fps)
            tc_out = format_smpte_timecode(cue.end_sec, fps=self.fps)
            dur_tc = format_smpte_timecode(cue.duration_sec, fps=self.fps)
            for credit in cue.credits:
                writer.writerow(
                    [
                        self.production_title,
                        self.episode_title,
                        self.production_company,
                        cue.cue_number,
                        cue.title,
                        cue.usage,
                        tc_in,
                        tc_out,
                        dur_tc,
                        credit.role,
                        credit.name,
                        credit.pro,
                        credit.ipi or "",
                        f"{credit.share_pct:.2f}",
                        cue.isrc or "",
                        cue.iswc or "",
                        cue.notes,
                    ]
                )
        csv_text = buf.getvalue()
        if path is not None:
            dest = Path(path)
            if dest.exists() and not overwrite:
                raise FileExistsError(
                    f"PRO cue sheet CSV already exists: {dest} (pass overwrite=True to replace)."
                )
            if not dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(csv_text, encoding="utf-8")
        return csv_text


def build_pro_cue_sheet_from_session(
    session: Any,
    *,
    credits: Sequence[CueCredit],
    cues: Sequence[ProCueEntry] | None = None,
    production_title: str | None = None,
    episode_title: str = "",
    production_company: str = "",
    fps: float = 24.0,
    default_usage: str = "BI",
) -> ProCueSheet:
    """Build a :class:`ProCueSheet` from a ``Session``'s sections (or full timeline)."""
    if session is None or not hasattr(session, "timeline"):
        raise TypeValidationError(
            f"build_pro_cue_sheet_from_session() requires a Session with a timeline, got {type(session).__name__}",
            parameter="session",
            expected_type="Session",
            actual_type=type(session).__name__,
        )
    if production_title is not None and (
        not isinstance(production_title, str) or not production_title.strip()
    ):
        raise ParameterValidationError(
            "production_title must be a non-empty string or None.",
            parameter="production_title",
            value=production_title,
        )
    if not isinstance(default_usage, str):
        raise TypeValidationError(
            f"default_usage must be a string, got {type(default_usage).__name__}",
            parameter="default_usage",
            expected_type="str",
            actual_type=type(default_usage).__name__,
        )
    if default_usage.strip().upper() not in PRO_USAGE_CODES:
        raise ParameterValidationError(
            f"Unknown PRO usage code {default_usage!r}. Valid codes: {sorted(PRO_USAGE_CODES)}",
            parameter="default_usage",
            value=default_usage,
        )
    if cues is not None:
        if isinstance(cues, (str, bytes)) or not isinstance(cues, Sequence):
            raise TypeValidationError(
                f"cues must be a sequence of ProCueEntry, got {type(cues).__name__}",
                parameter="cues",
                expected_type="Sequence[ProCueEntry]",
                actual_type=type(cues).__name__,
            )
    else:
        if isinstance(credits, (str, bytes)) or not isinstance(credits, Sequence):
            raise TypeValidationError(
                f"credits must be a sequence of CueCredit, got {type(credits).__name__}",
                parameter="credits",
                expected_type="Sequence[CueCredit]",
                actual_type=type(credits).__name__,
            )
        if not credits:
            raise ParameterValidationError(
                "build_pro_cue_sheet_from_session() requires at least one CueCredit when cues is None.",
                parameter="credits",
            )
        for idx, cr in enumerate(credits):
            if not isinstance(cr, CueCredit):
                raise TypeValidationError(
                    f"credits[{idx}] must be a CueCredit, got {type(cr).__name__}",
                    parameter=f"credits[{idx}]",
                    expected_type="CueCredit",
                    actual_type=type(cr).__name__,
                )
    title = production_title or getattr(session, "title", None) or "Untitled Production"
    if cues is not None:
        return ProCueSheet(
            production_title=title,
            episode_title=episode_title,
            production_company=production_company,
            fps=fps,
            cues=list(cues),
        )

    tl = session.timeline
    credit_tuple = tuple(credits)
    derived: list[ProCueEntry] = []
    raw_sections = getattr(session, "sections", None)
    if not raw_sections:
        playlist = getattr(session, "playlist", None)
        raw_sections = (
            getattr(playlist, "sections", None) if playlist is not None else None
        )
    sections = list(raw_sections or ())
    if sections:
        for idx, sec in enumerate(sections, start=1):
            start_s = float(tl.beats_to_seconds(float(sec.start_beat)))
            end_s = float(tl.beats_to_seconds(float(sec.end_beat)))
            if end_s <= start_s:
                continue
            derived.append(
                ProCueEntry(
                    cue_number=idx,
                    title=str(sec.name),
                    usage=default_usage,
                    start_sec=start_s,
                    end_sec=end_s,
                    credits=credit_tuple,
                )
            )
    else:
        total_beats = float(tl.bars_to_beats(float(session.bars)))
        total_s = float(tl.beats_to_seconds(total_beats))
        if math.isfinite(total_s) and total_s > 0.0:
            derived.append(
                ProCueEntry(
                    cue_number=1,
                    title=title,
                    usage=default_usage,
                    start_sec=0.0,
                    end_sec=total_s,
                    credits=credit_tuple,
                )
            )
    return ProCueSheet(
        production_title=title,
        episode_title=episode_title,
        production_company=production_company,
        fps=fps,
        cues=derived,
    )


__all__ = [
    "PRO_USAGE_CODES",
    "CueCredit",
    "CueCreditRole",
    "ProCueEntry",
    "ProCueSheet",
    "build_pro_cue_sheet_from_session",
    "format_smpte_timecode",
]
