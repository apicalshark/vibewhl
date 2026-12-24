"""Shared wildcard filename template resolver with sanitization and containment (#41)."""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from pathlib import Path

from vibewhl.core.errors import ParameterValidationError

ALLOWED_WILDCARDS: frozenset[str] = frozenset(
    {
        "$project",
        "$track",
        "$bus",
        "$region",
        "$variant",
        "$tempo",
        "$date",
        "$format",
        "$samplerate",
        "$bitdepth",
    }
)

_TOKEN_RE = re.compile(r"\$[A-Za-z][A-Za-z0-9]*")
_UNSAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def format_bitdepth(subtype: str | None) -> str:
    """Format a soundfile subtype string into a compact bit-depth token."""
    if not subtype:
        return "24bit"
    up = str(subtype).strip().upper()
    if up == "PCM_16":
        return "16bit"
    if up == "PCM_24":
        return "24bit"
    if up == "PCM_32":
        return "32bit"
    if up == "FLOAT":
        return "32f"
    if up == "DOUBLE":
        return "64f"
    return sanitize_token_value(up.lower(), default="24bit")


def sanitize_token_value(value: str, *, default: str = "unnamed") -> str:
    """Sanitize a single wildcard value into a safe filename token."""
    text = str(value).replace("\x00", "").strip()
    text = text.replace("/", "_").replace("\\", "_").replace("..", "_")
    text = _UNSAFE_SEGMENT_RE.sub("_", text)
    text = re.sub(r"_+", "_", text).strip("._- ")
    return text or default


@dataclass(frozen=True)
class WildcardContext:
    """Values available for wildcard template substitution."""

    project: str = "mix"
    track: str = ""
    bus: str = ""
    region: str = ""
    variant: str = ""
    tempo: float | int | str = ""
    date: str = ""
    format: str = "wav"
    samplerate: int | str = 48000
    bitdepth: str = "24bit"

    def to_mapping(self) -> dict[str, str]:
        """Return sanitized token -> value mapping for all supported wildcards."""
        if self.tempo != "" and self.tempo is not None:
            try:
                t_val = float(self.tempo)
                tempo_str = (
                    f"{round(t_val)}bpm"
                    if abs(t_val - round(t_val)) < 1e-3
                    else f"{t_val:.1f}bpm"
                )
            except (TypeError, ValueError):
                tempo_str = sanitize_token_value(str(self.tempo), default="")
        else:
            tempo_str = ""

        date_str = (
            sanitize_token_value(self.date, default="")
            if self.date
            else _dt.date.today().isoformat()
        )
        sr_str = (
            sanitize_token_value(str(int(self.samplerate)), default="48000")
            if self.samplerate
            else "48000"
        )
        return {
            "$project": sanitize_token_value(self.project, default="mix"),
            "$track": sanitize_token_value(self.track, default="")
            if self.track
            else "",
            "$bus": sanitize_token_value(self.bus, default="") if self.bus else "",
            "$region": sanitize_token_value(self.region, default="")
            if self.region
            else "",
            "$variant": sanitize_token_value(self.variant, default="")
            if self.variant
            else "",
            "$tempo": tempo_str,
            "$date": date_str,
            "$format": sanitize_token_value(
                self.format.lower().lstrip("."), default="wav"
            ),
            "$samplerate": sr_str,
            "$bitdepth": sanitize_token_value(self.bitdepth, default="24bit"),
        }


def has_wildcards(template: str) -> bool:
    """Return True if ``template`` contains any ``$token`` wildcard."""
    return "$" in template and bool(_TOKEN_RE.search(template))


def resolve_wildcard_template(
    template: str,
    context: WildcardContext,
    *,
    root_dir: Path | None = None,
    default_ext: str | None = None,
) -> str:
    """Resolve wildcard tokens in ``template`` with strict validation & containment.

    Raises :class:`ParameterValidationError` on unknown tokens, empty output,
    absolute paths, or ``..`` path traversal escaping ``root_dir``.
    """
    if not isinstance(template, str) or not template.strip():
        raise ParameterValidationError(
            "Wildcard template must be a non-empty string.",
            parameter="template",
            value=template,
        )

    found_tokens = _TOKEN_RE.findall(template)
    unknown = sorted({tok for tok in found_tokens if tok not in ALLOWED_WILDCARDS})
    if unknown:
        allowed_list = ", ".join(sorted(ALLOWED_WILDCARDS))
        raise ParameterValidationError(
            f"Unknown wildcard token(s): {', '.join(unknown)}. Allowed: {allowed_list}.",
            parameter="template",
            value=template,
        )

    mapping = context.to_mapping()

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        return mapping.get(tok, "")

    raw_resolved = _TOKEN_RE.sub(_replace, template).strip()
    if "\x00" in raw_resolved:
        raise ParameterValidationError(
            "Resolved filename template contains NUL byte.",
            parameter="template",
            value=template,
        )

    # Normalize separators and validate path segments (no absolute path, no '..')
    norm_str = raw_resolved.replace("\\", "/")
    if norm_str.startswith("/") or re.match(r"^[A-Za-z]:", norm_str):
        raise ParameterValidationError(
            f"Resolved template '{raw_resolved}' must be a relative path.",
            parameter="template",
            value=template,
        )

    raw_parts = [p for p in norm_str.split("/") if p not in ("", ".")]
    if not raw_parts or any(p == ".." for p in raw_parts):
        raise ParameterValidationError(
            f"Resolved template '{raw_resolved}' escapes output directory or is empty.",
            parameter="template",
            value=template,
        )

    clean_parts: list[str] = []
    for idx, part in enumerate(raw_parts):
        # Preserve extension on the final component while cleaning unsafe chars
        if idx == len(raw_parts) - 1 and "." in part:
            stem, ext = part.rsplit(".", 1)
            clean_stem = sanitize_token_value(stem, default="unnamed")
            clean_ext = sanitize_token_value(ext, default="")
            clean_parts.append(f"{clean_stem}.{clean_ext}" if clean_ext else clean_stem)
        else:
            clean_parts.append(sanitize_token_value(part, default="unnamed"))

    resolved_rel = "/".join(clean_parts)
    if default_ext:
        ext_norm = default_ext if default_ext.startswith(".") else f".{default_ext}"
        if not resolved_rel.lower().endswith(ext_norm.lower()):
            resolved_rel = f"{resolved_rel}{ext_norm}"

    if root_dir is not None:
        root_resolved = Path(root_dir).resolve()
        candidate = (root_resolved / resolved_rel).resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ParameterValidationError(
                f"Resolved path '{resolved_rel}' escapes output root '{root_dir}'.",
                parameter="template",
                value=template,
            )

    return resolved_rel


__all__ = [
    "ALLOWED_WILDCARDS",
    "WildcardContext",
    "format_bitdepth",
    "has_wildcards",
    "resolve_wildcard_template",
    "sanitize_token_value",
]
