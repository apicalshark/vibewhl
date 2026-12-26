"""Bundled sound library: 240 audio samples, 764 DrumSynth .ds patches, and 4 wavetables."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"
_DEFAULT_SAMPLES_DIR: Path = DATA_DIR / "samples"
SAMPLES_DIR: Path = _DEFAULT_SAMPLES_DIR
_SAMPLES_MANIFEST_PATH: Path = DATA_DIR / "samples_manifest.json"
WAVETABLES_DIR: Path = DATA_DIR / "wavetables"

AUDIO_EXTENSIONS: frozenset[str] = frozenset({".ogg", ".flac", ".wav"})
DRUMSYNTH_EXTENSION: str = ".ds"
_BPM_TAG_RE = re.compile(
    r"(?:^|[\s_\-])(\d{2,3}(?:\.\d+)?)\s*bpm(?=$|[\s_\-.])", re.IGNORECASE
)


def parse_bpm_from_name(name: str) -> float | None:
    """Extract a tempo tag in BPM from a sample filename stem, if present."""
    match = _BPM_TAG_RE.search(str(name))
    if match is None:
        return None
    val = float(match.group(1))
    if 20.0 <= val <= 400.0:
        return val
    return None


# BandLimitedWave mipmap table sizes (24 mipmap tables)
_MIPMAP_LENS: tuple[int, ...] = tuple(
    val for k in range(12) for val in (2 << k, 3 << k)
)  # 24 tables, sum = 20475 samples, stored as big-endian float64 (163800 bytes)


@dataclass(frozen=True)
class SoundEntry:
    """Metadata entry for a bundled sample or DrumSynth patch."""

    id: str
    name: str
    category: str
    kind: Literal["audio", "drumsynth"]
    path: Path
    tags: tuple[str, ...] = ()
    bpm: float | None = None


@lru_cache(maxsize=1)
def _scan_library() -> tuple[SoundEntry, ...]:
    if not SAMPLES_DIR.exists():
        return ()

    if SAMPLES_DIR == _DEFAULT_SAMPLES_DIR and _SAMPLES_MANIFEST_PATH.is_file():
        try:
            raw = json.loads(_SAMPLES_MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                return tuple(
                    SoundEntry(
                        id=item["id"],
                        name=item["name"],
                        category=item["category"],
                        kind=item["kind"],
                        path=SAMPLES_DIR / item["rel"],
                        tags=tuple(item["tags"]),
                        bpm=item["bpm"],
                    )
                    for item in raw
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass

    entries: list[SoundEntry] = []
    for path in sorted(SAMPLES_DIR.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in AUDIO_EXTENSIONS:
            kind: Literal["audio", "drumsynth"] = "audio"
        elif ext == DRUMSYNTH_EXTENSION:
            kind = "drumsynth"
        else:
            continue

        rel = path.relative_to(SAMPLES_DIR)
        parts = rel.parts
        category = parts[0] if len(parts) > 1 else "misc"
        rel_no_ext = rel.with_suffix("").as_posix()
        tokens = tuple(
            tok
            for part in rel.with_suffix("").parts
            for tok in part.lower().replace("-", "_").replace(" ", "_").split("_")
            if tok
        )
        entries.append(
            SoundEntry(
                id=rel_no_ext,
                name=path.stem,
                category=category,
                kind=kind,
                path=path,
                tags=tokens,
                bpm=parse_bpm_from_name(path.stem),
            )
        )
    return tuple(entries)


def list_sample_categories() -> dict[str, int]:
    """Return mapping of category name -> entry count across bundled sounds."""
    counts: dict[str, int] = {}
    for entry in _scan_library():
        counts[entry.category] = counts.get(entry.category, 0) + 1
    return dict(sorted(counts.items()))


def list_samples(
    *,
    category: str | None = None,
    kind: Literal["audio", "drumsynth"] | None = None,
    query: str | None = None,
) -> list[SoundEntry]:
    """Search bundled audio samples and DrumSynth `.ds` patches."""
    q = query.strip().lower() if query else None
    results: list[SoundEntry] = []
    for entry in _scan_library():
        if category is not None and entry.category.lower() != category.lower():
            continue
        if kind is not None and entry.kind != kind:
            continue
        if q is not None:
            haystack = f"{entry.id.lower()} {entry.name.lower()} {' '.join(entry.tags)}"
            if q not in haystack:
                continue
        results.append(entry)
    return results


def resolve_sample(name_or_id: str) -> SoundEntry:
    """Resolve an Bundled sample by exact relative ID, stem, or unique substring."""
    key = name_or_id.strip().replace("\\", "/")
    for suffix in (".ogg", ".flac", ".wav", ".ds"):
        if key.lower().endswith(suffix):
            key = key[: -len(suffix)]
            break
    key_lower = key.lower()

    entries = _scan_library()
    # 1. Exact ID match (e.g. "drums/kick01" or "drumsynth/tr808/bd_808")
    for e in entries:
        if e.id.lower() == key_lower:
            return e
    # 2. Exact stem match
    stem_matches = [e for e in entries if e.name.lower() == key_lower]
    if len(stem_matches) == 1:
        return stem_matches[0]
    if len(stem_matches) > 1:
        # Prefer audio over drumsynth if ambiguous, else first sorted
        audio_first = [e for e in stem_matches if e.kind == "audio"]
        return audio_first[0] if audio_first else stem_matches[0]
    # 3. Substring match on ID
    if key_lower:
        sub_matches = [e for e in entries if key_lower in e.id.lower()]
        if len(sub_matches) == 1:
            return sub_matches[0]
        if len(sub_matches) > 1:
            preview_limit = 8
            shown = ", ".join(e.id for e in sub_matches[:preview_limit])
            more = (
                f" (and {len(sub_matches) - preview_limit} more)"
                if len(sub_matches) > preview_limit
                else ""
            )
            raise ValueError(
                f"Ambiguous bundled sample '{name_or_id}' matches {len(sub_matches)} sounds: "
                f"{shown}{more}. Pass a full sample ID or use list_samples(query={key!r})."
            )

    from vibewhl.theory._suggestions import close_matches

    id_matches = close_matches(key, (e.id for e in entries), n=3, cutoff=0.5)
    suggestions = list(id_matches)
    if "/" not in key and len(suggestions) < 3:
        stem_to_ids: dict[str, list[str]] = {}
        for e in entries:
            stem_to_ids.setdefault(e.name, []).append(e.id)
        for stem in close_matches(key, stem_to_ids, n=3, cutoff=0.5):
            for sample_id in stem_to_ids[stem]:
                if sample_id not in suggestions:
                    suggestions.append(sample_id)
                    if len(suggestions) >= 3:
                        break
            if len(suggestions) >= 3:
                break

    hint = (
        f" Did you mean: {', '.join(repr(s) for s in suggestions)}?"
        if suggestions
        else ""
    )
    raise KeyError(
        f"Bundled sample '{name_or_id}' not found.{hint} "
        f"Use list_samples(query=...) to browse {len(entries)} bundled sounds."
    )


def list_wavetables() -> list[str]:
    """Return names of bundled bandlimited wavetables (`moog`, `saw`, `sqr`, `tri`)."""
    if not WAVETABLES_DIR.exists():
        return []
    return sorted(p.stem for p in WAVETABLES_DIR.glob("*.bin"))


@lru_cache(maxsize=8)
def load_wavetable(name: str) -> tuple[np.ndarray, ...]:
    """Load an bandlimited mipmap wavetable (24 tables from 2 to 6144 samples).

    Returns a tuple of 24 float32 1D numpy arrays ordered from coarsest (len 2)
    to finest (len 6144), bandlimited mipmap tables.
    """
    base = WAVETABLES_DIR.resolve()
    path = (WAVETABLES_DIR / f"{name.lower()}.bin").resolve()
    if not path.is_relative_to(base) or not path.is_file():
        avail = ", ".join(list_wavetables())
        raise KeyError(f"Unknown bundled wavetable '{name}'. Available: {avail}")

    raw = path.read_bytes()
    expected_samples = sum(_MIPMAP_LENS)
    data = np.frombuffer(raw, dtype=">f8").astype(np.float32)
    if data.size != expected_samples:
        raise ValueError(
            f"Unexpected wavetable size in {path.name}: {data.size} != {expected_samples}"
        )

    tables: list[np.ndarray] = []
    offset = 0
    for length in _MIPMAP_LENS:
        tbl = data[offset : offset + length].copy()
        # Single-cycle tables must be zero-mean (the smallest built-in tables
        # shipped with up to +/-0.5 DC, audible as thumps at high pitches).
        tbl = (tbl - float(np.mean(tbl))).astype(np.float32)
        tables.append(tbl)
        offset += length
    return tuple(tables)
