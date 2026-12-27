"""Pure-Python SFZ v1/v2 multi-sample instrument engine.

Supports real-world orchestral, piano, guitar, bass, and drum SFZ libraries
(Salamander Grand Piano V3, Sonatina Symphonic Orchestra, VSCO 2 CE, Virtuosity Drums,
Karoryfer CC0 libraries) with zero external system binaries — strictly `soundfile` +
`soxr` + `scipy` + `numpy`.

Phase 4C capabilities:
- `PitchBendEvent` continuous pitch-bend resampling
- `cutoff` / `resonance` / `fil_type` filters + CC filter modulation (`cutoff_onccN` / `cutoff_ccN`)
- `group` / `off_by` / `off_mode` choke groups with click-free micro-fades
- Opt-in `trigger=release` key-off / damper release samples (`enable_release_triggers=True`)
- Velocity crossfade (`xfin_lovel`/`xfin_hivel`/`xfout_lovel`/`xfout_hivel`),
  `amp_velcurve_N`, and seeded randomization (`lorand`/`hirand`, `amp_random`)
- Microtonal `TuningSystem` support (`tuning=...`) + per-note `fine_pitch_cents`
"""

from __future__ import annotations

import copy
import math
import os
import re
import selectors
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
import soundfile as sf
import soxr

from vibewhl.assets import BUNDLED_SFZ_DIR
from vibewhl.core._asset_resolver import AssetReference, resolve_asset_path
from vibewhl.core._biquad import coeffs_to_sos, rbj_biquad_coeffs
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    adsr_envelope,
)
from vibewhl.core.dsp import rbj_section_coeffs as _rbj_section_coeffs
from vibewhl.core.dsp import timevarying_biquad_run as _timevarying_biquad_run
from vibewhl.core.errors import (
    AssetNotFoundError,
    DSPExecutionError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.params import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_note_expression_post,
    build_cc_curve,
    build_note_expression_curves,
    build_pitch_bend_curve,
)
from vibewhl.theory.harmony import note_to_midi

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

_HEADER_RE = re.compile(r"<(control|global|group|region|master|curve)>", re.IGNORECASE)
_OPCODE_RE = re.compile(r"([a-zA-Z0-9_$]+)\s*=")
_INCLUDE_RE = re.compile(r'#include\s+"([^"]+)"')
_AMP_VELCURVE_RE = re.compile(r"^amp_velcurve_(\d+)$")
_CUTOFF_CC_RE = re.compile(r"^cutoff_(?:on)?cc(\d+)$")

_MAX_SFZ_INCLUDE_DEPTH = 16
_MAX_SFZ_INCLUDES = 256
_MAX_SFZ_EXPANDED_CHARS = 4 * 1024 * 1024

_SFZ_SAMPLE_CACHE_MAXSIZE = 256
_SFZ_SAMPLE_CACHE_MAX_BYTES = (
    max(16, int(os.environ.get("VIBEWHL_SFZ_SAMPLE_CACHE_MB", "192"))) * 1024 * 1024
)
_SFZ_SAMPLE_CACHE: OrderedDict[tuple[Path, int], tuple[np.ndarray, int]] = OrderedDict()
_SFZ_SAMPLE_CACHE_BYTES = 0
_SFZ_SAMPLE_CACHE_LOCK = threading.Lock()

_SFZ_PITCHED_CACHE_MAXSIZE = 512
_SFZ_PITCHED_CACHE_MAX_BYTES = (
    max(16, int(os.environ.get("VIBEWHL_SFZ_PITCHED_CACHE_MB", "192"))) * 1024 * 1024
)
_SFZ_PITCHED_CACHE: OrderedDict[tuple[Path, int, int, float], np.ndarray] = (
    OrderedDict()
)
_SFZ_PITCHED_CACHE_BYTES = 0
_SFZ_PITCHED_CACHE_LOCK = threading.Lock()

_SFZ_FFMPEG_TIMEOUT_S: float = 30.0
_SFZ_FFMPEG_MAX_DECODED_BYTES: int = 64 * 1024 * 1024


def _decode_sfz_sample_with_ffmpeg(
    ffmpeg_bin: str,
    safe_input_arg: str,
    resolved_sample: Path,
    *,
    timeout_s: float | None = None,
    max_decoded_bytes: int | None = None,
) -> bytes:
    """Decode an SFZ audio sample via ffmpeg with strict wall-clock timeout and byte cap."""
    limit_s = _SFZ_FFMPEG_TIMEOUT_S if timeout_s is None else float(timeout_s)
    limit_bytes = (
        _SFZ_FFMPEG_MAX_DECODED_BYTES
        if max_decoded_bytes is None
        else int(max_decoded_bytes)
    )
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        safe_input_arg,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "pipe:1",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    chunks: list[bytes] = []
    total_bytes = 0
    deadline = time.monotonic() + limit_s
    sel = selectors.DefaultSelector()
    try:
        stdout = proc.stdout
        if stdout is None:
            raise DSPExecutionError(
                f"ffmpeg stdout pipe unavailable while decoding SFZ sample '{resolved_sample}'."
            )
        fd = stdout.fileno()
        sel.register(fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise DSPExecutionError(
                    f"ffmpeg decoding timed out after {limit_s:.1f}s for SFZ sample '{resolved_sample}'."
                )
            events = sel.select(timeout=remaining)
            if not events:
                raise DSPExecutionError(
                    f"ffmpeg decoding timed out after {limit_s:.1f}s for SFZ sample '{resolved_sample}'."
                )
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > limit_bytes:
                raise DSPExecutionError(
                    f"ffmpeg decoded output for SFZ sample '{resolved_sample}' exceeded "
                    f"maximum size limit ({limit_bytes} bytes)."
                )
            chunks.append(chunk)

        remaining = max(0.05, deadline - time.monotonic())
        try:
            returncode = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            raise DSPExecutionError(
                f"ffmpeg decoding timed out after {limit_s:.1f}s for SFZ sample '{resolved_sample}'."
            ) from None
        if returncode != 0:
            raise DSPExecutionError(
                f"ffmpeg exited with status {returncode} while decoding SFZ sample '{resolved_sample}'."
            )
        return b"".join(chunks)
    finally:
        sel.close()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def clear_sfz_caches() -> None:
    """Evict all cached SFZ raw and pitch-shifted sample arrays to reclaim RAM."""
    global _SFZ_SAMPLE_CACHE_BYTES, _SFZ_PITCHED_CACHE_BYTES
    with _SFZ_SAMPLE_CACHE_LOCK:
        _SFZ_SAMPLE_CACHE.clear()
        _SFZ_SAMPLE_CACHE_BYTES = 0
    with _SFZ_PITCHED_CACHE_LOCK:
        _SFZ_PITCHED_CACHE.clear()
        _SFZ_PITCHED_CACHE_BYTES = 0


def _sfz_sample_cache_put(
    cache_key: tuple[Path, int], stereo: np.ndarray, orig_sr: int
) -> None:
    global _SFZ_SAMPLE_CACHE_BYTES
    nbytes = int(stereo.nbytes)
    with _SFZ_SAMPLE_CACHE_LOCK:
        prev = _SFZ_SAMPLE_CACHE.pop(cache_key, None)
        if prev is not None:
            _SFZ_SAMPLE_CACHE_BYTES = max(
                0, _SFZ_SAMPLE_CACHE_BYTES - int(prev[0].nbytes)
            )
        if nbytes > _SFZ_SAMPLE_CACHE_MAX_BYTES:
            return
        _SFZ_SAMPLE_CACHE[cache_key] = (stereo, orig_sr)
        _SFZ_SAMPLE_CACHE_BYTES += nbytes
        _SFZ_SAMPLE_CACHE.move_to_end(cache_key)
        while _SFZ_SAMPLE_CACHE and (
            len(_SFZ_SAMPLE_CACHE) > _SFZ_SAMPLE_CACHE_MAXSIZE
            or _SFZ_SAMPLE_CACHE_BYTES > _SFZ_SAMPLE_CACHE_MAX_BYTES
        ):
            _, (evicted, _) = _SFZ_SAMPLE_CACHE.popitem(last=False)
            _SFZ_SAMPLE_CACHE_BYTES = max(
                0, _SFZ_SAMPLE_CACHE_BYTES - int(evicted.nbytes)
            )


def _sfz_pitched_cache_put(
    global_pkey: tuple[Path, int, int, float], pitched: np.ndarray
) -> None:
    global _SFZ_PITCHED_CACHE_BYTES
    nbytes = int(pitched.nbytes)
    with _SFZ_PITCHED_CACHE_LOCK:
        prev = _SFZ_PITCHED_CACHE.pop(global_pkey, None)
        if prev is not None:
            _SFZ_PITCHED_CACHE_BYTES = max(
                0, _SFZ_PITCHED_CACHE_BYTES - int(prev.nbytes)
            )
        if nbytes > _SFZ_PITCHED_CACHE_MAX_BYTES:
            return
        _SFZ_PITCHED_CACHE[global_pkey] = pitched
        _SFZ_PITCHED_CACHE_BYTES += nbytes
        _SFZ_PITCHED_CACHE.move_to_end(global_pkey)
        while _SFZ_PITCHED_CACHE and (
            len(_SFZ_PITCHED_CACHE) > _SFZ_PITCHED_CACHE_MAXSIZE
            or _SFZ_PITCHED_CACHE_BYTES > _SFZ_PITCHED_CACHE_MAX_BYTES
        ):
            _, evicted = _SFZ_PITCHED_CACHE.popitem(last=False)
            _SFZ_PITCHED_CACHE_BYTES = max(
                0, _SFZ_PITCHED_CACHE_BYTES - int(evicted.nbytes)
            )


def _parse_sfz_note(val: str) -> int:
    s = val.strip()
    if s.lstrip("-").isdigit():
        return int(np.clip(int(s), 0, 127))
    # SFZ uses standard note names like c4, f#3, bb2, C0 (case-insensitive)
    return note_to_midi(s[0].upper() + s[1:])


@dataclass
class SFZRegion:
    """A single parsed `<region>` inside an SFZ instrument."""

    sample: Path
    lokey: int = 0
    hikey: int = 127
    pitch_keycenter: int = 60
    lovel: int = 0
    hivel: int = 127
    seq_length: int = 1
    seq_position: int = 1
    volume_db: float = 0.0
    pan: float = 0.0  # -100..+100
    width: float = 100.0  # -100..+100 stereo width (%)
    tune_cents: float = 0.0
    transpose: int = 0
    amp_veltrack: float = 100.0
    amp_veltrack_explicit: bool = False
    ampeg_attack: float = 0.005
    ampeg_decay: float = 0.0
    ampeg_sustain: float = 100.0  # 0..100 %
    ampeg_release: float = 0.35
    loop_mode: str = "no_loop"
    loop_start: int | None = None
    loop_end: int | None = None
    offset: int = 0
    trigger: str = "attack"
    sw_lokey: int | None = None
    sw_hikey: int | None = None
    sw_last: int | None = None
    sw_default: int | None = None
    xfin_locc1: int = 0
    xfin_hicc1: int = 0
    xfout_locc1: int = 127
    xfout_hicc1: int = 127
    # Phase 4C opcodes: choke groups, filters, velocity crossfades, randomization, release decay
    group: int | None = None
    off_by: int | None = None
    off_mode: str = "fast"
    cutoff: float | None = None
    resonance: float = 0.0  # dB (0..40)
    fil_type: str = "lpf_2p"
    fil_keytrack: float = 0.0  # cents per semitone from fil_keycenter
    fil_keycenter: int = 60
    fil_veltrack: float = 0.0  # cents at velocity 127
    fileg_attack: float = 0.0
    fileg_decay: float = 0.0
    fileg_sustain: float = 100.0  # 0..100 %
    fileg_release: float = 0.0
    fileg_depth: float = 0.0  # cents
    cutoff_cc: dict[int, float] = field(default_factory=dict)  # {cc_num: cents}
    xfin_lovel: int = 0
    xfin_hivel: int = 0
    xfout_lovel: int = 127
    xfout_hivel: int = 127
    xf_velcurve: str = "power"  # "power" (equal-power sqrt) or "gain" (linear)
    xf_cccurve: str = "power"  # "power" (equal-power sqrt) or "gain" (linear)
    amp_velcurve: dict[int, float] = field(default_factory=dict)
    lorand: float = 0.0
    hirand: float = 1.0
    amp_random: float = 0.0  # dB
    rt_decay: float = 0.0  # dB per second for release triggers
    # LFO modulation opcodes
    pitchlfo_freq: float = 0.0  # Hz
    pitchlfo_depth: float = 0.0  # cents
    pitchlfo_delay: float = 0.0  # seconds
    pitchlfo_fade: float = 0.0  # seconds
    amplfo_freq: float = 0.0  # Hz
    amplfo_depth: float = 0.0  # dB
    amplfo_delay: float = 0.0  # seconds
    amplfo_fade: float = 0.0  # seconds
    fillfo_freq: float = 0.0  # Hz
    fillfo_depth: float = 0.0  # cents
    fillfo_delay: float = 0.0  # seconds
    fillfo_fade: float = 0.0  # seconds


def _is_absolute_sfz_path(raw_rel: str) -> bool:
    """Return True if an SFZ relative path string is absolute or drive-qualified."""
    norm = raw_rel.replace("\\", "/")
    win = PureWindowsPath(norm)
    return PurePosixPath(norm).is_absolute() or win.is_absolute() or bool(win.drive)


def _resolve_within_root(base_dir: Path, raw_rel: str, allowed_root: Path) -> Path:
    """Resolve an SFZ-relative path and enforce containment within `allowed_root`."""
    norm = raw_rel.replace("\\", "/")
    if _is_absolute_sfz_path(norm):
        raise ParameterValidationError(
            f"SFZ path '{raw_rel}' must be relative to the soundbank root '{allowed_root}'"
        )
    root = allowed_root.resolve()
    candidate = (base_dir / norm).resolve()
    if not candidate.is_relative_to(root):
        raise ParameterValidationError(
            f"SFZ path '{raw_rel}' escapes allowed root '{root}'"
        )
    return candidate


def _default_allowed_root(sfz_path: Path, root_dir: str | Path | None = None) -> Path:
    """Determine the allowed containment root for an SFZ file."""
    resolved_sfz = sfz_path.expanduser().resolve()
    if root_dir is not None:
        allowed_root = Path(root_dir).expanduser().resolve()
        if not resolved_sfz.is_relative_to(allowed_root):
            raise ParameterValidationError(
                f"SFZ file '{resolved_sfz}' escapes allowed root '{allowed_root}'"
            )
        return allowed_root
    bundled_sfz = BUNDLED_SFZ_DIR.resolve()
    if resolved_sfz.is_relative_to(bundled_sfz):
        return bundled_sfz.parent.resolve()
    return resolved_sfz.parent.resolve()


@dataclass
class _SFZExpansionBudget:
    """Shared mutable preprocessor limits across recursive `#include` calls."""

    remaining_includes: int = _MAX_SFZ_INCLUDES
    remaining_chars: int = _MAX_SFZ_EXPANDED_CHARS


def _expand_sfz_text(
    sfz_path: Path,
    root_dir: Path,
    defines: dict[str, str],
    stack: tuple[Path, ...] = (),
    budget: _SFZExpansionBudget | None = None,
    *,
    allowed_root: Path | None = None,
) -> str:
    """Recursively expand `#define` and inline/standalone `#include` directives."""
    if budget is None:
        budget = _SFZExpansionBudget()
    resolved = sfz_path.resolve()
    effective_root = (
        allowed_root.resolve() if allowed_root is not None else root_dir.resolve()
    )
    if not resolved.is_relative_to(effective_root):
        raise ParameterValidationError(
            f"SFZ include '{sfz_path}' escapes allowed root '{effective_root}'"
        )
    if resolved in stack:
        return ""
    if len(stack) >= _MAX_SFZ_INCLUDE_DEPTH:
        raise ParameterValidationError(
            f"SFZ preprocessor exceeded maximum #include depth ({_MAX_SFZ_INCLUDE_DEPTH}) "
            f"while including {resolved.name!r}"
        )
    next_stack = (*stack, resolved)
    if resolved.stat().st_size > budget.remaining_chars:
        raise ParameterValidationError(
            f"SFZ preprocessor exceeded maximum expanded size ({_MAX_SFZ_EXPANDED_CHARS} chars) "
            f"while reading {resolved.name!r}"
        )
    text = resolved.read_text(encoding="utf-8", errors="replace")
    if len(text) > budget.remaining_chars:
        raise ParameterValidationError(
            f"SFZ preprocessor exceeded maximum expanded size ({_MAX_SFZ_EXPANDED_CHARS} chars) "
            f"while reading {resolved.name!r}"
        )

    out_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#define"):
            parts = line.split(None, 2)
            if len(parts) == 3:
                defines[parts[1]] = parts[2]
            continue

        # Substitute #define variables (longest key first to avoid prefix collisions)
        if defines:
            for k in sorted(defines, key=len, reverse=True):
                count = line.count(k)
                if count:
                    val = defines[k]
                    projected_len = len(line) + count * (len(val) - len(k))
                    if projected_len > budget.remaining_chars:
                        raise ParameterValidationError(
                            f"SFZ preprocessor exceeded maximum expanded size "
                            f"({_MAX_SFZ_EXPANDED_CHARS} chars) during #define expansion"
                        )
                    line = line.replace(k, val)

        # Expand one or more inline `#include "..."` directives on the same line
        included_chars = 0
        if "#include" in line:

            def _repl(match: re.Match[str]) -> str:
                nonlocal included_chars
                raw_rel = match.group(1)
                # SFZ spec resolves #include relative to root SFZ dir first, then current file dir
                cand: Path | None = None
                first_err: ValueError | None = None
                try:
                    cand = _resolve_within_root(root_dir, raw_rel, effective_root)
                except ValueError as exc:
                    first_err = exc

                if cand is None or not cand.exists():
                    try:
                        alt = _resolve_within_root(
                            resolved.parent, raw_rel, effective_root
                        )
                    except ValueError:
                        if first_err is not None:
                            raise first_err from None
                        raise
                    if alt.exists():
                        cand = alt
                    elif first_err is not None:
                        raise first_err

                if cand is not None and cand.exists():
                    from vibewhl.core._hooks import get_asset_resolver_handlers

                    _, record_trace, _ = get_asset_resolver_handlers()
                    record_trace(
                        raw_rel,
                        cand,
                        asset_type="sfz_include",
                        status="ok",
                        source_surface="SFZInstrument",
                    )
                    if budget.remaining_includes <= 0:
                        raise ParameterValidationError(
                            f"SFZ preprocessor exceeded maximum #include count "
                            f"({_MAX_SFZ_INCLUDES})"
                        )
                    budget.remaining_includes -= 1
                    expanded = _expand_sfz_text(
                        cand,
                        root_dir,
                        defines,
                        next_stack,
                        budget,
                        allowed_root=effective_root,
                    )
                    included_chars += len(expanded)
                    return "\n" + expanded + "\n"
                from vibewhl.core._hooks import get_asset_resolver_handlers

                _, record_trace, _ = get_asset_resolver_handlers()
                record_trace(
                    raw_rel,
                    None,
                    asset_type="sfz_include",
                    status="missing",
                    source_surface="SFZInstrument",
                )
                return ""

            line = _INCLUDE_RE.sub(_repl, line)

        added_chars = len(line) - included_chars + (1 if out_lines else 0)
        if added_chars > budget.remaining_chars:
            raise ParameterValidationError(
                f"SFZ preprocessor exceeded maximum expanded size "
                f"({_MAX_SFZ_EXPANDED_CHARS} chars)"
            )
        budget.remaining_chars -= added_chars
        out_lines.append(line)
    return "\n".join(out_lines)


def _extract_opcodes(block: str) -> dict[str, str]:
    matches = list(_OPCODE_RE.finditer(block))
    opcodes: dict[str, str] = {}
    for idx, m in enumerate(matches):
        key = m.group(1).lower()
        m_cc = _CUTOFF_CC_RE.match(key)
        if m_cc:
            key = f"cutoff_cc{m_cc.group(1)}"
        val_start = m.end()
        val_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(block)
        opcodes[key] = block[val_start:val_end].strip()
    return opcodes


def parse_sfz(
    sfz_path: str | Path, root_dir: str | Path | None = None
) -> list[SFZRegion]:
    """Parse an `.sfz` file into a list of resolved `SFZRegion` records."""
    path = Path(sfz_path).expanduser().resolve()
    if not path.exists():
        raise AssetNotFoundError(f"SFZ file not found: {path}")

    allowed_root = _default_allowed_root(path, root_dir)
    defines: dict[str, str] = {}
    content = _expand_sfz_text(path, path.parent, defines, allowed_root=allowed_root)
    headers = list(_HEADER_RE.finditer(content))
    if not headers:
        return []

    default_path = ""
    global_ops: dict[str, str] = {}
    master_ops: dict[str, str] = {}
    group_ops: dict[str, str] = {}
    regions: list[SFZRegion] = []

    for i, m in enumerate(headers):
        tag = m.group(1).lower()
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(content)
        ops = _extract_opcodes(content[start:end])

        if tag == "control":
            if "default_path" in ops:
                raw_default_path = ops["default_path"]
                default_path = raw_default_path.replace("\\", "/")
                if default_path:
                    resolved_dp = _resolve_within_root(
                        path.parent, default_path, allowed_root
                    )
                    from vibewhl.core._hooks import get_asset_resolver_handlers

                    _, record_trace, _ = get_asset_resolver_handlers()
                    record_trace(
                        default_path,
                        resolved_dp if resolved_dp.exists() else None,
                        asset_type="sfz_default_path",
                        status="ok" if resolved_dp.exists() else "missing",
                        source_surface="SFZInstrument",
                    )
        elif tag == "global":
            global_ops = ops
            master_ops = {}
            group_ops = {}
        elif tag == "master":
            master_ops = ops
            group_ops = {}
        elif tag == "group":
            group_ops = ops
        elif tag == "region":
            merged = {**global_ops, **master_ops, **group_ops, **ops}
            sample_rel = merged.get("sample", "").replace("\\", "/")
            if not sample_rel or sample_rel.startswith("*"):
                continue
            if _is_absolute_sfz_path(sample_rel):
                raise ParameterValidationError(
                    f"SFZ sample path '{sample_rel}' must be relative to the soundbank root '{allowed_root}'"
                )
            combined_rel = (
                f"{default_path}/{sample_rel}" if default_path else sample_rel
            )
            sample_path = _resolve_within_root(path.parent, combined_rel, allowed_root)
            from vibewhl.core._hooks import get_asset_resolver_handlers

            _, record_trace, _ = get_asset_resolver_handlers()
            record_trace(
                combined_rel,
                sample_path if sample_path.is_file() else None,
                asset_type="sfz_sample",
                status="ok" if sample_path.is_file() else "missing",
                source_surface="SFZInstrument",
            )

            # Skip pedal/CC-triggered non-note noise regions (e.g. locc64 / pedal noise)
            if "on_locc64" in merged or "on_hicc64" in merged:
                continue

            if "key" in merged:
                k = _parse_sfz_note(merged["key"])
                lokey = hikey = pitch_kc = k
            else:
                lokey = _parse_sfz_note(merged["lokey"]) if "lokey" in merged else 0
                hikey = _parse_sfz_note(merged["hikey"]) if "hikey" in merged else 127
                pitch_kc = (
                    _parse_sfz_note(merged["pitch_keycenter"])
                    if "pitch_keycenter" in merged
                    else lokey
                )

            def _safe_float(
                key: str, default: float, ops_map: dict[str, str] = merged
            ) -> float:
                v = ops_map.get(key)
                if v is None:
                    return default
                try:
                    fv = float(v)
                except ValueError:
                    return default
                return fv if math.isfinite(fv) else default

            def _safe_int(
                key: str, default: int, ops_map: dict[str, str] = merged
            ) -> int:
                v = ops_map.get(key)
                if v is None:
                    return default
                try:
                    fv = float(v)
                except ValueError:
                    return default
                return int(fv) if math.isfinite(fv) else default

            def _opt_int(key: str, ops_map: dict[str, str] = merged) -> int | None:
                v = ops_map.get(key)
                if v is None:
                    return None
                try:
                    fv = float(v)
                except ValueError:
                    return None
                return int(fv) if math.isfinite(fv) else None

            def _opt_float(key: str, ops_map: dict[str, str] = merged) -> float | None:
                v = ops_map.get(key)
                if v is None:
                    return None
                try:
                    fv = float(v)
                except ValueError:
                    return None
                return fv if math.isfinite(fv) else None

            amp_velcurve: dict[int, float] = {}
            cutoff_cc: dict[int, float] = {}
            for k_op, v_op in merged.items():
                m_vc = _AMP_VELCURVE_RE.match(k_op)
                if m_vc:
                    try:
                        fv = float(v_op)
                        if math.isfinite(fv):
                            amp_velcurve[int(m_vc.group(1))] = float(
                                np.clip(fv, 0.0, 1.0)
                            )
                    except ValueError:
                        pass
                m_cc = _CUTOFF_CC_RE.match(k_op)
                if m_cc:
                    try:
                        fv = float(v_op)
                        if math.isfinite(fv):
                            cutoff_cc[int(m_cc.group(1))] = fv
                    except ValueError:
                        pass

            regions.append(
                SFZRegion(
                    sample=sample_path,
                    lokey=lokey,
                    hikey=hikey,
                    pitch_keycenter=pitch_kc,
                    lovel=_safe_int("lovel", 0),
                    hivel=_safe_int("hivel", 127),
                    seq_length=max(1, _safe_int("seq_length", 1)),
                    seq_position=max(1, _safe_int("seq_position", 1)),
                    volume_db=_safe_float("volume", 0.0),
                    pan=_safe_float("pan", 0.0),
                    width=float(np.clip(_safe_float("width", 100.0), -100.0, 100.0)),
                    tune_cents=_safe_float("tune", 0.0),
                    transpose=_safe_int("transpose", 0),
                    amp_veltrack=_safe_float("amp_veltrack", 100.0),
                    amp_veltrack_explicit="amp_veltrack" in merged,
                    ampeg_attack=max(0.001, _safe_float("ampeg_attack", 0.005)),
                    ampeg_decay=max(0.0, _safe_float("ampeg_decay", 0.0)),
                    ampeg_sustain=float(
                        np.clip(_safe_float("ampeg_sustain", 100.0), 0.0, 100.0)
                    ),
                    ampeg_release=max(0.005, _safe_float("ampeg_release", 0.35)),
                    loop_mode=merged.get("loop_mode", "no_loop").lower(),
                    loop_start=_opt_int("loop_start"),
                    loop_end=_opt_int("loop_end"),
                    offset=_safe_int("offset", 0),
                    trigger=merged.get("trigger", "attack").lower(),
                    sw_lokey=_parse_sfz_note(merged["sw_lokey"])
                    if "sw_lokey" in merged
                    else None,
                    sw_hikey=_parse_sfz_note(merged["sw_hikey"])
                    if "sw_hikey" in merged
                    else None,
                    sw_last=_parse_sfz_note(merged["sw_last"])
                    if "sw_last" in merged
                    else None,
                    sw_default=_parse_sfz_note(merged["sw_default"])
                    if "sw_default" in merged
                    else None,
                    xfin_locc1=_safe_int("xfin_locc1", 0),
                    xfin_hicc1=_safe_int("xfin_hicc1", 0),
                    xfout_locc1=_safe_int("xfout_locc1", 127),
                    xfout_hicc1=_safe_int("xfout_hicc1", 127),
                    group=_opt_int("group"),
                    off_by=_opt_int("off_by"),
                    off_mode=merged.get("off_mode", "fast").lower(),
                    cutoff=_opt_float("cutoff"),
                    resonance=max(0.0, _safe_float("resonance", 0.0)),
                    fil_type=merged.get("fil_type", "lpf_2p").lower(),
                    fil_keytrack=_safe_float(
                        "fil_keytrack", _safe_float("keytrack", 0.0)
                    ),
                    fil_keycenter=_parse_sfz_note(merged["fil_keycenter"])
                    if "fil_keycenter" in merged
                    else 60,
                    fil_veltrack=_safe_float("fil_veltrack", 0.0),
                    fileg_attack=max(0.0, _safe_float("fileg_attack", 0.0)),
                    fileg_decay=max(0.0, _safe_float("fileg_decay", 0.0)),
                    fileg_sustain=float(
                        np.clip(_safe_float("fileg_sustain", 100.0), 0.0, 100.0)
                    ),
                    fileg_release=max(0.0, _safe_float("fileg_release", 0.0)),
                    fileg_depth=_safe_float("fileg_depth", 0.0),
                    cutoff_cc=cutoff_cc,
                    xfin_lovel=_safe_int("xfin_lovel", 0),
                    xfin_hivel=_safe_int("xfin_hivel", 0),
                    xfout_lovel=_safe_int("xfout_lovel", 127),
                    xfout_hivel=_safe_int("xfout_hivel", 127),
                    xf_velcurve=merged.get("xf_velcurve", "power").lower(),
                    xf_cccurve=merged.get("xf_cccurve", "power").lower(),
                    amp_velcurve=amp_velcurve,
                    lorand=float(np.clip(_safe_float("lorand", 0.0), 0.0, 1.0)),
                    hirand=float(np.clip(_safe_float("hirand", 1.0), 0.0, 1.0)),
                    amp_random=max(0.0, _safe_float("amp_random", 0.0)),
                    rt_decay=max(0.0, _safe_float("rt_decay", 0.0)),
                    pitchlfo_freq=max(0.0, _safe_float("pitchlfo_freq", 0.0)),
                    pitchlfo_depth=_safe_float("pitchlfo_depth", 0.0),
                    pitchlfo_delay=max(0.0, _safe_float("pitchlfo_delay", 0.0)),
                    pitchlfo_fade=max(0.0, _safe_float("pitchlfo_fade", 0.0)),
                    amplfo_freq=max(0.0, _safe_float("amplfo_freq", 0.0)),
                    amplfo_depth=_safe_float("amplfo_depth", 0.0),
                    amplfo_delay=max(0.0, _safe_float("amplfo_delay", 0.0)),
                    amplfo_fade=max(0.0, _safe_float("amplfo_fade", 0.0)),
                    fillfo_freq=max(0.0, _safe_float("fillfo_freq", 0.0)),
                    fillfo_depth=_safe_float("fillfo_depth", 0.0),
                    fillfo_delay=max(0.0, _safe_float("fillfo_delay", 0.0)),
                    fillfo_fade=max(0.0, _safe_float("fillfo_fade", 0.0)),
                )
            )
    return regions


def _apply_pitch_bend_resample(
    stereo: np.ndarray, pb_semitones: np.ndarray, out_len: int
) -> np.ndarray:
    """Thin wrapper delegating to shared ``vibewhl.core.dsp.apply_pitch_bend_resample``."""
    from vibewhl.core.dsp import apply_pitch_bend_resample

    n_req = min(out_len, pb_semitones.size)
    if stereo.shape[1] < 2 or n_req <= 0:
        return stereo[:, : max(0, n_req)].copy()
    return apply_pitch_bend_resample(stereo, pb_semitones[:n_req], n_req)


def _design_sfz_biquad(
    fil_type: str, cutoff_hz: float, resonance_db: float
) -> np.ndarray:
    """Design a stable RBJ/Butterworth SOS filter for SFZ `fil_type`, `cutoff`, and `resonance`."""
    ft = fil_type.lower()
    if ft in ("lpf_1p", "hpf_1p"):
        from scipy import signal

        fc = float(np.clip(cutoff_hz, 25.0, SAMPLE_RATE * 0.45))
        btype = "highpass" if ft == "hpf_1p" else "lowpass"
        return signal.butter(1, fc, btype=btype, fs=SAMPLE_RATE, output="sos")

    q = 0.7071 * (10.0 ** (max(0.0, resonance_db) / 20.0))
    filter_type: Literal["lowpass", "highpass", "bandpass", "notch"]
    if ft in ("hpf_2p", "hpf_4p"):
        filter_type, sections = "highpass", 2 if ft == "hpf_4p" else 1
    elif ft == "bpf_2p":
        filter_type, sections = "bandpass", 1
    elif ft == "brf_2p":
        filter_type, sections = "notch", 1
    else:
        filter_type, sections = "lowpass", 2 if ft == "lpf_4p" else 1
    return coeffs_to_sos(
        rbj_biquad_coeffs(
            filter_type, cutoff_hz, q=q, fc_min=25.0, q_min=0.5, q_max=12.0
        ),
        sections=sections,
    )


_SFZ_FILTER_SPEC: dict[str, tuple[int, int]] = {
    "lpf_1p": (3, 1),
    "hpf_1p": (4, 1),
    "lpf_2p": (0, 1),
    "lpf_4p": (0, 2),
    "hpf_2p": (1, 1),
    "hpf_4p": (1, 2),
    "bpf_2p": (2, 1),
    "brf_2p": (5, 1),
}


def _apply_sfz_filter(
    seg: np.ndarray,
    *,
    fil_type: str,
    cutoff_hz: float,
    resonance_db: float,
    cutoff_curve_hz: np.ndarray | None = None,
) -> np.ndarray:
    """Apply static or per-sample time-varying SFZ filter to stereo `(2, N)` segment."""
    if seg.shape[1] == 0:
        return seg
    if (
        cutoff_curve_hz is None
        or cutoff_curve_hz.size == 0
        or (float(np.max(cutoff_curve_hz) - np.min(cutoff_curve_hz)) < 1.0)
    ):
        from scipy import signal

        fc = (
            float(cutoff_curve_hz[0])
            if cutoff_curve_hz is not None and cutoff_curve_hz.size > 0
            else cutoff_hz
        )
        sos = _design_sfz_biquad(fil_type, fc, resonance_db)
        return signal.sosfilt(sos, seg, axis=1).astype(np.float32)

    n = seg.shape[1]
    fc_curve = np.asarray(cutoff_curve_hz, dtype=np.float64).reshape(-1)
    if fc_curve.size < n:
        fc_curve = np.pad(fc_curve, (0, n - fc_curve.size), mode="edge")
    elif fc_curve.size > n:
        fc_curve = fc_curve[:n]
    fc_curve = np.clip(fc_curve, 25.0, SAMPLE_RATE * 0.45)
    q_val = float(
        np.clip(0.7071 * (10.0 ** (max(0.0, resonance_db) / 20.0)), 0.5, 12.0)
    )

    kind, nsec = _SFZ_FILTER_SPEC.get(fil_type.lower(), (0, 1))
    b0, b1, b2, a1, a2 = _rbj_section_coeffs(fc_curve, kind, q_val)
    if nsec == 2:
        stacked = (
            np.vstack([b0, b0]),
            np.vstack([b1, b1]),
            np.vstack([b2, b2]),
            np.vstack([a1, a1]),
            np.vstack([a2, a2]),
        )
    else:
        stacked = (
            b0[np.newaxis, :],
            b1[np.newaxis, :],
            b2[np.newaxis, :],
            a1[np.newaxis, :],
            a2[np.newaxis, :],
        )
    return _timevarying_biquad_run(seg, stacked).astype(np.float32)


def _eval_amp_velcurve(vel: int, velcurve: dict[int, float]) -> float:
    """Interpolate SFZ `amp_velcurve_N` points (0->0.0, 127->1.0 anchored unless overridden)."""
    pts = {0: 0.0, 127: 1.0, **velcurve}
    xs = sorted(pts)
    ys = [pts[x] for x in xs]
    return float(np.interp(float(vel), xs, ys))


def _adsr_envelope(
    hold_samples: int,
    release_samples: int,
    *,
    attack_s: float,
    decay_s: float,
    sustain_pct: float,
) -> np.ndarray:
    return adsr_envelope(
        hold_samples + release_samples,
        hold_samples,
        attack_s=attack_s,
        decay_s=decay_s,
        sustain=sustain_pct / 100.0,
        release_samples=release_samples,
        decay_curve="linear",
        release_curve="power",
        min_decay_samples=0,
    )


def _filter_eg_envelope(
    hold_samples: int,
    release_samples: int,
    *,
    attack_s: float,
    decay_s: float,
    sustain_pct: float,
    release_s: float,
) -> np.ndarray:
    """Compute a 0..1 filter envelope (linear attack, exponential-like decay, sustain, release)."""
    total = hold_samples + release_samples
    if total <= 0:
        return np.zeros(0, dtype=np.float64)
    sus = float(np.clip(sustain_pct / 100.0, 0.0, 1.0))
    env = np.full(total, sus, dtype=np.float64)

    att = min(hold_samples, round(max(0.0, attack_s) * SAMPLE_RATE))
    dec = min(max(0, hold_samples - att), round(max(0.0, decay_s) * SAMPLE_RATE))

    if att > 0:
        env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float64)
    if dec > 0:
        t_norm = np.linspace(0.0, 1.0, dec, dtype=np.float64)
        # Smooth exponential-like decay from 1.0 -> sus
        exp_curve = (np.exp(-4.0 * t_norm) - np.exp(-4.0)) / (1.0 - np.exp(-4.0))
        env[att : att + dec] = sus + (1.0 - sus) * exp_curve
    elif att == 0 and hold_samples > 0 and sustain_pct >= 100.0:
        env[:hold_samples] = 1.0
    if att + dec < hold_samples:
        env[att + dec : hold_samples] = sus

    if release_samples > 0:
        rel_start = float(env[hold_samples - 1]) if hold_samples > 0 else sus
        if release_s > 0.0:
            rel_n = min(release_samples, max(1, round(release_s * SAMPLE_RATE)))
            t_rel = np.linspace(0.0, 1.0, rel_n, dtype=np.float64)
            env[hold_samples : hold_samples + rel_n] = rel_start * np.power(
                1.0 - t_rel, 1.5
            )
            if rel_n < release_samples:
                env[hold_samples + rel_n :] = 0.0
        else:
            env[hold_samples:] = rel_start
    return env


def _lfo_curve(
    n_samples: int,
    *,
    freq_hz: float,
    delay_s: float = 0.0,
    fade_s: float = 0.0,
) -> np.ndarray:
    """Compute a sine LFO curve in [-1, 1] with optional delay and linear fade-in."""
    if n_samples <= 0 or freq_hz <= 0.0:
        return np.zeros(max(0, n_samples), dtype=np.float64)
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLE_RATE)
    delay = max(0.0, float(delay_s))
    fade = max(0.0, float(fade_s))
    active_t = np.maximum(0.0, t - delay)
    wave = np.sin(2.0 * np.pi * float(freq_hz) * active_t)
    if delay > 0.0:
        wave = np.where(t >= delay, wave, 0.0)
    if fade > 0.0:
        ramp = np.clip((t - delay) / fade, 0.0, 1.0)
        wave = wave * ramp
    return wave


def _normalize_stereo_array(buf: AudioBuffer | np.ndarray) -> np.ndarray:
    """Convert an AudioBuffer or numpy array into canonical `(2, N)` float32."""
    if isinstance(buf, AudioBuffer):
        return np.ascontiguousarray(buf.data, dtype=np.float32)
    arr = np.asarray(buf, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(np.vstack([arr, arr]), dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.shape[1] == 2:
            return np.ascontiguousarray(arr.T, dtype=np.float32)
        if arr.shape[0] == 1:
            return np.ascontiguousarray(np.vstack([arr[0], arr[0]]), dtype=np.float32)
        if arr.shape[1] == 1:
            return np.ascontiguousarray(
                np.vstack([arr[:, 0], arr[:, 0]]), dtype=np.float32
            )
    raise ParameterValidationError(
        f"Expected AudioBuffer or 1D/2D stereo/mono ndarray, got shape {arr.shape}"
    )


@dataclass
class SFZInstrument(ExpressiveInstrumentMixin):
    """Pure-Python multi-sample SFZ renderer supporting velocity layers, round-robin, choke groups, filters, LFOs, pitch bend, and microtonal tuning."""

    sfz_path: Path
    root_dir: Path = field(init=False)
    regions: list[SFZRegion] = field(default_factory=list)
    gain: float = 0.85
    tail_seconds: float = 0.8
    active_keyswitch: int | None = None
    release_override: float | None = None
    enable_release_triggers: bool = False
    seed: int = 42
    cutoff_hz: float | None = None
    resonance_db: float = 0.0
    allow_ffmpeg: bool = False
    _sample_cache: dict[Path, np.ndarray] = field(default_factory=dict, repr=False)
    _sample_sr_cache: dict[Path, int] = field(default_factory=dict, repr=False)
    _sample_meta_cache: dict[Path, tuple[Path, int]] = field(
        default_factory=dict, repr=False
    )
    _pitched_cache: dict[tuple[Path, int, float], np.ndarray] = field(
        default_factory=dict, repr=False
    )

    def __init__(
        self,
        sfz_path: str | Path,
        root_dir: str | Path | None = None,
        *,
        gain: float = 0.85,
        tail_seconds: float = 0.8,
        active_keyswitch: int | None = None,
        release_override: float | None = None,
        enable_release_triggers: bool = False,
        seed: int = 42,
        cutoff_hz: float | None = None,
        resonance_db: float = 0.0,
        allow_ffmpeg: bool = False,
    ) -> None:
        self.source_path: str = str(sfz_path)
        from vibewhl.core._hooks import get_asset_resolver_handlers

        resolve_asset, _, _ = get_asset_resolver_handlers()
        resolved_sfz = resolve_asset(
            sfz_path,
            asset_type="sfz",
            source_surface="SFZInstrument",
            must_exist=True,
        )
        if resolved_sfz is None:
            # Non-fatal audit mode: record missing SFZ without raising
            self.sfz_path = Path(sfz_path).expanduser()
            self.root_dir = self.sfz_path.parent
            self.regions = []
        else:
            self.sfz_path = resolved_sfz.resolve()
            self.root_dir = _default_allowed_root(self.sfz_path, root_dir)
            self.regions = parse_sfz(self.sfz_path, root_dir=self.root_dir)
        self.gain = float(gain)
        self.tail_seconds = float(tail_seconds)
        self.active_keyswitch = (
            int(active_keyswitch) if active_keyswitch is not None else None
        )
        self.release_override = (
            float(release_override) if release_override is not None else None
        )
        self.enable_release_triggers = bool(enable_release_triggers)
        self.seed = int(seed)
        self.cutoff_hz = float(cutoff_hz) if cutoff_hz is not None else None
        self.resonance_db = float(resonance_db)
        self.allow_ffmpeg = bool(allow_ffmpeg)
        self._sample_cache = {}
        self._sample_sr_cache = {}
        self._sample_meta_cache = {}
        self._pitched_cache = {}

    def clone(self) -> SFZInstrument:
        """Return an independent copy of this SFZInstrument without duplicating sample caches."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> SFZInstrument:
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        cloned.source_path = getattr(self, "source_path", str(self.sfz_path))
        cloned.sfz_path = Path(self.sfz_path)
        cloned.root_dir = Path(self.root_dir)
        cloned.regions = copy.deepcopy(self.regions, memo)
        cloned.gain = float(self.gain)
        cloned.tail_seconds = float(self.tail_seconds)
        cloned.active_keyswitch = self.active_keyswitch
        cloned.release_override = self.release_override
        cloned.enable_release_triggers = bool(self.enable_release_triggers)
        cloned.seed = int(self.seed)
        cloned.cutoff_hz = self.cutoff_hz
        cloned.resonance_db = float(self.resonance_db)
        cloned.allow_ffmpeg = bool(self.allow_ffmpeg)
        cloned._sample_cache = {}
        cloned._sample_sr_cache = {}
        cloned._sample_meta_cache = {}
        cloned._pitched_cache = {}
        return cloned

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for SFZInstrument."""
        return {
            "sfz_path": str(self.sfz_path),
            "root_dir": str(self.root_dir),
            "region_count": len(self.regions),
            "gain": float(self.gain),
            "tail_seconds": float(self.tail_seconds),
            "active_keyswitch": self.active_keyswitch,
            "release_override": self.release_override,
            "enable_release_triggers": bool(self.enable_release_triggers),
            "cutoff_hz": self.cutoff_hz,
            "resonance_db": float(self.resonance_db),
            "seed": int(self.seed),
        }

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 0.85, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "resonance_db": ParameterSpec(
                "resonance_db", 0.0, min_value=0.0, max_value=24.0, unit="dB"
            ),
            "expression": ParameterSpec(
                "expression", 1.0, min_value=0.0, max_value=1.0
            ),
            "modulation": ParameterSpec(
                "modulation", 1.0, min_value=0.0, max_value=1.0
            ),
            "tail_seconds": ParameterSpec(
                "tail_seconds", 0.8, min_value=0.0, max_value=None, unit="s"
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", self.gain, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                self.cutoff_hz if self.cutoff_hz is not None else SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "resonance_db": ParameterSpec(
                "resonance_db",
                self.resonance_db,
                min_value=0.0,
                max_value=24.0,
                unit="dB",
            ),
            "expression": ParameterSpec(
                "expression", 1.0, min_value=0.0, max_value=1.0
            ),
            "modulation": ParameterSpec(
                "modulation", 1.0, min_value=0.0, max_value=1.0
            ),
            "tail_seconds": ParameterSpec(
                "tail_seconds",
                self.tail_seconds,
                min_value=0.0,
                max_value=None,
                unit="s",
            ),
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this SFZInstrument configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        params: dict[str, Any] = {
            "gain": self.gain,
            "tail_seconds": self.tail_seconds,
            "enable_release_triggers": self.enable_release_triggers,
            "seed": self.seed,
            "resonance_db": self.resonance_db,
        }
        if self.active_keyswitch is not None:
            params["active_keyswitch"] = self.active_keyswitch
        if self.release_override is not None:
            params["release_override"] = self.release_override
        if self.cutoff_hz is not None:
            params["cutoff_hz"] = self.cutoff_hz
        if self.allow_ffmpeg:
            params["allow_ffmpeg"] = True
        return Preset(
            name=name or self.sfz_path.stem,
            kind="sfz",
            tags=list(tags or []),
            instrument=str(self.sfz_path),
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
        allow_ffmpeg: bool = False,
    ) -> SFZInstrument:
        """Reconstruct an ``SFZInstrument`` from a ``Preset`` preserving all parameters."""
        from vibewhl.assets import get_starter_sfz, list_starter_sfz
        from vibewhl.instruments._preset_helpers import (
            resolve_file_backed_preset_source,
        )

        validated_path, is_bundled = resolve_file_backed_preset_source(
            preset,
            fallback_keys=("path", "sfz_path", "source"),
            missing_message=(
                f"SFZ preset '{preset.name}' requires `instrument` (path to .sfz) or params['sfz_path']."
            ),
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        sfz_target: str | Path = validated_path
        if is_bundled:
            starter_key = validated_path.strip().lower().removesuffix(".sfz")
            if (
                "/" not in validated_path
                and "\\" not in validated_path
                and starter_key in list_starter_sfz()
            ):
                sfz_target = get_starter_sfz(starter_key)
        allowed = {
            "gain",
            "tail_seconds",
            "active_keyswitch",
            "release_override",
            "enable_release_triggers",
            "seed",
            "cutoff_hz",
            "resonance_db",
        }
        kwargs = {k: v for k, v in preset.params.items() if k in allowed}
        effective_allow_ffmpeg = bool(
            allow_ffmpeg and preset.params.get("allow_ffmpeg", False)
        )
        root_dir = (
            Path(allowed_root).expanduser().resolve()
            if (allowed_root is not None and not is_bundled)
            else None
        )
        return cls(
            sfz_target,
            root_dir=root_dir,
            allow_ffmpeg=effective_allow_ffmpeg,
            **kwargs,
        )

    @classmethod
    def from_regions(
        cls,
        regions: Sequence[SFZRegion | Mapping[str, Any]],
        *,
        sample_buffers: Mapping[str | Path, AudioBuffer | np.ndarray] | None = None,
        name: str = "<memory>",
        root_dir: str | Path | None = None,
    ) -> SFZInstrument:
        """Construct an in-memory `SFZInstrument` programmatically without disk `.sfz` files."""
        inst = cls.__new__(cls)
        inst.sfz_path = Path(name)
        inst.root_dir = (
            Path(root_dir).expanduser().resolve()
            if root_dir is not None
            else Path.cwd().resolve()
        )
        inst.gain = 0.85
        inst.tail_seconds = 0.8
        inst.active_keyswitch = None
        inst.release_override = None
        inst.enable_release_triggers = False
        inst.seed = 42
        inst.cutoff_hz = None
        inst.resonance_db = 0.0
        inst.allow_ffmpeg = False
        inst._sample_cache = {}
        inst._sample_sr_cache = {}
        inst._sample_meta_cache = {}
        inst._pitched_cache = {}

        if sample_buffers:
            for key, buf in sample_buffers.items():
                stereo = _normalize_stereo_array(buf)
                p = Path(key)
                inst._sample_cache[p] = stereo
                inst._sample_sr_cache[p] = SAMPLE_RATE
                if p.is_absolute():
                    resolved = p.resolve()
                    inst._sample_cache[resolved] = stereo
                    inst._sample_sr_cache[resolved] = SAMPLE_RATE

        valid_fields = {f.name for f in fields(SFZRegion)}
        note_fields = {
            "lokey",
            "hikey",
            "pitch_keycenter",
            "sw_lokey",
            "sw_hikey",
            "sw_last",
            "sw_default",
            "fil_keycenter",
        }
        parsed_regions: list[SFZRegion] = []
        for reg in regions:
            if isinstance(reg, SFZRegion):
                parsed_regions.append(reg)
                continue
            if not isinstance(reg, Mapping):
                raise TypeValidationError(
                    f"from_regions() expects SFZRegion or Mapping entries, got {type(reg).__name__}"
                )
            d = dict(reg)
            if "volume" in d and "volume_db" not in d:
                d["volume_db"] = d.pop("volume")
            if "tune" in d and "tune_cents" not in d:
                d["tune_cents"] = d.pop("tune")
            if "key" in d:
                k_val = d.pop("key")
                k_midi = (
                    _parse_sfz_note(str(k_val))
                    if isinstance(k_val, str)
                    else int(k_val)
                )
                d.setdefault("lokey", k_midi)
                d.setdefault("hikey", k_midi)
                d.setdefault("pitch_keycenter", k_midi)
            sample_val = d.get("sample")
            if isinstance(sample_val, AudioBuffer):
                auto_key = Path(f"__mem_sample_{len(inst._sample_cache)}")
                inst._sample_cache[auto_key] = _normalize_stereo_array(sample_val)
                inst._sample_sr_cache[auto_key] = SAMPLE_RATE
                d["sample"] = auto_key
            elif sample_val is not None:
                d["sample"] = Path(sample_val)
            else:
                raise ParameterValidationError(
                    "Region mapping in from_regions() must specify 'sample'."
                )

            kwargs: dict[str, Any] = {}
            for k, v in d.items():
                if k not in valid_fields:
                    continue
                if k in note_fields and isinstance(v, str):
                    kwargs[k] = _parse_sfz_note(v)
                else:
                    kwargs[k] = v
            parsed_regions.append(SFZRegion(**kwargs))

        inst.regions = parsed_regions
        return inst

    def _load_sample(
        self, sample_path: Path, *, allow_ffmpeg: bool = False
    ) -> np.ndarray:
        """Load audio file as read-only `(2, N)` float32 @ 48 kHz and cache across instances."""
        if sample_path in self._sample_cache:
            return self._sample_cache[sample_path]
        resolved_sample = sample_path.expanduser().resolve()
        if resolved_sample in self._sample_cache:
            return self._sample_cache[resolved_sample]
        if not resolved_sample.is_relative_to(self.root_dir):
            raise ParameterValidationError(
                f"SFZ sample path '{sample_path}' escapes allowed root '{self.root_dir}'"
            )

        mtime_ns = resolved_sample.stat().st_mtime_ns
        cache_key = (resolved_sample, mtime_ns)
        with _SFZ_SAMPLE_CACHE_LOCK:
            cached_entry = _SFZ_SAMPLE_CACHE.get(cache_key)
            if cached_entry is not None:
                _SFZ_SAMPLE_CACHE.move_to_end(cache_key)
                stereo, orig_sr = cached_entry
                self._sample_sr_cache[resolved_sample] = orig_sr
                self._sample_sr_cache[sample_path] = orig_sr
                self._sample_meta_cache[resolved_sample] = cache_key
                self._sample_meta_cache[sample_path] = cache_key
                return stereo

        try:
            data, sr = sf.read(str(resolved_sample), dtype="float32", always_2d=True)
        except sf.LibsndfileError:
            if not allow_ffmpeg:
                raise
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is None:
                raise DSPExecutionError(
                    f"Cannot decode SFZ sample '{resolved_sample}' with soundfile and 'ffmpeg' was not found on PATH."
                ) from None
            from vibewhl.core._m4a import _safe_ffmpeg_file_arg

            pcm_bytes = _decode_sfz_sample_with_ffmpeg(
                ffmpeg_bin,
                _safe_ffmpeg_file_arg(resolved_sample),
                resolved_sample,
            )
            raw = np.frombuffer(pcm_bytes, dtype=np.float32)
            n_frames = len(raw) // 2
            stereo = np.ascontiguousarray(
                raw[: n_frames * 2].reshape(n_frames, 2).T, dtype=np.float32
            )
            orig_sr = SAMPLE_RATE
        else:
            orig_sr = int(sr)
            if orig_sr != SAMPLE_RATE:
                data = soxr.resample(
                    np.ascontiguousarray(data, dtype=np.float32),
                    orig_sr,
                    SAMPLE_RATE,
                    quality="VHQ",
                ).astype(np.float32)
            if data.shape[1] == 1:
                stereo = np.vstack([data[:, 0], data[:, 0]])
            else:
                stereo = np.ascontiguousarray(data[:, :2].T, dtype=np.float32)

        stereo.setflags(write=False)
        _sfz_sample_cache_put(cache_key, stereo, orig_sr)
        self._sample_sr_cache[resolved_sample] = orig_sr
        self._sample_sr_cache[sample_path] = orig_sr
        self._sample_meta_cache[resolved_sample] = cache_key
        self._sample_meta_cache[sample_path] = cache_key
        return stereo

    def _pitch_shift_sample(
        self,
        stereo: np.ndarray,
        semitones: float,
        *,
        max_output_frames: int | None = None,
    ) -> np.ndarray:
        if abs(semitones) < 1e-4:
            return stereo
        ratio = float(2.0 ** (semitones / 12.0))
        src = stereo
        if max_output_frames is not None and max_output_frames > 0:
            in_need = math.ceil(max_output_frames * ratio) + 256
            if in_need < src.shape[1]:
                src = src[:, :in_need]
        src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
        shifted = soxr.resample(
            np.ascontiguousarray(src.T, dtype=np.float32),
            src_rate,
            float(SAMPLE_RATE),
            quality="VHQ",
        ).astype(np.float32)
        return np.ascontiguousarray(shifted.T, dtype=np.float32)

    def _extend_loop(
        self,
        stereo: np.ndarray,
        target_len: int,
        region: SFZRegion,
        ratio: float,
        *,
        sr_scale: float = 1.0,
        offset_48k: int = 0,
        hold_len: int | None = None,
    ) -> np.ndarray:
        cur_len = stereo.shape[1]
        if cur_len < 16 or region.loop_mode not in (
            "loop_continuous",
            "loop_sustain",
        ):
            return stereo

        if region.loop_start is None and region.loop_end is None:
            ls = cur_len // 3
            le = cur_len - 1
        else:
            if region.loop_start is not None:
                ls_48k = max(0, round(region.loop_start * sr_scale) - offset_48k)
                ls = round(ls_48k / ratio)
            else:
                ls = 0
            if region.loop_end is not None:
                le_48k = max(0, round(region.loop_end * sr_scale) - offset_48k)
                le = round(le_48k / ratio)
            else:
                le = cur_len - 1

        ls = max(0, min(ls, cur_len - 1))
        le = max(0, min(le, cur_len))
        if le - ls < 16:
            return stereo

        is_sustain = region.loop_mode == "loop_sustain" and hold_len is not None
        if is_sustain:
            assert hold_len is not None
            sustain_end = min(max(0, int(hold_len)), target_len)
            if sustain_end <= le:
                return stereo
            loop_until = sustain_end
        else:
            if target_len <= le:
                return stereo
            loop_until = target_len

        loop_seg = stereo[:, ls:le]
        loop_len = loop_seg.shape[1]
        xf = min(512, loop_len // 4)
        out = np.zeros((2, target_len), dtype=np.float32)
        head = min(le, target_len)
        out[:, :head] = stereo[:, :head]
        pos = head
        pre_c = min(xf, ls)
        if pre_c >= 2:
            pre_loop = stereo[:, ls - pre_c : ls]
            fade_in = 0.5 * (
                1.0 - np.cos(np.linspace(0.0, np.pi, pre_c, dtype=np.float32))
            )
            fade_out = 1.0 - fade_in
            while pos < loop_until:
                if pos >= pre_c:
                    out[:, pos - pre_c : pos] = (
                        out[:, pos - pre_c : pos] * fade_out + pre_loop * fade_in
                    )
                take = min(loop_len, target_len - pos)
                if take <= 0:
                    break
                out[:, pos : pos + take] = loop_seg[:, :take]
                pos += take
        else:
            fade_in = (
                0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))
                if xf > 0
                else np.empty(0, dtype=np.float32)
            )
            fade_out = 1.0 - fade_in
            while pos < loop_until:
                if xf > 0 and pos >= xf:
                    c = min(xf, loop_len)
                    out[:, pos - c : pos] = (
                        out[:, pos - c : pos] * fade_out[:c]
                        + loop_seg[:, :c] * fade_in[:c]
                    )
                    rem = min(loop_len - c, target_len - pos)
                    if rem > 0:
                        out[:, pos : pos + rem] = loop_seg[:, c : c + rem]
                        pos += rem
                    else:
                        break
                else:
                    take = min(loop_len, target_len - pos)
                    if take <= 0:
                        break
                    out[:, pos : pos + take] = loop_seg[:, :take]
                    pos += take

        if is_sustain and pos < target_len and le < cur_len:
            tail = stereo[:, le:]
            take_tail = min(tail.shape[1], target_len - pos)
            if take_tail > 0:
                out[:, pos : pos + take_tail] = tail[:, :take_tail]
                pos += take_tail
            return out[:, :pos]
        if is_sustain:
            return out[:, :pos]
        return out

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tail_seconds: Annotated[
            float | None,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = None,
        gain: Annotated[
            float | None,
            Param(min=0.0, unit="gain", description="Linear output gain multiplier"),
        ] = None,
        active_keyswitch: Annotated[
            int | None,
            Param(
                min=0,
                max=127,
                unit="MIDI note",
                description="Initial active keyswitch MIDI note",
            ),
        ] = None,
        release_override: Annotated[
            float | None,
            Param(
                min=0.0,
                unit="s",
                description="Optional override for SFZ ampeg_release time",
            ),
        ] = None,
        enable_release_triggers: bool | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
        seed: Annotated[
            int | None,
            Param(description="Deterministic RNG seed for round-robin and amp_random"),
        ] = None,
    ) -> AudioBuffer:
        """Render `notes` through the parsed SFZ regions to a canonical AudioBuffer."""
        tl = timeline or Timeline()
        eff_tail = self.tail_seconds if tail_seconds is None else float(tail_seconds)
        eff_gain = self.gain if gain is None else float(gain)
        eff_keyswitch = (
            self.active_keyswitch if active_keyswitch is None else int(active_keyswitch)
        )
        eff_release_override = (
            self.release_override
            if release_override is None
            else float(release_override)
        )
        eff_release_triggers = (
            self.enable_release_triggers
            if enable_release_triggers is None
            else bool(enable_release_triggers)
        )
        eff_seed = self.seed if seed is None else int(seed)

        if duration_seconds is not None:
            total_sec = float(duration_seconds) + eff_tail
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + eff_tail
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            if cc_events:
                pedal_ups = [
                    c.beat for c in cc_events if c.controller == 64 and c.value < 64
                ]
                if pedal_ups:
                    end_beat = max(end_beat, max(pedal_ups))
            total_sec = tl.beats_to_seconds(end_beat) + eff_tail
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or not self.regions:
            return AudioBuffer.silence(max(0, total_samples))

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )

        attack_regions = [r for r in self.regions if r.trigger == "attack"]
        release_regions = (
            [r for r in self.regions if r.trigger == "release"]
            if eff_release_triggers
            else []
        )
        if not attack_regions and not release_regions:
            return AudioBuffer.silence(total_samples)

        cc1_cache: dict[int, np.ndarray] = {}
        cc11_cache: dict[int, np.ndarray] = {}

        has_cc11 = ("expression" in auto) or any(
            c.controller == 11 for c in (cc_events or ())
        )

        def _get_cc_curve(
            cache: dict[int, np.ndarray], channel: int, cc_num: int, default_val: int
        ) -> np.ndarray:
            if channel not in cache:
                if cc_num == 1 and "modulation" in auto:
                    cache[channel] = auto["modulation"]
                else:
                    ch_cc = [c for c in (cc_events or []) if int(c.channel) == channel]
                    curve = build_cc_curve(
                        ch_cc or None, cc_num, default_val, tl, total_samples
                    )
                    if cc_num == 11 and "expression" in auto:
                        curve = (curve * auto["expression"]).astype(np.float32)
                    cache[channel] = curve
            return cache[channel]

        cutoff_cc_cache: dict[tuple[int, int], np.ndarray] = {}

        def _get_cutoff_cc_curve(channel: int, cc_num: int) -> np.ndarray:
            key = (channel, cc_num)
            if key not in cutoff_cc_cache:
                ch_cc = [c for c in (cc_events or []) if int(c.channel) == channel]
                cutoff_cc_cache[key] = build_cc_curve(
                    ch_cc or None,
                    cc_num,
                    0,
                    tl,
                    total_samples,
                    hold_default_before_first=True,
                )
            return cutoff_cc_cache[key]

        # Per-channel pitch-bend cache: channel -> (curve_or_none, has_pb, min_ratio)
        pb_cache: dict[int, tuple[np.ndarray | None, bool, float]] = {}

        def _get_channel_pb(channel: int) -> tuple[np.ndarray | None, bool, float]:
            if channel not in pb_cache:
                if not pitch_bends:
                    pb_cache[channel] = (None, False, 1.0)
                else:
                    ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == channel]
                    if not ch_pbs:
                        pb_cache[channel] = (None, False, 1.0)
                    else:
                        curve = build_pitch_bend_curve(ch_pbs, tl, total_samples)
                        active = float(np.max(np.abs(curve))) > 1e-4
                        min_ratio = (
                            float(2.0 ** (float(np.min(curve)) / 12.0))
                            if active
                            else 1.0
                        )
                        pb_cache[channel] = (
                            curve if active else None,
                            active,
                            min_ratio,
                        )
            return pb_cache[channel]

        sustain_by_ch: dict[int, tuple[list[int], list[int]]] = {}
        for c in cc_events or []:
            if c.controller == 64:
                downs, ups = sustain_by_ch.setdefault(int(c.channel), ([], []))
                s_pos = tl.beats_to_samples(c.beat)
                if c.value >= 64:
                    downs.append(s_pos)
                else:
                    ups.append(s_pos)
        for downs, ups in sustain_by_ch.values():
            downs.sort()
            ups.sort()

        def _is_sustained(channel: int, sample_idx: int) -> int | None:
            entry = sustain_by_ch.get(channel)
            if entry is None:
                return None
            sustain_downs, sustain_releases = entry
            downs_before = [d for d in sustain_downs if d <= sample_idx]
            if not downs_before:
                return None
            last_down = downs_before[-1]
            ups_after_down = [u for u in sustain_releases if u > last_down]
            if not ups_after_down:
                return total_samples
            next_up = ups_after_down[0]
            return next_up if next_up > sample_idx else None

        # Derive attack and release keyswitch state separately so release-only ranges never silence playable attacks
        atk_default_sw = next(
            (r.sw_default for r in attack_regions if r.sw_default is not None), None
        )
        rel_default_sw = next(
            (r.sw_default for r in release_regions if r.sw_default is not None),
            atk_default_sw,
        )
        current_atk_sw = eff_keyswitch if eff_keyswitch is not None else atk_default_sw
        current_rel_sw = eff_keyswitch if eff_keyswitch is not None else rel_default_sw
        atk_sw_ranges = [
            (r.sw_lokey, r.sw_hikey)
            for r in attack_regions
            if r.sw_lokey is not None and r.sw_hikey is not None
        ]
        rel_sw_ranges = [
            (r.sw_lokey, r.sw_hikey)
            for r in release_regions
            if r.sw_lokey is not None and r.sw_hikey is not None
        ]

        rng = np.random.default_rng(eff_seed)
        rel_rng = np.random.default_rng(eff_seed)
        rr_counter: dict[tuple[int, int | None, int, int, int], int] = {}
        rel_rr_counter: dict[tuple[int, int | None, int, int, int], int] = {}
        sorted_notes = sorted(notes, key=lambda n: n.start_beat)
        out = np.zeros((2, total_samples), dtype=np.float32)
        # Retained voices that may still be choked: [group, off_by, off_mode, rel_s, start_idx, seg]
        scheduled: list[list[Any]] = []
        fast_choke_n = max(8, round(0.004 * SAMPLE_RATE))

        def _render_region_voice(
            region: SFZRegion,
            note: NoteEvent,
            s_start: int,
            s_end: int,
            *,
            is_release: bool = False,
            held_sec: float = 0.0,
            prev_pitch: float | None = None,
        ) -> np.ndarray | None:
            if s_start >= total_samples:
                return None
            try:
                raw = self._load_sample(
                    region.sample,
                    allow_ffmpeg=self.allow_ffmpeg and not is_release,
                )
            except (FileNotFoundError, sf.LibsndfileError):
                return None
            orig_sr = self._sample_sr_cache.get(region.sample, SAMPLE_RATE)
            sr_scale = float(SAMPLE_RATE) / float(orig_sr)
            offset_48k = round(region.offset * sr_scale) if region.offset > 0 else 0
            if 0 < offset_48k < raw.shape[1]:
                raw = raw[:, offset_48k:]

            if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                base_semis = hz_to_semitone_offset(target_hz, region.pitch_keycenter)
            else:
                base_semis = float(note.pitch - region.pitch_keycenter)

            max_frames = total_samples - s_start
            if max_frames <= 0:
                return None

            ch_pb_curve, ch_has_pb, ch_min_ratio = (
                (None, False, 1.0) if is_release else _get_channel_pb(int(note.channel))
            )

            semis = base_semis + region.transpose + (region.tune_cents / 100.0)
            ratio = 2.0 ** (semis / 12.0)
            if abs(semis) < 1e-4:
                pitched = raw
            else:
                full_pitched_len = max(1, round(raw.shape[1] / ratio))
                has_expr_pitch = not is_release and (
                    (note.expression is not None and bool(note.expression.pitch))
                    or note.slide
                    or note.porta
                )
                is_looped = not is_release and region.loop_mode in (
                    "loop_continuous",
                    "loop_sustain",
                )
                req_frames: int | None
                if is_looped and region.loop_start is None and region.loop_end is None:
                    # Implicit loop points depend on full resampled length.
                    req_frames = None
                elif has_expr_pitch:
                    req_frames = None
                elif is_release or region.loop_mode == "one_shot":
                    req_frames = (
                        None if ch_has_pb else min(full_pitched_len, max_frames)
                    )
                else:
                    hold_est = max(1, s_end - s_start)
                    rel_sec_est = (
                        max(0.002, float(eff_release_override))
                        if eff_release_override is not None
                        else region.ampeg_release
                    )
                    rel_est = round(rel_sec_est * SAMPLE_RATE)
                    need_est = min(hold_est + rel_est, max_frames)
                    rate_mult = 1.0
                    if ch_has_pb and ch_pb_curve is not None:
                        seg_pb = ch_pb_curve[s_start : s_start + need_est]
                        if seg_pb.size > 0:
                            max_pb_st = float(np.max(seg_pb))
                            if max_pb_st > 0.0:
                                rate_mult *= float(2.0 ** (max_pb_st / 12.0))
                    if region.pitchlfo_freq > 0.0 and abs(region.pitchlfo_depth) > 1e-4:
                        rate_mult *= float(2.0 ** (abs(region.pitchlfo_depth) / 1200.0))
                    req_frames = math.ceil(need_est * rate_mult) + 64
                    if is_looped and region.loop_end is not None:
                        le_48k = max(0, round(region.loop_end * sr_scale) - offset_48k)
                        le_pitched = math.ceil(le_48k / ratio) + 64
                        if region.loop_mode == "loop_sustain":
                            le_pitched += rel_est
                        req_frames = max(req_frames, le_pitched)
                    if req_frames >= full_pitched_len - 256:
                        req_frames = None

                min_cached = (
                    max(1, full_pitched_len - 8)
                    if req_frames is None
                    else min(req_frames, max(1, full_pitched_len - 8))
                )
                semis_key = round(semis, 3)
                pkey = (region.sample, offset_48k, semis_key)
                cached_pitched = self._pitched_cache.get(pkey)
                if cached_pitched is not None and cached_pitched.shape[1] >= min_cached:
                    pitched = cached_pitched
                else:
                    meta = self._sample_meta_cache.get(region.sample)
                    if meta is not None:
                        resolved_sample, mtime_ns = meta
                        global_pkey = (resolved_sample, mtime_ns, offset_48k, semis_key)
                        with _SFZ_PITCHED_CACHE_LOCK:
                            g_cached = _SFZ_PITCHED_CACHE.get(global_pkey)
                            if g_cached is not None and g_cached.shape[1] >= min_cached:
                                _SFZ_PITCHED_CACHE.move_to_end(global_pkey)
                            else:
                                g_cached = None
                        if g_cached is not None:
                            pitched = g_cached
                        else:
                            pitched = np.ascontiguousarray(
                                self._pitch_shift_sample(
                                    raw, semis, max_output_frames=req_frames
                                ),
                                dtype=np.float32,
                            )
                            pitched.setflags(write=False)
                            _sfz_pitched_cache_put(global_pkey, pitched)
                    else:
                        pitched = np.ascontiguousarray(
                            self._pitch_shift_sample(
                                raw, semis, max_output_frames=req_frames
                            ),
                            dtype=np.float32,
                        )
                        pitched.setflags(write=False)
                        self._pitched_cache[pkey] = pitched

            if is_release:
                hold = pitched.shape[1]
                rel = 0
                need = min(hold, max_frames)
            elif region.loop_mode == "one_shot":
                hold = pitched.shape[1]
                rel = 0
                # Bound bent one-shot window conservatively by source length / slowest channel bend ratio
                if ch_has_pb:
                    max_bent_len = math.ceil(hold / max(1e-6, ch_min_ratio)) + 2
                    need = min(max_frames, max_bent_len)
                else:
                    need = min(hold, max_frames)
            else:
                hold = max(1, s_end - s_start)
                rel_sec = (
                    max(0.002, float(eff_release_override))
                    if eff_release_override is not None
                    else region.ampeg_release
                )
                rel = round(rel_sec * SAMPLE_RATE)
                need = min(hold + rel, max_frames)

            if need <= 0:
                return None

            pb_seg: np.ndarray | None = None
            voice_has_pb = False
            if ch_has_pb and ch_pb_curve is not None and not is_release:
                pb_seg = ch_pb_curve[s_start : s_start + need]
                voice_has_pb = pb_seg.size > 0 and float(np.max(np.abs(pb_seg))) > 1e-4

            if not is_release:
                (
                    expr_pb,
                    expr_timbre,
                    expr_pres,
                    mod_x_off,
                    mod_y_off,
                ) = build_note_expression_curves(
                    note,
                    prev_pitch=prev_pitch,
                    start_idx=s_start,
                    voice_len=need,
                    tl=tl,
                )
                if expr_pb is not None:
                    pb_seg = (
                        expr_pb if pb_seg is None else (pb_seg + expr_pb[: pb_seg.size])
                    )
                    voice_has_pb = True
            else:
                expr_timbre = None
                expr_pres = None
                mod_x_off = 0.0
                mod_y_off = 0.0

            has_pitchlfo = (
                not is_release
                and region.pitchlfo_freq > 0.0
                and abs(region.pitchlfo_depth) > 1e-4
            )
            if has_pitchlfo:
                plfo_semis = (
                    _lfo_curve(
                        need,
                        freq_hz=region.pitchlfo_freq,
                        delay_s=region.pitchlfo_delay,
                        fade_s=region.pitchlfo_fade,
                    )
                    * (float(region.pitchlfo_depth) / 100.0)
                ).astype(np.float32)
                if voice_has_pb and pb_seg is not None:
                    pb_seg = pb_seg + plfo_semis[: pb_seg.size]
                else:
                    pb_seg = plfo_semis
                    voice_has_pb = True

            if not is_release and region.loop_mode in (
                "loop_continuous",
                "loop_sustain",
            ):
                if voice_has_pb and pb_seg is not None:
                    pb_ratios = np.power(2.0, pb_seg.astype(np.float64) / 12.0)
                    pb_headroom = max(
                        2, math.ceil(float(np.sum(pb_ratios) - pb_ratios[0])) + 2
                    )
                    hold_seg = pb_ratios[: min(hold, pb_ratios.size)]
                    hold_len = max(
                        1,
                        math.ceil(
                            float(
                                np.sum(hold_seg)
                                - (hold_seg[0] if hold_seg.size > 0 else 0.0)
                            )
                        ),
                    )
                else:
                    pb_headroom = need
                    hold_len = hold
                pitched = self._extend_loop(
                    pitched,
                    pb_headroom,
                    region,
                    ratio,
                    sr_scale=sr_scale,
                    offset_48k=offset_48k,
                    hold_len=hold_len,
                )

            if voice_has_pb and pb_seg is not None:
                seg = _apply_pitch_bend_resample(pitched, pb_seg, need)
                n_play = seg.shape[1]
            else:
                n_play = min(pitched.shape[1], need)
                seg = pitched[:, :n_play].copy()

            if n_play <= 0:
                return None

            if not is_release and region.loop_mode != "one_shot":
                env = _adsr_envelope(
                    min(hold, n_play),
                    max(0, n_play - min(hold, n_play)),
                    attack_s=region.ampeg_attack,
                    decay_s=region.ampeg_decay,
                    sustain_pct=region.ampeg_sustain,
                )
                seg *= env[np.newaxis, :]
            elif n_play < pitched.shape[1] and n_play > 16:
                declick_n = min(64, n_play // 2)
                ramp = 0.5 * (
                    1.0 + np.cos(np.linspace(0.0, np.pi, declick_n, dtype=np.float32))
                )
                seg[:, -declick_n:] *= ramp[np.newaxis, :]

            # Filter opcode (static, keytrack/veltrack, filter EG, filter LFO, and/or CC-modulated cutoff)
            has_fileg = abs(region.fileg_depth) > 1e-4
            has_fillfo = (
                not is_release
                and region.fillfo_freq > 0.0
                and abs(region.fillfo_depth) > 1e-4
            )
            if region.cutoff is not None or region.cutoff_cc or has_fileg or has_fillfo:
                base_fc = region.cutoff if region.cutoff is not None else 18000.0
                static_cents = region.fil_keytrack * float(
                    note.pitch - region.fil_keycenter
                ) + region.fil_veltrack * (float(note.velocity) / 127.0)
                note_fc = float(
                    np.clip(
                        base_fc * (2.0 ** (static_cents / 1200.0)),
                        25.0,
                        SAMPLE_RATE * 0.45,
                    )
                )
                if region.cutoff_cc or has_fileg or has_fillfo:
                    cents_mod = np.zeros(n_play, dtype=np.float64)
                    for cc_num, cents_depth in region.cutoff_cc.items():
                        cc_arr = _get_cutoff_cc_curve(int(note.channel), cc_num)[
                            s_start : s_start + n_play
                        ].astype(np.float64)
                        cents_mod += cc_arr * float(cents_depth)
                    if has_fileg:
                        feg = _filter_eg_envelope(
                            min(hold, n_play),
                            max(0, n_play - min(hold, n_play)),
                            attack_s=region.fileg_attack,
                            decay_s=region.fileg_decay,
                            sustain_pct=region.fileg_sustain,
                            release_s=region.fileg_release,
                        )
                        cents_mod += feg * float(region.fileg_depth)
                    if has_fillfo:
                        flfo = _lfo_curve(
                            n_play,
                            freq_hz=region.fillfo_freq,
                            delay_s=region.fillfo_delay,
                            fade_s=region.fillfo_fade,
                        )
                        cents_mod += flfo * float(region.fillfo_depth)
                    fc_curve = np.clip(
                        note_fc * np.power(2.0, cents_mod / 1200.0),
                        25.0,
                        SAMPLE_RATE * 0.45,
                    )
                    seg = _apply_sfz_filter(
                        seg,
                        fil_type=region.fil_type,
                        cutoff_hz=note_fc,
                        resonance_db=region.resonance,
                        cutoff_curve_hz=fc_curve,
                    )
                else:
                    seg = _apply_sfz_filter(
                        seg,
                        fil_type=region.fil_type,
                        cutoff_hz=note_fc,
                        resonance_db=region.resonance,
                    )

            # Amplitude LFO (tremolo in dB)
            if (
                not is_release
                and region.amplfo_freq > 0.0
                and abs(region.amplfo_depth) > 1e-4
            ):
                alfo = _lfo_curve(
                    n_play,
                    freq_hz=region.amplfo_freq,
                    delay_s=region.amplfo_delay,
                    fade_s=region.amplfo_fade,
                )
                alfo_gain = np.power(
                    10.0, (alfo * float(region.amplfo_depth)) / 20.0
                ).astype(np.float32)
                seg *= alfo_gain[np.newaxis, :]

            # Velocity scaling (amp_velcurve_N or default/explicit veltrack) + velocity crossfades
            vel_norm = note.velocity / 127.0
            if region.amp_velcurve:
                vel_gain = _eval_amp_velcurve(note.velocity, region.amp_velcurve)
            elif (
                not region.amp_veltrack_explicit and (region.hivel - region.lovel) < 100
            ):
                vel_gain = 0.45 + 0.55 * vel_norm
            else:
                vt = float(np.clip(region.amp_veltrack / 100.0, -1.0, 1.0))
                if vt >= 0.0:
                    vel_gain = (1.0 - vt) + vt * (vel_norm**1.5)
                else:
                    vel_gain = (1.0 + vt) + (-vt) * ((1.0 - vel_norm) ** 1.5)

            vel_use_power = region.xf_velcurve != "gain"
            if region.xfin_hivel > region.xfin_lovel:
                t_in = float(
                    np.clip(
                        (note.velocity - region.xfin_lovel)
                        / (region.xfin_hivel - region.xfin_lovel),
                        0.0,
                        1.0,
                    )
                )
                vel_gain *= math.sqrt(t_in) if vel_use_power else t_in
            if region.xfout_hivel > region.xfout_lovel:
                t_out = float(
                    np.clip(
                        (region.xfout_hivel - note.velocity)
                        / (region.xfout_hivel - region.xfout_lovel),
                        0.0,
                        1.0,
                    )
                )
                vel_gain *= math.sqrt(t_out) if vel_use_power else t_out

            amp_rand_db = (
                float(rng.uniform(0.0, region.amp_random))
                if region.amp_random > 0.0
                else 0.0
            )
            rt_atten_db = (
                -region.rt_decay * max(0.0, held_sec)
                if is_release and region.rt_decay > 0.0
                else 0.0
            )
            reg_gain = (
                float(10.0 ** ((region.volume_db + amp_rand_db + rt_atten_db) / 20.0))
                * vel_gain
                * eff_gain
            )
            seg *= reg_gain
            if not is_release:
                seg = apply_note_expression_post(
                    seg,
                    timbre_curve=expr_timbre,
                    pressure_curve=expr_pres,
                    mod_x_offset=mod_x_off,
                    mod_y_offset=mod_y_off,
                    resample_pitch=False,
                )

            if has_cc11:
                ch_cc11 = _get_cc_curve(cc11_cache, int(note.channel), 11, 127)
                expr = ch_cc11[s_start : s_start + n_play]
                seg *= expr[np.newaxis, :]

            if (
                region.xfin_hicc1 > region.xfin_locc1
                or region.xfout_locc1 < region.xfout_hicc1
            ):
                ch_cc1 = _get_cc_curve(cc1_cache, int(note.channel), 1, 127)
                cc1_val = ch_cc1[s_start : s_start + n_play] * 127.0
                xf_gain = np.ones(n_play, dtype=np.float32)
                cc_use_power = region.xf_cccurve != "gain"
                if region.xfin_hicc1 > region.xfin_locc1:
                    t_cc_in = np.clip(
                        (cc1_val - region.xfin_locc1)
                        / max(1.0, region.xfin_hicc1 - region.xfin_locc1),
                        0.0,
                        1.0,
                    )
                    xf_gain *= np.sqrt(t_cc_in) if cc_use_power else t_cc_in
                if region.xfout_hicc1 > region.xfout_locc1:
                    t_cc_out = np.clip(
                        (region.xfout_hicc1 - cc1_val)
                        / max(1.0, region.xfout_hicc1 - region.xfout_locc1),
                        0.0,
                        1.0,
                    )
                    xf_gain *= np.sqrt(t_cc_out) if cc_use_power else t_cc_out
                seg *= xf_gain[np.newaxis, :]

            if abs(region.width - 100.0) > 1e-3:
                w = float(region.width) / 100.0
                mid = 0.5 * (seg[0] + seg[1])
                side = 0.5 * (seg[0] - seg[1]) * w
                seg[0] = mid + side
                seg[1] = mid - side

            combined_pan = float(np.clip((region.pan / 100.0) + note.pan, -1.0, 1.0))
            if abs(combined_pan) > 1e-3:
                angle = (combined_pan + 1.0) * (np.pi / 4.0)
                seg[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                seg[1] *= float(np.sin(angle)) * np.sqrt(2.0)

            return seg

        # Pending voice-start events: (evt_start, order_rank, note, s_end, is_release, held_sec, regions)
        pending_events: list[
            tuple[int, int, NoteEvent, int, bool, float, list[SFZRegion]]
        ] = []
        for note in sorted_notes:
            is_atk_sw = any(lo <= note.pitch <= hi for lo, hi in atk_sw_ranges)
            is_rel_sw = any(lo <= note.pitch <= hi for lo, hi in rel_sw_ranges)
            if is_atk_sw:
                current_atk_sw = note.pitch
                if is_rel_sw:
                    current_rel_sw = note.pitch
                continue
            if is_rel_sw:
                current_rel_sw = note.pitch
                # Only consume release-only keyswitch notes when no attack region plays this pitch
                if not any(r.lokey <= note.pitch <= r.hikey for r in attack_regions):
                    continue

            s_on = tl.beats_to_samples(note.start_beat)
            s_off = tl.beats_to_samples(note.start_beat + note.duration_beats)
            if s_on >= total_samples:
                continue

            ped_up = _is_sustained(int(note.channel), s_off)
            if ped_up is not None:
                s_off = max(s_off, ped_up)

            rand_u = float(rng.random())
            atk_candidates = [
                r
                for r in attack_regions
                if r.lokey <= note.pitch <= r.hikey
                and r.lovel <= note.velocity <= r.hivel
                and (
                    r.sw_last is None
                    or current_atk_sw is None
                    or r.sw_last == current_atk_sw
                )
                and (
                    r.lorand <= rand_u < r.hirand
                    or (r.hirand >= 1.0 and rand_u >= r.lorand)
                )
            ]
            matching: list[SFZRegion] = []
            pool_idx_map: dict[tuple[int, int | None, int, int, int], int] = {}
            for r in atk_candidates:
                if r.seq_length <= 1:
                    matching.append(r)
                    continue
                pool_key = (note.pitch, current_atk_sw, r.lovel, r.hivel, r.seq_length)
                if pool_key not in pool_idx_map:
                    idx_val = rr_counter.get(pool_key, 0)
                    rr_counter[pool_key] = idx_val + 1
                    pool_idx_map[pool_key] = idx_val
                if (pool_idx_map[pool_key] % r.seq_length) + 1 == r.seq_position:
                    matching.append(r)
            if matching:
                pending_events.append((s_on, 0, note, s_off, False, 0.0, matching))

            # Opt-in key-off / damper release triggers (`trigger=release`)
            if release_regions and s_off < total_samples:
                held_sec = max(0.0, (s_off - s_on) / SAMPLE_RATE)
                rel_rand_u = float(rel_rng.random())
                rel_candidates = [
                    r
                    for r in release_regions
                    if r.lokey <= note.pitch <= r.hikey
                    and r.lovel <= note.velocity <= r.hivel
                    and (
                        r.sw_last is None
                        or current_rel_sw is None
                        or r.sw_last == current_rel_sw
                    )
                    and (
                        r.lorand <= rel_rand_u < r.hirand
                        or (r.hirand >= 1.0 and rel_rand_u >= r.lorand)
                    )
                ]
                rel_matches: list[SFZRegion] = []
                rel_pool_idx_map: dict[tuple[int, int | None, int, int, int], int] = {}
                for r in rel_candidates:
                    if r.seq_length <= 1:
                        rel_matches.append(r)
                        continue
                    pool_key = (
                        note.pitch,
                        current_rel_sw,
                        r.lovel,
                        r.hivel,
                        r.seq_length,
                    )
                    if pool_key not in rel_pool_idx_map:
                        idx_val = rel_rr_counter.get(pool_key, 0)
                        rel_rr_counter[pool_key] = idx_val + 1
                        rel_pool_idx_map[pool_key] = idx_val
                    if (
                        rel_pool_idx_map[pool_key] % r.seq_length
                    ) + 1 == r.seq_position:
                        rel_matches.append(r)
                if rel_matches:
                    pending_events.append(
                        (s_off, 1, note, total_samples, True, held_sec, rel_matches)
                    )

        pending_events.sort(key=lambda ev: (ev[0], ev[1]))
        possible_trigger_groups = {
            r.group for ev in pending_events for r in ev[6] if r.group is not None
        }

        prev_pitch_by_ch: dict[int, float] = {}
        for (
            evt_start,
            _,
            note,
            evt_end,
            is_rel,
            held_sec,
            evt_regions,
        ) in pending_events:
            # Flush any retained voices that finished at or before evt_start
            if scheduled:
                still_active: list[list[Any]] = []
                for voice in scheduled:
                    v_start = voice[4]
                    v_seg = voice[5]
                    if v_start + v_seg.shape[1] <= evt_start:
                        out[:, v_start : v_start + v_seg.shape[1]] += v_seg
                    else:
                        still_active.append(voice)
                scheduled = still_active

            # Render and mix each region immediately so non-chokable layers never accumulate in memory
            ch = int(note.channel)
            prev_p = prev_pitch_by_ch.get(ch)
            if not is_rel:
                prev_pitch_by_ch[ch] = float(note.pitch)
            choked_groups: set[int] = set()
            for region in evt_regions:
                seg = _render_region_voice(
                    region,
                    note,
                    evt_start,
                    evt_end,
                    is_release=is_rel,
                    held_sec=held_sec,
                    prev_pitch=prev_p,
                )
                if seg is None:
                    continue

                if (
                    region.group is not None
                    and region.group not in choked_groups
                    and scheduled
                ):
                    choked_groups.add(region.group)
                    for voice in scheduled:
                        _, v_off_by, v_off_mode, v_rel_s, v_start, v_seg = voice
                        if v_off_by == region.group and v_start < evt_start:
                            v_end = v_start + v_seg.shape[1]
                            if v_end > evt_start:
                                cut_offset = evt_start - v_start
                                rem = v_seg.shape[1] - cut_offset
                                fade_len = (
                                    max(fast_choke_n, round(v_rel_s * SAMPLE_RATE))
                                    if v_off_mode == "normal"
                                    else fast_choke_n
                                )
                                f_len = min(fade_len, rem)
                                if f_len > 0:
                                    ramp = 0.5 * (
                                        1.0
                                        + np.cos(
                                            np.linspace(
                                                0.0, np.pi, f_len, dtype=np.float32
                                            )
                                        )
                                    )
                                    v_seg[:, cut_offset : cut_offset + f_len] *= ramp[
                                        np.newaxis, :
                                    ]
                                if cut_offset + f_len < v_seg.shape[1]:
                                    voice[5] = v_seg[:, : cut_offset + f_len]

                if (
                    region.off_by is not None
                    and region.off_by in possible_trigger_groups
                ):
                    scheduled.append(
                        [
                            region.group,
                            region.off_by,
                            region.off_mode,
                            region.ampeg_release,
                            evt_start,
                            seg,
                        ]
                    )
                else:
                    out[:, evt_start : evt_start + seg.shape[1]] += seg

        for _, _, _, _, s_start, seg in scheduled:
            n_play = seg.shape[1]
            out[:, s_start : s_start + n_play] += seg

        if "gain" in auto and eff_gain > 1e-9:
            out = (out * (auto["gain"] / np.float32(eff_gain))[np.newaxis, :]).astype(
                np.float32
            )

        if "cutoff_hz" in auto or self.cutoff_hz is not None:
            if "cutoff_hz" in auto:
                fc_curve = auto["cutoff_hz"]
            else:
                assert self.cutoff_hz is not None
                fc_curve = np.full(
                    total_samples, float(self.cutoff_hz), dtype=np.float32
                )
            res_db = (
                float(np.mean(auto["resonance_db"]))
                if "resonance_db" in auto
                else self.resonance_db
            )
            out = _apply_sfz_filter(
                out,
                fil_type="lpf_2p",
                cutoff_hz=float(fc_curve[0]) if fc_curve.size > 0 else 18000.0,
                resonance_db=res_db,
                cutoff_curve_hz=fc_curve,
            )

        return AudioBuffer(out)

    def export_sfz(
        self,
        path: str | Path,
        *,
        copy_samples: bool = False,
        samples_dir: str = "samples",
        comment: str | None = None,
    ) -> Path:
        """Serialize this instrument's regions to an SFZ file at ``path``.

        When ``copy_samples=True``, copies referenced sample files into
        ``Path(path).parent / samples_dir`` so the exported SFZ is self-contained.
        """
        out_path = Path(path)
        out_dir = out_path.parent
        export_regions: list[SFZRegion] = []
        if copy_samples:
            if not isinstance(samples_dir, str) or not samples_dir.strip():
                raise ParameterValidationError(
                    "samples_dir must be a non-empty relative path.",
                    parameter="samples_dir",
                    value=samples_dir,
                )
            out_dir_resolved = out_dir.resolve()
            dest_samples = _resolve_within_root(
                out_dir_resolved, samples_dir, out_dir_resolved
            )
            for reg in self.regions:
                src_p = Path(reg.sample)
                if src_p.is_symlink():
                    raise ParameterValidationError(
                        f"Symlink sample source is not allowed in SFZ export: {src_p}",
                        parameter="sample",
                        value=str(src_p),
                    )
            out_dir.mkdir(parents=True, exist_ok=True)
            dest_samples.mkdir(parents=True, exist_ok=True)
            dest_samples_resolved = dest_samples.resolve()
            copied: dict[Path, Path] = {}
            for reg in self.regions:
                src_p = Path(reg.sample)
                if src_p not in copied:
                    dst_p = dest_samples / src_p.name
                    if dst_p.is_symlink():
                        raise ParameterValidationError(
                            f"Refusing to overwrite symlink in SFZ export: {dst_p}",
                            parameter="samples_dir",
                            value=str(dst_p),
                        )
                    if dst_p.exists() and dst_p.resolve() != src_p.resolve():
                        stem, suf = src_p.stem, src_p.suffix
                        n = 2
                        while (dest_samples / f"{stem}_{n}{suf}").exists():
                            n += 1
                        dst_p = dest_samples / f"{stem}_{n}{suf}"
                        if dst_p.is_symlink():
                            raise ParameterValidationError(
                                f"Refusing to overwrite symlink in SFZ export: {dst_p}",
                                parameter="samples_dir",
                                value=str(dst_p),
                            )
                    if not dst_p.resolve().is_relative_to(dest_samples_resolved):
                        raise ParameterValidationError(
                            f"SFZ export target escapes samples_dir '{dest_samples_resolved}': {dst_p}",
                            parameter="samples_dir",
                            value=str(dst_p),
                        )
                    if src_p.is_file() and (
                        not dst_p.exists() or dst_p.resolve() != src_p.resolve()
                    ):
                        shutil.copy2(src_p, dst_p)
                    copied[src_p] = dst_p
                reg_copy = copy.deepcopy(reg)
                reg_copy.sample = copied[src_p]
                export_regions.append(reg_copy)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            export_regions = list(self.regions)
        return write_sfz(export_regions, out_path, comment=comment)

    def to_articulation_map(self) -> Any:
        """Extract an :class:`ArticulationMap` from this instrument's SFZ keyswitches."""
        from vibewhl.core.articulation import ArticulationMap, ArticulationRule

        if self.sfz_path.is_file():
            art_map = ArticulationMap.from_sfz(self.sfz_path, name=self.sfz_path.stem)
            if art_map.rules:
                return art_map

        rules: dict[str, ArticulationRule] = {}
        default_art: str | None = None
        seen_ks: set[int] = set()
        for reg in self.regions:
            if reg.sw_last is not None and reg.sw_last not in seen_ks:
                seen_ks.add(reg.sw_last)
                art_name = f"ks_{reg.sw_last}"
                rules[art_name] = ArticulationRule(
                    name=art_name,
                    keyswitch=int(reg.sw_last),
                )
                if reg.sw_default is not None and int(reg.sw_default) == int(
                    reg.sw_last
                ):
                    default_art = art_name
        return ArticulationMap(
            name=self.sfz_path.stem or "sfz",
            rules=rules,
            default_articulation=default_art,
        )

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield the SFZ definition file and all referenced region sample files."""
        orig = getattr(self, "source_path", None) or str(getattr(self, "sfz_path", ""))
        sfz_path = getattr(self, "sfz_path", None)
        resolved_sfz = (
            Path(sfz_path).resolve()
            if sfz_path is not None and Path(sfz_path).is_file()
            else resolve_asset_path(
                orig, asset_type="sfz", source_surface="SFZInstrument", must_exist=False
            )
        )
        sfz_root = resolved_sfz.parent if resolved_sfz is not None else None
        yield AssetReference(
            original_path=str(orig),
            asset_type="sfz",
            source_surface="SFZInstrument",
            resolved_path=resolved_sfz,
            sfz_root=sfz_root,
        )
        seen_region_paths: set[Path] = set()
        for region in getattr(self, "regions", ()) or ():
            sp = getattr(region, "sample", None)
            if sp is not None:
                p = Path(sp)
                if p not in seen_region_paths:
                    seen_region_paths.add(p)
                    yield AssetReference(
                        original_path=str(p),
                        asset_type="sfz",
                        source_surface="SFZInstrument.region",
                        resolved_path=p.resolve() if p.is_file() else None,
                        sfz_root=sfz_root,
                    )


def _format_sfz_number(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(round(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def write_sfz(
    regions: Sequence[SFZRegion],
    path: str | Path,
    *,
    global_opcodes: Mapping[str, Any] | None = None,
    default_path: str | None = None,
    comment: str | None = None,
) -> Path:
    """Serialize a sequence of :class:`SFZRegion` objects to a pure-Python SFZ v2 file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = out_path.parent.resolve()

    lines: list[str] = []
    if comment:
        for line in str(comment).splitlines():
            lines.append(f"// {line}")
        lines.append("")

    if default_path:
        clean_dp = str(default_path).replace("\\", "/")
        if not clean_dp.endswith("/"):
            clean_dp += "/"
        lines.append("<control>")
        lines.append(f"default_path={clean_dp}")
        lines.append("")

    if global_opcodes:
        lines.append("<global>")
        for k, v in global_opcodes.items():
            if v is not None:
                lines.append(f"{k}={v}")
        lines.append("")

    for reg in regions:
        sample_p = Path(reg.sample)
        try:
            rel_sample = sample_p.resolve().relative_to(out_dir).as_posix()
        except ValueError:
            rel_sample = sample_p.as_posix()
        if default_path:
            dp_prefix = str(default_path).replace("\\", "/").rstrip("/") + "/"
            rel_sample = rel_sample.removeprefix(dp_prefix)

        tokens: list[str] = [
            f"sample={rel_sample}",
            f"lokey={int(reg.lokey)}",
            f"hikey={int(reg.hikey)}",
            f"pitch_keycenter={int(reg.pitch_keycenter)}",
        ]
        if int(reg.lovel) != 0 or int(reg.hivel) != 127:
            tokens.append(f"lovel={int(reg.lovel)}")
            tokens.append(f"hivel={int(reg.hivel)}")
        has_vel_xfade = False
        if int(reg.xfin_hivel) > int(reg.xfin_lovel):
            tokens.append(f"xfin_lovel={int(reg.xfin_lovel)}")
            tokens.append(f"xfin_hivel={int(reg.xfin_hivel)}")
            has_vel_xfade = True
        if int(reg.xfout_hivel) > int(reg.xfout_lovel):
            tokens.append(f"xfout_lovel={int(reg.xfout_lovel)}")
            tokens.append(f"xfout_hivel={int(reg.xfout_hivel)}")
            has_vel_xfade = True
        if has_vel_xfade and reg.xf_velcurve and reg.xf_velcurve != "power":
            tokens.append(f"xf_velcurve={reg.xf_velcurve}")
        if int(reg.seq_length) > 1:
            tokens.append(f"seq_length={int(reg.seq_length)}")
            tokens.append(f"seq_position={int(reg.seq_position)}")
        if abs(float(reg.volume_db)) > 1e-6:
            tokens.append(f"volume={_format_sfz_number(float(reg.volume_db))}")
        if abs(float(reg.pan)) > 1e-6:
            tokens.append(f"pan={_format_sfz_number(float(reg.pan))}")
        if abs(float(reg.width) - 100.0) > 1e-6:
            tokens.append(f"width={_format_sfz_number(float(reg.width))}")
        if abs(float(reg.tune_cents)) > 1e-6:
            tokens.append(f"tune={_format_sfz_number(float(reg.tune_cents))}")
        if int(reg.transpose) != 0:
            tokens.append(f"transpose={int(reg.transpose)}")
        if reg.amp_veltrack_explicit or abs(float(reg.amp_veltrack) - 100.0) > 1e-6:
            tokens.append(f"amp_veltrack={_format_sfz_number(float(reg.amp_veltrack))}")
        if abs(float(reg.ampeg_attack) - 0.005) > 1e-6:
            tokens.append(f"ampeg_attack={_format_sfz_number(float(reg.ampeg_attack))}")
        if abs(float(reg.ampeg_decay)) > 1e-6:
            tokens.append(f"ampeg_decay={_format_sfz_number(float(reg.ampeg_decay))}")
        if abs(float(reg.ampeg_sustain) - 100.0) > 1e-6:
            tokens.append(
                f"ampeg_sustain={_format_sfz_number(float(reg.ampeg_sustain))}"
            )
        if abs(float(reg.ampeg_release) - 0.35) > 1e-6:
            tokens.append(
                f"ampeg_release={_format_sfz_number(float(reg.ampeg_release))}"
            )
        if reg.loop_mode and reg.loop_mode != "no_loop":
            tokens.append(f"loop_mode={reg.loop_mode}")
            if reg.loop_start is not None:
                tokens.append(f"loop_start={int(reg.loop_start)}")
            if reg.loop_end is not None:
                tokens.append(f"loop_end={int(reg.loop_end)}")
        if int(reg.offset) > 0:
            tokens.append(f"offset={int(reg.offset)}")
        if reg.trigger and reg.trigger != "attack":
            tokens.append(f"trigger={reg.trigger}")
        if float(reg.rt_decay) > 1e-6:
            tokens.append(f"rt_decay={_format_sfz_number(float(reg.rt_decay))}")
        if reg.sw_lokey is not None:
            tokens.append(f"sw_lokey={int(reg.sw_lokey)}")
        if reg.sw_hikey is not None:
            tokens.append(f"sw_hikey={int(reg.sw_hikey)}")
        if reg.sw_last is not None:
            tokens.append(f"sw_last={int(reg.sw_last)}")
        if reg.sw_default is not None:
            tokens.append(f"sw_default={int(reg.sw_default)}")
        if reg.group is not None:
            tokens.append(f"group={int(reg.group)}")
        if reg.off_by is not None:
            tokens.append(f"off_by={int(reg.off_by)}")
            if reg.off_mode and reg.off_mode != "fast":
                tokens.append(f"off_mode={reg.off_mode}")
        if reg.cutoff is not None:
            tokens.append(f"cutoff={_format_sfz_number(float(reg.cutoff))}")
            if abs(float(reg.resonance)) > 1e-6:
                tokens.append(f"resonance={_format_sfz_number(float(reg.resonance))}")
            if reg.fil_type and reg.fil_type != "lpf_2p":
                tokens.append(f"fil_type={reg.fil_type}")

        lines.append("<region>")
        lines.extend(tokens)
        lines.append("")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path
