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

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz
from vibewhl.theory.harmony import note_to_midi

_HEADER_RE = re.compile(r"<(control|global|group|region|master|curve)>", re.IGNORECASE)
_OPCODE_RE = re.compile(r"([a-zA-Z0-9_$]+)\s*=")
_INCLUDE_RE = re.compile(r'#include\s+"([^"]+)"')
_AMP_VELCURVE_RE = re.compile(r"^amp_velcurve_(\d+)$")
_CUTOFF_CC_RE = re.compile(r"^cutoff_(?:on)?cc(\d+)$")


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
    tune_cents: float = 0.0
    transpose: int = 0
    amp_veltrack: float = 100.0
    ampeg_attack: float = 0.005
    ampeg_decay: float = 0.0
    ampeg_sustain: float = 100.0  # 0..100 %
    ampeg_release: float = 0.35
    loop_mode: str = "no_loop"
    loop_start: int = 0
    loop_end: int = 0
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


def _expand_sfz_text(
    sfz_path: Path,
    root_dir: Path,
    defines: dict[str, str],
    stack: tuple[Path, ...] = (),
) -> str:
    """Recursively expand `#define` and inline/standalone `#include` directives."""
    resolved = sfz_path.resolve()
    if resolved in stack:
        return ""
    next_stack = (*stack, resolved)
    text = resolved.read_text(encoding="utf-8", errors="replace")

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
                if k in line:
                    line = line.replace(k, defines[k])

        # Expand one or more inline `#include "..."` directives on the same line
        if "#include" in line:
            def _repl(match: re.Match[str]) -> str:
                rel = match.group(1).replace("\\", "/")
                # SFZ spec resolves #include relative to root SFZ dir first, then current file dir
                cand = (root_dir / rel).resolve()
                if not cand.exists():
                    cand = (resolved.parent / rel).resolve()
                if cand.exists():
                    return "\n" + _expand_sfz_text(cand, root_dir, defines, next_stack) + "\n"
                return ""

            line = _INCLUDE_RE.sub(_repl, line)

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


def parse_sfz(sfz_path: str | Path) -> list[SFZRegion]:
    """Parse an `.sfz` file into a list of resolved `SFZRegion` records."""
    path = Path(sfz_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"SFZ file not found: {path}")

    defines: dict[str, str] = {}
    content = _expand_sfz_text(path, path.parent, defines)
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
                default_path = ops["default_path"].replace("\\", "/")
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
            sample_path = (path.parent / default_path / sample_rel).resolve()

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

            def _safe_float(key: str, default: float, ops_map: dict[str, str] = merged) -> float:
                v = ops_map.get(key)
                if v is None:
                    return default
                try:
                    fv = float(v)
                except ValueError:
                    return default
                return fv if math.isfinite(fv) else default

            def _safe_int(key: str, default: int, ops_map: dict[str, str] = merged) -> int:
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
                            amp_velcurve[int(m_vc.group(1))] = float(np.clip(fv, 0.0, 1.0))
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
                    tune_cents=_safe_float("tune", 0.0),
                    transpose=_safe_int("transpose", 0),
                    amp_veltrack=_safe_float("amp_veltrack", 100.0),
                    ampeg_attack=max(0.001, _safe_float("ampeg_attack", 0.005)),
                    ampeg_decay=max(0.0, _safe_float("ampeg_decay", 0.0)),
                    ampeg_sustain=float(np.clip(_safe_float("ampeg_sustain", 100.0), 0.0, 100.0)),
                    ampeg_release=max(0.005, _safe_float("ampeg_release", 0.35)),
                    loop_mode=merged.get("loop_mode", "no_loop").lower(),
                    loop_start=_safe_int("loop_start", 0),
                    loop_end=_safe_int("loop_end", 0),
                    offset=_safe_int("offset", 0),
                    trigger=merged.get("trigger", "attack").lower(),
                    sw_lokey=_parse_sfz_note(merged["sw_lokey"]) if "sw_lokey" in merged else None,
                    sw_hikey=_parse_sfz_note(merged["sw_hikey"]) if "sw_hikey" in merged else None,
                    sw_last=_parse_sfz_note(merged["sw_last"]) if "sw_last" in merged else None,
                    sw_default=_parse_sfz_note(merged["sw_default"]) if "sw_default" in merged else None,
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
                    fil_keytrack=_safe_float("fil_keytrack", _safe_float("keytrack", 0.0)),
                    fil_keycenter=_parse_sfz_note(merged["fil_keycenter"])
                    if "fil_keycenter" in merged
                    else 60,
                    fil_veltrack=_safe_float("fil_veltrack", 0.0),
                    fileg_attack=max(0.0, _safe_float("fileg_attack", 0.0)),
                    fileg_decay=max(0.0, _safe_float("fileg_decay", 0.0)),
                    fileg_sustain=float(np.clip(_safe_float("fileg_sustain", 100.0), 0.0, 100.0)),
                    fileg_release=max(0.0, _safe_float("fileg_release", 0.0)),
                    fileg_depth=_safe_float("fileg_depth", 0.0),
                    cutoff_cc=cutoff_cc,
                    xfin_lovel=_safe_int("xfin_lovel", 0),
                    xfin_hivel=_safe_int("xfin_hivel", 0),
                    xfout_lovel=_safe_int("xfout_lovel", 127),
                    xfout_hivel=_safe_int("xfout_hivel", 127),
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


def _build_cc_curve(
    cc_events: Sequence[CCEvent] | None,
    controller: int,
    default_val: int,
    tl: Timeline,
    total_samples: int,
    *,
    hold_default_before_first: bool = False,
) -> np.ndarray:
    """Build a sample-accurate 0.0..1.0 CC curve across `total_samples`."""
    default_norm = default_val / 127.0
    curve = np.full(total_samples, default_norm, dtype=np.float32)
    if not cc_events:
        return curve
    pts = sorted(
        [(tl.beats_to_samples(c.beat), c.value / 127.0) for c in cc_events if c.controller == controller],
        key=lambda x: x[0],
    )
    if not pts:
        return curve
    if hold_default_before_first and pts[0][0] > 0:
        xs = np.array([0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array([default_norm, default_norm] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    else:
        xs = np.array([0] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array([pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    idx = np.arange(total_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def _build_pitch_bend_curve(
    pitch_bends: Sequence[PitchBendEvent] | None,
    tl: Timeline,
    total_samples: int,
) -> np.ndarray:
    """Build a sample-accurate pitch-bend curve in semitones across `total_samples`."""
    curve = np.zeros(total_samples, dtype=np.float32)
    if not pitch_bends:
        return curve
    pts = sorted(
        [(tl.beats_to_samples(pb.beat), float(pb.semitones)) for pb in pitch_bends],
        key=lambda x: x[0],
    )
    if not pts:
        return curve
    if pts[0][0] > 0:
        xs = np.array([0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array([0.0, 0.0] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    else:
        xs = np.array([0] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array([pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    idx = np.arange(total_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def _apply_pitch_bend_resample(stereo: np.ndarray, pb_semitones: np.ndarray, out_len: int) -> np.ndarray:
    """Resample `stereo` `(2, M)` with a time-varying pitch-bend curve `(out_len,)` in semitones."""
    in_len = stereo.shape[1]
    if in_len < 2 or out_len <= 0:
        return stereo[:, :out_len].copy()
    ratios = np.power(2.0, pb_semitones[:out_len].astype(np.float64) / 12.0)
    pos = np.cumsum(ratios) - ratios[0]
    valid_mask = pos < (in_len - 1)
    if not np.any(valid_mask):
        return np.zeros((2, out_len), dtype=np.float32)
    n_valid = int(np.argmax(~valid_mask)) if not np.all(valid_mask) else out_len
    p = pos[:n_valid]
    idx0 = np.floor(p).astype(np.int64)
    frac = (p - idx0).astype(np.float32)
    idx1 = np.minimum(idx0 + 1, in_len - 1)
    out = np.zeros((2, n_valid), dtype=np.float32)
    out[0] = stereo[0, idx0] * (1.0 - frac) + stereo[0, idx1] * frac
    out[1] = stereo[1, idx0] * (1.0 - frac) + stereo[1, idx1] * frac
    return out


def _design_sfz_biquad(fil_type: str, cutoff_hz: float, resonance_db: float) -> np.ndarray:
    """Design a stable RBJ/Butterworth SOS filter for SFZ `fil_type`, `cutoff`, and `resonance`."""
    fc = float(np.clip(cutoff_hz, 25.0, SAMPLE_RATE * 0.45))
    q = float(np.clip(0.7071 * (10.0 ** (max(0.0, resonance_db) / 20.0)), 0.5, 12.0))
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    ft = fil_type.lower()
    if ft in ("lpf_1p", "hpf_1p"):
        btype = "highpass" if ft == "hpf_1p" else "lowpass"
        return signal.butter(1, fc, btype=btype, fs=SAMPLE_RATE, output="sos")
    if ft in ("hpf_2p", "hpf_4p"):
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
        return np.vstack([sos, sos]) if ft == "hpf_4p" else sos
    if ft == "bpf_2p":
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    if ft == "brf_2p":
        b0 = 1.0
        b1 = -2.0 * cos_w0
        b2 = 1.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    # Default: lpf_2p (or lpf_4p)
    b0 = (1.0 - cos_w0) * 0.5
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return np.vstack([sos, sos]) if ft == "lpf_4p" else sos


def _apply_sfz_filter(
    seg: np.ndarray,
    *,
    fil_type: str,
    cutoff_hz: float,
    resonance_db: float,
    cutoff_curve_hz: np.ndarray | None = None,
) -> np.ndarray:
    """Apply static or smoothly block-modulated SFZ filter to stereo `(2, N)` segment."""
    if cutoff_curve_hz is None or (float(np.max(cutoff_curve_hz) - np.min(cutoff_curve_hz)) < 1.0):
        fc = float(cutoff_curve_hz[0]) if cutoff_curve_hz is not None and cutoff_curve_hz.size > 0 else cutoff_hz
        sos = _design_sfz_biquad(fil_type, fc, resonance_db)
        return signal.sosfilt(sos, seg, axis=1).astype(np.float32)

    n = seg.shape[1]
    block = 256
    out = np.zeros_like(seg)
    sos_init = _design_sfz_biquad(fil_type, float(cutoff_curve_hz[0]), resonance_db)
    zi = np.zeros((sos_init.shape[0], 2, 2), dtype=np.float64)
    for pos in range(0, n, block):
        end = min(n, pos + block)
        fc = float(cutoff_curve_hz[min(pos + (end - pos) // 2, cutoff_curve_hz.size - 1)])
        sos = _design_sfz_biquad(fil_type, fc, resonance_db)
        y_l, zi[:, 0, :] = signal.sosfilt(sos, seg[0, pos:end].astype(np.float64), zi=zi[:, 0, :])
        y_r, zi[:, 1, :] = signal.sosfilt(sos, seg[1, pos:end].astype(np.float64), zi=zi[:, 1, :])
        out[0, pos:end] = y_l.astype(np.float32)
        out[1, pos:end] = y_r.astype(np.float32)
    return out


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
    total = hold_samples + release_samples
    if total <= 0:
        return np.zeros(0, dtype=np.float32)
    env = np.ones(total, dtype=np.float32)
    att = min(hold_samples, max(1, round(attack_s * SAMPLE_RATE)))
    dec = min(max(0, hold_samples - att), round(decay_s * SAMPLE_RATE))
    sus = float(np.clip(sustain_pct / 100.0, 0.0, 1.0))

    env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
    if dec > 0:
        env[att : att + dec] = np.linspace(1.0, sus, dec, dtype=np.float32)
    if att + dec < hold_samples:
        env[att + dec : hold_samples] = sus
    if release_samples > 0:
        rel_start = float(env[hold_samples - 1]) if hold_samples > 0 else sus
        env[hold_samples:] = rel_start * np.linspace(1.0, 0.0, release_samples, dtype=np.float32) ** 1.5
    return env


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
            env[hold_samples : hold_samples + rel_n] = rel_start * np.power(1.0 - t_rel, 1.5)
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
            return np.ascontiguousarray(np.vstack([arr[:, 0], arr[:, 0]]), dtype=np.float32)
    raise ValueError(f"Expected AudioBuffer or 1D/2D stereo/mono ndarray, got shape {arr.shape}")


@dataclass
class SFZInstrument:
    """Pure-Python multi-sample SFZ renderer supporting velocity layers, round-robin, choke groups, filters, LFOs, pitch bend, and microtonal tuning."""

    sfz_path: Path
    regions: list[SFZRegion] = field(default_factory=list)
    _sample_cache: dict[Path, np.ndarray] = field(default_factory=dict, repr=False)
    _pitched_cache: dict[tuple[Path, int, float], np.ndarray] = field(default_factory=dict, repr=False)

    def __init__(self, sfz_path: str | Path) -> None:
        self.sfz_path = Path(sfz_path).expanduser().resolve()
        self.regions = parse_sfz(self.sfz_path)
        self._sample_cache = {}
        self._pitched_cache = {}

    @classmethod
    def from_regions(
        cls,
        regions: Sequence[SFZRegion | Mapping[str, Any]],
        *,
        sample_buffers: Mapping[str | Path, AudioBuffer | np.ndarray] | None = None,
        name: str = "<memory>",
    ) -> SFZInstrument:
        """Construct an in-memory `SFZInstrument` programmatically without disk `.sfz` files."""
        inst = cls.__new__(cls)
        inst.sfz_path = Path(name)
        inst._sample_cache = {}
        inst._pitched_cache = {}

        if sample_buffers:
            for key, buf in sample_buffers.items():
                stereo = _normalize_stereo_array(buf)
                p = Path(key)
                inst._sample_cache[p] = stereo
                # Also index resolved path if key looks like a real filesystem path
                if p.is_absolute():
                    inst._sample_cache[p.resolve()] = stereo

        valid_fields = {f.name for f in fields(SFZRegion)}
        note_fields = {"lokey", "hikey", "pitch_keycenter", "sw_lokey", "sw_hikey", "sw_last", "sw_default", "fil_keycenter"}
        parsed_regions: list[SFZRegion] = []
        for reg in regions:
            if isinstance(reg, SFZRegion):
                parsed_regions.append(reg)
                continue
            if not isinstance(reg, Mapping):
                raise TypeError(
                    f"from_regions() expects SFZRegion or Mapping entries, got {type(reg).__name__}"
                )
            d = dict(reg)
            if "volume" in d and "volume_db" not in d:
                d["volume_db"] = d.pop("volume")
            if "tune" in d and "tune_cents" not in d:
                d["tune_cents"] = d.pop("tune")
            if "key" in d:
                k_val = d.pop("key")
                k_midi = _parse_sfz_note(str(k_val)) if isinstance(k_val, str) else int(k_val)
                d.setdefault("lokey", k_midi)
                d.setdefault("hikey", k_midi)
                d.setdefault("pitch_keycenter", k_midi)
            sample_val = d.get("sample")
            if isinstance(sample_val, AudioBuffer):
                auto_key = Path(f"__mem_sample_{len(inst._sample_cache)}")
                inst._sample_cache[auto_key] = _normalize_stereo_array(sample_val)
                d["sample"] = auto_key
            elif sample_val is not None:
                d["sample"] = Path(sample_val)
            else:
                raise ValueError("Region mapping in from_regions() must specify 'sample'.")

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

    def _load_sample(self, sample_path: Path, *, allow_ffmpeg: bool = True) -> np.ndarray:
        """Load audio file as `(2, N)` float32 @ 48 kHz and cache in memory."""
        if sample_path in self._sample_cache:
            return self._sample_cache[sample_path]
        try:
            data, sr = sf.read(str(sample_path), dtype="float32", always_2d=True)
        except sf.LibsndfileError:
            if not allow_ffmpeg:
                raise
            import subprocess

            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(sample_path),
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "2",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
            )
            raw = np.frombuffer(proc.stdout, dtype=np.float32)
            n_frames = len(raw) // 2
            stereo = np.ascontiguousarray(raw[: n_frames * 2].reshape(n_frames, 2).T, dtype=np.float32)
            self._sample_cache[sample_path] = stereo
            return stereo
        if sr != SAMPLE_RATE:
            data = soxr.resample(data, sr, SAMPLE_RATE, quality="HQ").astype(np.float32)
        if data.shape[1] == 1:
            stereo = np.vstack([data[:, 0], data[:, 0]])
        else:
            stereo = np.ascontiguousarray(data[:, :2].T, dtype=np.float32)
        self._sample_cache[sample_path] = stereo
        return stereo

    def _pitch_shift_sample(self, stereo: np.ndarray, semitones: float) -> np.ndarray:
        if abs(semitones) < 1e-4:
            return stereo
        ratio = 2.0 ** (semitones / 12.0)
        src_rate = max(1, round(SAMPLE_RATE * ratio))
        shifted = soxr.resample(stereo.T, src_rate, SAMPLE_RATE, quality="HQ").astype(np.float32)
        return np.ascontiguousarray(shifted.T, dtype=np.float32)

    def _extend_loop(self, stereo: np.ndarray, target_len: int, region: SFZRegion, ratio: float) -> np.ndarray:
        cur_len = stereo.shape[1]
        if cur_len >= target_len or region.loop_mode not in ("loop_continuous", "loop_sustain"):
            return stereo
        ls = round(region.loop_start / ratio) if region.loop_start > 0 else cur_len // 3
        le = round(region.loop_end / ratio) if region.loop_end > region.loop_start else cur_len - 1
        ls = max(0, min(ls, cur_len - 2))
        le = max(ls + 16, min(le, cur_len))
        loop_seg = stereo[:, ls:le]
        if loop_seg.shape[1] < 16:
            return stereo

        xf = min(512, loop_seg.shape[1] // 4)
        out = np.zeros((2, target_len), dtype=np.float32)
        head = min(le, target_len)
        out[:, :head] = stereo[:, :head]
        pos = head
        loop_len = loop_seg.shape[1]
        fade = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        while pos < target_len:
            take = min(loop_len, target_len - pos)
            if xf > 0 and pos >= xf:
                seg = loop_seg[:, :take].copy()
                c = min(xf, take)
                out[:, pos - c : pos] = out[:, pos - c : pos] * (1.0 - fade[:c]) + seg[:, :c] * fade[:c]
                rem = take - c
                if rem > 0:
                    out[:, pos : pos + rem] = seg[:, c : c + rem]
                pos += max(1, rem)
            else:
                out[:, pos : pos + take] = loop_seg[:, :take]
                pos += take
        return out

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tail_seconds: float = 0.8,
        gain: float = 0.85,
        active_keyswitch: int | None = None,
        release_override: float | None = None,
        enable_release_triggers: bool = False,
        tuning: Any | None = None,
        seed: int = 42,
    ) -> AudioBuffer:
        """Render `notes` through the parsed SFZ regions to a canonical AudioBuffer."""
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + float(tail_seconds)
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or not self.regions:
            return AudioBuffer.silence(max(0, total_samples))

        attack_regions = [r for r in self.regions if r.trigger == "attack"]
        release_regions = [r for r in self.regions if r.trigger == "release"] if enable_release_triggers else []
        if not attack_regions and not release_regions:
            return AudioBuffer.silence(total_samples)

        cc1_curve = _build_cc_curve(cc_events, 1, 127, tl, total_samples)
        cc11_curve = _build_cc_curve(cc_events, 11, 127, tl, total_samples)
        cutoff_cc_cache: dict[tuple[int, int], np.ndarray] = {}

        def _get_cutoff_cc_curve(channel: int, cc_num: int) -> np.ndarray:
            key = (channel, cc_num)
            if key not in cutoff_cc_cache:
                ch_cc = [c for c in (cc_events or []) if int(c.channel) == channel]
                cutoff_cc_cache[key] = _build_cc_curve(
                    ch_cc or None, cc_num, 0, tl, total_samples, hold_default_before_first=True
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
                        curve = _build_pitch_bend_curve(ch_pbs, tl, total_samples)
                        active = float(np.max(np.abs(curve))) > 1e-4
                        min_ratio = float(2.0 ** (float(np.min(curve)) / 12.0)) if active else 1.0
                        pb_cache[channel] = (curve if active else None, active, min_ratio)
            return pb_cache[channel]

        sustain_releases: list[int] = sorted(
            tl.beats_to_samples(c.beat) for c in (cc_events or []) if c.controller == 64 and c.value < 64
        )
        sustain_downs: list[int] = sorted(
            tl.beats_to_samples(c.beat) for c in (cc_events or []) if c.controller == 64 and c.value >= 64
        )

        def _is_sustained(sample_idx: int) -> int | None:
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
        atk_default_sw = next((r.sw_default for r in attack_regions if r.sw_default is not None), None)
        rel_default_sw = next((r.sw_default for r in release_regions if r.sw_default is not None), atk_default_sw)
        current_atk_sw = active_keyswitch if active_keyswitch is not None else atk_default_sw
        current_rel_sw = active_keyswitch if active_keyswitch is not None else rel_default_sw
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

        rng = np.random.default_rng(seed)
        rel_rng = np.random.default_rng(seed)
        rr_counter: dict[int, int] = {}
        rel_rr_counter: dict[int, int] = {}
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
        ) -> np.ndarray | None:
            if (region.sample not in self._sample_cache and not region.sample.exists()) or s_start >= total_samples:
                return None
            try:
                raw = self._load_sample(region.sample, allow_ffmpeg=not is_release)
            except sf.LibsndfileError:
                return None
            if region.offset > 0 and region.offset < raw.shape[1]:
                raw = raw[:, region.offset :]

            if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                base_semis = hz_to_semitone_offset(target_hz, region.pitch_keycenter)
            else:
                base_semis = float(note.pitch - region.pitch_keycenter)

            semis = base_semis + region.transpose + (region.tune_cents / 100.0)
            ratio = 2.0 ** (semis / 12.0)
            if abs(semis) < 1e-4:
                pitched = raw
            else:
                pkey = (region.sample, region.offset, round(semis, 3))
                pitched = self._pitched_cache.get(pkey)
                if pitched is None:
                    pitched = self._pitch_shift_sample(raw, semis)
                    self._pitched_cache[pkey] = pitched

            max_frames = total_samples - s_start
            if max_frames <= 0:
                return None

            ch_pb_curve, ch_has_pb, ch_min_ratio = (
                (None, False, 1.0) if is_release else _get_channel_pb(int(note.channel))
            )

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
                    max(0.002, float(release_override))
                    if release_override is not None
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

            if not is_release and region.loop_mode in ("loop_continuous", "loop_sustain"):
                if voice_has_pb and pb_seg is not None:
                    pb_ratios = np.power(2.0, pb_seg.astype(np.float64) / 12.0)
                    pb_headroom = max(2, math.ceil(float(np.sum(pb_ratios) - pb_ratios[0])) + 2)
                else:
                    pb_headroom = need
                pitched = self._extend_loop(pitched, pb_headroom, region, ratio)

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

            # Filter opcode (static, keytrack/veltrack, filter EG, filter LFO, and/or CC-modulated cutoff)
            has_fileg = abs(region.fileg_depth) > 1e-4
            has_fillfo = (
                not is_release
                and region.fillfo_freq > 0.0
                and abs(region.fillfo_depth) > 1e-4
            )
            if region.cutoff is not None or region.cutoff_cc or has_fileg or has_fillfo:
                base_fc = region.cutoff if region.cutoff is not None else 18000.0
                static_cents = (
                    region.fil_keytrack * float(note.pitch - region.fil_keycenter)
                    + region.fil_veltrack * (float(note.velocity) / 127.0)
                )
                note_fc = float(
                    np.clip(base_fc * (2.0 ** (static_cents / 1200.0)), 25.0, SAMPLE_RATE * 0.45)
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
                        note_fc * np.power(2.0, cents_mod / 1200.0), 25.0, SAMPLE_RATE * 0.45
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
            if not is_release and region.amplfo_freq > 0.0 and abs(region.amplfo_depth) > 1e-4:
                alfo = _lfo_curve(
                    n_play,
                    freq_hz=region.amplfo_freq,
                    delay_s=region.amplfo_delay,
                    fade_s=region.amplfo_fade,
                )
                alfo_gain = np.power(10.0, (alfo * float(region.amplfo_depth)) / 20.0).astype(
                    np.float32
                )
                seg *= alfo_gain[np.newaxis, :]

            # Velocity scaling (amp_velcurve_N or default veltrack) + velocity crossfades
            vel_norm = note.velocity / 127.0
            if region.amp_velcurve:
                vel_gain = _eval_amp_velcurve(note.velocity, region.amp_velcurve)
            elif (region.hivel - region.lovel) < 100:
                vel_gain = 0.45 + 0.55 * vel_norm
            else:
                vt = float(np.clip(region.amp_veltrack / 100.0, 0.0, 1.0))
                vel_gain = (1.0 - vt) + vt * (vel_norm**1.5)

            if region.xfin_hivel > region.xfin_lovel:
                vel_gain *= float(
                    np.clip((note.velocity - region.xfin_lovel) / (region.xfin_hivel - region.xfin_lovel), 0.0, 1.0)
                )
            if region.xfout_hivel > region.xfout_lovel:
                vel_gain *= float(
                    np.clip((region.xfout_hivel - note.velocity) / (region.xfout_hivel - region.xfout_lovel), 0.0, 1.0)
                )

            amp_rand_db = float(rng.uniform(0.0, region.amp_random)) if region.amp_random > 0.0 else 0.0
            rt_atten_db = -region.rt_decay * max(0.0, held_sec) if is_release and region.rt_decay > 0.0 else 0.0
            reg_gain = float(10.0 ** ((region.volume_db + amp_rand_db + rt_atten_db) / 20.0)) * vel_gain * gain
            seg *= reg_gain

            expr = cc11_curve[s_start : s_start + n_play]
            seg *= expr[np.newaxis, :]

            if region.xfin_hicc1 > region.xfin_locc1 or region.xfout_locc1 < region.xfout_hicc1:
                cc1_val = cc1_curve[s_start : s_start + n_play] * 127.0
                xf_gain = np.ones(n_play, dtype=np.float32)
                if region.xfin_hicc1 > region.xfin_locc1:
                    xf_gain *= np.clip(
                        (cc1_val - region.xfin_locc1) / max(1.0, region.xfin_hicc1 - region.xfin_locc1),
                        0.0,
                        1.0,
                    )
                if region.xfout_hicc1 > region.xfout_locc1:
                    xf_gain *= np.clip(
                        (region.xfout_hicc1 - cc1_val) / max(1.0, region.xfout_hicc1 - region.xfout_locc1),
                        0.0,
                        1.0,
                    )
                seg *= xf_gain[np.newaxis, :]

            combined_pan = float(np.clip((region.pan / 100.0) + note.pan, -1.0, 1.0))
            if abs(combined_pan) > 1e-3:
                angle = (combined_pan + 1.0) * (np.pi / 4.0)
                seg[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                seg[1] *= float(np.sin(angle)) * np.sqrt(2.0)

            return seg

        # Pending voice-start events: (evt_start, order_rank, note, s_end, is_release, held_sec, regions)
        pending_events: list[tuple[int, int, NoteEvent, int, bool, float, list[SFZRegion]]] = []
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

            ped_up = _is_sustained(s_off)
            if ped_up is not None:
                s_off = max(s_off, ped_up)

            rr_idx = rr_counter.get(note.pitch, 0)
            rr_counter[note.pitch] = rr_idx + 1
            rand_u = float(rng.random())

            matching = [
                r
                for r in attack_regions
                if r.lokey <= note.pitch <= r.hikey
                and r.lovel <= note.velocity <= r.hivel
                and (r.sw_last is None or current_atk_sw is None or r.sw_last == current_atk_sw)
                and ((rr_idx % r.seq_length) + 1 == r.seq_position)
                and (r.lorand <= rand_u < r.hirand or (r.hirand >= 1.0 and rand_u >= r.lorand))
            ]
            if matching:
                pending_events.append((s_on, 0, note, s_off, False, 0.0, matching))

            # Opt-in key-off / damper release triggers (`trigger=release`)
            if release_regions and s_off < total_samples:
                held_sec = max(0.0, (s_off - s_on) / SAMPLE_RATE)
                rel_rr_idx = rel_rr_counter.get(note.pitch, 0)
                rel_rr_counter[note.pitch] = rel_rr_idx + 1
                rel_rand_u = float(rel_rng.random())
                rel_matches = [
                    r
                    for r in release_regions
                    if r.lokey <= note.pitch <= r.hikey
                    and r.lovel <= note.velocity <= r.hivel
                    and (r.sw_last is None or current_rel_sw is None or r.sw_last == current_rel_sw)
                    and ((rel_rr_idx % r.seq_length) + 1 == r.seq_position)
                    and (r.lorand <= rel_rand_u < r.hirand or (r.hirand >= 1.0 and rel_rand_u >= r.lorand))
                ]
                if rel_matches:
                    pending_events.append((s_off, 1, note, total_samples, True, held_sec, rel_matches))

        pending_events.sort(key=lambda ev: (ev[0], ev[1]))
        possible_trigger_groups = {
            r.group for ev in pending_events for r in ev[6] if r.group is not None
        }

        for evt_start, _, note, evt_end, is_rel, held_sec, evt_regions in pending_events:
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
            choked_groups: set[int] = set()
            for region in evt_regions:
                seg = _render_region_voice(
                    region, note, evt_start, evt_end, is_release=is_rel, held_sec=held_sec
                )
                if seg is None:
                    continue

                if region.group is not None and region.group not in choked_groups and scheduled:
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
                                    ramp = (
                                        0.5
                                        * (1.0 + np.cos(np.linspace(0.0, np.pi, f_len, dtype=np.float32)))
                                    )
                                    v_seg[:, cut_offset : cut_offset + f_len] *= ramp[np.newaxis, :]
                                if cut_offset + f_len < v_seg.shape[1]:
                                    voice[5] = v_seg[:, : cut_offset + f_len]

                if region.off_by is not None and region.off_by in possible_trigger_groups:
                    scheduled.append(
                        [region.group, region.off_by, region.off_mode, region.ampeg_release, evt_start, seg]
                    )
                else:
                    out[:, evt_start : evt_start + seg.shape[1]] += seg

        for _, _, _, _, s_start, seg in scheduled:
            n_play = seg.shape[1]
            out[:, s_start : s_start + n_play] += seg

        return AudioBuffer(out)
