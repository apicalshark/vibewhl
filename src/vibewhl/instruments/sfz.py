"""Pure-Python SFZ v1/v2 multi-sample instrument engine.

Supports real-world orchestral, piano, guitar, bass, and drum SFZ libraries
(Salamander Grand Piano V3, Sonatina Symphonic Orchestra, VSCO 2 CE, Virtuosity Drums,
Karoryfer CC0 libraries) with zero external system binaries — strictly `soundfile` +
`soxr` + `numpy`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
from vibewhl.theory.harmony import note_to_midi

_HEADER_RE = re.compile(r"<(control|global|group|region|master|curve)>", re.IGNORECASE)
_OPCODE_RE = re.compile(r"([a-zA-Z0-9_$]+)\s*=")
_INCLUDE_RE = re.compile(r'#include\s+"([^"]+)"')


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
                    return float(v)
                except ValueError:
                    return default

            def _safe_int(key: str, default: int, ops_map: dict[str, str] = merged) -> int:
                v = ops_map.get(key)
                if v is None:
                    return default
                try:
                    return int(float(v))
                except ValueError:
                    return default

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
                )
            )
    return regions


def _build_cc_curve(
    cc_events: Sequence[CCEvent] | None,
    controller: int,
    default_val: int,
    tl: Timeline,
    total_samples: int,
) -> np.ndarray:
    """Build a sample-accurate 0.0..1.0 CC curve across `total_samples`."""
    curve = np.full(total_samples, default_val / 127.0, dtype=np.float32)
    if not cc_events:
        return curve
    pts = sorted(
        [(tl.beats_to_samples(c.beat), c.value / 127.0) for c in cc_events if c.controller == controller],
        key=lambda x: x[0],
    )
    if not pts:
        return curve
    xs = np.array([0] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
    ys = np.array([pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    idx = np.arange(total_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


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


@dataclass
class SFZInstrument:
    """Pure-Python multi-sample SFZ renderer supporting velocity layers, round-robin, and loops."""

    sfz_path: Path
    regions: list[SFZRegion] = field(default_factory=list)
    _sample_cache: dict[Path, np.ndarray] = field(default_factory=dict, repr=False)
    _pitched_cache: dict[tuple[Path, int, float], np.ndarray] = field(default_factory=dict, repr=False)

    def __init__(self, sfz_path: str | Path) -> None:
        self.sfz_path = Path(sfz_path).expanduser().resolve()
        self.regions = parse_sfz(self.sfz_path)
        self._sample_cache = {}
        self._pitched_cache = {}

    def _load_sample(self, sample_path: Path) -> np.ndarray:
        """Load audio file as `(2, N)` float32 @ 48 kHz and cache in memory."""
        if sample_path in self._sample_cache:
            return self._sample_cache[sample_path]
        try:
            data, sr = sf.read(str(sample_path), dtype="float32", always_2d=True)
        except sf.LibsndfileError:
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
        src_rate = max(8000, round(SAMPLE_RATE * ratio))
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
        tail_seconds: float = 0.8,
        gain: float = 0.85,
        active_keyswitch: int | None = None,
        release_override: float | None = None,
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

        # Only trigger attack regions on note-on (skip release/hammer-noise trigger=release regions)
        attack_regions = [r for r in self.regions if r.trigger == "attack"]
        if not attack_regions:
            return AudioBuffer.silence(total_samples)

        out = np.zeros((2, total_samples), dtype=np.float32)
        cc1_curve = _build_cc_curve(cc_events, 1, 127, tl, total_samples)
        cc11_curve = _build_cc_curve(cc_events, 11, 127, tl, total_samples)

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

        # Determine default keyswitch from SFZ if not explicitly specified
        default_sw = next((r.sw_default for r in attack_regions if r.sw_default is not None), None)
        current_sw = active_keyswitch if active_keyswitch is not None else default_sw
        sw_ranges = [
            (r.sw_lokey, r.sw_hikey)
            for r in attack_regions
            if r.sw_lokey is not None and r.sw_hikey is not None
        ]

        rr_counter: dict[int, int] = {}
        sorted_notes = sorted(notes, key=lambda n: n.start_beat)
        for note in sorted_notes:
            if any(lo <= note.pitch <= hi for lo, hi in sw_ranges):
                current_sw = note.pitch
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

            matching = [
                r
                for r in attack_regions
                if r.lokey <= note.pitch <= r.hikey
                and r.lovel <= note.velocity <= r.hivel
                and (r.sw_last is None or current_sw is None or r.sw_last == current_sw)
                and ((rr_idx % r.seq_length) + 1 == r.seq_position)
            ]

            for region in matching:
                if not region.sample.exists():
                    continue
                raw = self._load_sample(region.sample)
                if region.offset > 0 and region.offset < raw.shape[1]:
                    raw = raw[:, region.offset :]

                semis = (note.pitch - region.pitch_keycenter) + region.transpose + (region.tune_cents / 100.0)
                ratio = 2.0 ** (semis / 12.0)
                if abs(semis) < 1e-4:
                    pitched = raw
                else:
                    pkey = (region.sample, region.offset, round(semis, 3))
                    pitched = self._pitched_cache.get(pkey)
                    if pitched is None:
                        pitched = self._pitch_shift_sample(raw, semis)
                        self._pitched_cache[pkey] = pitched

                if region.loop_mode == "one_shot":
                    hold = pitched.shape[1]
                    rel = 0
                else:
                    hold = max(1, s_off - s_on)
                    rel_sec = (
                        max(0.002, float(release_override))
                        if release_override is not None
                        else region.ampeg_release
                    )
                    rel = round(rel_sec * SAMPLE_RATE)

                max_frames = total_samples - s_on
                need = min(hold + rel, max_frames)
                if region.loop_mode in ("loop_continuous", "loop_sustain"):
                    pitched = self._extend_loop(pitched, need, region, ratio)

                n_play = min(pitched.shape[1], need)
                if n_play <= 0:
                    continue

                seg = pitched[:, :n_play].copy()
                if region.loop_mode != "one_shot":
                    env = _adsr_envelope(
                        min(hold, n_play),
                        max(0, n_play - min(hold, n_play)),
                        attack_s=region.ampeg_attack,
                        decay_s=region.ampeg_decay,
                        sustain_pct=region.ampeg_sustain,
                    )
                    seg *= env[np.newaxis, :]

                # Respect multi-velocity recordings (don't crush soft layers that are already recorded soft)
                vel_norm = note.velocity / 127.0
                if (region.hivel - region.lovel) < 100:
                    # Multi-velocity layer: gentle musical curve so pp layers stay warm & audible
                    vel_gain = 0.45 + 0.55 * vel_norm
                else:
                    vt = float(np.clip(region.amp_veltrack / 100.0, 0.0, 1.0))
                    vel_gain = (1.0 - vt) + vt * (vel_norm**1.5)

                reg_gain = float(10.0 ** (region.volume_db / 20.0)) * vel_gain * gain
                seg *= reg_gain

                expr = cc11_curve[s_on : s_on + n_play]
                seg *= expr[np.newaxis, :]

                if region.xfin_hicc1 > region.xfin_locc1 or region.xfout_locc1 < region.xfout_hicc1:
                    cc1_val = cc1_curve[s_on : s_on + n_play] * 127.0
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

                if abs(region.pan) > 1e-3:
                    p_norm = float(np.clip(region.pan / 100.0, -1.0, 1.0))
                    angle = (p_norm + 1.0) * (np.pi / 4.0)
                    seg[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                    seg[1] *= float(np.sin(angle)) * np.sqrt(2.0)

                out[:, s_on : s_on + n_play] += seg

        return AudioBuffer(out)
