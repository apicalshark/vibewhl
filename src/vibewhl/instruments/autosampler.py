"""Pure-Python SFZ auto-sampler for capturing any Instrument into WAV + SFZ (ADR 0007 / 0012)."""

from __future__ import annotations

import inspect
import math
import os
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import soundfile as sf

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, prepare_export_frames
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.sfz import SFZRegion, write_sfz


def _validate_autosample_rel_path(
    out_root_resolved: Path, raw_rel: str, *, parameter: str
) -> Path:
    """Validate that a relative autosampler output path stays strictly within ``out_root_resolved``."""
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise ParameterValidationError(
            f"{parameter} must be a non-empty relative path.",
            parameter=parameter,
            value=raw_rel,
        )
    if "\x00" in raw_rel or "\n" in raw_rel or "\r" in raw_rel:
        raise ParameterValidationError(
            f"{parameter} contains invalid control characters: {raw_rel!r}",
            parameter=parameter,
            value=raw_rel,
        )
    norm = raw_rel.replace("\\", "/")
    win = PureWindowsPath(norm)
    if PurePosixPath(norm).is_absolute() or win.is_absolute() or bool(win.drive):
        raise ParameterValidationError(
            f"{parameter} must be relative to output_dir '{out_root_resolved}', got {raw_rel!r}",
            parameter=parameter,
            value=raw_rel,
        )
    candidate = out_root_resolved / norm
    if candidate.is_symlink():
        raise ParameterValidationError(
            f"Refusing to write through symlink for {parameter}: {candidate}",
            parameter=parameter,
            value=raw_rel,
        )
    resolved = candidate.resolve()
    if not resolved.is_relative_to(out_root_resolved):
        raise ParameterValidationError(
            f"{parameter} escapes output_dir '{out_root_resolved}': {raw_rel!r}",
            parameter=parameter,
            value=raw_rel,
        )
    return resolved


__all__ = [
    "AutoSampleConfig",
    "AutoSampleResult",
    "auto_sample",
]


@dataclass(frozen=True)
class AutoSampleConfig:
    """Configuration for :func:`auto_sample` note/velocity/round-robin capture grids."""

    low_note: int = 36
    high_note: int = 84
    note_step: int = 6
    velocity_layers: tuple[int, ...] = (64, 112)
    round_robins: int = 1
    note_duration_s: float = 1.5
    tail_s: float = 0.5
    bpm: float = 120.0
    sample_rate: int = SAMPLE_RATE
    subtype: str = "PCM_24"
    normalize_peak_db: float | None = None
    amp_veltrack: float | None = None
    tail_fade_ms: float = 15.0
    ampeg_release: float = 0.25
    samples_subdir: str = "samples"
    name: str = "autosampled"
    max_workers: int | None = None
    detect_loop: bool = False
    loop_start_fraction: float = 0.25
    loop_end_fraction: float = 0.85
    min_loop_s: float = 0.15
    loop_crossfade_ms: float = 15.0
    velocity_crossfade: int = 0
    xf_velcurve: str = "power"
    capture_release: bool = False
    rt_decay: float = 3.0
    trim_silence_db: float | None = None

    def __post_init__(self) -> None:
        if not (0 <= int(self.low_note) <= 127):
            raise ParameterValidationError(
                f"AutoSampleConfig.low_note must be in 0..127, got {self.low_note}",
                parameter="low_note",
                value=self.low_note,
                valid_range="0..127",
            )
        if not (0 <= int(self.high_note) <= 127):
            raise ParameterValidationError(
                f"AutoSampleConfig.high_note must be in 0..127, got {self.high_note}",
                parameter="high_note",
                value=self.high_note,
                valid_range="0..127",
            )
        if int(self.low_note) > int(self.high_note):
            raise ParameterValidationError(
                f"AutoSampleConfig.low_note ({self.low_note}) must be <= high_note ({self.high_note})",
                parameter="low_note",
                value=self.low_note,
            )
        if int(self.note_step) < 1:
            raise ParameterValidationError(
                f"AutoSampleConfig.note_step must be >= 1, got {self.note_step}",
                parameter="note_step",
                value=self.note_step,
                valid_range=">= 1",
            )
        if not self.velocity_layers:
            raise ParameterValidationError(
                "AutoSampleConfig.velocity_layers must contain at least one velocity",
                parameter="velocity_layers",
            )
        for v in self.velocity_layers:
            if not (1 <= int(v) <= 127):
                raise ParameterValidationError(
                    f"AutoSampleConfig velocity must be in 1..127, got {v}",
                    parameter="velocity_layers",
                    value=v,
                    valid_range="1..127",
                )
        if int(self.round_robins) < 1:
            raise ParameterValidationError(
                f"AutoSampleConfig.round_robins must be >= 1, got {self.round_robins}",
                parameter="round_robins",
                value=self.round_robins,
                valid_range=">= 1",
            )
        if float(self.note_duration_s) <= 0.0:
            raise ParameterValidationError(
                f"AutoSampleConfig.note_duration_s must be > 0, got {self.note_duration_s}",
                parameter="note_duration_s",
                value=self.note_duration_s,
            )
        if float(self.tail_s) < 0.0:
            raise ParameterValidationError(
                f"AutoSampleConfig.tail_s must be >= 0, got {self.tail_s}",
                parameter="tail_s",
                value=self.tail_s,
            )
        if float(self.bpm) <= 0.0:
            raise ParameterValidationError(
                f"AutoSampleConfig.bpm must be > 0, got {self.bpm}",
                parameter="bpm",
                value=self.bpm,
            )
        if (
            type(self.sample_rate) is bool
            or not isinstance(self.sample_rate, (int, np.integer))
            or not (8000 <= int(self.sample_rate) <= 384000)
        ):
            raise ParameterValidationError(
                f"AutoSampleConfig.sample_rate must be an integer in 8000..384000, got {self.sample_rate!r}",
                parameter="sample_rate",
                value=self.sample_rate,
                valid_range="8000..384000",
            )
        if self.amp_veltrack is not None:
            vt = float(self.amp_veltrack)
            if not math.isfinite(vt) or not (-100.0 <= vt <= 100.0):
                raise ParameterValidationError(
                    f"AutoSampleConfig.amp_veltrack must be in -100..100, got {self.amp_veltrack}",
                    parameter="amp_veltrack",
                    value=self.amp_veltrack,
                    valid_range="-100..100",
                )
        tf = float(self.tail_fade_ms)
        if not math.isfinite(tf) or tf < 0.0:
            raise ParameterValidationError(
                f"AutoSampleConfig.tail_fade_ms must be finite and >= 0, got {self.tail_fade_ms}",
                parameter="tail_fade_ms",
                value=self.tail_fade_ms,
                valid_range=">= 0",
            )
        if self.max_workers is not None and (
            type(self.max_workers) is bool
            or not isinstance(self.max_workers, (int, np.integer))
            or int(self.max_workers) < 1
        ):
            raise ParameterValidationError(
                f"AutoSampleConfig.max_workers must be an integer >= 1 or None, got {self.max_workers!r}",
                parameter="max_workers",
                value=self.max_workers,
                valid_range=">= 1",
            )
        lsf = float(self.loop_start_fraction)
        lef = float(self.loop_end_fraction)
        if not (0.0 <= lsf < lef <= 1.0):
            raise ParameterValidationError(
                f"AutoSampleConfig loop fractions must satisfy 0 <= loop_start_fraction ({lsf}) < loop_end_fraction ({lef}) <= 1",
                parameter="loop_start_fraction",
                value=lsf,
            )
        if not math.isfinite(float(self.min_loop_s)) or float(self.min_loop_s) <= 0.0:
            raise ParameterValidationError(
                f"AutoSampleConfig.min_loop_s must be > 0, got {self.min_loop_s}",
                parameter="min_loop_s",
                value=self.min_loop_s,
            )
        if (
            not math.isfinite(float(self.loop_crossfade_ms))
            or float(self.loop_crossfade_ms) < 0.0
        ):
            raise ParameterValidationError(
                f"AutoSampleConfig.loop_crossfade_ms must be >= 0, got {self.loop_crossfade_ms}",
                parameter="loop_crossfade_ms",
                value=self.loop_crossfade_ms,
            )
        if int(self.velocity_crossfade) < 0 or int(self.velocity_crossfade) > 64:
            raise ParameterValidationError(
                f"AutoSampleConfig.velocity_crossfade must be in 0..64, got {self.velocity_crossfade}",
                parameter="velocity_crossfade",
                value=self.velocity_crossfade,
                valid_range="0..64",
            )
        if str(self.xf_velcurve) not in ("power", "gain"):
            raise ParameterValidationError(
                f"AutoSampleConfig.xf_velcurve must be 'power' or 'gain', got {self.xf_velcurve!r}",
                parameter="xf_velcurve",
                value=self.xf_velcurve,
            )
        if not math.isfinite(float(self.rt_decay)) or float(self.rt_decay) < 0.0:
            raise ParameterValidationError(
                f"AutoSampleConfig.rt_decay must be >= 0, got {self.rt_decay}",
                parameter="rt_decay",
                value=self.rt_decay,
            )
        if self.trim_silence_db is not None and (
            not math.isfinite(float(self.trim_silence_db))
            or float(self.trim_silence_db) > 0.0
        ):
            raise ParameterValidationError(
                f"AutoSampleConfig.trim_silence_db must be finite and <= 0 dBFS, got {self.trim_silence_db}",
                parameter="trim_silence_db",
                value=self.trim_silence_db,
            )


@dataclass
class AutoSampleResult:
    """Output bundle returned by :func:`auto_sample`."""

    sfz_path: Path
    samples_dir: Path
    sample_paths: list[Path]
    regions: list[SFZRegion]
    note_count: int
    velocity_layer_count: int
    round_robin_count: int
    extra_paths: dict[str, Path] = field(default_factory=dict)

    def to_sfz_instrument(self) -> Any:
        """Load the generated SFZ file as an :class:`SFZInstrument`."""
        from vibewhl.instruments.sfz import SFZInstrument

        return SFZInstrument(self.sfz_path)

    def to_sampler(self) -> Any:
        """Build a :class:`MultiZoneSampler` from the captured non-release regions."""
        from vibewhl.instruments.sampler import MultiZoneSampler, SampleZone

        zones: list[SampleZone] = []
        for reg in self.regions:
            if reg.trigger == "release":
                continue
            zones.append(
                SampleZone(
                    source=reg.sample,
                    root_note=int(reg.pitch_keycenter),
                    lokey=int(reg.lokey),
                    hikey=int(reg.hikey),
                    lovel=int(reg.lovel),
                    hivel=int(reg.hivel),
                )
            )
        return MultiZoneSampler(zones=zones)


def _compute_note_zones(notes: list[int]) -> list[tuple[int, int, int]]:
    """Partition MIDI note range into contiguous ``(lokey, hikey, root)`` zones."""
    zones: list[tuple[int, int, int]] = []
    for i, root in enumerate(notes):
        if i == 0:
            lokey = 0
        else:
            prev = notes[i - 1]
            lokey = prev + (root - prev) // 2 + 1
        if i == len(notes) - 1:
            hikey = 127
        else:
            nxt = notes[i + 1]
            hikey = root + (nxt - root) // 2
        zones.append((max(0, lokey), min(127, hikey), root))
    return zones


def _compute_velocity_zones(velocities: list[int]) -> list[tuple[int, int, int]]:
    """Partition MIDI velocities ``0..127`` into ``(lovel, hivel, sample_vel)``."""
    sorted_vels = sorted(dict.fromkeys(int(v) for v in velocities))
    zones: list[tuple[int, int, int]] = []
    prev_hi = -1
    for i, vel in enumerate(sorted_vels):
        lovel = 0 if i == 0 else prev_hi + 1
        hivel = 127 if i == len(sorted_vels) - 1 else vel
        hivel = max(lovel, min(127, hivel))
        zones.append((lovel, hivel, vel))
        prev_hi = hivel
    return zones


def _resolve_render_callable(
    instrument: Any,
) -> tuple[Callable[..., Any], bool, bool]:
    """Validate and inspect ``instrument.render`` once per auto-sampling run."""
    render_fn = getattr(instrument, "render", None)
    if not callable(render_fn):
        raise TypeValidationError(
            "auto_sample() requires an instrument with a callable render() method",
            expected_type="InstrumentProtocol",
            actual_type=type(instrument).__name__,
        )
    sig = inspect.signature(render_fn)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    accepts_timeline = "timeline" in params or accepts_var_kw
    accepts_total_samples = "total_samples" in params or accepts_var_kw
    return render_fn, accepts_timeline, accepts_total_samples


def _render_single_sample(
    instrument: Any,
    note_event: NoteEvent,
    timeline: Timeline,
    total_samples: int,
    *,
    _resolved_render: tuple[Callable[..., Any], bool, bool] | None = None,
) -> AudioBuffer:
    if _resolved_render is None:
        render_fn, accepts_timeline, accepts_total_samples = _resolve_render_callable(
            instrument
        )
    else:
        render_fn, accepts_timeline, accepts_total_samples = _resolved_render
    kwargs: dict[str, Any] = {}
    if accepts_timeline:
        kwargs["timeline"] = timeline
    if accepts_total_samples:
        kwargs["total_samples"] = total_samples
    buf = render_fn([note_event], **kwargs)
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            "Instrument.render() must return an AudioBuffer",
            expected_type="AudioBuffer",
            actual_type=type(buf).__name__,
        )
    if buf.num_samples < total_samples or buf.num_samples > total_samples:
        buf = buf.pad_or_trim(total_samples)
    return buf


def _detect_sustain_loop(
    buf: AudioBuffer,
    *,
    note_duration_s: float,
    start_frac: float,
    end_frac: float,
    min_loop_s: float,
    crossfade_ms: float,
    export_sr: int,
) -> tuple[AudioBuffer, int | None, int | None]:
    """Detect zero-crossing-aligned sustain loop points and optionally crossfade the seam."""
    n = buf.num_samples
    sr = buf.sample_rate
    hold_n = min(n, max(1, round(note_duration_s * sr)))
    s_lo = max(1, round(hold_n * start_frac))
    s_hi = min(hold_n - 2, round(hold_n * end_frac))
    min_len = max(64, round(min_loop_s * sr))
    if s_hi - s_lo < min_len:
        return buf, None, None

    mono = 0.5 * (buf.data[0, :hold_n] + buf.data[1, :hold_n])
    # Find upward zero crossings inside [s_lo, s_hi]
    seg = mono[s_lo : s_hi + 1]
    zc_rel = np.flatnonzero((seg[:-1] <= 0.0) & (seg[1:] > 0.0))
    if zc_rel.size < 2:
        loop_s = s_lo
        loop_e = s_hi
    else:
        zcs = zc_rel + s_lo
        # Pick start near s_lo and end near s_hi maximizing waveform correlation over a short window.
        win = min(128, min_len // 4)
        cand_starts = zcs[: min(12, zcs.size)]
        cand_ends = zcs[max(0, zcs.size - 16) :]
        best_score = -2.0
        best_pair = (int(zcs[0]), int(zcs[-1]))
        for cs in cand_starts:
            a = mono[cs : cs + win]
            na = float(np.linalg.norm(a))
            if na < 1e-7:
                continue
            for ce in cand_ends:
                if ce - cs < min_len or ce + win > hold_n:
                    continue
                b = mono[ce : ce + win]
                nb = float(np.linalg.norm(b))
                if nb < 1e-7:
                    continue
                score = float(np.dot(a, b)) / (na * nb)
                if score > best_score:
                    best_score = score
                    best_pair = (int(cs), int(ce))
        loop_s, loop_e = best_pair

    if loop_e <= loop_s + 16:
        return buf, None, None

    xf_n = min(
        round(max(0.0, crossfade_ms) * sr / 1000.0),
        (loop_e - loop_s) // 4,
        loop_s,
    )
    out_buf = buf
    if xf_n >= 4:
        data = buf.data.copy()
        t = np.linspace(0.0, 0.5 * math.pi, xf_n, dtype=np.float32)
        fade_out = np.cos(t)[np.newaxis, :]
        fade_in = np.sin(t)[np.newaxis, :]
        pre_start = data[:, loop_s - xf_n : loop_s]
        pre_end = data[:, loop_e - xf_n : loop_e]
        data[:, loop_e - xf_n : loop_e] = pre_end * fade_out + pre_start * fade_in
        out_buf = AudioBuffer(data, sample_rate=sr)

    ratio = float(export_sr) / float(sr)
    exp_start = max(0, round(loop_s * ratio))
    exp_end = max(exp_start + 1, round(loop_e * ratio))
    return out_buf, exp_start, exp_end


def _trim_trailing_silence(
    buf: AudioBuffer, threshold_db: float, min_samples: int
) -> AudioBuffer:
    """Trim trailing samples below ``threshold_db`` while keeping at least ``min_samples``."""
    if buf.num_samples <= min_samples:
        return buf
    thresh = float(10.0 ** (threshold_db / 20.0))
    peak_env = np.max(np.abs(buf.data), axis=0)
    above = np.flatnonzero(peak_env >= thresh)
    if above.size == 0:
        keep = max(1, min_samples)
    else:
        keep = max(min_samples, int(above[-1]) + 1)
    keep = min(buf.num_samples, keep)
    if keep == buf.num_samples:
        return buf
    return AudioBuffer(buf.data[:, :keep].copy(), sample_rate=buf.sample_rate)


def auto_sample(
    instrument: Any,
    output_dir: str | Path,
    config: AutoSampleConfig | None = None,
    *,
    sfz_filename: str | None = None,
    renderer: Callable[[NoteEvent, Timeline, int], AudioBuffer] | None = None,
    export_formats: Sequence[str] = ("sfz",),
) -> AutoSampleResult:
    """Capture any :class:`InstrumentProtocol` across a note/velocity/round-robin grid into WAV + SFZ."""
    norm_formats = tuple(str(f).strip().lower() for f in export_formats)
    valid_fmts = ("sfz", "multisample", "dspreset")
    for fmt in norm_formats:
        if fmt not in valid_fmts:
            raise ParameterValidationError(
                f"Unsupported auto_sample export format {fmt!r}; expected one of {valid_fmts}.",
                parameter="export_formats",
                value=fmt,
            )
    cfg = config if config is not None else AutoSampleConfig()
    out_root = Path(output_dir)
    out_root_resolved = out_root.resolve()
    safe_prefix = (
        "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in cfg.name)
        or "autosampled"
    )
    sfz_name = sfz_filename if sfz_filename is not None else f"{safe_prefix}.sfz"
    if (
        isinstance(sfz_name, str)
        and sfz_name.strip()
        and not sfz_name.lower().endswith(".sfz")
    ):
        sfz_name = f"{sfz_name}.sfz"
    samples_dir = _validate_autosample_rel_path(
        out_root_resolved, cfg.samples_subdir, parameter="samples_subdir"
    )
    sfz_path = _validate_autosample_rel_path(
        out_root_resolved, sfz_name, parameter="sfz_filename"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    sampled_notes = list(
        range(int(cfg.low_note), int(cfg.high_note) + 1, int(cfg.note_step))
    )
    if sampled_notes[-1] != int(cfg.high_note):
        sampled_notes.append(int(cfg.high_note))

    note_zones = _compute_note_zones(sampled_notes)
    vel_zones = _compute_velocity_zones(list(cfg.velocity_layers))
    rr_count = int(cfg.round_robins)

    # Optional velocity crossfades between adjacent layers
    xf_w = int(cfg.velocity_crossfade) if len(vel_zones) > 1 else 0
    vel_xfade_zones: list[tuple[int, int, int, int, int, int, int]] = []
    for i, (lovel, hivel, sample_vel) in enumerate(vel_zones):
        xfin_lo, xfin_hi = 0, 0
        xfout_lo, xfout_hi = 127, 127
        eff_lo, eff_hi = lovel, hivel
        if xf_w > 0:
            half = max(1, xf_w // 2)
            if i > 0:
                xfin_lo = max(0, lovel - half)
                xfin_hi = min(127, lovel + half)
                eff_lo = xfin_lo
            if i < len(vel_zones) - 1:
                xfout_lo = max(0, hivel - half)
                xfout_hi = min(127, hivel + half)
                eff_hi = xfout_hi
        vel_xfade_zones.append(
            (eff_lo, eff_hi, sample_vel, xfin_lo, xfin_hi, xfout_lo, xfout_hi)
        )

    tl = Timeline(bpm=float(cfg.bpm))
    dur_beats = float(cfg.note_duration_s) * (float(cfg.bpm) / 60.0)
    note_samples = max(1, round(float(cfg.note_duration_s) * SAMPLE_RATE))
    total_samples = max(
        1, round((float(cfg.note_duration_s) + float(cfg.tail_s)) * SAMPLE_RATE)
    )

    resolved_render = _resolve_render_callable(instrument) if renderer is None else None
    export_sr = int(cfg.sample_rate)
    eff_veltrack = (
        float(cfg.amp_veltrack)
        if cfg.amp_veltrack is not None
        else (0.0 if cfg.normalize_peak_db is None else 100.0)
    )
    target_lin = (
        float(10.0 ** (float(cfg.normalize_peak_db) / 20.0))
        if cfg.normalize_peak_db is not None
        else None
    )

    jobs: list[tuple[int, int, int, int, int, int, int, int, int, int, int, Path]] = []
    for lokey, hikey, root_note in note_zones:
        for (
            lovel,
            hivel,
            sample_vel,
            xfin_lo,
            xfin_hi,
            xfout_lo,
            xfout_hi,
        ) in vel_xfade_zones:
            for rr_idx in range(1, rr_count + 1):
                rr_suffix = f"_rr{rr_idx}" if rr_count > 1 else ""
                wav_name = (
                    f"{safe_prefix}_n{root_note:03d}_v{sample_vel:03d}{rr_suffix}.wav"
                )
                jobs.append(
                    (
                        lokey,
                        hikey,
                        root_note,
                        lovel,
                        hivel,
                        sample_vel,
                        xfin_lo,
                        xfin_hi,
                        xfout_lo,
                        xfout_hi,
                        rr_idx,
                        samples_dir / wav_name,
                    )
                )

    loop_points_by_wav: dict[Path, tuple[int | None, int | None]] = {}
    release_wavs: dict[Path, Path] = {}
    meta_lock = threading.Lock()

    def _render_note(note_evt: NoteEvent) -> AudioBuffer:
        if renderer is not None:
            buf = renderer(note_evt, tl, total_samples)
            if not isinstance(buf, AudioBuffer):
                raise TypeValidationError(
                    "autosample renderer hook must return an AudioBuffer",
                    expected_type="AudioBuffer",
                    actual_type=type(buf).__name__,
                )
            if buf.num_samples != total_samples:
                buf = buf.pad_or_trim(total_samples)
            return buf
        return _render_single_sample(
            instrument,
            note_evt,
            tl,
            total_samples,
            _resolved_render=resolved_render,
        )

    def _normalize_peak(buf: AudioBuffer) -> AudioBuffer:
        if target_lin is not None and buf.num_samples > 0:
            data = buf.data
            peak = max(float(data.max()), float(-data.min()))
            if peak > 1e-8:
                scale = np.float32(target_lin / peak)
                buf = AudioBuffer(
                    np.clip(data * scale, np.float32(-1.0), np.float32(1.0)).astype(
                        np.float32, copy=False
                    ),
                    sample_rate=buf.sample_rate,
                )
        return buf

    def _apply_tail_fade(buf: AudioBuffer) -> AudioBuffer:
        fade_ms = float(cfg.tail_fade_ms)
        if fade_ms > 0.0 and buf.num_samples > 0:
            buf = buf.fade_out(
                min(fade_ms, buf.duration_seconds * 500.0), curve="cosine"
            )
        return buf

    def _encode_and_write(
        buf: AudioBuffer,
        wav_path: Path,
        *,
        midi_unity_note: int | None = None,
        loop_start: int | None = None,
        loop_end: int | None = None,
    ) -> None:
        frames = prepare_export_frames(
            buf,
            sample_rate=export_sr,
            subtype=cfg.subtype,
            clip_guard="warn",
            dither="none",
            context="auto_sample",
        )
        sf.write(str(wav_path), frames, export_sr, subtype=cfg.subtype)
        if midi_unity_note is not None:
            from vibewhl.core._wav_chunks import SamplerLoop, append_wav_riff_chunks

            if (
                loop_start is not None
                and loop_end is not None
                and int(loop_end) > int(loop_start) >= 0
            ):
                append_wav_riff_chunks(
                    wav_path,
                    sampler_loop=SamplerLoop(
                        start_sample=int(loop_start),
                        end_sample=int(loop_end),
                        midi_unity_note=int(midi_unity_note),
                    ),
                    sample_rate=export_sr,
                )
            else:
                append_wav_riff_chunks(
                    wav_path,
                    sampler_unity_note=int(midi_unity_note),
                    sample_rate=export_sr,
                )

    def _process_and_write(
        buf: AudioBuffer, wav_path: Path, *, root_note: int | None = None
    ) -> None:
        # Normalize full rendered buffer BEFORE slicing release tail so release gain
        # matches the sustain sample seamlessly.
        buf = _normalize_peak(buf)

        # Optional release capture from post-note-off tail before trimming
        if cfg.capture_release and buf.num_samples > note_samples + 32:
            rel_data = buf.data[:, note_samples:].copy()
            rel_buf = AudioBuffer(rel_data, sample_rate=buf.sample_rate)
            if cfg.trim_silence_db is not None:
                rel_buf = _trim_trailing_silence(
                    rel_buf,
                    float(cfg.trim_silence_db),
                    min_samples=min(256, rel_buf.num_samples),
                )
            rel_buf = _apply_tail_fade(rel_buf)
            rel_path = wav_path.with_name(f"{wav_path.stem}_rel.wav")
            _encode_and_write(rel_buf, rel_path, midi_unity_note=root_note)
            with meta_lock:
                release_wavs[wav_path] = rel_path

        loop_s: int | None = None
        loop_e: int | None = None
        if cfg.detect_loop:
            buf, loop_s, loop_e = _detect_sustain_loop(
                buf,
                note_duration_s=float(cfg.note_duration_s),
                start_frac=float(cfg.loop_start_fraction),
                end_frac=float(cfg.loop_end_fraction),
                min_loop_s=float(cfg.min_loop_s),
                crossfade_ms=float(cfg.loop_crossfade_ms),
                export_sr=export_sr,
            )
            with meta_lock:
                loop_points_by_wav[wav_path] = (loop_s, loop_e)

        # Trim trailing silence BEFORE applying the end-of-sample fade-out so the
        # fade is preserved at the true end of the written sample.
        if cfg.trim_silence_db is not None:
            min_keep = note_samples
            if loop_e is not None:
                min_keep = max(
                    min_keep,
                    round(loop_e * float(buf.sample_rate) / float(export_sr)) + 16,
                )
            buf = _trim_trailing_silence(buf, float(cfg.trim_silence_db), min_keep)
        buf = _apply_tail_fade(buf)
        _encode_and_write(
            buf,
            wav_path,
            midi_unity_note=root_note,
            loop_start=loop_s,
            loop_end=loop_e,
        )

    def _render_and_write(
        job: tuple[int, int, int, int, int, int, int, int, int, int, int, Path],
    ) -> None:
        root_note = job[2]
        sample_vel = job[5]
        wav_path = job[11]
        note_evt = NoteEvent(
            pitch=root_note,
            start_beat=0.0,
            duration_beats=max(1e-3, dur_beats),
            velocity=sample_vel,
        )
        buf = _render_note(note_evt)
        _process_and_write(buf, wav_path, root_note=root_note)

    n_workers = (
        int(cfg.max_workers)
        if cfg.max_workers is not None
        else min(4, max(1, os.cpu_count() or 1))
    )
    from vibewhl.core.faust_util import object_uses_dawdreamer

    thread_safe_inst = (
        renderer is None
        and not object_uses_dawdreamer(instrument)
        and bool(
            getattr(instrument, "_thread_safe", False)
            or getattr(instrument, "_worker_safe", False)
        )
    )
    max_in_flight = max(2, n_workers * 2)

    if n_workers > 1 and len(jobs) > 1:
        if thread_safe_inst:
            in_flight: set[Future[None]] = set()
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for job in jobs:
                    while len(in_flight) >= max_in_flight:
                        done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                        for fut in done:
                            fut.result()
                    in_flight.add(pool.submit(_render_and_write, job))
                for fut in in_flight:
                    fut.result()
        else:
            write_queue: deque[Future[None]] = deque()
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for job in jobs:
                    while len(write_queue) >= max_in_flight:
                        write_queue.popleft().result()
                    root_note = job[2]
                    sample_vel = job[5]
                    wav_path = job[11]
                    note_evt = NoteEvent(
                        pitch=root_note,
                        start_beat=0.0,
                        duration_beats=max(1e-3, dur_beats),
                        velocity=sample_vel,
                    )
                    buf = _render_note(note_evt)
                    write_queue.append(
                        pool.submit(
                            _process_and_write, buf, wav_path, root_note=root_note
                        )
                    )
                while write_queue:
                    write_queue.popleft().result()
    else:
        for job in jobs:
            _render_and_write(job)

    sample_paths: list[Path] = []
    regions: list[SFZRegion] = []
    for (
        lokey,
        hikey,
        root_note,
        lovel,
        hivel,
        _sample_vel,
        xfin_lo,
        xfin_hi,
        xfout_lo,
        xfout_hi,
        rr_idx,
        wav_path,
    ) in jobs:
        sample_paths.append(wav_path)
        l_start, l_end = loop_points_by_wav.get(wav_path, (None, None))
        has_loop = l_start is not None and l_end is not None
        regions.append(
            SFZRegion(
                sample=wav_path,
                lokey=lokey,
                hikey=hikey,
                pitch_keycenter=root_note,
                lovel=lovel,
                hivel=hivel,
                xfin_lovel=xfin_lo,
                xfin_hivel=xfin_hi,
                xfout_lovel=xfout_lo,
                xfout_hivel=xfout_hi,
                xf_velcurve=str(cfg.xf_velcurve),
                seq_length=rr_count,
                seq_position=rr_idx,
                ampeg_release=float(cfg.ampeg_release),
                amp_veltrack=eff_veltrack,
                amp_veltrack_explicit=True,
                loop_mode="loop_sustain" if has_loop else "no_loop",
                loop_start=l_start,
                loop_end=l_end,
            )
        )
        rel_path = release_wavs.get(wav_path)
        if rel_path is not None:
            sample_paths.append(rel_path)
            regions.append(
                SFZRegion(
                    sample=rel_path,
                    lokey=lokey,
                    hikey=hikey,
                    pitch_keycenter=root_note,
                    lovel=lovel,
                    hivel=hivel,
                    seq_length=rr_count,
                    seq_position=rr_idx,
                    trigger="release",
                    rt_decay=float(cfg.rt_decay),
                    ampeg_release=float(cfg.ampeg_release),
                    amp_veltrack=eff_veltrack,
                    amp_veltrack_explicit=True,
                    loop_mode="no_loop",
                )
            )

    write_sfz(
        regions,
        sfz_path,
        comment=(
            f"Auto-sampled by vibewhl ({len(sampled_notes)} notes x "
            f"{len(vel_zones)} velocity layers x {rr_count} RR)"
        ),
    )

    result = AutoSampleResult(
        sfz_path=sfz_path,
        samples_dir=samples_dir,
        sample_paths=sample_paths,
        regions=regions,
        note_count=len(sampled_notes),
        velocity_layer_count=len(vel_zones),
        round_robin_count=rr_count,
    )
    if any(f in ("multisample", "dspreset") for f in norm_formats):
        sampler_obj = result.to_sampler()
        if "multisample" in norm_formats:
            ms_path = out_root / f"{safe_prefix}.multisample"
            sampler_obj.to_multisample(ms_path, name=cfg.name)
            result.extra_paths["multisample"] = ms_path
        if "dspreset" in norm_formats:
            ds_path = out_root / f"{safe_prefix}.dspreset"
            sampler_obj.to_dspreset(ds_path, name=cfg.name)
            result.extra_paths["dspreset"] = ds_path
    return result
