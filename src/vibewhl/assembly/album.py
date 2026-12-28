"""Album mastering sequencer (`AlbumMontage`), CUE/chapters/multi-format export, and pure-Python DDP 2.00 writer."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soxr

from vibewhl.core._cue_sheet import CueTrack, write_album_cue_sheet
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dither import DitherMode, dither_for_subtype
from vibewhl.core.dsp import _measure_integrated_lufs, measure_true_peak_dbtp
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.export import (
    ChapterMarker,
    ExportConfig,
    ExportFormat,
    ExportMetadata,
    export_buffer,
)
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    AlbumMasterResult,
    DeliveryPreset,
    MasterLook,
    master_album,
    resolve_delivery_preset,
)

__all__ = [
    "AlbumMasterReport",
    "AlbumMontage",
    "AlbumTrack",
]

_CDDA_RATE = 44100
_CDDA_SECTOR_FRAMES = 588  # 44100 / 75


@dataclass
class AlbumTrack:
    """Single track slot inside an :class:`AlbumMontage`."""

    title: str
    audio: AudioBuffer | str | Path
    artist: str | None = None
    isrc: str | None = None
    gap_seconds: float = 2.0
    crossfade_seconds: float = 0.0
    gain_db: float = 0.0

    def __post_init__(self) -> None:
        self.title = str(self.title).strip() or "Untitled Track"
        if float(self.gap_seconds) < 0.0:
            raise ParameterValidationError(
                f"AlbumTrack.gap_seconds must be >= 0, got {self.gap_seconds}",
                parameter="gap_seconds",
                value=self.gap_seconds,
            )
        if float(self.crossfade_seconds) < 0.0:
            raise ParameterValidationError(
                f"AlbumTrack.crossfade_seconds must be >= 0, got {self.crossfade_seconds}",
                parameter="crossfade_seconds",
                value=self.crossfade_seconds,
            )


@dataclass
class AlbumMasterReport:
    """Structured mastering and export report returned by :meth:`AlbumMontage.export`."""

    title: str
    artist: str
    album_lufs: float
    album_true_peak_dbtp: float
    total_duration_seconds: float
    replaygain_album_gain: str
    replaygain_album_peak: str
    tracks: list[dict[str, Any]] = field(default_factory=list)
    exported_files: list[str] = field(default_factory=list)
    cue_path: str | None = None
    ddp_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this report to a JSON-compatible dictionary."""
        return {
            "title": self.title,
            "artist": self.artist,
            "album_lufs": self.album_lufs,
            "album_true_peak_dbtp": self.album_true_peak_dbtp,
            "total_duration_seconds": self.total_duration_seconds,
            "replaygain_album_gain": self.replaygain_album_gain,
            "replaygain_album_peak": self.replaygain_album_peak,
            "tracks": list(self.tracks),
            "exported_files": list(self.exported_files),
            "cue_path": self.cue_path,
            "ddp_dir": self.ddp_dir,
        }


def _load_track_audio(source: AudioBuffer | str | Path) -> AudioBuffer:
    if isinstance(source, AudioBuffer):
        return source
    if isinstance(source, (str, Path)):
        return AudioBuffer.load_wav(Path(source))
    raise TypeValidationError(
        "AlbumTrack.audio must be an AudioBuffer or filesystem path",
        expected_type="AudioBuffer | str | Path",
        actual_type=type(source).__name__,
    )


def _safe_filename(name: str, fallback: str) -> str:
    cleaned = "".join(
        ch if (ch.isalnum() or ch in ("_", "-", " ")) else "_" for ch in name
    ).strip()
    cleaned = "_".join(cleaned.split())
    return cleaned or fallback


def _sequence_buffers(
    mastered: Sequence[AudioBuffer],
    track_specs: Sequence[AlbumTrack],
) -> tuple[AudioBuffer, list[int], list[int]]:
    """Sequence tracks with gaps and equal-power crossfades.

    Returns ``(continuous_buffer, track_start_samples, pregap_samples)``.
    """
    if not mastered:
        return AudioBuffer.silence(0), [], []

    arrays: list[np.ndarray] = [
        buf.data.astype(np.float32, copy=False) for buf in mastered
    ]
    starts: list[int] = [0]
    pregaps: list[int] = [0]

    # Compute track start positions sequentially
    cur_end = arrays[0].shape[1]
    for i in range(1, len(arrays)):
        spec = track_specs[i]
        xf_n = round(float(spec.crossfade_seconds) * SAMPLE_RATE)
        gap_n = round(float(spec.gap_seconds) * SAMPLE_RATE)
        if xf_n > 0:
            max_xf = min(arrays[i - 1].shape[1] // 2, arrays[i].shape[1] // 2)
            eff_xf = min(xf_n, max_xf)
            start_i = max(0, cur_end - eff_xf)
            starts.append(start_i)
            pregaps.append(0)
            cur_end = start_i + arrays[i].shape[1]
        else:
            start_i = cur_end + gap_n
            starts.append(start_i)
            pregaps.append(gap_n)
            cur_end = start_i + arrays[i].shape[1]

    total_len = max(1, cur_end)
    out = np.zeros((2, total_len), dtype=np.float32)

    for i, arr in enumerate(arrays):
        s0 = starts[i]
        n = arr.shape[1]
        if n == 0:
            continue
        overlap = 0
        if i > 0:
            prev_end = starts[i - 1] + arrays[i - 1].shape[1]
            overlap = max(0, prev_end - s0)
        if overlap > 1:
            t = np.linspace(0.0, math.pi * 0.5, overlap, dtype=np.float32)
            fade_out = np.cos(t)[np.newaxis, :]
            fade_in = np.sin(t)[np.newaxis, :]
            out[:, s0 : s0 + overlap] *= fade_out
            out[:, s0 : s0 + overlap] += arr[:, :overlap] * fade_in
            if overlap < n:
                out[:, s0 + overlap : s0 + n] = arr[:, overlap:]
        else:
            out[:, s0 : s0 + n] = arr

    return AudioBuffer._from_trusted(out), starts, pregaps


def _apply_montage_true_peak_guard_with_tp(
    continuous: AudioBuffer,
    ceiling_dbtp: float,
    *,
    track_true_peaks_dbtp: Sequence[float] | None = None,
    overlap_windows: Sequence[tuple[int, int]] | None = None,
) -> tuple[AudioBuffer, float]:
    """Enforce ADR 0003 BrickwallLimiter + 8x VHQ true-peak ceiling and return ``(buf, tp_8x)``.

    When tracks are already mastered to ``ceiling_dbtp`` (``track_true_peaks_dbtp`` provided)
    and no crossfade overlap regions exceed the ceiling, skips the redundant full-album
    serial limiter and full-album 8x VHQ scan.
    """
    if continuous.num_samples == 0:
        return continuous, -math.inf
    peak = float(np.max(np.abs(continuous.data)))
    if peak <= 1e-12:
        return continuous, -120.0

    ceil = float(ceiling_dbtp)
    finite_track_tps = [
        float(tp) for tp in (track_true_peaks_dbtp or ()) if math.isfinite(float(tp))
    ]
    tracks_ok = bool(finite_track_tps) and max(finite_track_tps) <= ceil + 1e-3

    # Fast path 1: tracks already mastered with 8x VHQ <= ceiling and zero crossfade overlaps
    if tracks_ok and overlap_windows is not None and len(overlap_windows) == 0:
        peak_db = 20.0 * math.log10(peak)
        if peak_db <= ceil + 1e-3:
            return continuous, max(finite_track_tps)

    # Fast path 2: tracks already mastered <= ceiling, check only crossfade transition windows
    if tracks_ok and overlap_windows:
        n_total = continuous.num_samples
        pad = 4096
        max_xf_tp = -math.inf
        any_exceed = False
        for s0, s1 in overlap_windows:
            w0 = max(0, s0 - pad)
            w1 = min(n_total, s1 + pad)
            if w1 <= w0:
                continue
            win_tp = float(
                measure_true_peak_dbtp(
                    AudioBuffer._from_trusted(continuous.data[:, w0:w1]),
                    oversample=8,
                    quality="VHQ",
                )
            )
            if math.isfinite(win_tp):
                max_xf_tp = max(max_xf_tp, win_tp)
                if win_tp > ceil + 1e-3:
                    any_exceed = True
        if not any_exceed:
            return continuous, max(max(finite_track_tps), max_xf_tp)

    import pedalboard

    lim = pedalboard.BrickwallLimiter(
        ceiling_db=ceil,
        release_ms=50.0,
        true_peak=True,
    )
    limited = lim(
        np.ascontiguousarray(continuous.data, dtype=np.float32),
        float(continuous.sample_rate),
    )
    buf = AudioBuffer(np.ascontiguousarray(limited, dtype=np.float32))
    tp = -120.0
    for _ in range(4):
        tp = float(measure_true_peak_dbtp(buf, oversample=8, quality="VHQ"))
        if not math.isfinite(tp) or tp <= ceil + 1e-3:
            break
        trim_db = ceil - tp - 0.05
        buf = buf.apply_gain_db(trim_db)
        tp = ceil - 0.05
    return buf, tp


def _apply_montage_true_peak_guard(
    continuous: AudioBuffer,
    ceiling_dbtp: float,
) -> AudioBuffer:
    """Enforce ADR 0003 BrickwallLimiter + 8x VHQ true-peak ceiling on sequenced montage."""
    buf, _ = _apply_montage_true_peak_guard_with_tp(continuous, ceiling_dbtp)
    return buf


def _write_ddp_200(
    ddp_dir: Path,
    continuous: AudioBuffer,
    cue_tracks: Sequence[CueTrack],
    *,
    title: str,
    artist: str,
    catalog: str | None = None,
    dither: DitherMode = "auto",
    dither_seed: int | None = 0,
) -> Path:
    """Write a pure-Python DDP 2.00 image directory (DDPID, DDPMS, DDPPQ, IMAGE.DAT, manifest.json)."""
    ddp_dir.mkdir(parents=True, exist_ok=True)
    # Resample 48 kHz stereo float32 -> 44.1 kHz 16-bit PCM CD-DA stereo (sector aligned)
    fc44 = soxr.resample(
        continuous.to_frames_channels(),
        float(continuous.sample_rate),
        float(_CDDA_RATE),
        quality="VHQ",
    ).astype(np.float64, copy=False)
    # Resampling peak guard to prevent inter-sample overshoot clipping in 16-bit PCM
    peak_44 = float(np.max(np.abs(fc44))) if fc44.size > 0 else 0.0
    if peak_44 > 1.0:
        fc44 = fc44 * (0.9999 / peak_44)
    n_frames = fc44.shape[0]
    rem = n_frames % _CDDA_SECTOR_FRAMES
    if rem != 0:
        pad = _CDDA_SECTOR_FRAMES - rem
        fc44 = np.vstack([fc44, np.zeros((pad, 2), dtype=np.float64)])
    fc44_dithered = dither_for_subtype(
        fc44,
        subtype="PCM_16",
        mode=dither,
        seed=dither_seed,
    )
    pcm16 = np.clip(np.round(fc44_dithered * 32768.0), -32768, 32767).astype("<i2")
    image_path = ddp_dir / "IMAGE.DAT"
    image_path.write_bytes(pcm16.tobytes())
    total_sectors = pcm16.shape[0] // _CDDA_SECTOR_FRAMES

    # DDPID (128 bytes fixed record)
    ddpid_str = f"DDP 2.00{' ' * 8}{title[:64]:<64}{' ' * 48}"[:128]
    (ddp_dir / "DDPID").write_bytes(ddpid_str.encode("ascii", errors="replace"))

    # DDPPQ (PQ subcode table — 64-byte descriptors per track + lead-out)
    pq_records: list[str] = []
    for idx, ct in enumerate(cue_tracks, start=1):
        sec = round(ct.start_samples * 75.0 / float(continuous.sample_rate))
        mm = sec // (60 * 75)
        ss = (sec // 75) % 60
        ff = sec % 75
        isrc_str = (ct.isrc or "")[:12].ljust(12)
        rec = f"VVV {idx:02d}01{mm:02d}{ss:02d}{ff:02d}00{isrc_str}".ljust(64)[:64]
        pq_records.append(rec)
    out_mm = total_sectors // (60 * 75)
    out_ss = (total_sectors // 75) % 60
    out_ff = total_sectors % 75
    pq_records.append(f"VVV AA01{out_mm:02d}{out_ss:02d}{out_ff:02d}00".ljust(64)[:64])
    (ddp_dir / "DDPPQ").write_bytes(
        "".join(pq_records).encode("ascii", errors="replace")
    )

    # DDPMS (Map Stream — 128-byte descriptors for IMAGE.DAT and DDPPQ)
    # Per DDP 2.00 spec, PQ record count includes all track entries plus lead-out.
    ms_image = f"VVVM00000000{total_sectors:08d}00000000IMAGE.DAT".ljust(128)[:128]
    ms_pq = f"VVVP00000000{len(pq_records):08d}00000000DDPPQ".ljust(128)[:128]
    (ddp_dir / "DDPMS").write_bytes(
        (ms_image + ms_pq).encode("ascii", errors="replace")
    )

    manifest = {
        "format": "DDP 2.00",
        "title": title,
        "artist": artist,
        "catalog": catalog,
        "sample_rate": _CDDA_RATE,
        "bit_depth": 16,
        "channels": 2,
        "total_sectors": total_sectors,
        "files": ["DDPID", "DDPMS", "DDPPQ", "IMAGE.DAT"],
        "tracks": [
            {
                "track": i,
                "title": ct.title,
                "performer": ct.performer or artist,
                "isrc": ct.isrc,
                "start_samples_48k": ct.start_samples,
            }
            for i, ct in enumerate(cue_tracks, start=1)
        ],
    }
    (ddp_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return ddp_dir


@dataclass
class AlbumMontage:
    """Album mastering and sequencing container supporting gaps, crossfades, CUE, chapters, multi-format export, and DDP."""

    title: str = "Untitled Album"
    artist: str = ""
    year: str | None = None
    genre: str | None = None
    catalog: str | None = None
    comment: str | None = None
    tracks: list[AlbumTrack] = field(default_factory=list)

    def add_track(
        self,
        title: str,
        audio: AudioBuffer | str | Path,
        *,
        artist: str | None = None,
        isrc: str | None = None,
        gap_seconds: float = 2.0,
        crossfade_seconds: float = 0.0,
        gain_db: float = 0.0,
    ) -> AlbumMontage:
        """Append a track to the album sequence and return ``self``."""
        self.tracks.append(
            AlbumTrack(
                title=title,
                audio=audio,
                artist=artist,
                isrc=isrc,
                gap_seconds=gap_seconds,
                crossfade_seconds=crossfade_seconds,
                gain_db=gain_db,
            )
        )
        return self

    def master_and_sequence(
        self,
        *,
        target_lufs: float = -14.0,
        ceiling_dbtp: float = -1.0,
        preserve_relative_loudness: bool = True,
        max_relative_spread_db: float | None = None,
        look: MasterLook | str | FXChain | None = None,
        delivery_preset: DeliveryPreset | str | None = None,
        tolerance_lufs: float = 0.5,
    ) -> tuple[
        AudioBuffer,
        list[AudioBuffer],
        list[ChapterMarker],
        list[CueTrack],
        AlbumMasterResult,
    ]:
        """Master all tracks and assemble the continuous album montage buffer, chapters, and CUE tracks."""
        if not self.tracks:
            raise ParameterValidationError(
                "AlbumMontage has no tracks to master or sequence",
                parameter="tracks",
                value=0,
            )

        raw_buffers: list[AudioBuffer] = []
        for spec in self.tracks:
            buf = _load_track_audio(spec.audio)
            if abs(float(spec.gain_db)) > 1e-6:
                buf = buf.apply_gain_db(float(spec.gain_db))
            raw_buffers.append(buf)

        result = master_album(
            raw_buffers,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            preserve_relative_loudness=preserve_relative_loudness,
            max_relative_spread_db=max_relative_spread_db,
            look=look,
            delivery_preset=delivery_preset,
            tolerance_lufs=tolerance_lufs,
        )
        continuous, starts, pregaps = _sequence_buffers(result.tracks, self.tracks)
        overlap_windows: list[tuple[int, int]] = []
        for i in range(1, len(result.tracks)):
            prev_end = starts[i - 1] + result.tracks[i - 1].num_samples
            if prev_end > starts[i]:
                overlap_windows.append((starts[i], prev_end))
        eff_ceiling = (
            float(resolve_delivery_preset(delivery_preset).ceiling_dbtp)
            if delivery_preset is not None
            else float(ceiling_dbtp)
        )
        continuous, cont_tp = _apply_montage_true_peak_guard_with_tp(
            continuous,
            eff_ceiling,
            track_true_peaks_dbtp=result.track_true_peaks_dbtp,
            overlap_windows=overlap_windows,
        )

        # Re-measure continuous buffer for accurate AlbumMasterResult / ReplayGain metadata
        if continuous.num_samples > 0:
            cont_lufs = float(_measure_integrated_lufs(continuous))
            cont_lin_peak = float(np.max(np.abs(continuous.data)))
            rg_gain = (
                f"{(-18.0 - cont_lufs):+.2f} dB"
                if math.isfinite(cont_lufs)
                else "+0.00 dB"
            )
            result = AlbumMasterResult(
                tracks=result.tracks,
                track_lufs=result.track_lufs,
                track_true_peaks_dbtp=result.track_true_peaks_dbtp,
                album_lufs=cont_lufs,
                album_true_peak_dbtp=cont_tp,
                replaygain_album_gain=rg_gain,
                replaygain_album_peak=f"{cont_lin_peak:.6f}",
                replaygain_track_gains=result.replaygain_track_gains,
                replaygain_track_peaks=result.replaygain_track_peaks,
                applied_gain_db=result.applied_gain_db,
            )

        chapters: list[ChapterMarker] = []
        cue_tracks: list[CueTrack] = []
        for i, (spec, m_buf, start_s, pregap_s) in enumerate(
            zip(self.tracks, result.tracks, starts, pregaps, strict=True)
        ):
            start_sec = float(start_s) / float(SAMPLE_RATE)
            end_sec = float(start_s + m_buf.num_samples) / float(SAMPLE_RATE)
            if end_sec <= start_sec:
                end_sec = start_sec + 0.001
            chapters.append(
                ChapterMarker(
                    start_seconds=start_sec,
                    end_seconds=end_sec,
                    title=spec.title,
                )
            )
            cue_tracks.append(
                CueTrack(
                    title=spec.title,
                    start_samples=start_s,
                    performer=spec.artist or self.artist or None,
                    isrc=spec.isrc,
                    pregap_samples=pregap_s if i > 0 else 0,
                )
            )

        return continuous, result.tracks, chapters, cue_tracks, result

    def export(
        self,
        output_dir: str | Path,
        *,
        formats: Sequence[str | ExportFormat] = ("wav",),
        target_lufs: float = -14.0,
        ceiling_dbtp: float = -1.0,
        preserve_relative_loudness: bool = True,
        max_relative_spread_db: float | None = None,
        look: MasterLook | str | FXChain | None = None,
        delivery_preset: DeliveryPreset | str | None = None,
        tolerance_lufs: float = 0.5,
        export_tracks: bool = True,
        export_continuous: bool = True,
        write_cue: bool = True,
        write_ddp: bool = False,
        write_replaygain: bool = True,
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        max_workers: int | None = None,
    ) -> AlbumMasterReport:
        """Master, sequence, and export individual tracks, continuous album master, CUE sheet, chapters, and optional DDP."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        norm_formats = [
            f if isinstance(f, ExportFormat) else ExportFormat(str(f).strip().lower())
            for f in formats
        ]
        if not norm_formats:
            raise ParameterValidationError(
                "AlbumMontage.export requires at least one export format",
                parameter="formats",
            )

        continuous, mastered_tracks, chapters, cue_tracks, m_res = (
            self.master_and_sequence(
                target_lufs=target_lufs,
                ceiling_dbtp=ceiling_dbtp,
                preserve_relative_loudness=preserve_relative_loudness,
                max_relative_spread_db=max_relative_spread_db,
                look=look,
                delivery_preset=delivery_preset,
                tolerance_lufs=tolerance_lufs,
            )
        )

        exported_files: list[str] = []
        track_reports: list[dict[str, Any]] = []
        album_slug = _safe_filename(self.title, "album")
        write_jobs: list[Callable[[], Any]] = []

        for idx, (spec, m_buf, ct) in enumerate(
            zip(self.tracks, mastered_tracks, cue_tracks, strict=True), start=1
        ):
            t_files: list[str] = []
            if export_tracks:
                t_slug = _safe_filename(spec.title, f"track_{idx:02d}")
                meta = ExportMetadata(
                    title=spec.title,
                    artist=spec.artist or self.artist or None,
                    album=self.title,
                    track_number=idx,
                    track_total=len(self.tracks),
                    year=self.year,
                    genre=self.genre,
                    comment=self.comment,
                    isrc=spec.isrc,
                    replaygain_track_gain=(
                        m_res.replaygain_track_gains[idx - 1]
                        if write_replaygain
                        else None
                    ),
                    replaygain_track_peak=(
                        m_res.replaygain_track_peaks[idx - 1]
                        if write_replaygain
                        else None
                    ),
                    replaygain_album_gain=(
                        m_res.replaygain_album_gain if write_replaygain else None
                    ),
                    replaygain_album_peak=(
                        m_res.replaygain_album_peak if write_replaygain else None
                    ),
                )
                for fmt in norm_formats:
                    ext = fmt.value
                    out_p = out_root / f"{idx:02d}_{t_slug}.{ext}"
                    cfg = ExportConfig(
                        format=fmt,
                        dither=dither,
                        metadata=meta,
                        write_replaygain=False,
                    )
                    write_jobs.append(
                        lambda b=m_buf, p=out_p, c=cfg: export_buffer(b, p, config=c)  # type: ignore[misc]
                    )
                    t_files.append(str(out_p))
                    exported_files.append(str(out_p))

            track_reports.append(
                {
                    "index": idx,
                    "title": spec.title,
                    "artist": spec.artist or self.artist,
                    "isrc": spec.isrc,
                    "start_seconds": float(ct.start_samples) / float(SAMPLE_RATE),
                    "duration_seconds": float(m_buf.duration_seconds),
                    "lufs": m_res.track_lufs[idx - 1],
                    "true_peak_dbtp": m_res.track_true_peaks_dbtp[idx - 1],
                    "replaygain_track_gain": m_res.replaygain_track_gains[idx - 1],
                    "replaygain_track_peak": m_res.replaygain_track_peaks[idx - 1],
                    "files": t_files,
                }
            )

        continuous_primary_name = f"{album_slug}_master.{norm_formats[0].value}"
        if export_continuous:
            album_meta = ExportMetadata(
                title=self.title,
                artist=self.artist or None,
                album=self.title,
                year=self.year,
                genre=self.genre,
                comment=self.comment,
                replaygain_album_gain=(
                    m_res.replaygain_album_gain if write_replaygain else None
                ),
                replaygain_album_peak=(
                    m_res.replaygain_album_peak if write_replaygain else None
                ),
                chapters=tuple(chapters),
            )
            for fmt in norm_formats:
                ext = fmt.value
                out_p = out_root / f"{album_slug}_master.{ext}"
                cfg = ExportConfig(
                    format=fmt,
                    dither=dither,
                    metadata=album_meta,
                    write_replaygain=False,
                )
                write_jobs.append(
                    lambda b=continuous, p=out_p, c=cfg: export_buffer(b, p, config=c)  # type: ignore[misc]
                )
                exported_files.append(str(out_p))

        cue_path_str: str | None = None
        if write_cue:
            cue_target = out_root / f"{album_slug}.cue"
            cue_path_str = str(cue_target)
            exported_files.append(cue_path_str)
            write_jobs.append(
                lambda p=cue_target: write_album_cue_sheet(  # type: ignore[misc]
                    p,
                    continuous_primary_name,
                    cue_tracks,
                    sample_rate=SAMPLE_RATE,
                    title=self.title,
                    performer=self.artist or None,
                    genre=self.genre,
                    date=self.year,
                    comment=self.comment,
                    catalog=self.catalog,
                )
            )

        ddp_dir_str: str | None = None
        if write_ddp:
            ddp_target = out_root / "ddp"
            ddp_dir_str = str(ddp_target)
            write_jobs.append(
                lambda p=ddp_target: _write_ddp_200(  # type: ignore[misc]
                    p,
                    continuous,
                    cue_tracks,
                    title=self.title,
                    artist=self.artist,
                    catalog=self.catalog,
                    dither=dither,
                    dither_seed=dither_seed,
                )
            )

        default_cap = min(os.cpu_count() or 1, 4)
        workers = (
            max(1, int(max_workers)) if max_workers is not None else max(1, default_cap)
        )
        eff_workers = min(workers, len(write_jobs)) if write_jobs else 1
        if eff_workers > 1 and len(write_jobs) > 1:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                futs = [pool.submit(job) for job in write_jobs]
                for fut in futs:
                    fut.result()
        else:
            for job in write_jobs:
                job()

        return AlbumMasterReport(
            title=self.title,
            artist=self.artist,
            album_lufs=m_res.album_lufs,
            album_true_peak_dbtp=m_res.album_true_peak_dbtp,
            total_duration_seconds=float(continuous.duration_seconds),
            replaygain_album_gain=m_res.replaygain_album_gain,
            replaygain_album_peak=m_res.replaygain_album_peak,
            tracks=track_reports,
            exported_files=exported_files,
            cue_path=cue_path_str,
            ddp_dir=ddp_dir_str,
        )
