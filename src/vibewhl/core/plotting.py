"""Zero-dependency PNG and SVG audio plotting (spectrogram, waveform, loudness, spectrum).

Uses only Python stdlib (``zlib``, ``struct``) and ``numpy`` — zero matplotlib,
Pillow, or GUI dependencies.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError

__all__ = [
    "render_loudness_svg",
    "render_spectrogram_png",
    "render_spectrum_svg",
    "render_waveform_png",
    "render_waveform_svg",
]


def _validate_dims(width: int, height: int) -> tuple[int, int]:
    w = int(width)
    h = int(height)
    if w < 16 or w > 8192:
        raise ParameterValidationError(
            f"width must be in 16..8192, got {w}",
            parameter="width",
            value=w,
            valid_range="16..8192",
        )
    if h < 16 or h > 4096:
        raise ParameterValidationError(
            f"height must be in 16..4096, got {h}",
            parameter="height",
            value=h,
            valid_range="16..4096",
        )
    return w, h


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 RGB array into valid PNG bytes."""
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ParameterValidationError(
            f"Expected (H, W, 3) uint8 RGB array, got {rgb.shape} {rgb.dtype}"
        )
    # Prepend filter byte 0 (None) to each scanline
    rows = np.concatenate(
        [np.zeros((h, 1), dtype=np.uint8), rgb.reshape(h, w * 3)], axis=1
    )
    compressed = zlib.compress(rows.tobytes(), level=6)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def _colormap_magma(norm: np.ndarray) -> np.ndarray:
    """Map normalized ``[0, 1]`` float array to an ``(..., 3)`` uint8 RGB magma-like palette."""
    t = np.clip(norm, 0.0, 1.0)
    # 5-stop perceptual gradient: near-black -> indigo -> magenta -> orange -> pale yellow
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    r_vals = np.array([10.0, 68.0, 178.0, 245.0, 252.0], dtype=np.float64)
    g_vals = np.array([10.0, 18.0, 42.0, 136.0, 250.0], dtype=np.float64)
    b_vals = np.array([22.0, 114.0, 128.0, 54.0, 186.0], dtype=np.float64)
    r = np.interp(t, stops, r_vals)
    g = np.interp(t, stops, g_vals)
    b = np.interp(t, stops, b_vals)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def render_spectrogram_png(
    buf: AudioBuffer,
    out_path: str | Path,
    *,
    width: int = 800,
    height: int = 300,
    n_fft: int = 1024,
    hop_length: int = 256,
    db_range: float = 80.0,
) -> Path:
    """Render a magnitude spectrogram of ``buf`` as a zero-dependency RGB PNG."""
    validate_audio_buffer(buf, parameter="buf")
    w, h = _validate_dims(width, height)
    if db_range <= 0.0 or not math.isfinite(db_range):
        raise ParameterValidationError(
            f"db_range must be > 0, got {db_range}",
            parameter="db_range",
            value=db_range,
        )
    fft_n = max(64, int(n_fft))
    hop = max(16, int(hop_length))

    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    if mono.size < fft_n:
        mono = np.pad(mono, (0, fft_n - mono.size))
    n_frames = max(1, 1 + (mono.size - fft_n) // hop)
    win = np.hanning(fft_n)
    # Strided frame matrix
    idx = np.arange(fft_n)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = mono[idx] * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1))  # (n_frames, n_bins)
    peak = max(float(np.max(spec)), 1e-12)
    db = 20.0 * np.log10(np.maximum(spec / peak, 1e-12))
    norm = np.clip((db + db_range) / db_range, 0.0, 1.0)  # (n_frames, n_bins)

    # Resample to (h, w) with low frequencies at bottom, high frequencies at top
    x_src = np.linspace(0, n_frames - 1, w)
    y_src = np.linspace(spec.shape[1] - 1, 0, h)
    xi = np.clip(np.round(x_src).astype(np.int64), 0, n_frames - 1)
    yi = np.clip(np.round(y_src).astype(np.int64), 0, spec.shape[1] - 1)
    grid = norm[xi[:, None], yi[None, :]].T  # (h, w)
    rgb = _colormap_magma(grid)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_encode_rgb_png(rgb))
    return dest


def render_waveform_png(
    buf: AudioBuffer,
    out_path: str | Path,
    *,
    width: int = 800,
    height: int = 200,
) -> Path:
    """Render a stereo waveform overview of ``buf`` as a zero-dependency RGB PNG."""
    validate_audio_buffer(buf, parameter="buf")
    w, h = _validate_dims(width, height)

    rgb = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
    mid_l = h // 4
    mid_r = (3 * h) // 4
    half_h = max(4, h // 4 - 4)

    # Centerlines
    rgb[mid_l, :, :] = (45, 55, 72)
    rgb[mid_r, :, :] = (45, 55, 72)
    rgb[h // 2, :, :] = (32, 38, 50)

    n = buf.num_samples
    if n > 0:
        edges = np.linspace(0, n, w + 1, dtype=np.int64)
        colors = ((72, 196, 255), (120, 232, 168))
        mids = (mid_l, mid_r)
        for ch in range(2):
            arr = buf.data[ch]
            col = colors[ch]
            cy = mids[ch]
            for x in range(w):
                s0 = int(edges[x])
                s1 = max(s0 + 1, int(edges[x + 1]))
                seg = arr[s0 : min(s1, n)]
                if seg.size == 0:
                    continue
                lo = float(np.min(seg))
                hi = float(np.max(seg))
                y0 = int(np.clip(round(cy - hi * half_h), 0, h - 1))
                y1 = int(np.clip(round(cy - lo * half_h), 0, h - 1))
                if y0 > y1:
                    y0, y1 = y1, y0
                rgb[y0 : y1 + 1, x, :] = col

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_encode_rgb_png(rgb))
    return dest


def render_waveform_svg(
    buf: AudioBuffer,
    out_path: str | Path | None = None,
    *,
    width: int = 800,
    height: int = 200,
) -> str:
    """Render a stereo waveform SVG string (optionally saving to ``out_path``)."""
    validate_audio_buffer(buf, parameter="buf")
    w, h = _validate_dims(width, height)

    mid_l = h * 0.25
    mid_r = h * 0.75
    amp = max(4.0, h * 0.22)
    n = buf.num_samples
    bins = min(w, max(64, w))

    paths: list[str] = []
    colors = ("#48c4ff", "#78e8a8")
    mids = (mid_l, mid_r)
    if n > 0:
        edges = np.linspace(0, n, bins + 1, dtype=np.int64)
        for ch in range(2):
            arr = buf.data[ch]
            cy = mids[ch]
            top_pts: list[str] = []
            bot_pts: list[str] = []
            for i in range(bins):
                s0 = int(edges[i])
                s1 = max(s0 + 1, int(edges[i + 1]))
                seg = arr[s0 : min(s1, n)]
                if seg.size == 0:
                    continue
                x = (i / max(1, bins - 1)) * w
                y_hi = cy - float(np.max(seg)) * amp
                y_lo = cy - float(np.min(seg)) * amp
                top_pts.append(f"{x:.1f},{y_hi:.1f}")
                bot_pts.append(f"{x:.1f},{y_lo:.1f}")
            poly = " ".join(top_pts + list(reversed(bot_pts)))
            paths.append(
                f'  <polygon points="{poly}" fill="{colors[ch]}" fill-opacity="0.85" stroke="none"/>'
            )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  <rect width="{w}" height="{h}" fill="#12161e"/>\n'
        f'  <line x1="0" y1="{mid_l:.1f}" x2="{w}" y2="{mid_l:.1f}" stroke="#2d3748" stroke-width="1"/>\n'
        f'  <line x1="0" y1="{mid_r:.1f}" x2="{w}" y2="{mid_r:.1f}" stroke="#2d3748" stroke-width="1"/>\n'
        + "\n".join(paths)
        + ("\n" if paths else "")
        + "</svg>\n"
    )
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg


def render_loudness_svg(
    buf: AudioBuffer,
    out_path: str | Path | None = None,
    *,
    width: int = 800,
    height: int = 240,
    window_s: float = 0.4,
    hop_s: float = 0.1,
    db_min: float = -60.0,
    db_max: float = 0.0,
) -> str:
    """Render a momentary loudness curve SVG (optionally saving to ``out_path``)."""
    validate_audio_buffer(buf, parameter="buf")
    w, h = _validate_dims(width, height)
    if not math.isfinite(float(window_s)) or float(window_s) <= 0.0:
        raise ParameterValidationError(
            f"window_s must be finite and > 0, got {window_s}",
            parameter="window_s",
            value=window_s,
        )
    if not math.isfinite(float(hop_s)) or float(hop_s) <= 0.0:
        raise ParameterValidationError(
            f"hop_s must be finite and > 0, got {hop_s}",
            parameter="hop_s",
            value=hop_s,
        )
    if not math.isfinite(float(db_min)):
        raise ParameterValidationError(
            f"db_min must be finite, got {db_min}",
            parameter="db_min",
            value=db_min,
        )
    if not math.isfinite(float(db_max)) or float(db_max) <= float(db_min):
        raise ParameterValidationError(
            f"db_max must be finite and > db_min ({db_min}), got {db_max}",
            parameter="db_max",
            value=db_max,
        )

    win_n = max(64, round(float(window_s) * SAMPLE_RATE))
    hop_n = max(32, round(float(hop_s) * SAMPLE_RATE))
    n = buf.num_samples
    pad_l, pad_r, pad_t, pad_b = 48.0, 16.0, 16.0, 28.0
    plot_w = max(10.0, w - pad_l - pad_r)
    plot_h = max(10.0, h - pad_t - pad_b)

    vals_db: list[float] = []
    if n > 0:
        power = 0.5 * (
            buf.data[0].astype(np.float64) ** 2 + buf.data[1].astype(np.float64) ** 2
        )
        if n <= win_n:
            rms = math.sqrt(max(float(np.mean(power)), 1e-12))
            vals_db.append(max(db_min, min(db_max, 20.0 * math.log10(rms))))
        else:
            csum = np.concatenate(([0.0], np.cumsum(power)))
            starts = np.arange(0, n - win_n + 1, hop_n)
            means = (csum[starts + win_n] - csum[starts]) / float(win_n)
            db_arr = 10.0 * np.log10(np.maximum(means, 1e-12))
            vals_db = [float(np.clip(v, db_min, db_max)) for v in db_arr]

    grid_lines: list[str] = []
    for db_tick in (-60, -48, -36, -24, -14, -6, 0):
        if db_min <= db_tick <= db_max:
            frac = (db_max - db_tick) / (db_max - db_min)
            y = pad_t + frac * plot_h
            grid_lines.append(
                f'  <line x1="{pad_l:.1f}" y1="{y:.1f}" x2="{w - pad_r:.1f}" y2="{y:.1f}" stroke="#263042" stroke-width="1"/>'
            )
            grid_lines.append(
                f'  <text x="{pad_l - 6:.1f}" y="{y + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end" font-family="monospace">{db_tick}dB</text>'
            )

    poly_el = ""
    if vals_db:
        pts: list[str] = []
        denom = max(1, len(vals_db) - 1)
        for i, v in enumerate(vals_db):
            x = pad_l + (i / denom) * plot_w
            y = pad_t + ((db_max - v) / (db_max - db_min)) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")
        poly_el = f'  <polyline points="{" ".join(pts)}" fill="none" stroke="#f59e0b" stroke-width="2"/>\n'

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  <rect width="{w}" height="{h}" fill="#12161e"/>\n'
        + "\n".join(grid_lines)
        + "\n"
        + poly_el
        + "</svg>\n"
    )
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg


def render_spectrum_svg(
    buf: AudioBuffer,
    out_path: str | Path | None = None,
    *,
    width: int = 800,
    height: int = 240,
    n_fft: int = 4096,
    db_range: float = 80.0,
) -> str:
    """Render an averaged log-frequency spectrum SVG (20 Hz–20 kHz)."""
    validate_audio_buffer(buf, parameter="buf")
    w, h = _validate_dims(width, height)
    if db_range <= 0.0 or not math.isfinite(db_range):
        raise ParameterValidationError(
            f"db_range must be > 0, got {db_range}",
            parameter="db_range",
            value=db_range,
        )

    fft_n = max(256, int(n_fft))
    hop = fft_n // 2
    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    if mono.size < fft_n:
        mono = np.pad(mono, (0, fft_n - mono.size))
    n_frames = max(1, 1 + (mono.size - fft_n) // hop)
    win = np.hanning(fft_n)
    idx = np.arange(fft_n)[None, :] + (np.arange(n_frames) * hop)[:, None]
    spec = np.abs(np.fft.rfft(mono[idx] * win[None, :], axis=1))
    mean_mag = np.mean(spec, axis=0)
    peak = max(float(np.max(mean_mag)), 1e-12)
    db = 20.0 * np.log10(np.maximum(mean_mag / peak, 1e-12))
    freqs = np.fft.rfftfreq(fft_n, d=1.0 / SAMPLE_RATE)

    pad_l, pad_r, pad_t, pad_b = 48.0, 16.0, 16.0, 28.0
    plot_w = max(10.0, w - pad_l - pad_r)
    plot_h = max(10.0, h - pad_t - pad_b)
    f_min, f_max = 20.0, 20000.0
    log_min, log_max = math.log10(f_min), math.log10(f_max)

    grid: list[str] = []
    for f_tick in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
        x = pad_l + ((math.log10(f_tick) - log_min) / (log_max - log_min)) * plot_w
        label = f"{f_tick // 1000}k" if f_tick >= 1000 else str(f_tick)
        grid.append(
            f'  <line x1="{x:.1f}" y1="{pad_t:.1f}" x2="{x:.1f}" y2="{h - pad_b:.1f}" stroke="#263042" stroke-width="1"/>'
        )
        grid.append(
            f'  <text x="{x:.1f}" y="{h - 8:.1f}" fill="#94a3b8" font-size="10" text-anchor="middle" font-family="monospace">{label}</text>'
        )

    mask = (freqs >= f_min) & (freqs <= f_max)
    pts: list[str] = []
    for f_val, db_val in zip(freqs[mask], db[mask], strict=True):
        x = (
            pad_l
            + ((math.log10(float(f_val)) - log_min) / (log_max - log_min)) * plot_w
        )
        y = pad_t + (np.clip(-float(db_val), 0.0, db_range) / db_range) * plot_h
        pts.append(f"{x:.1f},{y:.1f}")

    poly = (
        f'  <polyline points="{" ".join(pts)}" fill="none" stroke="#38bdf8" stroke-width="1.8"/>\n'
        if pts
        else ""
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  <rect width="{w}" height="{h}" fill="#12161e"/>\n'
        + "\n".join(grid)
        + "\n"
        + poly
        + "</svg>\n"
    )
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg
