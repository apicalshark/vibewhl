"""True stereo convolution reverb with sculpted cinema/studio impulse responses."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, lfilter_zi, sosfilt, sosfiltfilt

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

# (rt60_sec, pre_delay_ms, er_level, damping_hz, seed)
REVERB_PRESETS: dict[str, tuple[float, float, float, float, int]] = {
    "tight_room": (0.55, 8.0, 0.55, 7200.0, 101),
    "studio_plate": (1.60, 18.0, 0.35, 8500.0, 202),
    "concert_hall": (2.60, 28.0, 0.45, 5800.0, 303),
    "cinema_cathedral": (4.20, 40.0, 0.40, 4800.0, 404),
    "shimmer": (5.00, 35.0, 0.25, 7000.0, 505),
    "supermassive": (8.00, 55.0, 0.30, 6500.0, 606),
}


@lru_cache(maxsize=16)
def _generate_ir_cached(
    preset: str = "concert_hall",
    *,
    rt60_sec: float | None = None,
    pre_delay_ms: float | None = None,
    damping_hz: float | None = None,
    true_stereo: bool = False,
) -> np.ndarray:
    """Synthesize a high-density, decorrelated stereo Impulse Response `(2, N)` @ 48 kHz.

    When ``true_stereo=True`` returns a 4-channel matrix ``(4, N)`` laid out as
    ``[L->L, L->R, R->L, R->R]`` for true-stereo convolution.  The default
    ``(2, N)`` result is preserved for backward compatibility.
    """
    if preset not in REVERB_PRESETS:
        valid = ", ".join(sorted(REVERB_PRESETS))
        raise ValueError(f"Unknown reverb preset '{preset}'. Available: {valid}")

    p_rt60, p_pre, er_lvl, p_damp, seed = REVERB_PRESETS[preset]
    rt60 = float(rt60_sec if rt60_sec is not None else p_rt60)
    pre_ms = float(pre_delay_ms if pre_delay_ms is not None else p_pre)
    damp = float(damping_hz if damping_hz is not None else p_damp)

    rng = np.random.default_rng(seed)
    pre_samps = max(0, round((pre_ms / 1000.0) * SAMPLE_RATE))
    tail_samps = max(SAMPLE_RATE // 4, round(min(rt60 * 1.15, 6.0) * SAMPLE_RATE))
    total = pre_samps + tail_samps

    ir = np.zeros((2, total), dtype=np.float32)

    # 1. Early reflections (decorrelated L/R room taps between 6ms and 55ms)
    er_times_ms = np.array([7.3, 12.1, 17.8, 23.4, 31.2, 39.7, 48.5], dtype=np.float64)
    for idx, t_ms in enumerate(er_times_ms):
        amp = er_lvl * (0.76**idx)
        for ch in range(2):
            jitter = float(rng.uniform(-1.6, 1.6))
            pos = pre_samps + max(1, round(((t_ms + jitter) / 1000.0) * SAMPLE_RATE))
            if pos < total:
                sign = 1.0 if rng.random() > 0.5 else -1.0
                ir[ch, pos] += float(sign * amp)

    # 2. Diffuse late tail with two-band frequency-dependent decay (highs decay faster)
    t = np.arange(tail_samps, dtype=np.float64) / SAMPLE_RATE
    # Smooth onset ramp (~25ms) so tail blooms naturally behind early reflections
    onset = np.clip(t / 0.025, 0.0, 1.0)
    decay_low = np.exp(-6.907755 * t / max(0.1, rt60)) * onset
    decay_high = np.exp(-6.907755 * t / max(0.08, rt60 * 0.42)) * onset

    sos_lp = butter(2, min(damp, SAMPLE_RATE * 0.45), btype="low", fs=SAMPLE_RATE, output="sos")
    sos_hp = butter(2, min(damp, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos")

    # Blend a coherent hall core with decorrelated stereo diffusion for lush, phase-safe width
    common_noise = rng.standard_normal(tail_samps)
    for ch in range(2):
        side_noise = rng.standard_normal(tail_samps)
        noise = 0.55 * common_noise + 0.83 * side_noise
        low_band = sosfilt(sos_lp, noise) * decay_low
        high_band = sosfilt(sos_hp, noise) * decay_high * 0.55
        ir[ch, pre_samps:] += (low_band + high_band).astype(np.float32)

    # Normalize EACH channel to unit L2 energy (pooled normalization left a
    # ~0.13 dB inter-channel imbalance depending on the random draws).
    for ch in range(2):
        ch_norm = float(np.sqrt(np.sum(ir[ch].astype(np.float64) ** 2)))
        if ch_norm > 1e-9:
            ir[ch] = (ir[ch] / ch_norm).astype(np.float32)
    if not true_stereo:
        return ir

    # True-stereo 4-channel matrix [L->L, L->R, R->L, R->R]: the same-tune
    # diagonal terms carry the direct room response; cross-feed terms add
    # decorrelated opposite-ear diffusion at a gentle level.
    rng_cross = np.random.default_rng(seed + 7919)
    tail_len = total - pre_samps
    t_tail = np.arange(tail_len, dtype=np.float64) / SAMPLE_RATE
    onset_tail = np.clip(t_tail / 0.030, 0.0, 1.0)
    decay_cross = np.exp(-6.907755 * t_tail / max(0.1, rt60 * 0.85)) * onset_tail
    cross = np.zeros((2, total), dtype=np.float32)
    for ch in range(2):
        nz = rng_cross.standard_normal(tail_len)
        nz = sosfilt(sos_lp, nz) * decay_cross
        cross[ch, pre_samps:] = nz.astype(np.float32)
    cross_energy = float(np.sqrt(np.sum(cross.astype(np.float64) ** 2) / 2.0))
    if cross_energy > 1e-9:
        # Cross terms sit ~-6 dB relative to the already-normalized main diagonal (l2_norm == 1.0).
        cross = (cross * (0.5 / cross_energy)).astype(np.float32)
    matrix = np.vstack([
        ir[0:1],
        cross[0:1],
        cross[1:2],
        ir[1:2],
    ]).astype(np.float32)
    # Normalize overall matrix energy to keep wet gain comparable to 2ch IR.
    mat_norm = float(np.sqrt(np.sum(matrix.astype(np.float64) ** 2) / 2.0))
    if mat_norm > 1e-9:
        matrix = (matrix / mat_norm).astype(np.float32)
    return matrix


def generate_ir(
    preset: str = "concert_hall",
    *,
    rt60_sec: float | None = None,
    pre_delay_ms: float | None = None,
    damping_hz: float | None = None,
    true_stereo: bool = False,
) -> np.ndarray:
    """Return a writable copy of the cached generated impulse response."""
    return _generate_ir_cached(
        preset,
        rt60_sec=rt60_sec,
        pre_delay_ms=pre_delay_ms,
        damping_hz=damping_hz,
        true_stereo=true_stereo,
    ).copy()


def _load_ir_channels(ir_path: str | Path) -> np.ndarray:
    """Load a 2-channel or 4-channel convolution IR as float32 ``(C, M)`` at 48 kHz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    frames, sr = sf.read(str(ir_path), dtype="float32", always_2d=True)
    arr = frames.T.astype(np.float32)  # (C, M)
    channels = arr.shape[0]
    if channels not in (2, 4):
        if channels == 1:
            arr = np.vstack([arr, arr])
        else:
            raise ValueError(
                f"Convolution IR must be mono, stereo, or 4-channel true stereo; got {channels} channels"
            )
    if int(sr) != SAMPLE_RATE:
        up = SAMPLE_RATE
        down = int(sr)
        from math import gcd

        g = gcd(up, down)
        arr = resample_poly(arr, up // g, down // g, axis=1).astype(np.float32)
    if arr.shape[0] == 4:
        # True-stereo 4-channel matrix [LL, LR, RL, RR]: use pooled matrix norm
        # (matching _generate_ir_cached) so cross-feed ratios and stereo imaging
        # stay intact while keeping wet gain calibrated to 2-channel IRs.
        mat_norm = float(np.sqrt(np.sum(arr.astype(np.float64) ** 2) / 2.0))
        if mat_norm > 1e-12:
            arr = (arr / mat_norm).astype(np.float32)
    else:
        # Normalize EACH channel to unit L2 energy (same convention as 2-channel
        # generated IRs) so wet levels stay predictable and balanced.
        for ch in range(arr.shape[0]):
            ch_norm = float(np.sqrt(np.sum(arr[ch].astype(np.float64) ** 2)))
            if ch_norm > 1e-12:
                arr[ch] = (arr[ch] / ch_norm).astype(np.float32)
    return arr


def stereo_ir_to_true_stereo(
    ir: np.ndarray,
    *,
    crossfeed: float = 0.55,
    cross_delay_ms: float = 7.5,
) -> np.ndarray:
    """Promote a 2-channel stereo IR ``(2, M)`` to a 4-channel ``[LL, LR, RL, RR]`` matrix.

    Uses slightly asymmetric cross-channel reflection delays and preserves total
    IR energy so wet level matches the original 2-channel IR. If ``ir`` is
    already 4-channel, it is returned unchanged.
    """
    arr = np.asarray(ir, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 4:
        return arr
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"stereo_ir_to_true_stereo expects shape (2, M) or (4, M), got {arr.shape}")
    m = arr.shape[1]
    if m == 0:
        return np.zeros((4, 0), dtype=np.float32)
    cf = float(np.clip(crossfeed, 0.0, 1.0))
    d_lr = min(m - 1, max(1, round(cross_delay_ms * 1e-3 * SAMPLE_RATE)))
    d_rl = min(m - 1, max(1, round(cross_delay_ms * 1.17 * 1e-3 * SAMPLE_RATE)))
    ll = arr[0].copy()
    rr = arr[1].copy()
    lr = np.zeros(m, dtype=np.float32)
    rl = np.zeros(m, dtype=np.float32)
    if d_lr < m:
        lr[d_lr:] = cf * arr[1, : m - d_lr]
    if d_rl < m:
        rl[d_rl:] = cf * arr[0, : m - d_rl]
    matrix = np.vstack([ll, lr, rl, rr]).astype(np.float32)
    orig_energy = float(np.sum(arr.astype(np.float64) ** 2))
    mat_energy = float(np.sum(matrix.astype(np.float64) ** 2))
    if orig_energy > 1e-12 and mat_energy > 1e-12:
        matrix *= float(np.sqrt(orig_energy / mat_energy))
    return matrix


def _validate_tail_sec(tail_sec: float | None) -> float | None:
    """Validate optional tail_sec duration (must be finite and non-negative)."""
    if tail_sec is None:
        return None
    val = float(tail_sec)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"tail_sec must be a non-negative finite duration in seconds; got {tail_sec}")
    return val


def _apply_ir(
    buf: AudioBuffer,
    ir: np.ndarray,
    *,
    hp_hz: float,
    lp_hz: float,
    preserve_tail: bool = False,
    tail_sec: float | None = None,
) -> np.ndarray:
    """Convolve ``buf`` with a 2-channel dual-mono or 4-channel true-stereo IR.

    By default (``preserve_tail=False`` and ``tail_sec=None``), the reverb tail
    is truncated at the input length ``n``.  Set ``preserve_tail=True`` to retain
    the full ``n + m - 1`` convolution tail, or ``tail_sec`` to extend output up
    to ``min(n + m - 1, n + round(tail_sec * SAMPLE_RATE))`` with a smooth
    cosine fade-out when truncated before ``n + m - 1``.
    """
    validated_tail = _validate_tail_sec(tail_sec)
    n = buf.num_samples
    m = ir.shape[1]
    if m == 0:
        return np.zeros((2, n), dtype=np.float32)

    full_len = n + m - 1
    if validated_tail is not None:
        tail_samples = round(validated_tail * SAMPLE_RATE)
        out_len = min(full_len, n + tail_samples)
        apply_fade = tail_samples > 0 and out_len < full_len
    elif preserve_tail:
        out_len = full_len
        apply_fade = False
    else:
        out_len = n
        apply_fade = False

    if ir.ndim == 2 and ir.shape[0] == 4:
        # [LL, LR, RL, RR]: L input -> LL to L + LR to R; R input -> RL to L + RR to R.
        x_l = buf.data[0]
        x_r = buf.data[1]
        wet_l = fftconvolve(x_l, ir[0], mode="full")[:out_len] + fftconvolve(x_r, ir[2], mode="full")[:out_len]
        wet_r = fftconvolve(x_l, ir[1], mode="full")[:out_len] + fftconvolve(x_r, ir[3], mode="full")[:out_len]
    else:
        wet_l = fftconvolve(buf.data[0], ir[0], mode="full")[:out_len]
        wet_r = fftconvolve(buf.data[1], ir[1], mode="full")[:out_len]
    wet_arr = np.vstack([wet_l, wet_r]).astype(np.float32)

    if hp_hz > 20.0:
        sos_hp = butter(2, min(hp_hz, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos")
        wet_arr[0] = sosfilt(sos_hp, wet_arr[0]).astype(np.float32)
        wet_arr[1] = sosfilt(sos_hp, wet_arr[1]).astype(np.float32)
    if lp_hz < SAMPLE_RATE * 0.45:
        sos_lp = butter(2, lp_hz, btype="low", fs=SAMPLE_RATE, output="sos")
        wet_arr[0] = sosfilt(sos_lp, wet_arr[0]).astype(np.float32)
        wet_arr[1] = sosfilt(sos_lp, wet_arr[1]).astype(np.float32)

    if apply_fade:
        fade_len = min(round(0.015 * SAMPLE_RATE), out_len - n)
        if fade_len == 1:
            wet_arr[:, -1] = 0.0
        elif fade_len > 1:
            fade = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_len, dtype=np.float64)))
            fade[-1] = 0.0
            wet_arr[:, -fade_len:] *= fade.astype(np.float32)[np.newaxis, :]
    return wet_arr


def convolve_reverb(
    buf: AudioBuffer,
    *,
    preset: str = "concert_hall",
    wet: float = 0.28,
    dry: float = 1.0,
    rt60_sec: float | None = None,
    pre_delay_ms: float | None = None,
    hp_hz: float = 250.0,
    lp_hz: float = 7500.0,
    ir_path: str | Path | None = None,
    ir_name: str | None = None,
    true_stereo: bool = True,
    preserve_tail: bool = False,
    tail_sec: float | None = None,
) -> AudioBuffer:
    """Apply true stereo convolution reverb with Abbey Road return filtering.

    2-channel IRs are convolved dual-mono (or seeded into a 4-channel
    true-stereo matrix when ``true_stereo`` is true and using a generated IR);
    4-channel IR WAVs are interpreted as ``[LL, LR, RL, RR]`` true-stereo and
    mixed with full cross-feed. Pass ``ir_name`` (e.g. ``'openair-york-minster'``)
    to fetch and convolve a curated on-demand OpenAIR measured space.

    By default output length matches ``buf.num_samples``. Pass
    ``preserve_tail=True`` to retain the full ``n + m - 1`` reverb tail with
    zero-padded dry audio, or ``tail_sec`` to extend output by up to
    ``tail_sec`` seconds with a smooth cosine fade-out when truncated.
    """
    _validate_tail_sec(tail_sec)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    resolved_ir_path = ir_path
    if resolved_ir_path is None and ir_name is not None:
        from vibewhl.assets import ensure_ir

        resolved_ir_path = ensure_ir(ir_name)

    if resolved_ir_path is not None:
        ir = _load_ir_channels(resolved_ir_path)
        if ir_name is not None and true_stereo and ir.shape[0] == 2:
            ir = stereo_ir_to_true_stereo(ir)
    else:
        # Generated IRs use the true-stereo matrix unless explicitly disabled.
        ir = generate_ir(
            preset=preset,
            rt60_sec=rt60_sec,
            pre_delay_ms=pre_delay_ms,
            true_stereo=bool(true_stereo),
        )

    wet_arr = _apply_ir(
        buf,
        ir,
        hp_hz=hp_hz,
        lp_hz=lp_hz,
        preserve_tail=preserve_tail,
        tail_sec=tail_sec,
    )
    out_len = wet_arr.shape[1]
    if out_len > buf.num_samples:
        dry_arr = np.zeros((2, out_len), dtype=np.float32)
        dry_arr[:, : buf.num_samples] = buf.data
    else:
        dry_arr = buf.data
    out = float(dry) * dry_arr + float(wet) * wet_arr
    return AudioBuffer(out.astype(np.float32))


def _grain_pitch_shift(buf: AudioBuffer, semitones: float) -> AudioBuffer:
    """Lightweight Hann-windowed granular pitch shifter (used for shimmer feedback)."""
    if buf.num_samples == 0 or abs(semitones) < 1e-6:
        return AudioBuffer(buf.data.copy())
    n = buf.num_samples
    ratio = float(2.0 ** (semitones / 12.0))
    grain = 2048 if n >= 4096 else max(64, n // 4)
    hop = max(1, grain // 4)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(grain, dtype=np.float64) / float(grain))
    seg_len = max(2, int(np.ceil(grain * ratio)))
    # Pad tail with zeros so every grain stays time-aligned and constant-pitch through sample n-1.
    src = np.pad(buf.data.astype(np.float64), ((0, 0), (0, seg_len)))
    out = np.zeros((2, n), dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)
    x_old = np.linspace(0.0, 1.0, seg_len)
    x_new = np.linspace(0.0, 1.0, grain)
    for pos in range(0, n, hop):
        chunk = src[:, pos : pos + seg_len]
        resampled = np.vstack([np.interp(x_new, x_old, chunk[ch]) for ch in range(2)])
        hi = min(n, pos + grain)
        ln = hi - pos
        if ln <= 0:
            break
        out[:, pos:hi] += resampled[:, :ln] * win[:ln][np.newaxis, :]
        norm[pos:hi] += win[:ln]
    norm = np.maximum(norm, 1e-3)
    return AudioBuffer((out / norm[np.newaxis, :]).astype(np.float32))


_FAUST_SHIMMER_DSP = """
declare name "shimmer_reverb";
import("stdfaust.lib");

t60      = hslider("t60", 4.0, 0.5, 30.0, 0.1);
shift    = hslider("shift", 12.0, -24.0, 24.0, 0.1);
fb       = hslider("feedback", 0.55, 0.0, 0.80, 0.01);
hp_hz    = hslider("hp_hz", 180.0, 20.0, 2000.0, 1.0);
lp_hz    = hslider("lp_hz", 8500.0, 500.0, 20000.0, 10.0);
size     = hslider("size", 1.4, 0.5, 5.0, 0.05);

fb_ch    = ef.transpose(2048, 512, shift) : fi.highpass(2, hp_hz) : fi.lowpass(2, lp_hz) : *(fb) : ma.tanh;
rev      = re.jpverb(t60, 0.25, size, 0.85, 0.25, 1.4, 0.9, 1.0, 0.75, 400.0, 4500.0);
band     = fi.highpass(2, hp_hz) : fi.lowpass(2, lp_hz);

process  = (((+, +) : rev) ~ (fb_ch, fb_ch)) : (band, band);
"""

_FAUST_SUPERMASSIVE_DSP = """
declare name "supermassive_reverb";
import("stdfaust.lib");

dt       = hslider("dt", 0.45, 0.05, 2.0, 0.01);
damp     = hslider("damp", 0.25, 0.0, 0.95, 0.01);
size     = hslider("size", 2.2, 0.5, 5.0, 0.05);
diff     = hslider("diff", 0.85, 0.0, 0.99, 0.01);
fb       = hslider("feedback", 0.65, 0.0, 0.85, 0.01);
shift    = hslider("shift", 12.0, -24.0, 24.0, 0.1);
hp_hz    = hslider("hp_hz", 180.0, 20.0, 2000.0, 1.0);
lp_hz    = hslider("lp_hz", 8500.0, 500.0, 20000.0, 10.0);

fb_ch    = ef.transpose(2048, 512, shift) : fi.highpass(2, hp_hz) : fi.lowpass(2, lp_hz) : *(fb * 0.65) : ma.tanh;
rev      = re.greyhole(dt, damp, size, diff, fb, 0.35, 1.6);
band     = fi.highpass(2, hp_hz) : fi.lowpass(2, lp_hz);

process  = (((+, +) : rev) ~ (fb_ch, fb_ch)) : (band, band);
"""


def _run_faust_shimmer_reverb(
    buf: AudioBuffer,
    *,
    supermassive: bool,
    rt60_sec: float,
    shift_semitones: float,
    feedback: float,
    hp_hz: float,
    lp_hz: float,
) -> np.ndarray:
    """Render Faust ``re.jpverb``/``re.greyhole`` + ``ef.transpose`` pitch-shifted feedback wet signal."""
    import dawdreamer as daw

    from vibewhl.core.faust_util import make_faust_processor_quiet

    engine = daw.RenderEngine(SAMPLE_RATE, 512)
    playback = engine.make_playback_processor("in", buf.data)
    proc_name = "supermassive_reverb" if supermassive else "shimmer_reverb"
    fx = make_faust_processor_quiet(engine, proc_name)
    fx.set_dsp_string(_FAUST_SUPERMASSIVE_DSP if supermassive else _FAUST_SHIMMER_DSP)
    fx.compile()

    hp = float(np.clip(hp_hz, 20.0, 2000.0))
    lp = float(np.clip(lp_hz, max(hp + 100.0, 500.0), 20000.0))
    shift = float(np.clip(shift_semitones, -24.0, 24.0))
    if supermassive:
        fb_val = float(np.clip(feedback, 0.0, 0.85))
        dt_val = float(np.clip(0.25 + 0.03 * float(rt60_sec), 0.1, 1.8))
        size_val = float(np.clip(1.4 + 0.12 * float(rt60_sec), 1.0, 4.5))
        params = {
            "dt": dt_val,
            "damp": 0.22,
            "size": size_val,
            "diff": 0.88,
            "feedback": fb_val,
            "shift": shift,
            "hp_hz": hp,
            "lp_hz": lp,
        }
    else:
        fb_val = float(np.clip(feedback, 0.0, 0.78))
        t60_val = float(np.clip(rt60_sec, 0.5, 30.0))
        params = {
            "t60": t60_val,
            "shift": shift,
            "feedback": fb_val,
            "hp_hz": hp,
            "lp_hz": lp,
            "size": float(np.clip(1.0 + 0.1 * t60_val, 0.8, 3.5)),
        }
    for desc in fx.get_parameters_description():
        name = desc["name"]
        for key, val in params.items():
            if name.endswith(f"/{key}"):
                fx.set_parameter(name, val)

    engine.load_graph([(playback, []), (fx, ["in"])])
    engine.render(buf.duration_seconds)
    out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(buf.num_samples).data


def shimmer_reverb(
    buf: AudioBuffer,
    *,
    preset: str = "shimmer",
    wet: float = 0.35,
    dry: float = 1.0,
    rt60_sec: float = 4.0,
    shift_semitones: float = 12.0,
    feedback: float = 0.55,
    hp_hz: float = 180.0,
    lp_hz: float = 8500.0,
) -> AudioBuffer:
    """Faust-backed shimmer / supermassive lush reverb with pitch-shifted feedback.

    Uses ``stdfaust.lib`` ``re.jpverb`` (``preset='shimmer'``) or ``re.greyhole``
    (``preset='supermassive'``) coupled with ``ef.transpose`` inside a band-limited,
    soft-saturated feedback loop.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if float(np.max(np.abs(buf.data))) == 0.0:
        return AudioBuffer.silence(buf.num_samples)
    key = str(preset).strip().lower()
    is_super = key in ("super", "supermassive", "super_massive", "massive")
    rt60_eff = max(float(rt60_sec), 7.0 if is_super else 2.5)
    shift_eff = float(shift_semitones)

    wet_arr = _run_faust_shimmer_reverb(
        buf,
        supermassive=is_super,
        rt60_sec=rt60_eff,
        shift_semitones=shift_eff,
        feedback=float(feedback),
        hp_hz=float(hp_hz),
        lp_hz=float(lp_hz),
    )
    if not np.all(np.isfinite(wet_arr)):
        wet_arr = np.nan_to_num(wet_arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(wet_arr)))
    if peak > 1.0:
        wet_arr = wet_arr * (1.0 / peak)
    out = float(dry) * buf.data.astype(np.float64) + float(wet) * wet_arr.astype(np.float64)
    return AudioBuffer(out.astype(np.float32))


def supermassive_reverb(
    buf: AudioBuffer,
    *,
    preset: str = "supermassive",
    wet: float = 0.35,
    dry: float = 1.0,
    rt60_sec: float = 8.0,
    shift_semitones: float = 12.0,
    feedback: float = 0.55,
    hp_hz: float = 180.0,
    lp_hz: float = 8500.0,
) -> AudioBuffer:
    """Supermassive wall-of-sound preset (shimmer reverb with long true-stereo decay)."""
    return shimmer_reverb(
        buf,
        preset=preset,
        wet=wet,
        dry=dry,
        rt60_sec=rt60_sec,
        shift_semitones=shift_semitones,
        feedback=feedback,
        hp_hz=hp_hz,
        lp_hz=lp_hz,
    )


def mono_below_hz(buf: AudioBuffer, cutoff_hz: float = 120.0) -> AudioBuffer:
    """Sum frequencies below `cutoff_hz` to rock-solid mono while preserving stereo highs."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 30.0, 500.0))
    # Zero-phase LR4-magnitude split applied to the SIDE signal only: mid is preserved
    # bit-exactly, and the complementary residual cannot bump at/above crossover
    # (the old causal residual structure measured +1.76 dB side gain at fc).
    x = buf.data.astype(np.float64)
    mid = 0.5 * (x[0] + x[1])
    side = 0.5 * (x[0] - x[1])
    sos_lp = butter(2, fc, btype="low", fs=SAMPLE_RATE, output="sos")
    if side.shape[0] > 64:
        side_low = sosfiltfilt(sos_lp, side)
    else:
        side_low = sosfilt(sos_lp, side)
    side_high = side - side_low
    out = np.vstack([mid + side_high, mid - side_high])
    return AudioBuffer(out.astype(np.float32))


def ping_pong_delay(
    buf: AudioBuffer,
    *,
    delay_seconds: float = 0.375,
    feedback: float = 0.32,
    mix: float = 0.22,
    hp_hz: float = 300.0,
    lp_hz: float = 5500.0,
) -> AudioBuffer:
    """Filtered stereo ping-pong delay (L -> R -> L bouncing echoes)."""
    if buf.num_samples == 0 or mix <= 0.0:
        return AudioBuffer(buf.data.copy())
    n = buf.num_samples
    d_samps = max(1, round(delay_seconds * SAMPLE_RATE))
    fb = float(np.clip(feedback, 0.0, 0.85))
    mono_in = 0.5 * (buf.data[0] + buf.data[1])

    wet_l = np.zeros(n, dtype=np.float32)
    wet_r = np.zeros(n, dtype=np.float32)
    # Unroll taps (fast vectorized accumulation — zero Python sample loop!)
    tap_gain = 1.0
    tap_idx = 1
    while tap_idx * d_samps < n and tap_gain > 1e-4:
        offset = tap_idx * d_samps
        if tap_idx % 2 == 1:
            wet_l[offset:] += mono_in[: n - offset] * tap_gain
        else:
            wet_r[offset:] += mono_in[: n - offset] * tap_gain
        tap_gain *= fb
        tap_idx += 1

    if hp_hz > 20.0:
        sos_hp = butter(2, min(hp_hz, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos")
        wet_l = sosfilt(sos_hp, wet_l).astype(np.float32)
        wet_r = sosfilt(sos_hp, wet_r).astype(np.float32)
    if lp_hz < SAMPLE_RATE * 0.45:
        sos_lp = butter(2, lp_hz, btype="low", fs=SAMPLE_RATE, output="sos")
        wet_l = sosfilt(sos_lp, wet_l).astype(np.float32)
        wet_r = sosfilt(sos_lp, wet_r).astype(np.float32)

    m = float(np.clip(mix, 0.0, 1.0))
    out = buf.data * (1.0 - 0.35 * m) + np.vstack([wet_l, wet_r]) * m
    return AudioBuffer(out)


def analog_saturate(buf: AudioBuffer, *, drive_db: float = 6.0, mix: float = 0.35) -> AudioBuffer:
    """Warm analog soft-clipping saturation with automatic level compensation."""
    if buf.num_samples == 0 or mix <= 0.0:
        return AudioBuffer(buf.data.copy())
    drive = float(10.0 ** (drive_db / 20.0))
    # Subtle asymmetric even+odd harmonic warmth. Divide by `drive` for unity
    # small-signal slope (the old max(1, tanh(drive)) denominator left +2.6 dB at
    # small levels); block the asymmetric term's DC locally.
    driven = buf.data.astype(np.float64) * drive
    wet = np.tanh(driven + 0.08 * (driven**2)) / drive
    a_dc = float(np.exp(-2.0 * np.pi * 10.0 / SAMPLE_RATE))
    zi_dc = lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
    lp_wet, _ = lfilter(
        [1.0 - a_dc], [1.0, -a_dc], wet, axis=1, zi=zi_dc[:, np.newaxis] * wet[:, :1]
    )
    wet = wet - lp_wet
    m = float(np.clip(mix, 0.0, 1.0))
    return AudioBuffer(((1.0 - m) * buf.data + m * wet).astype(np.float32))
