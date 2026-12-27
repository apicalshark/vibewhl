"""Pure-NumPy/SciPy sidechain spectral ducking and automatic vocal rider DSP."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError, validate_finite_float

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline


def _validate_range(name: str, value: float, lo: float, hi: float) -> float:
    val = validate_finite_float(name, value)
    if not (lo <= val <= hi):
        raise ParameterValidationError(
            f"{name} must be in [{lo}, {hi}], got {val}",
            parameter=name,
            value=val,
        )
    return val


def _align_sidechain(sidechain: AudioBuffer, num_samples: int) -> np.ndarray:
    """Pad or trim sidechain audio to ``(2, num_samples)`` float32."""
    sc = sidechain.data.astype(np.float32, copy=False)
    if sc.shape[1] == num_samples:
        return sc
    if sc.shape[1] > num_samples:
        return sc[:, :num_samples]
    out = np.zeros((2, num_samples), dtype=np.float32)
    out[:, : sc.shape[1]] = sc
    return out


def spectral_sidechain_duck(
    buf: AudioBuffer,
    *,
    sidechain: AudioBuffer | None = None,
    threshold_db: float = -24.0,
    ratio: float = 4.0,
    max_reduction_db: float = 12.0,
    min_hz: float = 200.0,
    max_hz: float = 8000.0,
    attack_ms: float = 10.0,
    release_ms: float = 80.0,
    n_fft: int = 1024,
    hop_length: int = 256,
    mix: float = 1.0,
) -> AudioBuffer:
    """Frequency-selective STFT sidechain ducker (carves space for a sidechain signal).

    When ``sidechain`` is provided, attenuates only the frequency bins of ``buf``
    where the sidechain exceeds ``threshold_db`` within ``[min_hz, max_hz]``.
    When ``sidechain`` is ``None``, self-keys on ``buf`` cleanly.
    """
    buf = validate_audio_buffer(buf, parameter="buf")
    if sidechain is not None:
        sidechain = validate_audio_buffer(sidechain, parameter="sidechain")
    thresh = _validate_range("threshold_db", threshold_db, -80.0, 0.0)
    rat = _validate_range("ratio", ratio, 1.0, 20.0)
    max_red = _validate_range("max_reduction_db", max_reduction_db, 0.0, 48.0)
    lo_hz = _validate_range("min_hz", min_hz, 20.0, 20000.0)
    hi_hz = _validate_range("max_hz", max_hz, 40.0, 22000.0)
    att_ms = _validate_range("attack_ms", attack_ms, 0.5, 500.0)
    rel_ms = _validate_range("release_ms", release_ms, 5.0, 2000.0)
    m = _validate_range("mix", mix, 0.0, 1.0)
    fft = int(_validate_range("n_fft", float(n_fft), 256.0, 8192.0))
    hop = int(_validate_range("hop_length", float(hop_length), 64.0, float(fft // 2)))
    if hi_hz < lo_hz:
        raise ParameterValidationError(
            f"max_hz ({hi_hz}) must be >= min_hz ({lo_hz})",
            parameter="max_hz",
            value=hi_hz,
        )

    if buf.num_samples == 0 or m <= 0.0 or max_red <= 0.0 or rat <= 1.0 + 1e-6:
        return AudioBuffer(buf.data.copy())

    from scipy import fft as sp_fft
    from scipy import signal

    n = buf.num_samples
    sr = buf.sample_rate
    dry = buf.data.astype(np.float32, copy=False)
    key_arr = _align_sidechain(sidechain, n) if sidechain is not None else dry
    nperseg = min(fft, max(64, n))
    nfft = 2 * nperseg
    noverlap = min(nperseg - 1, max(0, nperseg - min(hop, max(16, nperseg // 2))))
    eff_hop = max(1, nperseg - noverlap)

    freqs, _, z_buf_l = signal.stft(
        dry[0], fs=sr, nperseg=nperseg, noverlap=noverlap, nfft=nfft, window="hann"
    )
    _, _, z_buf_r = signal.stft(
        dry[1], fs=sr, nperseg=nperseg, noverlap=noverlap, nfft=nfft, window="hann"
    )
    key_mono = 0.5 * (key_arr[0] + key_arr[1])
    _, _, z_key = signal.stft(
        key_mono, fs=sr, nperseg=nperseg, noverlap=noverlap, nfft=nfft, window="hann"
    )

    # Parseval calibration for Hann window at nfft = 2 * nperseg so a 0 dBFS sine
    # or broadband signal registers accurately in dBFS inside its perceptual band.
    win = signal.get_window("hann", nperseg, fftbins=True).astype(np.float64)
    parseval_scale = (float(np.sum(win)) ** 2) / max(
        float(0.25 * nfft * np.sum(win * win)), 1e-12
    )
    power_key = (np.abs(z_key).astype(np.float64) ** 2) * parseval_scale

    # Overlapping perceptual ERB triangular filterbank
    nyq = 0.5 * float(sr)

    def _hz_to_erb(f_hz: float) -> float:
        return 21.4 * math.log10(1.0 + 0.00437 * max(0.0, f_hz))

    def _erb_to_hz(erb_val: float) -> float:
        return (10.0 ** (erb_val / 21.4) - 1.0) / 0.00437

    n_bands = 20
    erb_edges = np.linspace(_hz_to_erb(20.0), _hz_to_erb(nyq), n_bands + 2)
    hz_edges = np.array([_erb_to_hz(float(e)) for e in erb_edges], dtype=np.float64)
    n_bins = freqs.size
    fb = np.zeros((n_bands, n_bins), dtype=np.float64)
    for b in range(n_bands):
        f_lo_b, f_mid_b, f_hi_b = hz_edges[b], hz_edges[b + 1], hz_edges[b + 2]
        up = (freqs - f_lo_b) / max(f_mid_b - f_lo_b, 1e-6)
        dn = (f_hi_b - freqs) / max(f_hi_b - f_mid_b, 1e-6)
        tri = np.maximum(0.0, np.minimum(up, dn))
        if np.sum(tri) <= 1e-12:
            nearest = int(np.argmin(np.abs(freqs - f_mid_b)))
            tri[nearest] = 1.0
        fb[b] = tri

    # Aggregate sidechain power per perceptual band with perceptual band-density
    # calibration so broadband signals (e.g. -14 dBFS stems) trigger at -24 dB.
    band_power = (fb @ power_key) * math.sqrt(float(n_bands))  # (n_bands, n_frames)
    band_db = 10.0 * np.log10(np.maximum(band_power, 1e-12))
    # Soft-knee (3 dB) gain reduction per perceptual band
    knee_db = 3.0
    diff_db = band_db - thresh
    over = np.where(
        diff_db <= -0.5 * knee_db,
        0.0,
        np.where(
            diff_db >= 0.5 * knee_db,
            diff_db,
            ((diff_db + 0.5 * knee_db) ** 2) / (2.0 * knee_db),
        ),
    )
    raw_band_red_db = np.minimum(max_red, over * (1.0 - 1.0 / rat))

    # Frame-rate attack/release smoothing per perceptual band
    frame_sr = float(sr) / float(eff_hop)
    a_att = math.exp(-1.0 / max(1e-3, (att_ms / 1000.0) * frame_sr))
    a_rel = math.exp(-1.0 / max(1e-3, (rel_ms / 1000.0) * frame_sr))
    smooth_band_red = np.empty_like(raw_band_red_db)
    prev = np.zeros(n_bands, dtype=np.float64)
    for t_idx in range(raw_band_red_db.shape[1]):
        cur = raw_band_red_db[:, t_idx]
        coeff = np.where(cur > prev, a_att, a_rel)
        prev = coeff * prev + (1.0 - coeff) * cur
        smooth_band_red[:, t_idx] = prev

    # Smoothly project per-band reduction back to STFT bins
    fb_col_sum = np.sum(fb, axis=0, keepdims=True)
    fb_proj = np.where(fb_col_sum > 1e-12, fb / np.maximum(fb_col_sum, 1e-12), 0.0)
    bin_red_db = fb_proj.T @ smooth_band_red  # (n_bins, n_frames)

    # Taper [min_hz, max_hz] band mask with raised-cosine rolloff (no brickwall Gibbs ringing)
    lo_trans = max(20.0, 0.20 * lo_hz)
    hi_trans = max(40.0, 0.20 * hi_hz)
    lo_edge = np.clip((freqs - (lo_hz - lo_trans)) / (2.0 * lo_trans), 0.0, 1.0)
    hi_edge = np.clip(((hi_hz + hi_trans) - freqs) / (2.0 * hi_trans), 0.0, 1.0)
    lo_taper = 0.5 * (1.0 - np.cos(math.pi * lo_edge))
    hi_taper = 0.5 * (1.0 - np.cos(math.pi * hi_edge))
    band_mask = (lo_taper * hi_taper)[:, np.newaxis]
    bin_red_db *= band_mask

    # Convert per-frame log-magnitude gain to causal minimum-phase complex filter via real cepstrum
    log_mag_gain = -bin_red_db * (math.log(10.0) / 20.0)
    ceps = sp_fft.irfft(log_mag_gain, n=nfft, axis=0)
    w_mp = np.zeros(nfft, dtype=np.float64)
    w_mp[0] = 1.0
    half_nfft = nfft // 2
    w_mp[1:half_nfft] = 2.0
    w_mp[half_nfft] = 1.0
    # Smoothly taper upper causal quefrencies so IR stays strictly inside zero-pad guard band
    taper_start = max(2, nperseg // 2)
    taper_end = min(half_nfft, nperseg)
    if taper_end > taper_start:
        u_t = np.linspace(0.0, math.pi, taper_end - taper_start, dtype=np.float64)
        w_mp[taper_start:taper_end] *= 0.5 * (1.0 + np.cos(u_t))
        w_mp[taper_end : half_nfft + 1] = 0.0
    ceps *= w_mp[:, np.newaxis]
    gain_mp = np.exp(sp_fft.rfft(ceps, n=nfft, axis=0)).astype(np.complex64)

    _, wet_l = signal.istft(
        z_buf_l * gain_mp,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        window="hann",
    )
    _, wet_r = signal.istft(
        z_buf_r * gain_mp,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        window="hann",
    )
    wet = np.vstack([wet_l[:n], wet_r[:n]]).astype(np.float32)
    if wet.shape[1] < n:
        wet = np.pad(wet, ((0, 0), (0, n - wet.shape[1])))
    if m >= 1.0 - 1e-6:
        return AudioBuffer(wet)
    return AudioBuffer((dry * (1.0 - m) + wet * m).astype(np.float32))


def _compute_vocal_rider_gain_db_frames(
    buf: AudioBuffer,
    *,
    sidechain: AudioBuffer | None = None,
    target_db: float = -18.0,
    sensitivity: float = 0.7,
    max_boost_db: float = 6.0,
    max_cut_db: float = 6.0,
    speed_ms: float = 80.0,
    silence_threshold_db: float = -50.0,
    hop_ms: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(frame_times_sec, gain_db_per_frame)`` for the vocal rider."""
    buf = validate_audio_buffer(buf, parameter="buf")
    if sidechain is not None:
        sidechain = validate_audio_buffer(sidechain, parameter="sidechain")
    tgt = _validate_range("target_db", target_db, -48.0, 0.0)
    sens = _validate_range("sensitivity", sensitivity, 0.0, 1.0)
    boost = _validate_range("max_boost_db", max_boost_db, 0.0, 24.0)
    cut = _validate_range("max_cut_db", max_cut_db, 0.0, 24.0)
    spd = _validate_range("speed_ms", speed_ms, 5.0, 2000.0)
    sil = _validate_range("silence_threshold_db", silence_threshold_db, -96.0, -10.0)
    h_ms = _validate_range("hop_ms", hop_ms, 2.0, 250.0)

    n = buf.num_samples
    sr = buf.sample_rate
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    hop_samps = max(1, round((h_ms / 1000.0) * sr))
    win_samps = max(hop_samps, round(0.050 * sr))
    n_frames = max(1, (n + hop_samps - 1) // hop_samps)

    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    sq = mono * mono
    csum = np.concatenate(([0.0], np.cumsum(sq)))

    sc_csum: np.ndarray | None = None
    if sidechain is not None and sidechain.num_samples > 0:
        sc_arr = _align_sidechain(sidechain, n)
        sc_mono = 0.5 * (sc_arr[0].astype(np.float64) + sc_arr[1].astype(np.float64))
        sc_csum = np.concatenate(([0.0], np.cumsum(sc_mono * sc_mono)))

    times = np.empty(n_frames, dtype=np.float64)
    raw_gain_db = np.zeros(n_frames, dtype=np.float64)

    # Reference sidechain median level if provided so backing swells nudge vocal up
    sc_ref_db = tgt
    if sc_csum is not None:
        sc_rms_all = math.sqrt(max(float(sc_csum[-1]) / float(n), 1e-12))
        sc_ref_db = 20.0 * math.log10(sc_rms_all)

    for idx in range(n_frames):
        center = min(n - 1, idx * hop_samps)
        times[idx] = float(center) / float(sr)
        s0 = max(0, center - win_samps // 2)
        s1 = min(n, s0 + win_samps)
        rms = math.sqrt(max((csum[s1] - csum[s0]) / float(max(1, s1 - s0)), 1e-12))
        lvl_db = 20.0 * math.log10(rms)
        if lvl_db < sil:
            raw_gain_db[idx] = 0.0
            continue
        eff_target = tgt
        if sc_csum is not None:
            sc_rms = math.sqrt(
                max((sc_csum[s1] - sc_csum[s0]) / float(max(1, s1 - s0)), 1e-12)
            )
            sc_db = 20.0 * math.log10(sc_rms)
            if sc_db > sil:
                # Nudge target up/down proportionally when backing mix rises/falls
                eff_target = tgt + float(np.clip((sc_db - sc_ref_db) * 0.5, -6.0, 6.0))
        desired = (eff_target - lvl_db) * sens
        raw_gain_db[idx] = float(np.clip(desired, -cut, boost))

    # Smooth fader motion with speed_ms one-pole filter
    frame_sr = float(sr) / float(hop_samps)
    alpha = math.exp(-1.0 / max(1e-3, (spd / 1000.0) * frame_sr))
    smooth_db = np.empty_like(raw_gain_db)
    cur = 0.0
    for idx in range(n_frames):
        cur = alpha * cur + (1.0 - alpha) * raw_gain_db[idx]
        smooth_db[idx] = cur
    return times, smooth_db


def analyze_vocal_rider_lane(
    buf: AudioBuffer,
    *,
    sidechain: AudioBuffer | None = None,
    target_db: float = -18.0,
    sensitivity: float = 0.7,
    max_boost_db: float = 6.0,
    max_cut_db: float = 6.0,
    speed_ms: float = 80.0,
    silence_threshold_db: float = -50.0,
    timeline: Timeline | None = None,
    hop_ms: float = 20.0,
) -> AutomationLane:
    """Analyze ``buf`` and return a vocal-rider gain-dB :class:`AutomationLane`."""
    from vibewhl.core.timeline import Timeline as _TL

    tl = timeline if timeline is not None else _TL(bpm=120.0)
    times, gain_db = _compute_vocal_rider_gain_db_frames(
        buf,
        sidechain=sidechain,
        target_db=target_db,
        sensitivity=sensitivity,
        max_boost_db=max_boost_db,
        max_cut_db=max_cut_db,
        speed_ms=speed_ms,
        silence_threshold_db=silence_threshold_db,
        hop_ms=hop_ms,
    )
    if times.size == 0:
        return AutomationLane(points=[AutomationPoint(0.0, 0.0)])
    pts = [
        AutomationPoint(
            beat=round(float(tl.seconds_to_beats(float(t))), 6),
            value=round(float(g), 4),
        )
        for t, g in zip(times, gain_db, strict=True)
    ]
    return AutomationLane(points=pts)


def vocal_rider(
    buf: AudioBuffer,
    *,
    sidechain: AudioBuffer | None = None,
    target_db: float = -18.0,
    sensitivity: float = 0.7,
    max_boost_db: float = 6.0,
    max_cut_db: float = 6.0,
    speed_ms: float = 80.0,
    silence_threshold_db: float = -50.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Automatic vocal fader rider maintaining consistent level with optional backing sidechain."""
    buf = validate_audio_buffer(buf, parameter="buf")
    if sidechain is not None:
        sidechain = validate_audio_buffer(sidechain, parameter="sidechain")
    m = _validate_range("mix", mix, 0.0, 1.0)
    if buf.num_samples == 0 or m <= 0.0:
        return AudioBuffer(buf.data.copy())
    times, gain_db_frames = _compute_vocal_rider_gain_db_frames(
        buf,
        sidechain=sidechain,
        target_db=target_db,
        sensitivity=sensitivity,
        max_boost_db=max_boost_db,
        max_cut_db=max_cut_db,
        speed_ms=speed_ms,
        silence_threshold_db=silence_threshold_db,
        hop_ms=10.0,
    )
    n = buf.num_samples
    sr = buf.sample_rate
    sample_times = np.arange(n, dtype=np.float64) / float(sr)
    gain_db_samp = np.interp(sample_times, times, gain_db_frames)
    gain_lin = (10.0 ** (gain_db_samp / 20.0)).astype(np.float32)
    dry = buf.data.astype(np.float32, copy=False)
    wet = dry * gain_lin[np.newaxis, :]
    if m >= 1.0 - 1e-6:
        return AudioBuffer(wet.astype(np.float32))
    return AudioBuffer((dry * (1.0 - m) + wet * m).astype(np.float32))


__all__ = [
    "SAMPLE_RATE",
    "analyze_vocal_rider_lane",
    "spectral_sidechain_duck",
    "vocal_rider",
]
