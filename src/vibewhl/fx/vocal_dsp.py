"""Pure-Python vocal DSP stages: channel vocoder, scale-quantized pitch correction, and formant shifting."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.theory.harmony import SCALES, pitch_class


def _soft_ceiling(out: np.ndarray) -> AudioBuffer:
    mag = np.abs(out)
    over = mag > 4.0
    if np.any(over):
        out = out.copy()
        out[over] = np.sign(out[over]) * (4.0 + np.tanh(mag[over] - 4.0))
    return AudioBuffer(out.astype(np.float32))


def _attack_release_envelope(
    rectified: np.ndarray, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Fast block-rate asymmetric attack/release envelope follower for `(2, N)` rectified audio."""
    n = rectified.shape[1]
    if n == 0:
        return np.zeros_like(rectified)

    # Decimate by 16 samples (0.33 ms @ 48 kHz) for fast exact asymmetric 1-pole tracking.
    hop = 16
    n_blocks = (n + hop - 1) // hop
    pad_len = n_blocks * hop - n
    if pad_len > 0:
        padded = np.pad(rectified, ((0, 0), (0, pad_len)), mode="edge")
    else:
        padded = rectified
    blocks = padded.reshape(2, n_blocks, hop).mean(axis=2)

    fs_blk = SAMPLE_RATE / float(hop)
    a_att = float(np.exp(-1.0 / max(1e-3, (max(0.2, attack_ms) * 1e-3) * fs_blk)))
    a_rel = float(np.exp(-1.0 / max(1e-3, (max(1.0, release_ms) * 1e-3) * fs_blk)))

    env_blk = np.empty_like(blocks)
    for ch in range(2):
        y = 0.0
        row = blocks[ch]
        out_row = env_blk[ch]
        for i in range(n_blocks):
            v = float(row[i])
            if v > y:
                y = a_att * y + (1.0 - a_att) * v
            else:
                y = a_rel * y + (1.0 - a_rel) * v
            out_row[i] = y

    # Linearly upsample back to sample rate.
    src_x = np.arange(n_blocks, dtype=np.float64) * hop
    dst_x = np.arange(n, dtype=np.float64)
    return np.vstack(
        [
            np.interp(dst_x, src_x, env_blk[0]),
            np.interp(dst_x, src_x, env_blk[1]),
        ]
    )


def _synthesize_vocoder_carrier(
    mode: Literal["saw", "noise", "saw_noise"],
    num_samples: int,
    carrier_freq_hz: float,
) -> np.ndarray:
    """Synthesize a rich harmonically dense internal stereo carrier."""
    t = np.arange(num_samples, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(0x70C0DE)

    if mode == "noise":
        return rng.uniform(-0.7, 0.7, size=(2, num_samples))

    # Rich detuned stereo sawtooth stack (octave + fifth harmonic richness for vocoding)
    f0 = float(np.clip(carrier_freq_hz, 40.0, 2000.0))
    freqs_l = (f0, f0 * 1.004, f0 * 2.002)
    freqs_r = (f0 * 0.996, f0 * 1.000, f0 * 1.998)
    saw_l = np.zeros(num_samples, dtype=np.float64)
    saw_r = np.zeros(num_samples, dtype=np.float64)
    for fl, fr in zip(freqs_l, freqs_r, strict=True):
        saw_l += 2.0 * ((fl * t) % 1.0) - 1.0
        saw_r += 2.0 * ((fr * t) % 1.0) - 1.0
    carrier = np.vstack([saw_l, saw_r]) / 3.0

    if mode == "saw_noise":
        nz = rng.uniform(-1.0, 1.0, size=(2, num_samples))
        carrier = 0.85 * carrier + 0.15 * nz
    return carrier


def vocoder(
    buf: AudioBuffer,
    *,
    carrier: AudioBuffer | Literal["saw", "noise", "saw_noise"] = "saw",
    bands: int = 24,
    low_hz: float = 80.0,
    high_hz: float = 8000.0,
    attack_ms: float = 5.0,
    release_ms: float = 30.0,
    formant_shift_bands: float = 0.0,
    carrier_freq_hz: float = 110.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """16-to-32-band Butterworth channel vocoder with per-band attack/release followers.

    Args:
        buf: Modulator signal (e.g. vocal/speech) as canonical `(2, N)` float32 48 kHz buffer.
        carrier: External `AudioBuffer` carrier or internal `"saw"`, `"noise"`, `"saw_noise"`.
        bands: Number of log-spaced bandpass filter bands (typically `16..32`, valid `4..64`).
        low_hz: Lowest filterbank edge frequency in Hz.
        high_hz: Highest filterbank edge frequency in Hz.
        attack_ms: Envelope follower attack time in ms.
        release_ms: Envelope follower release time in ms.
        formant_shift_bands: Shift modulator envelopes across carrier bands (fractional supported).
        carrier_freq_hz: Fundamental frequency for internal `"saw"` / `"saw_noise"` carriers.
        mix: Dry/wet blend in `0.0..1.0`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    n_bands = int(bands)
    if not (4 <= n_bands <= 64):
        raise ValueError(f"vocoder bands must be between 4 and 64, got {bands}")

    f_lo = float(np.clip(low_hz, 40.0, SAMPLE_RATE * 0.2))
    f_hi = float(np.clip(high_hz, f_lo * 2.0, SAMPLE_RATE * 0.45))

    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    mod = buf.data.astype(np.float64)

    # Resolve carrier
    if isinstance(carrier, AudioBuffer):
        if carrier.num_samples == 0:
            car = np.zeros((2, n), dtype=np.float64)
        elif carrier.num_samples < n:
            car = np.pad(
                carrier.data.astype(np.float64), ((0, 0), (0, n - carrier.num_samples))
            )
        else:
            car = carrier.data[:, :n].astype(np.float64)
    elif isinstance(carrier, str):
        car_mode = carrier.strip().lower()
        if car_mode not in ("saw", "noise", "saw_noise"):
            raise ValueError(
                f"Unknown vocoder carrier '{carrier}'. Valid: AudioBuffer, 'saw', 'noise', 'saw_noise'"
            )
        car = _synthesize_vocoder_carrier(car_mode, n, carrier_freq_hz)  # type: ignore[arg-type]
    else:
        raise TypeError(
            f"vocoder carrier must be an AudioBuffer or str, got {type(carrier).__name__}"
        )

    mod_rms = float(np.sqrt(np.mean(mod**2)))
    car_rms = float(np.sqrt(np.mean(car**2)))
    if mod_rms <= 1e-12 or car_rms <= 1e-12:
        wet = np.zeros((2, n), dtype=np.float64)
        return _soft_ceiling(mod * (1.0 - m) + wet * m)

    edges = np.geomspace(f_lo, f_hi, n_bands + 1)

    mod_envs: list[np.ndarray] = []
    car_bands: list[np.ndarray] = []
    for k in range(n_bands):
        lo_k = float(edges[k])
        hi_k = float(edges[k + 1])
        # Ensure strictly valid bandpass edges below Nyquist
        if hi_k <= lo_k * 1.01:
            hi_k = min(SAMPLE_RATE * 0.48, lo_k * 1.05)
        sos = signal.butter(
            2, [lo_k, hi_k], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        )
        m_band = signal.sosfilt(sos, mod, axis=1)
        c_band = signal.sosfilt(sos, car, axis=1)
        env = _attack_release_envelope(np.abs(m_band), attack_ms, release_ms)
        mod_envs.append(env)
        car_bands.append(c_band)

    wet = np.zeros((2, n), dtype=np.float64)
    shift = float(formant_shift_bands)
    for k in range(n_bands):
        src_idx = k - shift
        idx0 = int(np.floor(src_idx))
        frac = src_idx - idx0
        env_k = np.zeros((2, n), dtype=np.float64)
        if 0 <= idx0 < n_bands:
            env_k += (1.0 - frac) * mod_envs[idx0]
        if 0 <= idx0 + 1 < n_bands:
            env_k += frac * mod_envs[idx0 + 1]
        wet += car_bands[k] * env_k

    # Level-match wet output RMS to modulator RMS so vocoded track sits cleanly in the mix.
    wet_rms = float(np.sqrt(np.mean(wet**2)))
    if wet_rms > 1e-12:
        wet = wet * (mod_rms / wet_rms)

    return _soft_ceiling(mod * (1.0 - m) + wet * m)


def _nearest_scale_midi(midi_val: float, allowed_pcs: set[int]) -> float:
    """Return the nearest integer MIDI pitch whose pitch class is in `allowed_pcs`."""
    center = round(midi_val)
    best_note = float(center)
    best_dist = 1e9
    for cand in range(center - 12, center + 13):
        if (cand % 12) in allowed_pcs:
            dist = abs(cand - midi_val)
            if dist < best_dist:
                best_dist = dist
                best_note = float(cand)
    return best_note


def _phase_vocoder_frame_shift(
    ch_data: np.ndarray,
    shift_ratios: np.ndarray,
    voiced_mask: np.ndarray,
    *,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Shift voiced STFT frames by per-frame pitch ratio while bypassing unvoiced frames verbatim."""
    n = ch_data.size
    _, _, stft_mat = signal.stft(
        ch_data,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="zeros",
        padded=True,
    )
    n_bins, n_frames = stft_mat.shape

    # Align frame-level pitch curves to exact STFT frame count.
    if shift_ratios.size != n_frames:
        idx_src = np.linspace(0.0, max(0, shift_ratios.size - 1), n_frames)
        ratios = np.interp(idx_src, np.arange(shift_ratios.size), shift_ratios)
        voiced = (
            np.interp(
                idx_src, np.arange(voiced_mask.size), voiced_mask.astype(np.float64)
            )
            >= 0.5
        )
    else:
        ratios = shift_ratios
        voiced = voiced_mask

    out_stft = np.zeros_like(stft_mat)
    bin_indices = np.arange(n_bins, dtype=np.float64)
    omega_nom = 2.0 * np.pi * bin_indices / float(n_fft)
    expected_adv = omega_nom * float(hop_length)

    prev_in_phase = np.angle(stft_mat[:, 0])
    out_phase = prev_in_phase.copy()

    for t in range(n_frames):
        frame = stft_mat[:, t]
        in_mag = np.abs(frame)
        in_phase = np.angle(frame)

        # Compute true instantaneous frequency per bin for phase coherence.
        if t == 0:
            inst_omega = omega_nom
        else:
            dphi = in_phase - prev_in_phase - expected_adv
            # Wrap to [-pi, pi]
            dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
            inst_omega = omega_nom + dphi / float(hop_length)
        prev_in_phase = in_phase

        r = float(ratios[t])
        if (not bool(voiced[t])) or abs(r - 1.0) < 1e-4:
            # Clean bypass of unvoiced frames (breaths, plosives, sibilants)
            out_stft[:, t] = frame
            out_phase = in_phase.copy()
            continue

        # Map each output bin k_dst to source frequency k_src = k_dst / r
        src_bins = bin_indices / r
        valid = src_bins <= (n_bins - 1)
        dst_mag = np.zeros(n_bins, dtype=np.float64)
        dst_omega = omega_nom.copy()
        if np.any(valid):
            s_valid = src_bins[valid]
            dst_mag[valid] = np.interp(s_valid, bin_indices, in_mag)
            # Use nearest source bin's instantaneous frequency scaled by pitch ratio r
            nearest_src = np.clip(np.rint(s_valid).astype(np.int64), 0, n_bins - 1)
            dst_omega[valid] = inst_omega[nearest_src] * r

        out_phase = out_phase + dst_omega * float(hop_length)
        out_stft[:, t] = dst_mag * np.exp(1j * out_phase)

    _, recon = signal.istft(
        out_stft,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        input_onesided=True,
        boundary=True,
    )
    if recon.size < n:
        recon = np.pad(recon, (0, n - recon.size))
    return recon[:n]


def pitch_correct(
    buf: AudioBuffer,
    *,
    key: str = "C",
    scale: str = "major",
    retune_speed: float = 0.8,
    humanize: float = 0.0,
    fmin: float = 65.0,
    fmax: float = 1000.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Scale-quantized vocal pitch correction using `librosa.pyin` F0 tracking.

    Tracks fundamental pitch via `librosa.pyin`, quantizes voiced frames to the
    nearest pitch in the chosen `vibewhl.theory` scale, and shifts voiced frames
    via a phase-coherent STFT vocoder while bypassing unvoiced consonants cleanly.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        key: Root pitch class (e.g. `"C"`, `"F#"`, `"Bb"`).
        scale: Scale name from `vibewhl.theory.harmony.SCALES` or `"chromatic"`.
        retune_speed: Correction strength/speed in `0.0..1.0` (`1.0` = hard snap).
        humanize: Natural pitch-variation preservation in `0.0..1.0`.
        fmin: Minimum tracked F0 in Hz.
        fmax: Maximum tracked F0 in Hz.
        mix: Dry/wet blend in `0.0..1.0`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    root_pc = pitch_class(key)
    scale_key = scale.strip().lower()
    if scale_key == "chromatic":
        intervals: tuple[int, ...] = tuple(range(12))
    elif scale_key in SCALES:
        intervals = SCALES[scale_key]
    else:
        valid = ", ".join(sorted([*SCALES.keys(), "chromatic"]))
        raise ValueError(f"Unknown scale '{scale}'. Valid: {valid}")

    allowed_pcs = {(root_pc + iv) % 12 for iv in intervals}

    speed = float(np.clip(retune_speed, 0.0, 1.0))
    hum = float(np.clip(humanize, 0.0, 1.0))
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0 or speed <= 0.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    n_fft = 2048
    hop_length = 512
    if n < n_fft:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    mono = 0.5 * (dry[0] + dry[1])
    if float(np.sqrt(np.mean(mono**2))) <= 1e-6:
        return AudioBuffer(buf.data.copy())

    # Lazy import after vibewhl.__init__ has already imported dawdreamer (AGENTS.md Rule 3).
    import librosa

    f0, voiced_flag, _ = librosa.pyin(
        mono.astype(np.float32),
        fmin=float(max(30.0, fmin)),
        fmax=float(min(SAMPLE_RATE * 0.4, fmax)),
        sr=SAMPLE_RATE,
        frame_length=n_fft,
        hop_length=hop_length,
    )

    n_frames = f0.size
    voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
    if not np.any(voiced):
        return AudioBuffer(buf.data.copy())

    # Compute per-frame target semitone shifts for voiced frames.
    raw_shifts = np.zeros(n_frames, dtype=np.float64)
    for t in range(n_frames):
        if voiced[t]:
            midi_val = 69.0 + 12.0 * np.log2(float(f0[t]) / 440.0)
            target_midi = _nearest_scale_midi(midi_val, allowed_pcs)
            delta = target_midi - midi_val
            # Humanize eases off gentle micro-vibrato/drift near the target note.
            if hum > 0.0:
                deadzone = 0.15 * hum
                if abs(delta) <= deadzone:
                    delta = 0.0
                else:
                    delta = (
                        np.sign(delta) * (abs(delta) - deadzone) * (1.0 - 0.35 * hum)
                    )
            raw_shifts[t] = delta * speed

    # Smooth shift trajectory across consecutive voiced frames based on retune_speed.
    smooth_alpha = float(np.clip(1.0 - speed * 0.85, 0.0, 0.88))
    shifts = raw_shifts.copy()
    if smooth_alpha > 1e-4:
        for t in range(1, n_frames):
            if voiced[t] and voiced[t - 1]:
                shifts[t] = (
                    smooth_alpha * shifts[t - 1] + (1.0 - smooth_alpha) * raw_shifts[t]
                )

    # Clamp maximum pitch shift to +/-6 semitones for artifact-free vocal correction.
    shifts = np.clip(shifts, -6.0, 6.0)
    ratios = np.where(voiced, 2.0 ** (shifts / 12.0), 1.0)

    wet_l = _phase_vocoder_frame_shift(
        dry[0], ratios, voiced, n_fft=n_fft, hop_length=hop_length
    )
    wet_r = _phase_vocoder_frame_shift(
        dry[1], ratios, voiced, n_fft=n_fft, hop_length=hop_length
    )
    wet = np.vstack([wet_l, wet_r])

    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def formant_shift(
    buf: AudioBuffer,
    *,
    semitones: float = 0.0,
    n_fft: int = 2048,
    hop_length: int = 512,
    cepstral_order: int = 40,
    mix: float = 1.0,
) -> AudioBuffer:
    """Shift vocal/instrument formants independently of fundamental pitch via cepstral envelope warping.

    Separates each STFT frame's log-magnitude spectrum into a smooth vocal-tract
    spectral envelope (low-quefrency real cepstrum) and fine harmonic excitation,
    warps the envelope along the frequency axis by `2**(semitones/12)`, and
    recombines with the original fine harmonic structure and phase.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        semitones: Formant shift amount in semitones (positive = brighter/smaller vocal tract,
            negative = deeper/larger vocal tract).
        n_fft: STFT FFT size (default `2048`).
        hop_length: STFT hop length in samples (default `512`).
        cepstral_order: Low-quefrency lifter cutoff separating formants from pitch harmonics.
        mix: Dry/wet blend in `0.0..1.0`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    m = float(np.clip(mix, 0.0, 1.0))
    semi = float(np.clip(semitones, -12.0, 12.0))
    if m <= 0.0 or abs(semi) < 1e-4:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    fft_size = max(256, int(n_fft))
    hop = max(64, min(fft_size // 2, int(hop_length)))
    order = max(8, min(fft_size // 4, int(cepstral_order)))

    dry = buf.data.astype(np.float64)
    if float(np.sqrt(np.mean(dry**2))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    # Pad very short buffers to at least one full FFT window.
    padded = np.pad(dry, ((0, 0), (0, max(0, fft_size - n)))) if n < fft_size else dry

    # Build smooth low-quefrency cepstral lifter window (symmetric for real cepstrum).
    lifter = np.zeros(fft_size, dtype=np.float64)
    lifter[0] = 1.0
    taper = max(4, order // 4)
    flat_end = max(1, order - taper)
    lifter[1:flat_end] = 1.0
    taper_vals = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper, dtype=np.float64)))
    lifter[flat_end : flat_end + taper] = taper_vals
    # Mirror to negative quefrencies for symmetric real cepstrum
    lifter[fft_size - (flat_end + taper) + 1 : fft_size - flat_end + 1] = taper_vals[
        ::-1
    ]
    lifter[fft_size - flat_end + 1 :] = 1.0

    ratio = 2.0 ** (semi / 12.0)
    n_bins = fft_size // 2 + 1
    dst_bins = np.arange(n_bins, dtype=np.float64)
    src_bins = dst_bins / ratio
    # Clamp source bin coordinates into valid range; attenuate extrapolated top gently.
    src_clamped = np.clip(src_bins, 0.0, float(n_bins - 1))
    out_of_range = src_bins > float(n_bins - 1)

    wet_channels: list[np.ndarray] = []
    for ch in range(2):
        _, _, z = signal.stft(
            padded[ch],
            fs=SAMPLE_RATE,
            window="hann",
            nperseg=fft_size,
            noverlap=fft_size - hop,
            boundary="zeros",
            padded=True,
        )
        mag = np.abs(z)
        phase = np.angle(z)
        log_mag = np.log(np.maximum(mag, 1e-7))

        # Extract smooth spectral envelope via real cepstrum
        cep = np.fft.irfft(log_mag, n=fft_size, axis=0)
        env_log = np.fft.rfft(cep * lifter[:, np.newaxis], n=fft_size, axis=0).real
        fine_log = log_mag - env_log

        # Vectorized linear interpolation of spectral envelope along frequency axis
        idx0 = np.floor(src_clamped).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, n_bins - 1)
        frac = (src_clamped - idx0)[:, np.newaxis]
        warped_env = (1.0 - frac) * env_log[idx0, :] + frac * env_log[idx1, :]
        if np.any(out_of_range):
            # Gentle roll-off for frequencies mapped above Nyquist when shifting down
            excess = np.maximum(0.0, src_bins[out_of_range] - float(n_bins - 1))
            warped_env[out_of_range, :] -= np.minimum(6.0, excess[:, np.newaxis] * 0.05)

        # Clamp envelope delta to avoid extreme resonant spikes
        delta_env = np.clip(warped_env - env_log, -3.5, 3.5)
        new_mag = np.exp(fine_log + env_log + delta_env)
        z_new = new_mag * np.exp(1j * phase)

        _, recon = signal.istft(
            z_new,
            fs=SAMPLE_RATE,
            window="hann",
            nperseg=fft_size,
            noverlap=fft_size - hop,
            input_onesided=True,
            boundary=True,
        )
        if recon.size < n:
            recon = np.pad(recon, (0, n - recon.size))
        wet_channels.append(recon[:n])

    wet = np.vstack(wet_channels)
    return _soft_ceiling(dry * (1.0 - m) + wet * m)
