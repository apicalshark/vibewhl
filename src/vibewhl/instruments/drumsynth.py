"""Pure-Python/NumPy DrumSynth v2.0 (.ds) procedural drum synthesizer.

Renders all 764 bundled DrumSynth `.ds` patches deterministically to
canonical (2, N) float32 @ 48 kHz AudioBuffers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

_DS_BASE_SR = 44100.0


def _parse_ds_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse DrumSynth INI text with case-insensitive sections and keys."""
    sections: dict[str, dict[str, str]] = {}
    current = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith((";", "#")):
            continue
        if line.startswith("[") and "]" in line:
            current = line[1 : line.index("]")].strip().lower()
            sections.setdefault(current, {})
        elif "=" in line and current:
            key, val = line.split("=", 1)
            sections[current][key.strip().lower()] = val.strip()
    return sections


def _get_float(sec: dict[str, str], key: str, default: float) -> float:
    val = sec.get(key.lower(), "")
    if not val:
        return default
    try:
        return float(val.split()[0])
    except ValueError:
        return default


def _get_int(sec: dict[str, str], key: str, default: int) -> int:
    return round(_get_float(sec, key, float(default)))


def _parse_envelope(env_str: str, time_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Parse DrumSynth `t0,v0 t1,v1 ...` breakpoint envelope into (times_samples, values_0_1)."""
    times: list[float] = []
    vals: list[float] = []
    for tok in env_str.strip().split():
        if "," not in tok:
            continue
        t_s, v_s = tok.split(",", 1)
        try:
            t_val = max(0.0, float(t_s)) * time_scale
            v_val = float(v_s) / 100.0
        except ValueError:
            continue
        times.append(t_val)
        vals.append(v_val)
    if not times:
        return np.array([0.0, 4410.0 * time_scale], dtype=np.float64), np.array(
            [1.0, 0.0], dtype=np.float64
        )
    if times[0] > 0.0:
        times.insert(0, 0.0)
        vals.insert(0, vals[0])
    # Ensure monotonic times
    for i in range(1, len(times)):
        times[i] = max(times[i], times[i - 1])
    return np.asarray(times, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def _eval_envelope(times: np.ndarray, vals: np.ndarray, length: int) -> np.ndarray:
    """Linearly interpolate a DrumSynth breakpoint envelope over `length` samples."""
    idx = np.arange(length, dtype=np.float64)
    return np.interp(idx, times, vals, left=vals[0], right=0.0)


def _osc_wave(phase: np.ndarray, wave_type: int) -> np.ndarray:
    """Evaluate DrumSynth overtone waveform (0=sine, 1=|sin|*sin signed square, 2=tri, 3=saw, 4=square)."""
    if wave_type == 0:
        return np.sin(phase)
    if wave_type == 1:
        s = np.sin(phase)
        return np.abs(s) * s
    frac = (phase / (2.0 * np.pi)) % 1.0
    if wave_type == 2:
        return 1.0 - 4.0 * np.abs(frac - 0.5)
    if wave_type == 3:
        return 2.0 * frac - 1.0
    return np.where(frac < 0.5, 1.0, -1.0)


def _bandpass_noise(
    rng: np.random.Generator,
    length: int,
    freq_hz: float,
    df_param: float,
    env: np.ndarray,
) -> np.ndarray:
    """Synthesize a DrumSynth NoiseBand (filtered white noise shaped by envelope)."""
    noise = rng.uniform(-1.0, 1.0, size=length)
    fc = float(np.clip(freq_hz, 40.0, SAMPLE_RATE * 0.45))
    # Map DrumSynth dF (0..100, higher = narrower) to Q (0.7..18)
    q = float(np.clip(0.7 + (df_param / 100.0) ** 2 * 16.0, 0.7, 18.0))
    bw = fc / q
    low = float(np.clip(fc - bw * 0.5, 25.0, SAMPLE_RATE * 0.44))
    high = float(np.clip(fc + bw * 0.5, low + 20.0, SAMPLE_RATE * 0.48))
    sos = signal.butter(2, [low, high], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    filtered = signal.sosfilt(sos, noise)
    return filtered * env


def render_drumsynth(
    path_or_id: str | Path,
    *,
    tuning_semitones: float = 0.0,
    stretch: float = 1.0,
    seed: int = 42,
    normalize_peak: float = 0.9,
) -> AudioBuffer:
    """Synthesize an DrumSynth `.ds` patch into a canonical AudioBuffer.

    Args:
        path_or_id: Filesystem path to a `.ds` file, or an library ID
            (e.g. ``"drumsynth/tr808/bd_808"`` or ``"bd_808"``).
        tuning_semitones: Additional pitch shift in semitones on top of patch tuning.
        stretch: Time-stretch multiplier on top of patch `Stretch` (1.0 = original).
        seed: Deterministic RNG seed for noise components.
        normalize_peak: Target peak amplitude (`<= 0` disables peak normalization).
    """
    p = Path(path_or_id)
    if not p.exists():
        from vibewhl.instruments.sample_library import resolve_sample

        entry = resolve_sample(str(path_or_id))
        p = entry.path

    text = p.read_text(encoding="latin-1")
    sections = _parse_ds_ini(text)
    gen: dict[str, Any] = sections.get("general", {})

    patch_stretch = float(np.clip(_get_float(gen, "stretch", 100.0) * 0.01 * stretch, 0.2, 10.0))
    time_scale = patch_stretch * (SAMPLE_RATE / _DS_BASE_SR)

    master_tune_semi = _get_float(gen, "tuning", 0.0) + float(tuning_semitones)
    master_tune = float(2.0 ** (master_tune_semi / 12.0))
    level_db = _get_float(gen, "level", 0.0)
    master_gain = float(10.0 ** (level_db / 20.0))

    # Parse all active envelopes to determine total length
    tone_sec = sections.get("tone", {})
    noise_sec = sections.get("noise", {})
    ot_sec = sections.get("overtones", {})
    nb1_sec = sections.get("noiseband", {})
    nb2_sec = sections.get("noiseband2", {})
    dist_sec = sections.get("distortion", {})

    tone_on = _get_int(tone_sec, "on", 0) == 1
    noise_on = _get_int(noise_sec, "on", 0) == 1
    ot_on = _get_int(ot_sec, "on", 0) == 1
    nb1_on = _get_int(nb1_sec, "on", 0) == 1
    nb2_on = _get_int(nb2_sec, "on", 0) == 1
    dist_on = _get_int(dist_sec, "on", 0) == 1

    envelopes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    max_len = int(0.05 * SAMPLE_RATE)

    def _reg_env(name: str, sec: dict[str, str], key: str, active: bool) -> None:
        nonlocal max_len
        t_arr, v_arr = _parse_envelope(sec.get(key, "0,100 4410,0"), time_scale)
        envelopes[name] = (t_arr, v_arr)
        if active and t_arr.size > 0:
            max_len = max(max_len, int(np.ceil(t_arr[-1])))

    _reg_env("tone", tone_sec, "envelope", tone_on)
    _reg_env("noise", noise_sec, "envelope", noise_on)
    _reg_env("ot1", ot_sec, "envelope1", ot_on)
    _reg_env("ot2", ot_sec, "envelope2", ot_on)
    _reg_env("nb1", nb1_sec, "envelope", nb1_on)
    _reg_env("nb2", nb2_sec, "envelope", nb2_on)
    _reg_env("filter", gen, "filterenv", False)

    # Cap pathological patches at 8 seconds
    length = int(np.clip(max_len, 256, int(8.0 * SAMPLE_RATE)))
    rng = np.random.default_rng(seed)
    out = np.zeros(length, dtype=np.float64)
    tone_omega = np.full(length, 2.0 * np.pi * 200.0 / SAMPLE_RATE, dtype=np.float64)

    # 1. Tone section (pitch-swept sine with optional exponential droop)
    if tone_on:
        t_lvl = (_get_float(tone_sec, "level", 128.0) / 128.0) ** 2
        f1 = max(15.0, _get_float(tone_sec, "f1", 200.0) * master_tune)
        f2 = max(15.0, _get_float(tone_sec, "f2", 120.0) * master_tune)
        droop = _get_float(tone_sec, "droop", 0.0)
        phase0 = np.deg2rad(_get_float(tone_sec, "phase", 90.0))
        t_env = _eval_envelope(*envelopes["tone"], length)
        t_max = max(1.0, float(envelopes["tone"][0][-1]))
        n_idx = np.arange(length, dtype=np.float64)

        w1 = 2.0 * np.pi * f1 / SAMPLE_RATE
        w2 = 2.0 * np.pi * f2 / SAMPLE_RATE
        if droop > 0.0:
            rate = (10.0 ** ((droop - 20.0) / 30.0)) * (-4.0 / t_max)
            denom = 1.0 - np.exp(rate * t_max)
            if abs(denom) > 1e-6:
                w2_eff = w1 + (w2 - w1) / denom
                tone_omega = w2_eff + (w1 - w2_eff) * np.exp(n_idx * rate)
            else:
                tone_omega = w1 + (w2 - w1) * np.minimum(1.0, n_idx / t_max)
        else:
            tone_omega = w1 + (w2 - w1) * np.minimum(1.0, n_idx / t_max)

        # Floor at ~15 Hz: droop overshoot could take omega to ~0, turning tracked
        # overtones into a DC ramp (patched patches measured -0.17 mean).
        tone_omega = np.clip(tone_omega, 2.0 * np.pi * 15.0 / SAMPLE_RATE, np.pi * 0.95)
        phase = phase0 + np.cumsum(tone_omega)
        out += t_lvl * t_env * np.sin(phase)

    # 2. Noise section (slope-shaped white noise)
    if noise_on:
        n_lvl = (_get_float(noise_sec, "level", 128.0) / 128.0) ** 2
        slope = float(np.clip(_get_float(noise_sec, "slope", 0.0), -100.0, 100.0))
        n_env = _eval_envelope(*envelopes["noise"], length)
        raw_n = rng.uniform(-1.0, 1.0, size=length)
        if slope < 0.0:
            # Low-pass one-pole tilt
            alpha = float(np.clip(-slope / 105.0, 0.0, 0.96))
            filt_n = signal.lfilter([1.0 - alpha], [1.0, -alpha], raw_n)
            filt_n *= 1.0 + 0.0005 * slope * slope
        elif slope > 0.0:
            # High-pass FIR tilt matching DrumSynth
            b_coeff = -slope / 50.0
            c_coeff = abs(slope) / 100.0
            filt_n = signal.lfilter([1.0, b_coeff, c_coeff], [1.0], raw_n)
        else:
            filt_n = raw_n
        out += n_lvl * n_env * filt_n

    # 3. Overtones section (dual oscillators with add / ring-mod / FM / cymbal modes)
    if ot_on:
        o_lvl = (_get_float(ot_sec, "level", 128.0) / 128.0) ** 2
        of1 = max(15.0, _get_float(ot_sec, "f1", 200.0) * master_tune)
        of2 = max(15.0, _get_float(ot_sec, "f2", 120.0) * master_tune)
        ow1 = _get_int(ot_sec, "wave1", 0)
        ow2 = _get_int(ot_sec, "wave2", 0)
        omode = _get_int(ot_sec, "method", 2)
        param = float(np.clip(_get_float(ot_sec, "param", 50.0), 0.0, 100.0))
        bal2 = param * 0.01
        bal1 = 1.0 - bal2
        track1 = _get_int(ot_sec, "track1", 0) == 1 and tone_on
        track2 = _get_int(ot_sec, "track2", 0) == 1 and tone_on

        e1 = _eval_envelope(*envelopes["ot1"], length)
        e2 = _eval_envelope(*envelopes["ot2"], length)

        w_of1 = 2.0 * np.pi * of1 / SAMPLE_RATE
        w_of2 = 2.0 * np.pi * of2 / SAMPLE_RATE
        base_f1 = max(1e-4, float(tone_omega[0]))
        omega1 = tone_omega * (w_of1 / base_f1) if track1 else np.full(length, w_of1)
        omega2 = tone_omega * (w_of2 / base_f1) if track2 else np.full(length, w_of2)
        _omega_lo = 2.0 * np.pi * 15.0 / SAMPLE_RATE
        ph1 = np.cumsum(np.clip(omega1, _omega_lo, np.pi * 0.95))
        ph2 = np.cumsum(np.clip(omega2, _omega_lo, np.pi * 0.95))

        if omode == 1:
            # Ring modulation
            ot_sig = _osc_wave(ph1, ow1) * e1 * _osc_wave(ph2, ow2) * e2
        elif omode == 2:
            # FM synthesis
            drive = (param**3) / 125000.0
            mod = _osc_wave(ph2, ow2) * e2 * drive * 4.0
            ot_sig = _osc_wave(ph1 + mod, ow1) * e1
        else:
            # Additive mix (0) or metallic blend (3+)
            ot_sig = bal1 * _osc_wave(ph1, ow1) * e1 + bal2 * _osc_wave(ph2, ow2) * e2
        out += o_lvl * ot_sig

    # 4. NoiseBand & NoiseBand2
    if nb1_on:
        b1_lvl = (_get_float(nb1_sec, "level", 128.0) / 128.0) ** 2
        b1_f = _get_float(nb1_sec, "f", 1000.0) * master_tune
        b1_df = _get_float(nb1_sec, "df", 50.0)
        b1_env = _eval_envelope(*envelopes["nb1"], length)
        out += b1_lvl * _bandpass_noise(rng, length, b1_f, b1_df, b1_env)

    if nb2_on:
        b2_lvl = (_get_float(nb2_sec, "level", 128.0) / 128.0) ** 2
        b2_f = _get_float(nb2_sec, "f", 1000.0) * master_tune
        b2_df = _get_float(nb2_sec, "df", 50.0)
        b2_env = _eval_envelope(*envelopes["nb2"], length)
        out += b2_lvl * _bandpass_noise(rng, length, b2_f, b2_df, b2_env)

    # 5. Main filter: time-varying RBJ LP/HP following FilterEnv, with patch Resonance.
    # (Previously flattened the envelope to its mean cutoff and ignored Resonance.)
    if _get_int(gen, "filter", 0) == 1:
        f_env = _eval_envelope(*envelopes["filter"], length)
        fc_t = np.clip(120.0 + f_env * 14000.0, 80.0, SAMPLE_RATE * 0.45)
        a_sm = float(np.exp(-1.0 / (0.002 * SAMPLE_RATE)))
        zi_sm = signal.lfilter_zi([1.0 - a_sm], [1.0, -a_sm]) * fc_t[0]
        fc_t, _ = signal.lfilter([1.0 - a_sm], [1.0, -a_sm], fc_t, zi=zi_sm)
        q_res = 0.7 + float(np.clip(_get_float(gen, "resonance", 0.0), 0.0, 100.0)) / 100.0 * 7.3
        is_hp = _get_int(gen, "highpass", 0) == 1
        if float(np.max(fc_t) - np.min(fc_t)) < 1.0:
            fc_static = float(np.clip(fc_t[0], 80.0, SAMPLE_RATE * 0.45))
            w0 = 2.0 * np.pi * fc_static / SAMPLE_RATE
            cos_w0 = float(np.cos(w0))
            alpha = float(np.sin(w0) / (2.0 * q_res))
            a0 = 1.0 + alpha
            if is_hp:
                b_coeff = np.array([(1.0 + cos_w0) * 0.5, -(1.0 + cos_w0), (1.0 + cos_w0) * 0.5]) / a0
            else:
                b_coeff = np.array([(1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5]) / a0
            a_coeff = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0])
            zi_state = signal.lfilter_zi(b_coeff, a_coeff) * out[0]
            out, _ = signal.lfilter(b_coeff, a_coeff, out, zi=zi_state)
        else:
            blk = 256
            starts = np.arange(0, length, blk)
            ends = np.minimum(length, starts + blk)
            mids = (starts + ends) // 2
            fc_blocks = np.clip(fc_t[mids], 80.0, SAMPLE_RATE * 0.45)
            w0_arr = 2.0 * np.pi * fc_blocks / SAMPLE_RATE
            cos_w0_arr = np.cos(w0_arr)
            alpha_arr = np.sin(w0_arr) / (2.0 * q_res)
            a0_arr = 1.0 + alpha_arr
            if is_hp:
                b0_arr = ((1.0 + cos_w0_arr) * 0.5) / a0_arr
                b1_arr = -(1.0 + cos_w0_arr) / a0_arr
            else:
                b0_arr = ((1.0 - cos_w0_arr) * 0.5) / a0_arr
                b1_arr = (1.0 - cos_w0_arr) / a0_arr
            b_blocks = np.column_stack((b0_arr, b1_arr, b0_arr))
            a_blocks = np.column_stack((np.ones_like(a0_arr), (-2.0 * cos_w0_arr) / a0_arr, (1.0 - alpha_arr) / a0_arr))

            filtered = np.empty_like(out)
            zi_state = signal.lfilter_zi(b_blocks[0], a_blocks[0]) * out[0]
            for idx, (start, end) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True)):
                filtered[start:end], zi_state = signal.lfilter(
                    b_blocks[idx], a_blocks[idx], out[start:end], zi=zi_state
                )
            out = filtered

    # 6. Distortion section (clipping + bit reduction + sample-rate reduction)
    if dist_on:
        clip_db = _get_float(dist_sec, "clipping", 0.0)
        bits = _get_int(dist_sec, "bits", 0)
        rate_div = 1 + _get_int(dist_sec, "rate", 0)
        if rate_div == 5:
            rate_div = 8
        elif rate_div == 6:
            rate_div = 10
        elif rate_div >= 7:
            rate_div = 20

        out *= float(10.0 ** (clip_db / 20.0))
        out = np.tanh(out)
        if bits > 0:
            levels = max(2.0, 2.0 ** max(2, 12 - bits))
            out = np.round(out * levels) / levels
        if rate_div > 1:
            held = out[::rate_div]
            out = np.repeat(held, rate_div)[:length]
        # Asymmetric clipping creates sustained DC after loud hits (measured to
        # -0.17 mean); block it locally at 20 Hz.
        sos_hp = signal.butter(1, 20.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
        out = signal.sosfilt(sos_hp, out)

    out *= master_gain

    # 2 ms raised-cosine fade-in (envelopes/oscillator phase start at full value,
    # so most patches otherwise begin with a full-scale step) + fade-out tail guard.
    fade_in = min(96, length // 4)
    if fade_in > 1:
        out[:fade_in] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_in))
    fade_n = min(96, length // 4)
    if fade_n > 1:
        out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    if normalize_peak > 0.0:
        peak = float(np.max(np.abs(out)))
        if peak > 1e-8:
            out = out * (normalize_peak / peak)

    mono = np.clip(out, -1.0, 1.0).astype(np.float32)
    return AudioBuffer(np.vstack([mono, mono]))
