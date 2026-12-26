"""Additive / spectral resynthesis instrument (``SpectralSynth``).

Supports procedural harmonic/inharmonic spectral presets as well as spectral
analysis of any ``AudioBuffer``, audio file, or ``SMSModel`` with real-time
control over harmonic/noise balance, spectral tilt, odd/even balance,
inharmonicity, formant shift, time-scan, freeze, ADSR, and resonant filter.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core._asset_resolver import (
    AssetReference,
    looks_like_filesystem_path,
    resolve_asset_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import _get_jit_kernel, adsr_envelope
from vibewhl.core.dsp import rbj_section_coeffs as _rbj_section_coeffs
from vibewhl.core.dsp import timevarying_biquad_run as _timevarying_biquad_run
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.sms_synth import sms_synth  # noqa: F401
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_note_expression_post,
    build_cc_curve,
    build_note_expression_curves,
    build_pitch_bend_curve,
    extend_for_sustain_seconds,
    max_sustain_end_seconds,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

SpectralSource = Any  # str | Path | AudioBuffer | SMSModel | None

_STEREO_PHASE_OFFSET: float = 0.08
_STEREO_COS_OFF: float = math.cos(_STEREO_PHASE_OFFSET)
_STEREO_SIN_OFF: float = math.sin(_STEREO_PHASE_OFFSET)
_SPECTRAL_FILTER_MODES: dict[str, int] = {
    "lowpass": 0,
    "lp": 0,
    "highpass": 1,
    "hp": 1,
    "bandpass": 2,
    "bp": 2,
    "notch": 3,
}
_SPECTRAL_BLOCK_SIZE: int = 128


def _additive_bank_const_kernel(
    voice_l: np.ndarray,
    voice_r: np.ndarray,
    act_amps: np.ndarray,
    act_ratios: np.ndarray,
    act_signs: np.ndarray,
    dphi_base: float,
    voice_n: int,
) -> None:
    """Synthesize constant-pitch additive partials via float64 complex-phasor recurrence."""
    cos_p = _STEREO_COS_OFF
    sin_p_abs = _STEREO_SIN_OFF
    n_partials = act_amps.shape[0]
    for p in range(n_partials):
        a = act_amps[p]
        dphi = dphi_base * act_ratios[p]
        step_c = math.cos(dphi)
        step_s = math.sin(dphi)
        cr = step_c
        sr = step_s
        sin_p = sin_p_abs * act_signs[p]
        w_s = a * cos_p
        w_c = a * sin_p
        for i in range(voice_n):
            s_term = w_s * sr
            c_term = w_c * cr
            voice_l[i] += s_term + c_term
            voice_r[i] += s_term - c_term
            next_c = cr * step_c - sr * step_s
            next_s = sr * step_c + cr * step_s
            cr = next_c
            sr = next_s
            if (i & 4095) == 4095:
                inv_r = 1.0 / math.sqrt(cr * cr + sr * sr)
                cr *= inv_r
                sr *= inv_r


def _additive_bank_mod_kernel(
    voice_l: np.ndarray,
    voice_r: np.ndarray,
    phase_base: np.ndarray,
    act_amps: np.ndarray,
    act_ratios: np.ndarray,
    act_signs: np.ndarray,
) -> None:
    """Synthesize pitch-modulated additive partials with single sin/cos evaluation per partial."""
    cos_p = _STEREO_COS_OFF
    sin_p_abs = _STEREO_SIN_OFF
    n_partials = act_amps.shape[0]
    voice_n = phase_base.shape[0]
    for p in range(n_partials):
        a = act_amps[p]
        r = act_ratios[p]
        sin_p = sin_p_abs * act_signs[p]
        w_s = a * cos_p
        w_c = a * sin_p
        for i in range(voice_n):
            ph = phase_base[i] * r
            s_term = w_s * math.sin(ph)
            c_term = w_c * math.cos(ph)
            voice_l[i] += s_term + c_term
            voice_r[i] += s_term - c_term


def _additive_bank_blocks_const_kernel(
    voice_l: np.ndarray,
    voice_r: np.ndarray,
    amp_knots: np.ndarray,
    valid_ratios: np.ndarray,
    act_signs: np.ndarray,
    dphi_base: float,
    block_size: int,
    voice_n: int,
) -> None:
    """Synthesize constant-pitch block-evolving additive partials with linear block-edge ramping."""
    cos_p = _STEREO_COS_OFF
    sin_p_abs = _STEREO_SIN_OFF
    n_partials = valid_ratios.shape[0]
    n_blocks = amp_knots.shape[0] - 1
    for p in range(n_partials):
        dphi = dphi_base * valid_ratios[p]
        step_c = math.cos(dphi)
        step_s = math.sin(dphi)
        cr = step_c
        sr = step_s
        sin_p = sin_p_abs * act_signs[p]
        for b in range(n_blocks):
            b0 = b * block_size
            b1 = b0 + block_size
            b1 = min(b1, voice_n)
            blk_len = b1 - b0
            if blk_len <= 0:
                break
            a0 = amp_knots[b, p]
            a1 = amp_knots[b + 1, p]
            da = (a1 - a0) / float(blk_len)
            a = a0
            for i in range(b0, b1):
                s_term = (a * cos_p) * sr
                c_term = (a * sin_p) * cr
                voice_l[i] += s_term + c_term
                voice_r[i] += s_term - c_term
                a += da
                next_c = cr * step_c - sr * step_s
                next_s = sr * step_c + cr * step_s
                cr = next_c
                sr = next_s
                if (i & 4095) == 4095:
                    inv_r = 1.0 / math.sqrt(cr * cr + sr * sr)
                    cr *= inv_r
                    sr *= inv_r


def _additive_bank_blocks_mod_kernel(
    voice_l: np.ndarray,
    voice_r: np.ndarray,
    phase_base: np.ndarray,
    amp_knots: np.ndarray,
    valid_ratios: np.ndarray,
    act_signs: np.ndarray,
    block_size: int,
) -> None:
    """Synthesize pitch-modulated block-evolving additive partials with linear block-edge ramping."""
    cos_p = _STEREO_COS_OFF
    sin_p_abs = _STEREO_SIN_OFF
    n_partials = valid_ratios.shape[0]
    voice_n = phase_base.shape[0]
    n_blocks = amp_knots.shape[0] - 1
    for p in range(n_partials):
        r = valid_ratios[p]
        sin_p = sin_p_abs * act_signs[p]
        for b in range(n_blocks):
            b0 = b * block_size
            b1 = b0 + block_size
            b1 = min(b1, voice_n)
            blk_len = b1 - b0
            if blk_len <= 0:
                break
            a0 = amp_knots[b, p]
            a1 = amp_knots[b + 1, p]
            da = (a1 - a0) / float(blk_len)
            a = a0
            for i in range(b0, b1):
                ph = phase_base[i] * r
                s_term = (a * cos_p) * math.sin(ph)
                c_term = (a * sin_p) * math.cos(ph)
                voice_l[i] += s_term + c_term
                voice_r[i] += s_term - c_term
                a += da


def _additive_bank_blocks_numpy_fallback(
    voice_l: np.ndarray,
    voice_r: np.ndarray,
    phase_base: np.ndarray,
    amp_knots: np.ndarray,
    valid_ratios: np.ndarray,
    act_signs: np.ndarray,
    block_size: int,
) -> None:
    """Pure-NumPy fallback for block-evolving additive synthesis with linear block-edge ramping."""
    cos_p = _STEREO_COS_OFF
    sin_p_vec = act_signs * _STEREO_SIN_OFF
    voice_n = phase_base.shape[0]
    n_blocks = amp_knots.shape[0] - 1
    for b in range(n_blocks):
        b0 = b * block_size
        b1 = min(voice_n, b0 + block_size)
        blk_len = b1 - b0
        if blk_len <= 0:
            break
        ramp = (np.arange(blk_len, dtype=np.float64) / float(blk_len))[:, np.newaxis]
        a_blk = (
            amp_knots[b : b + 1, :]
            + (amp_knots[b + 1 : b + 2, :] - amp_knots[b : b + 1, :]) * ramp
        )
        ph_blk = phase_base[b0:b1, np.newaxis] * valid_ratios[np.newaxis, :]
        s_blk = np.sum(np.sin(ph_blk) * a_blk, axis=1) * cos_p
        c_blk = np.sum(np.cos(ph_blk) * (a_blk * sin_p_vec[np.newaxis, :]), axis=1)
        voice_l[b0:b1] += s_blk + c_blk
        voice_r[b0:b1] += s_blk - c_blk


def _additive_bank_numpy_fallback(
    voice_l: np.ndarray,
    voice_r: np.ndarray,
    phase_base: np.ndarray,
    act_amps: np.ndarray,
    act_ratios: np.ndarray,
    act_signs: np.ndarray,
) -> None:
    """Pure-NumPy fallback when numba is unavailable."""
    cos_p = _STEREO_COS_OFF
    sin_p_abs = _STEREO_SIN_OFF
    for p in range(act_amps.shape[0]):
        a = float(act_amps[p])
        r = float(act_ratios[p])
        sin_p = sin_p_abs * float(act_signs[p])
        ph = phase_base * r
        s_term = (a * cos_p) * np.sin(ph)
        c_term = (a * sin_p) * np.cos(ph)
        voice_l += s_term + c_term
        voice_r += s_term - c_term


SPECTRAL_PRESETS: dict[str, dict[str, Any]] = {
    "glass_pad": {
        "harmonic_gain": 1.0,
        "noise_gain": 0.08,
        "spectral_tilt": -1.5,
        "odd_even_balance": -0.3,
        "inharmonicity": 0.04,
        "formant_shift": 3.0,
        "attack_s": 0.25,
        "decay_s": 0.5,
        "sustain": 0.85,
        "release_s": 0.65,
        "cutoff_hz": 12000.0,
    },
    "choir_morph": {
        "harmonic_gain": 1.0,
        "noise_gain": 0.14,
        "spectral_tilt": -3.5,
        "odd_even_balance": 0.1,
        "inharmonicity": 0.0,
        "formant_shift": 0.0,
        "attack_s": 0.18,
        "decay_s": 0.35,
        "sustain": 0.88,
        "release_s": 0.45,
        "cutoff_hz": 8000.0,
    },
    "metallic_bell": {
        "harmonic_gain": 1.0,
        "noise_gain": 0.05,
        "spectral_tilt": 1.5,
        "odd_even_balance": 0.25,
        "inharmonicity": 0.32,
        "formant_shift": 5.0,
        "attack_s": 0.004,
        "decay_s": 1.1,
        "sustain": 0.1,
        "release_s": 1.2,
        "cutoff_hz": 16000.0,
    },
    "warm_organ": {
        "harmonic_gain": 1.0,
        "noise_gain": 0.02,
        "spectral_tilt": -4.0,
        "odd_even_balance": -0.2,
        "inharmonicity": 0.0,
        "formant_shift": -2.0,
        "attack_s": 0.008,
        "decay_s": 0.15,
        "sustain": 0.95,
        "release_s": 0.12,
        "cutoff_hz": 7500.0,
    },
    "frozen_strings": {
        "harmonic_gain": 1.0,
        "noise_gain": 0.12,
        "spectral_tilt": -2.0,
        "odd_even_balance": 0.0,
        "inharmonicity": 0.01,
        "formant_shift": 1.0,
        "freeze": 1.0,
        "attack_s": 0.3,
        "decay_s": 0.4,
        "sustain": 0.9,
        "release_s": 0.7,
        "cutoff_hz": 10000.0,
    },
    "harmonic_drone": {
        "harmonic_gain": 1.1,
        "noise_gain": 0.18,
        "spectral_tilt": -2.5,
        "odd_even_balance": -0.5,
        "inharmonicity": 0.02,
        "formant_shift": -4.0,
        "attack_s": 0.4,
        "decay_s": 0.5,
        "sustain": 0.92,
        "release_s": 0.8,
        "cutoff_hz": 6000.0,
    },
    "spectral_brass": {
        "harmonic_gain": 1.0,
        "noise_gain": 0.1,
        "spectral_tilt": 0.5,
        "odd_even_balance": 0.15,
        "inharmonicity": 0.0,
        "formant_shift": 2.0,
        "attack_s": 0.04,
        "decay_s": 0.2,
        "sustain": 0.82,
        "release_s": 0.22,
        "cutoff_hz": 11000.0,
    },
    "crystalline_pluck": {
        "harmonic_gain": 1.0,
        "noise_gain": 0.06,
        "spectral_tilt": 2.0,
        "odd_even_balance": 0.4,
        "inharmonicity": 0.14,
        "formant_shift": 6.0,
        "attack_s": 0.002,
        "decay_s": 0.35,
        "sustain": 0.05,
        "release_s": 0.45,
        "cutoff_hz": 15000.0,
    },
}


def _adsr_envelope(
    note_n: int,
    voice_n: int,
    *,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float,
) -> np.ndarray:
    return adsr_envelope(
        voice_n,
        note_n,
        attack_s=attack_s,
        decay_s=decay_s,
        sustain=sustain,
        release_s=release_s,
        decay_curve="exp",
        release_curve="exp",
        min_attack_s=0.0005,
        min_decay_s=0.001,
        min_release_s=0.002,
    )


def _analyze_buffer_spectrum(
    buf: AudioBuffer, num_partials: int = 32, n_frames: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized ``(n_frames, num_partials)`` harmonic profile & residual noise energy."""
    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    n = mono.size
    if n < 64:
        return _default_spectral_frames(num_partials, n_frames)

    win_size = min(2048, max(256, 1 << int(math.log2(max(256, n // 4)))))
    win = np.hanning(win_size)
    starts = np.linspace(0, max(0, n - win_size), n_frames).astype(np.int64)
    frames = np.zeros((n_frames, num_partials), dtype=np.float32)
    noise_env = np.zeros(n_frames, dtype=np.float32)

    for fi, s0 in enumerate(starts):
        seg = mono[s0 : s0 + win_size]
        if seg.size < win_size:
            seg = np.pad(seg, (0, win_size - seg.size))
        mag = np.abs(np.fft.rfft(seg * win))
        if mag.size < 4:
            continue
        # Estimate fundamental bin in 50..1200 Hz
        lo_bin = max(1, int(50.0 * win_size / SAMPLE_RATE))
        hi_bin = min(
            mag.size - 1, max(lo_bin + 1, int(1200.0 * win_size / SAMPLE_RATE))
        )
        f0_bin = lo_bin + int(np.argmax(mag[lo_bin:hi_bin]))
        for k in range(1, num_partials + 1):
            b = k * f0_bin
            if b >= mag.size:
                break
            b0 = max(1, b - 1)
            b1 = min(mag.size, b + 2)
            frames[fi, k - 1] = float(np.max(mag[b0:b1]))
        # High-frequency residual ratio as noise proxy
        tot = float(np.sum(mag)) + 1e-9
        hf = float(np.sum(mag[mag.size // 3 :]))
        noise_env[fi] = float(np.clip(hf / tot, 0.0, 1.0))

    peak = float(np.max(frames))
    if peak > 1e-8:
        frames /= np.float32(peak)
    else:
        return _default_spectral_frames(num_partials, n_frames)
    return frames, noise_env


def _default_spectral_frames(
    num_partials: int = 32, n_frames: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a smooth evolving procedural harmonic spectral table."""
    k = np.arange(1, num_partials + 1, dtype=np.float64)
    frames = np.zeros((n_frames, num_partials), dtype=np.float32)
    noise_env = np.zeros(n_frames, dtype=np.float32)
    for fi in range(n_frames):
        pos = fi / max(1.0, float(n_frames - 1))
        rolloff = 1.0 / np.power(k, 0.95 + 0.55 * pos)
        formant = 0.65 + 0.35 * np.cos(0.45 * k - 2.2 * pos)
        frames[fi] = (rolloff * formant).astype(np.float32)
        noise_env[fi] = float(0.25 * (1.0 - 0.5 * pos))
    frames /= np.float32(max(1e-8, float(np.max(frames))))
    return frames, noise_env


def _extract_sms_frames(
    sms_model: Any, num_partials: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized harmonic frames and noise envelope from an ``SMSModel``."""
    mags = getattr(sms_model, "harmonic_mags", None)
    if (
        mags is None
        or not isinstance(mags, np.ndarray)
        or mags.ndim != 2
        or mags.size == 0
    ):
        return _default_spectral_frames(num_partials, 16)
    n_f, n_h = mags.shape
    frames = np.zeros((n_f, num_partials), dtype=np.float32)
    copy_h = min(n_h, num_partials)
    frames[:, :copy_h] = np.abs(mags[:, :copy_h]).astype(np.float32)
    peak = float(np.max(frames))
    if peak > 1e-8:
        frames /= np.float32(peak)
    noise = getattr(sms_model, "residual_noise", None)
    if isinstance(noise, np.ndarray) and noise.size > 0:
        rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
        noise_env = np.full(n_f, float(np.clip(rms * 4.0, 0.0, 1.0)), dtype=np.float32)
    else:
        noise_env = np.full(n_f, 0.15, dtype=np.float32)
    return frames, noise_env


class SpectralSynth(ExpressiveInstrumentMixin):
    """Polyphonic additive / spectral resynthesis instrument conforming to ``InstrumentProtocol``."""

    def __init__(
        self,
        source: SpectralSource = None,
        *,
        num_partials: int = 32,
        harmonic_gain: float | None = None,
        noise_gain: float | None = None,
        spectral_tilt: float | None = None,
        odd_even_balance: float | None = None,
        inharmonicity: float | None = None,
        formant_shift: float | None = None,
        time_scan: float | None = None,
        freeze: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        attack_s: float | None = None,
        decay_s: float | None = None,
        sustain: float | None = None,
        release_s: float | None = None,
        filter_mode: str = "lowpass",
        filter_env_amount: float = 0.0,
        filter_attack_s: float = 0.01,
        filter_decay_s: float = 0.25,
        filter_sustain: float = 0.3,
        filter_release_s: float = 0.25,
        lfo1_rate: float = 4.0,
        lfo1_waveform: str = "sine",
        lfo2_rate: float = 0.8,
        lfo2_waveform: str = "triangle",
        mod_routes: Sequence[Any] | None = None,
        scan_speed: float = 0.35,
        voice_mode: str = "poly",
        glide_ms: float = 0.0,
        seed: int = 0,
        preset: str | None = None,
        _allow_filesystem: bool = True,
    ) -> None:
        from vibewhl.instruments._voice_mod import parse_mod_routes, validate_voice_mode

        if preset is not None and source is None:
            source = preset
        self.num_partials = max(4, min(64, int(num_partials)))
        self.seed = int(seed)
        self.preset_name: str | None = None
        self._source_ref: str | None = None

        base: dict[str, Any] = {}
        if isinstance(source, str) and source.strip().lower() in SPECTRAL_PRESETS:
            p_key = source.strip().lower()
            self.preset_name = p_key
            base = dict(SPECTRAL_PRESETS[p_key])
            self._frames, self._noise_env = _default_spectral_frames(
                self.num_partials, 16
            )
        elif source is None:
            self._frames, self._noise_env = _default_spectral_frames(
                self.num_partials, 16
            )
        elif isinstance(source, AudioBuffer):
            self._frames, self._noise_env = _analyze_buffer_spectrum(
                source, self.num_partials
            )
        elif hasattr(source, "harmonic_mags"):
            self._frames, self._noise_env = _extract_sms_frames(
                source, self.num_partials
            )
        elif isinstance(source, (str, Path)):
            self._source_ref = str(source)
            p = Path(source).expanduser()
            if _allow_filesystem and p.exists() and p.is_file():
                buf = AudioBuffer.load_wav(p)
                self._frames, self._noise_env = _analyze_buffer_spectrum(
                    buf, self.num_partials
                )
            else:
                from vibewhl.instruments.sample_library import load_sample

                buf = load_sample(str(source))
                self._frames, self._noise_env = _analyze_buffer_spectrum(
                    buf, self.num_partials
                )
        else:
            raise TypeValidationError(
                f"SpectralSynth source must be preset name, AudioBuffer, SMSModel, path, or None; got {type(source).__name__}"
            )

        def _pick(name: str, val: float | None, default: float) -> float:
            if val is not None:
                return float(val)
            return float(base.get(name, default))

        self.harmonic_gain = float(
            np.clip(_pick("harmonic_gain", harmonic_gain, 1.0), 0.0, 2.0)
        )
        self.noise_gain = float(
            np.clip(_pick("noise_gain", noise_gain, 0.12), 0.0, 2.0)
        )
        self.spectral_tilt = float(
            np.clip(_pick("spectral_tilt", spectral_tilt, 0.0), -12.0, 12.0)
        )
        self.odd_even_balance = float(
            np.clip(_pick("odd_even_balance", odd_even_balance, 0.0), -1.0, 1.0)
        )
        self.inharmonicity = float(
            np.clip(_pick("inharmonicity", inharmonicity, 0.0), 0.0, 1.0)
        )
        self.formant_shift = float(
            np.clip(_pick("formant_shift", formant_shift, 0.0), -12.0, 12.0)
        )
        self.time_scan = float(np.clip(_pick("time_scan", time_scan, 0.0), 0.0, 1.0))
        self.freeze = float(np.clip(_pick("freeze", freeze, 0.0), 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(_pick("cutoff_hz", cutoff_hz, 14000.0), 40.0, SAMPLE_RATE * 0.45)
        )
        self.resonance = float(np.clip(_pick("resonance", resonance, 0.707), 0.5, 10.0))
        self.attack_s = max(0.0005, _pick("attack_s", attack_s, 0.02))
        self.decay_s = max(0.001, _pick("decay_s", decay_s, 0.35))
        self.sustain = float(np.clip(_pick("sustain", sustain, 0.78), 0.0, 1.0))
        self.release_s = max(0.002, _pick("release_s", release_s, 0.35))
        fm = str(filter_mode).strip().lower()
        if fm not in _SPECTRAL_FILTER_MODES:
            raise ParameterValidationError(
                f"Unsupported SpectralSynth filter_mode '{filter_mode}'. "
                "Valid: lowpass, highpass, bandpass, notch."
            )
        self.filter_mode = fm
        self.filter_env_amount = float(filter_env_amount)
        self.filter_attack_s = max(0.0005, float(filter_attack_s))
        self.filter_decay_s = max(0.001, float(filter_decay_s))
        self.filter_sustain = float(np.clip(filter_sustain, 0.0, 1.0))
        self.filter_release_s = max(0.002, float(filter_release_s))
        self.lfo1_rate = max(0.01, float(lfo1_rate))
        self.lfo1_waveform = str(lfo1_waveform).strip().lower()
        self.lfo2_rate = max(0.01, float(lfo2_rate))
        self.lfo2_waveform = str(lfo2_waveform).strip().lower()
        self.mod_routes = parse_mod_routes(mod_routes)
        self.scan_speed = float(np.clip(scan_speed, -4.0, 4.0))
        self.voice_mode = validate_voice_mode(voice_mode)
        self.glide_ms = max(0.0, float(glide_ms))

    def inspect(self) -> dict[str, Any]:
        return {
            "preset": self.preset_name,
            "source": self._source_ref,
            "num_partials": self.num_partials,
            "num_frames": int(self._frames.shape[0]),
            "freeze": self.freeze,
            "filter_mode": self.filter_mode,
            "lfo1_waveform": self.lfo1_waveform,
            "lfo2_waveform": self.lfo2_waveform,
            "mod_route_count": len(self.mod_routes),
            "voice_mode": self.voice_mode,
            "params": {
                "harmonic_gain": self.harmonic_gain,
                "noise_gain": self.noise_gain,
                "spectral_tilt": self.spectral_tilt,
                "odd_even_balance": self.odd_even_balance,
                "inharmonicity": self.inharmonicity,
                "formant_shift": self.formant_shift,
                "time_scan": self.time_scan,
                "scan_speed": self.scan_speed,
                "cutoff_hz": self.cutoff_hz,
                "resonance": self.resonance,
                "filter_env_amount": self.filter_env_amount,
                "lfo1_rate": self.lfo1_rate,
                "lfo2_rate": self.lfo2_rate,
                "glide_ms": self.glide_ms,
            },
        }

    def validate(self, *, location: str = "spectral_synth") -> list[Any]:
        """Preflight-validate SpectralSynth configuration without synthesizing audio."""
        from vibewhl.core.validation import ValidationIssue

        issues: list[ValidationIssue] = []
        if self._frames.size == 0 or int(self._frames.shape[0]) == 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="empty_spectral_frames",
                    location=f"{location}.frames",
                    message="SpectralSynth has zero spectral frames and cannot render.",
                    hint="Provide a non-empty preset or audio source.",
                )
            )
        if not isinstance(self.num_partials, int) or self.num_partials < 1:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_instrument_parameter",
                    location=f"{location}.num_partials",
                    message=f"SpectralSynth.num_partials must be >= 1, got {self.num_partials!r}.",
                    hint="Set num_partials to a positive integer.",
                )
            )
        if self.filter_mode not in ("lowpass", "bandpass", "highpass", "off", "none"):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_instrument_parameter",
                    location=f"{location}.filter_mode",
                    message=f"Unknown SpectralSynth filter_mode {self.filter_mode!r}.",
                    hint="Use one of: lowpass, bandpass, highpass, off.",
                )
            )
        specs = self.default_parameter_specs()
        for k, spec in specs.items():
            if not hasattr(self, k):
                continue
            val = getattr(self, k)
            try:
                fv = float(val)
            except (TypeError, ValueError):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{k}",
                        message=f"SpectralSynth.{k} must be numeric, got {val!r}.",
                        hint=f"Set {k} to a finite float.",
                    )
                )
                continue
            if not math.isfinite(fv):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{k}",
                        message=f"SpectralSynth.{k} must be finite, got {val!r}.",
                        hint=f"Set {k} to a finite float.",
                    )
                )
                continue
            if spec.min_value is not None and fv < spec.min_value:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{k}",
                        message=(
                            f"SpectralSynth.{k} ({fv}) is below minimum {spec.min_value}."
                        ),
                        hint=f"Set {k} >= {spec.min_value}.",
                    )
                )
            if spec.max_value is not None and fv > spec.max_value:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{k}",
                        message=(
                            f"SpectralSynth.{k} ({fv}) exceeds maximum {spec.max_value}."
                        ),
                        hint=f"Set {k} <= {spec.max_value}.",
                    )
                )
        return issues

    def supported_note_expressions(self) -> frozenset[str]:
        return frozenset(
            {"pitch_bend", "timbre", "pressure", "vibrato", "pan", "fine_pitch"}
        )

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "harmonic_gain": ParameterSpec(
                "harmonic_gain", 1.0, min_value=0.0, max_value=2.0
            ),
            "noise_gain": ParameterSpec(
                "noise_gain", 0.12, min_value=0.0, max_value=2.0
            ),
            "spectral_tilt": ParameterSpec(
                "spectral_tilt", 0.0, min_value=-12.0, max_value=12.0, unit="dB/oct"
            ),
            "odd_even_balance": ParameterSpec(
                "odd_even_balance", 0.0, min_value=-1.0, max_value=1.0
            ),
            "inharmonicity": ParameterSpec(
                "inharmonicity", 0.0, min_value=0.0, max_value=1.0
            ),
            "formant_shift": ParameterSpec(
                "formant_shift", 0.0, min_value=-12.0, max_value=12.0, unit="semitones"
            ),
            "time_scan": ParameterSpec("time_scan", 0.0, min_value=0.0, max_value=1.0),
            "freeze": ParameterSpec("freeze", 0.0, min_value=0.0, max_value=1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                14000.0,
                min_value=40.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                "resonance", 0.707, min_value=0.5, max_value=10.0
            ),
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=2.0),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        specs = self.default_parameter_specs()
        for name in (
            "harmonic_gain",
            "noise_gain",
            "spectral_tilt",
            "odd_even_balance",
            "inharmonicity",
            "formant_shift",
            "time_scan",
            "freeze",
            "cutoff_hz",
            "resonance",
        ):
            base = specs[name]
            specs[name] = ParameterSpec(
                name=base.name,
                default=float(getattr(self, name)),
                min_value=base.min_value,
                max_value=base.max_value,
                unit=base.unit,
            )
        return specs

    def _sample_frame_amps(
        self,
        scan_pos: float,
        tilt: float,
        odd_even: float,
        formant_semis: float,
    ) -> tuple[np.ndarray, float]:
        n_f = self._frames.shape[0]
        pos = float(np.clip(scan_pos, 0.0, 1.0)) * max(0, n_f - 1)
        i0 = math.floor(pos)
        i1 = min(n_f - 1, i0 + 1)
        frac = pos - i0
        amps = (1.0 - frac) * self._frames[i0] + frac * self._frames[i1]
        noise_lvl = float(
            (1.0 - frac) * self._noise_env[i0] + frac * self._noise_env[i1]
        )

        k = np.arange(1, self.num_partials + 1, dtype=np.float64)
        # Formant shift resamples the harmonic envelope along the partial axis
        if abs(formant_semis) > 1e-4:
            ratio = 2.0 ** (-formant_semis / 12.0)
            src_idx = np.clip(k * ratio - 1.0, 0.0, self.num_partials - 1.0)
            amps = np.interp(
                src_idx,
                np.arange(self.num_partials, dtype=np.float64),
                amps.astype(np.float64),
            ).astype(np.float32)

        # Spectral tilt (dB/octave)
        if abs(tilt) > 1e-4:
            octaves = np.log2(k)
            tilt_gain = np.power(10.0, (tilt * octaves) / 20.0)
            amps = (amps * tilt_gain).astype(np.float32)

        # Odd / even harmonic balance (-1 = odd only, +1 = even emphasis)
        if abs(odd_even) > 1e-4:
            is_even = (np.arange(1, self.num_partials + 1) % 2) == 0
            oe_gain = np.ones(self.num_partials, dtype=np.float32)
            if odd_even < 0.0:
                oe_gain[is_even] = float(max(0.0, 1.0 + odd_even))
            else:
                oe_gain[~is_even] = float(max(0.15, 1.0 - 0.85 * odd_even))
                oe_gain[0] = 1.0  # keep fundamental present
            amps = (amps * oe_gain).astype(np.float32)

        norm = float(np.sum(np.abs(amps)))
        if norm > 1e-6:
            amps = (amps / np.float32(norm) * np.float32(1.6)).astype(np.float32)
        return amps, noise_lvl

    def _sample_frame_amps_batch(
        self,
        scan_pos: np.ndarray,
        tilt: np.ndarray,
        odd_even: float,
        formant_semis: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized batch evaluation of `(n_knots, num_partials)` amplitudes and `(n_knots,)` noise."""
        n_f = self._frames.shape[0]
        n_knots = scan_pos.size
        pos = np.clip(scan_pos, 0.0, 1.0) * float(max(0, n_f - 1))
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(n_f - 1, i0 + 1)
        frac = pos - i0

        amps = (1.0 - frac)[:, np.newaxis] * self._frames[i0].astype(np.float64) + frac[
            :, np.newaxis
        ] * self._frames[i1].astype(np.float64)
        noise_lvls = (1.0 - frac) * self._noise_env[i0].astype(
            np.float64
        ) + frac * self._noise_env[i1].astype(np.float64)

        k = np.arange(1, self.num_partials + 1, dtype=np.float64)
        if np.any(np.abs(formant_semis) > 1e-4):
            ratios_f = np.power(2.0, -formant_semis / 12.0)
            src_idx = np.clip(
                ratios_f[:, np.newaxis] * k[np.newaxis, :] - 1.0,
                0.0,
                float(self.num_partials - 1),
            )
            p0 = np.floor(src_idx).astype(np.int64)
            p1 = np.minimum(self.num_partials - 1, p0 + 1)
            pf = src_idx - p0
            row_idx = np.arange(n_knots, dtype=np.int64)[:, np.newaxis]
            amps = (1.0 - pf) * amps[row_idx, p0] + pf * amps[row_idx, p1]

        if np.any(np.abs(tilt) > 1e-4):
            octaves = np.log2(k)
            tilt_gain = np.power(
                10.0, (tilt[:, np.newaxis] * octaves[np.newaxis, :]) / 20.0
            )
            amps = amps * tilt_gain

        if abs(odd_even) > 1e-4:
            is_even = (np.arange(1, self.num_partials + 1) % 2) == 0
            oe_gain = np.ones(self.num_partials, dtype=np.float64)
            if odd_even < 0.0:
                oe_gain[is_even] = float(max(0.0, 1.0 + odd_even))
            else:
                oe_gain[~is_even] = float(max(0.15, 1.0 - 0.85 * odd_even))
                oe_gain[0] = 1.0
            amps = amps * oe_gain[np.newaxis, :]

        norms = np.sum(np.abs(amps), axis=1, keepdims=True)
        scale = np.where(norms > 1e-6, 1.6 / np.maximum(norms, 1e-6), 1.0)
        amps = amps * scale
        return amps, noise_lvls

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl = timeline or Timeline(bpm=120.0)
        note_list = list(notes)
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(float(duration_beats)) + float(tail_seconds)
        elif note_list:
            max_end = max_sustain_end_seconds(note_list, cc_events, tl)
            total_sec = max_end + self.release_s + max(0.1, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or not note_list:
            return AudioBuffer.silence(max(0, total_samples))

        auto = self._evaluate_param_automation(param_automation, tl, total_samples)
        out = np.zeros((2, total_samples), dtype=np.float32)
        rng = np.random.default_rng(self.seed)

        pb_by_ch: dict[int, np.ndarray] = {}
        if pitch_bends:
            for ch in {int(n.channel) for n in note_list}:
                pb_by_ch[ch] = build_pitch_bend_curve(
                    pitch_bends, tl, total_samples, channel=ch
                )

        cc1_by_ch: dict[int, np.ndarray | None] = {}
        cc74_by_ch: dict[int, np.ndarray | None] = {}
        expr_gain_by_ch: dict[int, np.ndarray | None] = {}
        sustain_by_ch: dict[int, tuple[list[float], list[float]]] = {}
        if cc_events:
            for ch in {int(n.channel) for n in note_list}:
                ch_cc = [ev for ev in cc_events if int(ev.channel) == ch]
                cc1_by_ch[ch] = (
                    build_cc_curve(ch_cc, 1, 0, tl, total_samples, channel=ch)
                    if any(int(ev.controller) == 1 for ev in ch_cc)
                    else None
                )
                cc74_by_ch[ch] = (
                    build_cc_curve(ch_cc, 74, 64, tl, total_samples, channel=ch)
                    if any(int(ev.controller) == 74 for ev in ch_cc)
                    else None
                )
                expr_gain_by_ch[ch] = self._build_expression_gain_curve(
                    ch_cc, tl, total_samples, channel=ch
                )
                s_downs: list[float] = []
                s_ups: list[float] = []
                for ev in sorted(ch_cc, key=lambda e: e.beat):
                    if int(ev.controller) == 64:
                        ev_s = tl.beats_to_seconds(ev.beat)
                        if int(ev.value) >= 64:
                            s_downs.append(ev_s)
                        else:
                            s_ups.append(ev_s)
                sustain_by_ch[ch] = (s_downs, s_ups)

        from vibewhl.instruments._voice_mod import (
            allocate_voices,
            build_glide_semitones_ms,
            evaluate_voice_mod_matrix,
        )

        allocated = allocate_voices(
            note_list, voice_mode=self.voice_mode, glide_ms=self.glide_ms
        )
        k_idx = np.arange(1, self.num_partials + 1, dtype=np.float64)

        for note, prev_pitch_alloc, _is_tie in allocated:
            start_s = tl.note_start_seconds(note)
            start_idx = tl.seconds_to_samples(start_s)
            if start_idx >= total_samples:
                continue
            ch = int(note.channel)
            cc1_curve = cc1_by_ch.get(ch)
            cc74_curve = cc74_by_ch.get(ch)
            sustain_downs_s, sustain_ups_s = sustain_by_ch.get(ch, ([], []))
            dur_s = (
                extend_for_sustain_seconds(
                    start_s + tl.note_duration_seconds(note),
                    sustain_downs_s,
                    sustain_ups_s,
                    total_sec,
                )
                - start_s
            )
            note_n = max(1, tl.seconds_to_samples(max(0.01, dur_s)))
            rel_n = max(1, round(self.release_s * SAMPLE_RATE))
            voice_n = min(total_samples - start_idx, note_n + rel_n)
            if voice_n <= 0:
                continue

            f0 = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            expr_pb, expr_timbre, expr_pres, mod_x_off, mod_y_off = (
                build_note_expression_curves(
                    note,
                    prev_pitch=prev_pitch_alloc,
                    start_idx=start_idx,
                    voice_len=voice_n,
                    tl=tl,
                )
            )
            if (
                expr_pb is None
                and prev_pitch_alloc is not None
                and self.glide_ms > 1e-3
            ):
                expr_pb = build_glide_semitones_ms(
                    prev_pitch_alloc, float(note.pitch), self.glide_ms, voice_n
                )

            mods = (
                evaluate_voice_mod_matrix(
                    self.mod_routes,
                    num_samples=voice_n,
                    note_n=note_n,
                    velocity=vel,
                    pitch_midi=int(note.pitch),
                    lfo1_rate=self.lfo1_rate,
                    lfo1_waveform=self.lfo1_waveform,
                    lfo2_rate=self.lfo2_rate,
                    lfo2_waveform=self.lfo2_waveform,
                    aux_attack_s=self.filter_attack_s,
                    aux_decay_s=self.filter_decay_s,
                    aux_sustain=self.filter_sustain,
                    aux_release_s=self.filter_release_s,
                    pressure_curve=expr_pres,
                    timbre_curve=expr_timbre,
                    cc1_curve=cc1_curve[start_idx : start_idx + voice_n]
                    if cc1_curve is not None
                    else None,
                    cc74_curve=cc74_curve[start_idx : start_idx + voice_n]
                    if cc74_curve is not None
                    else None,
                    seed=self.seed,
                )
                if self.mod_routes
                else {}
            )

            # Sample automation curves at voice midpoint (and block-rate where evolving)
            mid_idx = min(total_samples - 1, start_idx + voice_n // 2)
            harm_g = (
                float(auto["harmonic_gain"][mid_idx])
                if "harmonic_gain" in auto
                else self.harmonic_gain
            )
            noise_g = (
                float(auto["noise_gain"][mid_idx])
                if "noise_gain" in auto
                else self.noise_gain
            )
            tilt = (
                float(auto["spectral_tilt"][mid_idx])
                if "spectral_tilt" in auto
                else self.spectral_tilt
            )
            odd_even = (
                float(auto["odd_even_balance"][mid_idx])
                if "odd_even_balance" in auto
                else self.odd_even_balance
            )
            inharm = (
                float(auto["inharmonicity"][mid_idx])
                if "inharmonicity" in auto
                else self.inharmonicity
            )
            formant = (
                float(auto["formant_shift"][mid_idx])
                if "formant_shift" in auto
                else self.formant_shift
            )
            freeze_v = (
                float(auto["freeze"][mid_idx]) if "freeze" in auto else self.freeze
            )
            scan_v = (
                float(auto["time_scan"][mid_idx])
                if "time_scan" in auto
                else self.time_scan
            )

            pos_mod = mods.get("position", mods.get("time_scan"))
            tilt_mod = mods.get("tilt", mods.get("spectral_tilt"))
            formant_mod = mods.get("formant", mods.get("formant_shift"))
            needs_block_evolution = (
                (self._frames.shape[0] > 1 and freeze_v < 0.5)
                or ("time_scan" in auto)
                or (pos_mod is not None)
                or (tilt_mod is not None)
                or (formant_mod is not None)
            )

            raw_ratios = k_idx * np.sqrt(1.0 + (inharm * 0.08) * (k_idx**2))
            ratios = raw_ratios / raw_ratios[0]
            nyquist = SAMPLE_RATE * 0.45
            voice_l = np.zeros(voice_n, dtype=np.float64)
            voice_r = np.zeros(voice_n, dtype=np.float64)
            noise_lvl = float(self._noise_env[0]) if self._noise_env.size else 0.0
            noise_curve: np.ndarray | None = None

            has_pitch_mod = (
                (ch in pb_by_ch)
                or (expr_pb is not None)
                or (cc1_curve is not None)
                or ("pitch" in mods)
            )

            if harm_g > 1e-6:
                if needs_block_evolution:
                    # Vectorized block-rate spectral evolution (128-sample blocks)
                    if has_pitch_mod:
                        pb_semi = np.zeros(voice_n, dtype=np.float64)
                        if ch in pb_by_ch:
                            pb_semi += pb_by_ch[ch][start_idx : start_idx + voice_n]
                        if expr_pb is not None:
                            pb_semi += expr_pb[:voice_n]
                        if "pitch" in mods:
                            pb_semi += mods["pitch"].astype(np.float64) * 12.0
                        if cc1_curve is not None:
                            vib_depth = (
                                cc1_curve[start_idx : start_idx + voice_n].astype(
                                    np.float64
                                )
                                * 0.35
                            )
                            t_vec = np.arange(voice_n, dtype=np.float64) / float(
                                SAMPLE_RATE
                            )
                            pb_semi += vib_depth * np.sin(2.0 * np.pi * 5.2 * t_vec)
                        f_curve = f0 * np.power(2.0, pb_semi / 12.0)
                        phase_base = np.cumsum(
                            2.0 * np.pi * f_curve / float(SAMPLE_RATE)
                        )
                    else:
                        dphi_base = 2.0 * np.pi * f0 / float(SAMPLE_RATE)
                        phase_base = (
                            np.arange(1, voice_n + 1, dtype=np.float64) * dphi_base
                        )

                    valid_mask = (f0 * ratios) < nyquist
                    valid_ratios = np.ascontiguousarray(
                        ratios[valid_mask], dtype=np.float64
                    )
                    n_valid = int(valid_ratios.size)
                    if n_valid > 0:
                        act_signs = np.where(
                            (np.arange(n_valid) & 1) == 0, 1.0, -1.0
                        ).astype(np.float64)
                        n_blocks = (
                            voice_n + _SPECTRAL_BLOCK_SIZE - 1
                        ) // _SPECTRAL_BLOCK_SIZE
                        knot_pos = np.minimum(
                            np.arange(n_blocks + 1, dtype=np.int64)
                            * _SPECTRAL_BLOCK_SIZE,
                            voice_n - 1,
                        )
                        if "time_scan" in auto:
                            k_scan = auto["time_scan"][start_idx + knot_pos].astype(
                                np.float64
                            )
                        elif freeze_v < 0.5:
                            k_scan = np.clip(
                                self.time_scan
                                + self.scan_speed
                                * (knot_pos.astype(np.float64) / float(SAMPLE_RATE)),
                                0.0,
                                1.0,
                            )
                        else:
                            k_scan = np.full(n_blocks + 1, scan_v, dtype=np.float64)
                        if pos_mod is not None:
                            k_scan = np.clip(
                                k_scan + pos_mod[knot_pos].astype(np.float64), 0.0, 1.0
                            )
                        k_tilt = np.full(n_blocks + 1, tilt, dtype=np.float64)
                        if tilt_mod is not None:
                            k_tilt = (
                                k_tilt + tilt_mod[knot_pos].astype(np.float64) * 6.0
                            )
                        k_formant = np.full(n_blocks + 1, formant, dtype=np.float64)
                        if formant_mod is not None:
                            k_formant = (
                                k_formant
                                + formant_mod[knot_pos].astype(np.float64) * 6.0
                            )

                        full_knots, noise_knots = self._sample_frame_amps_batch(
                            k_scan, k_tilt, odd_even, k_formant
                        )
                        amp_knots = np.ascontiguousarray(
                            full_knots[:, valid_mask], dtype=np.float64
                        )
                        # Linearly ramp noise envelope across block edges
                        knot_x = np.minimum(
                            np.arange(n_blocks + 1, dtype=np.float64)
                            * float(_SPECTRAL_BLOCK_SIZE),
                            float(voice_n),
                        )
                        noise_curve = np.interp(
                            np.arange(voice_n, dtype=np.float64),
                            knot_x,
                            noise_knots,
                        )
                        noise_lvl = (
                            float(np.max(noise_knots)) if noise_knots.size else 0.0
                        )

                        if not has_pitch_mod:
                            const_blk_kernel = _get_jit_kernel(
                                _additive_bank_blocks_const_kernel
                            )
                            if hasattr(const_blk_kernel, "signatures"):
                                const_blk_kernel(
                                    voice_l,
                                    voice_r,
                                    amp_knots,
                                    valid_ratios,
                                    act_signs,
                                    dphi_base,
                                    _SPECTRAL_BLOCK_SIZE,
                                    voice_n,
                                )
                            else:
                                _additive_bank_blocks_numpy_fallback(
                                    voice_l,
                                    voice_r,
                                    phase_base,
                                    amp_knots,
                                    valid_ratios,
                                    act_signs,
                                    _SPECTRAL_BLOCK_SIZE,
                                )
                        else:
                            mod_blk_kernel = _get_jit_kernel(
                                _additive_bank_blocks_mod_kernel
                            )
                            if hasattr(mod_blk_kernel, "signatures"):
                                mod_blk_kernel(
                                    voice_l,
                                    voice_r,
                                    phase_base,
                                    amp_knots,
                                    valid_ratios,
                                    act_signs,
                                    _SPECTRAL_BLOCK_SIZE,
                                )
                            else:
                                _additive_bank_blocks_numpy_fallback(
                                    voice_l,
                                    voice_r,
                                    phase_base,
                                    amp_knots,
                                    valid_ratios,
                                    act_signs,
                                    _SPECTRAL_BLOCK_SIZE,
                                )
                    voice_l *= harm_g
                    voice_r *= harm_g
                else:
                    amps, noise_lvl = self._sample_frame_amps(
                        scan_v, tilt, odd_even, formant
                    )
                    n_p = self.num_partials
                    p_ratios = ratios[:n_p]
                    p_amps = amps[:n_p]
                    act_mask = (p_amps >= 1e-4) & ((f0 * p_ratios) < nyquist)
                    if np.any(act_mask):
                        act_idx = np.flatnonzero(act_mask)
                        act_amps = np.ascontiguousarray(
                            p_amps[act_idx], dtype=np.float64
                        )
                        act_ratios = np.ascontiguousarray(
                            p_ratios[act_idx], dtype=np.float64
                        )
                        act_signs = np.where((act_idx & 1) == 0, 1.0, -1.0).astype(
                            np.float64
                        )
                        if not has_pitch_mod:
                            dphi_base = 2.0 * np.pi * f0 / float(SAMPLE_RATE)
                            const_kernel = _get_jit_kernel(_additive_bank_const_kernel)
                            if hasattr(const_kernel, "signatures"):
                                const_kernel(
                                    voice_l,
                                    voice_r,
                                    act_amps,
                                    act_ratios,
                                    act_signs,
                                    dphi_base,
                                    voice_n,
                                )
                            else:
                                phase_base = (
                                    np.arange(1, voice_n + 1, dtype=np.float64)
                                    * dphi_base
                                )
                                _additive_bank_numpy_fallback(
                                    voice_l,
                                    voice_r,
                                    phase_base,
                                    act_amps,
                                    act_ratios,
                                    act_signs,
                                )
                        else:
                            pb_semi = np.zeros(voice_n, dtype=np.float64)
                            if ch in pb_by_ch:
                                pb_semi += pb_by_ch[ch][start_idx : start_idx + voice_n]
                            if expr_pb is not None:
                                pb_semi += expr_pb[:voice_n]
                            if "pitch" in mods:
                                pb_semi += mods["pitch"].astype(np.float64) * 12.0
                            if cc1_curve is not None:
                                vib_depth = (
                                    cc1_curve[start_idx : start_idx + voice_n].astype(
                                        np.float64
                                    )
                                    * 0.35
                                )
                                t_vec = np.arange(voice_n, dtype=np.float64) / float(
                                    SAMPLE_RATE
                                )
                                pb_semi += vib_depth * np.sin(2.0 * np.pi * 5.2 * t_vec)

                            f_curve = f0 * np.power(2.0, pb_semi / 12.0)
                            phase_base = np.cumsum(
                                2.0 * np.pi * f_curve / float(SAMPLE_RATE)
                            )
                            mod_kernel = _get_jit_kernel(_additive_bank_mod_kernel)
                            if hasattr(mod_kernel, "signatures"):
                                mod_kernel(
                                    voice_l,
                                    voice_r,
                                    phase_base,
                                    act_amps,
                                    act_ratios,
                                    act_signs,
                                )
                            else:
                                _additive_bank_numpy_fallback(
                                    voice_l,
                                    voice_r,
                                    phase_base,
                                    act_amps,
                                    act_ratios,
                                    act_signs,
                                )
                        voice_l *= harm_g
                        voice_r *= harm_g

            # Residual noise component
            if noise_g > 1e-6 and noise_lvl > 1e-5:
                if noise_curve is not None:
                    n_scale = noise_curve * (noise_g * 0.35)
                    n_l = rng.standard_normal(voice_n) * n_scale
                    n_r = rng.standard_normal(voice_n) * n_scale
                else:
                    n_l = rng.standard_normal(voice_n) * (noise_g * noise_lvl * 0.35)
                    n_r = rng.standard_normal(voice_n) * (noise_g * noise_lvl * 0.35)
                voice_l += n_l
                voice_r += n_r

            env = _adsr_envelope(
                note_n,
                voice_n,
                attack_s=self.attack_s,
                decay_s=self.decay_s,
                sustain=self.sustain,
                release_s=self.release_s,
            )
            scale = env.astype(np.float64) * (vel * 0.35)
            seg = np.stack(
                [
                    (voice_l * scale).astype(np.float32),
                    (voice_r * scale).astype(np.float32),
                ],
                axis=0,
            )

            # Post resonant multimode filter with static-filter SOS fast path
            res_val = (
                float(auto["resonance"][mid_idx])
                if "resonance" in auto
                else self.resonance
            )
            rbj_mode = _SPECTRAL_FILTER_MODES[self.filter_mode]
            is_static_filter = (
                "cutoff_hz" not in auto
                and abs(self.filter_env_amount) <= 1e-4
                and "cutoff" not in mods
                and cc74_curve is None
            )
            if is_static_filter:
                cut_val = float(np.clip(self.cutoff_hz, 40.0, SAMPLE_RATE * 0.45))
                if rbj_mode != 0 or cut_val < SAMPLE_RATE * 0.42 or res_val > 0.8:
                    cb0, cb1, cb2, ca1, ca2 = _rbj_section_coeffs(
                        np.array([cut_val], dtype=np.float64),
                        rbj_mode,
                        float(np.clip(res_val, 0.5, 10.0)),
                    )
                    sos = np.array(
                        [[cb0[0], cb1[0], cb2[0], 1.0, ca1[0], ca2[0]]],
                        dtype=np.float64,
                    )
                    from vibewhl.core.dsp import safe_sosfilt

                    seg = safe_sosfilt(
                        sos, seg.astype(np.float64, copy=False), axis=1
                    ).astype(np.float32)
            else:
                cut_curve = (
                    auto["cutoff_hz"][start_idx : start_idx + voice_n].astype(
                        np.float64
                    )
                    if "cutoff_hz" in auto
                    else np.full(voice_n, self.cutoff_hz, dtype=np.float64)
                )
                if abs(self.filter_env_amount) > 1e-4:
                    f_env = _adsr_envelope(
                        note_n,
                        voice_n,
                        attack_s=self.filter_attack_s,
                        decay_s=self.filter_decay_s,
                        sustain=self.filter_sustain,
                        release_s=self.filter_release_s,
                    ).astype(np.float64)
                    cut_curve = cut_curve * np.power(
                        2.0, self.filter_env_amount * 4.0 * f_env
                    )
                if "cutoff" in mods:
                    cut_curve = cut_curve * np.power(
                        2.0, mods["cutoff"].astype(np.float64) * 3.0
                    )
                if cc74_curve is not None:
                    cc_mult = np.power(
                        2.0, (cc74_curve[start_idx : start_idx + voice_n] - 0.5) * 4.0
                    )
                    cut_curve = cut_curve * cc_mult
                cut_curve = np.clip(cut_curve, 40.0, SAMPLE_RATE * 0.45)
                if (
                    rbj_mode != 0
                    or float(np.min(cut_curve)) < SAMPLE_RATE * 0.42
                    or res_val > 0.8
                ):
                    cb0, cb1, cb2, ca1, ca2 = _rbj_section_coeffs(
                        cut_curve, rbj_mode, float(np.clip(res_val, 0.5, 10.0))
                    )
                    coeffs = (
                        cb0[None, :],
                        cb1[None, :],
                        cb2[None, :],
                        ca1[None, :],
                        ca2[None, :],
                    )
                    seg = _timevarying_biquad_run(seg, coeffs).astype(np.float32)

            amp_mod = mods.get("amp", mods.get("level"))
            if amp_mod is not None:
                seg *= np.clip(1.0 + amp_mod, 0.0, 2.5)[np.newaxis, :]

            seg = apply_note_expression_post(
                seg,
                timbre_curve=expr_timbre,
                pressure_curve=expr_pres,
                mod_x_offset=mod_x_off,
                mod_y_offset=mod_y_off,
                resample_pitch=False,
            )
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                seg[0] *= float(np.cos(angle) * np.sqrt(2.0))
                seg[1] *= float(np.sin(angle) * np.sqrt(2.0))

            expr_gain = expr_gain_by_ch.get(ch)
            if expr_gain is not None:
                seg *= expr_gain[start_idx : start_idx + voice_n][np.newaxis, :]

            out[:, start_idx : start_idx + voice_n] += seg

        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)

        # Soft-knee 0.8-threshold tanh bus ceiling prevents polyphonic chord clipping.
        mag = np.abs(out)
        over = mag > 0.8
        if np.any(over):
            out = out.copy()
            out[over] = np.sign(out[over]) * (
                0.8 + 0.2 * np.tanh((mag[over] - 0.8) / 0.2)
            )
        return AudioBuffer(out.astype(np.float32))

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        from vibewhl.core.presets import Preset

        params: dict[str, Any] = {
            "num_partials": self.num_partials,
            "harmonic_gain": self.harmonic_gain,
            "noise_gain": self.noise_gain,
            "spectral_tilt": self.spectral_tilt,
            "odd_even_balance": self.odd_even_balance,
            "inharmonicity": self.inharmonicity,
            "formant_shift": self.formant_shift,
            "time_scan": self.time_scan,
            "freeze": self.freeze,
            "cutoff_hz": self.cutoff_hz,
            "resonance": self.resonance,
            "attack_s": self.attack_s,
            "decay_s": self.decay_s,
            "sustain": self.sustain,
            "release_s": self.release_s,
            "filter_mode": self.filter_mode,
            "filter_env_amount": self.filter_env_amount,
            "filter_attack_s": self.filter_attack_s,
            "filter_decay_s": self.filter_decay_s,
            "filter_sustain": self.filter_sustain,
            "filter_release_s": self.filter_release_s,
            "lfo1_rate": self.lfo1_rate,
            "lfo1_waveform": self.lfo1_waveform,
            "lfo2_rate": self.lfo2_rate,
            "lfo2_waveform": self.lfo2_waveform,
            "scan_speed": self.scan_speed,
            "voice_mode": self.voice_mode,
            "glide_ms": self.glide_ms,
            "seed": self.seed,
        }
        if self.mod_routes:
            from vibewhl.instruments._voice_mod import serialize_mod_routes

            params["mod_routes"] = serialize_mod_routes(self.mod_routes)
        if self._source_ref is not None:
            params["source"] = self._source_ref
        return Preset(
            name=name or self.preset_name or "spectral_synth",
            kind="spectral_synth",
            tags=list(tags or []),
            instrument=self.preset_name or "spectral_synth",
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> SpectralSynth:
        from vibewhl.instruments._preset_validation import (
            _validate_preset_paths,
            _validate_preset_source,
        )

        if preset.kind not in ("spectral_synth", "spectral"):
            raise ParameterValidationError(
                f"SpectralSynth.from_preset() requires kind='spectral_synth', got '{preset.kind}'"
            )
        _validate_preset_paths(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        p = dict(preset.params)
        raw_src = p.pop("source", None)
        src: Any = None
        allow_fs = True
        if raw_src is not None:
            validated, is_bundled = _validate_preset_source(
                str(raw_src),
                kind=preset.kind,
                preset_name=preset.name,
                field_name="params.source",
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
            )
            src = validated
            allow_fs = not is_bundled
        elif preset.instrument and preset.instrument in SPECTRAL_PRESETS:
            src = preset.instrument
        return cls(
            source=src,
            num_partials=int(p.get("num_partials", 32)),
            harmonic_gain=float(p.get("harmonic_gain", 1.0)),
            noise_gain=float(p.get("noise_gain", 0.12)),
            spectral_tilt=float(p.get("spectral_tilt", 0.0)),
            odd_even_balance=float(p.get("odd_even_balance", 0.0)),
            inharmonicity=float(p.get("inharmonicity", 0.0)),
            formant_shift=float(p.get("formant_shift", 0.0)),
            time_scan=float(p.get("time_scan", 0.0)),
            freeze=float(p.get("freeze", 0.0)),
            cutoff_hz=float(p.get("cutoff_hz", 14000.0)),
            resonance=float(p.get("resonance", 0.707)),
            attack_s=float(p.get("attack_s", 0.02)),
            decay_s=float(p.get("decay_s", 0.35)),
            sustain=float(p.get("sustain", 0.78)),
            release_s=float(p.get("release_s", 0.35)),
            filter_mode=str(p.get("filter_mode", "lowpass")),
            filter_env_amount=float(p.get("filter_env_amount", 0.0)),
            filter_attack_s=float(p.get("filter_attack_s", 0.01)),
            filter_decay_s=float(p.get("filter_decay_s", 0.25)),
            filter_sustain=float(p.get("filter_sustain", 0.3)),
            filter_release_s=float(p.get("filter_release_s", 0.25)),
            lfo1_rate=float(p.get("lfo1_rate", 4.0)),
            lfo1_waveform=str(p.get("lfo1_waveform", "sine")),
            lfo2_rate=float(p.get("lfo2_rate", 0.8)),
            lfo2_waveform=str(p.get("lfo2_waveform", "triangle")),
            mod_routes=p.get("mod_routes"),
            scan_speed=float(p.get("scan_speed", 0.35)),
            voice_mode=str(p.get("voice_mode", "poly")),
            glide_ms=float(p.get("glide_ms", 0.0)),
            seed=int(p.get("seed", 0)),
            _allow_filesystem=allow_fs,
        )

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external filesystem audio source when this synth is file-backed."""
        src = getattr(self, "_source_ref", None)
        if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
            resolved = resolve_asset_path(
                src,
                asset_type="audio",
                source_surface="SpectralSynth",
                must_exist=False,
            )
            yield AssetReference(
                original_path=str(src),
                asset_type="audio",
                source_surface="SpectralSynth",
                resolved_path=resolved,
            )
