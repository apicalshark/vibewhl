"""Built-in stereo-coherent DSP stem separation and transient drum analysis.

Implements 2-stem (``vocals`` / ``accompaniment``) and 4-stem
(``drums`` / ``bass`` / ``vocals`` / ``other``) separation using stereo-coherent
STFT harmonic-percussive source separation (HPSS) and Mid/Side soft Wiener
masking, plus a pluggable backend protocol and pure-DSP transient drum analysis.
Adheres to ADR 0005 (no eager ``librosa`` or ``numba`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    MissingDependencyError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)

StemMode = Literal["2stem", "4stem", "6stem"]

STEM_MODES: dict[str, tuple[str, ...]] = {
    "2stem": ("vocals", "accompaniment"),
    "4stem": ("drums", "bass", "vocals", "other"),
    "6stem": ("drums", "bass", "vocals", "guitar", "piano", "other"),
}
DrumClass = Literal["kick", "snare", "hat", "perc"]

DRUM_CLASS_MIDI_NOTES: dict[DrumClass, int] = {
    "kick": 36,
    "snare": 38,
    "hat": 42,
    "perc": 39,
}


@dataclass(frozen=True)
class StemSeparationResult:
    """Container for separated audio stems."""

    stems: dict[str, AudioBuffer]
    mode: StemMode
    backend: str
    sample_rate: int

    @property
    def vocals(self) -> AudioBuffer | None:
        return self.stems.get("vocals")

    @property
    def accompaniment(self) -> AudioBuffer | None:
        return self.stems.get("accompaniment")

    @property
    def drums(self) -> AudioBuffer | None:
        return self.stems.get("drums")

    @property
    def bass(self) -> AudioBuffer | None:
        return self.stems.get("bass")

    @property
    def other(self) -> AudioBuffer | None:
        return self.stems.get("other")

    @property
    def guitar(self) -> AudioBuffer | None:
        return self.stems.get("guitar")

    @property
    def piano(self) -> AudioBuffer | None:
        return self.stems.get("piano")


@runtime_checkable
class StemSeparationBackend(Protocol):
    """Pluggable backend protocol for audio stem separation."""

    name: str

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "4stem",
        **kwargs: Any,
    ) -> StemSeparationResult: ...


def _ensure_stereo(data: np.ndarray) -> np.ndarray:
    """Return a channels-first (2, N) float32 stereo array."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] == 2:
        return arr
    if arr.shape[0] == 1:
        return np.repeat(arr, 2, axis=0)
    if arr.shape[1] == 2:
        return arr.T.copy()
    if arr.shape[1] == 1:
        return np.repeat(arr.T, 2, axis=0)
    return arr[:2, :]


def _soft_mask(target: np.ndarray, total: np.ndarray, power: float = 2.0) -> np.ndarray:
    eps = 1e-10
    t_p = np.power(np.maximum(target, 0.0), power)
    tot_p = np.power(np.maximum(total, 0.0), power) + eps
    return np.clip(t_p / tot_p, 0.0, 1.0)


def _dsp_separate_stems(
    buf: AudioBuffer,
    *,
    mode: StemMode = "4stem",
    n_fft: int = 2048,
    hop_length: int = 512,
    hpss_kernel: int = 17,
    margin: float = 1.5,
) -> StemSeparationResult:
    """Stereo-coherent STFT HPSS + Mid/Side Wiener masking stem separator.

    Guaranteed exact energy-preserving sum: ``sum(stems.values()) ≈ buf``.
    """
    if mode not in ("2stem", "4stem", "6stem"):
        raise ParameterValidationError(
            f"mode must be '2stem', '4stem', or '6stem', got {mode!r}"
        )

    sr = int(buf.sample_rate)
    stereo = _ensure_stereo(buf.data)
    n_samples = stereo.shape[1]
    if n_samples == 0:
        if mode == "2stem":
            keys: tuple[str, ...] = ("vocals", "accompaniment")
        elif mode == "6stem":
            keys = ("drums", "bass", "vocals", "guitar", "piano", "other")
        else:
            keys = ("drums", "bass", "vocals", "other")
        return StemSeparationResult(
            stems={
                k: AudioBuffer(np.zeros((2, 0), dtype=np.float32), sr) for k in keys
            },
            mode=mode,
            backend="dsp",
            sample_rate=sr,
        )

    nperseg = min(int(n_fft), max(64, n_samples))
    noverlap = max(0, nperseg - min(int(hop_length), max(1, nperseg // 2)))

    f32_zero = np.float32(0.0)
    f32_half = np.float32(0.5)
    f32_one = np.float32(1.0)
    f32_eps = np.float32(1e-10)

    freqs_64, _, Z = stft(stereo, fs=sr, nperseg=nperseg, noverlap=noverlap, axis=-1)
    Z = Z.astype(np.complex64, copy=False)
    freqs = freqs_64.astype(np.float32, copy=False)

    Z_mid = f32_half * (Z[0] + Z[1])
    Z_side = f32_half * (Z[0] - Z[1])

    mag_total = f32_half * (np.abs(Z[0]) + np.abs(Z[1])) + f32_eps
    mag_mid = np.abs(Z_mid)
    mag_side = np.abs(Z_side)

    # Harmonic-Percussive separation on shared stereo magnitude (keeps L/R phase coherent)
    k = max(3, int(hpss_kernel) | 1)
    harm_mag = median_filter(mag_total, size=(1, k))
    perc_mag = median_filter(mag_total, size=(k, 1))
    m_pow = np.float32(max(1.0, float(margin)))
    h_pow = np.power(harm_mag, m_pow)
    p_pow = np.power(perc_mag, m_pow)
    hp_sum = h_pow + p_pow + f32_eps
    mask_harm = h_pow / hp_sum
    mask_perc = p_pow / hp_sum

    # Center-coherence mask in float32 (vocals & bass are typically centered in Mid)
    tot_ms = mag_mid + mag_side
    center_ratio = np.clip(
        (mag_mid * mag_mid) / (tot_ms * tot_ms + f32_eps),
        f32_zero,
        f32_one,
    )

    # Smooth frequency weights in float32
    f = freqs[:, None]
    vocal_band = np.clip(
        (f - np.float32(160.0)) / np.float32(140.0), f32_zero, f32_one
    ) * np.clip((np.float32(7500.0) - f) / np.float32(2000.0), f32_zero, f32_one)
    bass_band = np.clip((np.float32(260.0) - f) / np.float32(120.0), f32_zero, f32_one)

    def _reconstruct(mask: np.ndarray) -> AudioBuffer:
        _, x = istft(
            Z * mask[None, :, :],
            fs=sr,
            nperseg=nperseg,
            noverlap=noverlap,
            freq_axis=-2,
            time_axis=-1,
        )
        out = np.zeros((2, n_samples), dtype=np.float32)
        ln = min(n_samples, x.shape[1])
        out[:, :ln] = x[:, :ln]
        return AudioBuffer(out, sr)

    # Tightened center-coherence (squared) suppresses stereo accompaniment bleed in vocals
    vocal_center = center_ratio * center_ratio

    if mode == "2stem":
        mask_voc = np.clip(mask_harm * vocal_center * vocal_band, f32_zero, f32_one)
        vocals_buf = _reconstruct(mask_voc)
        acc_data = (stereo - vocals_buf.data).astype(np.float32, copy=False)
        return StemSeparationResult(
            stems={
                "vocals": vocals_buf,
                "accompaniment": AudioBuffer(acc_data, sr),
            },
            mode="2stem",
            backend="dsp",
            sample_rate=sr,
        )

    w_drums = mask_perc
    w_bass = mask_harm * bass_band * (f32_half + f32_half * center_ratio)
    w_vocals = mask_harm * (f32_one - bass_band) * vocal_band * vocal_center

    if mode == "6stem":
        # Spectral-spatial partition of non-vocal harmonic accompaniment into guitar / piano / other
        rem_harm = np.maximum(
            f32_zero, mask_harm * (f32_one - bass_band) * (f32_one - vocal_center)
        )
        guitar_band = np.clip(
            (f - np.float32(220.0)) / np.float32(180.0), f32_zero, f32_one
        ) * np.clip((np.float32(4800.0) - f) / np.float32(1200.0), f32_zero, f32_one)
        piano_band = np.clip(
            (f - np.float32(120.0)) / np.float32(140.0), f32_zero, f32_one
        ) * np.clip((np.float32(3600.0) - f) / np.float32(1200.0), f32_zero, f32_one)
        side_ratio = np.clip(f32_one - center_ratio, f32_zero, f32_one)
        w_guitar = rem_harm * guitar_band * side_ratio
        w_piano = rem_harm * piano_band * (f32_one - side_ratio)
        w_other = np.maximum(
            f32_zero, f32_one - w_drums - w_bass - w_vocals - w_guitar - w_piano
        )
        inv_w_sum = f32_one / (
            w_drums + w_bass + w_vocals + w_guitar + w_piano + w_other + f32_eps
        )

        drums_buf = _reconstruct(w_drums * inv_w_sum)
        bass_buf = _reconstruct(w_bass * inv_w_sum)
        vocals_buf = _reconstruct(w_vocals * inv_w_sum)
        guitar_buf = _reconstruct(w_guitar * inv_w_sum)
        piano_buf = _reconstruct(w_piano * inv_w_sum)
        other_data = (
            stereo
            - drums_buf.data
            - bass_buf.data
            - vocals_buf.data
            - guitar_buf.data
            - piano_buf.data
        ).astype(np.float32, copy=False)
        return StemSeparationResult(
            stems={
                "drums": drums_buf,
                "bass": bass_buf,
                "vocals": vocals_buf,
                "guitar": guitar_buf,
                "piano": piano_buf,
                "other": AudioBuffer(other_data, sr),
            },
            mode="6stem",
            backend="dsp",
            sample_rate=sr,
        )

    # 4-stem: normalize weights so masks sum strictly to 1.0 at every TF bin,
    # then derive "other" via exact time-domain subtraction (25% fewer ISTFTs).
    w_other = np.maximum(f32_zero, f32_one - w_drums - w_bass - w_vocals)
    inv_w_sum = f32_one / (w_drums + w_bass + w_vocals + w_other + f32_eps)

    drums_buf = _reconstruct(w_drums * inv_w_sum)
    bass_buf = _reconstruct(w_bass * inv_w_sum)
    vocals_buf = _reconstruct(w_vocals * inv_w_sum)
    other_data = (stereo - drums_buf.data - bass_buf.data - vocals_buf.data).astype(
        np.float32, copy=False
    )

    return StemSeparationResult(
        stems={
            "drums": drums_buf,
            "bass": bass_buf,
            "vocals": vocals_buf,
            "other": AudioBuffer(other_data, sr),
        },
        mode="4stem",
        backend="dsp",
        sample_rate=sr,
    )


class _BuiltinDSPStemBackend:
    name = "dsp"

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "4stem",
        **kwargs: Any,
    ) -> StemSeparationResult:
        return _dsp_separate_stems(buf, mode=mode, **kwargs)


class _LibrosaHPSSStemBackend:
    """Optional librosa-backed HPSS backend (lazy import per ADR 0005)."""

    name = "librosa"

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "4stem",
        n_fft: int = 2048,
        hop_length: int = 512,
        margin: float = 2.0,
        **kwargs: Any,
    ) -> StemSeparationResult:
        if mode not in ("2stem", "4stem", "6stem"):
            raise ParameterValidationError(
                f"mode must be '2stem', '4stem', or '6stem', got {mode!r}"
            )
        import librosa

        sr = int(buf.sample_rate)
        stereo = _ensure_stereo(buf.data)
        n_samples = stereo.shape[1]
        if n_samples == 0:
            res = _dsp_separate_stems(buf, mode=mode)
            return StemSeparationResult(
                stems=res.stems, mode=mode, backend="librosa", sample_rate=sr
            )

        nperseg = min(int(n_fft), max(64, n_samples))
        hop = min(int(hop_length), max(1, nperseg // 2))
        s_l = librosa.stft(stereo[0], n_fft=nperseg, hop_length=hop)
        s_r = librosa.stft(stereo[1], n_fft=nperseg, hop_length=hop)
        mag = 0.5 * (np.abs(s_l) + np.abs(s_r))
        h_mask, p_mask = librosa.decompose.hpss(
            mag, margin=max(1.0, float(margin)), mask=True
        )
        h_mask = h_mask.astype(np.float32, copy=False)
        p_mask = p_mask.astype(np.float32, copy=False)

        def _inv(mask: np.ndarray) -> AudioBuffer:
            xl = librosa.istft(s_l * mask, hop_length=hop, length=n_samples)
            xr = librosa.istft(s_r * mask, hop_length=hop, length=n_samples)
            return AudioBuffer(np.stack([xl, xr], axis=0).astype(np.float32), sr)

        freqs = librosa.fft_frequencies(sr=sr, n_fft=nperseg).astype(np.float32)[
            :, None
        ]
        z_mid = 0.5 * (s_l + s_r)
        z_side = 0.5 * (s_l - s_r)
        center = np.clip(
            (np.abs(z_mid) ** 2) / ((np.abs(z_mid) + np.abs(z_side)) ** 2 + 1e-10),
            0.0,
            1.0,
        ).astype(np.float32)
        vocal_band = np.clip((freqs - 160.0) / 140.0, 0.0, 1.0) * np.clip(
            (7500.0 - freqs) / 2000.0, 0.0, 1.0
        )
        bass_band = np.clip((260.0 - freqs) / 120.0, 0.0, 1.0)
        voc_center = center * center

        if mode == "2stem":
            vocals_buf = _inv(np.clip(h_mask * voc_center * vocal_band, 0.0, 1.0))
            acc_data = (stereo - vocals_buf.data).astype(np.float32, copy=False)
            return StemSeparationResult(
                stems={
                    "vocals": vocals_buf,
                    "accompaniment": AudioBuffer(acc_data, sr),
                },
                mode="2stem",
                backend="librosa",
                sample_rate=sr,
            )

        w_drums = p_mask
        w_bass = h_mask * bass_band * (0.5 + 0.5 * center)
        w_vocals = h_mask * (1.0 - bass_band) * vocal_band * voc_center
        if mode == "6stem":
            rem_h = np.maximum(0.0, h_mask * (1.0 - bass_band) * (1.0 - voc_center))
            w_guitar = rem_h * (1.0 - center)
            w_piano = rem_h * center
            w_other = np.maximum(
                0.0, 1.0 - w_drums - w_bass - w_vocals - w_guitar - w_piano
            )
            inv_s = 1.0 / (
                w_drums + w_bass + w_vocals + w_guitar + w_piano + w_other + 1e-10
            )
            drums_b = _inv(w_drums * inv_s)
            bass_b = _inv(w_bass * inv_s)
            vocals_b = _inv(w_vocals * inv_s)
            guitar_b = _inv(w_guitar * inv_s)
            piano_b = _inv(w_piano * inv_s)
            other_d = (
                stereo
                - drums_b.data
                - bass_b.data
                - vocals_b.data
                - guitar_b.data
                - piano_b.data
            ).astype(np.float32, copy=False)
            return StemSeparationResult(
                stems={
                    "drums": drums_b,
                    "bass": bass_b,
                    "vocals": vocals_b,
                    "guitar": guitar_b,
                    "piano": piano_b,
                    "other": AudioBuffer(other_d, sr),
                },
                mode="6stem",
                backend="librosa",
                sample_rate=sr,
            )

        w_other = np.maximum(0.0, 1.0 - w_drums - w_bass - w_vocals)
        inv_s = 1.0 / (w_drums + w_bass + w_vocals + w_other + 1e-10)
        drums_b = _inv(w_drums * inv_s)
        bass_b = _inv(w_bass * inv_s)
        vocals_b = _inv(w_vocals * inv_s)
        other_d = (stereo - drums_b.data - bass_b.data - vocals_b.data).astype(
            np.float32, copy=False
        )
        return StemSeparationResult(
            stems={
                "drums": drums_b,
                "bass": bass_b,
                "vocals": vocals_b,
                "other": AudioBuffer(other_d, sr),
            },
            mode="4stem",
            backend="librosa",
            sample_rate=sr,
        )


class _NeuralSixStemBackend:
    """Optional on-demand neural 6-stem backend (requires optional ``demucs`` + ``torch``)."""

    name = "neural"

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "6stem",
        model: str = "htdemucs_6s",
        device: str = "cpu",
        **kwargs: Any,
    ) -> StemSeparationResult:
        try:
            import torch  # type: ignore[import-not-found]
            from demucs.apply import apply_model  # type: ignore[import-not-found]
            from demucs.pretrained import get_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingDependencyError(
                "Neural 6-stem separation requires optional 'demucs' and 'torch' packages. "
                "Install them (e.g. `uv pip install demucs torch`) or use backend='dsp' / backend='librosa'."
            ) from exc

        net = get_model(model)
        net.to(device)
        net.eval()
        stereo = _ensure_stereo(buf.data)
        wav = torch.from_numpy(stereo).unsqueeze(0).to(device)
        with torch.no_grad():
            est = apply_model(net, wav, device=device)[0].cpu().numpy()
        stems = {
            name: AudioBuffer(
                np.ascontiguousarray(est[idx], dtype=np.float32), int(buf.sample_rate)
            )
            for idx, name in enumerate(net.sources)
        }
        return StemSeparationResult(
            stems=stems,
            mode=mode,
            backend="neural",
            sample_rate=int(buf.sample_rate),
        )


_STEM_BACKENDS: dict[str, StemSeparationBackend] = {
    "dsp": _BuiltinDSPStemBackend(),
    "librosa": _LibrosaHPSSStemBackend(),
    "neural": _NeuralSixStemBackend(),
    "htdemucs_6s": _NeuralSixStemBackend(),
}


def register_stem_backend(name: str, backend: StemSeparationBackend) -> None:
    """Register a custom pluggable stem separation backend."""
    key = str(name).strip().lower()
    if not key:
        raise ParameterValidationError(
            "Stem backend name must be non-empty.",
            parameter="name",
            value=name,
            hint="Pass a non-empty stem backend name string.",
        )
    if not hasattr(backend, "separate") or not callable(
        getattr(backend, "separate", None)
    ):
        raise TypeValidationError(
            f"Stem backend must implement callable .separate(), got {type(backend).__name__}.",
            parameter="backend",
            expected_type="StemSeparationBackend",
            hint="Pass an object conforming to StemSeparationBackend.",
        )
    _STEM_BACKENDS[key] = backend


def get_stem_backend(name: str = "dsp") -> StemSeparationBackend:
    """Retrieve a registered stem separation backend by name."""
    key = str(name).strip().lower()
    if key not in _STEM_BACKENDS:
        valid = ", ".join(sorted(_STEM_BACKENDS))
        raise ParameterValidationError(
            f"Unknown stem backend '{name}'. Available: {valid}",
            parameter="name",
            value=name,
            hint=f"Choose one of: {valid}.",
        )
    return _STEM_BACKENDS[key]


def separate_stems(
    buf: AudioBuffer,
    *,
    mode: StemMode = "4stem",
    backend: str | StemSeparationBackend = "dsp",
    **kwargs: Any,
) -> StemSeparationResult:
    """Separate ``buf`` into 2 stems (vocals/accompaniment) or 4 stems (drums/bass/vocals/other)."""
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"buf must be an AudioBuffer, got {type(buf).__name__}.",
            parameter="buf",
            expected_type="AudioBuffer",
            hint="Pass an AudioBuffer instance to separate_stems().",
        )
    impl = get_stem_backend(backend) if isinstance(backend, str) else backend
    if not hasattr(impl, "separate") or not callable(getattr(impl, "separate", None)):
        raise TypeValidationError(
            f"backend must be a registered backend name or StemSeparationBackend, got {type(backend).__name__}.",
            parameter="backend",
            expected_type="str | StemSeparationBackend",
            hint="Pass 'dsp', 'librosa', 'neural', or a StemSeparationBackend instance.",
        )
    return impl.separate(buf, mode=mode, **kwargs)


# ------------------------------------------------------------------ Transient Drum Analysis


@dataclass(frozen=True)
class DrumHit:
    """A single detected percussive transient with drum class and velocity."""

    time_sec: float
    beat: float
    sample_index: int
    peak_db: float
    velocity: int
    drum_class: DrumClass
    midi_note: int
    spectral_centroid_hz: float


@dataclass(frozen=True)
class DrumTransientAnalysis:
    """Transient drum analysis output for drum replacement and groove extraction."""

    hits: list[DrumHit] = field(default_factory=list)
    bpm: float = 120.0
    sample_rate: int = SAMPLE_RATE
    duration_sec: float = 0.0

    def counts_by_class(self) -> Mapping[str, int]:
        counts: dict[str, int] = {}
        for h in self.hits:
            counts[h.drum_class] = counts.get(h.drum_class, 0) + 1
        return counts


def analyze_drum_transients(
    buf: AudioBuffer,
    *,
    bpm: float = 120.0,
    threshold_db: float = -28.0,
    min_gap_ms: float = 45.0,
    sensitivity: float = 0.5,
) -> DrumTransientAnalysis:
    """Detect drum transients and classify each hit into kick/snare/hat/perc (pure NumPy/SciPy)."""
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"buf must be an AudioBuffer, got {type(buf).__name__}.",
            parameter="buf",
            value=type(buf).__name__,
            hint="Pass an AudioBuffer instance to analyze_drum_transients().",
        )
    bpm_val = validate_finite_float("bpm", bpm, strictly_positive=True)
    threshold_val = validate_finite_float("threshold_db", threshold_db)
    min_gap_val = validate_finite_float("min_gap_ms", min_gap_ms, min_value=0.0)
    sens_val = validate_finite_float(
        "sensitivity", sensitivity, min_value=0.0, max_value=1.0
    )
    sr = int(buf.sample_rate)
    mono = np.mean(_ensure_stereo(buf.data), axis=0).astype(np.float64)
    n_samples = mono.shape[0]
    dur_sec = n_samples / float(sr) if sr > 0 else 0.0
    bpm_f = max(20.0, bpm_val)
    if n_samples < 256:
        return DrumTransientAnalysis(
            hits=[], bpm=bpm_f, sample_rate=sr, duration_sec=dur_sec
        )

    # Short-time energy & spectral flux onset detection
    hop = 128
    win = 512
    freqs, _, Z = stft(mono, fs=sr, nperseg=win, noverlap=win - hop)
    mag = np.abs(Z)
    flux = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1])).sum(axis=0)
    if np.max(flux) <= 1e-12:
        return DrumTransientAnalysis(
            hits=[], bpm=bpm_f, sample_rate=sr, duration_sec=dur_sec
        )

    sens = float(np.clip(sens_val, 0.0, 1.0))
    # Adaptive local threshold
    flux_norm = flux / (np.max(flux) + 1e-12)
    flux_thresh = float(0.06 + (1.0 - sens) * 0.28)
    amp_thresh = float(10.0 ** (threshold_val / 20.0))
    min_gap_frames = max(1, round((min_gap_val / 1000.0) * sr / hop))

    peak_frames: list[int] = []
    last_frame = -min_gap_frames
    for i in range(1, len(flux_norm) - 1):
        if i - last_frame < min_gap_frames:
            continue
        if (
            flux_norm[i] >= flux_thresh
            and flux_norm[i] >= flux_norm[i - 1]
            and flux_norm[i] >= flux_norm[i + 1]
        ):
            s0 = max(0, i * hop - hop)
            s1 = min(n_samples, s0 + win)
            local_peak = float(np.max(np.abs(mono[s0:s1])))
            if local_peak >= amp_thresh:
                peak_frames.append(i)
                last_frame = i

    if not peak_frames:
        return DrumTransientAnalysis(
            hits=[], bpm=bpm_f, sample_rate=sr, duration_sec=dur_sec
        )

    # Classify each transient using sub/mid/high spectral band energies
    low_mask = freqs < 180.0
    mid_mask = (freqs >= 180.0) & (freqs < 2500.0)
    high_mask = freqs >= 2500.0

    hit_peaks = []
    for f_idx in peak_frames:
        s0 = max(0, f_idx * hop - hop)
        s1 = min(n_samples, s0 + win * 2)
        hit_peaks.append(float(np.max(np.abs(mono[s0:s1]))))
    max_peak = max(hit_peaks) if hit_peaks else 1.0
    max_peak = max(max_peak, 1e-6)

    hits: list[DrumHit] = []
    for f_idx, pk in zip(peak_frames, hit_peaks):
        sample_idx = min(n_samples - 1, max(0, f_idx * hop))
        time_sec = sample_idx / float(sr)
        beat = time_sec * bpm_f / 60.0
        peak_db = float(20.0 * np.log10(max(pk, 1e-9)))
        vel = int(np.clip(round(36.0 + 91.0 * (pk / max_peak)), 1, 127))

        # Average spectrum across 3 frames around the transient
        sl = slice(f_idx, min(mag.shape[1], f_idx + 3))
        spec = np.mean(mag[:, sl], axis=1)
        spec_sum = float(np.sum(spec)) + 1e-12
        centroid = float(np.sum(freqs * spec) / spec_sum)
        e_low = float(np.sum(spec[low_mask] ** 2))
        e_mid = float(np.sum(spec[mid_mask] ** 2))
        e_high = float(np.sum(spec[high_mask] ** 2))
        e_tot = e_low + e_mid + e_high + 1e-12

        if (e_low / e_tot) >= 0.45 and centroid < 600.0:
            d_class: DrumClass = "kick"
        elif (e_high / e_tot) >= 0.45 or centroid >= 3500.0:
            d_class = "hat"
        elif (e_mid / e_tot) >= 0.35:
            d_class = "snare"
        else:
            d_class = "perc"

        hits.append(
            DrumHit(
                time_sec=round(time_sec, 6),
                beat=round(beat, 6),
                sample_index=sample_idx,
                peak_db=round(peak_db, 3),
                velocity=vel,
                drum_class=d_class,
                midi_note=DRUM_CLASS_MIDI_NOTES[d_class],
                spectral_centroid_hz=round(centroid, 2),
            )
        )

    return DrumTransientAnalysis(
        hits=hits,
        bpm=bpm_f,
        sample_rate=sr,
        duration_sec=dur_sec,
    )
