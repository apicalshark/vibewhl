"""DawDreamer DAG audio routing: sidechain ducking, parallel saturation, dynamic vocal pocket."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pedalboard import Distortion
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.faust_util import acquire_faust_engine
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.oversample import oversampled_process, validate_oversample
from vibewhl.fx.validation import (
    MAX_THRESHOLD_DB,
    MIN_THRESHOLD_DB,
    validate_db,
    validate_ratio,
    validate_time,
)

_FAUST_SIDECHAIN_DSP = """
declare name "sidechain";
import("stdfaust.lib");

thresh = hslider("thresh", -24.0, -60.0, 0.0, 0.5);
ratio  = hslider("ratio", 6.0, 1.0, 20.0, 0.1);
att    = hslider("attack", 0.005, 0.0005, 0.2, 0.0005);
rel    = hslider("release", 0.12, 0.01, 1.0, 0.005);

// 4 inputs: target L/R (ch 0-1), trigger L/R (ch 2-3) -> 2 outputs: ducked target L/R
process(tl, tr, kl, kr) = tl * g, tr * g
with {
    // Rectify BEFORE summing: a signed L+R key cancels completely on antiphase triggers.
    key = 0.5 * (abs(kl) + abs(kr));
    g = key : co.compression_gain_mono(ratio, thresh, att, rel);
};
"""


def sidechain_duck(
    target: AudioBuffer,
    trigger: AudioBuffer,
    *,
    threshold_db: Annotated[
        float,
        Param(
            min=-60.0, max=0.0, unit="dB", description="Sidechain detector threshold"
        ),
    ] = -24.0,
    ratio: Annotated[
        float,
        Param(min=1.0, max=20.0, unit="ratio", description="Ducking compression ratio"),
    ] = 6.0,
    attack_ms: Annotated[
        float, Param(min=0.5, max=200.0, unit="ms", description="Ducking attack time")
    ] = 5.0,
    release_ms: Annotated[
        float,
        Param(min=10.0, max=1000.0, unit="ms", description="Ducking release time"),
    ] = 120.0,
) -> AudioBuffer:
    """Duck `target` stereo audio using `trigger` stereo audio via a 4-in/2-out Faust DAG."""
    threshold_db = validate_db(
        "threshold_db", threshold_db, min_db=MIN_THRESHOLD_DB, max_db=MAX_THRESHOLD_DB
    )
    ratio = validate_ratio("ratio", ratio)
    attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
    release_ms = validate_time("release_ms", release_ms, allow_zero=False, unit="ms")
    n = max(target.num_samples, trigger.num_samples)
    if n == 0:
        return AudioBuffer.silence(0)

    t_buf = target.pad_or_trim(n)
    k_buf = trigger.pad_or_trim(n)

    params = {
        "thresh": float(threshold_db),
        "ratio": float(ratio),
        "attack": float(attack_ms) / 1000.0,
        "release": float(release_ms) / 1000.0,
    }
    with acquire_faust_engine(
        _FAUST_SIDECHAIN_DSP,
        sample_rate=SAMPLE_RATE,
        block_size=512,
        num_voices=0,
        playback_names=("target", "trigger"),
        processor_name="sidechain",
    ) as pooled:
        engine = pooled.engine
        sc = pooled.processor
        p_target = pooled.set_playback_data("target", t_buf.data)
        p_trigger = pooled.set_playback_data("trigger", k_buf.data)

        for desc in pooled.params_desc:
            name = desc["name"]
            for key, val in params.items():
                if name.endswith(f"/{key}"):
                    sc.set_parameter(name, val)

        engine.load_graph(
            [
                (p_target, []),
                (p_trigger, []),
                (sc, ["target", "trigger"]),
            ]
        )
        engine.render(n / float(SAMPLE_RATE))
        out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(n)


def parallel_saturate(
    buf: AudioBuffer,
    *,
    drive_db: Annotated[
        float, Param(unit="dB", description="Parallel distortion drive gain")
    ] = 14.0,
    mix: Annotated[
        float,
        Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet parallel blend"),
    ] = 0.25,
    oversample: Annotated[
        int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")
    ] = 4,
) -> AudioBuffer:
    """Blend soft-clipped parallel saturation back into `buf`."""
    factor = validate_oversample(oversample)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    mix_clamped = float(np.clip(mix, 0.0, 1.0))
    if mix_clamped <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    os_rate = SAMPLE_RATE * factor

    def _distort(sig: np.ndarray) -> np.ndarray:
        return run_pedalboard(
            [Distortion(drive_db=drive_db)], sig.astype(np.float32), os_rate
        ).astype(np.float64)

    wet = oversampled_process(dry, _distort, oversample=factor)
    # Unity-RMS makeup: normalize wet to dry RMS so mix is a pure blend, not a gain knob.
    dry_rms = float(np.sqrt(np.mean(dry**2)))
    wet_rms = float(np.sqrt(np.mean(wet**2)))
    if wet_rms > 1e-12 and dry_rms > 1e-12:
        wet = wet * (dry_rms / wet_rms)
    blended = (1.0 - mix_clamped) * dry + mix_clamped * wet
    return AudioBuffer(blended.astype(np.float32))


def dynamic_vocal_pocket(
    instrumental: AudioBuffer,
    vocal: AudioBuffer,
    *,
    threshold_db: Annotated[
        float,
        Param(min=-60.0, max=0.0, unit="dB", description="Vocal detector threshold"),
    ] = -24.0,
    ratio: Annotated[
        float,
        Param(
            min=1.0, max=20.0, unit="ratio", description="Instrumental ducking ratio"
        ),
    ] = 3.0,
    attack_ms: Annotated[
        float, Param(min=0.5, max=200.0, unit="ms", description="Ducking attack time")
    ] = 10.0,
    release_ms: Annotated[
        float,
        Param(min=10.0, max=1000.0, unit="ms", description="Ducking release time"),
    ] = 140.0,
) -> AudioBuffer:
    """Gently duck an instrumental bus whenever a vocal track is active."""
    return sidechain_duck(
        target=instrumental,
        trigger=vocal,
        threshold_db=threshold_db,
        ratio=ratio,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )


def _smooth_band_mask(
    freqs: np.ndarray,
    low_hz: float | None,
    high_hz: float | None,
    width_oct: float = 0.22,
) -> np.ndarray:
    """Smooth log-frequency band mask in [0, 1] for phase-coherent multiband splitting."""
    mask = np.ones_like(freqs, dtype=np.float64)
    if low_hz is not None and low_hz > 0.0:
        lr = np.log2(np.maximum(freqs, 1.0) / float(low_hz))
        mask *= 1.0 / (1.0 + np.exp(-lr / (width_oct / 4.0)))
    if high_hz is not None and high_hz > 0.0:
        hr = np.log2(np.maximum(freqs, 1.0) / float(high_hz))
        mask *= 1.0 - 1.0 / (1.0 + np.exp(-hr / (width_oct / 4.0)))
    return mask


def _fft_band_filter(
    data: np.ndarray,
    low_hz: float | None,
    high_hz: float | None,
    *,
    width_oct: float,
) -> np.ndarray:
    """Zero-padded linear-convolution FFT band filter preventing circular wrap-around."""
    n = data.shape[-1]
    cutoffs = [float(fc) for fc in (low_hz, high_hz) if fc is not None and fc > 0.0]
    min_fc = min(cutoffs) if cutoffs else 200.0
    pad = min(SAMPLE_RATE, max(8192, round(SAMPLE_RATE * 20.0 / max(min_fc, 1.0))))
    n_fft = next_fast_len(n + pad, real=True)
    freqs = rfftfreq(n_fft, 1.0 / float(SAMPLE_RATE))
    mask = _smooth_band_mask(freqs, low_hz, high_hz, width_oct=width_oct)
    return irfft(rfft(data, n=n_fft, axis=-1) * mask, n=n_fft, axis=-1)[..., :n]


def multiband_sidechain_duck(
    target: AudioBuffer,
    trigger: AudioBuffer,
    *,
    threshold_db: Annotated[
        float, Param(unit="dB", description="Sidechain detector threshold")
    ] = -24.0,
    ratio: Annotated[
        float, Param(min=1.0, unit="ratio", description="Ducking compression ratio")
    ] = 4.0,
    max_depth_db: Annotated[
        float, Param(min=0.0, unit="dB", description="Maximum attenuation depth")
    ] = 9.0,
    attack_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="Envelope follower attack time")
    ] = 3.0,
    release_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="Envelope follower release time")
    ] = 95.0,
    low_hz: Annotated[
        float | None,
        Param(
            min=0.0, unit="Hz", description="Optional lower band edge for ducked band"
        ),
    ] = None,
    high_hz: Annotated[
        float | None,
        Param(
            min=0.0, unit="Hz", description="Optional upper band edge for ducked band"
        ),
    ] = None,
    key_hp_hz: Annotated[
        float | None,
        Param(
            min=0.0, unit="Hz", description="Optional sidechain key high-pass frequency"
        ),
    ] = None,
    key_lp_hz: Annotated[
        float | None,
        Param(
            min=0.0, unit="Hz", description="Optional sidechain key low-pass frequency"
        ),
    ] = None,
) -> AudioBuffer:
    """Envelope-follower full-band or multiband sidechain ducker.

    Ducks ``target`` whenever ``trigger`` exceeds ``threshold_db``. When ``low_hz``
    and/or ``high_hz`` are given, only that frequency band is ducked while the
    complementary band passes untouched with zero crossover phase ringing.
    Optional ``key_hp_hz`` / ``key_lp_hz`` filter the sidechain detector (e.g.,
    ``key_lp_hz=180.0`` to trigger cleanly off a kick drum's sub energy).
    """
    n = max(target.num_samples, trigger.num_samples)
    if n == 0:
        return AudioBuffer.silence(0)

    t_data = target.pad_or_trim(n).data.astype(np.float64)
    k_data = trigger.pad_or_trim(n).data.astype(np.float64)

    if key_hp_hz is not None or key_lp_hz is not None:
        k_filt = _fft_band_filter(k_data, key_hp_hz, key_lp_hz, width_oct=0.25)
    else:
        k_filt = k_data
    # Rectify per channel BEFORE summing: a signed mono sum cancels antiphase triggers.
    key_mono = 0.5 * (np.abs(k_filt[0]) + np.abs(k_filt[1]))

    hop = 48  # 1 ms control blocks
    n_blocks = (n + hop - 1) // hop
    pad_len = n_blocks * hop - n
    abs_key = np.abs(key_mono)
    if pad_len:
        abs_key = np.pad(abs_key, (0, pad_len))
    blk_peak = abs_key.reshape(n_blocks, hop).max(axis=1)

    dt = hop / float(SAMPLE_RATE)
    att = float(np.exp(-dt / max(1e-6, float(attack_ms) * 0.001)))
    rel = float(np.exp(-dt / max(1e-6, float(release_ms) * 0.001)))
    slope = max(0.0, 1.0 - 1.0 / max(1.0, float(ratio)))
    max_atten = max(0.0, float(max_depth_db))
    thr = float(threshold_db)

    env = 0.0
    gain_db_blk = np.empty(n_blocks, dtype=np.float64)
    for i in range(n_blocks):
        det = float(blk_peak[i])
        if det > env:
            env = att * env + (1.0 - att) * det
        else:
            env = rel * env + (1.0 - rel) * det
        lvl_db = 20.0 * np.log10(max(env, 1e-12))
        over = max(0.0, lvl_db - thr)
        gain_db_blk[i] = -min(max_atten, slope * over)

    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
    gain_db = np.interp(np.arange(n, dtype=np.float64), centers, gain_db_blk)
    gain_lin = np.power(10.0, gain_db / 20.0)

    if low_hz is None and high_hz is None:
        out = t_data * gain_lin[np.newaxis, :]
    else:
        in_band = _fft_band_filter(t_data, low_hz, high_hz, width_oct=0.22)
        out_band = t_data - in_band
        out = out_band + in_band * gain_lin[np.newaxis, :]
    return AudioBuffer(out.astype(np.float32))
