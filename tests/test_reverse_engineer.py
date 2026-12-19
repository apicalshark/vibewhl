"""Tests for `vibewhl.core.reverse_engineer` (arXiv:2509.15948)."""

from __future__ import annotations

import numpy as np

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    mrstft_mel_loss,
    reverse_engineer_mix,
    stereo_metrics,
)


def _tone(freq: float, dur_s: float = 0.75, width: float = 0.0) -> AudioBuffer:
    n = round(dur_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    m = 0.25 * np.sin(2.0 * np.pi * freq * t)
    s = 0.25 * width * np.sin(2.0 * np.pi * (freq * 1.003) * t)
    return AudioBuffer(np.vstack([m + s, m - s]).astype(np.float32))


def test_mrstft_mel_loss_identity_and_stereo_sensitivity() -> None:
    a = _tone(440.0, width=0.3)
    same = mrstft_mel_loss(a, a, fft_sizes=(512, 1024))
    assert same["total"] < 1e-4

    mono = _tone(440.0, width=0.0)
    diff = mrstft_mel_loss(mono, a, fft_sizes=(512, 1024))
    assert diff["l_s"] > 0.1
    assert diff["total"] > same["total"]


def test_reverse_engineer_mix_improves_loss_and_prunes() -> None:
    stem_a = _tone(110.0, dur_s=0.6, width=0.0)
    stem_b = _tone(660.0, dur_s=0.6, width=0.4)
    # Construct known target: quiet bass + louder wider lead
    t_arr = stem_a.data * 0.4 + np.vstack([
        (0.5 * (stem_b.data[0] + stem_b.data[1]) + 1.8 * 0.5 * (stem_b.data[0] - stem_b.data[1])) * 1.4,
        (0.5 * (stem_b.data[0] + stem_b.data[1]) - 1.8 * 0.5 * (stem_b.data[0] - stem_b.data[1])) * 1.4,
    ])
    target = AudioBuffer(np.clip(t_arr, -1.0, 1.0).astype(np.float32))

    res = reverse_engineer_mix({"bass": stem_a, "lead": stem_b}, target, tolerance=0.02, fft_sizes=(512, 1024))
    assert res.pruned_loss["total"] < res.base_loss["total"]
    assert res.pruning_ratio > 0.2
    sm_tgt = stereo_metrics(target)["sm_db"]
    sm_mix = res.mix_metrics["sm_db"]
    assert abs(sm_mix - sm_tgt) < 4.0
    assert np.all(np.isfinite(res.mix.data))
