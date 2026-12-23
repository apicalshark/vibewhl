"""Tests for `vibewhl.core.reverse_engineer` (arXiv:2509.15948)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import optimize, signal, sparse

from vibewhl import SAMPLE_RATE, AudioBuffer
from vibewhl.analysis import mrstft_mel_loss, reverse_engineer_mix, stereo_metrics
from vibewhl.core import reverse_engineer as re_mod


def _tone(freq: float, dur_s: float = 0.75, width: float = 0.0) -> AudioBuffer:
    n = round(dur_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    m = 0.25 * np.sin(2.0 * np.pi * freq * t)
    s = 0.25 * width * np.sin(2.0 * np.pi * (freq * 1.003) * t)
    return AudioBuffer(np.vstack([m + s, m - s]).astype(np.float32))


def _naive_four_stft_dense_mrstft(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    fft_sizes: tuple[int, ...],
    n_mels: int,
    a_weight: bool,
    alpha_lr: float = 0.5,
    alpha_m: float = 0.25,
    alpha_s: float = 0.25,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Reference four-STFT dense float64 MRSTFT Mel loss."""
    p_ch = {
        "l": pred[0],
        "r": pred[1],
        "m": 0.5 * (pred[0] + pred[1]),
        "s": 0.5 * (pred[0] - pred[1]),
    }
    t_ch = {
        "l": target[0],
        "r": target[1],
        "m": 0.5 * (target[0] + target[1]),
        "s": 0.5 * (target[0] - target[1]),
    }

    def _dense_mel(mono: np.ndarray, n_fft: int) -> np.ndarray:
        hop = max(1, n_fft // 4)
        _, _, zxx = signal.stft(
            mono.astype(np.float64, copy=False),
            fs=SAMPLE_RATE,
            nperseg=n_fft,
            noverlap=n_fft - hop,
        )
        fb = re_mod._mel_filterbank(n_fft, n_mels=n_mels)
        if a_weight:
            freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
            fb = fb * re_mod._a_weight_curve(freqs)[np.newaxis, :]
        return fb @ np.abs(zxx)

    ch_losses: dict[str, float] = {}
    for ch in ("l", "r", "m", "s"):
        total = 0.0
        for n_fft in fft_sizes:
            yp = _dense_mel(p_ch[ch], n_fft)
            yt = _dense_mel(t_ch[ch], n_fft)
            min_t = min(yp.shape[1], yt.shape[1])
            yp_s, yt_s = yp[:, :min_t], yt[:, :min_t]
            log_l1 = float(np.mean(np.abs(np.log(yt_s + eps) - np.log(yp_s + eps))))
            sc = float(np.linalg.norm(yt_s - yp_s) / (float(np.linalg.norm(yt)) + eps))
            total += log_l1 + sc
        ch_losses[ch] = total / max(1, len(fft_sizes))

    l_lr = 0.5 * (ch_losses["l"] + ch_losses["r"])
    l_m = ch_losses["m"]
    l_s = ch_losses["s"]
    return {
        "total": float(alpha_lr * l_lr + alpha_m * l_m + alpha_s * l_s),
        "l_lr": float(l_lr),
        "l_m": float(l_m),
        "l_s": float(l_s),
    }


def test_mrstft_mel_loss_identity_and_stereo_sensitivity() -> None:
    a = _tone(440.0, width=0.3)
    same = mrstft_mel_loss(a, a, fft_sizes=(512, 1024))
    assert same["total"] < 1e-4

    mono = _tone(440.0, width=0.0)
    diff = mrstft_mel_loss(mono, a, fft_sizes=(512, 1024))
    assert diff["l_s"] > 0.1
    assert diff["total"] > same["total"]


@pytest.mark.parametrize("a_weight", [True, False])
def test_linear_ms_stft_and_sparse_mel_match_dense_four_stft_reference(
    a_weight: bool,
) -> None:
    rng = np.random.default_rng(99)
    n = round(0.5 * SAMPLE_RATE)
    pred = (0.3 * rng.standard_normal((2, n))).astype(np.float64)
    target = (0.3 * rng.standard_normal((2, n))).astype(np.float64)
    fft_sizes = (512, 1024, 2048)

    fb = re_mod._get_mel_fb(1024, 96, a_weight)
    assert sparse.isspmatrix_csr(fb)

    ref = _naive_four_stft_dense_mrstft(
        pred, target, fft_sizes=fft_sizes, n_mels=96, a_weight=a_weight
    )
    tgt_cache = re_mod._precompute_target_specs(target, fft_sizes, 96, a_weight)
    cached = re_mod._mrstft_from_cache(
        pred, tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=a_weight
    )
    public = mrstft_mel_loss(
        AudioBuffer(pred.astype(np.float32)),
        AudioBuffer(target.astype(np.float32)),
        fft_sizes=fft_sizes,
        n_mels=96,
        a_weight=a_weight,
    )

    for key in ("total", "l_lr", "l_m", "l_s"):
        assert abs(cached[key] - ref[key]) < 1e-5
        assert abs(public[key] - ref[key]) < 1e-5


def test_stft_call_counts_two_per_stereo_and_zero_in_nelder_mead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_stft = signal.stft
    orig_minimize = optimize.minimize
    stft_calls = 0
    in_minimize = False
    stft_calls_in_minimize = 0

    def counting_stft(*args: object, **kwargs: object) -> object:
        nonlocal stft_calls, stft_calls_in_minimize
        stft_calls += 1
        if in_minimize:
            stft_calls_in_minimize += 1
        return orig_stft(*args, **kwargs)

    def wrapped_minimize(*args: object, **kwargs: object) -> object:
        nonlocal in_minimize
        in_minimize = True
        try:
            return orig_minimize(*args, **kwargs)
        finally:
            in_minimize = False

    monkeypatch.setattr(re_mod.signal, "stft", counting_stft)
    monkeypatch.setattr(re_mod.optimize, "minimize", wrapped_minimize)

    # Verify _precompute_target_specs and _mrstft_from_cache each run 2 STFTs per fft_size (L and R only).
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((2, round(0.25 * SAMPLE_RATE)))
    fft_sizes = (512, 1024)
    stft_calls = 0
    tgt_cache = re_mod._precompute_target_specs(arr, fft_sizes, 64, True)
    assert stft_calls == 2 * len(fft_sizes)

    stft_calls = 0
    re_mod._mrstft_from_cache(
        arr, tgt_cache, fft_sizes=fft_sizes, n_mels=64, a_weight=True
    )
    assert stft_calls == 2 * len(fft_sizes)

    # Verify _gain_obj inside reverse_engineer_mix invokes zero signal.stft calls during Nelder-Mead.
    stem_a = _tone(110.0, dur_s=0.5, width=0.0)
    stem_b = _tone(660.0, dur_s=0.5, width=0.4)
    target = AudioBuffer(
        np.clip(stem_a.data * 0.4 + stem_b.data * 1.3, -1.0, 1.0).astype(np.float32)
    )

    stft_calls_in_minimize = 0
    reverse_engineer_mix(
        {"bass": stem_a, "lead": stem_b}, target, fft_sizes=(512, 1024)
    )
    assert stft_calls_in_minimize == 0


def test_incremental_graph_and_crossover_sos_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stem_a = _tone(110.0, dur_s=0.25, width=0.1).data.astype(np.float64)
    stem_b = _tone(660.0, dur_s=0.25, width=0.4).data.astype(np.float64)
    stems = {"bass": stem_a, "lead": stem_b}
    nodes = [
        re_mod.ProcessorNode(
            track="bass", proc_type="gain", params={"gain_db": -2.0}, wet=1.0
        ),
        re_mod.ProcessorNode(
            track="lead", proc_type="gain", params={"gain_db": 1.5}, wet=1.0
        ),
        re_mod.ProcessorNode(
            track="lead", proc_type="stereo_imager", params={"width": 1.65}, wet=0.0
        ),
        re_mod.ProcessorNode(
            track="master",
            proc_type="stereo_imager",
            params={"width": 1.3, "crossover_hz": 185.0},
            wet=1.0,
        ),
    ]

    # Verify crossover Butterworth design is cached across repeated evaluations.
    re_mod._SOS_LP_CACHE.clear()
    orig_butter = signal.butter
    butter_calls = 0

    def counting_butter(*args: object, **kwargs: object) -> object:
        nonlocal butter_calls
        butter_calls += 1
        return orig_butter(*args, **kwargs)

    monkeypatch.setattr(re_mod.signal, "butter", counting_butter)

    state = re_mod._IncrementalGraphState(stems, nodes)
    np.testing.assert_allclose(
        state.eval_current(), re_mod._eval_graph(stems, nodes), atol=1e-12
    )

    # Toggle a stem node via preview/commit and compare against full _eval_graph.
    nodes[2].wet = 0.5
    new_out, new_pre, cand_mix = state.preview_stem("lead")
    np.testing.assert_allclose(cand_mix, re_mod._eval_graph(stems, nodes), atol=1e-12)
    state.commit_stem("lead", new_out, new_pre)
    np.testing.assert_allclose(
        state.eval_current(), re_mod._eval_graph(stems, nodes), atol=1e-12
    )

    # Toggle a master node and compare against full _eval_graph.
    nodes[3].active = False
    np.testing.assert_allclose(
        state.eval_current(), re_mod._eval_graph(stems, nodes), atol=1e-12
    )
    assert butter_calls == 1


def test_reverse_engineer_mix_improves_loss_and_prunes() -> None:
    stem_a = _tone(110.0, dur_s=0.6, width=0.0)
    stem_b = _tone(660.0, dur_s=0.6, width=0.4)
    # Construct known target: quiet bass + louder wider lead
    t_arr = stem_a.data * 0.4 + np.vstack(
        [
            (
                0.5 * (stem_b.data[0] + stem_b.data[1])
                + 1.8 * 0.5 * (stem_b.data[0] - stem_b.data[1])
            )
            * 1.4,
            (
                0.5 * (stem_b.data[0] + stem_b.data[1])
                - 1.8 * 0.5 * (stem_b.data[0] - stem_b.data[1])
            )
            * 1.4,
        ]
    )
    target = AudioBuffer(np.clip(t_arr, -1.0, 1.0).astype(np.float32))

    res = reverse_engineer_mix(
        {"bass": stem_a, "lead": stem_b}, target, tolerance=0.02, fft_sizes=(512, 1024)
    )
    assert res.pruned_loss["total"] < res.base_loss["total"]
    assert res.pruning_ratio > 0.2
    sm_tgt = stereo_metrics(target)["sm_db"]
    sm_mix = res.mix_metrics["sm_db"]
    assert abs(sm_mix - sm_tgt) < 4.0
    assert np.all(np.isfinite(res.mix.data))


def test_reverse_engineer_result_to_dict_and_to_json() -> None:
    stem_a = _tone(110.0, dur_s=0.3, width=0.0)
    stem_b = _tone(660.0, dur_s=0.3, width=0.4)
    target = AudioBuffer(
        np.clip(stem_a.data * 0.5 + stem_b.data * 1.2, -1.0, 1.0).astype(np.float32)
    )

    res = reverse_engineer_mix(
        {"bass": stem_a, "lead": stem_b}, target, fft_sizes=(512, 1024)
    )
    data = res.to_dict()

    assert isinstance(data["nodes"], list)
    assert len(data["nodes"]) == len(res.nodes)
    assert data["total_node_count"] == len(res.nodes)
    assert data["active_node_count"] == sum(1 for n in res.nodes if n.active)
    assert set(data["base_loss"]) == {"total", "l_lr", "l_m", "l_s"}
    assert set(data["full_loss"]) == {"total", "l_lr", "l_m", "l_s"}
    assert set(data["pruned_loss"]) == {"total", "l_lr", "l_m", "l_s"}
    assert isinstance(data["pruning_ratio"], float)
    assert "sm_db" in data["target_metrics"]
    assert "sm_db" in data["mix_metrics"]
    assert data["mix_num_samples"] == res.mix.num_samples
    assert data["mix_sample_rate"] == res.mix.sample_rate
    assert data["mix_duration_seconds"] == pytest.approx(
        res.mix.duration_seconds, abs=1e-5
    )
    assert "mix" not in data

    raw_json = res.to_json(indent=2)
    parsed = json.loads(raw_json)
    assert parsed == data

    # Non-finite float sanitization produces valid JSON with allow_nan=False
    dirty = re_mod.ReverseEngineerResult(
        nodes=[
            re_mod.ProcessorNode(
                track="bass",
                proc_type="gain",
                params={
                    "gain_db": float("nan"),
                    "inf_hi": float("inf"),
                    "inf_lo": float("-inf"),
                },
                wet=1.0,
                active=True,
            )
        ],
        mix=AudioBuffer.silence(480),
        base_loss={"total": float("nan"), "l_lr": 0.1, "l_m": 0.1, "l_s": 0.1},
        full_loss={"total": float("inf"), "l_lr": 0.1, "l_m": 0.1, "l_s": 0.1},
        pruned_loss={"total": float("-inf"), "l_lr": 0.1, "l_m": 0.1, "l_s": 0.1},
        pruning_ratio=0.5,
        target_metrics={"sm_db": -6.0},
        mix_metrics={"sm_db": -5.5},
    )
    dirty_parsed = json.loads(dirty.to_json())
    assert dirty_parsed["nodes"][0]["params"]["gain_db"] is None
    assert dirty_parsed["nodes"][0]["params"]["inf_hi"] == 1e9
    assert dirty_parsed["nodes"][0]["params"]["inf_lo"] == -120.0
    assert dirty_parsed["base_loss"]["total"] is None
    assert dirty_parsed["full_loss"]["total"] == 1e9
    assert dirty_parsed["pruned_loss"]["total"] == -120.0
