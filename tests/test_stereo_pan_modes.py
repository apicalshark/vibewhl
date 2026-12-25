"""Tests for stereo pan modes (balance, stereo_combined, dual_pan) and selectable pan laws (#14)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer, AutomationLane, Session
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.buffer import apply_stereo_pan_array


def _distinct_stereo(n: int = 4096, amp: float = 0.5) -> AudioBuffer:
    """Stereo buffer with 440 Hz on Left and 880 Hz on Right."""
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    right = (amp * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


def _mono_stereo(n: int = 4096, amp: float = 0.5) -> AudioBuffer:
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def _energy(x: np.ndarray) -> float:
    return float(np.mean(x.astype(np.float64) ** 2))


def test_balance_mode_preserves_backward_compatibility_and_drops_opposite_channel() -> (
    None
):
    buf = _distinct_stereo()
    hard_left = buf.apply_pan(-1.0, mode="balance", pan_law="-3db_compensated")
    assert _energy(hard_left.data[0]) > 0.1
    assert _energy(hard_left.data[1]) < 1e-12

    center = buf.apply_pan(0.0, mode="balance", pan_law="-3db_compensated")
    assert np.allclose(center.data, buf.data, atol=1e-6)


def test_stereo_mode_preserves_right_channel_content_when_panned_hard_left() -> None:
    buf = _distinct_stereo()
    panned = buf.apply_pan(-1.0, mode="stereo", pan_law="-3db_compensated")
    # Right output is silent, Left output contains BOTH 440 Hz and 880 Hz
    assert _energy(panned.data[1]) < 1e-12
    spec = np.abs(np.fft.rfft(panned.data[0]))
    freqs = np.fft.rfftfreq(buf.num_samples, d=1.0 / SAMPLE_RATE)
    bin_440 = int(np.argmin(np.abs(freqs - 440.0)))
    bin_880 = int(np.argmin(np.abs(freqs - 880.0)))
    assert spec[bin_440] > 100.0
    assert spec[bin_880] > 100.0

    # At center, stereo is identity (L stays L, R stays R)
    center = buf.apply_pan(0.0, mode="stereo", pan_law="-3db_compensated")
    assert np.allclose(center.data, buf.data, atol=1e-6)


def test_dual_pan_independent_left_and_right_placement_and_swap() -> None:
    buf = _distinct_stereo()
    # Swap L and R: pan_l=+1.0 (send L to R), pan_r=-1.0 (send R to L)
    swapped = buf.apply_pan(0.0, mode="dual", pan_l=1.0, pan_r=-1.0)
    assert np.allclose(swapped.data[0], buf.data[1], atol=1e-5)
    assert np.allclose(swapped.data[1], buf.data[0], atol=1e-5)

    # Narrow stereo image: L at -0.5, R at +0.5 -> both channels contain cross-feed
    narrow = buf.apply_pan(0.0, mode="dual", pan_l=-0.5, pan_r=0.5)
    assert _energy(narrow.data[0]) > 0.05
    assert _energy(narrow.data[1]) > 0.05


@pytest.mark.parametrize(
    ("pan_law", "expected_center_db"),
    [
        ("0db", 0.0),
        ("-3db_compensated", 0.0),
        ("-3db", -3.0103),
        ("-4.5db", -4.5154),
        ("-6db", -6.0206),
    ],
)
def test_pan_law_center_attenuation(pan_law: str, expected_center_db: float) -> None:
    buf = _mono_stereo()
    out = buf.apply_pan(0.0, mode="balance", pan_law=pan_law)  # type: ignore[arg-type]
    gain_db = 20.0 * np.log10(
        float(np.sqrt(_energy(out.data[0]) / _energy(buf.data[0])))
    )
    assert gain_db == pytest.approx(expected_center_db, abs=0.05)


def test_pan_law_hard_left_level() -> None:
    buf = _mono_stereo()
    # -3db_compensated boosts hard-left by +3 dB relative to unity
    comp = buf.apply_pan(-1.0, mode="balance", pan_law="-3db_compensated")
    gain_comp_db = 20.0 * np.log10(
        float(np.sqrt(_energy(comp.data[0]) / _energy(buf.data[0])))
    )
    assert gain_comp_db == pytest.approx(3.0103, abs=0.05)

    # -3db / -4.5db / -6db / 0db all have 0 dB on hard-left channel
    for law in ("0db", "-3db", "-4.5db", "-6db"):
        out = buf.apply_pan(-1.0, mode="balance", pan_law=law)  # type: ignore[arg-type]
        gain_db = 20.0 * np.log10(
            float(np.sqrt(_energy(out.data[0]) / _energy(buf.data[0])))
        )
        assert gain_db == pytest.approx(0.0, abs=0.05)


def test_session_track_bus_send_pan_modes_and_pan_law_inheritance(
    tmp_path: Path,
) -> None:
    buf = _distinct_stereo(n=SAMPLE_RATE // 2, amp=0.25)
    sess = Session(bpm=120.0, bars=1, pan_law="-4.5db")
    sess.add_track(
        "keys",
        buf,
        pan=-1.0,
        pan_mode="stereo",
    )
    sess.add_bus("sub", pan_mode="dual", pan_l=1.0, pan_r=-1.0)
    sess.add_track("pad", buf, bus="sub", pan_law="-3db_compensated")

    bundle = sess.render(tmp_path / "out1", bypass_mastering=True)
    # Keys stem: stereo panned hard left -> right channel silent, left has both freqs
    keys_stem = bundle.stems["keys"]
    assert _energy(keys_stem.data[1, : buf.num_samples]) < 1e-12
    spec = np.abs(np.fft.rfft(keys_stem.data[0, : buf.num_samples]))
    freqs = np.fft.rfftfreq(buf.num_samples, d=1.0 / SAMPLE_RATE)
    assert spec[int(np.argmin(np.abs(freqs - 440.0)))] > 100.0
    assert spec[int(np.argmin(np.abs(freqs - 880.0)))] > 100.0


def test_pan_automation_respects_stereo_mode(tmp_path: Path) -> None:
    buf = _distinct_stereo(n=SAMPLE_RATE)
    sess = Session(bpm=120.0, bars=1)
    pan_lane = AutomationLane([AutomationPoint(0.0, -1.0), AutomationPoint(2.0, -1.0)])
    sess.add_track(
        "lead",
        buf,
        pan_mode="stereo",
        pan_automation=pan_lane,
    )
    bundle = sess.render(tmp_path / "out2", bypass_mastering=True)
    stem = bundle.stems["lead"]
    # Right channel silent, Left channel retains both 440 Hz and 880 Hz
    assert _energy(stem.data[1, : buf.num_samples]) < 1e-10
    spec = np.abs(np.fft.rfft(stem.data[0, : buf.num_samples]))
    freqs = np.fft.rfftfreq(buf.num_samples, d=1.0 / SAMPLE_RATE)
    assert spec[int(np.argmin(np.abs(freqs - 880.0)))] > 100.0


def test_invalid_pan_mode_or_pan_law_raises() -> None:
    buf = _mono_stereo()
    with pytest.raises(ValueError, match="pan_mode"):
        buf.apply_pan(0.0, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pan_law"):
        buf.apply_pan(0.0, pan_law="-12db")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pan_law"):
        Session(bpm=120.0, bars=1, pan_law="-9db")  # type: ignore[arg-type]
    # Direct array helper validation
    with pytest.raises(ValueError, match="pan_mode"):
        apply_stereo_pan_array(buf.data, 0.0, mode="bogus")  # type: ignore[arg-type]


def test_chunked_float32_pan_parity_and_boundaries() -> None:
    """Chunked float32 panning matches float64 reference within 1e-6 across all modes & laws."""
    import math

    from vibewhl.core.automation import apply_gain_db_curve, apply_volume_automation
    from vibewhl.core.buffer import VALID_PAN_LAWS, VALID_PAN_MODES
    from vibewhl.core.errors import ParameterValidationError
    from vibewhl.core.timeline import Timeline

    n = 70_000  # crosses 65,536-sample chunk boundary
    rng = np.random.default_rng(1234)
    data = rng.uniform(-0.8, 0.8, size=(2, n)).astype(np.float32)
    pan_curve = np.linspace(-1.2, 1.2, n, dtype=np.float32)
    pan_l_curve = np.linspace(-1.0, 0.5, n, dtype=np.float32)
    pan_r_curve = np.linspace(-0.5, 1.0, n, dtype=np.float32)

    def _ref_gains(
        p: np.ndarray, law: str, edge_unity: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        pc = np.clip(p.astype(np.float64), -1.0, 1.0)
        ang = (pc + 1.0) * (np.pi / 4.0)
        if law == "-3db_compensated":
            if edge_unity:
                return np.cos(ang), np.sin(ang)
            s2 = math.sqrt(2.0)
            return np.cos(ang) * s2, np.sin(ang) * s2
        if law == "-3db":
            return np.cos(ang), np.sin(ang)
        if law == "0db":
            return np.minimum(1.0, 1.0 - pc), np.minimum(1.0, 1.0 + pc)
        u = 0.5 * (pc + 1.0)
        if law == "-6db":
            return 1.0 - u, u
        return np.sqrt(np.maximum(0.0, np.cos(ang) * (1.0 - u))), np.sqrt(
            np.maximum(0.0, np.sin(ang) * u)
        )

    left64 = data[0].astype(np.float64)
    right64 = data[1].astype(np.float64)
    p64 = np.clip(pan_curve.astype(np.float64), -1.0, 1.0)

    for mode in VALID_PAN_MODES:
        for law in VALID_PAN_LAWS:
            if mode == "dual":
                got = apply_stereo_pan_array(
                    data,
                    0.0,
                    mode=mode,
                    pan_law=law,
                    pan_l=pan_l_curve,
                    pan_r=pan_r_curve,
                )
                gll, glr = _ref_gains(pan_l_curve, law, edge_unity=True)
                grl, grr = _ref_gains(pan_r_curve, law, edge_unity=True)
                ref = np.vstack(
                    [left64 * gll + right64 * grl, left64 * glr + right64 * grr]
                ).astype(np.float32)
            elif mode == "stereo":
                got = apply_stereo_pan_array(data, pan_curve, mode=mode, pan_law=law)
                pl_eff = np.where(p64 >= 0.0, 2.0 * p64 - 1.0, -1.0)
                pr_eff = np.where(p64 <= 0.0, 2.0 * p64 + 1.0, 1.0)
                gll, glr = _ref_gains(pl_eff, law, edge_unity=True)
                grl, grr = _ref_gains(pr_eff, law, edge_unity=True)
                ref = np.vstack(
                    [left64 * gll + right64 * grl, left64 * glr + right64 * grr]
                ).astype(np.float32)
            else:
                got = apply_stereo_pan_array(data, pan_curve, mode=mode, pan_law=law)
                gl, gr = _ref_gains(p64, law, edge_unity=False)
                ref = np.vstack([left64 * gl, right64 * gr]).astype(np.float32)

            assert got.dtype == np.float32
            assert float(np.max(np.abs(got - ref))) < 1e-6, (
                f"parity failed for {mode}/{law}"
            )

    # Short curve edge-padding across chunk boundary
    short_curve = np.array([-0.5, 0.25, 0.75], dtype=np.float32)
    padded_ref = np.pad(short_curve, (0, n - short_curve.size), mode="edge")
    got_short = apply_stereo_pan_array(
        data, short_curve, mode="balance", pan_law="-3db"
    )
    got_full = apply_stereo_pan_array(data, padded_ref, mode="balance", pan_law="-3db")
    assert np.array_equal(got_short, got_full)

    # Non-finite pan curve raises ParameterValidationError
    bad_curve = np.array([0.0, np.nan, 0.5], dtype=np.float32)
    with pytest.raises(ParameterValidationError, match="non-finite"):
        apply_stereo_pan_array(data, bad_curve, mode="balance")

    # Volume automation & gain_db_curve parity < 1e-6 across chunk boundary
    buf = AudioBuffer(data)
    db_curve = np.linspace(-18.0, 3.0, n, dtype=np.float32)
    got_gain = apply_gain_db_curve(buf, db_curve)
    ref_gain = (
        data.astype(np.float64) * (10.0 ** (db_curve.astype(np.float64) / 20.0))
    ).astype(np.float32)
    assert float(np.max(np.abs(got_gain.data - ref_gain))) < 1e-6

    tl = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    lane = AutomationLane(
        [AutomationPoint(0.0, -12.0, curve="smooth"), AutomationPoint(3.0, 0.0)]
    )
    vol_out = apply_volume_automation(buf, lane, tl)
    assert vol_out.data.dtype == np.float32
    assert vol_out.num_samples == n
