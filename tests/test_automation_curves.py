"""Tests for per-point curve and tension fields on AutomationPoint."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.session import Session
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.modulation import evaluate_modulator
from vibewhl.core.playlist import AutomationClip
from vibewhl.core.timeline import Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import automated_filter


def _sine(freq: float = 440.0, seconds: float = 2.0, amp: float = 0.25) -> AudioBuffer:
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def test_backward_compatibility_and_validation() -> None:
    """Positional AutomationPoint(beat, value) and from_pairs stay backward compatible; invalid inputs fail."""
    p = AutomationPoint(1.5, -6.0)
    assert p.beat == 1.5
    assert p.value == -6.0
    assert p.curve is None
    assert p.tension == 0.0

    lane = AutomationLane.from_pairs([(0.0, 0.0), (2.0, 1.0)], curve="linear")
    assert lane.curve == "linear"
    assert lane.points == [AutomationPoint(0.0, 0.0), AutomationPoint(2.0, 1.0)]

    tl = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    n = tl.beats_to_samples(2.0) + 1
    out_lin = lane.evaluate(tl, n)
    expected_lin = np.interp(
        np.arange(n, dtype=np.float64),
        np.array([0.0, float(tl.beats_to_samples(2.0))], dtype=np.float64),
        np.array([0.0, 1.0], dtype=np.float64),
    ).astype(np.float32)
    assert np.array_equal(out_lin, expected_lin)

    # Invalid curve names and out-of-range / non-finite tensions raise ValueError.
    with pytest.raises(ValueError, match="curve"):
        AutomationPoint(0.0, 0.0, curve="bezier")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="curve"):
        AutomationLane(points=[], curve="cubic")  # type: ignore[arg-type]
    for bad_t in (-1.01, 1.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="tension"):
            AutomationPoint(0.0, 0.0, tension=bad_t)


def test_mixed_curve_and_tension_lane_evaluation() -> None:
    """One AutomationLane mixes step, linear, smooth, exp, log, and tension segments accurately."""
    tl = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    # 1 beat = 24000 samples at 120 BPM, 48 kHz.
    spb = tl.beats_to_samples(1.0)
    assert spb == 24000

    lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 10.0, curve="step"),
            AutomationPoint(1.0, 100.0, curve="exp"),
            AutomationPoint(2.0, 10000.0, curve="log"),
            AutomationPoint(3.0, 100.0, curve="linear", tension=-0.5),
            AutomationPoint(4.0, 1100.0, curve="smooth", tension=0.5),
            AutomationPoint(
                5.0, 100.0, curve=None, tension=0.0
            ),  # falls back to lane.curve="linear"
            AutomationPoint(6.0, 500.0),
        ],
        curve="linear",
    )

    total = tl.beats_to_samples(6.0) + 1
    out = lane.evaluate(tl, total)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))

    # Segment 0: [0, 1) step holds 10.0; sample at beat 1.0 already jumps to 100.0.
    assert np.all(out[:spb] == 10.0)
    assert out[spb] == pytest.approx(100.0, abs=1e-4)

    # Segment 1: [1, 2] exp from 100 -> 10000 reaches geometric midpoint 1000 at beat 1.5.
    assert out[spb + spb // 2] == pytest.approx(1000.0, rel=1e-5)
    assert out[2 * spb] == pytest.approx(10000.0, abs=1e-3)

    # Segment 2: [2, 3] log from 10000 -> 100 stays above linear midpoint (5050).
    mid_log = out[2 * spb + spb // 2]
    assert mid_log > 5050.0
    assert mid_log < 10000.0
    assert out[3 * spb] == pytest.approx(100.0, abs=1e-4)

    # Segment 3: [3, 4] linear with tension=-0.5 (exponent=2.0): u(0.5) = 0.25 -> 100 + 0.25*1000 = 350.
    assert out[3 * spb + spb // 2] == pytest.approx(350.0, rel=1e-5)
    assert out[4 * spb] == pytest.approx(1100.0, abs=1e-3)

    # Segment 4: [4, 5] smooth with tension=+0.5 (exponent=0.5): u(0.5)=sqrt(0.5), s=u^2(3-2u).
    u_exp = np.sqrt(0.5)
    s_exp = u_exp * u_exp * (3.0 - 2.0 * u_exp)
    expected_s = 1100.0 + s_exp * (100.0 - 1100.0)
    assert out[4 * spb + spb // 2] == pytest.approx(expected_s, rel=1e-5)
    assert out[5 * spb] == pytest.approx(100.0, abs=1e-4)

    # Segment 5: [5, 6] curve=None falls back to lane.curve="linear": midpoint = 300.
    assert out[5 * spb + spb // 2] == pytest.approx(300.0, rel=1e-5)
    assert out[6 * spb] == pytest.approx(500.0, abs=1e-4)


def test_exp_and_log_safe_fallback_across_zero() -> None:
    """exp and log segments touching zero or negative values use normalized curvature without NaN/Inf."""
    tl = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    n = tl.beats_to_samples(1.0) + 1
    mid = n // 2
    for curve in ("exp", "log"):
        for y0, y1 in (
            (0.0, 1.0),
            (1.0, 0.0),
            (-24.0, 0.0),
            (0.0, -24.0),
            (-1.0, 1.0),
            (1.0, -1.0),
            (-12.0, -3.0),
        ):
            lane = AutomationLane(
                points=[
                    AutomationPoint(0.0, y0, curve=curve),
                    AutomationPoint(1.0, y1),
                ],
                curve="linear",
            )
            out = lane.evaluate(tl, n)
            assert np.all(np.isfinite(out))
            assert out[0] == pytest.approx(y0, abs=1e-5)
            assert out[-1] == pytest.approx(y1, abs=1e-5)
            lo, hi = min(y0, y1), max(y0, y1)
            assert float(np.min(out)) >= lo - 1e-5
            assert float(np.max(out)) <= hi + 1e-5

            lin_mid = 0.5 * (y0 + y1)
            if curve == "exp":
                if y1 > y0:
                    assert float(out[mid]) < lin_mid - 1e-2
                else:
                    assert float(out[mid]) > lin_mid + 1e-2
            else:
                if y1 > y0:
                    assert float(out[mid]) > lin_mid + 1e-2
                else:
                    assert float(out[mid]) < lin_mid - 1e-2

            # Tension warping still produces finite bounded endpoints.
            lane_t = AutomationLane(
                points=[
                    AutomationPoint(0.0, y0, curve=curve, tension=-0.25),
                    AutomationPoint(1.0, y1),
                ],
                curve="linear",
            )
            out_t = lane_t.evaluate(tl, n)
            assert np.all(np.isfinite(out_t))
            assert float(np.min(out_t)) >= lo - 1e-5
            assert float(np.max(out_t)) <= hi + 1e-5

    # Exact mathematical inverse on 0.0 -> 1.0 with tension=0.0: s_log(s_exp(u)) == u.
    from vibewhl.core.automation import _eval_scalar_segment

    u_grid = np.linspace(0.0, 1.0, 21, dtype=np.float64)
    log_of_exp = np.array(
        [
            _eval_scalar_segment(
                _eval_scalar_segment(float(u), 0.0, 1.0, "exp", 0.0),
                0.0,
                1.0,
                "log",
                0.0,
            )
            for u in u_grid
        ],
        dtype=np.float64,
    )
    assert np.allclose(log_of_exp, u_grid, atol=1e-12)

    # slice() and shift() on non-positive exp/log lanes match full-lane evaluation.
    for curve in ("exp", "log"):
        fade = AutomationLane(
            points=[
                AutomationPoint(0.0, -24.0, curve=curve),
                AutomationPoint(2.0, 0.0),
            ],
            curve="linear",
        )
        full = fade.evaluate(tl, tl.beats_to_samples(2.0) + 1)
        sliced = fade.slice(0.5, 1.5, tl)
        s0 = tl.beats_to_samples(0.5)
        s1 = tl.beats_to_samples(1.5)
        sliced_out = sliced.evaluate(tl, s1 - s0)
        assert np.allclose(sliced_out, full[s0:s1], atol=1e-4)


def test_exponential_filter_sweep_through_modulator_fxchain_and_automated_filter() -> (
    None
):
    """100 Hz -> 10000 Hz exp sweep hits 1000 Hz at midpoint in evaluate_modulator and FXChain."""
    tl = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    n = tl.beats_to_samples(4.0) + 1
    mid = tl.beats_to_samples(2.0)

    cutoff_lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 100.0, curve="exp"),
            AutomationPoint(4.0, 10000.0),
        ],
        curve="linear",
    )

    mod_curve = evaluate_modulator(cutoff_lane, tl, n)
    assert mod_curve[0] == pytest.approx(100.0, abs=1e-4)
    assert mod_curve[mid] == pytest.approx(1000.0, rel=1e-5)
    assert mod_curve[-1] == pytest.approx(10000.0, rel=1e-5)

    chain = FXChain().lowpass(cutoff_hz=1000.0)
    chain.modulate_param("lowpass", "cutoff_hz", cutoff_lane, mode="replace")
    compiled = chain._compile_param_curves(None, tl, n)
    lp_curve = compiled[0]["cutoff_hz"]
    assert lp_curve[0] == pytest.approx(100.0, abs=1e-4)
    assert lp_curve[mid] == pytest.approx(1000.0, rel=1e-5)
    assert lp_curve[-1] == pytest.approx(10000.0, rel=1e-5)

    # Also verify automated_filter runs cleanly with the curved lane.
    buf = _sine(440.0, seconds=2.0)
    filtered = automated_filter(
        buf, mode="lowpass", cutoff_lane=cutoff_lane, timeline=tl
    )
    assert filtered.num_samples == buf.num_samples
    assert np.all(np.isfinite(filtered.data))


def test_lane_shift_and_slice_preserve_curve_and_tension() -> None:
    """AutomationLane.shift and slice preserve per-point curve, tension, and mid-segment shapes."""
    tl = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 100.0, curve="exp", tension=-0.25),
            AutomationPoint(2.0, 10000.0, curve="step"),
            AutomationPoint(4.0, 500.0, curve="log", tension=0.35),
            AutomationPoint(6.0, 5000.0),
        ],
        curve="linear",
    )

    # shift() preserves curve & tension on every point and shifts beats accurately.
    shifted = lane.shift(1.5)
    assert [p.beat for p in shifted.points] == [1.5, 3.5, 5.5, 7.5]
    assert [p.curve for p in shifted.points] == ["exp", "step", "log", None]
    assert [p.tension for p in shifted.points] == [-0.25, 0.0, 0.35, 0.0]

    # Mid-segment slice [0.5, 5.5] preserves interior points and matches original lane sample-for-sample.
    sliced = lane.slice(0.5, 5.5, tl)
    assert sliced.points[0].curve == "exp"
    assert sliced.points[0].tension == pytest.approx(-0.25)
    assert sliced.points[1].curve == "step"
    assert sliced.points[2].curve == "log"
    assert sliced.points[2].tension == pytest.approx(0.35)

    full_eval = lane.evaluate(tl, tl.beats_to_samples(6.0))
    s0 = tl.beats_to_samples(0.5)
    s1 = tl.beats_to_samples(5.5)
    sliced_eval = sliced.evaluate(tl, s1 - s0)
    assert np.allclose(sliced_eval, full_eval[s0:s1], rtol=0.0, atol=1e-4)

    # Slicing then shifting (as Session does for AutomationClip) still matches original window.
    shifted_slice = sliced.shift(1.0)
    sh0 = tl.beats_to_samples(1.0)
    sh1 = tl.beats_to_samples(6.0)
    shifted_slice_eval = shifted_slice.evaluate(tl, sh1)
    assert np.allclose(
        shifted_slice_eval[sh0:sh1], full_eval[s0:s1], rtol=0.0, atol=1e-4
    )


def test_session_automation_clip_preserves_curve_and_tension(tmp_path: Path) -> None:
    """Session shifting of AutomationClip preserves per-point curve and tension on volume and FX targets."""
    # Compare a Session using an exp/tension AutomationClip placed at beat 1.0 against a linear clip.
    exp_lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 100.0, curve="exp"),
            AutomationPoint(2.0, 10000.0),
        ],
        curve="linear",
    )
    lin_lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 100.0, curve="linear"),
            AutomationPoint(2.0, 10000.0),
        ],
        curve="linear",
    )

    def _build_session(clip_lane: AutomationLane) -> Session:
        sess = Session(bpm=120.0, bars=1.0)
        fx = FXChain().lowpass(cutoff_hz=1000.0)
        sess.add_track("pad", _sine(2500.0, seconds=2.0, amp=0.3), fx=fx)
        sess.add_clip(
            "pad",
            AutomationClip(
                lane=clip_lane,
                target="lowpass.cutoff_hz",
                start_beat=1.0,
                length_beats=2.0,
            ),
        )
        return sess

    s_exp = _build_session(exp_lane)
    s_lin = _build_session(lin_lane)
    out_exp = s_exp.render(tmp_path / "exp", bypass_mastering=True).mix
    out_lin = s_lin.render(tmp_path / "lin", bypass_mastering=True).mix

    # At beat 2.0 (midpoint of clip [1.0, 3.0]), exp cutoff is 1000 Hz while linear is 5050 Hz,
    # so a 2500 Hz sine is heavily attenuated in s_exp relative to s_lin.
    tl = s_exp.timeline
    w0 = tl.beats_to_samples(1.75)
    w1 = tl.beats_to_samples(2.25)
    rms_exp = float(np.sqrt(np.mean(out_exp.data[:, w0:w1] ** 2)))
    rms_lin = float(np.sqrt(np.mean(out_lin.data[:, w0:w1] ** 2)))
    assert rms_exp < rms_lin * 0.5

    # Also verify legacy volume AutomationClip with mixed step/tension preserves curve shape.
    s_vol_step = Session(bpm=120.0, bars=1.0)
    s_vol_step.add_track("tone", _sine(440.0, seconds=2.0, amp=0.3))
    s_vol_step.add_clip(
        "tone",
        AutomationClip(
            lane=AutomationLane(
                points=[
                    AutomationPoint(0.0, -24.0, curve="step"),
                    AutomationPoint(2.0, 0.0),
                ],
                curve="linear",
            ),
            target="volume",
            start_beat=1.0,
            length_beats=2.0,
        ),
    )
    out_vol = s_vol_step.render(tmp_path / "vol", bypass_mastering=True).mix
    # Midpoint of clip [1.0, 3.0] is still held at -24 dB (not ramped to -12 dB).
    rms_mid = float(np.sqrt(np.mean(out_vol.data[:, w0:w1] ** 2)))
    expected_rms = float(
        np.sqrt(np.mean(_sine(440.0, seconds=0.25, amp=0.3).data ** 2))
    ) * (10.0 ** (-24.0 / 20.0))
    assert rms_mid == pytest.approx(expected_rms, rel=0.05)


def test_dawproject_mixed_hold_linear_roundtrip_and_curve_approximation(
    tmp_path: Path,
) -> None:
    """Mixed hold/linear RealPoint lanes round-trip losslessly; curved/tensioned lanes log approximation."""
    mixed_lane = AutomationLane(
        points=[
            AutomationPoint(0.0, -12.0, curve="step"),
            AutomationPoint(1.0, -6.0, curve="linear"),
            AutomationPoint(2.0, 0.0, curve="step"),
            AutomationPoint(3.0, -3.0, curve="linear"),
        ],
        curve="linear",
    )

    sess = Session(bpm=120.0, title="Mixed Interp")
    sess.add_track("lead", _sine(440.0, seconds=2.0), volume_automation=mixed_lane)

    archive = tmp_path / "mixed.dawproject"
    exp_report = export_dawproject(sess, archive)
    assert exp_report.is_lossless is True
    assert not any(i.category == "automation" for i in exp_report.approximated)

    # Inspect exported XML to confirm per-point interpolation attributes were written.
    with zipfile.ZipFile(archive, "r") as zf:
        root = ET.fromstring(zf.read("project.xml"))
    pts_elems = root.findall(".//Points")
    assert len(pts_elems) >= 1
    real_pts = pts_elems[0].findall("RealPoint")
    assert [rp.attrib.get("interpolation") for rp in real_pts] == [
        "hold",
        "linear",
        "hold",
        "linear",
    ]

    # Import back and verify every point's curve is preserved without collapsing to linear.
    imported, imp_report = import_dawproject(archive)
    assert imp_report.is_lossless is True
    imp_lane = imported.tracks["lead"].volume_automation
    assert imp_lane is not None
    assert [p.curve for p in imp_lane.points] == ["step", "linear", "step", "linear"]
    assert [p.beat for p in imp_lane.points] == pytest.approx(
        [0.0, 1.0, 2.0, 3.0], abs=1e-4
    )

    # Exporting a lane with exp/log or non-zero tension records an automation approximation note.
    for label, curved_lane in [
        (
            "exp",
            AutomationLane(
                points=[
                    AutomationPoint(0.0, -12.0, curve="exp"),
                    AutomationPoint(2.0, 0.0),
                ],
                curve="linear",
            ),
        ),
        (
            "tension",
            AutomationLane(
                points=[
                    AutomationPoint(0.0, -12.0, curve="linear", tension=-0.6),
                    AutomationPoint(2.0, 0.0),
                ],
                curve="linear",
            ),
        ),
    ]:
        s_approx = Session(bpm=120.0, title=f"Approx {label}")
        s_approx.add_track(
            "pad", _sine(220.0, seconds=1.0), volume_automation=curved_lane
        )
        rep = export_dawproject(s_approx, tmp_path / f"approx_{label}.dawproject")
        assert any(i.category == "automation" for i in rep.approximated)
