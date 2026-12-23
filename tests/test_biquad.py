"""Unit and parity tests for shared RBJ biquad math in ``vibewhl.core._biquad``."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from vibewhl.core import _biquad
from vibewhl.core._biquad import (
    _rbj_section_coeffs,
    coeffs_to_ba,
    coeffs_to_sos,
    coeffs_to_sos_row,
    rbj_biquad_coeffs,
)
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.fx import amp_cab, console, effects
from vibewhl.instruments import protocol, sfz, wavetable


def _ref_low_shelf(
    fc: float, gain_db: float, fs: float, slope: float
) -> tuple[np.ndarray, np.ndarray]:
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(fc, 20.0, fs * 0.45)) / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = (
        sin_w0
        * 0.5
        * np.sqrt(max(1e-6, (a_lin + 1.0 / a_lin) * (1.0 / slope - 1.0) + 2.0))
    )
    two_sqrt_a_alpha = 2.0 * np.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def _ref_high_shelf(
    fc: float, gain_db: float, fs: float, slope: float
) -> tuple[np.ndarray, np.ndarray]:
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(fc, 20.0, fs * 0.45)) / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = (
        sin_w0
        * 0.5
        * np.sqrt(max(1e-6, (a_lin + 1.0 / a_lin) * (1.0 / slope - 1.0) + 2.0))
    )
    two_sqrt_a_alpha = 2.0 * np.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def _ref_peak(
    fc: float, gain_db: float, q: float, fs: float
) -> tuple[np.ndarray, np.ndarray]:
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(fc, 20.0, fs * 0.45)) / fs
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * max(0.1, q))
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


@pytest.mark.parametrize("fc", [5.0, 20.0, 120.0, 1000.0, 8000.0, 40000.0])
@pytest.mark.parametrize("q", [0.01, 0.5, 0.707, 4.0, 25.0])
@pytest.mark.parametrize("filter_type", ["lowpass", "highpass", "bandpass", "notch"])
def test_scalar_non_gain_filters_match_reference(
    fc: float, q: float, filter_type: str
) -> None:
    fc_c = float(np.clip(fc, 25.0, SAMPLE_RATE * 0.45))
    q_c = float(np.clip(q, 0.1, 18.0))
    w0 = 2.0 * np.pi * fc_c / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q_c)
    a0 = 1.0 + alpha
    if filter_type == "lowpass":
        expected = (
            (1.0 - cos_w0) * 0.5 / a0,
            (1.0 - cos_w0) / a0,
            (1.0 - cos_w0) * 0.5 / a0,
            -2.0 * cos_w0 / a0,
            (1.0 - alpha) / a0,
        )
    elif filter_type == "highpass":
        expected = (
            (1.0 + cos_w0) * 0.5 / a0,
            -(1.0 + cos_w0) / a0,
            (1.0 + cos_w0) * 0.5 / a0,
            -2.0 * cos_w0 / a0,
            (1.0 - alpha) / a0,
        )
    elif filter_type == "bandpass":
        expected = (
            alpha / a0,
            0.0,
            -alpha / a0,
            -2.0 * cos_w0 / a0,
            (1.0 - alpha) / a0,
        )
    else:
        expected = (
            1.0 / a0,
            -2.0 * cos_w0 / a0,
            1.0 / a0,
            -2.0 * cos_w0 / a0,
            (1.0 - alpha) / a0,
        )

    got = rbj_biquad_coeffs(filter_type, fc, q=q, fc_min=25.0, q_min=0.1, q_max=18.0)  # type: ignore[arg-type]
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("fc", [10.0, 250.0, 4500.0, 30000.0])
@pytest.mark.parametrize("gain_db", [-9.0, -0.5, 0.0, 3.5, 12.0])
@pytest.mark.parametrize("fs", [SAMPLE_RATE, 96000.0])
def test_amp_cab_helpers_match_reference(fc: float, gain_db: float, fs: float) -> None:
    if abs(gain_db) < 1e-4:
        b_id, a_id = np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
        for fn in (
            amp_cab._biquad_low_shelf,
            amp_cab._biquad_high_shelf,
            amp_cab._biquad_peak,
        ):
            b, a = fn(fc, gain_db, fs=fs)
            np.testing.assert_allclose(b, b_id, atol=1e-12)
            np.testing.assert_allclose(a, a_id, atol=1e-12)
        return

    b_ls, a_ls = amp_cab._biquad_low_shelf(fc, gain_db, fs=fs, slope=0.75)
    rb_ls, ra_ls = _ref_low_shelf(fc, gain_db, fs, 0.75)
    np.testing.assert_allclose(b_ls, rb_ls, atol=1e-12)
    np.testing.assert_allclose(a_ls, ra_ls, atol=1e-12)

    b_hs, a_hs = amp_cab._biquad_high_shelf(fc, gain_db, fs=fs, slope=0.75)
    rb_hs, ra_hs = _ref_high_shelf(fc, gain_db, fs, 0.75)
    np.testing.assert_allclose(b_hs, rb_hs, atol=1e-12)
    np.testing.assert_allclose(a_hs, ra_hs, atol=1e-12)

    b_pk, a_pk = amp_cab._biquad_peak(fc, gain_db, q=0.05, fs=fs)
    rb_pk, ra_pk = _ref_peak(fc, gain_db, 0.05, fs)
    np.testing.assert_allclose(b_pk, rb_pk, atol=1e-12)
    np.testing.assert_allclose(a_pk, ra_pk, atol=1e-12)


@pytest.mark.parametrize("fc", [5.0, 100.0, 2000.0, 25000.0])
@pytest.mark.parametrize("gain_db", [-6.0, 0.0, 6.0])
def test_console_helpers_match_reference(fc: float, gain_db: float) -> None:
    row_pk = console._biquad_peak(fc, 0.05, gain_db)
    assert row_pk.shape == (6,)
    assert row_pk.dtype == np.float64
    rb, ra = _ref_peak(fc, gain_db, 0.05, SAMPLE_RATE)
    np.testing.assert_allclose(row_pk, np.concatenate([rb, ra]), atol=1e-12)

    for high in (False, True):
        row_sh = console._biquad_shelf(fc, gain_db, high=high)
        assert row_sh.shape == (6,)
        assert row_sh.dtype == np.float64
        rb, ra = (_ref_high_shelf if high else _ref_low_shelf)(
            fc, gain_db, SAMPLE_RATE, 1.0
        )
        np.testing.assert_allclose(row_sh, np.concatenate([rb, ra]), atol=1e-12)


def test_instrument_lowpass_clamping_floors_preserved() -> None:
    # protocol.py clamps fc to 25 Hz; wavetable.py clamps fc to 30 Hz.
    sos_proto = protocol._rbj_lowpass_sos(10.0, 0.1)
    sos_wt = wavetable._rbj_lowpass_sos(10.0, 0.1)
    assert sos_proto.shape == (1, 6)
    assert sos_wt.shape == (1, 6)
    np.testing.assert_allclose(
        sos_proto, protocol._rbj_lowpass_sos(25.0, 0.5), atol=1e-12
    )
    np.testing.assert_allclose(
        sos_wt, wavetable._rbj_lowpass_sos(30.0, 0.5), atol=1e-12
    )
    assert not np.allclose(sos_proto, sos_wt)

    # Upper Q clamp at 14.0
    np.testing.assert_allclose(
        protocol._rbj_lowpass_sos(1000.0, 99.0),
        protocol._rbj_lowpass_sos(1000.0, 14.0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        wavetable._rbj_lowpass_sos(1000.0, 99.0),
        wavetable._rbj_lowpass_sos(1000.0, 14.0),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("fil_type", "expected_rows"),
    [
        ("lpf_1p", 1),
        ("hpf_1p", 1),
        ("lpf_2p", 1),
        ("lpf_4p", 2),
        ("hpf_2p", 1),
        ("hpf_4p", 2),
        ("bpf_2p", 1),
        ("brf_2p", 1),
    ],
)
def test_sfz_biquad_shapes_and_parity(fil_type: str, expected_rows: int) -> None:
    sos = sfz._design_sfz_biquad(fil_type, 1200.0, 6.0)
    assert sos.shape == (expected_rows, 6)
    assert sos.dtype == np.float64
    if fil_type in ("lpf_1p", "hpf_1p"):
        btype = "highpass" if fil_type == "hpf_1p" else "lowpass"
        ref = signal.butter(1, 1200.0, btype=btype, fs=SAMPLE_RATE, output="sos")
        np.testing.assert_allclose(sos, ref, atol=1e-12)
    elif expected_rows == 2:
        np.testing.assert_allclose(sos[0], sos[1], atol=1e-12)


def test_output_formatters_and_invalid_type() -> None:
    coeffs = rbj_biquad_coeffs("lowpass", 1000.0, q=0.707)
    b, a = coeffs_to_ba(coeffs)
    row = coeffs_to_sos_row(coeffs)
    sos1 = coeffs_to_sos(coeffs)
    sos2 = coeffs_to_sos(coeffs, sections=2)

    assert b.shape == (3,) and a.shape == (3,) and a[0] == 1.0
    assert row.shape == (6,)
    assert sos1.shape == (1, 6)
    assert sos2.shape == (2, 6)
    np.testing.assert_allclose(row, np.concatenate([b, a]), atol=1e-12)
    np.testing.assert_allclose(sos1[0], row, atol=1e-12)
    np.testing.assert_allclose(sos2[1], row, atol=1e-12)

    with pytest.raises(ValueError, match="Unknown RBJ biquad filter type"):
        rbj_biquad_coeffs("allpass", 1000.0)  # type: ignore[arg-type]


def test_vectorized_section_coeffs_and_reexport() -> None:
    assert effects._rbj_section_coeffs is _rbj_section_coeffs
    fc_arr = np.array([5.0, 200.0, 2000.0, 40000.0], dtype=np.float64)
    for kind in range(6):
        b0, b1, b2, a1, a2 = _rbj_section_coeffs(fc_arr, kind, 0.707)
        for arr in (b0, b1, b2, a1, a2):
            assert arr.shape == fc_arr.shape
            assert np.all(np.isfinite(arr))

    # Vectorized LP2/HP2/BP2/BRF2 must agree with scalar rbj_biquad_coeffs at each frequency
    for kind, ftype in ((0, "lowpass"), (1, "highpass"), (2, "bandpass"), (5, "notch")):
        b0, b1, b2, a1, a2 = _rbj_section_coeffs(fc_arr, kind, 1.5)
        for i, fc in enumerate(fc_arr):
            sc = rbj_biquad_coeffs(ftype, float(fc), q=1.5, fc_min=20.0, q_min=0.05)  # type: ignore[arg-type]
            np.testing.assert_allclose(
                [b0[i], b1[i], b2[i], a1[i], a2[i]], sc, atol=1e-12
            )


def test_leaf_module_and_protocol_import_hygiene() -> None:
    biquad_tree = ast.parse(Path(_biquad.__file__).read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(biquad_tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert imported_modules <= {"__future__", "typing", "numpy", "vibewhl.core.buffer"}

    protocol_tree = ast.parse(Path(protocol.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(protocol_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("vibewhl.fx")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("vibewhl.fx")
