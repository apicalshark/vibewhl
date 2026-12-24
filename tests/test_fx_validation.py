"""Fail-fast parameter validation tests across all six FX modules."""

from __future__ import annotations

import math

import numpy as np
import pedalboard
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.console import console_strip
from vibewhl.fx.effects import auto_pan, note_value_to_seconds, trance_gate
from vibewhl.fx.reverb import analog_saturate, convolve_reverb, ping_pong_delay
from vibewhl.fx.routing import sidechain_duck
from vibewhl.fx.saturation import _oversampled_saturate_bands, multiband_saturator
from vibewhl.fx.validation import NYQUIST_HZ

NON_FINITE = [math.nan, math.inf, -math.inf]


def _sine(
    freq_hz: float = 440.0, duration_sec: float = 0.05, amp: float = 0.25
) -> AudioBuffer:
    n = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _assert_validation_error(
    exc_info: pytest.ExceptionInfo[ValueError], param: str, bad_val: object
) -> None:
    msg = str(exc_info.value)
    assert param in msg, f"Expected parameter name '{param}' in error: {msg}"
    if isinstance(bad_val, float) and math.isnan(bad_val):
        assert "nan" in msg.lower(), f"Expected 'nan' in error: {msg}"
    else:
        assert repr(bad_val) in msg or str(bad_val) in msg, (
            f"Expected bad value {bad_val!r} in error: {msg}"
        )
    assert any(tok in msg for tok in ("[", "(")), (
        f"Expected valid range in error: {msg}"
    )


# ------------------------------------------------------------------ 1. FXChain & FXStage.set_param


@pytest.mark.parametrize("bad_hz", [-10.0, 0.0, NYQUIST_HZ, 30000.0, *NON_FINITE])
def test_fxchain_filter_cutoffs_fail_fast_at_build_time(bad_hz: float) -> None:
    for call in (
        lambda: FXChain().highpass(cutoff_hz=bad_hz),
        lambda: FXChain().lowpass(cutoff_hz=bad_hz),
        lambda: FXChain().peak_eq(cutoff_hz=bad_hz, gain_db=3.0),
        lambda: FXChain().low_shelf(cutoff_hz=bad_hz, gain_db=3.0),
        lambda: FXChain().high_shelf(cutoff_hz=bad_hz, gain_db=3.0),
    ):
        with pytest.raises(ValueError) as exc_info:
            call()
        _assert_validation_error(exc_info, "cutoff_hz", bad_hz)


@pytest.mark.parametrize("bad_db", [-100.0, 100.0, 1000.0, *NON_FINITE])
def test_fxchain_eq_gain_and_distortion_fail_fast(bad_db: float) -> None:
    for call, name in (
        (lambda: FXChain().peak_eq(1000.0, gain_db=bad_db), "gain_db"),
        (lambda: FXChain().low_shelf(100.0, gain_db=bad_db), "gain_db"),
        (lambda: FXChain().high_shelf(8000.0, gain_db=bad_db), "gain_db"),
        (lambda: FXChain().distortion(drive_db=bad_db), "drive_db"),
        (lambda: FXChain().saturate(drive_db=bad_db), "drive_db"),
    ):
        with pytest.raises(ValueError) as exc_info:
            call()
        _assert_validation_error(exc_info, name, bad_db)


@pytest.mark.parametrize("bad_q", [-1.0, 0.0, *NON_FINITE])
def test_fxchain_eq_q_fail_fast(bad_q: float) -> None:
    with pytest.raises(ValueError) as exc_info:
        FXChain().peak_eq(1000.0, gain_db=3.0, q=bad_q)
    _assert_validation_error(exc_info, "q", bad_q)


def test_fxchain_compressor_gain_delay_reverb_and_delegated_builders() -> None:
    with pytest.raises(ValueError) as exc_info:
        FXChain().compressor(ratio=0.5)
    _assert_validation_error(exc_info, "ratio", 0.5)

    with pytest.raises(ValueError) as exc_info:
        FXChain().compressor(attack_ms=0.0)
    _assert_validation_error(exc_info, "attack_ms", 0.0)

    with pytest.raises(ValueError) as exc_info:
        FXChain().compressor(release_ms=-5.0)
    _assert_validation_error(exc_info, "release_ms", -5.0)

    with pytest.raises(ValueError) as exc_info:
        FXChain().gain(gain_db=1000.0)
    _assert_validation_error(exc_info, "gain_db", 1000.0)

    with pytest.raises(ValueError) as exc_info:
        FXChain().delay(delay_seconds=-0.1)
    _assert_validation_error(exc_info, "delay_seconds", -0.1)

    with pytest.raises(ValueError) as exc_info:
        FXChain().reverb(room_size=1.5)
    _assert_validation_error(exc_info, "room_size", 1.5)

    with pytest.raises(ValueError) as exc_info:
        FXChain().console_strip(low_db=1000.0)
    _assert_validation_error(exc_info, "low_db", 1000.0)

    with pytest.raises(ValueError) as exc_info:
        FXChain().multiband_saturator(drive_db=1000.0)
    _assert_validation_error(exc_info, "drive_db", 1000.0)

    with pytest.raises(ValueError) as exc_info:
        FXChain().convolution_reverb(lp_hz=0.0)
    _assert_validation_error(exc_info, "lp_hz", 0.0)

    with pytest.raises(ValueError) as exc_info:
        FXChain().ping_pong_delay(lp_hz=0.0)
    _assert_validation_error(exc_info, "lp_hz", 0.0)

    with pytest.raises(ValueError) as exc_info:
        FXChain().trance_gate(bpm=0.0)
    _assert_validation_error(exc_info, "bpm", 0.0)


def test_fxstage_set_param_validates_fluent_and_raw_plugin_stages() -> None:
    # Fluent FXChain stage
    chain = FXChain().highpass(cutoff_hz=120.0).compressor(ratio=4.0)
    with pytest.raises(ValueError) as exc_info:
        chain[0].set_param("cutoff_hz", -10.0)
    _assert_validation_error(exc_info, "cutoff_hz", -10.0)

    with pytest.raises(ValueError) as exc_info:
        chain[0].set_param("cutoff_hz", 30000.0)
    _assert_validation_error(exc_info, "cutoff_hz", 30000.0)

    with pytest.raises(ValueError) as exc_info:
        chain[0].set_param("cutoff_hz", math.nan)
    _assert_validation_error(exc_info, "cutoff_hz", math.nan)

    with pytest.raises(ValueError) as exc_info:
        chain[1].set_param("ratio", 0.5)
    _assert_validation_error(exc_info, "ratio", 0.5)

    # Raw add_plugin stage (method_name is None)
    raw = FXChain().add_processor(pedalboard.HighpassFilter(cutoff_frequency_hz=100.0))
    with pytest.raises(ValueError) as exc_info:
        raw[0].set_param("cutoff_frequency_hz", -5.0)
    _assert_validation_error(exc_info, "cutoff_frequency_hz", -5.0)

    with pytest.raises(ValueError) as exc_info:
        raw[0].set_param("cutoff_frequency_hz", math.inf)
    _assert_validation_error(exc_info, "cutoff_frequency_hz", math.inf)

    # Valid set_param succeeds and processes finite audio
    chain[0].set_param("cutoff_hz", 200.0)
    raw[0].set_param("cutoff_frequency_hz", 200.0)
    out = chain.process(_sine())
    assert np.all(np.isfinite(out.data))


# ------------------------------------------------------------------ 2. console_strip


@pytest.mark.parametrize(
    ("kwargs", "param", "bad_val"),
    [
        ({"low_db": 1000.0}, "low_db", 1000.0),
        ({"low_db": -100.0}, "low_db", -100.0),
        ({"low_mid_db": math.nan}, "low_mid_db", math.nan),
        ({"high_mid_db": math.inf}, "high_mid_db", math.inf),
        ({"high_db": -math.inf}, "high_db", -math.inf),
        ({"makeup_db": 1000.0}, "makeup_db", 1000.0),
        ({"hpf_hz": -1.0}, "hpf_hz", -1.0),
        ({"hpf_hz": NYQUIST_HZ}, "hpf_hz", NYQUIST_HZ),
        ({"lpf_hz": 0.0}, "lpf_hz", 0.0),
        ({"lpf_hz": 30000.0}, "lpf_hz", 30000.0),
        ({"low_hz": 0.0}, "low_hz", 0.0),
        ({"high_hz": NYQUIST_HZ}, "high_hz", NYQUIST_HZ),
        ({"low_mid_q": 0.0}, "low_mid_q", 0.0),
        ({"ratio": 0.5}, "ratio", 0.5),
        ({"attack_ms": 0.0}, "attack_ms", 0.0),
        ({"release_ms": -10.0}, "release_ms", -10.0),
        ({"knee_db": -1.0}, "knee_db", -1.0),
        ({"warmth": math.nan}, "warmth", math.nan),
        ({"mix": 1.5}, "mix", 1.5),
    ],
)
def test_console_strip_validation(
    kwargs: dict[str, float], param: str, bad_val: float
) -> None:
    sine = _sine()
    with pytest.raises(ValueError) as exc_info:
        console_strip(sine, **kwargs)
    _assert_validation_error(exc_info, param, bad_val)


def test_console_strip_valid_defaults_and_boundaries() -> None:
    sine = _sine()
    out = console_strip(sine)
    assert np.all(np.isfinite(out.data))
    # hpf_hz=0.0 bypass, ratio=1.0 unity, knee_db=0.0 hard knee are all valid
    out_edge = console_strip(sine, hpf_hz=0.0, lpf_hz=23999.0, ratio=1.0, knee_db=0.0)
    assert np.all(np.isfinite(out_edge.data))


# ------------------------------------------------------------------ 3. saturation & analog_saturate


@pytest.mark.parametrize("bad_drive", [-100.0, 100.0, 1000.0, *NON_FINITE])
def test_multiband_saturator_and_analog_saturate_drive_validation(
    bad_drive: float,
) -> None:
    sine = _sine()
    with pytest.raises(ValueError) as exc_info:
        multiband_saturator(sine, drive_db=bad_drive)
    _assert_validation_error(exc_info, "drive_db", bad_drive)

    with pytest.raises(ValueError) as exc_info:
        _oversampled_saturate_bands(
            [sine.data], style="tube", drive_db=bad_drive, oversample=2, auto_gain=True
        )
    _assert_validation_error(exc_info, "drive_db", bad_drive)

    with pytest.raises(ValueError) as exc_info:
        analog_saturate(sine, drive_db=bad_drive)
    _assert_validation_error(exc_info, "drive_db", bad_drive)


@pytest.mark.parametrize("bad_os", [0, -2, 9, 2.5, True, math.nan])
def test_multiband_saturator_oversample_validation(bad_os: object) -> None:
    sine = _sine()
    with pytest.raises(ValueError) as exc_info:
        multiband_saturator(sine, oversample=bad_os)  # type: ignore[arg-type]
    _assert_validation_error(exc_info, "oversample", bad_os)

    with pytest.raises(ValueError) as exc_info:
        _oversampled_saturate_bands(
            [sine.data],
            style="tube",
            drive_db=6.0,
            oversample=bad_os,
            auto_gain=True,  # type: ignore[arg-type]
        )
    _assert_validation_error(exc_info, "oversample", bad_os)


def test_saturation_valid_defaults() -> None:
    sine = _sine()
    assert np.all(np.isfinite(multiband_saturator(sine).data))
    assert np.all(np.isfinite(analog_saturate(sine).data))


# ------------------------------------------------------------------ 4. sidechain_duck


@pytest.mark.parametrize(
    ("kwargs", "param", "bad_val"),
    [
        ({"ratio": 0.0}, "ratio", 0.0),
        ({"ratio": 0.99}, "ratio", 0.99),
        ({"ratio": -4.0}, "ratio", -4.0),
        ({"ratio": math.nan}, "ratio", math.nan),
        ({"ratio": math.inf}, "ratio", math.inf),
        ({"threshold_db": math.nan}, "threshold_db", math.nan),
        ({"threshold_db": math.inf}, "threshold_db", math.inf),
        ({"threshold_db": 1000.0}, "threshold_db", 1000.0),
        ({"attack_ms": 0.0}, "attack_ms", 0.0),
        ({"attack_ms": -1.0}, "attack_ms", -1.0),
        ({"release_ms": 0.0}, "release_ms", 0.0),
        ({"release_ms": math.nan}, "release_ms", math.nan),
    ],
)
def test_sidechain_duck_validation(
    kwargs: dict[str, float], param: str, bad_val: float
) -> None:
    sine = _sine()
    with pytest.raises(ValueError) as exc_info:
        sidechain_duck(sine, sine, **kwargs)
    _assert_validation_error(exc_info, param, bad_val)


def test_sidechain_duck_valid_defaults_and_ratio_one() -> None:
    sine = _sine()
    out = sidechain_duck(sine, sine, ratio=1.0)
    assert np.all(np.isfinite(out.data))


# ------------------------------------------------------------------ 5. convolve_reverb & ping_pong_delay


@pytest.mark.parametrize("bad_lp", [-10.0, 0.0, NYQUIST_HZ, 30000.0, *NON_FINITE])
def test_reverb_and_ping_pong_lp_hz_validation(bad_lp: float) -> None:
    sine = _sine()
    with pytest.raises(ValueError) as exc_info:
        convolve_reverb(sine, lp_hz=bad_lp)
    _assert_validation_error(exc_info, "lp_hz", bad_lp)

    with pytest.raises(ValueError) as exc_info:
        ping_pong_delay(sine, lp_hz=bad_lp)
    _assert_validation_error(exc_info, "lp_hz", bad_lp)


@pytest.mark.parametrize("bad_hp", [-10.0, NYQUIST_HZ, 30000.0, *NON_FINITE])
def test_reverb_and_ping_pong_hp_hz_validation(bad_hp: float) -> None:
    sine = _sine()
    with pytest.raises(ValueError) as exc_info:
        convolve_reverb(sine, hp_hz=bad_hp)
    _assert_validation_error(exc_info, "hp_hz", bad_hp)

    with pytest.raises(ValueError) as exc_info:
        ping_pong_delay(sine, hp_hz=bad_hp)
    _assert_validation_error(exc_info, "hp_hz", bad_hp)


def test_reverb_and_ping_pong_valid_defaults_and_hp_zero_bypass() -> None:
    sine = _sine()
    assert np.all(np.isfinite(convolve_reverb(sine, hp_hz=0.0, lp_hz=20000.0).data))
    assert np.all(np.isfinite(ping_pong_delay(sine, hp_hz=0.0, lp_hz=20000.0).data))


# ------------------------------------------------------------------ 6. note_value_to_seconds & trance_gate


@pytest.mark.parametrize("bad_bpm", [0.0, -120.0, *NON_FINITE])
def test_tempo_synced_bpm_validation(bad_bpm: float) -> None:
    sine = _sine()
    with pytest.raises(ValueError) as exc_info:
        note_value_to_seconds("4n", bad_bpm)
    _assert_validation_error(exc_info, "bpm", bad_bpm)

    with pytest.raises(ValueError) as exc_info:
        trance_gate(sine, bpm=bad_bpm)
    _assert_validation_error(exc_info, "bpm", bad_bpm)

    with pytest.raises(ValueError) as exc_info:
        auto_pan(sine, bpm=bad_bpm)
    _assert_validation_error(exc_info, "bpm", bad_bpm)


def test_tempo_synced_valid_defaults() -> None:
    sine = _sine()
    assert note_value_to_seconds("4n", 120.0) == pytest.approx(0.5)
    assert np.all(np.isfinite(trance_gate(sine, bpm=120.0).data))
    assert np.all(np.isfinite(auto_pan(sine, bpm=120.0).data))
