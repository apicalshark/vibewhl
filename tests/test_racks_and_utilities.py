"""Tests for FrequencySplitFX, MidSideFX, mid_side_eq, multiband_imager, haas_delay, channel_utility."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer, FXChain
from vibewhl.core.catalog import effect_catalog
from vibewhl.fx.racks import (
    FrequencySplitFX,
    MidSideFX,
    channel_utility,
    haas_delay,
    mid_side_eq,
    multiband_imager,
)


def _sine(freq_hz: float, duration_sec: float = 0.5, amp: float = 0.3) -> np.ndarray:
    n = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    return amp * np.sin(2.0 * np.pi * freq_hz * t)


def _stereo_noise(
    duration_sec: float = 1.0, seed: int = 42, amp: float = 0.25
) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    n = int(SAMPLE_RATE * duration_sec)
    data = rng.standard_normal((2, n)).astype(np.float32) * amp
    return AudioBuffer(data)


def _assert_canonical(buf: AudioBuffer, expected_samples: int) -> None:
    assert isinstance(buf, AudioBuffer)
    assert buf.shape == (2, expected_samples)
    assert buf.data.dtype == np.float32
    assert buf.sample_rate == SAMPLE_RATE
    assert np.all(np.isfinite(buf.data))


def _band_rms(signal_1d: np.ndarray, low_hz: float, high_hz: float) -> float:
    spec = np.fft.rfft(signal_1d.astype(np.float64))
    freqs = np.fft.rfftfreq(len(signal_1d), 1.0 / float(SAMPLE_RATE))
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    return float(np.sqrt(np.mean(np.abs(spec[mask]) ** 2)))


# ---------------------------------------------------------------------------
# FrequencySplitFX & FXChain.frequency_split
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "crossovers",
    [
        [300.0],
        [140.0, 3500.0],
        [120.0, 800.0, 4500.0],
    ],
)
@pytest.mark.parametrize("linear_phase", [False, True])
def test_frequency_split_identity_flatness_within_0_1_db(
    crossovers: list[float], linear_phase: bool
) -> None:
    """2-, 3-, and 4-band identity summation must stay within 0.1 dB magnitude flatness."""
    # Use a broadband multi-sine test signal across 50 Hz .. 16 kHz (steady-state periodic)
    n = SAMPLE_RATE  # 1.0 s -> integer Hz bins
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    test_freqs = [
        60.0,
        120.0,
        140.0,
        300.0,
        500.0,
        800.0,
        1500.0,
        3500.0,
        4500.0,
        8000.0,
        14000.0,
    ]
    sig = sum(0.05 * np.sin(2.0 * np.pi * f * t) for f in test_freqs)
    buf = AudioBuffer(np.vstack([sig, sig]).astype(np.float32))

    num_bands = len(crossovers) + 1
    rack = FrequencySplitFX(
        crossovers,
        [FXChain() for _ in range(num_bands)],
        linear_phase=linear_phase,
    )
    out = rack.process(buf)
    _assert_canonical(out, n)

    # Measure steady-state second half to avoid IIR startup transient at t=0.
    start = n // 2
    in_spec = np.abs(np.fft.rfft(buf.data[0, start:].astype(np.float64)))
    out_spec = np.abs(np.fft.rfft(out.data[0, start:].astype(np.float64)))
    freqs = np.fft.rfftfreq(n - start, 1.0 / float(SAMPLE_RATE))

    for f in test_freqs:
        idx = int(np.argmin(np.abs(freqs - f)))
        err_db = abs(
            20.0 * np.log10(max(out_spec[idx], 1e-12) / max(in_spec[idx], 1e-12))
        )
        assert err_db <= 0.1, (
            f"Magnitude error {err_db:.4f} dB at {f} Hz "
            f"(crossovers={crossovers}, linear_phase={linear_phase})"
        )


def test_frequency_split_per_band_chains_weights_mute_solo_and_descriptor() -> None:
    n = SAMPLE_RATE // 2
    low = _sine(70.0, 0.5, 0.3)
    mid = _sine(1000.0, 0.5, 0.3)
    high = _sine(8000.0, 0.5, 0.3)
    buf = AudioBuffer(
        np.vstack([low + mid + high, low + mid + high]).astype(np.float32)
    )

    # Mute low band and boost high band via FXChain.frequency_split (class call)
    chain = FXChain.frequency_split(
        [200.0, 3000.0],
        [None, None, FXChain().gain(6.0)],
        mutes=[True, False, False],
    )
    assert chain[0].name == "frequency_split"
    assert isinstance(chain[0].processor, FrequencySplitFX)
    out = chain.process(buf)
    _assert_canonical(out, n)
    assert _band_rms(out.data[0], 50.0, 100.0) < 0.05 * _band_rms(
        buf.data[0], 50.0, 100.0
    )
    assert _band_rms(out.data[0], 7000.0, 9000.0) > 1.8 * _band_rms(
        buf.data[0], 7000.0, 9000.0
    )

    # Solo mid band only (instance call)
    solo_chain = FXChain().frequency_split(
        [200.0, 3000.0],
        solos=[False, True, False],
    )
    solo_out = solo_chain.process(buf)
    assert _band_rms(solo_out.data[0], 800.0, 1200.0) > 0.8 * _band_rms(
        buf.data[0], 800.0, 1200.0
    )
    assert _band_rms(solo_out.data[0], 50.0, 100.0) < 0.05 * _band_rms(
        buf.data[0], 50.0, 100.0
    )
    assert _band_rms(solo_out.data[0], 7000.0, 9000.0) < 0.05 * _band_rms(
        buf.data[0], 7000.0, 9000.0
    )

    # Weights, enabled=False, and mix=0.0
    weighted = FrequencySplitFX([500.0], weights=[0.0, 1.0])
    w_out = weighted.process(buf)
    assert _band_rms(w_out.data[0], 50.0, 100.0) < 0.05 * _band_rms(
        buf.data[0], 50.0, 100.0
    )

    bypassed = FXChain.frequency_split([500.0], weights=[0.0, 0.0], enabled=False)
    assert np.array_equal(bypassed.process(buf).data, buf.data)

    dry_mix = FXChain.frequency_split([500.0], weights=[0.0, 0.0], mix=0.0)
    assert np.array_equal(dry_mix.process(buf).data, buf.data)

    # Empty buffer returns silence(0)
    empty = FrequencySplitFX([500.0]).process(AudioBuffer.silence(0))
    _assert_canonical(empty, 0)


def test_frequency_split_validation_errors() -> None:
    with pytest.raises(ValueError, match="at least one"):
        FrequencySplitFX([])
    with pytest.raises(ValueError, match="outside the valid range"):
        FrequencySplitFX([20.0])
    with pytest.raises(ValueError, match="outside the valid range"):
        FrequencySplitFX([20000.0])
    with pytest.raises(ValueError, match="outside the valid range"):
        FrequencySplitFX([float("nan")])
    with pytest.raises(ValueError, match="strictly ascending"):
        FrequencySplitFX([500.0, 500.0])
    with pytest.raises(ValueError, match="strictly ascending"):
        FrequencySplitFX([1000.0, 200.0])
    with pytest.raises(ValueError, match="expected 3 band chains"):
        FrequencySplitFX([200.0, 2000.0], [None, None])
    with pytest.raises(ValueError, match="expected 2 weights"):
        FrequencySplitFX([200.0], weights=[1.0])
    with pytest.raises(ValueError, match="expected 2 mute flags"):
        FrequencySplitFX([200.0], mutes=[False])
    with pytest.raises(ValueError, match="expected 2 solo flags"):
        FrequencySplitFX([200.0], solos=[True])


# ---------------------------------------------------------------------------
# MidSideFX & FXChain.mid_side
# ---------------------------------------------------------------------------


def test_mid_side_identity_reconstruction_within_1e_5() -> None:
    buf = _stereo_noise(0.5, seed=7)

    for rack in (
        MidSideFX(),
        MidSideFX(FXChain(), FXChain()),
        FXChain.mid_side(None, None),
        FXChain().mid_side(FXChain(), FXChain()),
    ):
        out = rack.process(buf)
        _assert_canonical(out, buf.num_samples)
        max_err = float(np.max(np.abs(out.data - buf.data)))
        assert max_err < 1e-5, f"MidSide identity max error {max_err} >= 1e-5"


def test_mid_side_independent_processing_and_controls() -> None:
    mid_sig = _sine(440.0, 0.25, 0.3)
    side_sig = _sine(1760.0, 0.25, 0.3)
    # Construct stereo where L = (M + S)/sqrt(2), R = (M - S)/sqrt(2)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    buf = AudioBuffer(
        np.vstack(
            [(mid_sig + side_sig) * inv_sqrt2, (mid_sig - side_sig) * inv_sqrt2]
        ).astype(np.float32)
    )

    # Zero out Side channel completely -> should recover pure Mid (L == R)
    kill_side = FXChain.mid_side(None, lambda b: AudioBuffer.silence(b.num_samples))
    assert kill_side[0].name == "mid_side"
    assert isinstance(kill_side[0].processor, MidSideFX)
    out = kill_side.process(buf)
    _assert_canonical(out, buf.num_samples)
    assert np.allclose(out.data[0], out.data[1], atol=1e-5)
    expected_mid_lr = (mid_sig * inv_sqrt2).astype(np.float32)
    assert np.allclose(out.data[0], expected_mid_lr, atol=1e-5)

    # Zero out Mid channel completely -> should recover pure Side (L == -R)
    kill_mid = FXChain().mid_side(lambda b: AudioBuffer.silence(b.num_samples), None)
    out_side = kill_mid.process(buf)
    assert np.allclose(out_side.data[0], -out_side.data[1], atol=1e-5)
    expected_side_l = (side_sig * inv_sqrt2).astype(np.float32)
    assert np.allclose(out_side.data[0], expected_side_l, atol=1e-5)

    # Enabled=False and mix=0.0 bypass bit-identically
    assert np.array_equal(
        FXChain.mid_side(side_gain_db=-24.0, enabled=False).process(buf).data, buf.data
    )
    assert np.array_equal(
        FXChain.mid_side(side_gain_db=-24.0, mix=0.0).process(buf).data, buf.data
    )

    # Empty buffer returns silence(0)
    _assert_canonical(MidSideFX().process(AudioBuffer.silence(0)), 0)


# ---------------------------------------------------------------------------
# FXChain.mid_side_eq
# ---------------------------------------------------------------------------


def test_mid_side_eq_independent_mid_and_side_filtering() -> None:
    buf = _stereo_noise(1.0, seed=19)
    chain = FXChain().mid_side_eq(
        mid_peak_hz=2000.0,
        mid_peak_db=6.0,
        mid_peak_q=1.2,
        side_hp_hz=300.0,
        side_high_hz=6000.0,
        side_high_db=4.0,
    )
    out = chain.process(buf)
    _assert_canonical(out, buf.num_samples)

    in_mid = 0.5 * (buf.data[0] + buf.data[1])
    in_side = 0.5 * (buf.data[0] - buf.data[1])
    out_mid = 0.5 * (out.data[0] + out.data[1])
    out_side = 0.5 * (out.data[0] - out.data[1])

    # Side lows below 120 Hz are attenuated by side_hp_hz=300 Hz, while Mid lows stay intact
    assert _band_rms(out_side, 30.0, 120.0) < 0.35 * _band_rms(in_side, 30.0, 120.0)
    assert (
        abs(_band_rms(out_mid, 30.0, 120.0) / _band_rms(in_mid, 30.0, 120.0) - 1.0)
        < 0.15
    )

    # Mid presence around 2 kHz is boosted, Side highs above 8 kHz are boosted
    assert _band_rms(out_mid, 1700.0, 2300.0) > 1.4 * _band_rms(in_mid, 1700.0, 2300.0)
    assert _band_rms(out_side, 8000.0, 14000.0) > 1.3 * _band_rms(
        in_side, 8000.0, 14000.0
    )

    # Neutral mid_side_eq reconstructs original
    neutral = mid_side_eq(buf)
    assert np.max(np.abs(neutral.data - buf.data)) < 1e-5

    # Empty buffer and stage bypass
    _assert_canonical(mid_side_eq(AudioBuffer.silence(0)), 0)
    assert np.array_equal(
        FXChain().mid_side_eq(side_hp_hz=500.0, enabled=False).process(buf).data,
        buf.data,
    )


# ---------------------------------------------------------------------------
# FXChain.multiband_imager
# ---------------------------------------------------------------------------


def test_multiband_imager_per_band_stereo_width() -> None:
    buf = _stereo_noise(1.0, seed=101)
    chain = FXChain().multiband_imager([140.0, 3500.0], [0.0, 1.0, 1.5])
    out = chain.process(buf)
    _assert_canonical(out, buf.num_samples)

    in_mid = 0.5 * (buf.data[0] + buf.data[1])
    in_side = 0.5 * (buf.data[0] - buf.data[1])
    out_mid = 0.5 * (out.data[0] + out.data[1])
    out_side = 0.5 * (out.data[0] - out.data[1])

    # Sub band (< 90 Hz) collapsed to mono -> side energy near zero
    low_side_ratio = _band_rms(out_side, 30.0, 90.0) / max(
        _band_rms(in_side, 30.0, 90.0), 1e-12
    )
    assert low_side_ratio < 0.08

    # Mid band (400..1800 Hz) width=1.0 -> side/mid ratio preserved
    in_mid_w = _band_rms(in_side, 400.0, 1800.0) / _band_rms(in_mid, 400.0, 1800.0)
    out_mid_w = _band_rms(out_side, 400.0, 1800.0) / _band_rms(out_mid, 400.0, 1800.0)
    assert abs(out_mid_w - in_mid_w) < 0.1

    # High band (6000..15000 Hz) width=1.5 -> side/mid ratio widened ~1.5x
    in_hi_w = _band_rms(in_side, 6000.0, 15000.0) / _band_rms(in_mid, 6000.0, 15000.0)
    out_hi_w = _band_rms(out_side, 6000.0, 15000.0) / _band_rms(
        out_mid, 6000.0, 15000.0
    )
    assert out_hi_w > 1.35 * in_hi_w

    # Linear phase mode + empty buffer + validation
    lp_out = multiband_imager(buf, [140.0, 3500.0], [0.0, 1.0, 1.35], linear_phase=True)
    _assert_canonical(lp_out, buf.num_samples)
    _assert_canonical(multiband_imager(AudioBuffer.silence(0)), 0)
    with pytest.raises(ValueError, match="expected 3 width values"):
        multiband_imager(buf, [140.0, 3500.0], [0.0, 1.0])


# ---------------------------------------------------------------------------
# FXChain.haas_delay
# ---------------------------------------------------------------------------


def test_haas_delay_integer_fractional_channels_and_mix() -> None:
    n = 4800
    impulse = np.zeros((2, n), dtype=np.float32)
    impulse[:, 100] = 1.0
    buf = AudioBuffer(impulse)

    # Exact integer delay: 10.0 ms = 480 samples on right channel
    out_r = FXChain().haas_delay(delay_ms=10.0, channel="right", mix=1.0).process(buf)
    _assert_canonical(out_r, n)
    assert np.array_equal(out_r.data[0], buf.data[0])
    assert np.argmax(out_r.data[1]) == 580
    assert abs(float(out_r.data[1, 580]) - 1.0) < 1e-6

    # Fractional delay: 0.15 ms = 7.2 samples on left channel -> split 0.8 at +7 and 0.2 at +8
    out_l = FXChain().haas_delay(delay_ms=0.15, channel="left", mix=1.0).process(buf)
    assert np.array_equal(out_l.data[1], buf.data[1])
    assert abs(float(out_l.data[0, 107]) - 0.8) < 1e-5
    assert abs(float(out_l.data[0, 108]) - 0.2) < 1e-5

    # Dry/wet mix=0.5 blends dry impulse at 100 and delayed impulse at 580
    out_half = haas_delay(buf, delay_ms=10.0, channel="right", mix=0.5)
    assert abs(float(out_half.data[1, 100]) - 0.5) < 1e-6
    assert abs(float(out_half.data[1, 580]) - 0.5) < 1e-6

    # Empty buffer & validation
    _assert_canonical(haas_delay(AudioBuffer.silence(0), delay_ms=12.0), 0)
    with pytest.raises(ValueError, match="delay_ms"):
        haas_delay(buf, delay_ms=0.05)
    with pytest.raises(ValueError, match="delay_ms"):
        haas_delay(buf, delay_ms=45.0)
    with pytest.raises(ValueError, match="channel"):
        haas_delay(buf, delay_ms=10.0, channel="center")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# FXChain.channel_utility
# ---------------------------------------------------------------------------


def test_channel_utility_dc_block_swap_phase_cancel_mono_and_gain() -> None:
    # 1. DC offset removal
    tone = _sine(200.0, 1.0, 0.25)
    dc_buf = AudioBuffer(np.vstack([tone + 0.3, tone - 0.2]).astype(np.float32))
    dc_out = FXChain().channel_utility(dc_block=True).process(dc_buf)
    _assert_canonical(dc_out, dc_buf.num_samples)
    # Second half is steady-state; DC mean must be removed while 200 Hz tone survives
    assert abs(float(np.mean(dc_out.data[0, SAMPLE_RATE // 2 :]))) < 1e-3
    assert abs(float(np.mean(dc_out.data[1, SAMPLE_RATE // 2 :]))) < 1e-3
    assert float(np.std(dc_out.data[0, SAMPLE_RATE // 2 :])) > 0.15

    # 2. L/R swap
    left = _sine(330.0, 0.1, 0.4).astype(np.float32)
    right = _sine(660.0, 0.1, 0.2).astype(np.float32)
    stereo = AudioBuffer(np.vstack([left, right]))
    swapped = FXChain().channel_utility(swap_lr=True).process(stereo)
    assert np.array_equal(swapped.data[0], right)
    assert np.array_equal(swapped.data[1], left)

    # 3. L/R phase inversion and phase cancellation on mono input
    mono_buf = AudioBuffer(np.vstack([left, left]))
    inv_r = FXChain().channel_utility(invert_right=True).process(mono_buf)
    assert np.allclose(inv_r.data[0] + inv_r.data[1], 0.0, atol=1e-6)

    cancelled = (
        FXChain().channel_utility(invert_right=True, mono=True).process(mono_buf)
    )
    assert np.max(np.abs(cancelled.data)) < 1e-6

    inv_l = channel_utility(mono_buf, invert_left=True)
    assert np.allclose(inv_l.data[0], -left, atol=1e-6)
    assert np.allclose(inv_l.data[1], left, atol=1e-6)

    # 4. Mono sum and stereo trim gain
    summed = FXChain().channel_utility(mono=True, gain_db=-6.0206).process(stereo)
    expected_mono = 0.5 * (left + right) * (10.0 ** (-6.0206 / 20.0))
    assert np.allclose(summed.data[0], expected_mono, atol=1e-5)
    assert np.allclose(summed.data[1], expected_mono, atol=1e-5)

    # 5. Empty buffer
    _assert_canonical(
        channel_utility(AudioBuffer.silence(0), dc_block=True, mono=True), 0
    )


# ---------------------------------------------------------------------------
# FXChain stage wrapper integration & catalog discovery
# ---------------------------------------------------------------------------


def test_new_stages_fxchain_stage_controls_and_catalog() -> None:
    buf = _stereo_noise(0.1, seed=5)

    # Parameter updates, bypass, and stage_mix via FXChain stage API
    chain = FXChain().haas_delay(delay_ms=5.0, mix=1.0).channel_utility(gain_db=0.0)
    chain.set_stage_param(0, "delay", 15.0)
    assert chain[0].get_param("delay_ms") == 15.0
    chain.set_stage_param(1, "gain", -6.0)
    assert chain[1].get_param("gain_db") == -6.0

    chain.set_enabled(0, False)
    chain.set_enabled(1, False)
    assert np.array_equal(chain.process(buf).data, buf.data)

    # stage_mix=0.0 bypasses stage cleanly
    mix_zero = FXChain().channel_utility(gain_db=-12.0, stage_mix=0.0)
    assert np.array_equal(mix_zero.process(buf).data, buf.data)

    # Catalog includes all 6 new stages
    cat = effect_catalog()
    for name in (
        "frequency_split",
        "mid_side",
        "mid_side_eq",
        "multiband_imager",
        "haas_delay",
        "channel_utility",
    ):
        assert name in cat, f"Missing {name} in effect_catalog()"


def test_frequency_split_property_validation_fluent_helpers_and_inspect() -> None:
    rack = FrequencySplitFX(
        [200.0, 2000.0],
        [FXChain().gain(-3.0), None, FXChain().gain(3.0)],
    )

    # Defensive copy on list properties prevents unvalidated in-place mutation
    leaked_xovers = rack.crossovers
    leaked_xovers[0] = 99999.0
    assert rack.crossovers == [200.0, 2000.0]

    # Invalid post-init mutations fail immediately
    with pytest.raises(ValueError, match="strictly ascending"):
        rack.crossovers = [2000.0, 200.0]
    with pytest.raises(ValueError, match="outside the valid range"):
        rack.crossovers = [10.0, 2000.0]
    with pytest.raises(ValueError, match="use set_crossovers"):
        rack.crossovers = [500.0]
    with pytest.raises(ValueError, match="expected 3 band chains"):
        rack.chains = [None, None]
    with pytest.raises(TypeError, match="not processible"):
        rack.chains = [None, 42, None]  # type: ignore[list-item]
    with pytest.raises(ValueError, match="expected 3 weights"):
        rack.weights = [1.0, 1.0]
    with pytest.raises(ValueError, match="weight must be finite"):
        rack.weights = [1.0, float("nan"), 1.0]
    with pytest.raises(ValueError, match="expected 3 mute flags"):
        rack.mutes = [False]
    with pytest.raises(ValueError, match="expected 3 solo flags"):
        rack.solos = [True, False]
    with pytest.raises(ValueError, match="width_oct"):
        rack.width_oct = 0.0
    with pytest.raises(ValueError, match="mix must be finite"):
        rack.mix = float("inf")

    # Fluent edit helpers work and return self
    assert (
        rack.set_crossovers([250.0, 3000.0])
        .set_band_chain(1, FXChain().gain(2.0))
        .set_band_weight(2, 0.5)
        .mute_band(0, True)
        .solo_band(1, True)
        is rack
    )
    assert rack.crossovers == [250.0, 3000.0]
    assert rack.weights == [1.0, 1.0, 0.5]
    assert rack.mutes == [True, False, False]
    assert rack.solos == [False, True, False]

    # Resizing bands via set_crossovers requires matching chains
    with pytest.raises(ValueError, match="requires passing matching chains"):
        rack.set_crossovers([500.0])
    rack.set_crossovers([500.0], chains=[FXChain().gain(-2.0), None])
    assert rack.num_bands == 2
    assert rack.crossovers == [500.0]
    assert rack.weights == [1.0, 1.0]
    assert rack.mutes == [False, False]
    assert rack.solos == [False, False]

    with pytest.raises(IndexError, match="Band index"):
        rack.mute_band(5)
    with pytest.raises(TypeError, match="Band index must be an int"):
        rack.solo_band(True)  # type: ignore[arg-type]

    # inspect() exposes structured band metadata
    info = rack.inspect()
    assert info["type"] == "FrequencySplitFX"
    assert info["crossovers"] == [500.0]
    assert info["num_bands"] == 2
    assert len(info["bands"]) == 2
    assert info["bands"][0]["low_hz"] is None
    assert info["bands"][0]["high_hz"] == 500.0
    assert isinstance(info["bands"][0]["chain"], list)
    assert info["bands"][1]["low_hz"] == 500.0
    assert info["bands"][1]["high_hz"] is None
    assert info["bands"][1]["chain"] is None

    # bypass() toggles enabled cleanly
    buf = _stereo_noise(0.1, seed=11)
    rack.bypass(True)
    assert rack.enabled is False
    assert np.array_equal(rack.process(buf).data, buf.data)
    rack.bypass(False)
    assert rack.enabled is True


def test_mid_side_property_validation_fluent_helpers_and_inspect() -> None:
    rack = MidSideFX()
    with pytest.raises(TypeError, match="not processible"):
        rack.mid_chain = 123
    with pytest.raises(TypeError, match="not processible"):
        rack.side_chain = "invalid"
    with pytest.raises(ValueError, match="mid_gain_db must be finite"):
        rack.mid_gain_db = float("nan")
    with pytest.raises(ValueError, match="side_gain_db must be finite"):
        rack.side_gain_db = float("-inf")
    with pytest.raises(ValueError, match="mix must be finite"):
        rack.mix = float("nan")

    assert (
        rack.set_mid_chain(FXChain().highpass(60.0))
        .set_side_chain(FXChain().gain(-3.0))
        .set_mid_gain_db(1.5)
        .set_side_gain_db(-2.0)
        .bypass(True)
        is rack
    )
    assert rack.enabled is False
    assert rack.mid_gain_db == pytest.approx(1.5)
    assert rack.side_gain_db == pytest.approx(-2.0)

    info = rack.inspect()
    assert info["type"] == "MidSideFX"
    assert info["enabled"] is False
    assert info["mid_gain_db"] == pytest.approx(1.5)
    assert info["side_gain_db"] == pytest.approx(-2.0)
    assert info["mid_chain"]["type"] == "FXChain"
    assert info["side_chain"]["type"] == "FXChain"
    assert info["mid_chain"]["stages"][0]["name"] == "highpass"
    assert info["side_chain"]["stages"][0]["name"] == "gain"

    buf = _stereo_noise(0.1, seed=13)
    assert np.array_equal(rack.process(buf).data, buf.data)
    rack.bypass(False)
    assert not np.array_equal(rack.process(buf).data, buf.data)
