"""Tests for canonical mix aliases, FXChain stage controls, shimmer rt60 floor, and reverb exports."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.modulation import LFO
from vibewhl.core.timeline import Timeline
from vibewhl.fx import (
    FXChain,
    analog_saturate,
    console_strip,
    convolve_reverb,
    mono_below_hz,
    ping_pong_delay,
    shimmer_reverb,
    supermassive_reverb,
)
from vibewhl.fx import reverb as reverb_mod
from vibewhl.fx.effects import dispersion, lomm


def _test_signal(
    duration_s: float = 0.25, freq_hz: float = 440.0, amp: float = 0.25
) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    left = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    right = (amp * np.sin(2.0 * np.pi * (freq_hz * 1.25) * t)).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


def _impulse_burst(duration_s: float = 1.5, burst_s: float = 0.05) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    n_burst = round(burst_s * SAMPLE_RATE)
    t = np.arange(n_burst, dtype=np.float32) / float(SAMPLE_RATE)
    env = np.hanning(n_burst).astype(np.float32)
    tone = (0.3 * env * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    data = np.zeros((2, n), dtype=np.float32)
    data[0, :n_burst] = tone
    data[1, :n_burst] = tone
    return AudioBuffer(data)


def test_console_strip_chain_mix_matches_standalone() -> None:
    dry = _test_signal(0.2)
    kwargs = {
        "low_db": 6.0,
        "high_db": -4.0,
        "threshold_db": -24.0,
        "ratio": 4.0,
        "warmth": 0.4,
    }

    chain_zero = FXChain().console_strip(**kwargs, mix=0.0).process(dry)
    standalone_zero = console_strip(dry, **kwargs, mix=0.0)
    assert np.array_equal(chain_zero.data, dry.data)
    assert np.array_equal(chain_zero.data, standalone_zero.data)

    chain_blend = FXChain().console_strip(**kwargs, mix=0.35).process(dry)
    standalone_blend = console_strip(dry, **kwargs, mix=0.35)
    assert np.allclose(chain_blend.data, standalone_blend.data, atol=1e-6)
    assert not np.array_equal(chain_blend.data, dry.data)


def test_canonical_mix_aliases_and_legacy_parity() -> None:
    dry = _test_signal(0.2)

    # convolve_reverb
    assert np.array_equal(
        convolve_reverb(dry, preset="tight_room", mix=0.0).data, dry.data
    )
    conv_mix_1 = convolve_reverb(dry, preset="tight_room", mix=1.0)
    with pytest.warns(DeprecationWarning, match="mix"):
        conv_leg_1 = convolve_reverb(dry, preset="tight_room", wet=1.0, dry=0.0)
    assert np.allclose(conv_mix_1.data, conv_leg_1.data, atol=1e-6)
    conv_mix_half = convolve_reverb(dry, preset="tight_room", mix=0.35)
    with pytest.warns(DeprecationWarning, match="mix"):
        conv_leg_half = convolve_reverb(dry, preset="tight_room", wet=0.35, dry=0.65)
    assert np.allclose(conv_mix_half.data, conv_leg_half.data, atol=1e-6)
    # Out-of-range mix values are rejected eagerly by PR #58 validation
    with pytest.raises(ValueError, match="mix"):
        convolve_reverb(dry, preset="tight_room", mix=-0.5)
    with pytest.raises(ValueError, match="mix"):
        convolve_reverb(dry, preset="tight_room", mix=1.5)

    # FXChain.convolution_reverb
    assert np.array_equal(
        FXChain().convolution_reverb("tight_room", mix=0.0).process(dry).data, dry.data
    )
    assert np.allclose(
        FXChain().convolution_reverb("tight_room", mix=1.0).process(dry).data,
        conv_mix_1.data,
        atol=1e-6,
    )

    # shimmer_reverb & supermassive_reverb
    assert np.array_equal(shimmer_reverb(dry, rt60_sec=1.0, mix=0.0).data, dry.data)
    sh_mix_1 = shimmer_reverb(dry, rt60_sec=1.0, mix=1.0)
    with pytest.warns(DeprecationWarning, match="mix"):
        sh_leg_1 = shimmer_reverb(dry, rt60_sec=1.0, wet=1.0, dry=0.0)
    assert np.allclose(sh_mix_1.data, sh_leg_1.data, atol=1e-6)
    assert np.array_equal(
        supermassive_reverb(dry, rt60_sec=1.0, mix=0.0).data, dry.data
    )
    sm_mix_1 = supermassive_reverb(dry, rt60_sec=1.0, mix=1.0)
    with pytest.warns(DeprecationWarning, match="mix"):
        sm_leg_1 = supermassive_reverb(dry, rt60_sec=1.0, wet=1.0, dry=0.0)
    assert np.allclose(sm_mix_1.data, sm_leg_1.data, atol=1e-6)

    # FXChain.shimmer_reverb & FXChain.supermassive_reverb
    assert np.array_equal(
        FXChain().shimmer_reverb(rt60_sec=1.0, mix=0.0).process(dry).data, dry.data
    )
    assert np.allclose(
        FXChain().shimmer_reverb(rt60_sec=1.0, mix=1.0).process(dry).data,
        sh_mix_1.data,
        atol=1e-6,
    )
    assert np.array_equal(
        FXChain().supermassive_reverb(rt60_sec=1.0, mix=0.0).process(dry).data, dry.data
    )
    assert np.allclose(
        FXChain().supermassive_reverb(rt60_sec=1.0, mix=1.0).process(dry).data,
        sm_mix_1.data,
        atol=1e-6,
    )

    # FXChain.reverb
    rev_zero = FXChain().reverb(room_size=0.7, mix=0.0)
    assert rev_zero[0].processor.wet_level == pytest.approx(0.0)
    assert rev_zero[0].processor.dry_level == pytest.approx(1.0)
    assert np.array_equal(rev_zero.process(dry).data, dry.data)

    rev_one = FXChain().reverb(room_size=0.7, mix=1.0)
    assert rev_one[0].processor.wet_level == pytest.approx(1.0)
    assert rev_one[0].processor.dry_level == pytest.approx(0.0)
    with pytest.warns(DeprecationWarning, match="mix"):
        rev_leg_one = FXChain().reverb(room_size=0.7, wet_level=1.0, dry_level=0.0)
    assert np.allclose(
        rev_one.process(dry).data, rev_leg_one.process(dry).data, atol=1e-6
    )

    with pytest.raises(ValueError, match="mix"):
        FXChain().reverb(room_size=0.7, mix=2.0)

    # lomm & FXChain.lomm
    assert np.array_equal(lomm(dry, mix=0.0).data, dry.data)
    with pytest.warns(DeprecationWarning, match="mix"):
        lomm_leg_1 = lomm(dry, depth=1.0)
    assert np.allclose(lomm(dry, mix=1.0).data, lomm_leg_1.data, atol=1e-6)
    with pytest.warns(DeprecationWarning, match="mix"):
        lomm_leg_35 = lomm(dry, depth=0.35)
    assert np.allclose(lomm(dry, mix=0.35).data, lomm_leg_35.data, atol=1e-6)
    assert np.allclose(
        FXChain().lomm(mix=0.35).process(dry).data,
        lomm_leg_35.data,
        atol=1e-6,
    )

    # dispersion & FXChain.dispersion
    assert np.array_equal(dispersion(dry, mix=0.0).data, dry.data)
    with pytest.warns(DeprecationWarning, match="mix"):
        disp_leg_1 = dispersion(dry, amount=1.0)
    assert np.allclose(dispersion(dry, mix=1.0).data, disp_leg_1.data, atol=1e-6)
    with pytest.warns(DeprecationWarning, match="mix"):
        disp_leg_35 = dispersion(dry, amount=0.35)
    assert np.allclose(dispersion(dry, mix=0.35).data, disp_leg_35.data, atol=1e-6)
    assert np.allclose(
        FXChain().dispersion(mix=0.35).process(dry).data,
        disp_leg_35.data,
        atol=1e-6,
    )

    # Verify builders emit exactly 1 warning at construction time and 0 at process time
    for builder_call in (
        lambda: FXChain().convolution_reverb("tight_room", wet=0.35, dry=0.65),
        lambda: FXChain().shimmer_reverb(rt60_sec=1.0, wet=0.35, dry=0.65),
        lambda: FXChain().supermassive_reverb(rt60_sec=1.0, wet=0.35, dry=0.65),
        lambda: FXChain().lomm(depth=0.35),
        lambda: FXChain().dispersion(amount=0.35),
    ):
        with pytest.warns(DeprecationWarning, match="mix") as rec:
            chain = builder_call()
        assert len(rec) == 1
        with warnings.catch_warnings(record=True) as proc_caught:
            warnings.simplefilter("always", DeprecationWarning)
            _ = chain.process(dry)
        assert proc_caught == []


def test_mix_and_legacy_conflict_raises_value_error() -> None:
    dry = _test_signal(0.05)

    with pytest.raises(ValueError, match="mix"):
        convolve_reverb(dry, wet=0.28, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        convolve_reverb(dry, dry=1.0, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        shimmer_reverb(dry, wet=0.35, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        shimmer_reverb(dry, dry=1.0, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        supermassive_reverb(dry, wet=0.35, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        lomm(dry, depth=0.5, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        dispersion(dry, amount=0.7, mix=0.5)

    with pytest.raises(ValueError, match="mix"):
        FXChain().reverb(wet_level=0.25, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        FXChain().reverb(dry_level=0.85, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        FXChain().convolution_reverb(wet=0.28, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        FXChain().shimmer_reverb(wet=0.35, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        FXChain().supermassive_reverb(dry=1.0, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        FXChain().lomm(depth=0.5, mix=0.5)
    with pytest.raises(ValueError, match="mix"):
        FXChain().dispersion(amount=0.7, mix=0.5)


def test_fxchain_remove_reorder_bypass_and_modulation_sync() -> None:
    dry = _test_signal(0.2)
    tl = Timeline(bpm=120.0)
    lfo_a = LFO("sine", note="4n")
    lfo_b = LFO("triangle", note="8n")

    chain = (
        FXChain()
        .gain(0.0)
        .chorus(rate_hz=1.0, depth=0.3, mix=0.5)
        .peak_eq(1000.0, 6.0, q=1.0)
        .distortion(drive_db=12.0)
    )
    # Attach modulations to stage 0 (gain), stage 1 (chorus), stage 2 (peak_eq), stage 3 (distortion)
    chain.modulate_param("gain", "gain_db", lfo_a, depth=3.0, timeline=tl)
    chain.modulate_param("chorus", "mix", lfo_b, depth=0.2, timeline=tl)
    chain.modulate_param("peak_eq", "gain_db", lfo_a, depth=2.0, timeline=tl)
    chain.modulate_param("distortion", "drive_db", lfo_b, depth=4.0, timeline=tl)

    # Enable/disable stage fluent return & no phantom stages
    ret = chain.set_enabled("distortion", False)
    assert ret is chain
    assert len(chain) == 4
    assert chain.get_stage("distortion").enabled is False
    chain.set_enabled("distortion", True)
    assert chain.get_stage("distortion").enabled is True
    assert len(chain) == 4

    def _stage_idx(m: dict) -> int:
        st = m["stage"]
        return st if isinstance(st, int) else chain.stages.index(st)

    # Remove stage ("chorus" at index 1): returns removed FXStage, drops chorus modulation, shifts peak_eq (2->1) and distortion (3->2)
    ret = chain.remove_stage("chorus")
    assert ret.name == "chorus"
    assert [st.name for st in chain.stages] == ["gain", "peak_eq", "distortion"]
    mod_map = {(_stage_idx(m), m["param"]) for m in chain._param_modulations}
    assert mod_map == {(0, "gain_db"), (1, "gain_db"), (2, "drive_db")}

    # Reorder backward: move peak_eq (1) -> 0: [peak_eq(0), gain(1), distortion(2)]
    ret = chain.move_stage("peak_eq", 0)
    assert ret is chain
    assert [st.name for st in chain.stages] == ["peak_eq", "gain", "distortion"]
    mod_map = {(_stage_idx(m), m["param"]) for m in chain._param_modulations}
    assert mod_map == {(0, "gain_db"), (1, "gain_db"), (2, "drive_db")}
    # Verify modulation sources followed their stages (peak_eq has depth 2.0 at index 0, gain has depth 3.0 at index 1)
    depths_by_stage = {_stage_idx(m): m["depth"] for m in chain._param_modulations}
    assert depths_by_stage == {0: 2.0, 1: 3.0, 2: 4.0}

    # Reorder forward with negative index: move peak_eq (0) -> -1 (index 2): [gain(0), distortion(1), peak_eq(2)]
    chain.move_stage(0, -1)
    assert [st.name for st in chain.stages] == ["gain", "distortion", "peak_eq"]
    depths_by_stage = {_stage_idx(m): m["depth"] for m in chain._param_modulations}
    assert depths_by_stage == {0: 3.0, 1: 4.0, 2: 2.0}

    # Compiled curves and process execute cleanly without index errors
    curves = chain._compile_param_curves(None, tl, dry.num_samples)
    assert set(curves.keys()) == {0, 1, 2}
    out = chain.process(dry, timeline=tl)
    assert out.shape == dry.shape and np.all(np.isfinite(out.data))

    # Disabling all stages produces dry signal
    for i in range(len(chain)):
        chain.set_enabled(i, False)
    assert np.array_equal(chain.process(dry, timeline=tl).data, dry.data)

    # Error handling for out-of-range reorder index
    with pytest.raises(IndexError):
        chain.move_stage(0, 99)
    with pytest.raises(IndexError):
        chain.move_stage(0, -99)


def test_shimmer_reverb_honors_rt60_down_to_floor_and_warns_below() -> None:
    burst = _impulse_burst(duration_s=1.5, burst_s=0.05)

    # Explicit rt60_sec=1.0 should emit NO warning and render a noticeably shorter tail than 2.5s
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short_out = shimmer_reverb(burst, rt60_sec=1.0, mix=1.0, feedback=0.2)
    assert not any(issubclass(w.category, UserWarning) for w in caught)

    long_out = shimmer_reverb(burst, rt60_sec=4.0, mix=1.0, feedback=0.2)
    assert not np.allclose(short_out.data, long_out.data)
    # Tail energy in the last 0.4s should be strictly smaller for rt60_sec=1.0 than 4.0
    tail_start = int(1.1 * SAMPLE_RATE)
    short_tail_rms = float(np.sqrt(np.mean(short_out.data[:, tail_start:] ** 2)))
    long_tail_rms = float(np.sqrt(np.mean(long_out.data[:, tail_start:] ** 2)))
    assert short_tail_rms < long_tail_rms

    # Exact floor 0.5s should emit NO warning
    with warnings.catch_warnings(record=True) as caught_floor:
        warnings.simplefilter("always")
        floor_out = shimmer_reverb(burst, rt60_sec=0.5, mix=1.0, feedback=0.2)
    assert not any(issubclass(w.category, UserWarning) for w in caught_floor)

    # Below 0.5s emits UserWarning and clamps to 0.5s (matching exact floor render)
    with pytest.warns(UserWarning, match="0.5"):
        clamped_out = shimmer_reverb(burst, rt60_sec=0.2, mix=1.0, feedback=0.2)
    assert np.allclose(clamped_out.data, floor_out.data, atol=1e-6)


def test_reverb_cleanup_and_top_level_helper_exports() -> None:
    assert not hasattr(reverb_mod, "_grain_pitch_shift")

    assert mono_below_hz is reverb_mod.mono_below_hz
    assert ping_pong_delay is reverb_mod.ping_pong_delay
    assert analog_saturate is reverb_mod.analog_saturate

    dry = _test_signal(0.1)
    assert mono_below_hz(dry).shape == dry.shape
    assert ping_pong_delay(dry).shape == dry.shape
    assert analog_saturate(dry).shape == dry.shape
