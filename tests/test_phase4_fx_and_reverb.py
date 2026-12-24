"""Comprehensive tests for Phase 4 FX solutions: #16, #17, #19, #23, and #26."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.creative_media import (
    auto_wah,
    bbd_delay,
    granular_delay,
    octaver,
    reverse_delay,
    step_filter,
    stompbox_drive,
    tape_machine,
    vinyl_emulator,
    wah_wah,
)
from vibewhl.fx.dynamics import adaptive_maximizer, upward_compressor
from vibewhl.fx.effect_rack import (
    AudioEffectRack,
    EffectChain,
    MacroBinding,
    normalize_fx_chain,
)
from vibewhl.fx.linear_eq import extract_match_eq_profile, match_eq
from vibewhl.fx.master import master_bus
from vibewhl.fx.modular import phase_align
from vibewhl.fx.presets import build_fx_chain_from_preset, preset_from_fx_chain
from vibewhl.fx.restoration import de_breath, de_clip
from vibewhl.fx.studio_chains import get_track_chain
from vibewhl.fx.studio_reverb import gated_reverb, spring_reverb, studio_reverb


def _make_test_signal(
    seconds: float = 0.5, freq_hz: float = 220.0, sr: int = SAMPLE_RATE
) -> AudioBuffer:
    n = round(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    l = 0.35 * np.sin(2.0 * np.pi * freq_hz * t) + 0.15 * np.sin(
        2.0 * np.pi * freq_hz * 3.0 * t
    )
    r = 0.35 * np.sin(2.0 * np.pi * freq_hz * t + 0.25) + 0.15 * np.sin(
        2.0 * np.pi * freq_hz * 2.0 * t
    )
    # Add an initial transient burst for dynamics/reverb tests
    env = np.ones(n, dtype=np.float64)
    env[: min(n, int(0.05 * sr))] = 1.4
    env[int(0.3 * sr) :] *= 0.25
    data = np.vstack([l * env, r * env]).astype(np.float32)
    return AudioBuffer(data, sr)


# ---------------------------------------------------------------------------
# #16: AudioEffectRack clone/overrides/normalize + Match EQ profile extraction
# ---------------------------------------------------------------------------


def test_effect_rack_clone_with_overrides_and_normalize() -> None:
    rack = AudioEffectRack(
        [
            EffectChain(name="dry", fx=FXChain().gain(0.0)),
            EffectChain(name="wet", fx=FXChain().lowpass(2500.0)),
        ],
        macros={"macro_1": 0.2},
        macro_bindings=[
            MacroBinding(
                macro="macro_1", target="wet.gain_db", min_value=-12.0, max_value=0.0
            )
        ],
    )
    cloned = rack.with_overrides({"macro_1": 0.9, "chain_selector": 64.0})
    assert rack.macros["macro_1"] == pytest.approx(0.2)
    assert cloned.macros["macro_1"] == pytest.approx(0.9)
    assert cloned.chain_selector == pytest.approx(64.0)

    wrapped = normalize_fx_chain(rack)
    assert isinstance(wrapped, FXChain)
    out = wrapped.process(_make_test_signal(0.25))
    assert np.isfinite(out.data).all()
    assert float(np.max(np.abs(out.data))) > 0.01


def test_match_eq_extract_spectral_profile_and_chain_preset() -> None:
    src = _make_test_signal(0.5, freq_hz=180.0)
    ref = _make_test_signal(0.5, freq_hz=1200.0)
    profile = extract_match_eq_profile(ref)
    assert len(profile["third_octave_centers_hz"]) == 31
    assert len(profile["third_octave_mean_db"]) == 31

    matched = match_eq(src, reference=ref, amount=0.75)
    assert matched.data.shape == src.data.shape
    assert np.isfinite(matched.data).all()
    assert not np.allclose(matched.data, src.data)

    chain = FXChain().match_eq(reference=profile, amount=0.6)
    preset = preset_from_fx_chain(chain, name="match_eq_test")
    rebuilt = build_fx_chain_from_preset(preset)
    out = rebuilt.process(src)
    assert np.isfinite(out.data).all()


# ---------------------------------------------------------------------------
# #17: Studio Reverb, Spring Reverb, Gated Reverb
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", ["room", "chamber", "hall", "plate", "cathedral", "ambient"]
)
def test_studio_reverb_algorithms_and_preset_roundtrip(mode: str) -> None:
    buf = _make_test_signal(0.3, freq_hz=330.0)
    out = studio_reverb(buf, mode=mode, rt60_sec=1.2, mix=0.4, width=1.1)
    assert out.data.shape == buf.data.shape
    assert np.isfinite(out.data).all()
    assert not np.allclose(out.data, buf.data)

    chain = FXChain().studio_reverb(mode=mode, rt60_sec=1.0, mix=0.35)
    rebuilt = build_fx_chain_from_preset(
        preset_from_fx_chain(chain, name=f"rev_{mode}")
    )
    out2 = rebuilt.process(buf)
    assert np.allclose(out2.data, chain.process(buf).data, atol=1e-4)


def test_spring_and_gated_reverb() -> None:
    buf = _make_test_signal(0.35, freq_hz=440.0)
    spr = spring_reverb(buf, tension=0.6, drip=0.5, mix=0.4)
    gat = gated_reverb(buf, gate_ms=120.0, release_ms=40.0, mix=0.45)
    for out in (spr, gat):
        assert out.data.shape == buf.data.shape
        assert np.isfinite(out.data).all()
        assert not np.allclose(out.data, buf.data)


# ---------------------------------------------------------------------------
# #19: Compressor character models, Upward Compressor, Adaptive Maximizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["clean", "vca_glue", "fet", "opto", "vari_mu"])
def test_compressor_character_models(model: str) -> None:
    buf = _make_test_signal(0.35, freq_hz=200.0)
    out = FXChain().compressor(threshold_db=-18.0, ratio=4.0, model=model).process(buf)
    assert out.data.shape == buf.data.shape
    assert np.isfinite(out.data).all()


def test_upward_compressor_and_adaptive_maximizer_and_master_bus() -> None:
    buf = _make_test_signal(0.6, freq_hz=220.0)
    up = upward_compressor(buf, threshold_db=-18.0, ratio=2.5, max_boost_db=8.0)
    # Quiet tail should be boosted relative to input
    tail_in = float(np.sqrt(np.mean(buf.data[:, int(0.35 * SAMPLE_RATE) :] ** 2)))
    tail_up = float(np.sqrt(np.mean(up.data[:, int(0.35 * SAMPLE_RATE) :] ** 2)))
    assert tail_up > tail_in * 1.01

    mx = adaptive_maximizer(
        buf, ceiling_db=-1.0, character="punchy", transient_emphasis=0.3
    )
    assert np.isfinite(mx.data).all()
    assert float(np.max(np.abs(mx.data))) <= 1.02

    # Master bus with maximizer backend respects ADR 0003 ceiling <= -1.0 dBTP
    mb = master_bus(
        buf, target_lufs=-14.0, ceiling_dbtp=-1.0, limiter_backend="maximizer"
    )
    assert np.isfinite(mb.data).all()
    assert float(np.max(np.abs(mb.data))) <= 10.0 ** (-0.95 / 20.0)


# ---------------------------------------------------------------------------
# #23: Restoration Suite (de_clip, de_breath, phase_align, vocal_cleanup, field_restore)
# ---------------------------------------------------------------------------


def test_restoration_de_clip_de_breath_phase_align_and_chains() -> None:
    buf = _make_test_signal(0.4, freq_hz=260.0)
    # Clip signal hard at +/- 0.35
    clipped = AudioBuffer(
        np.clip(buf.data * 2.0, -0.35, 0.35).astype(np.float32), SAMPLE_RATE
    )
    repaired = de_clip(clipped, threshold=0.34)
    assert np.isfinite(repaired.data).all()
    assert repaired.data.shape == clipped.data.shape

    debreathed = de_breath(buf, threshold_db=-24.0, reduction_db=10.0)
    assert np.isfinite(debreathed.data).all()

    # Phase align a 12-sample delayed signal back to its reference
    mono = buf.data[0]
    delayed = np.roll(mono, 12)
    ref_buf = AudioBuffer(np.vstack([mono, mono]).astype(np.float32), SAMPLE_RATE)
    delayed_buf = AudioBuffer(
        np.vstack([delayed, delayed]).astype(np.float32), SAMPLE_RATE
    )
    aligned = phase_align(delayed_buf, reference=ref_buf, max_shift_ms=2.0)
    corr_before = float(
        np.corrcoef(ref_buf.data[0, 64:-64], delayed_buf.data[0, 64:-64])[0, 1]
    )
    corr_after = float(
        np.corrcoef(ref_buf.data[0, 64:-64], aligned.data[0, 64:-64])[0, 1]
    )
    assert corr_after > corr_before

    vc_out = get_track_chain("vocal_cleanup").process(buf)
    fr_out = get_track_chain("field_restore").process(buf)
    assert np.isfinite(vc_out.data).all() and np.isfinite(fr_out.data).all()


# ---------------------------------------------------------------------------
# #26: 10 Creative & Media FX
# ---------------------------------------------------------------------------


def test_all_10_creative_media_fx_and_chain_presets() -> None:
    buf = _make_test_signal(0.35, freq_hz=220.0)
    outputs = [
        auto_wah(buf, mode="bandpass", min_hz=300.0, max_hz=2200.0),
        bbd_delay(buf, delay_ms=80.0, feedback=0.4, mix=0.45),
        granular_delay(buf, delay_ms=60.0, pitch_semitones=7.0, mix=0.5),
        octaver(buf, sub1_level=0.6, up1_level=0.3, mix=0.5),
        reverse_delay(buf, delay_ms=100.0, feedback=0.3, mix=0.5),
        step_filter(buf, bpm=120.0, steps=(0.2, 0.6, 0.9, 0.4), mix=0.7),
        stompbox_drive(buf, model="overdrive", drive=0.6, mix=0.8),
        tape_machine(buf, drive=0.4, flutter_depth=0.25, hiss_db=-60.0),
        vinyl_emulator(buf, crackle=0.3, warp_depth=0.25, wear=0.35),
        wah_wah(buf, position=0.5, resonance=4.0, mix=0.8),
    ]
    for out in outputs:
        assert out.data.shape == buf.data.shape
        assert np.isfinite(out.data).all()
        assert float(np.max(np.abs(out.data))) > 0.01

    chain = (
        FXChain()
        .auto_wah(min_hz=300.0, max_hz=2400.0)
        .stompbox_drive(model="distortion", drive=0.5)
        .tape_machine(drive=0.3)
        .vinyl_emulator(crackle=0.2)
    )
    rebuilt = build_fx_chain_from_preset(
        preset_from_fx_chain(chain, name="creative_test")
    )
    assert np.isfinite(rebuilt.process(buf).data).all()
