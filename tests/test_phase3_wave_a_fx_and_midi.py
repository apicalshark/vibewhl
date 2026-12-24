"""Phase 3 Wave A tests: #32 Spatial, #33 Spectral, #34 AudioEffectRack, #35 MIDI FX, #37 Vocal."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import LFO
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent
from vibewhl.fx import (
    AudioEffectRack,
    EffectChain,
    FrequencySplitFX,
    FXChain,
    MacroBinding,
    MidSideFX,
    binaural_orbit,
    binaural_pan,
    ring_modulator,
    spatial_room,
    spectral_blur,
    spectral_freeze,
    spectral_gate,
    spectral_resonator,
    vocal_doubler,
    vocal_harmonizer,
)


def _rms(buf: AudioBuffer) -> float:
    return float(np.sqrt(np.mean(buf.data.astype(np.float64) ** 2)))


def _tone(
    freq_hz: float = 440.0, duration_sec: float = 0.5, amp: float = 0.4
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _vocal_like(freq_hz: float = 220.0, duration_sec: float = 0.6) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (
        0.35 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.22 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
        + 0.14 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t)
        + 0.08 * np.sin(2.0 * np.pi * 4.0 * freq_hz * t)
    ).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


# ---------------------------------------------------------------------------
# #32 — Spatial & Binaural 3D FX
# ---------------------------------------------------------------------------


def test_binaural_pan_itd_ild_and_mono_below() -> None:
    sig = _tone(1000.0, 0.25)
    right = binaural_pan(sig, azimuth_deg=90.0, elevation_deg=0.0, distance_m=1.0)
    left = binaural_pan(sig, azimuth_deg=-90.0, elevation_deg=0.0, distance_m=1.0)

    assert right.num_samples == sig.num_samples
    assert np.all(np.isfinite(right.data))
    # Right azimuth -> right channel louder than left channel (ILD)
    rms_r_right = float(np.sqrt(np.mean(right.data[1] ** 2)))
    rms_l_right = float(np.sqrt(np.mean(right.data[0] ** 2)))
    assert rms_r_right > rms_l_right * 1.15

    # Left azimuth -> mirror symmetry
    rms_l_left = float(np.sqrt(np.mean(left.data[0] ** 2)))
    rms_r_left = float(np.sqrt(np.mean(left.data[1] ** 2)))
    assert rms_l_left > rms_r_left * 1.15

    # Distance attenuation: farther source is quieter
    far = binaural_pan(sig, azimuth_deg=30.0, distance_m=8.0)
    near = binaural_pan(sig, azimuth_deg=30.0, distance_m=1.0)
    assert _rms(far) < _rms(near) * 0.5


def test_spatial_room_and_binaural_orbit_and_fxchain_modulate() -> None:
    sig = _tone(660.0, 0.3)
    room_out = spatial_room(sig, room_dims_m=(7.0, 5.0, 3.2), mix=0.8)
    assert room_out.num_samples == sig.num_samples
    assert np.all(np.isfinite(room_out.data))
    assert _rms(room_out) > 0.01

    orb = binaural_orbit(sig, rate_hz=2.0, radius_x_m=1.5, radius_y_m=1.5)
    assert orb.num_samples == sig.num_samples
    assert np.all(np.isfinite(orb.data))
    # Orbiting stereo signal should have non-zero L-R difference
    assert float(np.max(np.abs(orb.data[0] - orb.data[1]))) > 1e-3

    # FXChain.modulate_param fastpath for binaural_pan azimuth_deg
    chain = FXChain().binaural_pan(azimuth_deg=0.0)
    chain.modulate_param(
        0,
        "azimuth_deg",
        LFO(rate_hz=1.5, depth=1.0),
        base=0.0,
        depth=90.0,
    )
    mod_out = chain.process(sig)
    assert mod_out.num_samples == sig.num_samples
    assert np.all(np.isfinite(mod_out.data))
    assert float(np.max(np.abs(mod_out.data[0] - mod_out.data[1]))) > 1e-3


# ---------------------------------------------------------------------------
# #33 — Creative Spectral FX & Ring Modulator
# ---------------------------------------------------------------------------


def test_spectral_fx_and_ring_modulator() -> None:
    sig = _vocal_like(220.0, 0.4)
    # Impulse-like burst at start for freeze/blur
    burst_arr = sig.data.copy()
    burst_arr[:, sig.num_samples // 3 :] = 0.0
    burst = AudioBuffer(burst_arr)

    frozen = spectral_freeze(burst, position=0.1, phase_randomize=0.25, mix=1.0)
    assert frozen.num_samples == burst.num_samples
    assert np.all(np.isfinite(frozen.data))
    # Frozen signal sustains energy into the silent second half
    tail_rms = float(np.sqrt(np.mean(frozen.data[:, burst.num_samples // 2 :] ** 2)))
    assert tail_rms > 0.01

    blurred = spectral_blur(burst, time_blur=0.8, freq_blur=0.3)
    assert blurred.num_samples == burst.num_samples
    assert np.all(np.isfinite(blurred.data))

    res = spectral_resonator(sig, fundamental_hz=220.0, harmonics=8, resonance=0.85)
    assert res.num_samples == sig.num_samples
    assert np.all(np.isfinite(res.data))

    gated = spectral_gate(sig, threshold_db=-20.0, ratio=10.0)
    assert gated.num_samples == sig.num_samples
    assert np.all(np.isfinite(gated.data))

    rm = ring_modulator(sig, freq_hz=180.0, depth=1.0, stereo_phase_deg=90.0)
    assert rm.num_samples == sig.num_samples
    assert np.all(np.isfinite(rm.data))
    # 90 deg stereo carrier phase creates stereo decorrelation
    assert float(np.max(np.abs(rm.data[0] - rm.data[1]))) > 1e-3

    # FXChain integration
    chain = (
        FXChain()
        .spectral_blur(time_blur=0.3, mix=0.5)
        .spectral_resonator(fundamental_hz=220.0, mix=0.4)
        .spectral_gate(threshold_db=-45.0, mix=0.5)
        .ring_modulator(freq_hz=80.0, depth=0.5, mix=0.3)
    )
    out = chain.process(sig)
    assert out.num_samples == sig.num_samples
    assert np.all(np.isfinite(out.data))


# ---------------------------------------------------------------------------
# #34 — AudioEffectRack & Modular Rack Preset Serialization
# ---------------------------------------------------------------------------


def test_audio_effect_rack_macros_selector_and_preset_roundtrip() -> None:
    sig = _tone(330.0, 0.25)
    dry_chain = FXChain().gain(0.0)
    wet_chain = FXChain().lowpass(800.0).gain(3.0)
    rack = AudioEffectRack(
        chains=[
            EffectChain(
                name="dry",
                fx=dry_chain,
                selector_range=(0, 63),
                selector_fade=(0.0, 10.0),
            ),
            EffectChain(
                name="wet",
                fx=wet_chain,
                selector_range=(64, 127),
                selector_fade=(10.0, 0.0),
            ),
        ],
        post_fx=FXChain().gain(-1.0),
        macros={"macro_1": 0.0, "macro_2": 0.5},
        macro_bindings=[
            MacroBinding(
                macro="macro_1", target="chain_selector", min_value=0.0, max_value=127.0
            ),
            MacroBinding(
                macro="macro_2",
                target="wet.fx:lowpass:cutoff_hz",
                min_value=300.0,
                max_value=4000.0,
            ),
        ],
    )
    assert rack.validate() == []
    info = rack.inspect()
    assert info["type"] == "AudioEffectRack"
    assert len(info["chains"]) == 2

    out_a = rack.process(sig)
    rack.set_macro("macro_1", 1.0)
    out_b = rack.process(sig)
    assert out_a.num_samples == sig.num_samples
    assert not np.allclose(out_a.data, out_b.data, atol=1e-3)

    # Preset roundtrip
    preset = rack.to_preset(name="test_rack")
    assert preset.kind == "audio_effect_rack"
    restored = AudioEffectRack.from_preset(preset)
    out_b_restored = restored.process(sig)
    assert np.allclose(out_b.data, out_b_restored.data, atol=1e-4)

    # FXChain.effect_rack + modulate_param fastpath
    chain = FXChain().effect_rack(rack)
    chain.modulate_param(0, "macro_1", LFO(rate_hz=2.0, depth=1.0), base=0.5, depth=0.5)
    mod_out = chain.process(sig)
    assert mod_out.num_samples == sig.num_samples
    assert np.all(np.isfinite(mod_out.data))


def test_frequency_split_and_mid_side_preset_roundtrip() -> None:
    sig = _tone(440.0, 0.15)
    fsplit = FrequencySplitFX(
        crossovers=(300.0, 3000.0),
        chains=[FXChain().gain(1.0), FXChain().gain(-1.0), None],
    )
    p_fs = fsplit.to_preset("my_split")
    fsplit2 = FrequencySplitFX.from_preset(p_fs)
    assert np.allclose(fsplit.process(sig).data, fsplit2.process(sig).data, atol=1e-4)

    ms = MidSideFX(
        mid_chain=FXChain().gain(1.0),
        side_chain=FXChain().gain(-2.0),
        mid_gain_db=0.5,
        side_gain_db=-0.5,
    )
    p_ms = ms.to_preset("my_ms")
    ms2 = MidSideFX.from_preset(p_ms)
    assert np.allclose(ms.process(sig).data, ms2.process(sig).data, atol=1e-4)


# ---------------------------------------------------------------------------
# #35 — MIDI FX Built-in Stages (14 total)
# ---------------------------------------------------------------------------


def test_midi_fx_five_new_stages_and_stream_aware_cc() -> None:
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=72, start_beat=1.0, duration_beats=0.5, velocity=60),
    ]
    cc_events = [
        CCEvent(controller=1, value=64, beat=0.5),
        CCEvent(controller=1, value=127, beat=1.5),
    ]
    bends = [PitchBendEvent(semitones=1.0, beat=0.25)]

    # 1. note_echo / echo
    echoed, _, _ = (
        MidiFXChain()
        .echo(delay_beats=0.5, repeats=2, velocity_decay=0.7, pitch_step=2)
        .process(notes)
    )
    assert len(echoed) == 2 * 3  # original + 2 repeats each
    assert any(n.pitch == 62 and pytest.approx(n.start_beat) == 0.5 for n in echoed)

    # 2. pitch_transpose / transpose
    transposed, _, _ = MidiFXChain().transpose(semitones=5, octaves=1).process(notes)
    assert [n.pitch for n in transposed] == [77, 89]

    # 3. note_filter / filter_notes
    filtered, _, _ = (
        MidiFXChain().filter_notes(min_pitch=65, min_velocity=50).process(notes)
    )
    assert [n.pitch for n in filtered] == [72]

    # 4. cc_mapper / cc_map (stream-aware)
    out_notes, out_cc, out_bends = (
        MidiFXChain()
        .cc_map(source_cc=1, target_cc=74, scale=0.5, offset=10)
        .process(notes, cc_events=cc_events, pitch_bends=bends)
    )
    assert len(out_notes) == 2
    assert len(out_bends) == 1
    assert all(ev.controller == 74 for ev in out_cc)
    assert out_cc[-1].value == 74

    # 5. euclidean_generator / euclidean
    euc, _, _ = MidiFXChain().euclidean(steps=16, pulses=5, pitch=36).process([])
    assert len(euc) == 5
    assert all(n.pitch == 36 for n in euc)


# ---------------------------------------------------------------------------
# #37 — Vocal Harmonizer & Doubler
# ---------------------------------------------------------------------------


def test_vocal_harmonizer_and_vocal_doubler() -> None:
    sig = _vocal_like(220.0, 0.5)

    # Chromatic harmonizer (fast, deterministic, +/-24 st)
    harm_chr = vocal_harmonizer(
        sig,
        voices=(4, 7, -12),
        mode="chromatic",
        pans=(-0.7, 0.7, 0.0),
        gains_db=(-2.0, -3.0, -4.0),
        mix=0.6,
    )
    assert harm_chr.num_samples == sig.num_samples
    assert np.all(np.isfinite(harm_chr.data))
    assert _rms(harm_chr) > 0.05

    # Diatonic harmonizer
    harm_dia = vocal_harmonizer(
        sig, voices=(3, -3), mode="diatonic", key="A", scale="minor", mix=0.5
    )
    assert harm_dia.num_samples == sig.num_samples
    assert np.all(np.isfinite(harm_dia.data))

    # Vocal doubler (2 and 4 voices, no librosa)
    dbl2 = vocal_doubler(
        sig, voices=2, delay_ms=18.0, detune_cents=12.0, spread=0.9, mix=0.5
    )
    dbl4 = vocal_doubler(
        sig, voices=4, delay_ms=22.0, detune_cents=15.0, formant_offset=1.0, mix=0.5
    )
    assert dbl2.num_samples == sig.num_samples
    assert dbl4.num_samples == sig.num_samples
    assert np.all(np.isfinite(dbl2.data))
    assert np.all(np.isfinite(dbl4.data))
    assert float(np.max(np.abs(dbl2.data[0] - dbl2.data[1]))) > 1e-3

    # FXChain builders
    chain = (
        FXChain()
        .vocal_harmonizer(voices=(7,), mode="chromatic", mix=0.4)
        .vocal_doubler(voices=2, mix=0.4)
    )
    out = chain.process(sig)
    assert out.num_samples == sig.num_samples
    assert np.all(np.isfinite(out.data))
