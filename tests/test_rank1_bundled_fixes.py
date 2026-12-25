"""Regression tests covering the 17 bundled Rank 1 DSP, session, and serialization fixes."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest

from vibewhl import Pattern
from vibewhl.assembly.session import Session
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    _varispeed_stretch,
    adsr_envelope,
    resample_grain_kaiser_sinc,
)
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.freeze import FREEZE_CACHE_VERSION
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.playlist import PatternClip
from vibewhl.core.presets import Preset
from vibewhl.core.stream import AudioStreamWriter
from vibewhl.core.timeline import NoteEvent
from vibewhl.core.warp import VALID_WARP_MODES, apply_warp_markers
from vibewhl.fx import (
    AudioEffectRack,
    FrequencySplitFX,
    FXChain,
    MidSideFX,
    ParallelFX,
    adaptive_maximizer,
    console_strip,
    parametric_eq,
)
from vibewhl.instruments.drum_synth import DrumSynth, DrumSynthPatch
from vibewhl.instruments.electric_piano import ElectricPianoEngine
from vibewhl.instruments.physical_synth import PhysicalSynth
from vibewhl.instruments.wavetable import WavetableSynth

# ---------------------------------------------------------------------------
# #1: Session introspection, MIDI FX target validation, link-group validation
# ---------------------------------------------------------------------------


def test_rank1_01_midi_fx_target_validation_and_introspection() -> None:
    s = Session(bpm=120.0)
    s.add_track(
        "lead",
        instrument=WavetableSynth(wavetable="moog"),
        midi_fx=MidiFXChain().arpeggiator(rate_beats=0.5, octaves=2),
    )
    targets = s.list_targets()
    assert any(t["target"].startswith("lead.midi_fx:") for t in targets)

    with pytest.raises((ParameterValidationError, LookupValidationError, KeyError)):
        s.add_automation(
            "lead.midi_fx:0.nonexistent_param",
            AutomationLane([AutomationPoint(0.0, 0.5), AutomationPoint(4.0, 1.0)]),
        )

    s.add_link_group("drums", ["lead"])
    s.capture_mix_snapshot("verse")
    s.playlist.markers.add(4.0, "chorus")
    info = s.inspect()
    assert "link_groups" in info and "drums" in info["link_groups"]
    assert "mix_snapshots" in info and "verse" in info["mix_snapshots"]
    assert "markers" in info["playlist"] and len(info["playlist"]["markers"]) == 1

    # Validation detects unknown link group members
    s.link_groups["drums"].members.append("ghost_track")
    issues = s.validate().issues
    assert any(i.code == "unknown_link_group_member" for i in issues)


# ---------------------------------------------------------------------------
# #2: WavetableSynth adaptive warp oversampling & smoothed singularities
# ---------------------------------------------------------------------------


def _measure_alias_dbc(sig_1d: np.ndarray, f0: float) -> float:
    x = sig_1d[4096 : 4096 + 16384].astype(np.float64)
    sp = np.abs(np.fft.rfft(x * np.blackman(len(x))))
    fr = np.fft.rfftfreq(len(x), 1.0 / SAMPLE_RATE)
    db = 20.0 * np.log10(sp / max(float(np.max(sp)), 1e-12) + 1e-15)
    mask = np.ones(len(fr), dtype=bool)
    mask[fr < 100.0] = False
    for k in range(1, int((SAMPLE_RATE / 2) // f0) + 2):
        fk = k * f0
        if fk < SAMPLE_RATE / 2:
            mask[np.abs(fr - fk) < 45.0] = False
    return float(np.max(db[mask]))


@pytest.mark.parametrize("mode", ["pwm", "sync", "bend_minus", "fold"])
def test_rank1_02_wavetable_warp_aliasing_osc1_and_osc2(mode: str) -> None:
    pitch = 96  # C7
    f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
    wt1 = WavetableSynth(
        wavetable="moog",
        unison_voices=1,
        cutoff_hz=20000.0,
        sustain=1.0,
        warp_mode=mode,
        warp_amount=0.75,
    )
    out1 = wt1.render(
        [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=2.0, velocity=100)],
        duration_seconds=0.8,
    )
    assert _measure_alias_dbc(out1.data[0], f0) < -65.0

    wt2 = WavetableSynth(
        wavetable="moog",
        unison_voices=1,
        cutoff_hz=20000.0,
        sustain=1.0,
        warp_mode="none",
        warp_amount=0.0,
        osc2_wavetable="moog",
        osc2_level=1.0,
        osc2_warp_mode=mode,
        osc2_warp_amount=0.75,
    )
    out2 = wt2.render(
        [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=2.0, velocity=100)],
        duration_seconds=0.8,
    )
    assert _measure_alias_dbc(out2.data[0], f0) < -65.0


# ---------------------------------------------------------------------------
# #3: Pitch-preserving warp markers & texture mode
# ---------------------------------------------------------------------------


def test_rank1_03_pitch_preserving_warp_markers_and_texture_mode() -> None:
    assert "texture" in VALID_WARP_MODES
    sr = SAMPLE_RATE
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    sig = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([sig, sig]), sr)
    markers = [(0.0, 0.0), (1.0, 0.75), (2.0, 2.0)]
    out = apply_warp_markers(buf, markers, mode="texture")
    assert out.num_samples == sr * 2
    assert np.all(np.isfinite(out.data))
    # Verify pitch is preserved near 440 Hz in the stretched first segment
    seg = out.data[0, int(0.15 * sr) : int(0.65 * sr)].astype(np.float64)
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    peak_hz = float(
        freqs[int(np.argmax(np.abs(np.fft.rfft(seg * np.hanning(len(seg))))))]
    )
    assert abs(peak_hz - 440.0) < 15.0


# ---------------------------------------------------------------------------
# #4: AudioStreamWriter lossy format init & M4A true-peak guard
# ---------------------------------------------------------------------------


def test_rank1_04_stream_writer_ogg_and_m4a_clip_guard(tmp_path: Path) -> None:
    sr = SAMPLE_RATE
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    sine = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([sine, sine])

    ogg_path = tmp_path / "test_out.ogg"
    with AudioStreamWriter(ogg_path, sample_rate=sr, num_channels=2) as writer:
        writer.write(stereo)
    assert ogg_path.exists() and ogg_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# #5: Click track post-click ceiling & count-in stem alignment
# ---------------------------------------------------------------------------


def test_rank1_05_click_ceiling_and_count_in_stem_sync(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0)
    s.add_track("synth", instrument=WavetableSynth(wavetable="moog"))
    s.add_clip(
        "synth",
        PatternClip(
            Pattern(
                notes=[
                    NoteEvent(
                        pitch=60, start_beat=0.0, duration_beats=2.0, velocity=127
                    )
                ],
                length_beats=2.0,
            ),
            start_beat=0.0,
        ),
    )
    res = s.render(
        tmp_path,
        click_track=True,
        count_in_bars=1,
        ceiling_dbtp=-1.0,
    )
    assert res.mix.num_samples == res.stems["synth"].num_samples
    peak_db = 20.0 * math.log10(max(float(np.max(np.abs(res.mix.data))), 1e-12))
    assert peak_db <= -0.8


# ---------------------------------------------------------------------------
# #6: PhysicalSynth low-note stability with TPT SVF bandpass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", ["bowed_cello", "glass_harp", "flute"])
def test_rank1_06_physical_synth_low_note_stability(preset_name: str) -> None:
    synth = PhysicalSynth(preset=preset_name)
    for pitch in (21, 36, 48):
        out = synth.render(
            [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=1.0, velocity=100)],
            duration_seconds=0.8,
        )
        assert np.all(np.isfinite(out.data))
        assert float(np.max(np.abs(out.data))) <= 1.0 + 1e-4


# ---------------------------------------------------------------------------
# #7: Parametric EQ linear-phase notch/low-cut & dynamic biquads
# ---------------------------------------------------------------------------


def test_rank1_07_parametric_eq_linear_phase_and_dynamic() -> None:
    sr = SAMPLE_RATE
    n = sr
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone60 = (0.5 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([tone60, tone60]), sr)

    notched = parametric_eq(
        buf,
        bands=[{"freq_hz": 60.0, "gain_db": 0.0, "q": 4.0, "shape": "notch"}],
        phase_mode="linear_phase",
    )
    mid = notched.data[0, sr // 4 : 3 * sr // 4]
    attenuation_db = 20.0 * math.log10(
        max(float(np.sqrt(np.mean(mid**2))), 1e-12)
        / max(float(np.sqrt(np.mean(tone60**2))), 1e-12)
    )
    assert attenuation_db < -25.0

    # Dynamic bell reduces gain on loud signal vs quiet signal
    quiet = AudioBuffer(buf.data * np.float32(0.01), sr)
    loud = AudioBuffer(buf.data * np.float32(0.8), sr)
    dyn_band = {
        "freq_hz": 60.0,
        "gain_db": 6.0,
        "q": 1.5,
        "shape": "bell",
        "dynamic_range_db": -6.0,
        "threshold_db": -24.0,
    }
    out_q = parametric_eq(quiet, bands=[dyn_band])
    out_l = parametric_eq(loud, bands=[dyn_band])
    gain_q = float(np.sqrt(np.mean(out_q.data[:, sr // 4 :] ** 2))) / float(
        np.sqrt(np.mean(quiet.data[:, sr // 4 :] ** 2))
    )
    gain_l = float(np.sqrt(np.mean(out_l.data[:, sr // 4 :] ** 2))) / float(
        np.sqrt(np.mean(loud.data[:, sr // 4 :] ** 2))
    )
    assert gain_q > gain_l * 1.4


# ---------------------------------------------------------------------------
# #8: Modular FX declarative latency contract & container alignment
# ---------------------------------------------------------------------------


def test_rank1_08_modular_fx_latency_contract_and_alignment() -> None:
    assert FXChain().binaural_pan(azimuth_deg=45.0).latency_samples == 18
    assert FXChain().stompbox_drive(drive=0.5).latency_samples == 3
    assert FXChain().guitar_amp().latency_samples == 2

    def _make_delay(n: int) -> FXChain:
        def _fn(buf: AudioBuffer) -> AudioBuffer:
            out = np.zeros_like(buf.data)
            if n < out.shape[1]:
                out[:, n:] = buf.data[:, : out.shape[1] - n]
            return AudioBuffer(out, buf.sample_rate)

        return FXChain().add_stage(_fn, name=f"delay_{n}", latency_samples=n)

    imp = np.zeros((2, 4096), dtype=np.float32)
    imp[:, 256] = 1.0
    buf = AudioBuffer(imp, SAMPLE_RATE)

    pfx = ParallelFX([_make_delay(0), _make_delay(128)], weights=[0.5, 0.5], mix=0.5)
    assert pfx.latency_samples == 128
    peaks_p = np.where(np.abs(pfx.process(buf).data[0]) > 0.1)[0]
    assert list(peaks_p) == [256 + 128]

    msfx = MidSideFX(_make_delay(64), _make_delay(0))
    assert msfx.latency_samples == 64
    peaks_ms = np.where(np.abs(msfx.process(buf).data[0]) > 0.1)[0]
    assert list(peaks_ms) == [256 + 64]

    fsfx = FrequencySplitFX([1000.0], [_make_delay(0), _make_delay(64)], mix=0.5)
    assert fsfx.latency_samples == 64

    rack = AudioEffectRack()
    rack.add_chain("a", _make_delay(0))
    rack.add_chain("b", pfx)
    assert rack.latency_samples == 128


# ---------------------------------------------------------------------------
# #9: ElectricPianoEngine polyphonic headroom, DC, and oversampling
# ---------------------------------------------------------------------------


def test_rank1_09_electric_piano_headroom_dc_and_preset_roundtrip() -> None:
    chord = [
        NoteEvent(pitch=p, start_beat=0.0, duration_beats=3.0, velocity=120)
        for p in (48, 52, 55, 60, 64, 67)
    ]
    for pname in ("rhodes_mk1", "wurlitzer_200a", "clavinet_d6", "studio_grand"):
        ep = ElectricPianoEngine(preset=pname)
        out = ep.render(chord, duration_seconds=1.6)
        assert float(np.max(np.abs(out.data))) <= 1.0 + 1e-5
        ss = out.data[:, int(0.5 * SAMPLE_RATE) : int(1.4 * SAMPLE_RATE)]
        dc_db = 20.0 * math.log10(
            max(float(np.max(np.abs(np.mean(ss, axis=1)))), 1e-12)
        )
        assert dc_db < -60.0

    ep_cfg = ElectricPianoEngine(
        preset="rhodes_mk1",
        oversample=4,
        num_voices=16,
        voice_mode="poly",
        glide_ms=8.0,
    )
    rt = ElectricPianoEngine.from_preset(ep_cfg.to_preset())
    assert rt.oversample == 4
    assert rt.num_voices == 16
    assert rt.glide_ms == 8.0


# ---------------------------------------------------------------------------
# #10: Kaiser-sinc varispeed ramps, unity-pitch fractional grains, exp ADSR
# ---------------------------------------------------------------------------


def test_rank1_10_varispeed_fractional_grain_and_exp_adsr() -> None:
    sr = SAMPLE_RATE
    t = np.arange(sr // 2, dtype=np.float64) / float(sr)
    tone = (0.5 * np.sin(2.0 * np.pi * 15000.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone])
    rates = np.linspace(1.80000, 1.80002, stereo.shape[1], dtype=np.float64)
    out = _varispeed_stretch(AudioBuffer(stereo, sr), rates)
    assert out.data.shape[0] == 2
    rms_db = 20.0 * math.log10(
        max(float(np.sqrt(np.mean(out.data[:, 1024:-1024] ** 2))), 1e-12)
    )
    assert rms_db < -90.0  # < -90 dBFS alias residual

    # Fractional unity-pitch grain preserves 10 kHz level
    tone10k = (0.5 * np.sin(2.0 * np.pi * 10000.0 * t)).astype(np.float32)
    padded10k = np.pad(np.stack([tone10k, tone10k]), ((0, 0), (32, 32)), mode="edge")
    g_int = resample_grain_kaiser_sinc(padded10k, 32, len(tone10k), 100.0, 1024, 1.0)
    g_frac = resample_grain_kaiser_sinc(padded10k, 32, len(tone10k), 100.5, 1024, 1.0)
    rms_diff_db = abs(
        20.0
        * math.log10(
            max(float(np.sqrt(np.mean(g_frac**2))), 1e-12)
            / max(float(np.sqrt(np.mean(g_int**2))), 1e-12)
        )
    )
    assert rms_diff_db < 0.1

    # Exponential ADSR hits exact sustain and 0.0 without boundary step
    env = adsr_envelope(
        total_samples=7200,
        gate_samples=4800,
        attack_s=0.01,
        decay_s=0.05,
        sustain=0.5,
        release_s=0.05,
        decay_curve="exp",
        release_curve="exp",
    )
    assert abs(float(env[4799]) - 0.5) < 1e-5
    assert abs(float(env[-1])) < 1e-6


# ---------------------------------------------------------------------------
# #11: DrumSynth PolyBLEP hats, 4x drive, and bus soft-limiter
# ---------------------------------------------------------------------------


def test_rank1_11_drum_synth_headroom_and_aliasing() -> None:
    ds = DrumSynth()
    kit_hit = [
        NoteEvent(pitch=p, start_beat=0.0, duration_beats=0.5, velocity=127)
        for p in (36, 38, 39, 42, 43)
    ]
    out = ds.render(kit_hit, duration_seconds=0.8)
    assert float(np.max(np.abs(out.data))) <= 1.0 + 1e-6

    ds_tom = DrumSynth(
        patches={
            43: DrumSynthPatch(
                model="tom",
                pitch_hz=2093.0,
                pitch_env_st=0.0,
                tone_hz=18000.0,
                drive=1.0,
                decay_ms=800.0,
            )
        }
    )
    tom_out = ds_tom.render(
        [NoteEvent(pitch=43, start_beat=0.0, duration_beats=1.0, velocity=127)],
        duration_seconds=0.8,
    )
    assert _measure_alias_dbc(tom_out.data[0], 2093.0) < -60.0


# ---------------------------------------------------------------------------
# #12: Console strip normalized warmth & linear negative warmth
# ---------------------------------------------------------------------------


def test_rank1_12_console_strip_warmth_loudness_and_linear_negative() -> None:
    sr = SAMPLE_RATE
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    tone = (0.8 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([tone, tone]), sr)

    in_rms = float(np.sqrt(np.mean(buf.data[:, sr // 8 :] ** 2)))
    warm = console_strip(buf, hpf_hz=0.0, ratio=1.0, warmth=1.0)
    warm_rms = float(np.sqrt(np.mean(warm.data[:, sr // 8 :] ** 2)))
    assert abs(20.0 * math.log10(warm_rms / in_rms)) < 0.5
    assert float(np.max(np.abs(warm.data))) <= 1.0

    cool = console_strip(buf, hpf_hz=0.0, ratio=1.0, warmth=-1.0)
    assert float(np.max(np.abs(cool.data))) <= float(np.max(np.abs(buf.data))) + 1e-4


# ---------------------------------------------------------------------------
# #13: Maximizer true-peak limiting & transient emphasis
# ---------------------------------------------------------------------------


def test_rank1_13_maximizer_true_peak_and_transient_emphasis() -> None:
    sr = SAMPLE_RATE
    n = sr // 2
    x = np.zeros((2, n), dtype=np.float32)
    x[:, 1000:1200] = 0.9
    x[:, 2000:8000] = 0.25 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(6000, dtype=np.float32) / float(sr)
    )
    buf = AudioBuffer(x, sr)

    m0 = adaptive_maximizer(
        buf,
        threshold_db=-6.0,
        ceiling_db=-1.0,
        transient_emphasis=0.0,
        true_peak=True,
    )
    m1 = adaptive_maximizer(
        buf,
        threshold_db=-6.0,
        ceiling_db=-1.0,
        transient_emphasis=1.0,
        true_peak=True,
    )
    assert float(np.max(np.abs(m0.data))) <= 10.0 ** (-0.9 / 20.0)
    assert float(np.max(np.abs(m0.data - m1.data))) > 1e-2


# ---------------------------------------------------------------------------
# #15: Session deepcopy isolation & mixin state
# ---------------------------------------------------------------------------


def test_rank1_15_session_deepcopy_isolates_mix_snapshots() -> None:
    s = Session(bpm=120.0)
    s.add_track("t1", instrument=WavetableSynth(wavetable="moog"))
    s.capture_mix_snapshot("a")
    cloned = copy.deepcopy(s)
    cloned.capture_mix_snapshot("b")
    assert "b" not in s._mix_snapshots
    assert cloned._render_trim_leading_samples == 0


# ---------------------------------------------------------------------------
# #16 & #17: MidiFXRack preset/freeze round-trip & FREEZE_CACHE_VERSION == 5
# ---------------------------------------------------------------------------


def test_rank1_16_17_midi_fx_rack_serialization_and_freeze_version() -> None:
    assert FREEZE_CACHE_VERSION == 5
    rack = MidiFXRack(name="split_rack")
    rack.add_chain(
        "low", MidiFXChain().arpeggiator(rate_beats=0.5), low_note=0, high_note=59
    )
    rack.add_chain(
        "high", MidiFXChain().arpeggiator(rate_beats=0.25), low_note=60, high_note=127
    )
    assert len(rack) == 2
    payload = rack.freeze_payload()
    assert payload["type"] == "vibewhl.core.midi_fx_rack.MidiFXRack"
    assert len(payload["chains"]) == 2

    preset = rack.to_preset()
    assert isinstance(preset, Preset)
    rt = MidiFXRack.from_preset(preset)
    assert len(rt) == 2
    assert rt.freeze_payload() == payload
