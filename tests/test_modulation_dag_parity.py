"""Tests for unified modulation DAG, flexible sidechains, FX modulation, and Bus strip parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AutomationLane,
    FXChain,
    NoteEvent,
    Pattern,
    PatternClip,
    SendRoute,
    Session,
    SidechainRoute,
    Timeline,
)
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    EnvelopeFollower,
    MacroKnob,
    ModulationGraph,
    ModulatorRoute,
    evaluate_modulation_graph,
    notes_to_gate_array,
)
from vibewhl.fx.chain import ParallelFX


def _sine(freq: float, duration: float, amp: float = 0.3) -> AudioBuffer:
    n = max(1, round(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _band_rms(buf: AudioBuffer, center_hz: float, bw_hz: float = 120.0) -> float:
    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / SAMPLE_RATE)
    mask = (freqs >= max(0.0, center_hz - bw_hz)) & (freqs <= center_hz + bw_hz)
    if not np.any(mask):
        return 0.0
    return float(np.sqrt(np.mean(spec[mask] ** 2)))


class _DummyToneInstrument:
    """Deterministic zero-dependency synth for PatternClip tests."""

    def render(
        self,
        notes: list[NoteEvent],
        timeline: Timeline,
        duration_beats: float = 4.0,
        **_kwargs,
    ) -> AudioBuffer:
        n = timeline.beats_to_samples(duration_beats)
        out = np.zeros((2, n), dtype=np.float32)
        for note in notes:
            s0 = max(0, timeline.beats_to_samples(note.start_beat))
            s1 = min(
                n, timeline.beats_to_samples(note.start_beat + note.duration_beats)
            )
            if s1 <= s0:
                continue
            freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
            t = np.arange(s1 - s0, dtype=np.float64) / SAMPLE_RATE
            sig = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            out[0, s0:s1] += sig
            out[1, s0:s1] += sig
        return AudioBuffer(out)


# ---------------------------------------------------------------------------
# Requirement 1 & 2: Automated MacroKnob + Nested Modulators + Cycle Detection
# ---------------------------------------------------------------------------


def test_macro_knob_automation_lane_and_nested_modulator_graph() -> None:
    tl = Timeline(bpm=120.0)
    n = tl.beats_to_samples(4.0)  # 2 seconds

    # Automated MacroKnob ramps 0.0 -> 1.0 over 4 beats.
    ramp = AutomationLane.from_pairs([(0.0, 0.0), (4.0, 1.0)], curve="linear")
    macro = MacroKnob(
        "depth_macro",
        automation=ramp,
        routes={"lfo.depth": (0.1, 0.9), "curved": (0.0, 1.0)},
    )
    macro.add_route("curved", 0.0, 1.0, curve=2.0)

    raw = macro.evaluate(tl, n)
    assert raw.dtype == np.float32 and raw.shape == (n,)
    assert float(raw[0]) == pytest.approx(0.0, abs=1e-3)
    assert float(raw[n // 2]) == pytest.approx(0.5, abs=1e-2)
    assert float(raw[-1]) == pytest.approx(1.0, abs=1e-3)

    mapped = macro.evaluate(tl, n, target="lfo.depth")
    assert float(mapped[0]) == pytest.approx(0.1, abs=1e-3)
    assert float(mapped[n // 2]) == pytest.approx(0.5, abs=1e-2)
    assert float(mapped[-1]) == pytest.approx(0.9, abs=1e-3)

    curved = macro.evaluate(tl, n, target="curved")
    assert float(curved[n // 2]) == pytest.approx(0.25, abs=1e-2)

    # Nested modulation graph: automated MacroKnob drives LFO.depth.
    lfo = LFO("sine", rate_hz=4.0, depth=0.0)
    graph = ModulationGraph()
    graph.add_modulator("macro", macro)
    graph.add_modulator("lfo", lfo)
    graph.add_route("macro", "lfo", "depth", mode="replace", target_key="lfo.depth")

    curves = graph.evaluate(tl, n)
    lfo_out = curves["lfo"]
    assert lfo_out.shape == (n,)
    # LFO peak amplitude in the first quarter should be much smaller than in the last quarter.
    early_peak = float(np.max(np.abs(lfo_out[: n // 4])))
    late_peak = float(np.max(np.abs(lfo_out[3 * n // 4 :])))
    assert early_peak < 0.35
    assert late_peak > 0.72


def test_nested_modulator_cycle_detection_raises_value_error(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    lfo_a = LFO("sine", rate_hz=1.0)
    lfo_b = LFO("sine", rate_hz=2.0)
    lfo_c = LFO("sine", rate_hz=3.0)

    # Self-loop
    with pytest.raises(ValueError, match="Modulation cycle"):
        evaluate_modulation_graph(
            {"a": lfo_a},
            [ModulatorRoute(source="a", target="a", param="depth")],
            tl,
            1024,
        )

    # 2-node cycle A -> B -> A
    with pytest.raises(ValueError, match="Modulation cycle"):
        evaluate_modulation_graph(
            {"a": lfo_a, "b": lfo_b},
            [
                ModulatorRoute(source="a", target="b", param="depth"),
                ModulatorRoute(source="b", target="a", param="rate_hz"),
            ],
            tl,
            1024,
        )

    # 3-node cycle A -> B -> C -> A via Session.render() fails before creating output dir
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track("pad", _sine(440.0, 2.0))
    sess.add_modulator("a", lfo_a)
    sess.add_modulator("b", lfo_b)
    sess.add_modulator("c", lfo_c)
    sess.add_modulation("mod:b.depth", lfo_a)
    sess.add_modulation("mod:c.depth", lfo_b)
    sess.add_modulation("mod:a.depth", lfo_c)
    sess.add_modulation("pad.pan", lfo_a)
    out_dir = tmp_path / "mod_cycle"
    with pytest.raises(ValueError, match="Modulation cycle"):
        sess.render(out_dir)
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# Requirement 2: ADSRModulator automatic PatternClip note gate extraction
# ---------------------------------------------------------------------------


def test_adsr_retriggers_from_pattern_clip_notes_without_manual_gates(
    tmp_path: Path,
) -> None:
    tl = Timeline(bpm=120.0)
    n = tl.beats_to_samples(4.0)

    # Contiguous notes at beats 0, 1, 2, 3 (plus a chord note on beat 2)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0),
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0),
        NoteEvent(pitch=67, start_beat=2.0, duration_beats=0.5),
        NoteEvent(pitch=72, start_beat=2.0, duration_beats=0.5),  # simultaneous chord
        NoteEvent(pitch=71, start_beat=3.0, duration_beats=0.5),
    ]
    gate = notes_to_gate_array(notes, tl, n)
    adsr = ADSRModulator(attack=0.05, decay=0.2, sustain=0.2, release=0.1)
    env = adsr.evaluate(tl, n, gate=gate)
    # Every note onset (beats 0, 1, 2, 3) should trigger a peak near 1.0 shortly after onset
    for onset_beat in (0.0, 1.0, 2.0, 3.0):
        s_peak = tl.beats_to_samples(onset_beat + 0.05)
        s_sus = tl.beats_to_samples(onset_beat + 0.35)
        assert float(np.max(env[s_peak - 32 : s_peak + 32])) > 0.9
        assert float(env[s_sus]) < 0.35

    # End-to-end inside Session without manual gate array
    sess = Session(bpm=120.0, bars=1.0)
    pat = Pattern(notes=notes)
    sess.add_instrument_track(
        "lead",
        _DummyToneInstrument(),
        clips=[PatternClip(pattern=pat, start_beat=0.0)],
    )
    sess.add_modulation("lead.gain_db", adsr, depth=6.0, mode="add")
    param_curves, _ = sess._build_curves(sess.timeline, sess.total_samples)
    gain_curve = param_curves[("track", "lead", "gain_db", None)]
    for onset_beat in (0.0, 1.0, 2.0, 3.0):
        s_peak = tl.beats_to_samples(onset_beat + 0.05)
        s_sus = tl.beats_to_samples(onset_beat + 0.35)
        assert float(np.max(gain_curve[s_peak - 32 : s_peak + 32])) > 5.4
        assert float(gain_curve[s_sus]) < 2.2

    bundle = sess.render(
        tmp_path / "adsr_pattern", target_lufs=-14.0, stem_subtype="FLOAT"
    )
    assert np.all(np.isfinite(bundle.mix.data))


# ---------------------------------------------------------------------------
# Requirement 3 & 4: Unified DAG, Bus-keyed Multiband & Dynamic EQ Sidechains,
#                    and pre_fx / post_fx / bus EnvelopeFollower triggers
# ---------------------------------------------------------------------------


def test_bus_keyed_sidechain_modes_on_track_and_envelope_follower_taps(
    tmp_path: Path,
) -> None:
    dur = 2.0  # 1 bar @ 120 BPM
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Synth has both 250 Hz (low-mid) and 4000 Hz (high) steady tones.
    synth_sig = (
        0.25 * np.sin(2.0 * np.pi * 250.0 * t) + 0.25 * np.sin(2.0 * np.pi * 4000.0 * t)
    ).astype(np.float32)
    synth_buf = AudioBuffer(np.vstack([synth_sig, synth_sig]))

    # Drum kick active only in second half at 250 Hz (loud) -> feeds "drums" bus.
    kick_sig = np.zeros(n, dtype=np.float32)
    kick_sig[n // 2 :] = (0.75 * np.sin(2.0 * np.pi * 250.0 * t[n // 2 :])).astype(
        np.float32
    )
    kick_buf = AudioBuffer(np.vstack([kick_sig, kick_sig]))

    # 1. Multiband sidechain: Bus("drums") ducks only 100..600 Hz of Track("synth")
    mb_sess = Session(bpm=120.0, bars=1.0)
    mb_sess.add_bus("drums")
    mb_sess.add_track("kick", kick_buf, bus="drums")
    mb_sess.add_track("synth", synth_buf)
    mb_sess.add_sidechain(
        target="synth",
        trigger="drums",
        mode="multiband",
        threshold_db=-24.0,
        ratio=8.0,
        max_depth_db=14.0,
        attack_ms=2.0,
        release_ms=40.0,
        low_hz=100.0,
        high_hz=600.0,
    )
    mb_bundle = mb_sess.render(tmp_path / "mb_sc", target_lufs=-14.0)
    mb_stem = mb_bundle.stems["synth"]
    first_half = AudioBuffer(mb_stem.data[:, n // 8 : n // 2 - n // 8])
    second_half = AudioBuffer(mb_stem.data[:, n // 2 + n // 8 : n - n // 8])
    # Low-mid (250 Hz) is significantly ducked; high (4000 Hz) is untouched.
    assert _band_rms(second_half, 250.0) < _band_rms(first_half, 250.0) * 0.55
    assert _band_rms(second_half, 4000.0) == pytest.approx(
        _band_rms(first_half, 4000.0), rel=0.1
    )

    # 2. Dynamic EQ sidechain: Bus("drums") cuts 250 Hz bell on Track("synth")
    deq_sess = Session(bpm=120.0, bars=1.0)
    deq_sess.add_bus("drums")
    deq_sess.add_track("kick", kick_buf, bus="drums")
    deq_sess.add_track("synth", synth_buf)
    deq_sess.add_sidechain(
        target="synth",
        trigger="drums",
        mode="dynamic_eq",
        freq_hz=250.0,
        q=1.2,
        threshold_db=-24.0,
        max_cut_db=12.0,
        ratio=8.0,
        attack_ms=2.0,
        release_ms=40.0,
    )
    deq_bundle = deq_sess.render(tmp_path / "deq_sc", target_lufs=-14.0)
    deq_stem = deq_bundle.stems["synth"]
    deq_first = AudioBuffer(deq_stem.data[:, n // 8 : n // 2 - n // 8])
    deq_second = AudioBuffer(deq_stem.data[:, n // 2 + n // 8 : n - n // 8])
    assert _band_rms(deq_second, 250.0) < _band_rms(deq_first, 250.0) * 0.65
    assert _band_rms(deq_second, 4000.0) == pytest.approx(
        _band_rms(deq_first, 4000.0), rel=0.1
    )

    # 3. Fullband sidechain: Bus("drums") ducks Track("synth")
    fb_sess = Session(bpm=120.0, bars=1.0)
    fb_sess.add_bus("drums")
    fb_sess.add_track("kick", kick_buf, bus="drums")
    fb_sess.add_track("synth", synth_buf)
    fb_sess.add_sidechain(
        target="synth",
        trigger="drums",
        mode="fullband",
        threshold_db=-24.0,
        ratio=8.0,
        attack_ms=2.0,
        release_ms=40.0,
    )
    fb_bundle = fb_sess.render(tmp_path / "fb_sc", target_lufs=-14.0)
    fb_stem = fb_bundle.stems["synth"]
    fb_first = AudioBuffer(fb_stem.data[:, n // 8 : n // 2 - n // 8])
    fb_second = AudioBuffer(fb_stem.data[:, n // 2 + n // 8 : n - n // 8])
    assert fb_second.rms_dbfs() < fb_first.rms_dbfs() - 6.0

    # 4. EnvelopeFollower keying off post_fx track vs pre_fx track, and off a Bus
    ef_sess = Session(bpm=120.0, bars=1.0)
    ef_sess.add_bus("drums")
    ef_sess.add_aux("reverb_ret")
    # Track "key_src" has +12 dB post-FX gain so post_fx is 4x louder than pre_fx.
    ef_sess.add_track("key_src", _sine(200.0, dur, amp=0.1), fx=FXChain().gain(12.0))
    ef_sess.add_track("kick", kick_buf, bus="drums")
    ef_sess.add_track("pad_pre", _sine(440.0, dur, amp=0.2))
    ef_sess.add_track("pad_post", _sine(440.0, dur, amp=0.2))
    ef_sess.add_track("verb_src", _sine(440.0, dur, amp=0.2), sends={"reverb_ret": 0.0})

    ef_sess.add_modulation(
        "pad_pre.gain_db",
        EnvelopeFollower(attack_ms=2.0, release_ms=40.0),
        depth=12.0,
        trigger="pre_fx:key_src",
    )
    ef_sess.add_modulation(
        "pad_post.gain_db",
        EnvelopeFollower(attack_ms=2.0, release_ms=40.0),
        depth=12.0,
        trigger="post_fx:key_src",
    )
    ef_sess.add_modulation(
        "bus:reverb_ret.gain_db",
        EnvelopeFollower(attack_ms=2.0, release_ms=40.0),
        depth=-12.0,
        trigger="bus:drums",
    )
    ef_bundle = ef_sess.render(
        tmp_path / "ef_taps", target_lufs=-14.0, save_bus_stems=True
    )
    # post_fx key is +12 dB louder than pre_fx key -> pad_post gets a bigger gain boost.
    assert (
        ef_bundle.stems["pad_post"].rms_dbfs()
        > ef_bundle.stems["pad_pre"].rms_dbfs() + 2.0
    )
    # reverb_ret is ducked by drums bus in the second half when kick plays.
    rev_stem = ef_bundle.bus_stems["reverb_ret"]
    rev_first = AudioBuffer(rev_stem.data[:, n // 8 : n // 2 - n // 8])
    rev_second = AudioBuffer(rev_stem.data[:, n // 2 + n // 8 : n - n // 8])
    assert rev_second.rms_dbfs() < rev_first.rms_dbfs() - 3.0


def test_unified_dag_cycle_detection_across_tracks_buses_and_sidechains(
    tmp_path: Path,
) -> None:
    dur = 1.0
    # Track -> Bus -> Track sidechain cycle
    cyc1 = Session(bpm=120.0, bars=0.5)
    cyc1.add_bus("drums")
    cyc1.add_track("kick", _sine(80.0, dur), bus="drums")
    cyc1.add_sidechain(target="kick", trigger="drums")
    out1 = tmp_path / "cyc1"
    with pytest.raises(ValueError, match="cycle"):
        cyc1.render(out1)
    assert not out1.exists()

    # Track -> Bus -> Track EnvelopeFollower cycle
    cyc2 = Session(bpm=120.0, bars=0.5)
    cyc2.add_bus("drums")
    cyc2.add_track("kick", _sine(80.0, dur), bus="drums")
    cyc2.add_modulation("kick.gain_db", EnvelopeFollower(), trigger="bus:drums")
    out2 = tmp_path / "cyc2"
    with pytest.raises(ValueError, match="cycle"):
        cyc2.render(out2)
    assert not out2.exists()

    # Track <-> Track sidechain cycle
    cyc3 = Session(bpm=120.0, bars=0.5)
    cyc3.add_track("a", _sine(220.0, dur))
    cyc3.add_track("b", _sine(440.0, dur))
    cyc3.add_sidechain(target="a", trigger="b")
    cyc3.add_sidechain(target="b", trigger="a")
    with pytest.raises(ValueError, match="cycle"):
        cyc3.render(tmp_path / "cyc3")

    # Invalid SidechainRoute mode rejected
    with pytest.raises(ValueError, match="mode"):
        SidechainRoute(target="a", trigger="b", mode="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Requirement 5: Modulatable FXStage.mix, FXStage.enabled, ParallelFX weights
# ---------------------------------------------------------------------------


def test_fxstage_mix_enabled_and_parallel_weight_modulation(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    n = tl.beats_to_samples(4.0)  # 2 seconds
    tone = _sine(440.0, 2.0, amp=0.25)

    # 1. Modulate FXStage.mix from 0.0 -> 1.0 on a +12 dB gain stage (starting at mix=0.0)
    chain_mix = FXChain().gain(12.0, mix=0.0)
    assert chain_mix.get_stage(0).get_param("mix") == pytest.approx(0.0)
    mix_lane = AutomationLane.from_pairs([(0.0, 0.0), (4.0, 1.0)], curve="linear")
    chain_mix.modulate_param(0, "mix", mix_lane, mode="replace", timeline=tl)
    out_mix = chain_mix.process(tone, timeline=tl)
    early_rms = float(np.sqrt(np.mean(out_mix.data[:, : n // 8] ** 2)))
    late_rms = float(np.sqrt(np.mean(out_mix.data[:, 7 * n // 8 :] ** 2)))
    assert late_rms > early_rms * 2.5

    # 2. Modulate FXStage.enabled (starting at enabled=False) off -> on halfway through
    chain_en = FXChain().gain(12.0, enabled=False)
    assert chain_en.get_stage(0).get_param("enabled") == pytest.approx(0.0)
    en_curve = np.zeros(n, dtype=np.float32)
    en_curve[n // 2 :] = 1.0
    out_en = chain_en.process(
        tone, param_curves={0: {"enabled": en_curve}}, timeline=tl
    )
    en_first = float(np.sqrt(np.mean(out_en.data[:, : n // 4] ** 2)))
    en_second = float(np.sqrt(np.mean(out_en.data[:, 3 * n // 4 :] ** 2)))
    assert en_first == pytest.approx(
        float(np.sqrt(np.mean(tone.data[:, : n // 4] ** 2))), rel=1e-3
    )
    assert en_second > en_first * 3.0

    # 3. Modulate ParallelFX branch weights smoothly via Session universal targets
    branch_quiet = FXChain().gain(-24.0)
    branch_loud = FXChain().gain(6.0)
    par_chain = FXChain().parallel([branch_quiet, branch_loud], weights=[1.0, 0.0])
    assert par_chain.get_stage(0).get_param("weight_0") == pytest.approx(1.0)
    assert par_chain.get_stage(0).get_param("weight_1") == pytest.approx(0.0)

    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track("synth", tone, fx=par_chain)
    sess.add_automation(
        "synth.fx:0.weight_0",
        AutomationLane.from_pairs([(0.0, 1.0), (4.0, 0.0)], curve="linear"),
    )
    sess.add_automation(
        "synth.fx:0.weight_1",
        AutomationLane.from_pairs([(0.0, 0.0), (4.0, 1.0)], curve="linear"),
    )
    bundle = sess.render(tmp_path / "parallel_mod", target_lufs=-14.0)
    stem = bundle.stems["synth"]
    p_early = float(np.sqrt(np.mean(stem.data[:, : n // 8] ** 2)))
    p_late = float(np.sqrt(np.mean(stem.data[:, 7 * n // 8 :] ** 2)))
    assert p_late > p_early * 4.0

    # 4. Direct ParallelFX.process with weight_curves
    par = ParallelFX([branch_quiet, branch_loud], weights=[0.5, 0.5])
    w0 = np.linspace(1.0, 0.0, n, dtype=np.float32)
    w1 = np.linspace(0.0, 1.0, n, dtype=np.float32)
    par_out = par.process(tone, weight_curves={0: w0, 1: w1})
    assert (
        float(np.sqrt(np.mean(par_out.data[:, 7 * n // 8 :] ** 2)))
        > float(np.sqrt(np.mean(par_out.data[:, : n // 8] ** 2))) * 4.0
    )


# ---------------------------------------------------------------------------
# Requirement 6: Bus strip parity (fader_db, phase_invert, solo, strip order)
# ---------------------------------------------------------------------------


def test_bus_strip_parity_fader_phase_solo_and_order(tmp_path: Path) -> None:
    dur = 1.0
    vox_sig = _sine(440.0, dur, amp=0.3)
    drum_sig = _sine(100.0, dur, amp=0.3)

    # 1. Phase invert + fader_db + pre-fader send parity on Bus
    sess = Session(bpm=120.0, bars=0.5)
    sess.add_aux("pre_aux")
    sess.add_aux("post_aux")
    sess.add_bus(
        "vox_normal",
        fader_db=-12.0,
        sends={
            "pre_aux": SendRoute("pre_aux", 0.0, pre_fader=True),
            "post_aux": SendRoute("post_aux", 0.0, pre_fader=False),
        },
    )
    sess.add_bus("vox_inv", fader_db=-12.0, phase_invert=True)
    sess.add_track("v1", vox_sig, bus="vox_normal")
    sess.add_track("v2", vox_sig, bus="vox_inv")

    info = sess.inspect()
    assert info["buses"]["vox_inv"]["fader_db"] == pytest.approx(-12.0)
    assert info["buses"]["vox_inv"]["phase_invert"] is True
    assert info["buses"]["vox_inv"]["solo"] is False

    bundle = sess.render(
        tmp_path / "bus_parity", target_lufs=-14.0, save_bus_stems=True
    )
    # Phase invert negates the bus output exactly.
    assert np.allclose(
        bundle.bus_stems["vox_inv"].data,
        -bundle.bus_stems["vox_normal"].data,
        atol=1e-5,
    )
    # Pre-fader bus send is ~12 dB louder than post-fader bus send under fader_db=-12.
    assert (
        bundle.bus_stems["pre_aux"].rms_dbfs()
        > bundle.bus_stems["post_aux"].rms_dbfs() + 10.0
    )

    # 2. Bus.solo isolates the soloed bus and its feeder tracks while muting others
    solo_sess = Session(bpm=120.0, bars=0.5)
    solo_sess.add_bus("vox", solo=True)
    solo_sess.add_bus("drums", solo=False)
    solo_sess.add_track("lead_vox", vox_sig, bus="vox")
    solo_sess.add_track("kick", drum_sig, bus="drums")
    solo_sess.add_track("direct_bass", _sine(60.0, dur, amp=0.3))
    solo_bundle = solo_sess.render(tmp_path / "bus_solo", target_lufs=-14.0)
    # Master mix should contain 440 Hz (vox) and negligible 100 Hz / 60 Hz.
    assert (
        _band_rms(solo_bundle.mix, 440.0, bw_hz=40.0)
        > _band_rms(solo_bundle.mix, 100.0, bw_hz=30.0) * 20.0
    )
    assert (
        _band_rms(solo_bundle.mix, 440.0, bw_hz=40.0)
        > _band_rms(solo_bundle.mix, 60.0, bw_hz=20.0) * 20.0
    )

    # 3. Bus strip order matches Track: pre-insert trim_db before nonlinear FX vs post-insert fader_db
    s_bus = Session(bpm=120.0, bars=0.5)
    s_bus.add_bus(
        "b",
        trim_db=12.0,
        fx=FXChain().distortion(drive_db=18.0),
        fader_db=-6.0,
        pan=0.35,
        width=1.2,
    )
    s_bus.add_track("t", vox_sig, bus="b")
    b_out = s_bus.render(tmp_path / "order_bus", target_lufs=-14.0, save_bus_stems=True)

    s_trk = Session(bpm=120.0, bars=0.5)
    s_trk.add_track(
        "t",
        vox_sig,
        trim_db=12.0,
        fx=FXChain().distortion(drive_db=18.0),
        fader_db=-6.0,
        pan=0.35,
        width=1.2,
    )
    t_out = s_trk.render(tmp_path / "order_trk", target_lufs=-14.0)

    # Identical strip order -> Bus stem matches Track stem sample-for-sample!
    assert np.allclose(b_out.bus_stems["b"].data, t_out.stems["t"].data, atol=1e-5)

    # 4. Bus fader_db is also a valid modulation target
    s_mod = Session(bpm=120.0, bars=0.5)
    s_mod.add_bus("vox")
    s_mod.add_track("v", vox_sig, bus="vox")
    s_mod.add_automation(
        "bus:vox.fader_db",
        AutomationLane.from_pairs([(0.0, -12.0), (2.0, 0.0)], curve="linear"),
    )
    m_out = s_mod.render(
        tmp_path / "bus_fader_mod", target_lufs=-14.0, save_bus_stems=True
    )
    n_b = m_out.bus_stems["vox"].num_samples
    assert (
        float(np.sqrt(np.mean(m_out.bus_stems["vox"].data[:, 3 * n_b // 4 :] ** 2)))
        > float(np.sqrt(np.mean(m_out.bus_stems["vox"].data[:, : n_b // 4] ** 2))) * 2.0
    )


def test_upstream_envelope_follower_in_modulator_route_populates_trigger() -> None:
    """An EnvelopeFollower used only upstream in a ModulatorRoute still receives its trigger."""
    sess = Session(bpm=120.0, bars=0.5)
    n = sess.total_samples
    # Trigger has silence in first half, strong burst in second half
    trig = np.zeros((2, n), dtype=np.float32)
    trig[:, n // 2 :] = 0.8
    sess.add_track("kick", AudioBuffer(trig))
    sess.add_track("pad", _sine(220.0, 1.0, amp=0.3))

    env = EnvelopeFollower(attack_ms=5.0, release_ms=40.0)
    lfo = LFO("sine", rate_hz=4.0, depth=0.0)
    sess.add_modulator("env", env)
    sess.add_modulator("lfo", lfo)
    # env is used ONLY upstream as a modulator-to-modulator source
    sess.add_modulation(lfo, "depth", env, mode="replace", trigger="kick")
    sess.add_modulation("pad.pan", lfo, depth=0.8)

    param_curves, _ = sess._build_curves(sess.timeline, n)
    pan_curve = param_curves[("track", "pad", "pan", None)]
    first_half_amp = float(np.max(np.abs(pan_curve[: n // 4])))
    second_half_amp = float(np.max(np.abs(pan_curve[3 * n // 4 :])))
    assert first_half_amp < 0.05
    assert second_half_amp > 0.2
