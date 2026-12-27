"""Phase 2 acceptance tests: modulation, cycle-checked Bus DAG, studio DSP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AutomationClip,
    AutomationLane,
    FXChain,
    ModulationRoute,
    SendRoute,
    Session,
    Timeline,
)
from vibewhl.assembly.catalog import effect_catalog
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    EnvelopeFollower,
    MacroKnob,
    MacroRoute,
    StepModulator,
    evaluate_modulator,
)
from vibewhl.fx.chain import ParallelFX
from vibewhl.fx.console import console_strip
from vibewhl.fx.dynamics import optical_leveler
from vibewhl.fx.effects import dynamic_eq
from vibewhl.fx.reverb import (
    convolve_reverb,
    generate_ir,
    shimmer_reverb,
    supermassive_reverb,
)
from vibewhl.fx.saturation import multiband_saturator
from vibewhl.fx.studio_chains import transient_shaper


def _sine_buffer(
    freq: float = 440.0,
    duration: float = 1.0,
    amp: float = 0.3,
    *,
    offset: float = 0.0,
) -> AudioBuffer:
    n = max(1, round(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq * t + offset)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _stereo_buffer(duration: float = 1.0) -> AudioBuffer:
    n = max(1, round(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    left = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    right = (0.2 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


def test_phase2_exports_and_catalog_metadata() -> None:
    import vibewhl
    from vibewhl import fx
    from vibewhl.assembly.workflow import create_studio_session

    assert callable(create_studio_session)
    for name in (
        "LFO",
        "EnvelopeFollower",
        "ADSRModulator",
        "StepModulator",
        "MacroKnob",
        "MacroRoute",
        "ModulationRoute",
        "SendRoute",
    ):
        if name in vibewhl.__all__:
            assert hasattr(vibewhl, name), name
        else:
            assert name in vibewhl._DEPRECATED_EXPORTS, name
            with pytest.warns(DeprecationWarning):
                assert hasattr(vibewhl, name), name
    for name in (
        "ParallelFX",
        "FXStage",
        "console_strip",
        "optical_leveler",
        "multiband_saturator",
        "shimmer_reverb",
        "supermassive_reverb",
        "dynamic_eq",
        "transient_shaper",
    ):
        assert name in vibewhl._DEPRECATED_EXPORTS, name
        with pytest.warns(DeprecationWarning):
            assert hasattr(vibewhl, name), name
        assert hasattr(fx, name), name
    catalog = effect_catalog()
    for name in (
        "console_strip",
        "optical_leveler",
        "multiband_saturator",
        "shimmer_reverb",
        "supermassive_reverb",
        "dynamic_eq",
        "transient_shaper",
        "parallel",
    ):
        assert name in catalog, name
        assert catalog[name]["parameters"], f"{name} missing parameter metadata"


def test_lfo_waveforms_phase_depth_unipolar_and_sync() -> None:
    tl = Timeline(bpm=120.0)
    n = SAMPLE_RATE

    sine = LFO("sine", rate_hz=2.0, depth=0.75)
    out = sine.evaluate(tl, n)
    assert out.dtype == np.float32 and out.shape == (n,)
    assert abs(float(out[0])) < 1e-6
    assert np.max(np.abs(out)) == pytest.approx(0.75, abs=1e-4)
    assert sine.rate_seconds(tl) == pytest.approx(0.5)

    # Tempo sync: 4n (one beat) = 0.5s at 120 BPM => identical to 2 Hz.
    synced = LFO(note="4n", waveform="sine")
    assert synced.rate_seconds(tl) == pytest.approx(0.5)
    assert np.allclose(
        synced.evaluate(tl, 4800), sine.evaluate(tl, 4800) / 0.75, atol=1e-5
    )

    # Quarter-cycle phase turns sine at t=0 into cosine (starts at +depth).
    shifted = LFO("sine", rate_hz=1.0, phase=0.25, depth=0.5)
    assert float(shifted.evaluate(tl, 16)[0]) == pytest.approx(0.5, abs=1e-4)

    for wf in ("tri", "saw", "square"):
        arr = LFO(wf, rate_hz=3.0, depth=0.6).evaluate(tl, 24000)
        assert np.isfinite(arr).all()
        assert np.max(np.abs(arr)) <= 0.6001
        assert np.max(arr) > 0.4 and np.min(arr) < -0.4

    unipolar = LFO("square", rate_hz=2.0, depth=0.8, unipolar=True)
    u = unipolar.evaluate(tl, 48000)
    assert u.min() >= -1e-6 and u.max() <= 0.8001
    assert unipolar.bipolar is False and unipolar.unipolar is True

    sh_a = LFO("sh", rate_hz=8.0, seed=7).evaluate(tl, 48000)
    sh_b = LFO("sh", rate_hz=8.0, seed=7).evaluate(tl, 48000)
    sh_c = LFO("sh", rate_hz=8.0, seed=8).evaluate(tl, 48000)
    assert np.array_equal(sh_a, sh_b)
    assert not np.array_equal(sh_a, sh_c)

    # Aliases and helper accessors.
    alias_lfo = LFO(waveform="triangle", freq_hz=4.0, amount=0.25, phase=0.0)
    assert alias_lfo.waveform == "tri" and alias_lfo.shape == "tri"
    assert alias_lfo.depth == 0.25
    assert alias_lfo.freq_hz == 4.0
    assert alias_lfo.at(0.0, tl) == pytest.approx(0.0, abs=1e-5)
    assert evaluate_modulator(alias_lfo, tl, 100).shape == (100,)

    with pytest.raises(ValueError):
        LFO("not-a-wave", rate_hz=1.0)
    with pytest.raises(ValueError):
        LFO("sine", rate_hz=0.0)
    with pytest.raises(ValueError):
        LFO(note="invalid")


def test_envelope_follower_adsr_and_step_modulators() -> None:
    tl = Timeline(bpm=120.0)
    n = SAMPLE_RATE
    tone = _sine_buffer(440.0, 1.0, 0.5)

    follower = EnvelopeFollower(attack_ms=2.0, release_ms=80.0)
    env = follower.process(tone)
    assert env.dtype == np.float32 and env.shape == (n,)
    assert 0.35 < float(env[-1]) < 0.6
    evaluated = follower.evaluate(tl, n, trigger=tone)
    assert np.allclose(evaluated, env)
    assert np.allclose(follower.evaluate(np.asarray(tone.data), n), env)
    assert np.all(follower.evaluate(tl, n) == 0.0)

    # Slower release retains more envelope energy after a transient.
    impulse = np.zeros((2, n), dtype=np.float32)
    impulse[:, 100:148] = 0.8
    imp_buf = AudioBuffer(impulse)
    fast = EnvelopeFollower(attack_ms=1.0, release_ms=1.0).process(imp_buf)
    slow = EnvelopeFollower(attack_ms=1.0, release_ms=1500.0).process(imp_buf)
    assert slow[24000] > fast[24000] * 2.0
    with pytest.raises(ValueError):
        EnvelopeFollower(release_ms=0.0)

    adsr = ADSRModulator(
        attack=0.25,
        decay=0.25,
        sustain=0.5,
        release=0.25,
        trigger_beat=0.0,
        gate_beats=0.75,
    )
    adsr_env = adsr.evaluate(tl, n)
    assert adsr_env.dtype == np.float32 and adsr_env.max() == pytest.approx(
        1.0, abs=1e-3
    )
    assert adsr_env[tl.beats_to_samples(0.5)] == pytest.approx(0.5, abs=0.02)
    # Release begins at beat 0.75; by beat 1.0 the envelope returns to zero.
    assert adsr_env[tl.beats_to_samples(0.8)] < 0.5
    assert float(np.max(np.abs(adsr_env[tl.beats_to_samples(1.05) :]))) < 1e-5

    short_attack = ADSRModulator(attack=4 / SAMPLE_RATE, decay=0.0, unit="seconds")
    attack_short = short_attack.evaluate(Timeline(bpm=120.0), 2)
    attack_full = short_attack.evaluate(Timeline(bpm=120.0), 4)
    assert np.array_equal(attack_short, attack_full[:2])
    assert attack_short.tolist() == pytest.approx([0.0, 0.25])

    short_decay = ADSRModulator(
        attack=0.0, decay=4 / SAMPLE_RATE, sustain=0.0, unit="seconds"
    )
    assert np.array_equal(
        short_decay.evaluate(Timeline(bpm=120.0), 2),
        short_decay.evaluate(Timeline(bpm=120.0), 4)[:2],
    )

    short_release = ADSRModulator(
        attack=0.0, decay=0.0, sustain=1.0, release=4 / SAMPLE_RATE, unit="seconds"
    )
    gate_short = short_release.evaluate(
        Timeline(bpm=120.0), 3, gate=np.array([1.0, 0.0, 0.0])
    )
    gate_full = short_release.evaluate(
        Timeline(bpm=120.0), 5, gate=np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    )
    assert np.array_equal(gate_short, gate_full[:3])

    gate = np.zeros(n, dtype=np.float32)
    gate[n // 4 : n // 2] = 1.0
    gated = ADSRModulator(attack=0.25, decay=0.25, sustain=0.5, release=0.25).evaluate(
        tl, n, gate=gate
    )
    assert gated[100] == 0.0
    assert gated.max() == pytest.approx(1.0, abs=1e-3)
    assert np.max(np.abs(gated[int(0.8 * n) :])) < 1e-5
    with pytest.raises(ValueError):
        ADSRModulator(attack=-1.0)

    steps = StepModulator([1.0, 2.0, 3.0, 4.0], note="4n")
    step_curve = steps.evaluate(tl, n)
    assert step_curve[0] == 1.0
    assert step_curve[tl.beats_to_samples(0.5)] == 1.0
    assert step_curve[tl.beats_to_samples(1.0)] == 2.0
    assert step_curve[tl.beats_to_samples(1.9)] == 2.0
    oneshot = StepModulator(values=[5.0], step_beats=0.5, loop=False, default=-1.0)
    one = oneshot.evaluate(tl, n)
    assert one[tl.beats_to_samples(0.25)] == 5.0
    assert one[tl.beats_to_samples(1.0)] == -1.0
    with pytest.raises(ValueError):
        StepModulator(step_beats=0.0)


def test_lfo_scalar_value_at_is_constant_memory(monkeypatch) -> None:
    lfo = LFO("sh", rate_hz=3.0, seed=7)
    sample = round(3600.0 * SAMPLE_RATE)
    phase = (sample / SAMPLE_RATE) * 3.0 + lfo.phase
    cycle_idx = int(np.floor(phase))
    hashed = np.sin(float(cycle_idx) * 12.9898 + float(lfo.seed) * 78.233)
    frac_hash = hashed * 43758.5453
    frac_hash -= np.floor(frac_hash)
    expected = float((2.0 * frac_hash - 1.0) * lfo.depth)

    def no_history_render(*_args, **_kwargs):
        raise AssertionError("scalar LFO lookup must not render its sample history")

    monkeypatch.setattr(lfo, "evaluate", no_history_render)
    assert lfo.value_at(3600.0, Timeline(bpm=120.0)) == pytest.approx(expected)


def test_macro_knob_one_to_many_and_session_add_macro(tmp_path: Path) -> None:
    knob = MacroKnob(
        "tone",
        value=0.5,
        routes={"pad.gain_db": (-12.0, 0.0), "pad.width": (0.5, 1.5)},
    )
    assert knob.map_value("pad.gain_db") == pytest.approx(-6.0)
    assert knob.map_value("pad.width") == pytest.approx(1.0)
    mapped = knob.mapped()
    assert mapped["pad.gain_db"] == pytest.approx(-6.0)
    assert mapped["pad.width"] == pytest.approx(1.0)

    knob.add_route("pad.pan", -1.0, 1.0, curve=2.0)
    knob.set(0.5)
    assert knob.map_value("pad.pan") == pytest.approx(-0.5)
    assert knob("pad.pan") == pytest.approx(-0.5)
    assert knob.routes[-1].min == -1.0 and knob.routes[-1].max == 1.0
    with pytest.raises(KeyError):
        knob.map_value("pad.gain_db.unknown")
    MacroRoute(
        "x"
    )  # A valid route can be constructed outside the invalid-input assertion.
    with pytest.raises(ValueError):
        knob.add_route("x", 0.0, 1.0, curve=0.0)

    session = Session(bpm=120.0, bars=1.0)
    session.add_track("pad", _stereo_buffer(1.0))
    routes = session.add_macro(knob)
    assert len(routes) == 3
    assert all(isinstance(r, ModulationRoute) for r in routes)
    curves, _ = session._build_curves(session.timeline, session.total_samples)
    assert curves[("track", "pad", "gain_db", None)].mean() == pytest.approx(
        -6.0, abs=1e-4
    )
    assert curves[("track", "pad", "width", None)].mean() == pytest.approx(
        1.0, abs=1e-4
    )
    assert curves[("track", "pad", "pan", None)].mean() == pytest.approx(-0.5, abs=1e-4)

    bundle = session.render(tmp_path / "macro", target_lufs=-14.0)
    assert bundle.mix.shape == (2, session.total_samples)
    assert np.all(np.isfinite(bundle.mix.data))


def test_universal_targets_modulators_lanes_and_clips(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    fx = (
        FXChain().delay(delay_seconds=0.05, feedback=0.2, mix=0.2).reverb(room_size=0.4)
    )
    session.add_aux("hall")
    session.add_bus("music", pan=0.0)
    session.add_track(
        "bass", _stereo_buffer(1.0), bus="music", fx=fx, sends={"hall": -12.0}
    )

    # Universal target grammar resolution.
    assert session._resolve_target("bass.gain_db")[:3] == ("track", "bass", "gain_db")
    assert session._resolve_target("bus:music.pan")[:3] == ("bus", "music", "pan")
    assert session._resolve_target("music.width")[:3] == ("bus", "music", "width")
    assert session._resolve_target("bass.send:hall")[:4] == (
        "track",
        "bass",
        "send",
        "hall",
    )
    assert session._resolve_target("bass.fx:0.feedback")[:3] == ("track", "bass", "fx")
    assert session._resolve_target("bass.fx:0.feedback")[3] == (0, "feedback")
    assert session._resolve_target("bass.reverb.wet")[3] == (1, "wet_level")
    assert session._resolve_target(
        "fx.delay.feedback", default_owner_kind="track", default_owner="bass"
    )[3] == (0, "feedback")
    with pytest.raises(ValueError):
        session._resolve_target("no_such_track.pan")
    with pytest.raises(ValueError):
        session._resolve_target("bass.fx:0.nope")

    # Flexible attach forms.
    session.add_modulation(
        "bass.pan", AutomationLane.from_pairs([(0.0, -1.0), (2.0, -1.0)])
    )
    session.add_modulation("music", "gain_db", LFO("sine", rate_hz=0.5), depth=1.0)
    session.add_modulation(
        track="bass",
        param="width",
        source=AutomationLane.from_pairs([(0.0, 0.5), (2.0, 0.5)]),
    )
    session.add_modulation(
        "bass",
        "send:hall",
        source=AutomationLane.from_pairs([(0.0, -6.0), (2.0, -6.0)]),
    )
    session.add_automation(
        "bass.fx:0.feedback", AutomationLane.from_pairs([(0.0, 0.4), (2.0, 0.4)])
    )
    session.add_modulation(
        bus="music", param="pan", source=LFO("tri", rate_hz=1.0), depth=0.25
    )
    with pytest.raises(ValueError):
        session.add_modulation("bass.pan")
    with pytest.raises(ValueError):
        session.add_modulation("bass.pan", LFO(rate_hz=1.0), mode="bogus")

    # Universal AutomationClip target on a bus is not misclassified as legacy track pan.
    session.add_clip(
        "bass",
        AutomationClip(
            lane=AutomationLane.from_pairs([(0.0, -0.8), (2.0, -0.8)], curve="linear"),
            target="bus:music.pan",
            start_beat=0.0,
            length_beats=2.0,
        ),
    )
    assert session._legacy_clip_category("bass", "bus:music.pan") is None
    assert session._legacy_clip_category("bass", "volume") == "volume"
    assert session._legacy_clip_category("bass", "bass.pan") == "pan"

    curves, fx_curves = session._build_curves(session.timeline, session.total_samples)
    assert np.allclose(curves[("track", "bass", "pan", None)], -1.0)
    assert np.allclose(curves[("track", "bass", "width", None)], 0.5)
    assert np.allclose(curves[("track", "bass", "send", "hall")], -6.0)
    # The clip replaces the bus pan only while it is placed; the earlier LFO
    # route remains active outside that interval.
    pan_curve = curves[("bus", "music", "pan", None)]
    clip_end = session.timeline.beats_to_samples(2.0)
    assert np.allclose(pan_curve[:clip_end], -0.8)
    prior_lfo = 0.25 * LFO("tri", rate_hz=1.0).evaluate(
        session.timeline, session.total_samples
    )
    assert np.allclose(pan_curve[clip_end:], prior_lfo[clip_end:])
    # Bus gain LFO is additive to static gain 0 and spans +/-1 around it.
    gain_curve = curves[("bus", "music", "gain_db", None)]
    assert gain_curve.min() < -0.3 and gain_curve.max() > 0.3
    assert ("track", "bass", 0) in fx_curves
    assert np.allclose(fx_curves[("track", "bass", 0)]["feedback"], 0.4, atol=1e-4)

    bundle = session.render(tmp_path / "universal", target_lufs=-14.0)
    assert bundle.mix.shape == (2, session.total_samples)
    assert np.all(np.isfinite(bundle.mix.data))
    # Bass stem panned hard left by the AutomationLane.
    stem = bundle.stems["bass"]
    l_rms = float(np.sqrt(np.mean(stem.data[0] ** 2)))
    r_rms = float(np.sqrt(np.mean(stem.data[1] ** 2)))
    assert l_rms > r_rms * 8.0
    assert bundle.bus_stems["hall"].rms_dbfs() > -60.0

    # FX stage parameter modulation actually changes rendered audio.
    plain = Session(bpm=120.0, bars=1.0)
    plain.add_track("gain", _sine_buffer(440.0, 1.0))
    mod = Session(bpm=120.0, bars=1.0)
    mod.add_track("gain", _sine_buffer(440.0, 1.0), fx=FXChain().gain(0.0))
    mod.add_automation(
        "gain.fx:0.gain_db", AutomationLane.from_pairs([(0.0, -12.0), (2.0, -12.0)])
    )
    b_plain = plain.render(tmp_path / "plain", target_lufs=-14.0)
    b_mod = mod.render(tmp_path / "mod", target_lufs=-14.0)
    assert b_mod.stems["gain"].rms_dbfs() < b_plain.stems["gain"].rms_dbfs() - 6.0


def test_bus_dag_cycle_detection_validation_and_render(tmp_path: Path) -> None:
    cyc = Session(bpm=120.0, bars=1.0)
    cyc.add_bus("bus_a", output_bus="bus_b")
    cyc.add_bus("bus_b", output_bus="bus_a")
    bad_dir = tmp_path / "cycle_out"
    with pytest.raises(ValueError, match=r"cycle.*bus_a -> bus_b -> bus_a"):
        cyc.render(bad_dir)
    assert not bad_dir.exists()

    self_loop = Session(bpm=120.0, bars=1.0)
    self_loop.add_bus("loop", output_bus="loop")
    with pytest.raises(ValueError, match="cycle"):
        self_loop.render(tmp_path / "self_loop")

    send_cycle = Session(bpm=120.0, bars=1.0)
    send_cycle.add_bus("a", sends={"b": 0.0})
    send_cycle.add_bus("b", sends={"a": 0.0})
    with pytest.raises(ValueError, match="cycle"):
        send_cycle.render(tmp_path / "send_cycle")

    unknown = Session(bpm=120.0, bars=1.0)
    unknown.add_bus("a", output_bus="missing")
    with pytest.raises(ValueError, match="unknown Bus"):
        unknown.render(tmp_path / "unknown")

    # Valid 3-tier DAG: track kick -> drums bus -> all_music bus -> master.
    session = Session(bpm=120.0, bars=1.0)
    session.add_bus("drums", fader_db=-1.0)
    session.add_bus("all_music", output_bus="master", fader_db=-1.5)
    session.buses["drums"].output_bus = "all_music"
    session.add_track("kick", _sine_buffer(80.0, 1.0, 0.5), bus="drums")
    session.add_track("guitar", _sine_buffer(330.0, 1.0, 0.25), bus="all_music")
    assert session._bus_order() == ["drums", "all_music"]
    bundle = session.render(tmp_path / "dag", target_lufs=-14.0, save_bus_stems=True)
    assert bundle.bus_stems_dir == tmp_path / "dag" / "bus_stems"
    assert (bundle.bus_stems_dir / "drums.wav").exists()
    assert (bundle.bus_stems_dir / "all_music.wav").exists()
    assert set(bundle.bus_stems) == {"drums", "all_music"}
    assert np.all(np.isfinite(bundle.mix.data))
    # The downstream all_music bus includes the upstream drums submix.
    control = Session(bpm=120.0, bars=1.0)
    control.add_bus("all_music", output_bus="master", fader_db=-1.5)
    control.add_track("guitar", _sine_buffer(330.0, 1.0, 0.25), bus="all_music")
    control_bundle = control.render(tmp_path / "dag_control", save_bus_stems=True)
    assert not np.allclose(
        bundle.bus_stems["all_music"].data, control_bundle.bus_stems["all_music"].data
    )
    assert (
        _band_power(bundle.bus_stems["all_music"], 80.0)
        > _band_power(control_bundle.bus_stems["all_music"], 80.0) * 2.0
    )

    # Selective bus stem export writes only the requested bus.
    bundle2 = session.render(tmp_path / "dag", save_bus_stems="drums")
    assert bundle2.bus_stems_dir is not None
    assert sorted(p.name for p in bundle2.bus_stems_dir.iterdir()) == ["drums.wav"]


def test_pre_post_sidechain_only_sends_and_bus_sidechain(tmp_path: Path) -> None:
    # Pre-fader vs post-fader send under a -12 dB fader.
    session = Session(bpm=120.0, bars=1.0)
    session.add_aux("pre_aux")
    session.add_aux("post_aux")
    session.add_track(
        "pre_track",
        _sine_buffer(440.0, 1.0, 0.3),
        fader_db=-12.0,
        sends={"pre_aux": SendRoute("pre_aux", 0.0, pre_fader=True)},
    )
    session.add_track(
        "post_track",
        _sine_buffer(440.0, 1.0, 0.3),
        fader_db=-12.0,
        sends=[SendRoute("post_aux", 0.0, pre_fader=False)],
    )
    bundle = session.render(tmp_path / "sends", target_lufs=-14.0)
    pre_rms = bundle.bus_stems["pre_aux"].rms_dbfs()
    post_rms = bundle.bus_stems["post_aux"].rms_dbfs()
    assert pre_rms > post_rms + 10.0

    # Sidechain-only send contributes trigger signal but zero audible bus input.
    sc_session = Session(bpm=120.0, bars=1.0)
    sc_session.add_aux("key")
    sc_session.add_bus("ducked")
    sc_session.add_bus("clean")
    hit = _sine_buffer(120.0, 1.0, 0.7)
    sc_session.add_track(
        "kick",
        hit,
        sends={"key": SendRoute("key", 0.0, sidechain_only=True)},
    )
    body = _sine_buffer(440.0, 1.0, 0.35)
    sc_session.add_track("body_ducked", body, bus="ducked")
    sc_session.add_track("body_clean", body, bus="clean")
    sc_session.add_sidechain(
        target="ducked",
        trigger="key",
        threshold_db=-36.0,
        ratio=8.0,
        attack_ms=2.0,
        release_ms=40.0,
    )
    sc_bundle = sc_session.render(
        tmp_path / "sc", target_lufs=-14.0, save_bus_stems=True
    )
    assert sc_bundle.bus_stems["key"].rms_dbfs() <= -100.0
    assert (
        sc_bundle.bus_stems["ducked"].rms_dbfs()
        < sc_bundle.bus_stems["clean"].rms_dbfs() - 6.0
    )


def test_fxchain_per_slot_null_mix_enabled_and_parameter_metadata() -> None:
    dry = _stereo_buffer(0.25)
    factories = [
        lambda: FXChain().delay(delay_seconds=0.05, feedback=0.4, mix=0.0),
        lambda: FXChain().reverb(room_size=0.8, mix=0.0),
        lambda: FXChain().bitcrusher(bits=4, mix=0.0),
        lambda: FXChain().console_strip(mix=0.0),
        lambda: FXChain().optical_leveler(mix=0.0),
        lambda: FXChain().multiband_saturator(mix=0.0),
        lambda: FXChain().shimmer_reverb(rt60_sec=2.5, mix=0.0),
        lambda: FXChain().dynamic_eq(mix=0.0),
        lambda: FXChain().distortion(drive_db=18.0, enabled=False),
        lambda: FXChain().delay(enabled=False, stage_mix=0.0),
    ]
    for factory in factories:
        out = factory().process(dry)
        assert np.array_equal(out.data, dry.data)
        assert out.shape == dry.shape

    # Slot mutation via convenience methods and direct attributes.
    chain = FXChain().distortion(drive_db=18.0).reverb(room_size=0.8).bitcrusher(bits=3)
    assert len(chain) == 3
    chain.set_mix(0, 0.0)
    chain.set_enabled(1, False)
    chain.stages[2].mix = 0.0
    assert np.array_equal(chain.process(dry).data, dry.data)
    chain.set_mix(0, 1.0)
    chain.set_enabled(1, True)
    chain.stages[2].mix = 0.5
    assert chain.get_stage(0).mix == 1.0
    assert chain[1].enabled is True
    assert not np.array_equal(chain.process(dry).data, dry.data)

    # Parameter capture, aliases, rebuild/fresh stage, and plug-in metadata.
    chain2 = (
        FXChain()
        .highpass(90.0)
        .delay(delay_seconds=0.1, feedback=0.3)
        .reverb(room_size=0.6)
        .distortion(drive_db=9.0)
    )
    assert chain2[0].params["cutoff_hz"] == 90.0
    assert chain2.get_stage(1).get_param("time") == pytest.approx(0.1)
    chain2.set_stage_param(1, "time", 0.2)
    assert chain2.get_stage(1).get_param("delay_seconds") == pytest.approx(0.2)
    rebuilt = chain2.get_stage(1).make_processor({"feedback": 0.75})
    assert float(rebuilt.feedback) == pytest.approx(0.75, abs=1e-5)
    fresh = chain2.get_stage(1).fresh_stage({"delay_seconds": 0.05})
    assert float(fresh.processor.delay_seconds) == pytest.approx(0.05, abs=1e-5)
    assert fresh.enabled is True and fresh.mix == 1.0
    plugin_param = FXChain().add_processor(
        __import__("pedalboard").Compressor(threshold_db=-21.0)
    )
    assert plugin_param[0].get_param("threshold_db") == pytest.approx(-21.0)
    plugin_param.set_stage_param(0, "threshold_db", -25.0)
    assert plugin_param[0].get_param("threshold_db") == pytest.approx(-25.0)

    # Inline parameter modulation: replace/add/multiply semantics and validation.
    tl = Timeline(bpm=120.0)
    buf = _sine_buffer(1000.0, 0.1, 0.2)
    lane = AutomationLane.from_pairs([(0.0, -12.0), (2.0, -12.0)], curve="linear")
    replaced = FXChain().gain(0.0).modulate_param(0, "gain_db", lane, mode="replace")
    out = replaced.process(buf, timeline=tl)
    assert out.rms_dbfs() - buf.rms_dbfs() == pytest.approx(-12.0, abs=0.2)
    added = (
        FXChain().gain(-3.0).modulate_param("gain", "gain", lane, depth=0.5, mode="add")
    )
    out2 = added.process(buf, timeline=tl)
    assert out2.rms_dbfs() - buf.rms_dbfs() == pytest.approx(-3.0 - 6.0, abs=0.2)
    mult = (
        FXChain()
        .gain(-6.0)
        .modulate_param(0, "gain_db", lane, depth=1.0, mode="multiply")
    )
    out3 = mult.process(buf, timeline=tl)
    assert out3.rms_dbfs() - buf.rms_dbfs() == pytest.approx(
        -6.0 * (1.0 - 12.0), abs=0.5
    )
    impulse_data = np.zeros((2, SAMPLE_RATE), dtype=np.float32)
    impulse_data[:, 0] = 1.0
    impulse = AudioBuffer(impulse_data)
    lfo_mod = (
        FXChain()
        .delay(delay_seconds=0.03, feedback=0.35, mix=1.0)
        .modulate_param(0, "feedback", LFO("sine", rate_hz=0.5), depth=0.25)
    )
    out4 = lfo_mod.process(impulse, timeline=tl)
    static_echo = (
        FXChain()
        .delay(delay_seconds=0.03, feedback=0.35, mix=1.0)
        .process(impulse, timeline=tl)
    )
    first_echo = round(0.03 * SAMPLE_RATE)
    second_echo = 2 * first_echo
    assert np.max(np.abs(out4.data[:, first_echo - 8 : first_echo + 8])) > 0.05
    assert np.max(np.abs(out4.data[:, second_echo - 8 : second_echo + 8])) > 0.005
    assert not np.allclose(out4.data, static_echo.data)
    assert np.all(np.isfinite(out4.data))
    with pytest.raises(KeyError):
        FXChain().gain(0.0).modulate_param(0, "no_such_param", lane)
    with pytest.raises(ValueError):
        FXChain().gain(0.0).modulate_param(0, "gain_db", lane, mode="bogus")


def test_parallel_fx_class_instance_and_direct_container() -> None:
    buf = _sine_buffer(440.0, 0.25, 0.3)
    wet = FXChain().distortion(drive_db=18.0)
    wet_out = wet.process(buf).data

    class_chain = FXChain.parallel(
        [None, FXChain().distortion(drive_db=18.0)], weights=[0.7, 0.3]
    )
    expected = (0.7 * buf.data + 0.3 * wet_out).astype(np.float32)
    assert np.allclose(class_chain.process(buf).data, expected, atol=1e-5)
    assert class_chain[0].name == "parallel"
    assert isinstance(class_chain[0].processor, ParallelFX)

    instance_chain = FXChain().parallel(chains=[None, wet], weights=[1.0, 0.0])
    assert np.array_equal(instance_chain.process(buf).data, buf.data)

    # Default weights are 1/n; all-empty branch gives exact dry.
    default_par = FXChain.parallel([None, None], weights=None)
    assert np.allclose(default_par.process(buf).data, buf.data, atol=1e-6)
    dry_par = FXChain.parallel([wet], enabled=False)
    assert np.array_equal(dry_par.process(buf).data, buf.data)
    mix_par = FXChain.parallel([wet], weights=[1.0], mix=0.0)
    assert np.array_equal(mix_par.process(buf).data, buf.data)

    direct = ParallelFX([None, wet], weights=[0.6, 0.4])
    assert np.allclose(
        direct.process(buf).data, (0.6 * buf.data + 0.4 * wet_out), atol=1e-5
    )
    direct.enabled = False
    assert np.array_equal(direct.process(buf).data, buf.data)
    direct.enabled = True
    direct.mix = 0.0
    assert np.array_equal(direct.process(buf).data, buf.data)
    direct.mix = 0.5
    expected_half = 0.5 * buf.data + 0.5 * (0.6 * buf.data + 0.4 * wet_out)
    assert np.allclose(direct.process(buf).data, expected_half, atol=1e-5)
    with pytest.raises(ValueError):
        ParallelFX([])
    with pytest.raises(ValueError):
        ParallelFX([None, wet], weights=[1.0])


def _band_power(buf: AudioBuffer, freq: float) -> float:
    spectrum = np.abs(np.fft.rfft(buf.data[0]))
    freqs = np.fft.rfftfreq(buf.num_samples, 1.0 / SAMPLE_RATE)
    mask = (freqs > freq * 0.75) & (freqs < freq * 1.25)
    return float(np.mean(spectrum[mask] ** 2))


def test_external_keyed_dynamic_eq_band_selectivity(tmp_path: Path) -> None:
    n = SAMPLE_RATE
    target = _sine_buffer(3000.0, 1.0, 0.35)
    trigger_silence = AudioBuffer.silence(n)
    trigger_off_band = _sine_buffer(200.0, 1.0, 0.8)
    trigger_in_band = _sine_buffer(3000.0, 1.0, 0.4)

    out_silence = dynamic_eq(
        target,
        freq_hz=3000.0,
        q=1.4,
        threshold_db=-24.0,
        max_cut_db=6.0,
        trigger=trigger_silence,
    )
    out_off = dynamic_eq(
        target,
        freq_hz=3000.0,
        q=1.4,
        threshold_db=-24.0,
        max_cut_db=6.0,
        trigger=trigger_off_band,
    )
    out_hot = dynamic_eq(
        target,
        freq_hz=3000.0,
        q=1.4,
        threshold_db=-24.0,
        max_cut_db=6.0,
        trigger=trigger_in_band,
    )
    assert np.allclose(out_silence.data, target.data, atol=1e-6)
    assert np.allclose(out_off.data, target.data, atol=1e-6)
    cut_db = 10.0 * np.log10(
        (_band_power(out_hot, 3000.0) + 1e-18) / (_band_power(target, 3000.0) + 1e-18)
    )
    assert -6.4 < cut_db < -4.0

    chain_hot = FXChain().dynamic_eq(
        freq_hz=3000.0,
        q=1.4,
        threshold_db=-24.0,
        max_cut_db=6.0,
        trigger=trigger_off_band,
    )
    chain_out = chain_hot.process(target)
    assert np.allclose(chain_out.data, target.data, atol=1e-6)
    assert np.all(np.isfinite(out_hot.data))

    # External trigger also composes with session render state.
    session = Session(bpm=120.0, bars=1.0)
    session.add_track(
        "lead", target, fx=FXChain().dynamic_eq(freq_hz=3000.0, trigger=trigger_in_band)
    )
    bundle = session.render(tmp_path / "deq")
    assert np.all(np.isfinite(bundle.mix.data))


def test_transient_shaper_level_independence_and_fxchain() -> None:
    n = SAMPLE_RATE
    burst = np.zeros(n, dtype=np.float32)
    start = SAMPLE_RATE // 4
    length = SAMPLE_RATE // 4
    bt = np.arange(length, dtype=np.float64) / SAMPLE_RATE
    burst[start : start + length] = (
        0.25 * np.sin(2.0 * np.pi * 300.0 * bt) * np.exp(-bt / 0.12)
    ).astype(np.float32)

    att_window = slice(start, start + round(0.015 * SAMPLE_RATE))
    tail_window = slice(
        start + round(0.08 * SAMPLE_RATE), start + round(0.20 * SAMPLE_RATE)
    )
    attack_gains: list[float] = []
    tail_gains: list[float] = []
    for peak_db in (-36.0, -24.0, -12.0, -3.0):
        scale = 10.0 ** ((peak_db - 20.0 * np.log10(np.max(np.abs(burst)))) / 20.0)
        src = AudioBuffer(np.vstack([burst, burst]) * scale)
        # Neutral is bit-identical.
        neutral = transient_shaper(src, attack=0.0, sustain=0.0)
        assert np.array_equal(neutral.data, src.data)
        shaped = transient_shaper(src, attack=0.8, sustain=-0.6)
        chain_shaped = FXChain().transient_shaper(attack=0.8, sustain=-0.6).process(src)
        assert np.allclose(chain_shaped.data, shaped.data)
        assert np.all(np.isfinite(shaped.data))
        in_att = np.max(np.abs(src.data[:, att_window]))
        out_att = np.max(np.abs(shaped.data[:, att_window]))
        in_tail = np.sqrt(np.mean(src.data[:, tail_window] ** 2))
        out_tail = np.sqrt(np.mean(shaped.data[:, tail_window] ** 2))
        attack_gains.append(float(out_att / in_att))
        tail_gains.append(float(out_tail / in_tail))

    assert all(g > 1.8 for g in attack_gains)
    assert all(g < 0.98 for g in tail_gains)
    assert max(attack_gains) - min(attack_gains) < 1e-4
    assert max(tail_gains) - min(tail_gains) < 1e-4


def test_console_strip_eq_compression_warmth_and_chain() -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    def sine(freq: float, amp: float = 0.2) -> AudioBuffer:
        sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return AudioBuffer(np.vstack([sig, sig]))

    # Low shelf boost and high shelf cut around their target bands.
    low_in = sine(60.0)
    low_out = console_strip(low_in, low_db=6.0, ratio=1.0, threshold_db=0.0)
    f, p_in = signal.welch(low_in.data[0], fs=SAMPLE_RATE, nperseg=8192)
    _, p_out = signal.welch(low_out.data[0], fs=SAMPLE_RATE, nperseg=8192)
    i60 = int(np.argmin(np.abs(f - 60.0)))
    low_gain_db = 10.0 * np.log10((p_out[i60] + 1e-18) / (p_in[i60] + 1e-18))
    assert low_gain_db > 3.0

    high_in = sine(10000.0)
    high_out = console_strip(high_in, high_db=-6.0, ratio=1.0, threshold_db=0.0)
    _, p_in = signal.welch(high_in.data[0], fs=SAMPLE_RATE, nperseg=8192)
    _, p_out = signal.welch(high_out.data[0], fs=SAMPLE_RATE, nperseg=8192)
    i10k = int(np.argmin(np.abs(f - 10000.0)))
    high_gain_db = 10.0 * np.log10((p_out[i10k] + 1e-18) / (p_in[i10k] + 1e-18))
    assert high_gain_db < -2.0

    # VCA compressor attenuates loud signals much more than quiet ones.
    quiet = sine(1000.0, 0.05)
    loud = sine(1000.0, 0.5)
    kw = {"low_db": 0.0, "high_db": 0.0, "low_mid_db": 0.0, "high_mid_db": 0.0}
    quiet_out = console_strip(quiet, threshold_db=-30.0, ratio=4.0, **kw)
    loud_out = console_strip(loud, threshold_db=-30.0, ratio=4.0, **kw)
    quiet_gain = quiet_out.rms_dbfs() - quiet.rms_dbfs()
    loud_gain = loud_out.rms_dbfs() - loud.rms_dbfs()
    assert loud_gain < quiet_gain - 6.0

    # Neutral unity configuration, silence, warmth finite/DC-safe, chain stage.
    unity = console_strip(loud, ratio=1.0, threshold_db=0.0, **kw)
    assert np.allclose(unity.data, loud.data, atol=1e-6)
    assert np.all(console_strip(AudioBuffer.silence(1024)).data == 0.0)
    warm = console_strip(loud, ratio=1.0, threshold_db=0.0, warmth=0.5, **kw)
    assert np.all(np.isfinite(warm.data))
    assert abs(float(np.mean(warm.data))) < 1e-6
    chain = FXChain().console_strip(
        hpf_hz=40.0, lpf_hz=12000.0, low_db=2.0, threshold_db=-12.0
    )
    assert chain[0].name == "console_strip"
    chain_out = chain.process(loud)
    assert chain_out.shape == loud.shape and np.all(np.isfinite(chain_out.data))
    assert chain[0].get_param("hpf_hz") == 40.0


def test_optical_leveler_program_dependence_limit_mix_and_chain() -> None:
    quiet = _sine_buffer(1000.0, 1.0, 0.05)
    loud = _sine_buffer(1000.0, 1.0, 0.5)
    q_out = optical_leveler(quiet, threshold_db=-30.0, ratio=4.0)
    l_out = optical_leveler(loud, threshold_db=-30.0, ratio=4.0)
    q_gain = q_out.rms_dbfs() - quiet.rms_dbfs()
    l_gain = l_out.rms_dbfs() - loud.rms_dbfs()
    assert l_gain < q_gain - 6.0
    assert np.all(np.isfinite(l_out.data))

    limited = optical_leveler(loud, threshold_db=-30.0, ratio=4.0, mode="limit")
    assert limited.rms_dbfs() < l_out.rms_dbfs()
    assert np.all(np.isfinite(limited.data))
    assert np.allclose(optical_leveler(loud, mix=0.0).data, loud.data)
    assert np.all(optical_leveler(AudioBuffer.silence(2048)).data == 0.0)
    with pytest.raises(ValueError):
        optical_leveler(loud, mode="bogus")
    chain = FXChain().optical_leveler(mode="limit", threshold_db=-20.0, mix=1.0)
    assert chain[0].name == "optical_leveler"
    assert np.all(np.isfinite(chain.process(loud).data))
    assert np.array_equal(
        FXChain().optical_leveler(mix=0.0).process(loud).data, loud.data
    )


def test_optical_limiter_feedback_ratio_tracks_two_sustained_levels() -> None:
    t = np.arange(2 * SAMPLE_RATE, dtype=np.float64) / SAMPLE_RATE
    measured: list[tuple[float, float]] = []
    for amplitude in (0.2, 0.6):
        samples = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        source = AudioBuffer(np.vstack([samples, samples]))
        result = optical_leveler(
            source,
            threshold_db=-30.0,
            ratio=12.0,
            attack_ms=1.0,
            release_ms=100.0,
            slow_release_ms=400.0,
            makeup_db=0.0,
            mode="limit",
            mix=1.0,
            harmonics=0.0,
        )
        first_250_rms = AudioBuffer(result.data[:, : SAMPLE_RATE // 4]).rms_dbfs()
        steady_rms = AudioBuffer(result.data[:, SAMPLE_RATE:]).rms_dbfs()
        assert abs(first_250_rms - steady_rms) < 4.0
        measured.append((source.rms_dbfs(), steady_rms))
    input_delta = measured[1][0] - measured[0][0]
    output_delta = measured[1][1] - measured[0][1]
    assert input_delta == pytest.approx(20.0 * np.log10(3.0), abs=0.05)
    assert output_delta / input_delta == pytest.approx(1.0 / 12.0, abs=0.04)


def test_multiband_saturator_styles_validation_and_chain() -> None:
    src = _sine_buffer(120.0, 0.5, 0.3)
    outputs = {}
    for style in ("tube", "tape", "transistor", "fuzz"):
        out = multiband_saturator(
            src, style=style, drive_db=12.0, oversample=4, auto_gain=True
        )
        assert out.shape == src.shape and out.data.dtype == np.float32
        assert np.all(np.isfinite(out.data))
        assert not np.array_equal(out.data, src.data)
        outputs[style] = out
    assert not np.allclose(outputs["tube"].data, outputs["fuzz"].data)
    # Auto-gain keeps RMS in a sane range relative to the input.
    assert abs(outputs["tube"].rms_dbfs() - src.rms_dbfs()) < 3.0
    assert np.array_equal(multiband_saturator(src, mix=0.0).data, src.data)
    # 0 dB drive still waveshapes rather than bypassing.
    assert not np.array_equal(
        multiband_saturator(src, drive_db=0.0, style="tape").data, src.data
    )
    with pytest.raises(ValueError):
        multiband_saturator(src, style="bogus", mix=0.0)
    with pytest.raises(ValueError):
        multiband_saturator(src, crossover_hz=(800.0, 120.0, 4000.0))
    chain = FXChain().multiband_saturator(
        style="transistor", drive_db=10.0, oversample=2
    )
    assert chain[0].name == "multiband_saturator"
    chain_out = chain.process(src)
    assert chain_out.shape == src.shape and np.all(np.isfinite(chain_out.data))


def test_true_stereo_ir_convolution_shimmer_and_chain(tmp_path: Path) -> None:
    ir2 = generate_ir("concert_hall")
    ir4 = generate_ir("concert_hall", true_stereo=True)
    assert ir2.shape[0] == 2 and ir4.shape[0] == 4
    assert ir2.shape[1] == ir4.shape[1] > SAMPLE_RATE
    assert np.array_equal(ir2, generate_ir("concert_hall"))
    assert np.array_equal(ir4, generate_ir("concert_hall", true_stereo=True))
    assert np.all(np.isfinite(ir4))
    with pytest.raises(ValueError):
        generate_ir("nope")

    n = SAMPLE_RATE // 2
    left_only = AudioBuffer(
        np.vstack([_sine_buffer(440.0, 0.5).data[0], np.zeros(n, dtype=np.float32)])
    )

    # 4-channel IR [LL, LR, RL, RR]: an LR-only tap sends L input to right output only.
    ir_lr = np.zeros((128, 4), dtype=np.float32)
    ir_lr[0, 1] = 1.0
    lr_path = tmp_path / "true_stereo_ir.wav"
    sf.write(lr_path, ir_lr, SAMPLE_RATE)
    out_lr = convolve_reverb(
        left_only, ir_path=lr_path, mix=1.0, hp_hz=0.0, lp_hz=20000.0
    )
    assert float(np.sqrt(np.mean(out_lr.data[0] ** 2))) < 1e-8
    assert float(np.sqrt(np.mean(out_lr.data[1] ** 2))) > 0.1

    # 2-channel IR remains dual-mono: left IR feeds left input only.
    ir_2 = np.zeros((128, 2), dtype=np.float32)
    ir_2[0, 0] = 1.0
    path2 = tmp_path / "stereo_ir.wav"
    sf.write(path2, ir_2, SAMPLE_RATE)
    out2 = convolve_reverb(left_only, ir_path=path2, mix=1.0, hp_hz=0.0, lp_hz=20000.0)
    assert float(np.sqrt(np.mean(out2.data[0] ** 2))) > 0.1
    assert float(np.sqrt(np.mean(out2.data[1] ** 2))) < 1e-8

    # Mono IR is accepted and duplicated to stereo.
    mono_path = tmp_path / "mono_ir.wav"
    sf.write(mono_path, np.array([1.0, 0.0, 0.0], dtype=np.float32), SAMPLE_RATE)
    out_mono = convolve_reverb(
        left_only, ir_path=mono_path, mix=1.0, hp_hz=0.0, lp_hz=20000.0
    )
    assert out_mono.shape == left_only.shape and np.all(np.isfinite(out_mono.data))

    # Shimmer and supermassive produce finite, non-zero tails with distinct presets.
    src = _sine_buffer(660.0, 0.3, 0.25)
    sh = shimmer_reverb(src, preset="shimmer", rt60_sec=2.5)
    sm = supermassive_reverb(src, rt60_sec=2.5)
    assert sh.shape == src.shape and sm.shape == src.shape
    assert np.all(np.isfinite(sh.data)) and np.all(np.isfinite(sm.data))
    assert sh.rms_dbfs() > -60.0 and sm.rms_dbfs() > -60.0
    assert not np.array_equal(sh.data, sm.data)
    assert np.all(shimmer_reverb(AudioBuffer.silence(1024)).data == 0.0)

    chain = (
        FXChain()
        .shimmer_reverb(rt60_sec=2.5)
        .supermassive_reverb(rt60_sec=2.5)
        .convolution_reverb(preset="tight_room", mix=0.2)
    )
    chain_out = chain.process(src)
    assert chain_out.shape == src.shape and np.all(np.isfinite(chain_out.data))
    assert chain[0].name == "shimmer_reverb"
    assert chain[1].name == "supermassive_reverb"
    assert chain[2].name == "convolution_reverb"


def test_convolve_reverb_shared_rfft_matches_fftconvolve_and_edge_cases() -> None:
    from scipy.signal import butter, fftconvolve, sosfilt

    from vibewhl.fx.reverb import _apply_ir, _ir_spectrum_cached

    rng = np.random.default_rng(1234)
    n = SAMPLE_RATE // 2
    buf = AudioBuffer(rng.standard_normal((2, n)).astype(np.float32) * 0.25)

    def _ref_apply_ir(
        data: np.ndarray, ir: np.ndarray, hp_hz: float, lp_hz: float
    ) -> np.ndarray:
        if ir.ndim == 2 and ir.shape[0] == 4:
            wet_l = (
                fftconvolve(data[0], ir[0], mode="full")[:n]
                + fftconvolve(data[1], ir[2], mode="full")[:n]
            )
            wet_r = (
                fftconvolve(data[0], ir[1], mode="full")[:n]
                + fftconvolve(data[1], ir[3], mode="full")[:n]
            )
        else:
            wet_l = fftconvolve(data[0], ir[0], mode="full")[:n]
            wet_r = fftconvolve(data[1], ir[1], mode="full")[:n]
        wet_arr = np.vstack([wet_l, wet_r]).astype(np.float32)
        if hp_hz > 20.0:
            sos_hp = butter(
                2,
                min(hp_hz, SAMPLE_RATE * 0.45),
                btype="high",
                fs=SAMPLE_RATE,
                output="sos",
            )
            wet_arr[0] = sosfilt(sos_hp, wet_arr[0]).astype(np.float32)
            wet_arr[1] = sosfilt(sos_hp, wet_arr[1]).astype(np.float32)
        if lp_hz < SAMPLE_RATE * 0.45:
            sos_lp = butter(2, lp_hz, btype="low", fs=SAMPLE_RATE, output="sos")
            wet_arr[0] = sosfilt(sos_lp, wet_arr[0]).astype(np.float32)
            wet_arr[1] = sosfilt(sos_lp, wet_arr[1]).astype(np.float32)
        return wet_arr

    # 1. 4-channel true-stereo preset matches fftconvolve reference within 1e-5 and caches spectrum.
    ir4 = generate_ir("concert_hall", true_stereo=True)
    ref4 = _ref_apply_ir(buf.data, ir4, hp_hz=250.0, lp_hz=7500.0)
    _ir_spectrum_cached.cache_clear()
    out4_first = convolve_reverb(
        buf,
        preset="concert_hall",
        mix=1.0,
        hp_hz=250.0,
        lp_hz=7500.0,
        true_stereo=True,
    )
    hits_after_first = _ir_spectrum_cached.cache_info().hits
    out4_second = convolve_reverb(
        buf,
        preset="concert_hall",
        mix=1.0,
        hp_hz=250.0,
        lp_hz=7500.0,
        true_stereo=True,
    )
    assert _ir_spectrum_cached.cache_info().hits == hits_after_first + 1
    assert np.array_equal(out4_first.data, out4_second.data)
    fade_n = round(15.0 * 0.001 * SAMPLE_RATE)
    assert (
        float(np.max(np.abs(out4_first.data[:, : n - fade_n] - ref4[:, : n - fade_n])))
        < 1e-5
    )
    assert float(np.max(np.abs(out4_first.data[:, -1]))) == 0.0

    # 2. 2-channel dual-mono preset matches fftconvolve reference within 1e-5 before default fade-out.
    ir2 = generate_ir("concert_hall", true_stereo=False)
    ref2 = _ref_apply_ir(buf.data, ir2, hp_hz=250.0, lp_hz=7500.0)
    out2 = convolve_reverb(
        buf,
        preset="concert_hall",
        mix=1.0,
        hp_hz=250.0,
        lp_hz=7500.0,
        true_stereo=False,
    )
    assert (
        float(np.max(np.abs(out2.data[:, : n - fade_n] - ref2[:, : n - fade_n]))) < 1e-5
    )
    assert float(np.max(np.abs(out2.data[:, -1]))) == 0.0

    # 3. Direct _apply_ir calls with arbitrary uncached NumPy arrays match fftconvolve before fade-out.
    custom_ir4 = rng.standard_normal((4, 256)).astype(np.float32) * 0.1
    custom_out4 = _apply_ir(buf, custom_ir4, hp_hz=120.0, lp_hz=9000.0)
    custom_ref4 = _ref_apply_ir(buf.data, custom_ir4, hp_hz=120.0, lp_hz=9000.0)
    assert (
        float(
            np.max(np.abs(custom_out4[:, : n - fade_n] - custom_ref4[:, : n - fade_n]))
        )
        < 1e-5
    )

    custom_ir2 = rng.standard_normal((2, 256)).astype(np.float32) * 0.1
    custom_out2 = _apply_ir(buf, custom_ir2, hp_hz=0.0, lp_hz=24000.0)
    custom_ref2 = _ref_apply_ir(buf.data, custom_ir2, hp_hz=0.0, lp_hz=24000.0)
    assert (
        float(
            np.max(np.abs(custom_out2[:, : n - fade_n] - custom_ref2[:, : n - fade_n]))
        )
        < 1e-5
    )

    # 4. Edge cases: zero-length input buffer and empty IRs.
    empty_buf = AudioBuffer.silence(0)
    assert convolve_reverb(empty_buf, preset="concert_hall").shape == (2, 0)
    assert _apply_ir(empty_buf, custom_ir4, hp_hz=250.0, lp_hz=7500.0).shape == (2, 0)
    empty_ir_out4 = _apply_ir(
        buf, np.zeros((4, 0), dtype=np.float32), hp_hz=250.0, lp_hz=7500.0
    )
    empty_ir_out2 = _apply_ir(
        buf, np.zeros((2, 0), dtype=np.float32), hp_hz=250.0, lp_hz=7500.0
    )
    assert empty_ir_out4.shape == (2, n) and np.all(empty_ir_out4 == 0.0)
    assert empty_ir_out2.shape == (2, n) and np.all(empty_ir_out2 == 0.0)


def test_load_ir_channels_caches_and_invalidates_on_disk_change(
    tmp_path: Path, monkeypatch
) -> None:
    import os

    from vibewhl.fx.reverb import _load_ir_channels, _load_ir_channels_cached

    _load_ir_channels_cached.cache_clear()
    ir_path = tmp_path / "cached_ir.wav"

    ir_a = np.zeros((128, 2), dtype=np.float32)
    ir_a[0, 0] = 1.0
    ir_a[4, 1] = 1.0
    sf.write(ir_path, ir_a, SAMPLE_RATE)

    read_calls = 0
    real_read = sf.read

    def _counting_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)

    monkeypatch.setattr(sf, "read", _counting_read)

    # Repeated reads reuse cached array without hitting soundfile.read again.
    loaded_1 = _load_ir_channels(ir_path)
    loaded_2 = _load_ir_channels(ir_path)
    assert read_calls == 1
    assert loaded_1 is loaded_2
    assert not loaded_1.flags.writeable

    # convolve_reverb reuses the same cached file IR.
    src = _sine_buffer(440.0, 0.1, 0.25)
    out_1 = convolve_reverb(src, ir_path=ir_path, mix=1.0, hp_hz=0.0, lp_hz=20000.0)
    out_2 = convolve_reverb(src, ir_path=ir_path, mix=1.0, hp_hz=0.0, lp_hz=20000.0)
    assert read_calls == 1
    assert np.array_equal(out_1.data, out_2.data)

    # Overwriting with a different size invalidates the cache.
    ir_b = np.zeros((256, 2), dtype=np.float32)
    ir_b[10, 0] = 1.0
    ir_b[20, 1] = 1.0
    sf.write(ir_path, ir_b, SAMPLE_RATE)
    loaded_3 = _load_ir_channels(ir_path)
    assert read_calls == 2
    assert loaded_3.shape == (2, 256)

    # Overwriting with the same size but updated mtime invalidates the cache.
    prev_st = ir_path.stat()
    ir_c = np.zeros((256, 2), dtype=np.float32)
    ir_c[30, 0] = 1.0
    ir_c[40, 1] = 1.0
    sf.write(ir_path, ir_c, SAMPLE_RATE)
    os.utime(ir_path, ns=(prev_st.st_atime_ns, prev_st.st_mtime_ns + 1_000_000_000))
    loaded_4 = _load_ir_channels(ir_path)
    assert read_calls == 3
    assert not np.array_equal(loaded_3, loaded_4)


def test_modulation_routes_inspect_and_render_bundle_defaults(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    session.add_bus("sub", output_bus="master")
    session.add_track(
        "tone",
        _sine_buffer(440.0, 1.0),
        bus="sub",
        sends={"sub": SendRoute("sub", -3.0, pre_fader=True, sidechain_only=False)},
    )
    route = session.add_modulation("tone.gain_db", LFO("sine", rate_hz=0.5), depth=2.0)
    info = session.inspect()
    assert info["modulations"][0]["target"] == "tone.gain_db"
    assert info["tracks"]["tone"]["sends"]["sub"]["gain_db"] == -3.0
    assert info["tracks"]["tone"]["sends"]["sub"]["pre_fader"] is True
    assert info["buses"]["sub"]["output_bus"] == "master"
    assert route.target == "tone.gain_db"

    bundle = session.render(tmp_path / "default")
    assert bundle.bus_stems_dir is None
    assert not (tmp_path / "default" / "bus_stems").exists()
    assert "sub" in bundle.bus_stems
    assert np.all(np.isfinite(bundle.mix.data))


def test_phase2_red_team_regressions(tmp_path: Path) -> None:
    # 1. True-stereo IR cross-feed sits ~-6 dB below diagonal (not ~+27 dB above).
    ir4 = generate_ir("concert_hall", true_stereo=True)
    diag_e = float(np.sqrt(np.sum(ir4[[0, 3]].astype(np.float64) ** 2)))
    cross_e = float(np.sqrt(np.sum(ir4[[1, 2]].astype(np.float64) ** 2)))
    assert 0.35 < cross_e / diag_e < 0.65

    # 2. ADSRModulator releasing during attack does not overshoot above the attack level.
    tone = _sine_buffer(440.0, 1.0, 0.3)
    tl = Timeline(bpm=120.0)
    adsr = ADSRModulator(
        attack=0.5,
        decay=0.5,
        sustain=0.5,
        release=0.25,
        trigger_beat=0.0,
        gate_beats=0.25,
    )
    env = adsr.evaluate(tl, SAMPLE_RATE)
    assert float(env.max()) <= 0.51

    # 4. FXChain.modulate_param honors its own timeline when process() omits timeline.
    ch = (
        FXChain()
        .gain(0.0)
        .modulate_param(
            0,
            "gain_db",
            LFO("sine", note="4n"),
            depth=6.0,
            timeline=Timeline(bpm=240.0),
        )
    )
    c_implicit = ch._compile_param_curves(None, None, SAMPLE_RATE)[0]["gain_db"]
    c_explicit = ch._compile_param_curves(None, Timeline(bpm=240.0), SAMPLE_RATE)[0][
        "gain_db"
    ]
    assert np.allclose(c_implicit, c_explicit)

    # 5. Internal mix=0.0 stage can be re-activated via set_stage_param or mix modulation.
    d = FXChain().delay(delay_seconds=0.02, feedback=0.4, mix=0.0)
    d.set_stage_param(0, "mix", 0.5)
    assert float(np.max(np.abs(d.process(tone).data - tone.data))) > 1e-3
    d_mod = (
        FXChain()
        .delay(delay_seconds=0.02, feedback=0.4, mix=0.0)
        .modulate_param(
            0,
            "mix",
            AutomationLane.from_pairs([(0.0, 0.5), (1.0, 0.5)]),
            mode="replace",
        )
    )
    assert (
        float(np.max(np.abs(d_mod.process(tone, timeline=tl).data - tone.data))) > 1e-3
    )

    slot_bypassed = (
        FXChain()
        .delay(delay_seconds=0.02, feedback=0.4, mix=0.0, stage_mix=0.0)
        .modulate_param(
            0,
            "mix",
            AutomationLane.from_pairs([(0.0, 0.5), (1.0, 0.5)]),
            mode="replace",
        )
    )
    assert np.array_equal(slot_bypassed.process(tone, timeline=tl).data, tone.data)

    tail = AudioBuffer(np.pad(tone.data, ((0, 0), (0, 32))))
    extended = FXChain().add_stage(lambda _buf: tail).gain(0.0).process(tone)
    assert extended.num_samples == tone.num_samples + 32
    half_wet = FXChain().add_stage(lambda _buf: tail, mix=0.5).process(tone)
    assert half_wet.num_samples == tone.num_samples + 32
    assert np.all(half_wet.data[:, -32:] == 0.5 * tail.data[:, -32:])

    # A caller's edits must not mutate a cached generated room for later renders.
    ir_a = generate_ir("tight_room", rt60_sec=0.7, pre_delay_ms=5.0)
    ir_a[:] = 0.0
    ir_b = generate_ir("tight_room", rt60_sec=0.7, pre_delay_ms=5.0)
    assert np.any(ir_b != 0.0)

    # 6. Multiband saturator removes DC offset on asymmetric styles.
    for style in ("tube", "transistor"):
        sat = multiband_saturator(tone, style=style, drive_db=12.0, oversample=2)
        assert abs(float(np.mean(sat.data))) < 1e-5

    # 7. Modulation-created bus-to-bus sends participate in DAG cycle detection & ordering.
    cyc = Session(bpm=120.0, bars=1.0)
    cyc.add_bus("b1")
    cyc.add_bus("b2", output_bus="b1")
    cyc.add_modulation(
        "b1.send:b2", AutomationLane.from_pairs([(0.0, -6.0), (1.0, -6.0)])
    )
    with pytest.raises(ValueError, match="cycle"):
        cyc.render(tmp_path / "mod_send_cycle")

    # 8. OpenAIR curated IR registry is registered on-demand (no auto-download) and exposes ensure_ir().
    from vibewhl.assets import IR_REGISTRY, ensure_ir, list_soundbanks

    assert "openair-york-minster" in IR_REGISTRY
    assert "openair-usina-symphony" in IR_REGISTRY
    assert all(
        "CC-BY" in spec.license or "CC0" in spec.license
        for spec in IR_REGISTRY.values()
    )
    banks = list_soundbanks(cache_dir=tmp_path / "empty_assets")
    assert banks["ir:openair-york-minster"]["kind"] == "ir"
    assert banks["ir:openair-york-minster"]["cached"] is False
    with pytest.raises(ValueError, match="Unknown OpenAIR IR"):
        ensure_ir("no-such-openair-ir", cache_dir=tmp_path / "empty_assets")


def test_invalid_openair_download_is_not_published_to_cache(
    tmp_path: Path, monkeypatch
) -> None:
    from vibewhl import assets

    cache = tmp_path / "ir-cache"
    spec = assets.IR_REGISTRY["openair-york-minster"]

    def download_invalid(_url, dest, **_kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not a supported audio file")
        return dest, "untrusted-digest"

    monkeypatch.setattr(assets, "_download_atomic", download_invalid)
    with pytest.raises(RuntimeError, match="not a decodable"):
        assets.ensure_ir(spec.name, cache_dir=cache)
    assert not (cache / "irs" / spec.filename).exists()

    def download_valid(_url, dest, **_kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dest, np.zeros((256, 2), dtype=np.float32), SAMPLE_RATE, format="WAV")
        return dest, "valid-audio-digest"

    monkeypatch.setattr(assets, "_download_atomic", download_valid)
    recovered = assets.ensure_ir(spec.name, cache_dir=cache)
    assert recovered.exists()
    assert sf.info(recovered).channels == 2


def test_adsr_tempo_change_phase_durations_and_retrigger() -> None:
    # Tempo drops from 120 to 60 BPM at beat 1 -> beat 1 is at 0.5 s, beat 2 at 1.5 s.
    tl = Timeline(bpm=120.0, tempo_points=[(1.0, 120.0), (1.0, 60.0)])
    n = SAMPLE_RATE * 3  # 3.0 seconds

    # 1. Beat-based one-beat gate at beat 1 must release at 1.5 s (72_000 samples), not 1.0 s.
    adsr_beats = ADSRModulator(
        attack=0.0,
        decay=0.0,
        sustain=1.0,
        release=0.5,
        trigger_beat=1.0,
        gate_beats=1.0,
        unit="beats",
    )
    env_b = adsr_beats.evaluate(tl, n)
    # Still at sustain at 1.25 s (beat 1.75), starts releasing at 1.5 s (beat 2.0),
    # and 0.5-beat release at 60 BPM lasts 0.5 s -> reaches 0.0 at 2.0 s.
    assert float(env_b[int(1.25 * SAMPLE_RATE)]) == pytest.approx(1.0, abs=1e-4)
    assert float(env_b[int(1.5 * SAMPLE_RATE) - 1]) == pytest.approx(1.0, abs=1e-4)
    assert float(env_b[int(1.75 * SAMPLE_RATE)]) == pytest.approx(0.5, abs=1e-2)
    assert float(env_b[int(2.0 * SAMPLE_RATE)]) == pytest.approx(0.0, abs=1e-4)

    # Seconds-based phases remain independent of tempo changes.
    adsr_sec = ADSRModulator(
        attack=0.25,
        decay=0.0,
        sustain=1.0,
        release=0.25,
        trigger_beat=1.0,
        gate_beats=1.0,
        unit="seconds",
    )
    env_s = adsr_sec.evaluate(tl, n)
    # Attack starts at 0.5 s and takes 0.25 s -> peak 1.0 at 0.75 s (independent of 60 BPM).
    assert float(env_s[int(0.625 * SAMPLE_RATE)]) == pytest.approx(0.5, abs=1e-2)
    assert float(env_s[int(0.75 * SAMPLE_RATE)]) == pytest.approx(1.0, abs=1e-4)
    # Gate ends at beat 2 (1.5 s); 0.25 s release finishes at 1.75 s.
    assert float(env_s[int(1.625 * SAMPLE_RATE)]) == pytest.approx(0.5, abs=1e-2)
    assert float(env_s[int(1.75 * SAMPLE_RATE)]) == pytest.approx(0.0, abs=1e-4)

    # 2. Retrigger on subsequent gate pulses.
    instant = ADSRModulator(
        attack=0.0, decay=0.0, sustain=1.0, release=0.0, unit="seconds"
    )
    out = instant.evaluate(tl, 4, gate=[1.0, 0.0, 1.0, 0.0])
    assert np.allclose(out, [1.0, 0.0, 1.0, 0.0])


def test_beat_synced_lfo_and_step_follow_tempo_changes() -> None:
    # Tempo drops from 120 to 60 BPM at beat 1 -> beat 1 at 0.5 s, beat 1.5 at 1.0 s, beat 2 at 1.5 s.
    tl = Timeline(bpm=120.0, tempo_points=[(1.0, 120.0), (1.0, 60.0)])
    n = SAMPLE_RATE * 2

    # 3a. Quarter-note saw LFO: at 1.0 s (beat 1.5) frac=0.5 -> 0.0; at 1.5 s (beat 2.0) wraps to -1.0.
    lfo_sync = LFO("saw", note="4n", bipolar=True)
    sig_sync = lfo_sync.evaluate(tl, n)
    assert float(sig_sync[SAMPLE_RATE]) == pytest.approx(0.0, abs=1e-2)
    assert float(sig_sync[int(1.5 * SAMPLE_RATE)]) == pytest.approx(-1.0, abs=1e-2)
    assert lfo_sync.value_at(1.0, tl) == pytest.approx(0.0, abs=1e-2)

    # 3b. One-beat StepModulator: still on step 1 at 1.0 s (beat 1.5), advances to step 2 at 1.5 s (beat 2.0).
    step = StepModulator([10.0, 20.0, 30.0, 40.0], step_beats=1.0)
    sig_step = step.evaluate(tl, n)
    assert float(sig_step[int(0.25 * SAMPLE_RATE)]) == pytest.approx(10.0)
    assert float(sig_step[SAMPLE_RATE]) == pytest.approx(20.0)
    assert float(sig_step[int(1.5 * SAMPLE_RATE) + 10]) == pytest.approx(30.0)

    # 3c. Hz LFO stays seconds-based and ignores tempo changes.
    lfo_hz = LFO("saw", rate_hz=2.0, bipolar=True)
    sig_hz_ramp = lfo_hz.evaluate(tl, n)
    sig_hz_const = lfo_hz.evaluate(Timeline(bpm=120.0), n)
    assert np.allclose(sig_hz_ramp, sig_hz_const)


def test_faust_block_rate_automation_and_evaluated_defaults(tmp_path: Path) -> None:
    from vibewhl.core.timeline import NoteEvent
    from vibewhl.instruments.faust_synths import Synth

    # 4 & 5. Custom Faust DSP with expression default (1.0/2.0 == 0.5) outputting the slider value.
    dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gain = hslider("gain", 0.5, 0, 1, 0.01);
gate = button("gate");
tone = hslider("tone", 1.0/2.0, 0.0, 2.0, 0.01);
process = tone * 0.25 <: _, _;
effect = _, _;
"""
    synth = Synth("custom_tone", dsp_code=dsp, num_voices=1)
    assert synth.parameter_defaults()["tone"] == pytest.approx(0.5, abs=1e-5)

    # 4. Block-rate limit: changes strictly between 512-frame block starts do not reach the DSP,
    # while changes at frame 512 do.
    n = 1024
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    tl = Timeline(bpm=120.0)
    mid_block = np.full(n, 0.5, dtype=np.float32)
    mid_block[100:400] = 2.0
    out_mid = synth.render(
        notes,
        timeline=tl,
        duration_seconds=n / SAMPLE_RATE,
        param_automation={"tone": mid_block},
    )
    assert float(np.max(np.abs(out_mid.data - 0.125))) < 1e-4

    at_boundary = np.full(n, 0.5, dtype=np.float32)
    at_boundary[Synth.AUTOMATION_BLOCK_SIZE :] = 2.0
    out_blk = synth.render(
        notes,
        timeline=tl,
        duration_seconds=n / SAMPLE_RATE,
        param_automation={"tone": at_boundary},
    )
    assert float(np.mean(out_blk.data[0, :512])) == pytest.approx(0.125, abs=1e-3)
    assert float(np.mean(out_blk.data[0, 512:])) == pytest.approx(0.5, abs=1e-3)

    # 5. Additive modulation route with depth=0.0 must preserve the evaluated default (0.5).
    base_sess = Session(bpm=120.0, bars=0.25)
    base_sess.add_instrument_track("t", synth, pattern=notes)
    base_bundle = base_sess.render(tmp_path / "base_default", target_lufs=-14.0)

    mod_sess = Session(bpm=120.0, bars=0.25)
    mod_sess.add_instrument_track("t", synth, pattern=notes)
    mod_sess.add_modulation(
        "t.synth:tone", LFO("sine", rate_hz=1.0), depth=0.0, mode="add"
    )
    mod_bundle = mod_sess.render(tmp_path / "mod_default", target_lufs=-14.0)
    assert np.allclose(
        base_bundle.stems["t"].data, mod_bundle.stems["t"].data, atol=1e-5
    )


def test_legacy_pre_insert_gain_preserved_with_nonlinear_fx(tmp_path: Path) -> None:
    # 6. Legacy buffer of 0.5 with gain_db=-12 and full-wet hard waveshaper (drive=0.5 -> 5x).
    # Pre-insert trim gives 0.5 * 10^(-12/20) * 5 ~= 0.628 without clipping.
    n = SAMPLE_RATE // 2
    const_half = AudioBuffer(np.full((2, n), 0.5, dtype=np.float32))
    fx = FXChain().waveshaper(drive=0.5, mode="hard", mix=1.0)

    sess = Session(bpm=120.0, bars=0.25)
    sess.add_track("legacy", const_half, trim_db=-12.0, fx=fx)
    bundle = sess.render(tmp_path / "pre_insert_gain", target_lufs=-14.0)
    stem = bundle.stems["legacy"]
    expected_pre = 0.5 * (10.0 ** (-12.0 / 20.0)) * 5.0
    assert float(np.mean(stem.data)) == pytest.approx(expected_pre, abs=1e-3)

    # Distinct post-insert fader_db clips first (0.5 * 5 -> 1.0) then trims by -12 dB (~0.251).
    sess_post = Session(bpm=120.0, bars=0.25)
    sess_post.add_track("fader_only", const_half, fader_db=-12.0, fx=fx)
    bundle_post = sess_post.render(tmp_path / "post_insert_fader", target_lufs=-14.0)
    expected_post = 1.0 * (10.0 ** (-12.0 / 20.0))
    assert float(np.mean(bundle_post.stems["fader_only"].data)) == pytest.approx(
        expected_post, abs=1e-3
    )


def test_out_of_range_clips_are_skipped_without_huge_allocation(tmp_path: Path) -> None:
    from vibewhl.core.playlist import AudioClip

    # 7. A clip placed at beat 50,000 in a 1-bar session must be skipped before rendering/mixing.
    sess = Session(bpm=120.0, bars=1.0)
    in_range = _sine_buffer(440.0, 0.25, 0.4)
    far_clip = AudioClip(in_range, start_beat=50_000.0)
    near_clip = AudioClip(in_range, start_beat=0.0)
    sess.add_track("clips", clips=[near_clip, far_clip])
    bundle = sess.render(tmp_path / "bounded_clips", target_lufs=-14.0)
    assert bundle.stems["clips"].num_samples == sess.total_samples
    assert bundle.stems["clips"].peak_dbfs() > -20.0


def test_bus_dag_includes_track_local_routes_and_automation_clips(
    tmp_path: Path,
) -> None:
    from vibewhl.core.playlist import AutomationClip

    # 8a. Bus 'a' added before 'b', audio fed to 'b', send b->a defined via track-local route.
    sess = Session(bpm=120.0, bars=0.5)
    sess.add_bus("a")
    sess.add_bus("b")
    sess.add_track(
        "src",
        _sine_buffer(440.0, 0.5, 0.3),
        bus="b",
        modulations=[
            ModulationRoute(
                target="bus:b.send:a",
                source=AutomationLane.from_pairs([(0.0, 0.0), (2.0, 0.0)]),
                mode="replace",
            )
        ],
    )
    bundle = sess.render(
        tmp_path / "track_route_bus_send", target_lufs=-14.0, save_bus_stems=True
    )
    assert bundle.bus_stems["a"].peak_dbfs() > -30.0

    # 8b. Same via unmuted AutomationClip targeting bus:b.send:a.
    sess_clip = Session(bpm=120.0, bars=0.5)
    sess_clip.add_bus("a")
    sess_clip.add_bus("b")
    sess_clip.add_track(
        "src",
        _sine_buffer(440.0, 0.5, 0.3),
        bus="b",
        clips=[
            AutomationClip(
                lane=AutomationLane.from_pairs([(0.0, 0.0), (2.0, 0.0)]),
                target="bus:b.send:a",
                start_beat=0.0,
                length_beats=2.0,
            )
        ],
    )
    bundle_clip = sess_clip.render(
        tmp_path / "auto_clip_bus_send", target_lufs=-14.0, save_bus_stems=True
    )
    assert bundle_clip.bus_stems["a"].peak_dbfs() > -30.0

    # 8c. Cyclic variant (a.output_bus="b" + bus:b.send:a on track) must be rejected before export.
    cyc = Session(bpm=120.0, bars=0.5)
    cyc.add_bus("a", output_bus="b")
    cyc.add_bus("b")
    cyc.add_track(
        "src",
        _sine_buffer(440.0, 0.5, 0.3),
        bus="b",
        clips=[
            AutomationClip(
                lane=AutomationLane.from_pairs([(0.0, 0.0), (2.0, 0.0)]),
                target="bus:b.send:a",
                start_beat=0.0,
                length_beats=2.0,
            )
        ],
    )
    with pytest.raises(ValueError, match="cycle"):
        cyc.render(tmp_path / "auto_clip_bus_cycle")


def test_multiband_saturator_lr4_phase_aligned_unity_recombination() -> None:
    from vibewhl.fx.saturation import _split_lr4

    # 9. Identity recombination across closely spaced crossovers (900, 1000, 1100) must be flat.
    imp = np.zeros((2, 16384), dtype=np.float64)
    imp[:, 0] = 1.0
    recombined = sum(_split_lr4(imp, (900.0, 1000.0, 1100.0)))
    spec = np.abs(np.fft.rfft(recombined[0]))
    freqs = np.fft.rfftfreq(16384, 1.0 / SAMPLE_RATE)
    band = (freqs >= 30.0) & (freqs <= 18000.0)
    mag_db = 20.0 * np.log10(np.maximum(spec[band], 1e-12))
    assert float(np.max(np.abs(mag_db))) < 0.05


def test_multiband_saturator_lr4_stacked_sos_matches_reference() -> None:
    from scipy import signal

    from vibewhl.fx.saturation import (
        _lr_allpass_sos,
        _lr_sos,
        _oversampled_saturate_bands,
        _saturate_curve,
        _split_lr4,
    )

    # Stacked LR4 SOS has 2 sections; direct Butterworth allpass SOS has 1 section.
    lp_sos = _lr_sos(800.0, high=False)
    hp_sos = _lr_sos(800.0, high=True)
    ap_sos = _lr_allpass_sos(800.0)
    assert lp_sos.shape == (2, 6)
    assert hp_sos.shape == (2, 6)
    assert np.array_equal(lp_sos[0], lp_sos[1])
    assert np.array_equal(hp_sos[0], hp_sos[1])
    assert ap_sos.shape == (1, 6)

    def _reference_split_24_pass(
        data: np.ndarray, crossover_hz: tuple[float, float, float]
    ) -> list[np.ndarray]:
        def _ref_lp(x: np.ndarray, fc: float) -> np.ndarray:
            s = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
            return signal.sosfilt(s, signal.sosfilt(s, x, axis=1), axis=1)

        def _ref_hp(x: np.ndarray, fc: float) -> np.ndarray:
            s = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
            return signal.sosfilt(s, signal.sosfilt(s, x, axis=1), axis=1)

        def _ref_ap(x: np.ndarray, fc: float) -> np.ndarray:
            return _ref_lp(x, fc) + _ref_hp(x, fc)

        f0, f1, f2 = crossover_hz
        b1 = _ref_lp(data, f0)
        r1 = _ref_hp(data, f0)
        b2 = _ref_lp(r1, f1)
        r2 = _ref_hp(r1, f1)
        b3 = _ref_lp(r2, f2)
        b4 = _ref_hp(r2, f2)
        b1 = _ref_ap(_ref_ap(b1, f1), f2)
        b2 = _ref_ap(b2, f2)
        return [b1, b2, b3, b4]

    rng = np.random.default_rng(12345)
    sig = rng.standard_normal((2, 16384)).astype(np.float64) * 0.3

    for xover in ((120.0, 800.0, 4000.0), (900.0, 1000.0, 1100.0)):
        got_bands = _split_lr4(sig, xover)
        ref_bands = _reference_split_24_pass(sig, xover)
        assert len(got_bands) == 4
        for got, ref in zip(got_bands, ref_bands, strict=True):
            assert got.dtype == np.float64
            max_diff = float(np.max(np.abs(got - ref)))
            assert max_diff < 1e-12, (
                f"Band mismatch {max_diff:.3e} for crossovers {xover}"
            )

    # Float32 waveshaping stays float32 across all styles and handles edge cases cleanly.
    sample_f32 = rng.standard_normal((2, 256)).astype(np.float32) * 0.25
    for style in ("tube", "tape", "transistor", "fuzz"):
        curved = _saturate_curve(sample_f32, style)
        assert curved.dtype == np.float32
        assert np.all(np.isfinite(curved))

    empty = np.zeros((2, 0), dtype=np.float64)
    assert _oversampled_saturate_bands(
        [empty], style="tube", drive_db=6.0, oversample=2, auto_gain=True
    )[0].shape == (2, 0)
    silent = np.zeros((2, 128), dtype=np.float64)
    silent_out = _oversampled_saturate_bands(
        [silent], style="tube", drive_db=6.0, oversample=2, auto_gain=True
    )[0]
    assert silent_out.dtype == np.float32
    assert float(np.max(np.abs(silent_out))) == 0.0
    os1_out = _oversampled_saturate_bands(
        [sample_f32.astype(np.float64)],
        style="tube",
        drive_db=6.0,
        oversample=1,
        auto_gain=True,
    )[0]
    assert os1_out.dtype == np.float32
    assert np.all(np.isfinite(os1_out))


def test_automation_lane_slice_preserves_smooth_curve_and_step_breakpoint() -> None:
    tl = Timeline(bpm=120.0)
    # Smooth curve sliced mid-segment preserves original smoothstep domain/phase.
    smooth = AutomationLane.from_pairs([(0.0, 0.0), (4.0, 1.0)], curve="smooth")
    full = smooth.evaluate(tl, tl.beats_to_samples(4.0))
    cropped = smooth.slice(1.0, 3.0, tl)
    s1 = tl.beats_to_samples(1.0)
    s3 = tl.beats_to_samples(3.0)
    cropped_eval = cropped.evaluate(tl, s3 - s1)
    assert np.allclose(cropped_eval, full[s1:s3], atol=1e-4)

    # Step curve starting on an exact breakpoint preserves the new breakpoint value.
    step = AutomationLane.from_pairs(
        [(0.0, 0.0), (1.0, 10.0), (2.0, 20.0)], curve="step"
    )
    at_bp = step.slice(1.0, 2.0, tl)
    assert at_bp.points[0].value == pytest.approx(10.0)
    between_bp = step.slice(0.5, 1.5, tl)
    assert between_bp.points[0].value == pytest.approx(0.0)


def test_lfo_rate_seconds_and_macro_disabled_route_semantics() -> None:
    # LFO.rate_seconds follows tempo map while rate_hz stays seconds-based.
    tl = Timeline(bpm=120.0, tempo_points=[(0.0, 60.0)])
    assert LFO("sine", note="4n").rate_seconds(tl) == pytest.approx(1.0, abs=1e-6)
    assert LFO("sine", rate_hz=2.0).rate_seconds(tl) == pytest.approx(0.5, abs=1e-6)

    # Disabled suffix route "pan" blocks fallback to unrelated enabled "width" for "pad.pan",
    # while an explicitly enabled more-specific "pad.pan" still wins.
    knob = MacroKnob("m", value=0.8)
    r_pan = knob.add_route("pan", -1.0, 1.0)
    r_pan.enabled = False
    knob.add_route("width", 0.5, 1.5)
    with pytest.raises(KeyError):
        knob.map_value("pad.pan")

    # Session._build_curves skips disabled MacroKnob routes instead of applying raw knob value.
    sess = Session(bpm=120.0, bars=0.25)
    sess.add_track("pad", _sine_buffer(440.0, 0.5, 0.3), pan=0.0)
    sess.add_modulation("pad.pan", knob, mode="replace")
    curves, _ = sess._build_curves(sess.timeline, sess.total_samples)
    assert ("track", "pad", "pan", None) not in curves

    # Explicitly enabled more-specific route overrides disabled generic suffix route.
    knob.add_route("pad.pan", -0.5, 0.5)
    assert knob.map_value("pad.pan") == pytest.approx(0.3, abs=1e-6)


def test_session_bus_collision_names_permissions_and_send_clip_baseline(
    tmp_path: Path,
) -> None:
    import stat

    from vibewhl.core.playlist import AutomationClip

    # Bus-owned relative target in add_modulation preserves bus ownership on name collision.
    sess = Session(bpm=120.0, bars=0.25)
    sess.add_track("shared", _sine_buffer(440.0, 0.5, 0.3))
    sess.add_bus("shared")
    r1 = sess.add_modulation(
        bus="shared", param="gain_db", source=LFO("sine", rate_hz=1.0)
    )
    r2 = sess.add_modulation("pan", LFO("sine", rate_hz=1.0), bus="shared")
    assert sess._resolve_target(r1.target)[:2] == ("bus", "shared")
    assert sess._resolve_target(r2.target)[:2] == ("bus", "shared")

    # Unconfigured send remains silent outside its AutomationClip (including out-of-session).
    s_clip = Session(bpm=120.0, bars=0.5)
    s_clip.add_aux("verb")
    s_clip.add_track(
        "lead",
        _sine_buffer(440.0, 1.0, 0.3),
        clips=[
            AutomationClip(
                lane=AutomationLane.from_pairs([(0.0, 0.0), (1.0, 0.0)]),
                target="lead.send:verb",
                start_beat=10.0,  # beyond 0.5-bar (2-beat) session
                length_beats=1.0,
            )
        ],
    )
    b_clip = s_clip.render(
        tmp_path / "out_of_session_send", target_lufs=-14.0, save_bus_stems=True
    )
    assert float(np.max(np.abs(b_clip.bus_stems["verb"].data))) == 0.0

    # Distinct bus filenames even for colliding literal "bus-<hex>" and special-char names,
    # and first-time mix.wav does not force world-readable 0644 permissions.
    s_names = Session(bpm=120.0, bars=0.25)
    hex_ab = b"a/b".hex()
    s_names.add_bus("a/b")
    s_names.add_bus(f"bus-{hex_ab}")
    s_names.add_track("t1", _sine_buffer(440.0, 0.5, 0.2), bus="a/b")
    s_names.add_track("t2", _sine_buffer(880.0, 0.5, 0.2), bus=f"bus-{hex_ab}")
    b_names = s_names.render(
        tmp_path / "bus_names", target_lufs=-14.0, save_bus_stems=True
    )
    assert b_names.bus_stems_dir is not None
    wavs = sorted(p.name for p in b_names.bus_stems_dir.glob("*.wav"))
    assert len(wavs) == 2
    assert (stat.S_IMODE(b_names.mix_path.stat().st_mode) & 0o077) == 0


def test_chain_plugin_config_preserved_and_delay_zero_and_mix_modulation() -> None:
    import pedalboard

    # Resample.quality (non-numeric enum) is preserved across set_param and make_processor.
    res = pedalboard.Resample(
        target_sample_rate=8000.0, quality=pedalboard.Resample.Quality.ZeroOrderHold
    )
    ch = FXChain().add_processor(res, name="resample")
    ch.set_stage_param(0, "target_sample_rate", 12000.0)
    assert ch[0].processor.quality == pedalboard.Resample.Quality.ZeroOrderHold
    rebuilt = ch[0].make_processor({"target_sample_rate": 6000.0})
    assert rebuilt.quality == pedalboard.Resample.Quality.ZeroOrderHold

    # Zero-second delay passes input through unchanged under modulation.
    imp_arr = np.zeros((2, 4800), dtype=np.float32)
    imp_arr[:, 10] = 0.8
    imp = AudioBuffer(imp_arr)
    fb_lane = AutomationLane.from_pairs([(0.0, 0.3), (1.0, 0.7)])
    zero_d = (
        FXChain()
        .delay(delay_seconds=0.0, feedback=0.5, mix=0.5)
        .modulate_param(0, "feedback", fb_lane, mode="replace")
    )
    assert np.allclose(zero_d.process(imp, timeline=Timeline(bpm=120.0)).data, imp.data)

    # Varying mix on a 50ms delay preserves echoes across the buffer.
    mix_lane = AutomationLane.from_pairs([(0.0, 0.4), (1.0, 0.8)])
    d_mix = (
        FXChain()
        .delay(delay_seconds=0.05, feedback=0.5, mix=0.5)
        .modulate_param(0, "mix", mix_lane, mode="replace")
    )
    out_mix = d_mix.process(imp, timeline=Timeline(bpm=120.0))
    assert float(np.max(np.abs(out_mix.data[:, 2400:2430]))) > 0.1


def test_multiband_saturator_partial_mix_phase_aligned() -> None:
    # Partial mix (0.5) on a 1 kHz tone with closely spaced crossovers (900, 1000, 1100)
    # must not suffer phase cancellation between dry and wet paths.
    tone = _sine_buffer(1000.0, 0.5, 0.3)
    out = multiband_saturator(
        tone,
        crossover_hz=(900.0, 1000.0, 1100.0),
        style="tape",
        drive_db=0.0,
        mix=0.5,
        oversample=1,
    )
    in_rms = AudioBuffer(tone.data[:, 4096:]).rms_dbfs()
    out_rms = AudioBuffer(out.data[:, 4096:]).rms_dbfs()
    assert abs(out_rms - in_rms) < 1.0


def test_delay_varying_delay_seconds_preserves_history_and_mix_feedback() -> None:
    # Impulse at sample 10 in a 0.25 s (12,000-sample) buffer.
    # Delay starts at 0.0625 s (3,000 samples > 2,048-sample OLA block) and jumps
    # to 0.125 s (6,000 samples) at sample 4,000 (after the first echo at 3,010).
    n = 12_000
    imp_arr = np.zeros((2, n), dtype=np.float32)
    imp_arr[:, 10] = 0.8
    imp = AudioBuffer(imp_arr)

    delay_curve = np.full(n, 0.0625, dtype=np.float32)
    delay_curve[4000:] = 0.125
    mix_curve = np.full(n, 0.5, dtype=np.float32)
    mix_curve[2000:3500] = 0.75
    mix_curve[5000:] = 0.25
    fb_curve = np.full(n, 0.5, dtype=np.float32)
    fb_curve[3500:] = 0.4

    # 1. Simultaneous delay_seconds + mix + feedback curves.
    ch = (
        FXChain()
        .delay(delay_seconds=0.02, feedback=0.2, mix=0.1)
        .modulate_param(0, "delay_seconds", delay_curve, mode="replace")
        .modulate_param(0, "mix", mix_curve, mode="replace")
        .modulate_param(0, "feedback", fb_curve, mode="replace")
    )
    out = ch.process(imp)

    # Independent expected values:
    # - Dry impulse at 10 with mix=0.5 -> 0.8 * (1 - 0.5) = 0.4
    # - First echo at 10 + 3000 = 3010 with mix=0.75 -> 0.8 * 0.75 = 0.6
    # - Second echo at 3010 + 6000 = 9010 uses delayed[3010] * fb[3010] = 0.8 * 0.5 = 0.4
    #   with mix=0.25 -> 0.4 * 0.25 = 0.1
    assert float(out.data[0, 10]) == pytest.approx(0.4, abs=1e-5)
    assert float(out.data[0, 3010]) == pytest.approx(0.6, abs=1e-5)
    assert float(out.data[0, 9010]) == pytest.approx(0.1, abs=1e-5)

    # 2. Stage mix scales the wet path on top of internal mix.
    ch_stage_mix = (
        FXChain()
        .delay(delay_seconds=0.02, feedback=0.2, mix=0.1, stage_mix=0.5)
        .modulate_param(0, "delay_seconds", delay_curve, mode="replace")
        .modulate_param(0, "mix", mix_curve, mode="replace")
        .modulate_param(0, "feedback", fb_curve, mode="replace")
    )
    out_sm = ch_stage_mix.process(imp)
    assert float(out_sm.data[0, 10]) == pytest.approx(0.5 * 0.8 + 0.5 * 0.4, abs=1e-5)
    assert float(out_sm.data[0, 3010]) == pytest.approx(0.5 * 0.6, abs=1e-5)

    # 3. Bypassed stage returns input unchanged.
    ch_bypass = (
        FXChain()
        .delay(delay_seconds=0.02, feedback=0.2, mix=0.1, enabled=False)
        .modulate_param(0, "delay_seconds", delay_curve, mode="replace")
    )
    assert np.array_equal(ch_bypass.process(imp).data, imp.data)

    # 4. Constant delay_seconds override with varying mix preserves echo timing.
    ch_const_d = (
        FXChain()
        .delay(delay_seconds=0.02, feedback=0.5, mix=0.5)
        .modulate_param(
            0, "delay_seconds", np.full(n, 0.0625, dtype=np.float32), mode="replace"
        )
        .modulate_param(0, "mix", mix_curve, mode="replace")
    )
    out_cd = ch_const_d.process(imp)
    assert float(out_cd.data[0, 10]) == pytest.approx(0.4, abs=1e-5)
    assert float(out_cd.data[0, 3010]) == pytest.approx(0.6, abs=1e-5)
    assert float(out_cd.data[0, 6010]) == pytest.approx(0.4 * 0.25, abs=1e-5)


def test_timeline_beats_to_seconds_array_matches_scalar() -> None:
    timelines = [
        Timeline(bpm=120.0),
        Timeline(
            bpm=120.0,
            tempo_points=[
                (0.0, 90.0),
                (4.0, 150.0),
                (8.0, 150.0 + 1e-8),  # near-flat ramp uses linear fallback
                (12.0, 100.0),
            ],
        ),
        Timeline(
            bpm=120.0,
            tempo_points=[(0.0, 120.0), (4.0, 120.0), (4.0, 160.0), (8.0, 160.0)],
        ),
        Timeline(
            bpm=110.0,
            tempo_points=[(4.0, 140.0), (8.0, 95.0)],
        ),
    ]
    sample_beats = np.array(
        [-3.5, -0.5, 0.0, 0.25, 2.0, 4.0, 4.0001, 6.5, 8.0, 10.0, 12.0, 16.5],
        dtype=np.float64,
    )
    for tl in timelines:
        got = tl.beats_to_seconds_array(sample_beats)
        expected = np.array(
            [tl.beats_to_seconds(float(b)) for b in sample_beats], dtype=np.float64
        )
        assert got.dtype == np.float64
        assert got.shape == sample_beats.shape
        assert np.allclose(got, expected, rtol=0.0, atol=1e-12)

        # Round-trip on non-negative beats with seconds_to_beats_array.
        pos_beats = sample_beats[sample_beats >= 0.0]
        secs = tl.beats_to_seconds_array(pos_beats)
        rt_beats = tl.seconds_to_beats_array(secs)
        assert np.allclose(rt_beats, pos_beats, rtol=0.0, atol=1e-9)

        # Empty array preserves shape and float64 dtype.
        empty = tl.beats_to_seconds_array(np.zeros(0, dtype=np.float64))
        assert empty.shape == (0,)
        assert empty.dtype == np.float64


def test_sliced_smooth_automation_vectorized_parity_and_edge_cases() -> None:
    from vibewhl.core.automation import AutomationPoint

    def _baseline_eval_smooth(
        pts: tuple[AutomationPoint, ...] | list[AutomationPoint],
        tl: Timeline,
        x_pos: np.ndarray,
    ) -> np.ndarray:
        if len(pts) == 1:
            return np.full(x_pos.shape, float(pts[0].value), dtype=np.float32)
        xs = np.array(
            [tl.beats_to_seconds(p.beat) * tl.sample_rate for p in pts],
            dtype=np.float64,
        )
        ys = np.array([p.value for p in pts], dtype=np.float64)
        out = np.empty(x_pos.shape, dtype=np.float64)
        out[x_pos <= xs[0]] = ys[0]
        out[x_pos >= xs[-1]] = ys[-1]
        for i in range(len(pts) - 1):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = ys[i], ys[i + 1]
            mask = (x_pos >= x0) & (x_pos <= x1)
            if not np.any(mask):
                continue
            if x1 <= x0:
                out[mask] = y0
            else:
                t = (x_pos[mask] - x0) / (x1 - x0)
                s = t * t * (3.0 - 2.0 * t)
                out[mask] = y0 + s * (y1 - y0)
        return out.astype(np.float32)

    # 1. Sliced & shifted smooth lane on a tempo-ramped timeline matches scalar baseline.
    tl_ramp = Timeline(
        bpm=120.0,
        sample_rate=SAMPLE_RATE,
        tempo_points=[(0.0, 95.0), (4.0, 145.0), (8.0, 110.0)],
    )
    lane = AutomationLane.from_pairs(
        [(0.0, -12.0), (2.0, -3.0), (5.0, 0.0), (9.0, -8.0)], curve="smooth"
    )
    sliced = lane.slice(1.25, 7.5, tl_ramp)
    # Shift points as Session._collect_modulation_entries does for AutomationClip.
    sliced.points = [
        AutomationPoint(beat=p.beat + 0.5, value=p.value) for p in sliced.points
    ]
    n = SAMPLE_RATE * 3
    got = sliced.evaluate(tl_ramp, n)
    assert got.dtype == np.float32 and got.shape == (n,)

    idx = np.arange(n, dtype=np.float64)
    sr = float(tl_ramp.sample_rate)
    b_local = tl_ramp.seconds_to_beats_array(idx / sr)
    b_orig = np.clip(b_local - 0.5 + 1.25, 1.25, 7.5)
    x_orig = np.array(
        [tl_ramp.beats_to_seconds(float(b)) * sr for b in b_orig], dtype=np.float64
    )
    expected = _baseline_eval_smooth(tuple(lane.points), tl_ramp, x_orig)
    assert np.allclose(got, expected, rtol=0.0, atol=1e-6)

    # 2. Duplicate breakpoint positions (x1 <= x0) match overwrite semantics with no NaN/inf.
    tl_const = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    dup_cases = [
        [(0.0, 1.0), (0.0, 2.0), (2.0, 5.0)],
        [(0.0, 1.0), (1.0, 2.0), (1.0, 4.0), (2.0, 5.0)],
        [(0.0, 1.0), (2.0, 3.0), (2.0, 6.0)],
        [(1.0, 2.0), (1.0, 4.0), (1.0, 6.0)],
    ]
    x_probe = np.linspace(
        -1000.0, tl_const.beats_to_samples(3.0), 4096, dtype=np.float64
    )
    # Include exact breakpoint sample positions to exercise equality boundaries.
    exact_xs = np.array(
        [tl_const.beats_to_seconds(b) * SAMPLE_RATE for b in (0.0, 1.0, 2.0)],
        dtype=np.float64,
    )
    x_probe = np.sort(np.concatenate([x_probe, exact_xs]))
    for pairs in dup_cases:
        pts = [AutomationPoint(beat=b, value=v) for b, v in pairs]
        vec = AutomationLane._eval_smooth_at_positions(pts, tl_const, x_probe)
        ref = _baseline_eval_smooth(pts, tl_const, x_probe)
        assert np.isfinite(vec).all()
        assert np.allclose(vec, ref, rtol=0.0, atol=1e-6)

    # 3. Empty lane, single-point lane, and zero-length buffer return unchanged results.
    empty_lane = AutomationLane(curve="smooth")
    out_empty = empty_lane.evaluate(tl_ramp, 128, default=-3.5)
    assert out_empty.dtype == np.float32 and out_empty.shape == (128,)
    assert np.all(out_empty == np.float32(-3.5))

    single_lane = AutomationLane.from_pairs([(1.0, 0.75)], curve="smooth").slice(
        0.0, 4.0, tl_ramp
    )
    out_single = single_lane.evaluate(tl_ramp, 128)
    assert out_single.dtype == np.float32 and out_single.shape == (128,)
    assert np.all(out_single == np.float32(0.75))

    out_zero = sliced.evaluate(tl_ramp, 0)
    assert out_zero.dtype == np.float32 and out_zero.shape == (0,)


def test_sliced_smooth_automation_breakpoint_scaling() -> None:
    import time

    tl = Timeline(bpm=120.0, sample_rate=SAMPLE_RATE)
    n = SAMPLE_RATE * 10

    def _measure_ms(num_breakpoints: int) -> float:
        pts = [
            (i * (20.0 / (num_breakpoints - 1)), float(np.sin(i)))
            for i in range(num_breakpoints)
        ]
        sliced = AutomationLane.from_pairs(pts, curve="smooth").slice(0.0, 20.0, tl)
        # Warm up once, then take median of 3 runs to reduce jitter.
        _ = sliced.evaluate(tl, n)
        samples: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            out = sliced.evaluate(tl, n)
            samples.append((time.perf_counter() - t0) * 1000.0)
            assert out.shape == (n,) and out.dtype == np.float32
        return float(np.median(samples))

    t8 = _measure_ms(8)
    t256 = _measure_ms(256)
    # Vectorized searchsorted scales O(N log K), not O(K * N): 32x more breakpoints
    # must stay well under 4x runtime and under 250 ms total.
    assert t256 < max(t8 * 4.0, 100.0)
    assert t256 < 250.0


class _CountingInstrument:
    """Deterministic test instrument that counts render() calls and supports param_automation."""

    def __init__(self, freq: float = 110.0, amp: float = 0.5) -> None:
        self.freq = freq
        self.amp = amp
        self.render_calls = 0
        self.seen_param_automations: list[dict[str, np.ndarray] | None] = []

    def render(
        self,
        notes: list,
        *,
        timeline: Timeline,
        duration_beats: float,
        param_automation: dict[str, np.ndarray] | None = None,
    ) -> AudioBuffer:
        self.render_calls += 1
        self.seen_param_automations.append(
            None if param_automation is None else dict(param_automation)
        )
        n = timeline.beats_to_samples(duration_beats)
        t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
        env = np.zeros(n, dtype=np.float64)
        for note in notes:
            start = timeline.beats_to_samples(float(note.start_beat))
            end = min(
                n,
                timeline.beats_to_samples(float(note.start_beat + note.duration_beats)),
            )
            if start < end:
                env[start:end] = 1.0
        sig = self.amp * env * np.sin(2.0 * np.pi * self.freq * t)
        if param_automation and "gain_scale" in param_automation:
            scale = np.asarray(param_automation["gain_scale"], dtype=np.float64)[:n]
            sig = sig * scale
        sig32 = sig.astype(np.float32)
        return AudioBuffer(np.vstack([sig32, sig32]))


@pytest.mark.parametrize("k_routes", [0, 1, 3, 6])
def test_session_render_memoizes_trigger_track_source(
    tmp_path: Path, k_routes: int
) -> None:
    from vibewhl import NoteEvent, Pattern, PatternClip

    notes = [
        NoteEvent(pitch=36, start_beat=float(i), duration_beats=0.25, velocity=100)
        for i in range(4)
    ]
    pat = Pattern(name="trig_pat", notes=notes, length_beats=4.0)

    inst = _CountingInstrument(freq=110.0, amp=0.6)
    s = Session(bpm=120.0, bars=1)
    s.add_instrument_track(
        "trig", instrument=inst, clips=[PatternClip(pat, start_beat=0.0)]
    )

    pad = _sine_buffer(330.0, duration=s.total_samples / SAMPLE_RATE, amp=0.25)
    for i in range(max(1, k_routes)):
        s.add_track(f"pad_{i}", pad)
    for i in range(k_routes):
        s.add_modulation(
            target=f"track:pad_{i}.gain_db",
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger="trig",
            depth=-8.0,
            mode="add",
        )

    res = s.render(tmp_path / f"cached_k{k_routes}", target_lufs=-14.0)
    assert inst.render_calls == 1, (
        f"Expected 1 render call for K={k_routes}, got {inst.render_calls}"
    )

    # Bit-identical comparison against an uncached AudioBuffer-trigger baseline.
    ref_inst = _CountingInstrument(freq=110.0, amp=0.6)
    trig_buf = ref_inst.render(notes, timeline=s.timeline, duration_beats=4.0)
    s_ref = Session(bpm=120.0, bars=1)
    s_ref.add_track("trig", trig_buf)
    for i in range(max(1, k_routes)):
        s_ref.add_track(f"pad_{i}", pad)
    for i in range(k_routes):
        s_ref.add_modulation(
            target=f"track:pad_{i}.gain_db",
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger=trig_buf,
            depth=-8.0,
            mode="add",
        )
    ref = s_ref.render(tmp_path / f"ref_k{k_routes}", target_lufs=-14.0)

    mix_cached, _ = sf.read(res.mix_path, dtype="float32")
    mix_ref, _ = sf.read(ref.mix_path, dtype="float32")
    assert np.array_equal(mix_cached, mix_ref)
    for stem_path in sorted((tmp_path / f"cached_k{k_routes}" / "stems").glob("*.wav")):
        a, _ = sf.read(stem_path, dtype="float32")
        b, _ = sf.read(
            tmp_path / f"ref_k{k_routes}" / "stems" / stem_path.name, dtype="float32"
        )
        assert np.array_equal(a, b)


def test_session_source_cache_ghost_solo_synth_mod_and_isolation(
    tmp_path: Path,
) -> None:
    from vibewhl import NoteEvent, Pattern, PatternClip

    notes = [
        NoteEvent(pitch=36, start_beat=float(i), duration_beats=0.25, velocity=100)
        for i in range(4)
    ]
    pat = Pattern(name="trig_pat", notes=notes, length_beats=4.0)

    # 1. Muted ghost trigger track: renders once, drives modulation, stays absent from mix.
    ghost_inst = _CountingInstrument(freq=110.0, amp=0.6)
    s_ghost = Session(bpm=120.0, bars=1)
    pad = _sine_buffer(330.0, duration=s_ghost.total_samples / SAMPLE_RATE, amp=0.25)
    s_ghost.add_instrument_track(
        "ghost",
        instrument=ghost_inst,
        clips=[PatternClip(pat, start_beat=0.0)],
        mute=True,
    )
    s_ghost.add_track("pad_a", pad)
    s_ghost.add_track("pad_b", pad)
    for tgt in ("track:pad_a.gain_db", "track:pad_b.gain_db"):
        s_ghost.add_modulation(
            target=tgt,
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger="ghost",
            depth=-10.0,
            mode="add",
        )
    res_ghost = s_ghost.render(tmp_path / "ghost", target_lufs=-14.0)
    assert ghost_inst.render_calls == 1
    assert not (tmp_path / "ghost" / "stems" / "ghost.wav").exists()

    trig_buf = _CountingInstrument(freq=110.0, amp=0.6).render(
        notes, timeline=s_ghost.timeline, duration_beats=4.0
    )
    s_ghost_ref = Session(bpm=120.0, bars=1)
    s_ghost_ref.add_track("pad_a", pad)
    s_ghost_ref.add_track("pad_b", pad)
    for tgt in ("track:pad_a.gain_db", "track:pad_b.gain_db"):
        s_ghost_ref.add_modulation(
            target=tgt,
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger=trig_buf,
            depth=-10.0,
            mode="add",
        )
    res_ghost_ref = s_ghost_ref.render(tmp_path / "ghost_ref", target_lufs=-14.0)
    assert np.array_equal(
        sf.read(res_ghost.mix_path, dtype="float32")[0],
        sf.read(res_ghost_ref.mix_path, dtype="float32")[0],
    )

    # 2. Soloed session: non-soloed trigger track still renders once and drives modulation.
    solo_inst = _CountingInstrument(freq=110.0, amp=0.6)
    s_solo = Session(bpm=120.0, bars=1)
    s_solo.add_instrument_track(
        "trig",
        instrument=solo_inst,
        clips=[PatternClip(pat, start_beat=0.0)],
        solo=False,
    )
    s_solo.add_track("pad_a", pad, solo=True)
    s_solo.add_track("pad_b", pad, solo=True)
    for tgt in ("track:pad_a.gain_db", "track:pad_b.gain_db"):
        s_solo.add_modulation(
            target=tgt,
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger="trig",
            depth=-10.0,
            mode="add",
        )
    res_solo = s_solo.render(tmp_path / "solo", target_lufs=-14.0)
    assert solo_inst.render_calls == 1
    assert not (tmp_path / "solo" / "stems" / "trig.wav").exists()
    assert np.array_equal(
        sf.read(res_solo.mix_path, dtype="float32")[0],
        sf.read(res_ghost_ref.mix_path, dtype="float32")[0],
    )

    # 3. Trigger track with synth-parameter modulation re-assembles with param_curves in Step 1.
    synth_inst = _CountingInstrument(freq=110.0, amp=0.6)
    s_synth = Session(bpm=120.0, bars=1)
    s_synth.add_instrument_track(
        "trig", instrument=synth_inst, clips=[PatternClip(pat, start_beat=0.0)]
    )
    s_synth.add_track("pad_a", pad)
    s_synth.add_track("pad_b", pad)
    for tgt in ("track:pad_a.gain_db", "track:pad_b.gain_db"):
        s_synth.add_modulation(
            target=tgt,
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger="trig",
            depth=-8.0,
            mode="add",
        )
    s_synth.add_modulation(
        target="track:trig.synth.gain_scale",
        source=AutomationLane.from_pairs([(0.0, 0.25), (4.0, 0.75)]),
        mode="replace",
    )
    res_synth = s_synth.render(tmp_path / "synth_mod", target_lufs=-14.0)
    # Rendered once in topological order (with synth curves) and once for both trigger routes (without synth curves).
    assert synth_inst.render_calls == 2
    assert any(pa is None for pa in synth_inst.seen_param_automations)
    assert any(
        pa is not None and "gain_scale" in pa
        for pa in synth_inst.seen_param_automations
    )

    # Compare against uncached baseline (AudioBuffer trigger for pad ducking, synth curve on trig).
    ref_synth_inst = _CountingInstrument(freq=110.0, amp=0.6)
    s_synth_ref = Session(bpm=120.0, bars=1)
    s_synth_ref.add_instrument_track(
        "trig", instrument=ref_synth_inst, clips=[PatternClip(pat, start_beat=0.0)]
    )
    s_synth_ref.add_track("pad_a", pad)
    s_synth_ref.add_track("pad_b", pad)
    for tgt in ("track:pad_a.gain_db", "track:pad_b.gain_db"):
        s_synth_ref.add_modulation(
            target=tgt,
            source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
            trigger=trig_buf,
            depth=-8.0,
            mode="add",
        )
    s_synth_ref.add_modulation(
        target="track:trig.synth.gain_scale",
        source=AutomationLane.from_pairs([(0.0, 0.25), (4.0, 0.75)]),
        mode="replace",
    )
    res_synth_ref = s_synth_ref.render(tmp_path / "synth_mod_ref", target_lufs=-14.0)
    assert np.array_equal(
        sf.read(res_synth.mix_path, dtype="float32")[0],
        sf.read(res_synth_ref.mix_path, dtype="float32")[0],
    )
    assert np.array_equal(
        sf.read(tmp_path / "synth_mod" / "stems" / "trig.wav", dtype="float32")[0],
        sf.read(tmp_path / "synth_mod_ref" / "stems" / "trig.wav", dtype="float32")[0],
    )

    # 4. Backward compatibility of direct _trigger_buffer / _build_curves and no cross-render leakage.
    direct_inst = _CountingInstrument(freq=110.0, amp=0.5)
    s_iso = Session(bpm=120.0, bars=1)
    s_iso.add_instrument_track(
        "trig", instrument=direct_inst, clips=[PatternClip(pat, start_beat=0.0)]
    )
    s_iso.add_track("pad_a", pad)
    s_iso.add_modulation(
        target="track:pad_a.gain_db",
        source=EnvelopeFollower(attack_ms=5.0, release_ms=60.0),
        trigger="trig",
        depth=-6.0,
        mode="add",
    )
    buf_direct = s_iso._trigger_buffer("trig", s_iso.total_samples)
    assert buf_direct is not None and buf_direct.num_samples == s_iso.total_samples
    curves_direct, _ = s_iso._build_curves(s_iso.timeline, s_iso.total_samples)
    assert ("track", "pad_a", "gain_db", None) in curves_direct

    direct_inst.render_calls = 0
    s_iso.render(tmp_path / "iso_1", target_lufs=-14.0)
    assert direct_inst.render_calls == 1
    direct_inst.amp = 0.2
    s_iso.render(tmp_path / "iso_2", target_lufs=-14.0)
    assert direct_inst.render_calls == 2
    stem_1, _ = sf.read(tmp_path / "iso_1" / "stems" / "trig.wav", dtype="float32")
    stem_2, _ = sf.read(tmp_path / "iso_2" / "stems" / "trig.wav", dtype="float32")
    assert not np.array_equal(stem_1, stem_2)


def test_modulated_reverb_preserves_tail_state_and_short_final_chunks() -> None:
    # 10 ms burst followed by 1.99 s silence so reverb tail energy is isolated.
    n = SAMPLE_RATE * 2
    burst = np.zeros((2, n), dtype=np.float32)
    t_burst = np.arange(480, dtype=np.float64) / SAMPLE_RATE
    burst[:, :480] = (0.5 * np.sin(2.0 * np.pi * 440.0 * t_burst)).astype(np.float32)
    src = AudioBuffer(burst)

    static_out = FXChain().reverb(room_size=0.8, damping=0.4, mix=0.7).process(src)
    mod_curve = np.linspace(0.78, 0.82, n, dtype=np.float32)
    mod_out = (
        FXChain()
        .reverb(room_size=0.8, damping=0.4, mix=0.7)
        .modulate_param(0, "room_size", mod_curve, mode="replace")
        .process(src)
    )

    tail_slice = slice(SAMPLE_RATE // 2, n)
    static_tail_rms = float(np.sqrt(np.mean(static_out.data[:, tail_slice] ** 2)))
    mod_tail_rms = float(np.sqrt(np.mean(mod_out.data[:, tail_slice] ** 2)))
    assert static_tail_rms > 1e-3
    assert mod_tail_rms > static_tail_rms * 0.75
    assert np.all(np.isfinite(mod_out.data))

    # Streaming modulated plugins must safely handle final 1-sample and 2-sample chunks.
    for length in (1025, 1026):
        short_src = AudioBuffer(burst[:, :length].copy())
        curve = np.linspace(0.5, 0.7, length, dtype=np.float32)
        out = (
            FXChain()
            .reverb(room_size=0.5, mix=0.5)
            .modulate_param(0, "room_size", curve, mode="replace")
            .process(short_src)
        )
        assert out.shape == (2, length)
        assert out.data.dtype == np.float32
        assert np.all(np.isfinite(out.data))


def test_modulated_chorus_and_lowpass_constant_curve_equivalence() -> None:
    tone = _stereo_buffer(0.5)
    n = tone.num_samples

    # 1. Exact constant curves match static processing.
    static_ch = FXChain().chorus(rate_hz=1.5, depth=0.35, mix=0.6).process(tone)
    const_ch = (
        FXChain()
        .chorus(rate_hz=1.0, depth=0.35, mix=0.6)
        .modulate_param(0, "rate_hz", np.full(n, 1.5, dtype=np.float32), mode="replace")
        .process(tone)
    )
    assert np.allclose(const_ch.data, static_ch.data, atol=1e-5)

    # 2. Near-constant curve exercises chunked reset=False streaming path and preserves LFO state.
    stream_ch_curve = np.full(n, 1.5, dtype=np.float32)
    stream_ch_curve[-1] = 1.5 + 1e-6
    stream_ch = (
        FXChain()
        .chorus(rate_hz=1.5, depth=0.35, mix=0.6)
        .modulate_param(0, "rate_hz", stream_ch_curve, mode="replace")
        .process(tone)
    )
    assert np.allclose(stream_ch.data, static_ch.data, atol=1e-5)

    # 3. Lowpass constant + streaming equivalence and live cutoff sweep.
    static_lp = FXChain().lowpass(cutoff_hz=1200.0).process(tone)
    const_lp = (
        FXChain()
        .lowpass(cutoff_hz=5000.0)
        .modulate_param(
            0, "cutoff_hz", np.full(n, 1200.0, dtype=np.float32), mode="replace"
        )
        .process(tone)
    )
    assert np.allclose(const_lp.data, static_lp.data, atol=1e-5)

    stream_lp_curve = np.full(n, 1200.0, dtype=np.float32)
    stream_lp_curve[-1] = 1200.0 + 1e-4
    stream_lp = (
        FXChain()
        .lowpass(cutoff_hz=1200.0)
        .modulate_param(0, "cutoff_hz", stream_lp_curve, mode="replace")
        .process(tone)
    )
    assert np.allclose(stream_lp.data, static_lp.data, atol=1e-5)

    # Sweeping cutoff from 200 Hz to 10 kHz on a 4 kHz tone increases level in the second half.
    hi_tone = _sine_buffer(4000.0, 0.5, 0.3)
    sweep_curve = np.linspace(200.0, 10000.0, hi_tone.num_samples, dtype=np.float32)
    swept = (
        FXChain()
        .lowpass(cutoff_hz=200.0)
        .modulate_param(0, "cutoff_hz", sweep_curve, mode="replace")
        .process(hi_tone)
    )
    first_q = float(np.sqrt(np.mean(swept.data[:, : hi_tone.num_samples // 4] ** 2)))
    last_q = float(np.sqrt(np.mean(swept.data[:, 3 * hi_tone.num_samples // 4 :] ** 2)))
    assert last_q > first_q * 2.5


def test_modulated_delay_vectorized_accuracy_and_runtime() -> None:
    import time

    # Accuracy test covering fractional delays > 2 samples AND sub-2-sample fallback.
    n = 4096
    rng = np.random.default_rng(42)
    in_data = rng.uniform(-0.4, 0.4, size=(2, n)).astype(np.float32)
    src = AudioBuffer(in_data.copy())

    delay_samps = np.linspace(0.0, 120.0, n, dtype=np.float64)
    # Dip back below 2 samples mid-buffer to verify fallback transitions both ways.
    delay_samps[1500:1540] = np.linspace(3.0, 0.25, 40)
    delay_samps[1540:1580] = np.linspace(0.25, 4.0, 40)
    delay_sec = (delay_samps / float(SAMPLE_RATE)).astype(np.float32)
    fb_curve = np.linspace(0.2, 0.65, n, dtype=np.float32)
    mix_curve = np.linspace(0.3, 0.8, n, dtype=np.float32)

    actual = (
        FXChain()
        .delay(delay_seconds=0.01, feedback=0.3, mix=0.5)
        .modulate_param(0, "delay_seconds", delay_sec, mode="replace")
        .modulate_param(0, "feedback", fb_curve, mode="replace")
        .modulate_param(0, "mix", mix_curve, mode="replace")
        .process(src)
    )

    # Independent per-sample reference recurrence.
    ref_delayed = np.zeros((2, n), dtype=np.float32)
    ref_d = np.maximum(0.0, delay_sec.astype(np.float64)) * float(SAMPLE_RATE)
    for i in range(n):
        d = float(ref_d[i])
        if d <= 0.0:
            ref_delayed[:, i] = in_data[:, i]
            continue
        pos = i - d
        if pos < 0.0:
            continue
        k0 = int(pos)
        frac = pos - k0
        if k0 >= i:
            ref_delayed[:, i] = in_data[:, i]
            continue
        v0 = in_data[:, k0].astype(np.float64) + ref_delayed[:, k0].astype(
            np.float64
        ) * float(fb_curve[k0])
        if frac <= 0.0 or k0 + 1 >= i:
            ref_delayed[:, i] = v0.astype(np.float32)
        else:
            k1 = k0 + 1
            v1 = in_data[:, k1].astype(np.float64) + ref_delayed[:, k1].astype(
                np.float64
            ) * float(fb_curve[k1])
            ref_delayed[:, i] = ((1.0 - frac) * v0 + frac * v1).astype(np.float32)
    ref_out = (
        in_data * (1.0 - mix_curve[np.newaxis, :])
        + ref_delayed * mix_curve[np.newaxis, :]
    ).astype(np.float32)
    assert np.allclose(actual.data, ref_out, atol=1e-5)

    # Performance regression guard: 5-second stereo modulated delay should stay well under 0.5 s.
    n5 = SAMPLE_RATE * 5
    t5 = np.arange(n5, dtype=np.float32) / float(SAMPLE_RATE)
    buf5 = AudioBuffer(
        np.vstack(
            [
                0.3 * np.sin(2.0 * np.pi * 440.0 * t5),
                0.25 * np.sin(2.0 * np.pi * 550.0 * t5),
            ]
        )
    )
    dcurve5 = (0.05 + 0.02 * np.sin(2.0 * np.pi * 0.5 * t5)).astype(np.float32)
    chain5 = (
        FXChain()
        .delay(delay_seconds=0.05, feedback=0.45, mix=0.5)
        .modulate_param(0, "delay_seconds", dcurve5, mode="replace")
    )
    t0 = time.perf_counter()
    out5 = chain5.process(buf5)
    elapsed = time.perf_counter() - t0
    assert out5.shape == buf5.shape
    assert np.all(np.isfinite(out5.data))
    assert elapsed < 0.5, f"5s modulated delay took {elapsed * 1000.0:.1f} ms"


def test_adsr_smooth_retrigger_and_mid_attack_release() -> None:
    """Task 8: ADSRModulator retriggers smoothly from previous level without zero-drop clicks."""
    tl = Timeline(bpm=120.0)
    n = 4800  # 100 ms at 48 kHz
    gate = np.zeros(n, dtype=np.float32)
    gate[0:1000] = 1.0  # pulse 1 reaches sustain=0.6
    # 1-sample gap at 1000 (release hasn't reached 0!)
    gate[1001:1200] = 1.0  # pulse 2 retriggers mid-release, then releases mid-attack!

    adsr = ADSRModulator(
        attack=0.02, decay=0.005, sustain=0.6, release=0.05, unit="seconds"
    )
    env = adsr.evaluate(tl, n, gate=gate)
    assert env.shape == (n,)
    assert np.all(np.isfinite(env))
    # No sudden drop to 0 at retrigger sample 1001
    prev_lvl = float(env[1000])
    assert prev_lvl > 0.5
    assert abs(float(env[1001]) - prev_lvl) < 0.02
    # Mid-attack release at sample 1200 starts smoothly from the in-progress attack level
    assert abs(float(env[1200]) - float(env[1199])) < 0.02
    assert float(env[1200]) > prev_lvl


def test_modulator_wrapper_context_forwarding_and_cycle_safety() -> None:
    """Task 8: Slew/Quantize/MathCombiner/MacroKnob/custom modulators forward trigger/gate/notes/cc/pb."""
    from vibewhl.core.modulation import (
        ExpressionModulator,
        MacroKnob,
        MathCombinerModulator,
        QuantizeModulator,
        SlewModulator,
        VelocityModulator,
        evaluate_modulator,
        modulator_context_needs,
    )
    from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent

    tl = Timeline(bpm=120.0)
    n = 2400
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    cc = [CCEvent(beat=0.0, controller=1, value=127)]
    pb = [PitchBendEvent(beat=0.0, semitones=2.0)]
    trig = AudioBuffer(np.full((2, n), 0.5, dtype=np.float32))
    gate = np.ones(n, dtype=np.float32)

    vel = VelocityModulator()
    expr = ExpressionModulator(source="cc:1")
    env_f = EnvelopeFollower(attack_ms=1.0, release_ms=10.0)
    adsr = ADSRModulator(
        attack=0.005, decay=0.01, sustain=0.8, release=0.01, unit="seconds"
    )

    # Slew wrapping VelocityModulator
    slew_vel = SlewModulator(source=vel, rise_ms=2.0, fall_ms=2.0)
    out_sv = evaluate_modulator(slew_vel, tl, n, notes=notes)
    assert float(np.max(out_sv)) > 0.7

    # Quantize wrapping ExpressionModulator (CC forwarding)
    q_expr = QuantizeModulator(source=expr, steps=8)
    out_qe = evaluate_modulator(
        q_expr, tl, n, notes=notes, cc_events=cc, pitch_bends=pb
    )
    assert float(np.max(out_qe)) > 0.9

    # MathCombiner combining EnvelopeFollower + ADSRModulator (both trigger AND gate forwarded!)
    comb = MathCombinerModulator(source_a=env_f, source_b=adsr, op="add")
    needs_t, needs_g, needs_n = modulator_context_needs(comb)
    assert needs_t and needs_g and not needs_n
    out_c = evaluate_modulator(comb, tl, n, trigger=trig, gate=gate)
    assert float(np.max(out_c)) > 1.2

    # MacroKnob wrapping ExpressionModulator
    mk = MacroKnob("cc_macro", automation=expr)
    out_mk = evaluate_modulator(mk, tl, n, notes=notes, cc_events=cc, pitch_bends=pb)
    assert float(np.max(out_mk)) > 0.9

    # Custom modulator accepting cc_events and pitch_bends
    class _CustomCCMod:
        def evaluate(self, timeline, num_samples, *, cc_events=None, pitch_bends=None):
            val = 0.5 if (cc_events and pitch_bends) else 0.0
            return np.full(num_samples, val, dtype=np.float32)

    out_custom = evaluate_modulator(_CustomCCMod(), tl, n, cc_events=cc, pitch_bends=pb)
    assert np.allclose(out_custom, 0.5)

    # Cycle-safe modulator_context_needs does not infinite-loop
    a = SlewModulator(source=None)
    b = QuantizeModulator(source=a)
    a.source = b
    assert modulator_context_needs(a) == (False, False, False)
