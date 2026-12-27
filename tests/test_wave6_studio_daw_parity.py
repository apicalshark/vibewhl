"""Regression tests for Wave 6 (Studio Tools & Global DAW Parity, 12 tasks)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly import FolderTrack, Session, SpatialScene
from vibewhl.assembly.catalog import effect_catalog
from vibewhl.assembly.presets import (
    build_effect_rack_from_preset,
    build_instrument_from_preset,
    preset_from_effect_rack,
)
from vibewhl.core import (
    SAMPLE_RATE,
    ArrangementContext,
    AudioBuffer,
    AudioPitchMap,
    AutomationLane,
    BassPlayer,
    DrummerPlayer,
    GuitarPlayer,
    KeyboardPlayer,
    MidiFXChain,
    MidiFXRack,
    Pattern,
    Playlist,
    SectionProfile,
    Timeline,
    analyze_loudness_penalty,
    apply_phase_locked_warp,
    quantize_multitrack_warp_markers,
)
from vibewhl.core._wav_chunks import read_adm_chunks
from vibewhl.core.aquanode_modular import _MODULAR_PROCESSOR_REGISTRY
from vibewhl.core.delivery import DELIVERY_PRESETS as CORE_DELIVERY_PRESETS
from vibewhl.core.delivery import DeliveryPreset as CoreDeliveryPreset
from vibewhl.core.delivery import roundtrip_lossy_codec
from vibewhl.core.errors import MissingDependencyError, ParameterValidationError
from vibewhl.core.midi_fx_rack import MidiFXRackChain
from vibewhl.fx import (
    AudioEffectRack,
    EffectChain,
    FXChain,
    ResonanceSuppressor,
    apply_control_room_dsp,
)
from vibewhl.fx.master import DELIVERY_PRESETS as MASTER_DELIVERY_PRESETS
from vibewhl.fx.master import DeliveryPreset as MasterDeliveryPreset
from vibewhl.instruments import (
    AutoSampleConfig,
    DrumKit,
    DrumMicBus,
    DrumPad,
    DrumPadLayer,
    FMSynth,
    InstrumentRack,
    ModularSynth,
    RackLayer,
    SubtractiveSynth,
    WavetableSynth,
    auto_sample,
    build_modular_starter_patch,
)


def _sine_buf(
    freq_hz: float = 440.0, dur_s: float = 0.25, amp: float = 0.5
) -> AudioBuffer:
    n = int(SAMPLE_RATE * dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def test_task1_symbolic_sidechain_routing_and_lifecycle(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    kick = (
        Pattern()
        .add_note(36, 0.0, 0.5, velocity=120)
        .add_note(36, 2.0, 0.5, velocity=120)
    )
    pad = Pattern().add_note(60, 0.0, 4.0, velocity=100)
    session.add_track("kick", instrument=SubtractiveSynth(), pattern=kick)
    pad_fx = FXChain().spectral_sidechain_duck(
        sidechain="post_fx:kick", max_reduction_db=12.0, mix=1.0
    )
    session.add_track("pad", instrument=SubtractiveSynth(), pattern=pad, fx=pad_fx)
    bundle = session.render(tmp_path / "sc_out", bypass_mastering=True)
    assert bundle.mix.num_samples > 0
    assert np.isfinite(bundle.mix.data).all()

    session.rename_track("kick", "kick_main")
    stages = session.tracks["pad"].fx.stages  # type: ignore[union-attr]
    assert any(st.params.get("sidechain") == "post_fx:kick_main" for st in stages)

    session.remove_track("kick_main")
    stages_after = session.tracks["pad"].fx.stages  # type: ignore[union-attr]
    assert all(st.params.get("sidechain") != "post_fx:kick_main" for st in stages_after)


def test_task2_rack_architecture_parity_and_legacy_shim() -> None:
    aer = AudioEffectRack(
        chains=[
            EffectChain(name="clean", fx=FXChain().gain(gain_db=0.0)),
            EffectChain(name="warm", fx=FXChain().gain(gain_db=-3.0)),
        ]
    )
    preset = preset_from_effect_rack(aer, name="test_aer")
    rebuilt = build_effect_rack_from_preset(preset)
    assert isinstance(rebuilt, AudioEffectRack)
    assert len(rebuilt.chains) == 2

    mfx = MidiFXRack(
        chains=[
            MidiFXRackChain(name="a", midi_fx=MidiFXChain().transpose(semitones=0)),
        ]
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        mfx.bind_macro(1, "a", 0, "semitones", -12.0, 12.0)
        assert any(issubclass(w.category, DeprecationWarning) for w in rec)

    layer = RackLayer(
        name="l1",
        instrument=SubtractiveSynth(),
        fx=aer,
        midi_fx=mfx,
    )
    assert isinstance(layer.fx, FXChain)
    assert isinstance(layer.midi_fx, MidiFXRack)


def test_task3_aftertouch_end_to_end() -> None:
    pat = (
        Pattern()
        .add_note(60, 0.0, 2.0, velocity=100)
        .add_aftertouch(0.5, 110)
        .add_polytouch(60, 1.0, 120)
    )
    assert len(pat.aftertouch_events) == 1
    assert len(pat.polytouch_events) == 1

    tl = Timeline(bpm=120.0)
    for inst in (
        SubtractiveSynth(),
        FMSynth(),
        WavetableSynth(),
        InstrumentRack(layers=[RackLayer(name="s", instrument=SubtractiveSynth())]),
    ):
        buf = inst.render(
            pat,
            timeline=tl,
        )
        assert buf.num_samples > 0
        assert np.isfinite(buf.data).all()


def test_task4_autosampler_sustain_loops_and_release(tmp_path: Path) -> None:
    cfg = AutoSampleConfig(
        low_note=60,
        high_note=60,
        note_step=12,
        velocity_layers=(64, 120),
        note_duration_s=0.15,
        tail_s=0.1,
        detect_loop=True,
        capture_release=True,
        velocity_crossfade=10,
    )
    res = auto_sample(SubtractiveSynth(), tmp_path / "auto", config=cfg)
    assert len(res.sample_paths) >= 2
    assert res.sfz_path.exists()
    sampler = res.to_sampler()
    out = sampler.render(
        Pattern().add_note(60, 0.0, 0.5, velocity=100), timeline=Timeline(bpm=120.0)
    )
    assert out.num_samples > 0


def test_task5_resonance_suppressor_ms_delta_and_sidechain() -> None:
    src = _sine_buf(1000.0, dur_s=0.25, amp=0.6)
    sc = _sine_buf(1000.0, dur_s=0.25, amp=0.8)
    proc = ResonanceSuppressor(
        depth=0.8,
        max_reduction_db=12.0,
        stereo_mode="ms",
        delta=False,
        sidechain=sc,
    )
    out = proc(src)
    assert out.num_samples == src.num_samples
    assert np.isfinite(out.data).all()

    delta_out = ResonanceSuppressor(depth=0.8, max_reduction_db=12.0, delta=True)(src)
    assert delta_out.num_samples == src.num_samples

    chain_out = (
        FXChain()
        .resonance_suppressor(depth=0.6, max_reduction_db=8.0, stereo_mode="ms")
        .process(src)
    )
    assert chain_out.num_samples == src.num_samples


def test_task6_delivery_presets_and_control_room() -> None:
    assert CoreDeliveryPreset is MasterDeliveryPreset
    assert CORE_DELIVERY_PRESETS is MASTER_DELIVERY_PRESETS
    buf = _sine_buf(440.0, dur_s=0.5, amp=0.5)
    report = analyze_loudness_penalty(buf, "spotify")
    assert hasattr(report, "penalty_db")

    mon = apply_control_room_dsp(buf, loudness_target="spotify", codec_preview=None)
    assert mon.num_samples == buf.num_samples

    with pytest.raises((MissingDependencyError, ParameterValidationError)):
        roundtrip_lossy_codec(buf, codec="unsupported_codec_xyz")


def test_task7_spatial_session_adm_bwf_and_catalog(tmp_path: Path) -> None:
    scene = SpatialScene()
    az = AutomationLane.from_pairs([(0.0, -45.0), (1.0, 45.0)])
    scene.add_source(
        "lead",
        _sine_buf(440.0, dur_s=0.25),
        azimuth_deg=-45.0,
        azimuth_lane=az,
        lfe_send=0.2,
    )
    binaural = scene.render_binaural()
    assert binaural.num_samples > 0
    surr = scene.render_surround()
    assert surr.num_channels == 6

    adm_path = tmp_path / "scene.wav"
    scene.export_adm_bwf(adm_path)
    chunks = read_adm_chunks(adm_path)
    assert "axml" in chunks and "chna" in chunks

    sess = Session(bpm=120.0)
    sess.add_track(
        "synth", instrument=SubtractiveSynth(), pattern=Pattern().add_note(60, 0.0, 1.0)
    )
    sess.set_track_spatial("synth", azimuth_deg=30.0, elevation_deg=10.0)
    sp = sess.render_spatial(format="binaural")
    assert sp.num_samples > 0

    assert "resonance_suppressor" in effect_catalog()


def test_task8_drum_kit_stacking_rr_and_mic_bleed() -> None:
    hit_a = _sine_buf(100.0, dur_s=0.1, amp=0.5)
    hit_b = _sine_buf(220.0, dur_s=0.1, amp=0.4)
    kit = DrumKit(
        pads={
            36: DrumPad(
                layers=[
                    DrumPadLayer(buffer=hit_a, rr_group="close", lovel=1, hivel=127),
                    DrumPadLayer(
                        buffer=hit_b,
                        rr_group="room",
                        lovel=1,
                        hivel=127,
                        gain_db=-3.0,
                    ),
                ],
                layer_mode="stack",
                mic_bleed={"oh": 0.35},
            )
        },
        mic_buses=[DrumMicBus(name="oh", gain_db=-3.0, output_bus="oh")],
    )
    info = kit.inspect()
    assert "36" in info["pads"]
    pat = Pattern().add_note(36, 0.0, 0.25, velocity=100)
    stems = kit.render_stems(pat, timeline=Timeline(bpm=120.0))
    assert "mic:oh" in stems or "oh" in stems
    oh_stem = stems.get("mic:oh", stems.get("oh"))
    assert oh_stem is not None and oh_stem.num_samples > 0


def test_task9_polyphonic_pitch_map_and_resynthesis() -> None:
    t = np.arange(int(SAMPLE_RATE * 0.4), dtype=np.float64) / SAMPLE_RATE
    s = (
        0.3 * np.sin(2.0 * np.pi * 261.63 * t) + 0.3 * np.sin(2.0 * np.pi * 329.63 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([s, s]))
    pmap = AudioPitchMap.analyze(buf, mode="polyphonic")
    out = pmap.render(buf)
    assert out.num_samples == buf.num_samples
    assert np.isfinite(out.data).all()


def test_task10_arrangement_aware_session_players() -> None:
    ctx = ArrangementContext(
        tempo_bpm=120.0,
        key_root=60,
        total_beats=16.0,
        sections=[
            SectionProfile(
                name="verse",
                start_beat=0.0,
                duration_beats=8.0,
                energy=0.5,
                density=0.5,
            ),
            SectionProfile(
                name="chorus",
                start_beat=8.0,
                duration_beats=8.0,
                energy=0.9,
                density=0.85,
            ),
        ],
    )
    for player in (
        BassPlayer(style="pop"),
        KeyboardPlayer(style="comp"),
        GuitarPlayer(style="strum"),
        DrummerPlayer(style="rock"),
    ):
        pat = player.generate(ctx)
        assert len(pat.notes) > 0

    pl = Playlist()
    pl.add_session_player("bass", BassPlayer(), context=ctx, start_beat=0.0)
    assert len(pl.clips_for("bass")) == 1


def test_task11_folder_track_and_phase_locked_warp() -> None:
    sess = Session(bpm=120.0)
    sess.add_folder("drums", kind="summing", bus="drums_bus")
    sess.add_track(
        "kick", instrument=SubtractiveSynth(), pattern=Pattern().add_note(36, 0.0, 0.5)
    )
    sess.assign_to_folder("kick", "drums")
    assert isinstance(sess.folders["drums"], FolderTrack)
    assert sess.tracks["kick"].folder == "drums"
    assert sess.tracks["kick"].bus == "drums_bus"

    tree = sess.get_folder_tree()
    assert any(node["name"] == "drums" for node in tree)
    assert "Folder" in sess.inspect_text() or "drums" in sess.inspect_text()

    b1 = _sine_buf(110.0, dur_s=0.5)
    b2 = _sine_buf(220.0, dur_s=0.5)
    markers = quantize_multitrack_warp_markers({"a": b1, "b": b2}, bpm=120.0)
    warped = apply_phase_locked_warp({"a": b1, "b": b2}, markers)
    assert set(warped.keys()) == {"a", "b"}


def test_task12_modular_registry_and_modular_synth() -> None:
    expected = {
        "osc_polyblep",
        "noise_gen",
        "svf_filter",
        "biquad_filter",
        "vca",
        "wavefolder",
        "mixer_audio",
        "pan_stereo",
        "delay_line",
        "midi_to_cv",
    }
    assert expected.issubset(set(_MODULAR_PROCESSOR_REGISTRY.keys()))

    for name in ("subtractive_lead", "west_coast_fold", "poly_pad", "acid_bass"):
        patch, bindings = build_modular_starter_patch(name)
        assert patch is not None and len(bindings) > 0
        synth = ModularSynth(starter_patch=name)
        assert isinstance(synth, ModularSynth)
        buf = synth.render(
            Pattern().add_note(60, 0.0, 0.5, velocity=100).notes,
            Timeline(bpm=120.0),
        )
        assert buf.num_samples > 0
        assert np.isfinite(buf.data).all()

    synth = ModularSynth(starter_patch="subtractive_lead")
    preset = synth.to_preset(name="my_mod")
    rebuilt = build_instrument_from_preset(preset)
    assert isinstance(rebuilt, ModularSynth)
