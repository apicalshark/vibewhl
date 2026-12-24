"""Targeted regression tests for Wave 1 Part A (12 functional stability & audio rendering fixes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from typer.testing import CliRunner

from vibewhl.assembly.session import (
    MixVariant,
    Session,
)
from vibewhl.cli import app as cli_app
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.comping import CompRegion, TakeLane
from vibewhl.core.modulation import EnvelopeFollower
from vibewhl.core.playlist import AudioClip, KeyMap, PatternClip
from vibewhl.core.routing_types import SendRoute
from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.instruments.drum_kit import DrumKit, DrumPad, DrumPadLayer
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.rack import InstrumentRack, RackLayer
from vibewhl.instruments.sampler import (
    BeatSlicer,
    MultiZoneSampler,
    SampleInstrument,
    SampleZone,
)
from vibewhl.instruments.spectral_synth import SpectralSynth


def _sine_buf(freq: float, seconds: float, amp: float = 0.5) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


# ---------------------------------------------------------------------------
# A1: Comping flatten shifts late takes and crossfades
# ---------------------------------------------------------------------------


def test_a1_comping_flatten_preserves_late_take_start_and_tempo_map_crossfade() -> None:
    buf = _sine_buf(440.0, 4.0)
    # Take 0 starts at beat 0; Take 1 starts late at beat 5.0 (inside region [4.0, 8.0]).
    lane = TakeLane(
        takes=[
            AudioClip(source=buf, start_beat=0.0),
            AudioClip(source=buf, start_beat=5.0),
        ],
        comp_regions=[
            CompRegion(start_beat=0.0, end_beat=4.0, take_index=0, crossfade_ms=20.0),
            CompRegion(start_beat=4.0, end_beat=8.0, take_index=1, crossfade_ms=20.0),
        ],
    )
    tl = Timeline(bpm=120.0)
    clips = lane.flatten(timeline=tl)
    assert len(clips) == 2
    # Late-starting take must stay at beat 5.0 with trim_start_sec == 0.0, not shift to beat 4.0.
    assert abs(clips[1].start_beat - 5.0) < 1e-6
    assert abs(clips[1].trim_start_sec - 0.0) < 1e-6

    # Tempo-map-aware crossfade boundary conversion:
    # Base tempo 60 BPM (1.0 s/beat), jumps to 240 BPM (0.25 s/beat) at beat 2.0.
    tl_var = Timeline(bpm=60.0, tempo_points=[(0.0, 60.0), (2.0, 240.0)])
    lane_var = TakeLane(
        takes=[
            AudioClip(source=buf, start_beat=0.0),
            AudioClip(source=buf, start_beat=0.0),
        ],
        comp_regions=[
            CompRegion(start_beat=0.0, end_beat=4.0, take_index=0, crossfade_ms=100.0),
            CompRegion(start_beat=4.0, end_beat=6.0, take_index=1, crossfade_ms=100.0),
        ],
    )
    var_clips = lane_var.flatten(timeline=tl_var)
    assert len(var_clips) == 2
    # Half crossfade is 0.05s at 240 BPM (0.25 s/beat) => 0.2 beats before beat 4.0 => beat 3.8.
    # (Dividing by base tempo 60 BPM would wrongly give 3.95 beats.)
    expected_sec = tl_var.beats_to_seconds(4.0) - 0.05
    actual_sec = tl_var.beats_to_seconds(var_clips[1].start_beat)
    assert abs(actual_sec - expected_sec) < 1e-4
    assert abs(var_clips[1].start_beat - 3.8) < 1e-3


# ---------------------------------------------------------------------------
# A2: Sustain pedal tails truncate across five instruments + InstrumentRack
# ---------------------------------------------------------------------------


def test_a2_sustain_pedal_tails_preserved_across_five_instruments_and_rack() -> None:
    tl = Timeline(bpm=120.0)  # 0.5 s / beat
    src = _sine_buf(440.0, 3.0, amp=0.5)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    # Sustain held from beat 0.0 until beat 4.0 (2.0 s).
    ccs = [
        CCEvent(beat=0.0, controller=64, value=127, channel=0),
        CCEvent(beat=4.0, controller=64, value=0, channel=0),
    ]
    min_expected_samples = tl.beats_to_samples(4.0)

    sampler = SampleInstrument(src, root_note=60, release_s=0.1, loop=True)
    out_sampler = sampler.render(notes, timeline=tl, cc_events=ccs)
    assert out_sampler.num_samples >= min_expected_samples

    multi = MultiZoneSampler(
        zones=[SampleZone(src, root_note=60, release_s=0.1, loop=True)],
        release_s=0.1,
    )
    out_multi = multi.render(notes, timeline=tl, cc_events=ccs)
    assert out_multi.num_samples >= min_expected_samples

    gran = GranularSynth(src, release_s=0.1)
    out_gran = gran.render(notes, timeline=tl, cc_events=ccs)
    assert out_gran.num_samples >= min_expected_samples

    slicer = BeatSlicer(src, num_slices=1, base_note=60, one_shot=False)
    out_slicer = slicer.render(notes, timeline=tl, cc_events=ccs)
    assert out_slicer.num_samples >= min_expected_samples

    spec = SpectralSynth(src, release_s=0.1)
    out_spec = spec.render(notes, timeline=tl, cc_events=ccs)
    assert out_spec.num_samples >= min_expected_samples

    rack = InstrumentRack(layers=[RackLayer(name="s", instrument=sampler)])
    out_rack = rack.render(notes, timeline=tl, cc_events=ccs)
    assert out_rack.num_samples >= min_expected_samples


# ---------------------------------------------------------------------------
# A3: Session preview drops take lanes and bus solo
# ---------------------------------------------------------------------------


def test_a3_session_preview_preserves_take_lanes_and_bus_solo() -> None:
    s = Session(bpm=120.0, bars=2.0)
    vox_buf = _sine_buf(440.0, 4.0, amp=0.5)
    bass_buf = _sine_buf(110.0, 4.0, amp=0.5)

    s.add_bus("vox_bus", solo=True)
    s.add_bus("bass_bus", solo=False)
    s.add_track("vox", audio=_sine_buf(440.0, 0.01, amp=0.0), bus="vox_bus")
    s.add_track("bass", audio=bass_buf, bus="bass_bus")

    s.playlist.add_take_lane(
        "vox",
        TakeLane(
            takes=[AudioClip(source=vox_buf, start_beat=0.0)],
            comp_regions=[CompRegion(start_beat=0.0, end_beat=8.0, take_index=0)],
        ),
    )

    prev = s.render_preview(beats=(0.0, 4.0), master=False)
    # TakeLane audio must be audible (not silence).
    assert float(np.max(np.abs(prev.audio.data))) > 0.1
    # Unsoloed bass_bus (110 Hz) must not bleed into soloed vox_bus (440 Hz).
    spec = np.abs(np.fft.rfft(prev.audio.data[0]))
    freqs = np.fft.rfftfreq(prev.audio.num_samples, d=1.0 / SAMPLE_RATE)
    e_440 = float(np.max(spec[(freqs > 420) & (freqs < 460)]))
    e_110 = float(np.max(spec[(freqs > 90) & (freqs < 130)]))
    assert e_440 > 10.0 * max(e_110, 1e-6)


# ---------------------------------------------------------------------------
# A4: Solo drops sidechain triggers and leaks stems
# ---------------------------------------------------------------------------


def test_a4_solo_preserves_sidechain_ducking_and_isolates_multiout_stems(
    tmp_path: Path,
) -> None:
    # Part 1: Soloing a bus must keep sidechain trigger active for ducking without leaking it.
    s = Session(bpm=120.0, bars=1.0)
    kick_buf = _sine_buf(60.0, 2.0, amp=0.9)
    pad_buf = _sine_buf(880.0, 2.0, amp=0.5)

    s.add_bus("pad_bus", solo=True)
    s.add_track("kick", audio=kick_buf)
    s.add_track("pad", audio=pad_buf, bus="pad_bus")
    s.add_sidechain(
        trigger="kick",
        target="pad_bus",
        threshold_db=-24.0,
        ratio=10.0,
        attack_ms=1.0,
        release_ms=50.0,
    )
    b_ducked = s.render(tmp_path / "ducked", bypass_mastering=True)

    # Compare with an un-ducked soloed pad_bus.
    s_no_sc = Session(bpm=120.0, bars=1.0)
    s_no_sc.add_bus("pad_bus", solo=True)
    s_no_sc.add_track("pad", audio=pad_buf, bus="pad_bus")
    b_clean = s_no_sc.render(tmp_path / "clean", bypass_mastering=True)

    # Sidechain ducking must reduce pad_bus RMS significantly, and kick (60 Hz) must not leak.
    rms_ducked = float(np.sqrt(np.mean(b_ducked.mix.data**2)))
    rms_clean = float(np.sqrt(np.mean(b_clean.mix.data**2)))
    assert rms_ducked < rms_clean * 0.8
    spec = np.abs(np.fft.rfft(b_ducked.mix.data[0]))
    freqs = np.fft.rfftfreq(b_ducked.mix.num_samples, d=1.0 / SAMPLE_RATE)
    e_60 = float(np.max(spec[(freqs > 50) & (freqs < 70)]))
    e_880 = float(np.max(spec[(freqs > 860) & (freqs < 900)]))
    assert e_880 > 10.0 * max(e_60, 1e-6)

    # Part 2: Live multi-out track with one stem on soloed bus and another on master.
    kit = DrumKit(
        pads={
            36: DrumPad(
                layers=[DrumPadLayer(buffer=_sine_buf(80.0, 0.5, amp=0.3))],
                output_bus="kick_bus",
            ),
            38: DrumPad(
                layers=[DrumPadLayer(buffer=_sine_buf(1000.0, 0.5, amp=0.3))],
                output_bus="master",
            ),
        }
    )
    s_mo = Session(bpm=120.0, bars=1.0)
    s_mo.add_bus("kick_bus", solo=True)
    from vibewhl.core.pattern import Pattern

    pat = Pattern(
        notes=[
            NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=120),
            NoteEvent(pitch=38, start_beat=0.0, duration_beats=0.5, velocity=120),
        ],
        length_beats=4.0,
    )
    s_mo.add_track(
        "drums",
        instrument=kit,
        clips=[PatternClip(pattern=pat, start_beat=0.0)],
    )
    s_mo.tracks["drums"].multi_out = True
    b_mo = s_mo.render(tmp_path / "mo", bypass_mastering=True)
    spec_mo = np.abs(np.fft.rfft(b_mo.mix.data[0]))
    freqs_mo = np.fft.rfftfreq(b_mo.mix.num_samples, d=1.0 / SAMPLE_RATE)
    e_80 = float(np.max(spec_mo[(freqs_mo > 70) & (freqs_mo < 90)]))
    e_1000 = float(np.max(spec_mo[(freqs_mo > 980) & (freqs_mo < 1020)]))
    assert e_80 > 10.0 * max(e_1000, 1e-6)


# ---------------------------------------------------------------------------
# A5: Mix variant cache corrupts bus pre-FX sends
# ---------------------------------------------------------------------------


def test_a5_mix_variant_cache_preserves_bus_pre_fx_sends(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0)
    tone = _sine_buf(440.0, 2.0, amp=0.5)
    # src_bus has FX that completely silences its post-FX output (-60 dB gain),
    # while sending pre_fx at 0 dB to aux_bus.
    s.add_bus("aux_bus", fader_db=0.0)
    s.add_bus("dummy_bus", fader_db=0.0)
    s.add_bus(
        "src_bus",
        fx=FXChain().gain(-60.0),
        sends={"aux_bus": SendRoute(target="aux_bus", gain_db=0.0, tap="pre_fx")},
    )
    s.add_track("t1", audio=tone, bus="src_bus")
    s.add_track("t2", audio=_sine_buf(220.0, 2.0, amp=0.1), bus="dummy_bus")

    # Variant mutes dummy_bus (so src_bus is a cache hit and aux_bus recomputes from cached src_bus).
    variant = MixVariant(name="alt_aux", mute_buses=("dummy_bus",))
    bundle = s.render(
        tmp_path / "var_prefx",
        bypass_mastering=True,
        variants=[variant],
    )
    var_mix = bundle.variants["alt_aux"].mix
    # If pre_fx buffer was preserved on cache hit, aux_bus receives full-level pre-FX tone (~0.35 peak).
    # If corrupted to post-FX (-60 dB), peak would be < 0.002.
    assert float(np.max(np.abs(var_mix.data))) > 0.2


# ---------------------------------------------------------------------------
# A6: MIDI CC events bleed across instrument channels
# ---------------------------------------------------------------------------


def test_a6_midi_cc_events_isolated_by_channel() -> None:
    tl = Timeline(bpm=120.0)
    src = _sine_buf(440.0, 1.0, amp=0.5)
    notes_ch0 = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100, channel=0)
    ]
    # Mute channel 1 via CC7=0 and CC11=0; channel 0 must remain unaffected.
    ccs_ch1_mute = [
        CCEvent(beat=0.0, controller=7, value=0, channel=1),
        CCEvent(beat=0.0, controller=11, value=0, channel=1),
        CCEvent(beat=0.0, controller=1, value=127, channel=1),
        CCEvent(beat=0.0, controller=74, value=0, channel=1),
    ]

    slicer = BeatSlicer(src, num_slices=1, base_note=60)
    a = slicer.render(notes_ch0, timeline=tl)
    b = slicer.render(notes_ch0, timeline=tl, cc_events=ccs_ch1_mute)
    assert np.allclose(a.data, b.data, atol=1e-5)

    kit = DrumKit(pads={60: DrumPad(layers=[DrumPadLayer(buffer=src)])})
    a_kit = kit.render(notes_ch0, timeline=tl)
    b_kit = kit.render(notes_ch0, timeline=tl, cc_events=ccs_ch1_mute)
    assert np.allclose(a_kit.data, b_kit.data, atol=1e-5)

    spec = SpectralSynth(src, release_s=0.05)
    a_spec = spec.render(notes_ch0, timeline=tl)
    b_spec = spec.render(notes_ch0, timeline=tl, cc_events=ccs_ch1_mute)
    assert np.allclose(a_spec.data, b_spec.data, atol=1e-5)


# ---------------------------------------------------------------------------
# A7: File streaming restarts modulation curves every chunk
# ---------------------------------------------------------------------------


def test_a7_process_file_streams_modulation_curves_continuously(tmp_path: Path) -> None:
    src = _sine_buf(440.0, 1.0, amp=0.5)
    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    src.save_wav(in_wav)

    tl = Timeline(bpm=120.0)  # 2 beats = 1.0 s
    # Linear gain ramp from -24 dB at beat 0 to 0 dB at beat 2.
    lane = AutomationLane(
        points=[
            AutomationPoint(beat=0.0, value=-24.0),
            AutomationPoint(beat=2.0, value=0.0),
        ]
    )
    chain = FXChain().gain(0.0)
    chain.modulate_param(0, "gain_db", lane, mode="replace", timeline=tl)

    chain.process_file(in_wav, out_wav, chunk_frames=SAMPLE_RATE // 4)
    streamed = AudioBuffer.load_wav(out_wav)

    # First quarter should be much quieter than the last quarter (not restarting at -24 dB).
    q = SAMPLE_RATE // 4
    rms_first = float(np.sqrt(np.mean(streamed.data[:, :q] ** 2)))
    rms_last = float(np.sqrt(np.mean(streamed.data[:, 3 * q :] ** 2)))
    assert rms_last > rms_first * 3.0


# ---------------------------------------------------------------------------
# A8: Modulated sidechain stages reuse sample zero trigger
# ---------------------------------------------------------------------------


def test_a8_modulated_sidechain_stage_slices_trigger_per_window() -> None:
    n = SAMPLE_RATE  # 1.0 s
    main = _sine_buf(440.0, 1.0, amp=0.5)
    # Sidechain trigger is silent for the first 0.5 s and loud for the second 0.5 s.
    trig_arr = np.zeros((2, n), dtype=np.float32)
    t_half = np.arange(n // 2, dtype=np.float32) / float(SAMPLE_RATE)
    trig_wave = (0.9 * np.sin(2.0 * np.pi * 100.0 * t_half)).astype(np.float32)
    trig_arr[0, n // 2 :] = trig_wave
    trig_arr[1, n // 2 :] = trig_wave
    trig = AudioBuffer(trig_arr)

    chain = FXChain().sidechain_duck(
        threshold_db=-24.0, ratio=10.0, attack_ms=2.0, release_ms=20.0
    )
    # Vary threshold_db slightly across time to force modulate_stage_ola.
    thresh_curve = np.linspace(-26.0, -22.0, n, dtype=np.float32)
    out = chain.process(
        main,
        param_curves={0: {"threshold_db": thresh_curve}},
        sidechain_trigger=trig,
    )
    # Second half must be noticeably ducked compared to the first half.
    rms_first = float(np.sqrt(np.mean(out.data[:, : n // 2 - 4096] ** 2)))
    rms_second = float(np.sqrt(np.mean(out.data[:, n // 2 + 4096 :] ** 2)))
    assert rms_second < rms_first * 0.7


# ---------------------------------------------------------------------------
# A9: Blend key clearing breaks five FX stages
# ---------------------------------------------------------------------------


def test_a9_blend_key_clearing_preserves_sibling_params_on_five_fx_stages() -> None:
    buf = _sine_buf(440.0, 0.25, amp=0.4)
    cases: list[tuple[FXChain, str, float, str, float]] = [
        (FXChain().chorus(depth=0.5, mix=0.5), "mix", 0.7, "depth", 0.3),
        (FXChain().phaser(depth=0.5, mix=0.5), "mix", 0.7, "depth", 0.3),
        (FXChain().ring_modulator(depth=0.5, mix=0.5), "mix", 0.7, "depth", 0.3),
        (FXChain().de_reverb(amount=0.5, mix=0.5), "mix", 0.7, "amount", 0.3),
        (FXChain().octaver(dry_level=0.5, mix=0.5), "mix", 0.7, "dry_level", 0.3),
    ]
    for chain, k1, v1, k2, v2 in cases:
        stage = chain.stages[0]
        stage.set_param(k1, v1)
        assert stage.params[k2] is not None
        stage.set_param(k2, v2)
        assert stage.params[k1] is not None
        out = chain.process(buf)
        assert out.num_samples == buf.num_samples


# ---------------------------------------------------------------------------
# A10: Freeze cache ignores key map and trigger edits
# ---------------------------------------------------------------------------


def test_a10_freeze_fingerprint_tracks_key_map_and_trigger_edits() -> None:
    from vibewhl.assembly._session_freeze import track_freeze_fingerprint

    s = Session(bpm=120.0, bars=1.0)
    s.add_track("trig", audio=_sine_buf(100.0, 1.0, amp=0.5))
    s.add_track("pad", audio=_sine_buf(440.0, 1.0, amp=0.5), fx=FXChain().gain(0.0))
    s.add_modulation(
        target="pad.fx:0.gain_db",
        source=EnvelopeFollower(),
        trigger="trig",
        depth=-6.0,
    )

    fp_initial = track_freeze_fingerprint(s, s.tracks["pad"], "pre_fader")

    # Editing key_map must change the fingerprint.
    s.playlist.key_map = KeyMap()
    s.playlist.key_map.add(0.0, "D", "minor")
    fp_keymap = track_freeze_fingerprint(s, s.tracks["pad"], "pre_fader")
    assert fp_keymap != fp_initial

    # Editing upstream trigger track audio must also change the fingerprint.
    s.tracks["trig"].audio = _sine_buf(200.0, 1.0, amp=0.8)
    fp_trig = track_freeze_fingerprint(s, s.tracks["pad"], "pre_fader")
    assert fp_trig != fp_keymap


# ---------------------------------------------------------------------------
# A11: CLI render rejects manifests from external relink
# ---------------------------------------------------------------------------


def test_a11_cli_render_allow_external_paths_accepts_relinked_manifest(
    tmp_path: Path,
) -> None:
    ext_dir = tmp_path / "external_samples"
    ext_dir.mkdir()
    ext_wav = ext_dir / "lead.wav"
    _sine_buf(440.0, 0.25, amp=0.4).save_wav(ext_wav)

    proj_dir = tmp_path / "project"
    proj_dir.mkdir()
    script = proj_dir / "song.py"
    script.write_text(
        "from vibewhl.assembly import Session\n"
        "from vibewhl.core.playlist import AudioClip\n"
        "def build_session():\n"
        "    s = Session(bpm=120.0, bars=1.0)\n"
        "    s.add_track('lead', clips=[AudioClip(source='missing/lead.wav', start_beat=0.0)])\n"
        "    return s\n",
        encoding="utf-8",
    )

    manifest_path = proj_dir / "vibewhl.assets.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "assets": {
                    "missing/lead.wav": {
                        "path": "missing/lead.wav",
                        "sha256": None,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    # Relink via CLI with --allow-external-paths writes external absolute path into vibewhl.assets.json.
    res_relink = runner.invoke(
        cli_app,
        [
            "relink",
            str(manifest_path),
            "--search-dir",
            str(ext_dir),
            "--allow-external-paths",
        ],
    )
    assert res_relink.exit_code == 0, res_relink.output

    out_wav = tmp_path / "out.wav"
    # Without --allow-external-paths, CLI render rejects external manifest path.
    res_denied = runner.invoke(
        cli_app, ["render", str(script), "-o", str(out_wav), "--bypass-mastering"]
    )
    assert res_denied.exit_code != 0

    # With --allow-external-paths, CLI render succeeds.
    res_ok = runner.invoke(
        cli_app,
        [
            "render",
            str(script),
            "-o",
            str(out_wav),
            "--bypass-mastering",
            "--allow-external-paths",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert out_wav.exists()


# ---------------------------------------------------------------------------
# A12: CLI file render deletes requested sidecar artifacts
# ---------------------------------------------------------------------------


def test_a12_cli_file_render_preserves_requested_sidecar_artifacts(
    tmp_path: Path,
) -> None:
    script = tmp_path / "sidecar_song.py"
    script.write_text(
        "import numpy as np\n"
        "from vibewhl.assembly import Session\n"
        "from vibewhl.core import AudioBuffer, SAMPLE_RATE\n"
        "def build_session():\n"
        "    s = Session(bpm=120.0, bars=1.0)\n"
        "    t = np.arange(SAMPLE_RATE, dtype=np.float32) / float(SAMPLE_RATE)\n"
        "    w = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)\n"
        "    s.add_bus('music')\n"
        "    s.add_track('lead', bus='music', audio=AudioBuffer(np.stack([w, w])))\n"
        "    return s\n",
        encoding="utf-8",
    )
    out_wav = tmp_path / "render_out" / "final_mix.wav"
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "render",
            str(script),
            "-o",
            str(out_wav),
            "--bypass-mastering",
            "--report",
            "--stem-diagnostics",
            "--bus-stems",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload: dict[str, Any] = json.loads(res.stdout)
    bundle_info = payload["bundles"][0]
    assert Path(bundle_info["mix_path"]).is_file()
    assert bundle_info["report_path"] is not None
    assert Path(bundle_info["report_path"]).is_file()
    assert bundle_info["stem_diagnostics_path"] is not None
    assert Path(bundle_info["stem_diagnostics_path"]).is_file()
    assert bundle_info["bus_stems_dir"] is not None
    assert Path(bundle_info["bus_stems_dir"]).is_dir()
    assert any(Path(bundle_info["bus_stems_dir"]).glob("*.wav"))
