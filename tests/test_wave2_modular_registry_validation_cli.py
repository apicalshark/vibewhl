"""Wave 2 consolidated regression tests covering all 6 vertical slices:

1. ModularSynth complete vertical slice (envelope continuity, InstrumentProtocol,
   registry discovery, thread-safe per-render DSP state, public processor API,
   typed validation, hardened from_dict, vectorized DSP + shallow cloning).
2. InstrumentRegistry.create() & CatalogRegistry.create() across all preset-advertising
   instruments.
3. Layer 1 core subsystem validation (7 modules + empty deconvolution FFT guard) and
   Playlist.add_session_player() beat-aligned chord/section lookup.
4. Delivery API JSON serialization (NaN/Inf-safe), AudioBuffer validation, unknown
   compliance metric rejection, and Netflix dialogue gating in analyze_loudness_penalty.
5. M4A preview FFmpeg opt-in contract (roundtrip_lossy_codec, apply_control_room_dsp,
   Session.monitor).
6. Audio CLI dry-run flag/input/overwrite validation and output integrity (split atomic
   pre-check, analyze plot overwrite protection, plot extension validation, diff --json
   ok=false on threshold failure, master-album --compact).
"""

from __future__ import annotations

import concurrent.futures
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly.catalog import get_catalog_registry
from vibewhl.assembly.registry import get_instrument_registry
from vibewhl.assembly.session import Session
from vibewhl.cli import app
from vibewhl.core.alignment import (
    align_audio_pitch_map,
    align_audio_warp_markers,
    align_clip_to_guide,
)
from vibewhl.core.aquanode_modular import (
    MODULAR_AUDIO_PROCESSORS,
    AnalogEG,
    AquanodeModularPatch,
    get_modular_processor,
    list_modular_processors,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.delivery import (
    DELIVERY_PRESETS,
    CodecRoundtripReport,
    ComplianceRule,
    analyze_all_loudness_penalties,
    analyze_loudness_penalty,
    apply_streaming_normalization,
    roundtrip_lossy_codec,
    validate_delivery,
)
from vibewhl.core.errors import (
    DSPExecutionError,
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.ir_capture import deconvolve_sine_sweep, generate_log_sine_sweep
from vibewhl.core.metronome import (
    mix_click_track_into_audio,
    prepend_count_in,
    render_click_track,
)
from vibewhl.core.pitch_map import AudioPitchMap, PitchNote
from vibewhl.core.playlist import ChordBlock, ChordLane, Playlist
from vibewhl.core.plotting import render_loudness_svg
from vibewhl.core.reverse_engineer import mrstft_mel_loss, reverse_engineer_mix
from vibewhl.core.session_players import (
    ArrangementContext,
    BassPlayer,
    SectionProfile,
)
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.control_room import apply_control_room_dsp
from vibewhl.instruments.modular_synth import MODULAR_SYNTH_PRESETS, ModularSynth
from vibewhl.instruments.protocol import InstrumentProtocol
from vibewhl.theory.harmony import Chord

runner = CliRunner()


def _make_tone(
    freq_hz: float = 440.0, duration_s: float = 0.5, amp: float = 0.25
) -> AudioBuffer:
    n = int(SAMPLE_RATE * duration_s)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


# ---------------------------------------------------------------------------
# Slice 1: ModularSynth complete vertical slice
# ---------------------------------------------------------------------------


def test_modular_envelope_continuity_across_256_sample_blocks() -> None:
    """AnalogEG decays continuously across 256-sample blocks instead of restarting per block."""
    eg = AnalogEG(attack_s=0.005, decay_s=0.05, sustain=0.25, release_s=0.05)
    patch = AquanodeModularPatch(block_size=256)
    patch.add_processor_node(
        "osc",
        "osc_polyblep",
        params={"waveform": "sine", "freq_hz": 440.0},
    )
    patch.add_cv_block("eg", eg)
    patch.nodes["eg"].params["gate_samples"] = 4096
    patch.add_processor_node("vca", "vca")
    patch.connect("osc", "vca", src_port="out", dst_port="in")
    patch.connect("eg", "vca", src_port="out", dst_port="cv")
    patch.output_node = "vca"

    outputs = patch.process(num_samples=4096)
    eg_out = np.asarray(outputs["eg"]).ravel()
    vca_out = np.asarray(outputs["vca"])
    mono = vca_out[0] if vca_out.ndim == 2 else vca_out
    # Attack peaks near 1.0 around sample 220 (0.005s @ 44.1kHz); by block 10 (samples 2560..2816)
    # the envelope must have decayed to sustain (~0.25), NOT restarted at 0/1 per 256-sample block.
    assert float(np.max(eg_out[180:300])) > 0.85
    assert 0.20 < float(np.mean(eg_out[2560:2816])) < 0.35
    peak_early = float(np.max(np.abs(mono[180:400])))
    peak_sustain = float(np.max(np.abs(mono[2560:2816])))
    assert peak_early > peak_sustain * 2.0


def test_modular_synth_protocol_registry_and_thread_safety() -> None:
    """ModularSynth satisfies InstrumentProtocol, is discoverable in InstrumentRegistry, and renders thread-safely."""
    synth = ModularSynth(starter_patch="subtractive_lead")
    assert isinstance(synth, InstrumentProtocol)
    assert isinstance(synth.parameter_defaults(), dict)

    reg = get_instrument_registry()
    cat = reg.to_catalog()
    assert "ModularSynth" in cat
    assert set(MODULAR_SYNTH_PRESETS).issubset(set(cat["ModularSynth"]["presets"]))

    created = reg.create("ModularSynth", preset=MODULAR_SYNTH_PRESETS[1])
    assert isinstance(created, ModularSynth)

    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.25, duration_beats=0.5, velocity=95),
    ]
    tl = Timeline(bpm=120.0)

    def _render_once(i: int) -> np.ndarray:
        s = ModularSynth(
            starter_patch=MODULAR_SYNTH_PRESETS[i % len(MODULAR_SYNTH_PRESETS)]
        )
        return s.render(notes, tl, duration_beats=1.0).data

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_render_once, range(8)))
    for i in range(4):
        np.testing.assert_allclose(results[i], results[i + 4], atol=1e-6)


def test_modular_public_processor_api_and_validation() -> None:
    """Public processor lookup/add API and typed validation reject invalid params and malformed payloads."""
    procs = list_modular_processors()
    assert "osc_polyblep" in procs
    assert "svf_filter" in procs
    assert callable(get_modular_processor("svf_filter"))
    assert set(MODULAR_AUDIO_PROCESSORS).issubset(set(procs))

    with pytest.raises(LookupValidationError):
        get_modular_processor("nonexistent_processor")

    patch = AquanodeModularPatch()
    patch.add_processor_node(
        "osc", "osc_polyblep", params={"waveform": "invalid_wave", "freq_hz": 220.0}
    )
    patch.output_node = "osc"
    with pytest.raises(ParameterValidationError):
        patch.process(num_samples=256)

    patch_svf = AquanodeModularPatch()
    patch_svf.add_processor_node(
        "osc", "osc_polyblep", params={"waveform": "saw", "freq_hz": 220.0}
    )
    patch_svf.add_processor_node("flt", "svf_filter", params={"mode": "bogus"})
    patch_svf.connect("osc", "flt", src_port="out", dst_port="in")
    patch_svf.output_node = "flt"
    with pytest.raises(ParameterValidationError):
        patch_svf.process(num_samples=256)

    patch_dly = AquanodeModularPatch()
    patch_dly.add_processor_node(
        "osc", "osc_polyblep", params={"waveform": "sine", "freq_hz": 220.0}
    )
    patch_dly.add_processor_node("dly", "delay_line", params={"delay_ms": -5.0})
    patch_dly.connect("osc", "dly", src_port="out", dst_port="in")
    patch_dly.output_node = "dly"
    with pytest.raises(ParameterValidationError):
        patch_dly.process(num_samples=256)

    with pytest.raises(TypeValidationError):
        AquanodeModularPatch.from_dict("not a dict")  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        AquanodeModularPatch.from_dict({"nodes": [{"kind": "audio"}]})


# ---------------------------------------------------------------------------
# Slice 2: Registry create() across all preset-advertising instruments
# ---------------------------------------------------------------------------


def test_registry_create_with_preset_across_catalog() -> None:
    """InstrumentRegistry.create() and CatalogRegistry.create() accept preset= for all offline-runnable instruments."""
    reg = get_instrument_registry()
    cat_reg = get_catalog_registry()
    cat = reg.to_catalog()

    preset_entries = [(k, v) for k, v in sorted(cat.items()) if v.get("presets")]
    assert len(preset_entries) >= 107

    for name, entry in preset_entries:
        if name == "SoundFont":
            # External downloadable soundbank (not bundled offline)
            continue
        p = entry["presets"][0]
        obj = reg.create(name, preset=p)
        assert obj is not None
        obj2 = cat_reg.create(name, kind="instrument", preset=p)
        assert obj2 is not None


# ---------------------------------------------------------------------------
# Slice 3: Core subsystem validation & Playlist.add_session_player()
# ---------------------------------------------------------------------------


def test_playlist_add_session_player_queries_chord_at_placement_beat() -> None:
    """add_session_player(start_beat=8.0) queries chords/sections at beat 8, not beat 0."""
    pl = Playlist()
    pl.chord_lane = ChordLane(
        blocks=[
            ChordBlock(start_beat=0.0, duration_beats=8.0, chord=Chord.parse("C")),
            ChordBlock(start_beat=8.0, duration_beats=8.0, chord=Chord.parse("F#")),
        ]
    )
    clip = pl.add_session_player(
        "bass",
        BassPlayer(style="roots", seed=7),
        start_beat=8.0,
        duration_beats=4.0,
    )
    assert clip.start_beat == pytest.approx(8.0)
    assert len(clip.pattern.notes) > 0
    # Pattern events are clip-relative (start near 0, not double-offset at 8)
    assert min(n.start_beat for n in clip.pattern.notes) < 4.0
    # Pitch classes must reflect F# (pc=6), NOT C (pc=0)
    pcs = {n.pitch % 12 for n in clip.pattern.notes}
    assert 6 in pcs
    assert 0 not in pcs


def test_core_layer1_validation_contracts() -> None:
    """Core audio modules reject invalid AudioBuffers, non-finite floats, out-of-range MIDI, and empty sweeps."""
    tone = _make_tone(440.0, 0.25)

    # Empty recorded sweep at fast FFT length (e.g., 16 samples -> n_inv-1=15, or 1.0s) must raise ParameterValidationError
    empty = AudioBuffer.silence(0)
    with pytest.raises(ParameterValidationError):
        deconvolve_sine_sweep(empty, duration_s=0.1)
    with pytest.raises(ParameterValidationError):
        generate_log_sine_sweep(duration_s=0.1, amplitude_db=float("nan"))

    # alignment.py
    with pytest.raises(TypeValidationError):
        align_audio_warp_markers("not_a_buf", tone)  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        align_audio_pitch_map(tone, tone, fmin_hz=float("nan"))
    with pytest.raises(ParameterValidationError):
        align_clip_to_guide(tone, tone, start_beat=float("nan"))

    # metronome.py
    tl = Timeline(bpm=120.0)
    with pytest.raises(ParameterValidationError):
        render_click_track(tl, float("nan"))
    with pytest.raises(TypeValidationError):
        prepend_count_in("not_a_buf", 100)  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        mix_click_track_into_audio(tone, tl, 4.0, click_gain_db=float("inf"))

    # pitch_map.py
    with pytest.raises(ParameterValidationError):
        PitchNote(start_sec=0.0, end_sec=0.5, detected_midi=200.0)
    with pytest.raises(ParameterValidationError):
        PitchNote(start_sec=0.0, end_sec=0.5, detected_midi=60.0, gain_db=float("nan"))
    with pytest.raises(TypeValidationError):
        AudioPitchMap.analyze("not_a_buf")  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError):
        AudioPitchMap(notes=[]).render("not_a_buf")  # type: ignore[arg-type]

    # plotting.py
    with pytest.raises(ParameterValidationError):
        render_loudness_svg(tone, window_s=float("nan"))

    # reverse_engineer.py
    with pytest.raises(ParameterValidationError):
        reverse_engineer_mix({}, tone)
    with pytest.raises(ParameterValidationError):
        mrstft_mel_loss(tone, tone, alpha_lr=float("nan"))

    # session_players.py
    with pytest.raises(ParameterValidationError):
        SectionProfile(
            name="v", start_beat=0.0, duration_beats=4.0, energy=float("nan")
        )
    with pytest.raises(ParameterValidationError):
        ArrangementContext(key_root=150)


# ---------------------------------------------------------------------------
# Slice 4 & Slice 5: Delivery API & M4A FFmpeg Opt-In Contract
# ---------------------------------------------------------------------------


def test_delivery_json_validation_unknown_metric_and_dialogue_gating() -> None:
    """Delivery types serialize cleanly to strict JSON, validate AudioBuffer, reject unknown metrics, and honor dialogue gating."""
    tone = _make_tone(1000.0, 1.0, amp=0.2)
    silent = AudioBuffer.silence(0)

    # JSON serialization (strict allow_nan=False) including -inf on silent buffer
    dp_json = DELIVERY_PRESETS["netflix"].to_json()
    assert json.loads(dp_json)["dialogue_gated"] is True

    pen_silent = analyze_loudness_penalty(silent, "spotify")
    pen_data = json.loads(pen_silent.to_json())
    assert pen_data["integrated_lufs"] is None

    rule = ComplianceRule(metric="integrated_lufs", min_value=-16.0, max_value=-12.0)
    assert json.loads(rule.to_json())["metric"] == "integrated_lufs"

    rep = validate_delivery(tone, "spotify")
    assert "checks" in json.loads(rep.to_json())

    # CodecRoundtripReport JSON
    crr = CodecRoundtripReport(
        codec="mp3",
        bitrate="128k",
        decoded=silent,
        artifact_delta=silent,
        lag_samples=0,
        pre_true_peak_dbtp=float("-inf"),
        post_true_peak_dbtp=float("-inf"),
        overshoot_db=0.0,
        clipped_samples=0,
        artifact_rms_db=float("-inf"),
    )
    assert json.loads(crr.to_json())["pre_true_peak_dbtp"] is None

    # AudioBuffer validation on all public delivery functions
    for fn in (
        analyze_loudness_penalty,
        analyze_all_loudness_penalties,
        apply_streaming_normalization,
        roundtrip_lossy_codec,
    ):
        with pytest.raises(TypeValidationError):
            fn("not_a_buf")  # type: ignore[arg-type]

    # Unknown compliance metric raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        validate_delivery(
            tone,
            "spotify",
            extra_rules=[ComplianceRule(metric="does_not_exist_metric", max_value=0.0)],
        )

    # Netflix dialogue gating: a pure 50 Hz sub-bass tone has speech-band energy ~0,
    # while a 1000 Hz tone has strong speech-band energy; verify dialogue_gated branch is exercised.
    sub_bass = _make_tone(50.0, 1.0, amp=0.2)
    pen_netflix = analyze_loudness_penalty(sub_bass, "netflix")
    pen_spot = analyze_loudness_penalty(sub_bass, "spotify")
    assert pen_netflix.preset.dialogue_gated is True
    assert pen_netflix.integrated_lufs != pen_spot.integrated_lufs


def test_m4a_preview_requires_explicit_allow_ffmpeg_opt_in() -> None:
    """roundtrip_lossy_codec, apply_control_room_dsp, and Session.monitor enforce keyword-only allow_ffmpeg=False."""
    for fn in (roundtrip_lossy_codec, apply_control_room_dsp, Session.monitor):
        p = inspect.signature(fn).parameters["allow_ffmpeg"]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is False

    tone = _make_tone(440.0, 0.25)
    with pytest.raises(DSPExecutionError, match="allow_ffmpeg=True"):
        roundtrip_lossy_codec(tone, codec="m4a")

    with pytest.raises(DSPExecutionError, match="allow_ffmpeg=True"):
        apply_control_room_dsp(tone, codec_preview="m4a")

    sess = Session(bpm=120.0, bars=1)
    sess.set_control_room(codec_preview="m4a")
    with pytest.raises(DSPExecutionError, match="allow_ffmpeg=True"):
        sess.monitor(tone)


# ---------------------------------------------------------------------------
# Slice 6: Audio CLI dry-run checks & output integrity
# ---------------------------------------------------------------------------


def test_cli_dry_run_overwrite_and_output_integrity(tmp_path: Path) -> None:
    """CLI dry-run validates flags/audio/overwrite, split pre-checks atomically, plot checks ext, diff sets ok=false, master-album --compact emits JSON."""
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    bad_wav = tmp_path / "bad.wav"
    _make_tone(440.0, 0.3, amp=0.4).save_wav(wav_a)
    _make_tone(660.0, 0.3, amp=0.4).save_wav(wav_b)
    bad_wav.write_text("not a wav file", encoding="utf-8")

    # 1. Dry-run rejects corrupt audio input and existing overwrite collision
    existing_out = tmp_path / "exists.wav"
    existing_out.write_bytes(b"placeholder")
    res_bad = runner.invoke(
        app, ["warp", str(bad_wav), "-o", str(tmp_path / "w.wav"), "--dry-run"]
    )
    assert res_bad.exit_code != 0

    res_ovw = runner.invoke(
        app, ["warp", str(wav_a), "-o", str(existing_out), "--dry-run"]
    )
    assert res_ovw.exit_code != 0

    res_rd_bad = runner.invoke(
        app,
        [
            "replace-drums",
            str(wav_a),
            "-o",
            str(tmp_path / "rd.wav"),
            "--bpm",
            "-10",
            "--dry-run",
        ],
    )
    assert res_rd_bad.exit_code != 0

    # 2. plot rejects mismatched extension (spectrogram -> .svg, loudness -> .png)
    res_plot_bad = runner.invoke(
        app,
        [
            "plot",
            str(wav_a),
            str(tmp_path / "spec.svg"),
            "--kind",
            "spectrogram",
            "--dry-run",
        ],
    )
    assert res_plot_bad.exit_code != 0

    res_plot_bad2 = runner.invoke(
        app,
        [
            "plot",
            str(wav_a),
            str(tmp_path / "loud.png"),
            "--kind",
            "loudness",
            "--dry-run",
        ],
    )
    assert res_plot_bad2.exit_code != 0

    # 3. analyze enforces overwrite protection on plot outputs
    existing_plot = tmp_path / "wf.png"
    existing_plot.write_bytes(b"existing")
    res_an = runner.invoke(
        app, ["analyze", str(wav_a), "--plot-waveform", str(existing_plot)]
    )
    assert res_an.exit_code != 0
    assert existing_plot.read_bytes() == b"existing"

    # 4. split pre-checks all planned outputs before writing partial files
    # Create a buffer with 2 bursts separated by silence
    burst = _make_tone(440.0, 0.15, amp=0.5).data
    sil = np.zeros((2, int(SAMPLE_RATE * 0.4)), dtype=np.float32)
    two_burst = AudioBuffer(np.concatenate([burst, sil, burst], axis=1))
    split_src = tmp_path / "two.wav"
    two_burst.save_wav(split_src)
    split_dir = tmp_path / "split_out"
    split_dir.mkdir()
    # Pre-create ONLY the second file; split must fail WITHOUT creating two_001.wav
    (split_dir / "two_002.wav").write_bytes(b"keep")
    res_split = runner.invoke(app, ["split", str(split_src), str(split_dir)])
    assert res_split.exit_code != 0
    assert not (split_dir / "two_001.wav").exists()
    assert (split_dir / "two_002.wav").read_bytes() == b"keep"

    # 5. diff --json sets ok=false on threshold failure
    res_diff = runner.invoke(
        app,
        ["diff", str(wav_a), str(wav_b), "--max-rms-db", "-80.0", "--json"],
    )
    assert res_diff.exit_code == 1
    diff_json = json.loads(res_diff.stdout)
    assert diff_json["passed"] is False
    assert diff_json["ok"] is False

    # 6. master-album --compact implies --json and emits compact JSON
    res_ma = runner.invoke(
        app,
        [
            "master-album",
            str(wav_a),
            "-o",
            str(tmp_path / "album_out"),
            "--dry-run",
            "--compact",
        ],
    )
    assert res_ma.exit_code == 0
    ma_data = json.loads(res_ma.stdout.strip())
    assert ma_data["dry_run"] is True
    assert "\n" not in res_ma.stdout.strip()
