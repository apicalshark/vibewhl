"""Tests for dedicated CLI interchange, conversion, mastering, transcription, and score init commands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from vibewhl.cli import app
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.midi_io import export_midi
from vibewhl.core.timeline import NoteEvent

runner = CliRunner()


def _write_test_wav(path: Path, freq: float = 440.0, duration_sec: float = 0.5) -> None:
    n = int(SAMPLE_RATE * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    AudioBuffer(np.stack([sig, sig])).save_wav(path)


def test_cli_convert_audio_and_symbolic_and_overwrite_guard(tmp_path: Path) -> None:
    src_wav = tmp_path / "in.wav"
    _write_test_wav(src_wav)
    out_flac = tmp_path / "out.flac"

    # Dry-run JSON
    res_dry = runner.invoke(
        app,
        ["convert", str(src_wav), str(out_flac), "--dry-run", "--json", "--compact"],
    )
    assert res_dry.exit_code == 0, res_dry.output
    data_dry = json.loads(res_dry.output)
    assert data_dry["dry_run"] is True
    assert data_dry["kind"] == "audio"
    assert not out_flac.exists()

    # Real audio conversion WAV -> FLAC
    res = runner.invoke(app, ["convert", str(src_wav), str(out_flac), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["format"] == "flac"
    assert out_flac.exists()

    # Overwrite refused without --force
    res_dup = runner.invoke(app, ["convert", str(src_wav), str(out_flac)])
    assert res_dup.exit_code != 0

    # Overwrite succeeds with --force
    res_force = runner.invoke(
        app, ["convert", str(src_wav), str(out_flac), "--force", "--json"]
    )
    assert res_force.exit_code == 0, res_force.output

    # Symbolic conversion ABC -> MusicXML -> MIDI
    abc_path = tmp_path / "melody.abc"
    abc_path.write_text(
        "X:1\nT:CLI Tune\nM:4/4\nL:1/4\nQ:1/4=120\nK:C\nC D E F|\n",
        encoding="utf-8",
    )
    mxml_path = tmp_path / "melody.musicxml"
    res_sym = runner.invoke(app, ["convert", str(abc_path), str(mxml_path), "--json"])
    assert res_sym.exit_code == 0, res_sym.output
    assert mxml_path.exists()

    mid_path = tmp_path / "melody.mid"
    res_mid = runner.invoke(app, ["convert", str(mxml_path), str(mid_path), "--json"])
    assert res_mid.exit_code == 0, res_mid.output
    assert mid_path.exists()


def test_cli_master_and_transcribe(tmp_path: Path) -> None:
    src_wav = tmp_path / "mix.wav"
    _write_test_wav(src_wav, freq=440.0, duration_sec=0.6)
    mastered_wav = tmp_path / "mastered.wav"

    res_dry = runner.invoke(
        app,
        [
            "master",
            str(src_wav),
            str(mastered_wav),
            "--preset",
            "spotify",
            "--dry-run",
            "--json",
        ],
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert json.loads(res_dry.output)["dry_run"] is True
    assert not mastered_wav.exists()

    res_master = runner.invoke(
        app,
        ["master", str(src_wav), str(mastered_wav), "--preset", "spotify", "--json"],
    )
    assert res_master.exit_code == 0, res_master.output
    mdata = json.loads(res_master.output)
    assert mdata["preset"] == "spotify"
    assert mastered_wav.exists()

    # Transcribe to MIDI and JSON
    mid_out = tmp_path / "transcribed.mid"
    res_tr_dry = runner.invoke(
        app,
        [
            "transcribe",
            str(src_wav),
            str(mid_out),
            "--mode",
            "melody",
            "--bpm",
            "120",
            "--dry-run",
            "--json",
        ],
    )
    assert res_tr_dry.exit_code == 0, res_tr_dry.output
    assert not mid_out.exists()

    res_tr = runner.invoke(
        app,
        [
            "transcribe",
            str(src_wav),
            str(mid_out),
            "--mode",
            "melody",
            "--bpm",
            "120",
            "--json",
        ],
    )
    assert res_tr.exit_code == 0, res_tr.output
    assert mid_out.exists()


def test_cli_import_export_midi_score_rpp_and_init_from(tmp_path: Path) -> None:
    # 1. import-midi & export-score
    mid_in = tmp_path / "demo.mid"
    export_midi(
        {
            "Piano": [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=96)
            ]
        },
        mid_in,
        bpm=120.0,
    )
    res_im = runner.invoke(app, ["import-midi", str(mid_in), "--json"])
    assert res_im.exit_code == 0, res_im.output
    assert json.loads(res_im.output)["total_notes"] == 1

    abc_out = tmp_path / "from_midi.abc"
    res_es = runner.invoke(app, ["export-score", str(mid_in), str(abc_out), "--json"])
    assert res_es.exit_code == 0, res_es.output
    assert abc_out.exists()

    # 2. import-score & export-midi
    res_is = runner.invoke(app, ["import-score", str(abc_out), "--json"])
    assert res_is.exit_code == 0, res_is.output
    assert json.loads(res_is.output)["bpm"] == 120.0

    mid_out = tmp_path / "from_score.mid"
    res_em = runner.invoke(app, ["export-midi", str(abc_out), str(mid_out), "--json"])
    assert res_em.exit_code == 0, res_em.output
    assert mid_out.exists()

    # 3. init --from score (.abc)
    score_proj = tmp_path / "score_proj"
    res_init_score = runner.invoke(
        app, ["init", str(score_proj), "--from", str(abc_out), "--json"]
    )
    assert res_init_score.exit_code == 0, res_init_score.output
    assert json.loads(res_init_score.output)["source_kind"] == "score"
    assert (score_proj / "song.py").exists()

    # 4. export-rpp, import-rpp, and init --from .rpp
    session_script = tmp_path / "mini_session.py"
    session_script.write_text(
        """from vibewhl.assembly import Session
from vibewhl.core import NoteEvent, Pattern, PatternClip
from vibewhl.instruments import Synth

def build_session():
    s = Session(bpm=120.0, bars=2.0)
    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)], length_beats=4.0)
    s.add_track("Lead", instrument=Synth("epiano"), clips=[PatternClip(pattern=pat, start_beat=0.0, length_beats=4.0)])
    return s
""",
        encoding="utf-8",
    )
    rpp_path = tmp_path / "mini.rpp"
    res_erpp = runner.invoke(
        app, ["export-rpp", str(session_script), str(rpp_path), "--json"]
    )
    assert res_erpp.exit_code == 0, res_erpp.output
    assert rpp_path.exists()

    res_irpp = runner.invoke(app, ["import-rpp", str(rpp_path), "--json"])
    assert res_irpp.exit_code == 0, res_irpp.output
    assert "Lead" in json.loads(res_irpp.output)["tracks"]

    rpp_proj = tmp_path / "rpp_proj"
    res_init_rpp = runner.invoke(
        app, ["init", str(rpp_proj), "--from", str(rpp_path), "--json"]
    )
    assert res_init_rpp.exit_code == 0, res_init_rpp.output
    assert json.loads(res_init_rpp.output)["source_kind"] == "rpp"
    assert (rpp_proj / "song.py").exists()


def test_cli_export_midi_score_transcribe_fidelity_and_ext_validation(
    tmp_path: Path,
) -> None:
    """Item 8: CLI export-midi/export-score Session delegation, audio drop report, transcribe BPM, and ext validation."""
    import numpy as np
    import pytest
    import soundfile as sf

    from vibewhl.core.midi_io import import_midi
    from vibewhl.core.score_io import import_score

    # 1. Session with muted track, tempo change, CC, marker, and audio track
    rich_script = tmp_path / "rich_session.py"
    rich_script.write_text(
        """import numpy as np
from vibewhl.assembly import Session
from vibewhl.core import AudioBuffer, NoteEvent, Pattern, PatternClip, Marker
from vibewhl.core.midi_io import CCEvent
from vibewhl.instruments import Synth

def build_session():
    s = Session(bpm=120.0, bars=2.0, title="RichSession")
    s.tempo_points = [(0.0, 120.0), (4.0, 132.0)]
    s.playlist.markers.add(0.0, "Intro")
    s.playlist.markers.add(4.0, "Drop")
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        cc_events=[CCEvent(controller=74, value=90, beat=0.5)],
        length_beats=4.0,
    )
    s.add_track("Lead", instrument=Synth("epiano"), clips=[PatternClip(pattern=pat, start_beat=0.0, length_beats=4.0, transpose=2)])
    s.add_track("MutedTrack", instrument=Synth("epiano"), clips=[PatternClip(pattern=pat, start_beat=0.0, length_beats=4.0)], mute=True)
    s.add_track("AudioBed", AudioBuffer(np.zeros((2, 4800), dtype=np.float32)))
    return s
""",
        encoding="utf-8",
    )

    mid_out = tmp_path / "rich.mid"
    res_mid = runner.invoke(
        app, ["export-midi", str(rich_script), str(mid_out), "--json"]
    )
    assert res_mid.exit_code == 0, res_mid.output
    mid_payload = json.loads(res_mid.output)
    assert mid_payload["report"]["is_lossless"] is False
    assert any(d["category"] == "audio" for d in mid_payload["report"]["dropped"])
    loaded_mid = import_midi(mid_out)
    assert "Lead" in loaded_mid.tracks
    assert "MutedTrack" not in loaded_mid.tracks
    assert loaded_mid.tracks["Lead"][0].pitch == 62  # transpose=+2 preserved
    assert len(loaded_mid.tempo_points) >= 2
    assert len(loaded_mid.markers) >= 2

    score_out = tmp_path / "rich.musicxml"
    res_score = runner.invoke(
        app, ["export-score", str(rich_script), str(score_out), "--json"]
    )
    assert res_score.exit_code == 0, res_score.output
    score_payload = json.loads(res_score.output)
    assert score_payload["report"]["is_lossless"] is False
    loaded_score, _ = import_score(score_out)
    assert "Lead" in loaded_score.parts
    assert "MutedTrack" not in loaded_score.parts

    # 2. Reject invalid .txt extension on export-midi and transcribe without writing file
    bad_mid = tmp_path / "bad.txt"
    res_bad_mid = runner.invoke(app, ["export-midi", str(rich_script), str(bad_mid)])
    assert res_bad_mid.exit_code != 0
    assert not bad_mid.exists()

    # 3. Synthesize 150 BPM rhythmic click/tone audio and transcribe without --bpm
    sr = 48000
    dur = 4.0
    n = int(sr * dur)
    audio = np.zeros((2, n), dtype=np.float32)
    beat_sec = 60.0 / 150.0  # 0.4s per beat
    t_note = np.arange(int(0.15 * sr), dtype=np.float32) / sr
    env = np.exp(-12.0 * t_note)
    burst = (0.6 * np.sin(2.0 * np.pi * 440.0 * t_note) * env).astype(np.float32)
    for b in range(int(dur / beat_sec)):
        start = int(b * beat_sec * sr)
        end = min(n, start + len(burst))
        audio[:, start:end] += burst[: end - start]
    wav_150 = tmp_path / "pulse_150.wav"
    sf.write(str(wav_150), audio.T, sr, subtype="FLOAT")

    bad_tr = tmp_path / "tr_bad.txt"
    res_bad_tr = runner.invoke(app, ["transcribe", str(wav_150), str(bad_tr)])
    assert res_bad_tr.exit_code != 0
    assert not bad_tr.exists()

    tr_mid = tmp_path / "pulse_150.mid"
    res_tr = runner.invoke(app, ["transcribe", str(wav_150), str(tr_mid), "--json"])
    assert res_tr.exit_code == 0, res_tr.output
    tr_payload = json.loads(res_tr.output)
    assert tr_mid.exists()
    tr_loaded = import_midi(tr_mid)
    assert tr_loaded.bpm == pytest.approx(tr_payload["bpm"], abs=0.5)
    assert (
        abs(tr_payload["bpm"] - 150.0) <= 15.0 or abs(tr_payload["bpm"] - 75.0) <= 10.0
    )
