"""Wave 7 final slice regression tests (Tasks 1–6).

Covers:
1. Unified pre-flight mix check, broadband/per-band mono-sum level loss, and
   empty-track / orphan-bus hygiene warnings in ``Session.validate()``.
2. Multitrack Dugan-style dialogue automixing (``dialogue_automix``) and
   synchronized multitrack ripple pause tightening (``tighten_multitrack_pauses``).
3. PRO music cue sheet model & ASCAP/BMI RapidCue CSV + JSON export
   (``ProCueSheet``, ``Session.export_pro_cue_sheet``).
4. Persisted region-variant render matrix (``Session.mix_variants``,
   ``Session.render_matrix``, DAWproject sidecar v5 round-trip, ``RenderJob``,
   and ``vibewhl render --variants`` / ``--render-matrix``).
5. Multi-file batch audio processor (``batch_process_audio`` and
   ``vibewhl batch-process`` CLI).
6. Opt-in MP4/MOV video metadata probing, audio extraction, and stream-copy
   muxing (``probe_video_metadata``, ``extract_audio_from_video``,
   ``mux_audio_into_video``, and ``AudioStreamReader`` stream selection).
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl.assembly import (
    MixVariant,
    RenderJob,
    Session,
    Track,
    batch_process_audio,
    expand_batch_inputs,
    export_dawproject,
    format_batch_output_name,
    import_dawproject,
)
from vibewhl.cli import app as cli_app
from vibewhl.core import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AudioStreamReader,
    CueCredit,
    DSPExecutionError,
    ParameterValidationError,
    ProCueEntry,
    ProCueSheet,
    Timeline,
    analyze_audio,
    extract_audio_from_video,
    format_smpte_timecode,
    measure_mono_sum_loss,
    mux_audio_into_video,
    parse_ffprobe_metadata,
    probe_video_metadata,
    tighten_multitrack_pauses,
)
from vibewhl.core.video import build_extract_audio_command, build_mux_video_command
from vibewhl.fx import FXChain, dialogue_automix


def _sine_buffer(
    freq_hz: float = 440.0,
    duration_sec: float = 0.5,
    amp: float = 0.25,
    *,
    invert_right: bool = False,
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    right = -wave if invert_right else wave.copy()
    return AudioBuffer(np.vstack([wave, right]), SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Task 1: Mono-sum level loss, hygiene warnings, and unified preflight check
# ---------------------------------------------------------------------------


def test_mono_sum_loss_detects_phase_cancellation_per_band() -> None:
    """In-phase stereo has ~0 dB mono-sum loss; polarity-inverted stereo loses > 20 dB."""
    in_phase = _sine_buffer(
        freq_hz=200.0, duration_sec=0.5, amp=0.3, invert_right=False
    )
    out_of_phase = _sine_buffer(
        freq_hz=200.0, duration_sec=0.5, amp=0.3, invert_right=True
    )

    loss_in, bands_in = measure_mono_sum_loss(in_phase)
    loss_out, bands_out = measure_mono_sum_loss(out_of_phase)

    assert loss_in < 0.2
    assert loss_out > 20.0
    assert bands_out["bass"] > 15.0
    assert set(bands_in) == {
        "sub",
        "bass",
        "low_mid",
        "mid",
        "upper_mid",
        "air",
    }

    report = analyze_audio(out_of_phase)
    assert report.mono_sum_loss_db > 20.0
    assert report.band_mono_sum_loss_db["bass"] > 15.0
    payload = report.to_dict()
    assert payload["mono_sum_loss_db"] == pytest.approx(report.mono_sum_loss_db)
    assert "bass" in payload["band_mono_sum_loss_db"]


def test_session_validate_flags_empty_track_and_orphan_bus_and_preflight_runs() -> None:
    """Session.validate() warns on empty tracks & orphan buses; preflight_check() aggregates metrics."""
    session = Session(title="preflight_demo", bpm=120.0, bars=2.0)
    session.add_track(
        "lead",
        audio=_sine_buffer(freq_hz=330.0, duration_sec=1.0, amp=0.2),
    )
    session.tracks["unused_empty"] = Track(name="unused_empty")
    session.add_bus("orphan_bus")

    val_report = session.validate()
    codes = {issue.code for issue in val_report.warnings}
    assert "empty_track" in codes
    assert "orphan_bus" in codes

    preflight = session.preflight_check(
        delivery_preset="spotify",
        mono_loss_warn_db=3.0,
        render_if_needed=True,
    )
    assert preflight.validation is not None
    assert preflight.audio_report is not None
    assert preflight.mono_sum_loss_db is not None and preflight.mono_sum_loss_db < 0.5
    categories = {c.category for c in preflight.checks}
    assert {"session_hygiene", "mono_collapse", "delivery_compliance"}.issubset(
        categories
    )
    as_dict = preflight.to_dict()
    assert "ok" in as_dict and "checks" in as_dict


# ---------------------------------------------------------------------------
# Task 2: Dialogue automix & synchronized multitrack ripple pause tightening
# ---------------------------------------------------------------------------


def test_dialogue_automix_balances_speakers_and_attenuates_inactive_mic() -> None:
    """Dugan automixer levels active speakers and ducks the inactive mic cleanly."""
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    half = n // 2

    # Speaker A speaks in first half at loud level; Speaker B speaks in second half quietly.
    sig_a = np.zeros(n, dtype=np.float32)
    sig_b = np.zeros(n, dtype=np.float32)
    sig_a[:half] = 0.4 * np.sin(2.0 * np.pi * 220.0 * t[:half])
    sig_a[half:] = 0.01 * np.sin(2.0 * np.pi * 60.0 * t[half:])  # room noise
    sig_b[half:] = 0.08 * np.sin(2.0 * np.pi * 310.0 * t[half:])
    sig_b[:half] = 0.01 * np.sin(2.0 * np.pi * 60.0 * t[:half:])  # room noise

    tracks = {
        "host": AudioBuffer(np.vstack([sig_a, sig_a]), SAMPLE_RATE),
        "guest": AudioBuffer(np.vstack([sig_b, sig_b]), SAMPLE_RATE),
    }
    res = dialogue_automix(tracks, target_rms_db=-20.0)

    assert set(res.tracks) == {"host", "guest"}
    assert set(res.gain_lanes) == {"host", "guest"}
    assert res.mix.num_samples == n
    # Guest (quieter) should receive positive pre-gain relative to host
    assert res.pre_level_db["guest"] > res.pre_level_db["host"]
    # During first half (host active), guest room noise should be attenuated
    guest_first_half_in = float(np.sqrt(np.mean(sig_b[:half] ** 2)))
    guest_first_half_out = float(
        np.sqrt(np.mean(res.tracks["guest"].data[0, :half] ** 2))
    )
    assert guest_first_half_out < guest_first_half_in * 0.7


def test_tighten_multitrack_pauses_shortens_shared_silence_in_lockstep() -> None:
    """Shared pauses > max_gap_ms are shortened identically across all tracks and clips."""
    sr = SAMPLE_RATE
    # 0.3s speech, 1.0s shared silence, 0.3s speech
    speech = 0.25 * np.sin(
        2.0 * np.pi * 300.0 * np.arange(int(0.3 * sr), dtype=np.float32) / sr
    )
    silence = np.zeros(int(1.0 * sr), dtype=np.float32)
    mono = np.concatenate([speech, silence, speech])
    buf_a = AudioBuffer(np.vstack([mono, mono]), sr)
    buf_b = AudioBuffer(np.vstack([mono * 0.5, mono * 0.5]), sr)

    res = tighten_multitrack_pauses(
        {"host": buf_a, "guest": buf_b},
        threshold_db=-40.0,
        max_gap_ms=200.0,
        crossfade_ms=10.0,
    )
    assert len(res.pauses_tightened) == 1
    assert res.total_removed_sec > 0.65
    assert res.tracks["host"].num_samples == res.tracks["guest"].num_samples
    assert res.tracks["host"].duration_seconds < buf_a.duration_seconds - 0.6

    # Clip-list mode shifts second clip in lockstep
    tl = Timeline(bpm=120.0)  # 2 beats/sec
    clip_buf = AudioBuffer(np.vstack([speech, speech]), sr)
    clip_tracks = {
        "host": [
            AudioClip(source=clip_buf, start_beat=0.0),
            AudioClip(source=clip_buf, start_beat=2.6),  # 1.3s start -> 1.0s gap
        ]
    }
    clip_res = tighten_multitrack_pauses(
        clip_tracks,
        threshold_db=-40.0,
        max_gap_ms=200.0,
        timeline=tl,
    )
    assert clip_res.clips is not None
    shifted_clips = clip_res.clips["host"]
    assert shifted_clips[0].start_beat == pytest.approx(0.0)
    assert shifted_clips[1].start_beat < 2.6


# ---------------------------------------------------------------------------
# Task 3: PRO music cue sheet model & RapidCue CSV/JSON export
# ---------------------------------------------------------------------------


def test_pro_cue_sheet_rapidcue_csv_json_and_validation(tmp_path: Path) -> None:
    """ProCueSheet validates splits/IPI, formats SMPTE, and exports RapidCue CSV + JSON."""
    assert format_smpte_timecode(3661.5, fps=24.0) == "01:01:01:12"

    writer_a = CueCredit(
        name="Alice Composer",
        role="composer",
        pro="ASCAP",
        ipi="00123456789",
        share_pct=50.0,
    )
    writer_b = CueCredit(
        name="Bob Composer",
        role="composer",
        pro="BMI",
        ipi="00987654321",
        share_pct=50.0,
    )
    pub = CueCredit(
        name="Wave Pub LLC",
        role="publisher",
        pro="ASCAP",
        ipi="00555666777",
        share_pct=100.0,
    )

    session = Session(title="Film_Score_Ep01", bpm=120.0, bars=8.0)
    session.playlist.sections.add_section("Main Title", 0.0, 16.0)
    session.playlist.sections.add_section("End Credits", 16.0, 16.0)

    csv_path = tmp_path / "cue_sheet.csv"
    json_path = tmp_path / "cue_sheet.json"
    sheet = session.export_pro_cue_sheet(
        credits=[writer_a, writer_b, pub],
        episode_title="Pilot",
        production_company="Studio X",
        fps=24.0,
        default_usage="BI",
        csv_path=csv_path,
        json_path=json_path,
    )
    assert isinstance(sheet, ProCueSheet)
    assert len(sheet.cues) == 2
    assert csv_path.is_file()
    assert json_path.is_file()

    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert len(rows) == 6  # 2 cues x 3 credits
    assert rows[0]["Production Title"] == "Film_Score_Ep01"
    assert rows[0]["Usage"] == "BI"
    assert rows[0]["Timecode In"] == "00:00:00:00"
    assert rows[0]["Timecode Out"] == "00:00:08:00"

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed_json["production_title"] == "Film_Score_Ep01"
    assert len(parsed_json["cues"]) == 2

    # Invalid writer split (total != 100%) raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        ProCueEntry(
            cue_number=1,
            title="Bad Split",
            usage="BI",
            start_sec=0.0,
            end_sec=10.0,
            credits=(
                CueCredit(name="Solo", role="composer", pro="ASCAP", share_pct=60.0),
            ),
        )

    # Invalid IPI raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        CueCredit(
            name="Bad IPI",
            role="composer",
            pro="ASCAP",
            ipi="ABC123",
            share_pct=100.0,
        )


# ---------------------------------------------------------------------------
# Task 4: Persisted region-variant render matrix + DAWproject + CLI
# ---------------------------------------------------------------------------


def test_persisted_render_matrix_dawproject_roundtrip_and_cli(tmp_path: Path) -> None:
    """mix_variants & render_matrix persist on Session, round-trip DAWproject, and drive render CLI."""
    session = Session(title="matrix_song", bpm=120.0, bars=4.0)
    session.playlist.sections.add_section("Intro", 0.0, 8.0)
    session.playlist.sections.add_section("Chorus", 8.0, 8.0)
    session.add_track("drums", audio=_sine_buffer(110.0, duration_sec=4.0, amp=0.2))
    session.add_track("vox", audio=_sine_buffer(440.0, duration_sec=4.0, amp=0.15))

    session.add_mix_variant(MixVariant(name="Full"))
    session.add_mix_variant(MixVariant(name="Instrumental", exclude_tracks=("vox",)))
    session.set_render_matrix({"Intro": ["Full"], "Chorus": ["Full", "Instrumental"]})

    assert session.validate().ok
    insp = session.inspect()
    assert len(insp["mix_variants"]) == 2
    assert insp["render_matrix"]["Chorus"] == ["Full", "Instrumental"]

    # DAWproject sidecar v5 round-trip
    dp_path = tmp_path / "matrix_song.dawproject"
    export_dawproject(session, dp_path)
    restored, _dp_report = import_dawproject(dp_path)
    assert set(restored.mix_variants) == {"Full", "Instrumental"}
    assert restored.mix_variants["Instrumental"].exclude_tracks == ("vox",)
    assert restored.render_matrix == {
        "Intro": ["Full"],
        "Chorus": ["Full", "Instrumental"],
    }

    # Batch render via Session.render_matrix_batch
    batch_dir = tmp_path / "matrix_out"
    bundles = session.render_matrix_batch(batch_dir, bypass_mastering=True)
    assert set(bundles) == {"Intro:Full", "Chorus:Full", "Chorus:Instrumental"}
    for key in bundles:
        folder = key.replace(":", "__")
        assert (batch_dir / folder / "mix.wav").is_file()

    # RenderJob mapping support for variants & render_matrix
    job = RenderJob.from_mapping(
        {
            "script": str(tmp_path / "song.py"),
            "variants": ["Full", "Instrumental"],
            "render_matrix": True,
        }
    )
    assert job.variants == ("Full", "Instrumental")
    assert job.render_matrix is True

    # CLI `vibewhl render --render-matrix --dry-run`
    script_path = tmp_path / "song.py"
    script_path.write_text(
        """
import numpy as np
from vibewhl.assembly import MixVariant, Session
from vibewhl.core import AudioBuffer, SAMPLE_RATE, Section

buf = AudioBuffer(np.full((2, SAMPLE_RATE), 0.1, dtype=np.float32), SAMPLE_RATE)
session = Session(title="cli_matrix", bpm=120.0, bars=2.0)
session.playlist.sections.add_section("A", 0.0, 4.0)
session.add_track("lead", audio=buf)
session.add_mix_variant(MixVariant(name="Main"))
session.add_mix_variant(MixVariant(name="Alt", exclude_tracks=("lead",)))
session.set_render_matrix({"A": ["Main", "Alt"]})
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "render",
            str(script_path),
            "--out",
            str(tmp_path / "cli_out"),
            "--render-matrix",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload.get("dry_run") is True

    live_cli_out = tmp_path / "cli_live_out"
    res_live = runner.invoke(
        cli_app,
        [
            "render",
            str(script_path),
            "--out",
            str(live_cli_out),
            "--render-matrix",
            "--bypass-mastering",
            "--json",
        ],
    )
    assert res_live.exit_code == 0, res_live.output
    assert (live_cli_out / "A__Main" / "mix.wav").is_file()
    assert (live_cli_out / "A__Alt" / "mix.wav").is_file()


# ---------------------------------------------------------------------------
# Task 5: Multi-file batch audio processor & CLI
# ---------------------------------------------------------------------------


def test_batch_process_audio_and_cli(tmp_path: Path) -> None:
    """batch_process_audio processes directories/globs with wildcard naming, dry-run, and CLI."""
    in_dir = tmp_path / "in_wavs"
    in_dir.mkdir()
    for name, freq in [("kick.wav", 80.0), ("snare.wav", 240.0)]:
        buf = _sine_buffer(freq_hz=freq, duration_sec=0.4, amp=0.2)
        sf.write(in_dir / name, buf.to_frames_channels(), SAMPLE_RATE)

    found = expand_batch_inputs([in_dir])
    assert [p.name for p in found] == ["kick.wav", "snare.wav"]
    assert (
        format_batch_output_name(
            "{index:02d}_{stem}_{sr}.{ext}", stem="kick", ext="flac", index=1, sr=48000
        )
        == "01_kick_48000.flac"
    )

    out_dir = tmp_path / "processed"
    dry_report = batch_process_audio(
        [in_dir],
        out_dir,
        fx=FXChain().highpass(40.0),
        output_format="wav",
        name_template="{index:02d}_{stem}.{ext}",
        dry_run=True,
    )
    assert dry_report.dry_run is True
    assert dry_report.total == 2
    assert dry_report.failed == 0
    assert not any(out_dir.glob("*.wav")) if out_dir.exists() else True

    live_report = batch_process_audio(
        [in_dir],
        out_dir,
        fx=FXChain().highpass(40.0),
        target_lufs=-16.0,
        output_format="flac",
        name_template="{index:02d}_{stem}.{ext}",
    )
    assert live_report.processed == 2
    assert live_report.failed == 0
    assert (out_dir / "01_kick.flac").is_file()
    assert (out_dir / "02_snare.flac").is_file()

    # Overwrite guard without force=True fails fast with ParameterValidationError
    with pytest.raises(ParameterValidationError):
        batch_process_audio(
            [in_dir],
            out_dir,
            output_format="flac",
            name_template="{index:02d}_{stem}.{ext}",
            force=False,
        )

    # CLI `vibewhl batch-process`
    cli_out = tmp_path / "cli_batch"
    runner = CliRunner()
    cli_res = runner.invoke(
        cli_app,
        [
            "batch-process",
            str(in_dir),
            "--out-dir",
            str(cli_out),
            "--format",
            "wav",
            "--name-template",
            "{stem}_proc.{ext}",
            "--json",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    data = json.loads(cli_res.output)
    assert data["processed"] == 2
    assert (cli_out / "kick_proc.wav").is_file()


# ---------------------------------------------------------------------------
# Task 6: Opt-in video audio extract & stream-copy mux
# ---------------------------------------------------------------------------


def test_video_audio_extract_and_mux_opt_in_and_mocked_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Video helpers enforce allow_ffmpeg=False by default and construct valid ffprobe/ffmpeg calls."""
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake-mp4-header")
    out_vid = tmp_path / "muxed.mp4"

    # 1. Opt-in enforcement
    with pytest.raises(DSPExecutionError):
        probe_video_metadata(vid)
    with pytest.raises(DSPExecutionError):
        extract_audio_from_video(vid)
    with pytest.raises(DSPExecutionError):
        mux_audio_into_video(vid, _sine_buffer(), out_vid)

    # 2. Pure metadata parser
    ffprobe_payload: dict[str, Any] = {
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "duration": "12.5",
            "tags": {"timecode": "01:00:00:00"},
        },
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "24000/1001",
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
                "duration": "12.5",
                "tags": {"language": "eng", "title": "Dialogue"},
            },
            {
                "index": 2,
                "codec_type": "audio",
                "codec_name": "pcm_s24le",
                "sample_rate": "48000",
                "channels": 2,
                "duration": "12.5",
                "tags": {"language": "spa", "title": "Spanish"},
            },
        ],
    }
    meta = parse_ffprobe_metadata(vid, ffprobe_payload)
    assert meta.width == 1920 and meta.height == 1080
    assert meta.fps == pytest.approx(23.976, abs=0.01)
    assert meta.timecode == "01:00:00:00"
    assert len(meta.audio_streams) == 2
    assert meta.audio_streams[1].stream_order == 1
    assert meta.audio_streams[1].language == "spa"

    # 3. Command builders
    extract_cmd = build_extract_audio_command(vid, audio_stream_index=1)
    assert "0:a:1" in extract_cmd
    mux_cmd = build_mux_video_command(
        vid,
        tmp_path / "mix.wav",
        out_vid,
        offset_sec=0.5,
        timecode="01:00:00:00",
    )
    assert "-c:v" in mux_cmd and "copy" in mux_cmd
    assert "-itsoffset" in mux_cmd
    assert "-timecode" in mux_cmd

    # 4. Mocked probe + extract + mux
    monkeypatch.setattr(
        "vibewhl.core.video.shutil.which",
        lambda exe: f"/usr/bin/{exe}",
    )

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if cmd[0].endswith("ffprobe"):
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(ffprobe_payload), stderr=""
            )
        # Extract or mux
        if "f32le" in cmd:
            pcm = np.full((480, 2), 0.2, dtype="<f4").tobytes()
            return subprocess.CompletedProcess(cmd, 0, stdout=pcm, stderr=b"")
        out_vid.write_bytes(b"muxed-mp4")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("vibewhl.core.video.subprocess.run", _fake_run)

    probed = probe_video_metadata(vid, allow_ffmpeg=True)
    assert probed.video_codec == "h264"

    buf, extracted_meta = extract_audio_from_video(
        vid, audio_stream_index=1, allow_ffmpeg=True
    )
    assert extracted_meta is not None
    assert buf.num_samples == 480
    assert float(np.mean(buf.data)) == pytest.approx(0.2, abs=1e-5)

    mux_res = mux_audio_into_video(
        vid,
        _sine_buffer(duration_sec=0.1),
        out_vid,
        offset_sec=0.25,
        timecode="01:00:00:00",
        allow_ffmpeg=True,
        force=True,
    )
    assert "-c:v" in mux_res.command and "copy" in mux_res.command
    assert out_vid.is_file()

    # 5. AudioStreamReader validates audio_stream_index & .mov opt-in
    mov = tmp_path / "clip.mov"
    mov.write_bytes(b"fake-mov")
    with pytest.raises(DSPExecutionError):
        AudioStreamReader(mov)
    with pytest.raises(ParameterValidationError):
        AudioStreamReader(mov, allow_ffmpeg=True, audio_stream_index=-1)
