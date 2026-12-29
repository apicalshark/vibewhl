"""Tests for Wave 3 of the consolidated 62-task plan (Tasks 1-7)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.cli import app
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlError,
)


def _sine_buffer(
    freq_hz: float = 440.0, duration_s: float = 0.25, sr: int = 48000
) -> AudioBuffer:
    n = max(1, round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    wave = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    stereo = np.stack([wave, wave], axis=0)
    return AudioBuffer(data=stereo, sample_rate=sr)


def _write_wav(path: Path, duration_s: float = 0.2, sr: int = 48000) -> Path:
    from vibewhl.core.export import ExportConfig, export_buffer

    export_buffer(
        _sine_buffer(duration_s=duration_s, sr=sr),
        path,
        config=ExportConfig(format="wav"),
    )
    return path


# ---------------------------------------------------------------------------
# Task 1: Core subsystems structured VibewhlError & validation
# ---------------------------------------------------------------------------


class TestTask1CoreStructuredValidation:
    def test_articulation_rule_validation(self) -> None:
        from vibewhl.core.articulation import ArticulationRule

        with pytest.raises(ParameterValidationError):
            ArticulationRule(name="pizz", program=128)
        with pytest.raises(TypeValidationError):
            ArticulationRule(name="pizz", program=True)  # type: ignore[arg-type]
        with pytest.raises(ParameterValidationError):
            ArticulationRule(name="pizz", velocity_scale=float("nan"))
        with pytest.raises(TypeValidationError):
            ArticulationRule(name="pizz", keyswitch=True)  # type: ignore[arg-type]

    def test_dither_validation(self) -> None:
        from vibewhl.core.dither import apply_dither, normalize_dither_mode

        with pytest.raises(TypeValidationError):
            normalize_dither_mode(123)  # type: ignore[arg-type]
        with pytest.raises(ParameterValidationError):
            normalize_dither_mode("not_a_mode")
        buf = _sine_buffer()
        with pytest.raises(TypeValidationError):
            apply_dither(buf.data, bit_depth=True)  # type: ignore[arg-type]
        with pytest.raises(ParameterValidationError):
            apply_dither(buf.data, bit_depth=0)

    def test_dsp_validation(self) -> None:
        from vibewhl.core.dsp import (
            time_stretch,
            validate_oversample,
        )

        with pytest.raises(ParameterValidationError):
            validate_oversample(3)
        buf = _sine_buffer()
        with pytest.raises(ParameterValidationError):
            time_stretch(buf, rate=0.0)
        with pytest.raises(ParameterValidationError):
            time_stretch(buf, rate=True)  # type: ignore[arg-type]
        with pytest.raises(ParameterValidationError):
            time_stretch(buf, rate=float("nan"))

    def test_timeline_validation(self) -> None:
        from vibewhl.core.timeline import Timeline

        tl = Timeline(bpm=120.0)
        with pytest.raises(ParameterValidationError):
            tl.bars_to_beats(float("nan"))
        with pytest.raises(ParameterValidationError):
            tl.bars_to_beats(True)  # type: ignore[arg-type]

    def test_presets_validation(self) -> None:
        from vibewhl.core.presets import (
            MacroBindingSpec,
            MidiFXStageSpec,
            RackLayerSpec,
            preset_from_instrument,
        )

        with pytest.raises((VibewhlError, ValueError)):
            MidiFXStageSpec(type="")
        with pytest.raises((VibewhlError, ValueError)):
            MacroBindingSpec(target="", param="cutoff", min_value=0.0, max_value=1.0)
        with pytest.raises((VibewhlError, ValueError)):
            RackLayerSpec(name="layer", instrument="dummy", key_fade=float("nan"))
        with pytest.raises(TypeValidationError):
            preset_from_instrument(object())  # type: ignore[arg-type]

    def test_warp_validation(self) -> None:
        from vibewhl.core.timeline import Timeline
        from vibewhl.core.warp import (
            WarpMarker,
            build_tempo_sync_markers,
            validate_warp_mode,
        )

        with pytest.raises(ParameterValidationError):
            WarpMarker(source_sec=float("nan"), dest_beat=0.0)
        with pytest.raises(ParameterValidationError):
            validate_warp_mode("invalid_warp_mode")
        tl = Timeline(bpm=120.0)
        with pytest.raises(ParameterValidationError):
            build_tempo_sync_markers(
                trimmed_seconds=2.0,
                source_bpm=120.0,
                start_beat=0.0,
                timeline=tl,
                step_beats=0.0,
            )
        with pytest.raises(ParameterValidationError):
            build_tempo_sync_markers(
                trimmed_seconds=2.0,
                source_bpm=120.0,
                start_beat=0.0,
                timeline=tl,
                step_beats=float("nan"),
            )

    def test_transcription_validation(self) -> None:
        from vibewhl.core.transcription import audio_to_midi

        with pytest.raises(ParameterValidationError):
            audio_to_midi(_sine_buffer(), mode="bogus")  # type: ignore[arg-type]
        with pytest.raises(ParameterValidationError):
            audio_to_midi(_sine_buffer(), quantize_beats=0.0)
        with pytest.raises(ParameterValidationError):
            audio_to_midi(_sine_buffer(), quantize_beats=float("nan"))


# ---------------------------------------------------------------------------
# Task 2: Video I/O dry-run, flag injection guard & ffprobe safety
# ---------------------------------------------------------------------------


class TestTask2VideoIO:
    def test_dry_run_works_without_allow_ffmpeg(self, tmp_path: Path) -> None:
        from vibewhl.core.video import extract_audio_from_video, mux_audio_into_video

        vid = tmp_path / "clip.mp4"
        aud = tmp_path / "mix.wav"
        out_vid = tmp_path / "out.mp4"
        vid.write_bytes(b"fake")
        aud.write_bytes(b"fake")

        mux_res = mux_audio_into_video(vid, aud, out_vid, dry_run=True)
        assert mux_res.dry_run is True
        assert mux_res.command
        assert not out_vid.exists()

        ext_buf, ext_meta = extract_audio_from_video(
            vid, probe_metadata=False, dry_run=True
        )
        assert isinstance(ext_buf, AudioBuffer)
        assert ext_meta is None

    def test_flag_injection_and_param_guards(self, tmp_path: Path) -> None:
        from vibewhl.core.video import (
            build_extract_audio_command,
            build_mux_video_command,
        )

        vid = tmp_path / "clip.mp4"
        aud = tmp_path / "mix.wav"
        out = tmp_path / "out.mp4"

        with pytest.raises(ParameterValidationError):
            build_mux_video_command(vid, aud, out, audio_codec="-filter_complex")
        with pytest.raises(ParameterValidationError):
            build_mux_video_command(vid, aud, out, audio_bitrate="-192k")
        with pytest.raises(ParameterValidationError):
            build_mux_video_command(vid, aud, out, timecode="-00:00:01:00")
        with pytest.raises((TypeValidationError, ParameterValidationError)):
            build_extract_audio_command(vid, sample_rate=True)  # type: ignore[arg-type]
        with pytest.raises(ParameterValidationError):
            build_extract_audio_command(vid, channels=-1)

    def test_parse_ffprobe_malformed_and_nan_duration(self, tmp_path: Path) -> None:
        from vibewhl.core.video import parse_ffprobe_metadata

        vid = tmp_path / "clip.mp4"
        with pytest.raises(VibewhlError):
            parse_ffprobe_metadata(vid, ["not", "a", "dict"])  # type: ignore[arg-type]

        meta = parse_ffprobe_metadata(
            vid,
            {
                "format": {
                    "filename": "clip.mp4",
                    "duration": "NaN",
                    "tags": {"timecode": "01:00:00:00"},
                },
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 1920,
                        "height": 1080,
                        "r_frame_rate": "24000/1001",
                        "duration": "inf",
                    }
                ],
            },
        )
        assert meta.duration_sec is None
        parsed = json.loads(meta.to_json())
        assert parsed["duration_sec"] is None


# ---------------------------------------------------------------------------
# Task 3: Preflight check playlist clips & structured validation
# ---------------------------------------------------------------------------


class TestTask3PreflightCheck:
    def test_preflight_validates_inputs_consistently_both_paths(self) -> None:
        from vibewhl.assembly.session import Session

        session = Session(bpm=120.0)
        buf = _sine_buffer()

        # Invalid stem_buffers type
        with pytest.raises(TypeValidationError):
            session.preflight_check(stem_buffers="not_a_dict")  # type: ignore[arg-type]
        with pytest.raises(TypeValidationError):
            session.preflight_check(audio=buf, stem_buffers={"drums": "not_a_buffer"})  # type: ignore[arg-type]

        # Invalid genre
        with pytest.raises(VibewhlError):
            session.preflight_check(genre="nonexistent_genre_xyz")
        with pytest.raises(VibewhlError):
            session.preflight_check(audio=buf, genre="nonexistent_genre_xyz")

        # Invalid delivery preset
        with pytest.raises(VibewhlError):
            session.preflight_check(delivery_preset="nonexistent_preset_xyz")
        with pytest.raises(VibewhlError):
            session.preflight_check(audio=buf, delivery_preset="nonexistent_preset_xyz")

    def test_preflight_hygiene_inspects_playlist_clips(self) -> None:
        from vibewhl.assembly.session import Session
        from vibewhl.core.pattern import NoteEvent, Pattern
        from vibewhl.core.playlist import PatternClip, Playlist
        from vibewhl.instruments import SubtractiveSynth

        session = Session(bpm=120.0)
        session.add_track("lead", SubtractiveSynth())
        session.add_track("empty_trk", SubtractiveSynth())
        pat = Pattern(
            notes=[
                NoteEvent(pitch="C4", start_beat=0.0, duration_beats=1.0, velocity=100)
            ],
            length_beats=4.0,
        )
        pl = Playlist()
        pl.add_clip("lead", PatternClip(pattern=pat, start_beat=0.0))
        session.playlist = pl

        report = session.preflight_check(audio=_sine_buffer())
        assert len(session.tracks["lead"].clips) == 0
        # "lead" has a clip on the playlist so it must NOT be flagged as having no clips,
        # while "empty_trk" has neither track nor playlist clips and IS flagged.
        empty_locs = {
            item.location
            for item in report.validation.warnings
            if item.code == "empty_track"
        }
        assert "track:lead" not in empty_locs
        assert "track:empty_trk" in empty_locs


# ---------------------------------------------------------------------------
# Task 4: Wave 6-7 DSP, sampler, gain-match & WAV chunk validation
# ---------------------------------------------------------------------------


class TestTask4Wave67Validation:
    def test_pattern_transform_rejects_bad_return_type(self) -> None:
        from vibewhl.core.pattern import NoteEvent, Pattern

        pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
        with pytest.raises(TypeValidationError):
            pat.transform(lambda _n: "not_a_note_event")  # type: ignore[arg-type,return-value]

    def test_multizone_sampler_validation(self) -> None:
        from vibewhl.instruments.sampler import MultiZoneSampler

        buf = _sine_buffer()
        with pytest.raises(ParameterValidationError):
            MultiZoneSampler.from_recording(buf, min_note_sec=-0.1)
        with pytest.raises(ParameterValidationError):
            MultiZoneSampler.from_recording(buf, min_gap_ms=float("nan"))
        with pytest.raises(TypeValidationError):
            MultiZoneSampler.from_recording(buf, trim_silence="yes")  # type: ignore[arg-type]
        with pytest.raises(TypeValidationError):
            MultiZoneSampler.auto_map("not_a_list")  # type: ignore[arg-type]
        with pytest.raises(TypeValidationError):
            MultiZoneSampler.auto_map([123])  # type: ignore[list-item]
        with pytest.raises(TypeValidationError):
            MultiZoneSampler.auto_map([buf], lokey=True)  # type: ignore[arg-type]

    def test_gain_match_validation(self) -> None:
        from vibewhl.fx._gain_match import apply_gain_match
        from vibewhl.fx.chain import FXChain
        from vibewhl.fx.control_room import apply_control_room_dsp
        from vibewhl.fx.master import MasterPipeline

        buf = _sine_buffer()
        with pytest.raises(TypeValidationError):
            apply_gain_match("not_buf", buf)  # type: ignore[arg-type]
        with pytest.raises(ParameterValidationError):
            apply_gain_match(buf, buf, silence_floor_db=float("nan"))
        with pytest.raises(ParameterValidationError):
            apply_gain_match(buf, buf, max_boost_db=-1.0)
        with pytest.raises(TypeValidationError):
            FXChain().process(buf, gain_match="yes")  # type: ignore[arg-type]
        with pytest.raises(TypeValidationError):
            MasterPipeline(gain_match="yes")  # type: ignore[arg-type]
        with pytest.raises(TypeValidationError):
            MasterPipeline().process(buf, gain_match=1)  # type: ignore[arg-type]
        with pytest.raises(TypeValidationError):
            apply_control_room_dsp(buf, gain_match="yes")  # type: ignore[arg-type]

    def test_wav_chunks_validation(self, tmp_path: Path) -> None:
        from vibewhl.core._wav_chunks import (
            AcidMetadata,
            SamplerLoop,
            append_wav_riff_chunks,
            read_wav_riff_chunks,
        )

        with pytest.raises(ParameterValidationError):
            AcidMetadata(tempo=float("nan"))
        with pytest.raises(ParameterValidationError):
            SamplerLoop(start_sample=0, end_sample=100, loop_type=99)

        missing = tmp_path / "does_not_exist.wav"
        with pytest.raises(AssetNotFoundError):
            read_wav_riff_chunks(missing)
        with pytest.raises(AssetNotFoundError):
            append_wav_riff_chunks(missing, acid=AcidMetadata(tempo=120.0))


# ---------------------------------------------------------------------------
# Task 5: PRO cue sheet overwrite guards, dry-run & deserialization
# ---------------------------------------------------------------------------


class TestTask5ProCueSheet:
    def test_overwrite_guard_dry_run_and_roundtrip(self, tmp_path: Path) -> None:
        from vibewhl.core.pro_cue_sheet import CueCredit, ProCueEntry, ProCueSheet

        sheet = ProCueSheet(
            production_title="Demo Film",
            cues=(
                ProCueEntry(
                    cue_number=1,
                    title="Opening",
                    usage="BI",
                    start_sec=0.0,
                    end_sec=15.0,
                    credits=(
                        CueCredit(
                            name="Jane Doe",
                            role="composer",
                            pro="ASCAP",
                            share_pct=100.0,
                        ),
                    ),
                ),
            ),
        )

        json_path = tmp_path / "cues.json"
        csv_path = tmp_path / "cues.csv"

        # Dry-run does not write files
        json_text = sheet.to_json(json_path, dry_run=True)
        assert not json_path.exists()
        assert "Demo Film" in json_text

        csv_text = sheet.to_rapidcue_csv(csv_path, dry_run=True)
        assert not csv_path.exists()
        assert "Opening" in csv_text

        # Write files
        sheet.to_json(json_path)
        sheet.to_rapidcue_csv(csv_path)
        assert json_path.exists()
        assert csv_path.exists()

        # Overwrite guard raises FileExistsError by default
        with pytest.raises(FileExistsError):
            sheet.to_json(json_path)
        with pytest.raises(FileExistsError):
            sheet.to_rapidcue_csv(csv_path)

        # overwrite=True succeeds
        sheet.to_json(json_path, overwrite=True)
        sheet.to_rapidcue_csv(csv_path, overwrite=True)

        # Round-trip via from_dict and from_json
        loaded_from_dict = ProCueSheet.from_dict(sheet.to_dict())
        assert loaded_from_dict == sheet
        loaded_from_json = ProCueSheet.from_json(json_path)
        assert loaded_from_json == sheet
        loaded_from_str = ProCueSheet.from_json(json_text)
        assert loaded_from_str == sheet

    def test_pro_cue_sheet_rejects_bool_and_duplicate_cue_numbers(self) -> None:
        from vibewhl.core.pro_cue_sheet import CueCredit, ProCueEntry, ProCueSheet

        credit = (
            CueCredit(name="Jane Doe", role="composer", pro="ASCAP", share_pct=100.0),
        )
        with pytest.raises((TypeValidationError, ParameterValidationError)):
            ProCueEntry(
                cue_number=True,  # type: ignore[arg-type]
                title="Bad",
                usage="BI",
                start_sec=0.0,
                end_sec=5.0,
                credits=credit,
            )

        cue_a = ProCueEntry(
            cue_number=1,
            title="A",
            usage="BI",
            start_sec=0.0,
            end_sec=5.0,
            credits=credit,
        )
        cue_b = ProCueEntry(
            cue_number=1,
            title="B",
            usage="BI",
            start_sec=5.0,
            end_sec=10.0,
            credits=credit,
        )
        with pytest.raises(ParameterValidationError):
            ProCueSheet(production_title="Dupes", cues=(cue_a, cue_b))


# ---------------------------------------------------------------------------
# Task 6: Four CLI commands dry-run validation checks
# ---------------------------------------------------------------------------


class TestTask6CliDryRunValidation:
    def test_convert_dry_run_validates_options_and_headers(
        self, tmp_path: Path
    ) -> None:
        runner = CliRunner()
        valid_wav = _write_wav(tmp_path / "good.wav")
        corrupt_wav = tmp_path / "corrupt.wav"
        corrupt_wav.write_bytes(b"not a wav file")
        out_wav = tmp_path / "out.wav"

        # Invalid bit depth fails in dry-run
        res = runner.invoke(
            app,
            ["convert", str(valid_wav), str(out_wav), "--bit-depth", "13", "--dry-run"],
        )
        assert res.exit_code != 0

        # Corrupt audio header fails in dry-run
        res = runner.invoke(
            app, ["convert", str(corrupt_wav), str(out_wav), "--dry-run"]
        )
        assert res.exit_code != 0

        # Valid dry-run succeeds without writing output
        res = runner.invoke(
            app, ["convert", str(valid_wav), str(out_wav), "--dry-run", "--json"]
        )
        assert res.exit_code == 0
        assert not out_wav.exists()

    def test_master_dry_run_validates_look_and_audio_headers(
        self, tmp_path: Path
    ) -> None:
        runner = CliRunner()
        valid_wav = _write_wav(tmp_path / "good.wav")
        corrupt_wav = tmp_path / "corrupt.wav"
        corrupt_wav.write_bytes(b"not a wav")
        out_wav = tmp_path / "mastered.wav"

        # Unknown --look fails in dry-run
        res = runner.invoke(
            app,
            [
                "master",
                str(valid_wav),
                str(out_wav),
                "--look",
                "nonexistent_look",
                "--dry-run",
            ],
        )
        assert res.exit_code != 0

        # Corrupt source fails in dry-run
        res = runner.invoke(
            app, ["master", str(corrupt_wav), str(out_wav), "--dry-run"]
        )
        assert res.exit_code != 0

        # Corrupt reference fails in dry-run
        res = runner.invoke(
            app,
            [
                "master",
                str(valid_wav),
                str(out_wav),
                "--reference",
                str(corrupt_wav),
                "--dry-run",
            ],
        )
        assert res.exit_code != 0

    def test_restore_dry_run_validates_options_regions_and_header(
        self, tmp_path: Path
    ) -> None:
        runner = CliRunner()
        valid_wav = _write_wav(tmp_path / "good.wav")
        corrupt_wav = tmp_path / "corrupt.wav"
        corrupt_wav.write_bytes(b"not a wav")
        out_wav = tmp_path / "restored.wav"

        for bad_args in (
            [str(corrupt_wav), str(out_wav), "--dry-run"],
            [str(valid_wav), str(out_wav), "--repair-mode", "bogus", "--dry-run"],
            [str(valid_wav), str(out_wav), "--phase-mode", "bogus", "--dry-run"],
            [str(valid_wav), str(out_wav), "--region", "bad_region", "--dry-run"],
            [str(valid_wav), str(out_wav), "--reduction-db", "-5", "--dry-run"],
            [str(valid_wav), str(out_wav), "--hum-hz", "0", "--dry-run"],
        ):
            res = runner.invoke(app, ["restore", *bad_args])
            assert res.exit_code != 0, f"Expected failure for restore {bad_args}"

    def test_import_rpp_dry_run_guards_scaffold_collision(self, tmp_path: Path) -> None:
        runner = CliRunner()
        rpp = tmp_path / "proj.rpp"
        rpp.write_text("<REAPER_PROJECT 0.1\n  TEMPO 120 4 4\n>\n", encoding="utf-8")
        scaffold_dir = tmp_path / "scaffold"
        scaffold_dir.mkdir()
        (scaffold_dir / "song.py").write_text("# existing\n", encoding="utf-8")

        # Without --force, dry-run must fail on existing scaffold target
        res = runner.invoke(
            app, ["import-rpp", str(rpp), "--scaffold", str(scaffold_dir), "--dry-run"]
        )
        assert res.exit_code != 0

        # With --force, dry-run succeeds without overwriting
        res = runner.invoke(
            app,
            [
                "import-rpp",
                str(rpp),
                "--scaffold",
                str(scaffold_dir),
                "--dry-run",
                "--force",
            ],
        )
        assert res.exit_code == 0
        assert (scaffold_dir / "song.py").read_text(encoding="utf-8") == "# existing\n"


# ---------------------------------------------------------------------------
# Task 7: Deduplicate Typer option annotations in cli_interchange.py
# ---------------------------------------------------------------------------


class TestTask7CliOptionDeduplication:
    def test_shared_dry_run_option_exported_and_flags_preserved(self) -> None:
        from vibewhl.cli_common import DryRunOption

        assert DryRunOption is not None
        runner = CliRunner()
        ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
        no_color_env = {"NO_COLOR": "1", "FORCE_COLOR": "0", "TERM": "dumb"}
        for cmd in (
            "convert",
            "master",
            "restore",
            "import-rpp",
            "master-album",
            "diff",
            "trim",
            "split",
            "concat",
            "normalize",
            "export-otio",
            "import-otio",
            "plot",
            "ir-capture",
            "batch-process",
        ):
            res = runner.invoke(app, [cmd, "--help"], env=no_color_env)
            clean_output = ansi_re.sub("", res.output)
            assert res.exit_code == 0, f"{cmd} --help failed: {clean_output}"
            assert "--dry-run" in clean_output
            assert "--force" in clean_output
            assert "--json" in clean_output
            assert "--compact" in clean_output
