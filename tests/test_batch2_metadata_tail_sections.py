"""Tests for Batch 2: Task #46 (mutagen tags + WAV RIFF chunks) and Task #42 (tail wrap + batch sections)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly import Session
from vibewhl.core import (
    SAMPLE_RATE,
    AudioBuffer,
    BwfMetadata,
    CueMarker,
    ExportFormat,
    ExportMetadata,
    SamplerLoop,
    export_buffer,
    read_audio_metadata,
    read_wav_riff_chunks,
)
from vibewhl.fx import FXChain


def _make_tiny_png() -> bytes:
    """Create a minimal valid 1x1 RGB PNG image in memory."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw = zlib.compress(b"\x00\xff\x00\x00")
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", raw)
        + _chunk(b"IEND", b"")
    )


def _tone_buffer(
    seconds: float = 0.25, freq: float = 440.0, amp: float = 0.2
) -> AudioBuffer:
    n = max(1, round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([sig, sig], axis=0), sample_rate=SAMPLE_RATE)


class TestTask46MetadataAndWavChunks:
    """Task #46: mutagen container tags, cover art, WAV RIFF chunks, and Session auto-metadata."""

    def test_wav_tags_cover_art_and_riff_chunks_roundtrip(self, tmp_path: Path) -> None:
        buf = _tone_buffer(0.2)
        png = _make_tiny_png()
        meta = ExportMetadata(
            title="Night Drive",
            artist="Vibe Artist",
            album="Neon Tape",
            album_artist="Vibe Collective",
            composer="A. Composer",
            songwriter="B. Writer",
            producer="C. Producer",
            arranger="D. Arranger",
            original_artist="Orig Artist",
            website="https://example.com/track",
            genre="Synthwave",
            year=2026,
            key="A minor",
            isrc="USVHL2600001",
            copyright="2026 Vibe",
            track_number=2,
            track_total=10,
            disc_number=1,
            disc_total=2,
            bpm=128.0,
            cover_art=png,
            bwf=BwfMetadata(
                description="Master mix",
                originator="vibewhl",
                originator_reference="REF001",
                origination_date="2026-12-24",
                origination_time="12:00:00",
                time_reference=48000,
                coding_history="A=PCM,F=48000,W=24,M=stereo",
            ),
            cue_markers=(
                CueMarker(position_samples=0, label="Intro"),
                CueMarker(position_samples=4800, label="Drop"),
            ),
            sampler_loop=SamplerLoop(
                start_sample=100,
                end_sample=4000,
                midi_unity_note=60,
                loop_type=0,
            ),
        )
        out_wav = tmp_path / "tagged.wav"
        res = export_buffer(buf, out_wav, format=ExportFormat.WAV, metadata=meta)
        assert res.path == out_wav
        assert "title" in res.written_tags
        assert "key" in res.written_tags
        assert "isrc" in res.written_tags
        assert "cover_art" in res.written_tags
        assert "bwf" in res.written_tags
        assert "cue_markers" in res.written_tags
        assert "sampler_loop" in res.written_tags
        assert not res.dropped_tags

        read_back = read_audio_metadata(out_wav)
        assert read_back["title"] == "Night Drive"
        assert read_back["artist"] == "Vibe Artist"
        assert read_back["genre"] == "Synthwave"
        assert read_back["key"] == "A minor"
        assert read_back["isrc"] == "USVHL2600001"
        assert read_back["songwriter"] == "B. Writer"
        assert read_back["producer"] == "C. Producer"
        assert read_back["arranger"] == "D. Arranger"
        assert read_back["original_artist"] == "Orig Artist"
        assert read_back["website"] == "https://example.com/track"
        assert read_back["cover_art"] == "present"

        chunks = read_wav_riff_chunks(out_wav)
        assert chunks["bext"]["description"] == "Master mix"
        assert chunks["bext"]["time_reference"] == 48000
        assert len(chunks["cue_markers"]) == 2
        assert chunks["cue_markers"][0]["label"] == "Intro"
        assert chunks["cue_markers"][1]["label"] == "Drop"
        assert chunks["cue_markers"][1]["position_samples"] == 4800
        assert chunks["smpl"]["loops"][0]["start_sample"] == 100
        assert chunks["smpl"]["loops"][0]["end_sample"] == 4000

    @pytest.mark.parametrize(
        "fmt,ext",
        [
            (ExportFormat.FLAC, ".flac"),
            (ExportFormat.OGG, ".ogg"),
            (ExportFormat.MP3, ".mp3"),
            (ExportFormat.AIFF, ".aiff"),
        ],
    )
    def test_multi_format_tags_and_cover_art(
        self, tmp_path: Path, fmt: ExportFormat, ext: str
    ) -> None:
        buf = _tone_buffer(0.15)
        png = _make_tiny_png()
        meta = ExportMetadata(
            title="Multi Format",
            artist="Tester",
            genre="Electronic",
            key="C minor",
            isrc="USVHL2600002",
            cover_art=png,
            bwf=BwfMetadata(description="WAV only"),
        )
        out_path = tmp_path / f"out{ext}"
        res = export_buffer(buf, out_path, format=fmt, metadata=meta)
        assert "title" in res.written_tags
        assert "key" in res.written_tags
        assert "cover_art" in res.written_tags
        # BWF is WAV-only so it should be reported in dropped_tags for non-WAV formats
        assert "bwf" in res.dropped_tags

        tags = read_audio_metadata(out_path)
        assert tags["title"] == "Multi Format"
        assert tags["key"] == "C minor"
        assert tags["cover_art"] == "present"

    def test_session_render_auto_populates_key_and_section_cues(
        self, tmp_path: Path
    ) -> None:
        sess = Session(bpm=120.0, bars=2)
        sess.playlist.add_key_marker(0.0, "F#", "minor")
        sess.playlist.add_section("intro", start_beat=0.0, length_beats=4.0)
        sess.playlist.add_section("drop", start_beat=4.0, length_beats=4.0)
        sess.add_track("tone", _tone_buffer(4.0, amp=0.25))

        bundle = sess.render(tmp_path / "out", bypass_mastering=True)
        tags = read_audio_metadata(bundle.mix_path)
        assert tags.get("key") == "F# minor"
        chunks = read_wav_riff_chunks(bundle.mix_path)
        labels = [c["label"] for c in chunks["cue_markers"]]
        assert labels == ["intro", "drop"]


class TestTask42TailWrapAndBatchSections:
    """Task #42: tail_mode ('cut', 'leave', 'wrap') and batch sections rendering."""

    def test_tail_mode_validation_conflicts(self) -> None:
        sess = Session(bpm=120.0, bars=1)
        sess.add_track("t", _tone_buffer(2.0))

        rep_bad = sess.validate(tail_mode="invalid")  # type: ignore[arg-type]
        assert not rep_bad.ok
        assert any(i.code == "invalid_tail_mode" for i in rep_bad.errors)

        rep_conflict = sess.validate(preserve_tail=True, tail_mode="cut")
        assert not rep_conflict.ok
        assert any(i.code == "conflicting_tail_mode" for i in rep_conflict.errors)

        rep_no_sec = sess.validate(sections=True)
        assert not rep_no_sec.ok
        assert any(i.code == "no_sections_defined" for i in rep_no_sec.errors)

    def test_tail_mode_wrap_folds_tail_pre_master_and_keeps_exact_grid_length(
        self, tmp_path: Path
    ) -> None:
        # 1 bar at 120 BPM = 2.0 seconds = 96000 samples.
        # Put a short impulse near the end of the bar with a delay that rings past 2.0s.
        sess = Session(bpm=120.0, bars=1)
        n = sess.total_samples
        data = np.zeros((2, n), dtype=np.float32)
        # Put an impulse burst at 1.75s (84000..86400) so a 0.5s delay lands at 2.25s
        # which wraps to 0.25s (12000..14400) in tail_mode="wrap"!
        start_imp = int(1.75 * SAMPLE_RATE)
        end_imp = start_imp + 2400
        t = np.arange(end_imp - start_imp, dtype=np.float32) / float(SAMPLE_RATE)
        burst = (0.4 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
        data[:, start_imp:end_imp] = burst
        sess.add_track(
            "hit",
            AudioBuffer(data, sample_rate=SAMPLE_RATE),
            fx=FXChain().delay(delay_seconds=0.5, feedback=0.2, mix=0.6),
        )

        cut_bundle = sess.render(
            tmp_path / "cut",
            tail_mode="cut",
            bypass_mastering=True,
        )
        leave_bundle = sess.render(
            tmp_path / "leave",
            tail_mode="leave",
            tail_sec=1.0,
            bypass_mastering=True,
        )
        wrap_bundle = sess.render(
            tmp_path / "wrap",
            tail_mode="wrap",
            tail_sec=1.0,
            target_lufs=-14.0,
            ceiling_dbtp=-1.0,
        )

        # Cut and wrap both preserve exact grid length; leave extends beyond grid
        assert cut_bundle.mix.num_samples == n
        assert leave_bundle.mix.num_samples == n + SAMPLE_RATE
        assert wrap_bundle.mix.num_samples == n
        assert wrap_bundle.stems["hit"].num_samples == n

        # In cut mode, [0.25s..0.30s] is silent; in wrap mode, the wrapped delay appears there!
        check_start = int(0.25 * SAMPLE_RATE)
        check_end = check_start + 2400
        cut_rms = float(
            np.sqrt(np.mean(cut_bundle.mix.data[:, check_start:check_end] ** 2))
        )
        wrap_rms = float(
            np.sqrt(np.mean(wrap_bundle.mix.data[:, check_start:check_end] ** 2))
        )
        assert cut_rms < 1e-5
        assert wrap_rms > 0.01

        # Master ceiling respected after folding
        peak_lin = float(np.max(np.abs(wrap_bundle.mix.data)))
        peak_db = 20.0 * np.log10(max(peak_lin, 1e-12))
        assert peak_db <= -0.95

    def test_batch_sections_rendering_with_preroll_and_reports(
        self, tmp_path: Path
    ) -> None:
        sess = Session(bpm=120.0, bars=4)
        sess.playlist.add_section("intro", start_beat=0.0, length_beats=8.0)
        sess.playlist.add_section("chorus", start_beat=8.0, length_beats=8.0)
        sess.add_bus("music")
        sess.add_track("pad", _tone_buffer(8.0, freq=220.0, amp=0.25), bus="music")

        bundle = sess.render(
            tmp_path / "out",
            sections=True,
            section_preroll_beats=2.0,
            save_bus_stems=True,
            write_report=True,
            bypass_mastering=True,
        )
        assert set(bundle.sections.keys()) == {"intro", "chorus"}
        for sec_bundle in bundle.sections.values():
            assert sec_bundle.mix_path.exists()
            assert sec_bundle.mix_path.parent.parent == (tmp_path / "out" / "sections")
            assert (
                sec_bundle.report_path is not None and sec_bundle.report_path.exists()
            )
            assert (
                sec_bundle.bus_stems_dir is not None
                and sec_bundle.bus_stems_dir.exists()
            )
            # Each section is 8 beats = 4.0 seconds at 120 BPM (preroll trimmed!)
            assert sec_bundle.mix.num_samples == int(4.0 * SAMPLE_RATE)
            assert "pad" in sec_bundle.stems
