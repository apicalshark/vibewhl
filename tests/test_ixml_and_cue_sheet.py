"""Unit and round-trip tests for WAV iXML RIFF chunks and sidecar CUE sheet export."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from vibewhl.core import (
    AudioBuffer,
    BwfMetadata,
    CueMarker,
    ExportConfig,
    ExportMetadata,
    IxmlMetadata,
    ParameterValidationError,
    TypeValidationError,
    export_buffer,
    format_cue_sheet,
    read_wav_riff_chunks,
    write_cue_sheet,
)
from vibewhl.core._wav_chunks import build_ixml_chunk


def _make_sine(duration_sec: float = 0.25) -> AudioBuffer:
    n = round(48000 * duration_sec)
    t = np.arange(n, dtype=np.float32) / 48000.0
    sig = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    return AudioBuffer.from_array(np.vstack([sig, sig]))


def test_ixml_chunk_odd_length_padding_and_wav_round_trip(tmp_path: Path) -> None:
    ixml = IxmlMetadata(
        project="Feature Film",
        scene="12A",
        take="3",
        tape="ROLL01",
        note="Boom + Lav clean",
        circled=True,
        wild_track=False,
        file_uid="UID-2026-001",
        ubits="12252026",
        timecode_rate="24/1",
        timecode_flag="NDF",
        track_names=("Boom", "Lav 1"),
        speed_note="24fps sync",
        extra=(("LOCATION", "Stage B"),),
    )
    chunk = build_ixml_chunk(ixml)
    assert chunk[:4] == b"iXML"
    payload_len = struct.unpack_from("<I", chunk, 4)[0]
    expected_total = 8 + payload_len + (payload_len % 2)
    assert len(chunk) == expected_total
    assert len(chunk) % 2 == 0

    wav_path = tmp_path / "take03.wav"
    res = export_buffer(
        _make_sine(),
        wav_path,
        metadata=ExportMetadata(
            title="Scene 12A Take 3",
            bwf=BwfMetadata(description="Test BWF", originator="vibewhl"),
            ixml=ixml,
        ),
    )
    assert "ixml" in res.written_tags
    assert "ixml" not in res.dropped_tags

    chunks = read_wav_riff_chunks(wav_path)
    assert "ixml" in chunks
    parsed = chunks["ixml"]
    assert parsed["version"] == "2.1"
    assert parsed["project"] == "Feature Film"
    assert parsed["scene"] == "12A"
    assert parsed["take"] == "3"
    assert parsed["tape"] == "ROLL01"
    assert parsed["note"] == "Boom + Lav clean"
    assert parsed["circled"] is True
    assert parsed["wild_track"] is False
    assert parsed["file_uid"] == "UID-2026-001"
    assert parsed["ubits"] == "12252026"
    assert parsed["timecode_rate"] == "24/1"
    assert parsed["timecode_flag"] == "NDF"
    assert parsed["speed_note"] == "24fps sync"
    assert parsed["track_names"] == ["Boom", "Lav 1"]
    assert parsed["extra"]["LOCATION"] == "Stage B"


def test_ixml_rejected_on_xxe_doctype_and_dropped_on_non_wav(tmp_path: Path) -> None:
    # Non-WAV records "ixml" in dropped_tags
    flac_path = tmp_path / "take03.flac"
    res = export_buffer(
        _make_sine(),
        flac_path,
        metadata=ExportMetadata(ixml=IxmlMetadata(project="Film", scene="1")),
    )
    assert "ixml" in res.dropped_tags
    assert "ixml" not in res.written_tags

    # Malicious DOCTYPE in iXML chunk is rejected by parse_xml_bytes_safe
    wav_path = tmp_path / "malicious.wav"
    export_buffer(_make_sine(), wav_path)
    raw = bytearray(wav_path.read_bytes())
    bad_xml = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY x "y">]><BWFXML/>'
    pad = b"\x00" if len(bad_xml) % 2 else b""
    raw.extend(b"iXML" + struct.pack("<I", len(bad_xml)) + bad_xml + pad)
    struct.pack_into("<I", raw, 4, len(raw) - 8)
    wav_path.write_bytes(bytes(raw))

    with pytest.raises(ParameterValidationError, match="DOCTYPE"):
        read_wav_riff_chunks(wav_path)

    with pytest.raises(TypeValidationError):
        ExportMetadata(ixml="invalid")  # type: ignore[arg-type]


def test_cue_sheet_formatting_sorting_sanitization_and_limits(tmp_path: Path) -> None:
    # Out-of-order markers with quotes/newlines
    markers = [
        CueMarker(position_samples=48000 * 65 + 24000, label='Track "Two"\nLive'),
        CueMarker(position_samples=0, label="Intro\tOpening"),
    ]
    cue_text = format_cue_sheet(
        "album_master.wav",
        markers,
        sample_rate=48000,
        title='Album "One"',
        performer="Artist\nName",
        genre="Electronic",
        date="2026",
        comment="Mastered\r\nby vibewhl",
        isrc="USRC12600001",
    )
    assert "TITLE \"Album 'One'\"" in cue_text
    assert 'PERFORMER "Artist Name"' in cue_text
    assert 'FILE "album_master.wav" WAVE' in cue_text
    assert "TRACK 01 AUDIO" in cue_text
    assert 'TITLE "Intro Opening"' in cue_text
    assert "INDEX 01 00:00:00" in cue_text
    assert "TRACK 02 AUDIO" in cue_text
    assert "TITLE \"Track 'Two' Live\"" in cue_text
    # 65.5 seconds -> 01:05:38 (0.5 * 75 = 37.5 -> 38 frames)
    assert "INDEX 01 01:05:38" in cue_text

    # Safe fallback when zero markers
    empty_cue = format_cue_sheet("single.flac", [], title="Single Track")
    assert "TRACK 01 AUDIO" in empty_cue
    assert 'TITLE "Single Track"' in empty_cue
    assert "INDEX 01 00:00:00" in empty_cue

    # 99-track limit enforced
    too_many = [
        CueMarker(position_samples=i * 48000, label=f"T{i}") for i in range(100)
    ]
    with pytest.raises(ParameterValidationError, match="99"):
        format_cue_sheet("album.wav", too_many)

    # write_cue_sheet helper
    cue_out = write_cue_sheet(tmp_path / "out.cue", "album_master.wav", markers)
    assert cue_out.exists()
    assert "TRACK 02 AUDIO" in cue_out.read_text(encoding="utf-8")


def test_export_buffer_and_export_config_write_cue_sheet(tmp_path: Path) -> None:
    wav_path = tmp_path / "master.wav"
    markers = (
        CueMarker(position_samples=0, label="Part I"),
        CueMarker(position_samples=48000 * 2, label="Part II"),
    )
    export_buffer(
        _make_sine(),
        wav_path,
        config=ExportConfig(
            format="wav",
            write_cue_sheet=True,
            metadata=ExportMetadata(
                title="Suite",
                artist="Composer",
                cue_markers=markers,
            ),
        ),
    )
    cue_path = wav_path.with_suffix(".cue")
    assert cue_path.exists()
    text = cue_path.read_text(encoding="utf-8")
    assert 'FILE "master.wav" WAVE' in text
    assert 'TITLE "Part I"' in text
    assert 'TITLE "Part II"' in text
    assert "INDEX 01 00:02:00" in text
