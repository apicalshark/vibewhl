"""Comprehensive tests for unified multi-format export, resampling, TPDF dither, and metadata."""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

import numpy as np
import pedalboard.io as pb_io
import pytest
import soundfile as sf

from vibewhl import SAMPLE_RATE, AudioBuffer, Session
from vibewhl.core.export import (
    ExportConfig,
    ExportFormat,
    ExportMetadata,
    read_audio_metadata,
)


def _sine_buffer(
    seconds: float = 0.5,
    freq_hz: float = 440.0,
    amp: float = 0.25,
) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = amp * np.sin(2.0 * np.pi * freq_hz * t)
    right = amp * np.sin(2.0 * np.pi * (freq_hz * 1.25) * t)
    return AudioBuffer(np.vstack([left, right]).astype(np.float32))


# ---------------------------------------------------------------------------
# 1. Zero-ffmpeg native export for WAV, FLAC, MP3, OGG, AIFF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ext", "expected_sf_format"),
    [
        (".wav", "WAV"),
        (".flac", "FLAC"),
        (".mp3", "MP3"),
        (".ogg", "OGG"),
        (".aiff", "AIFF"),
        (".aif", "AIFF"),
    ],
)
def test_export_native_formats_without_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
    expected_sf_format: str,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    buf = _sine_buffer(0.4)
    out = tmp_path / f"tone{ext}"
    written = buf.export(out)

    assert written == out
    assert out.exists() and out.stat().st_size > 0
    assert buf.sample_rate == SAMPLE_RATE

    with sf.SoundFile(str(out), "r") as f:
        assert f.format == expected_sf_format
        assert f.samplerate == SAMPLE_RATE
        assert f.channels == 2
        assert f.frames > 0

    with pb_io.AudioFile(str(out), "r") as f:
        assert int(f.samplerate) == SAMPLE_RATE
        assert f.num_channels == 2
        audio = f.read(f.frames)
        assert audio.shape[0] == 2
        assert np.max(np.abs(audio)) > 0.1


def test_export_explicit_format_override_on_nonstandard_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    buf = _sine_buffer(0.25)

    for fmt, expected_sf in [
        (ExportFormat.WAV, "WAV"),
        (ExportFormat.FLAC, "FLAC"),
        (ExportFormat.MP3, "MP3"),
        (ExportFormat.OGG, "OGG"),
        (ExportFormat.AIFF, "AIFF"),
    ]:
        out = tmp_path / f"blob_{fmt.value}.audio"
        buf.export(out, format=fmt)
        assert out.exists()
        with sf.SoundFile(str(out), "r") as f:
            assert f.format == expected_sf
            assert f.samplerate == SAMPLE_RATE
            assert f.channels == 2


# ---------------------------------------------------------------------------
# 2. Sample-rate resampling with soxr (AudioBuffer stays 48 kHz in memory)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_sr", [44100, 48000, 88200, 96000])
def test_export_resampling_preserves_duration_and_canonical_buffer(
    tmp_path: Path,
    target_sr: int,
) -> None:
    buf = _sine_buffer(0.5, freq_hz=440.0)
    out = tmp_path / f"resamp_{target_sr}.wav"
    buf.export(out, sample_rate=target_sr)

    # Canonical buffer remains untouched at 48 kHz
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.num_samples == round(0.5 * SAMPLE_RATE)

    with sf.SoundFile(str(out), "r") as f:
        assert f.samplerate == target_sr
        assert abs(f.frames / f.samplerate - 0.5) < 0.005


def test_export_mp3_and_ogg_44100(tmp_path: Path) -> None:
    buf = _sine_buffer(0.4)
    mp3_path = tmp_path / "cd.mp3"
    ogg_path = tmp_path / "cd.ogg"
    buf.export(mp3_path, sample_rate=44100, quality="320k")
    buf.export(ogg_path, sample_rate=44100, quality="192k")

    with sf.SoundFile(str(mp3_path), "r") as f:
        assert f.samplerate == 44100
    with sf.SoundFile(str(ogg_path), "r") as f:
        assert f.samplerate == 44100


# ---------------------------------------------------------------------------
# 3. Bit depth, sample format, and lossy quality/bitrate controls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt", "bit_depth", "expected_subtype"),
    [
        ("wav", 16, "PCM_16"),
        ("wav", 24, "PCM_24"),
        ("wav", 32, "FLOAT"),
        ("wav", "float32", "FLOAT"),
        ("flac", 16, "PCM_16"),
        ("flac", 24, "PCM_24"),
        ("aiff", 16, "PCM_16"),
        ("aiff", 24, "PCM_24"),
        ("aiff", "FLOAT", "FLOAT"),
    ],
)
def test_export_lossless_bit_depths(
    tmp_path: Path,
    fmt: str,
    bit_depth: int | str,
    expected_subtype: str,
) -> None:
    buf = _sine_buffer(0.2)
    out = tmp_path / f"bd_{fmt}_{bit_depth}.{fmt}"
    buf.export(out, bit_depth=bit_depth, dither=False)
    with sf.SoundFile(str(out), "r") as f:
        assert f.subtype == expected_subtype


def test_export_lossy_quality_controls(tmp_path: Path) -> None:
    buf = _sine_buffer(1.0)
    mp3_low = tmp_path / "low.mp3"
    mp3_high = tmp_path / "high.mp3"
    mp3_v0 = tmp_path / "v0.mp3"
    buf.export(mp3_low, quality=128)
    buf.export(mp3_high, quality="320k")
    buf.export(mp3_v0, quality="V0")
    assert mp3_high.stat().st_size > mp3_low.stat().st_size
    assert mp3_v0.stat().st_size > 0

    ogg_low = tmp_path / "low.ogg"
    ogg_high = tmp_path / "high.ogg"
    buf.export(ogg_low, quality="worst")
    buf.export(ogg_high, quality="best")
    assert ogg_high.stat().st_size > ogg_low.stat().st_size


# ---------------------------------------------------------------------------
# 4. TPDF dithering for 16-bit integer PCM
# ---------------------------------------------------------------------------


def test_tpdf_dither_on_16bit_pcm_and_toggle(tmp_path: Path) -> None:
    # Digital silence highlights the exact TPDF dither noise floor vs deterministic zeros
    silence = AudioBuffer.silence(SAMPLE_RATE // 2)
    no_dither_path = tmp_path / "nodither.wav"
    dither_a_path = tmp_path / "dither_a.wav"
    dither_b_path = tmp_path / "dither_b.wav"

    silence.export(no_dither_path, bit_depth=16, dither=False)
    silence.export(dither_a_path, bit_depth=16, dither=True, dither_seed=42)
    silence.export(dither_b_path, bit_depth=16, dither=True, dither_seed=42)

    data_none, _ = sf.read(str(no_dither_path), dtype="float32")
    data_a, _ = sf.read(str(dither_a_path), dtype="float32")
    data_b, _ = sf.read(str(dither_b_path), dtype="float32")

    # Without dither: exact digital zeros
    assert np.all(data_none == 0.0)
    # With dither + same seed: reproducible non-zero TPDF noise within +/- 1 LSB
    assert np.array_equal(data_a, data_b)
    lsb = 1.0 / 32768.0
    assert np.max(np.abs(data_a)) > 0.0
    assert np.max(np.abs(data_a)) <= 1.5 * lsb
    rms = float(np.sqrt(np.mean(data_a.astype(np.float64) ** 2)))
    rms_dbfs = 20.0 * np.log10(rms)
    # Theoretical 16-bit TPDF dither RMS is ~ -93.3 dBFS (with quantization rounding ~ -93..-90 dBFS)
    assert -98.0 <= rms_dbfs <= -87.0


# ---------------------------------------------------------------------------
# 5. Container metadata tagging (WAV, FLAC, OGG, MP3, AIFF)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", [".wav", ".flac", ".ogg", ".mp3"])
def test_export_metadata_roundtrip_title_and_bpm(tmp_path: Path, ext: str) -> None:
    buf = _sine_buffer(0.3)
    meta = ExportMetadata(
        title="Midnight Groove",
        artist="vibewhl artist",
        album="Studio Masters",
        comment="Mastered at -14 LUFS",
        bpm=124.5,
    )
    out = tmp_path / f"tagged{ext}"
    buf.export(out, metadata=meta)

    # Verify via soundfile native metadata reader
    with sf.SoundFile(str(out), "r") as f:
        sf_meta = f.copy_metadata()
        assert sf_meta.get("title") == "Midnight Groove"
        assert sf_meta.get("artist") == "vibewhl artist"
        assert sf_meta.get("album") == "Studio Masters"
        assert sf_meta.get("comment") == "Mastered at -14 LUFS"

    # Verify full container tags including BPM
    tags = read_audio_metadata(out)
    assert tags.get("title") == "Midnight Groove"
    assert tags.get("artist") == "vibewhl artist"
    assert tags.get("album") == "Studio Masters"
    assert tags.get("comment") == "Mastered at -14 LUFS"
    assert tags.get("bpm") == "124.5"


def test_export_aiff_ignores_unsupported_metadata_gracefully(tmp_path: Path) -> None:
    buf = _sine_buffer(0.25)
    meta = ExportMetadata(
        title="AIFF Track",
        artist="AIFF Artist",
        album="Unsupported Album Field",
        comment="AIFF Comment",
        bpm=120.0,
    )
    out = tmp_path / "tagged.aiff"
    buf.export(out, metadata=meta)
    assert out.exists()
    with sf.SoundFile(str(out), "r") as f:
        sf_meta = f.copy_metadata()
        assert sf_meta.get("title") == "AIFF Track"
        assert sf_meta.get("artist") == "AIFF Artist"
        assert sf_meta.get("comment") == "AIFF Comment"


@pytest.mark.parametrize("bit_depth", [16, 24, 32])
def test_export_aiff_id3_metadata_and_export_result_roundtrip(
    tmp_path: Path,
    bit_depth: int,
) -> None:
    from vibewhl.core.export import ExportResult, export_buffer

    buf = _sine_buffer(0.25)
    meta = ExportMetadata(
        title="Mastered AIFF",
        artist="vibewhl studio",
        album="Complete Metadata Album",
        comment="AIFF ID3 chunk test",
        bpm=128.5,
    )
    out = tmp_path / f"master_{bit_depth}.aiff"
    result = export_buffer(buf, out, bit_depth=bit_depth, dither=False, metadata=meta)

    assert isinstance(result, ExportResult)
    assert isinstance(result, os.PathLike)
    assert result.path == out
    assert result.format == ExportFormat.AIFF
    assert os.fspath(result) == os.fspath(out)
    assert Path(result) == out
    assert result == out
    with open(result, "rb") as fh:
        assert fh.read(4) == b"FORM"

    assert set(result.written_tags) == {"title", "artist", "album", "comment", "bpm"}
    assert result.dropped_tags == ()
    assert result.warnings == ()

    tags = read_audio_metadata(result)
    assert tags.get("title") == "Mastered AIFF"
    assert tags.get("artist") == "vibewhl studio"
    assert tags.get("album") == "Complete Metadata Album"
    assert tags.get("comment") == "AIFF ID3 chunk test"
    assert tags.get("bpm") == "128.5"

    # File remains readable by soundfile with intact audio frames
    with sf.SoundFile(str(result), "r") as f:
        assert f.format == "AIFF"
        assert f.samplerate == SAMPLE_RATE
        assert f.channels == 2
        assert f.frames > 0


def test_export_result_reports_dropped_tags_and_warnings_when_container_rejects_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vibewhl.core.export as export_mod

    # Simulate container metadata rejection without ID3 chunk rescue
    monkeypatch.setattr(
        export_mod, "_append_aiff_id3_chunk", lambda _path, _tags: set()
    )
    monkeypatch.setattr(
        export_mod,
        "_write_container_tags",
        lambda _path, _fmt, _tags, **_kw: set(),
    )

    buf = _sine_buffer(0.2)
    meta = ExportMetadata(
        title="AIFF Title",
        artist="AIFF Artist",
        album="Rejected Album",
        comment="AIFF Comment",
        bpm=124.0,
    )
    out = tmp_path / "rejected_tags.aiff"
    result = buf.export(out, metadata=meta)

    assert isinstance(result, export_mod.ExportResult)
    assert os.fspath(result) == os.fspath(out)
    assert {"title", "artist", "comment"}.issubset(set(result.written_tags))
    assert "album" in result.dropped_tags
    assert "bpm" in result.dropped_tags
    assert any("album" in w for w in result.warnings)
    assert any("bpm" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# 6. Fail-fast validation before writing partial files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "kwargs"),
    [
        ("out.xyz", {}),
        ("out.wav", {"format": "wma"}),
        ("out.wav", {"sample_rate": 100}),
        ("out.mp3", {"sample_rate": 96000}),
        ("out.flac", {"bit_depth": 32}),
        ("out.flac", {"bit_depth": "FLOAT"}),
        ("out.wav", {"bit_depth": 12}),
        ("out.mp3", {"bit_depth": 16}),
        ("out.ogg", {"bit_depth": 24}),
        ("out.wav", {"quality": "320k"}),
        ("out.flac", {"bitrate": 320}),
        ("out.mp3", {"quality": 999}),
        ("out.ogg", {"quality": "V0"}),
        ("out.mp3", {"quality": 192, "bitrate": 320}),
        ("out.wav", {"metadata": {"unknown_tag": "x"}}),
        ("out.wav", {"metadata": {"bpm": -120}}),
    ],
)
def test_export_invalid_combinations_fail_fast_without_partial_files(
    tmp_path: Path,
    filename: str,
    kwargs: dict,
) -> None:
    buf = _sine_buffer(0.1)
    out = tmp_path / "nested" / filename
    with pytest.raises(ValueError):
        buf.export(out, **kwargs)
    assert not out.exists()
    assert not out.parent.exists()


def test_export_m4a_missing_ffmpeg_raises_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    buf = _sine_buffer(0.1)
    out = tmp_path / "out.m4a"
    with pytest.raises(RuntimeError, match="ffmpeg"):
        buf.export(out, quality="192k")
    assert not out.exists()


# ---------------------------------------------------------------------------
# 7. Session.render() multi-format export, auto metadata, stems, and atomic rollback
# ---------------------------------------------------------------------------


def test_session_render_multi_format_release_mastering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    sess = Session(bpm=128.0, bars=1.0, title="Neon Horizon")
    sess.add_track("lead", _sine_buffer(2.0, freq_hz=440.0))

    bundle = sess.render(
        tmp_path / "release",
        target_lufs=-14.0,
        exports=[
            ExportConfig(
                format=ExportFormat.WAV,
                sample_rate=44100,
                bit_depth=16,
                dither=True,
                dither_seed=7,
            ),
            ExportConfig(
                format=ExportFormat.FLAC,
                sample_rate=48000,
                bit_depth=24,
                include_stems=True,
            ),
            ExportConfig(
                format=ExportFormat.MP3,
                quality="320k",
            ),
            ExportConfig(
                format=ExportFormat.OGG,
                quality="192k",
            ),
        ],
    )

    assert set(bundle.exports.keys()) == {"wav", "flac", "mp3", "ogg"}
    assert bundle.mix_path == bundle.exports["wav"]
    assert bundle.mix_m4a_path is None

    # Verify WAV CD master (44.1 kHz, 16-bit)
    with sf.SoundFile(str(bundle.exports["wav"]), "r") as f:
        assert f.samplerate == 44100
        assert f.subtype == "PCM_16"

    # Verify FLAC archival master (48 kHz, 24-bit)
    with sf.SoundFile(str(bundle.exports["flac"]), "r") as f:
        assert f.samplerate == 48000
        assert f.subtype == "PCM_24"

    # Verify MP3 and OGG previews exist and have auto-populated Session.title and Session.bpm
    for key in ("wav", "flac", "mp3", "ogg"):
        p = bundle.exports[key]
        assert p.exists() and p.stat().st_size > 0
        # Restrictive mode 0o600 preserved on newly published mix exports
        assert (stat.S_IMODE(p.stat().st_mode) & 0o077) == 0
        tags = read_audio_metadata(p)
        assert tags.get("title") == "Neon Horizon"
        assert tags.get("bpm") == "128"

    # Verify stem exported in FLAC because include_stems=True on FLAC config
    assert "lead" in bundle.stem_exports
    assert "flac" in bundle.stem_exports["lead"]
    assert bundle.stem_exports["lead"]["flac"].exists()


def test_session_render_metadata_override_and_disable(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0, title="Default Title")
    sess.add_track("tone", _sine_buffer(2.0))

    # Override title/artist while keeping Session.bpm
    b_override = sess.render(
        tmp_path / "override",
        target_lufs=-14.0,
        exports=[ExportConfig(format=ExportFormat.FLAC)],
        metadata={"title": "Custom Title", "artist": "Custom Artist"},
    )
    tags = read_audio_metadata(b_override.exports["flac"])
    assert tags.get("title") == "Custom Title"
    assert tags.get("artist") == "Custom Artist"
    assert tags.get("bpm") == "120"

    # Disable automatic session metadata
    b_none = sess.render(
        tmp_path / "nometa",
        target_lufs=-14.0,
        exports=[ExportConfig(format=ExportFormat.FLAC)],
        include_metadata=False,
    )
    tags_none = read_audio_metadata(b_none.exports["flac"])
    assert "title" not in tags_none
    assert "bpm" not in tags_none


def test_session_render_dual_wav_disambiguation_and_validation(tmp_path: Path) -> None:
    sess = Session(bpm=124.0, bars=1.0, title="Dual WAV")
    sess.add_track("tone", _sine_buffer(2.0))

    bundle = sess.render(
        tmp_path / "dual",
        target_lufs=-14.0,
        exports=[
            ExportConfig(format=ExportFormat.WAV, sample_rate=44100, bit_depth=16),
            ExportConfig(format=ExportFormat.WAV, sample_rate=48000, bit_depth=24),
        ],
    )
    assert len(bundle.exports) == 2
    for path in bundle.exports.values():
        assert path.exists()

    # Duplicate explicit filenames fail fast before creating output dir
    bad_dir = tmp_path / "dup_bad"
    with pytest.raises(ValueError, match="Duplicate"):
        sess.render(
            bad_dir,
            exports=[
                ExportConfig(format=ExportFormat.WAV, filename="master.wav"),
                ExportConfig(format=ExportFormat.WAV, filename="master.wav"),
            ],
        )
    assert not bad_dir.exists()

    # Empty exports list fails fast
    empty_dir = tmp_path / "empty_bad"
    with pytest.raises(ValueError, match="at least one"):
        sess.render(empty_dir, exports=[])
    assert not empty_dir.exists()


def test_session_render_atomic_rollback_on_publish_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "atomic"
    sess = Session(bpm=120.0, bars=1.0, title="V1")
    sess.add_track("tone", _sine_buffer(2.0))

    # First render succeeds
    b1 = sess.render(
        out_dir,
        target_lufs=-14.0,
        exports=[
            ExportConfig(format=ExportFormat.WAV),
            ExportConfig(format=ExportFormat.FLAC),
        ],
    )
    orig_wav = b1.exports["wav"].read_bytes()
    orig_flac = b1.exports["flac"].read_bytes()

    # Simulate failure mid-publish on the FLAC replace (not during backup restore)
    real_replace = os.replace
    failed_once = False

    def flaky_replace(src: str | os.PathLike, dst: str | os.PathLike) -> None:
        nonlocal failed_once
        if (
            not failed_once
            and Path(dst).name == "mix.flac"
            and Path(src).name == "mix.flac"
        ):
            failed_once = True
            raise OSError("simulated disk failure during publish")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    sess.title = "V2"
    with pytest.raises(OSError, match="simulated disk failure"):
        sess.render(
            out_dir,
            target_lufs=-14.0,
            exports=[
                ExportConfig(format=ExportFormat.WAV),
                ExportConfig(format=ExportFormat.FLAC),
            ],
        )

    # Original V1 files must be completely intact after rollback
    assert b1.exports["wav"].read_bytes() == orig_wav
    assert b1.exports["flac"].read_bytes() == orig_flac
    assert read_audio_metadata(b1.exports["wav"]).get("title") == "V1"
