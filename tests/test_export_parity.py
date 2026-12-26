"""Regression tests for WAV fidelity and M4A control parity across export paths."""

from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vibewhl import SAMPLE_RATE, AudioBuffer, Session, measure_true_peak_dbtp
from vibewhl.core.buffer import compute_m4a_peak_trim_db
from vibewhl.core.export import (
    ExportConfig,
    ExportFormat,
    export_buffer,
    read_audio_metadata,
)


def _sine_buffer(
    seconds: float = 0.5,
    freq_hz: float = 440.0,
    amplitude: float = 0.25,
    phase_rad: float = 0.0,
) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave = (amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)).astype(
        np.float32
    )
    return AudioBuffer(np.vstack([wave, wave]))


def _install_mock_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[list[str], bytes]]:
    captured: list[tuple[list[str], bytes]] = []

    def _fake_run(
        cmd: list[str],
        *,
        input: bytes = b"",
        capture_output: bool = True,
        check: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        captured.append((list(cmd), input))
        Path(cmd[-1].removeprefix("file:")).write_bytes(b"mock-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(subprocess, "run", _fake_run)
    return captured


# ---------------------------------------------------------------------------
# 1. Clip guard parity across single-export, metadata-only, and explicit exports
# ---------------------------------------------------------------------------


def test_session_render_hot_clip_guard_raise_across_all_modes(tmp_path: Path) -> None:
    amp = float(10.0 ** (3.52 / 20.0))
    hot = _sine_buffer(seconds=2.0, freq_hz=440.0, amplitude=amp)
    sess = Session(bpm=120.0, bars=1.0, title="hot_clip_parity")
    sess.add_track("hot", hot)

    # Single-export mode
    out_single = tmp_path / "single"
    with pytest.raises(ValueError, match=r"\+3\.52 dBFS.*clipped samples"):
        sess.render(out_single, bypass_mastering=True, clip_guard="raise")
    assert not (out_single / "mix.wav").exists()

    # Metadata-only mode (routes through export_buffer)
    out_meta = tmp_path / "meta"
    with pytest.raises(ValueError, match=r"\+3\.52 dBFS.*clipped samples"):
        sess.render(
            out_meta,
            bypass_mastering=True,
            clip_guard="raise",
            metadata={"title": "Hot Test"},
        )
    assert not (out_meta / "mix.wav").exists()

    # Explicit exports mode
    out_exports = tmp_path / "exports"
    with pytest.raises(ValueError, match=r"\+3\.52 dBFS.*clipped samples"):
        sess.render(
            out_exports,
            bypass_mastering=True,
            clip_guard="raise",
            exports=[ExportConfig(format=ExportFormat.WAV)],
        )
    assert not (out_exports / "mix.wav").exists()


def test_session_render_clip_guard_raise_preserves_existing_outputs_atomically(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "atomic_clip"
    clean_sess = Session(bpm=120.0, bars=1.0, title="clean")
    clean_sess.add_track("tone", _sine_buffer(seconds=2.0, amplitude=0.25))
    first = clean_sess.render(
        out_dir,
        bypass_mastering=True,
        metadata={"title": "V1"},
    )
    orig_mix = first.mix_path.read_bytes()

    amp = float(10.0 ** (3.52 / 20.0))
    hot_sess = Session(bpm=120.0, bars=1.0, title="hot")
    hot_sess.add_track("tone", _sine_buffer(seconds=2.0, amplitude=amp))
    with pytest.raises(ValueError, match=r"\+3\.52 dBFS.*clipped samples"):
        hot_sess.render(
            out_dir,
            bypass_mastering=True,
            clip_guard="raise",
            metadata={"title": "V2"},
        )
    assert first.mix_path.read_bytes() == orig_mix


# ---------------------------------------------------------------------------
# 2. WAV subtype propagation with metadata and extended subtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mix_kwargs", "expected_mix_subtype"),
    [
        ({"mix_subtype": "PCM_16"}, "PCM_16"),
        ({"wav_subtype": "PCM_16"}, "PCM_16"),
        ({"mix_subtype": "PCM_32"}, "PCM_32"),
        ({"mix_subtype": "DOUBLE"}, "DOUBLE"),
    ],
)
def test_session_render_metadata_preserves_mix_and_stem_subtypes(
    tmp_path: Path,
    mix_kwargs: dict[str, str],
    expected_mix_subtype: str,
) -> None:
    amp = float(10.0 ** (2.92 / 20.0))
    sess = Session(bpm=120.0, bars=1.0, title="subtypes")
    sess.add_bus("music")
    sess.add_track("hot_lead", _sine_buffer(seconds=2.0, amplitude=amp), bus="music")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = sess.render(
            tmp_path / f"out_{expected_mix_subtype}",
            target_lufs=-14.0,
            save_bus_stems=True,
            stem_subtype="FLOAT",
            clip_guard="raise",
            metadata={"title": "Test"},
            **mix_kwargs,
        )
    if "wav_subtype" in mix_kwargs:
        assert len(caught) == 1
        assert issubclass(caught[0].category, DeprecationWarning)
        assert "mix_subtype" in str(caught[0].message)
    else:
        assert not caught
    assert sf.info(str(bundle.mix_path)).subtype == expected_mix_subtype
    assert read_audio_metadata(bundle.mix_path).get("title") == "Test"

    stem_path = bundle.stems_dir / "hot_lead.wav"
    assert sf.info(str(stem_path)).subtype == "FLOAT"
    assert read_audio_metadata(stem_path).get("title") == "Test"

    assert bundle.bus_stems_dir is not None
    bus_path = bundle.bus_stems_dir / "music.wav"
    assert sf.info(str(bus_path)).subtype == "FLOAT"


# ---------------------------------------------------------------------------
# 3. Dither mode parity (none, auto, tpdf, noise_shaped, bool) & bit-exactness
# ---------------------------------------------------------------------------


def test_session_render_dither_none_with_export_config_bit_exact_with_save_wav(
    tmp_path: Path,
) -> None:
    sess = Session(bpm=120.0, bars=1.0, title="dither_none_parity")
    sess.add_track("tone", _sine_buffer(seconds=2.0, freq_hz=1000.0, amplitude=0.01))

    bundle = sess.render(
        tmp_path / "multi",
        bypass_mastering=True,
        dither="none",
        exports=[ExportConfig(format="wav", bit_depth=16)],
        include_metadata=False,
    )
    ref_path = tmp_path / "ref.wav"
    bundle.mix.save_wav(ref_path, subtype="PCM_16", dither="none")

    assert bundle.mix_path.read_bytes() == ref_path.read_bytes()
    multi_pcm, _ = sf.read(str(bundle.mix_path), dtype="int16")
    ref_pcm, _ = sf.read(str(ref_path), dtype="int16")
    assert np.array_equal(multi_pcm, ref_pcm)


def test_standalone_export_noise_shaped_dither_matches_save_wav(tmp_path: Path) -> None:
    buf = _sine_buffer(seconds=0.5, freq_hz=1000.0, amplitude=10.0 ** (-90.0 / 20.0))

    cfg = ExportConfig(format="wav", bit_depth=16, dither="noise_shaped", dither_seed=7)
    exp_cfg_path = tmp_path / "exp_cfg.wav"
    buf.export(exp_cfg_path, config=cfg)

    exp_kw_path = tmp_path / "exp_kw.wav"
    export_buffer(
        buf,
        exp_kw_path,
        format="wav",
        bit_depth=16,
        dither="noise_shaped",
        dither_seed=7,
    )

    ref_path = tmp_path / "ref.wav"
    buf.save_wav(ref_path, subtype="PCM_16", dither="noise_shaped", dither_seed=7)

    assert exp_cfg_path.read_bytes() == ref_path.read_bytes()
    assert exp_kw_path.read_bytes() == ref_path.read_bytes()


def test_export_config_legacy_bool_dither_and_mutual_exclusion(tmp_path: Path) -> None:
    cfg_true = ExportConfig(format="wav", bit_depth=16, dither=True)
    cfg_false = ExportConfig(format="wav", bit_depth=16, dither=False)
    cfg_unset = ExportConfig(format="wav", bit_depth=16)

    assert cfg_true.dither == "auto"
    assert cfg_false.dither == "none"
    assert cfg_unset.dither is None
    assert cfg_unset.resolved_dither == "auto"
    assert cfg_unset.resolved_clip_guard == "warn"

    buf = _sine_buffer(seconds=0.1)
    with pytest.raises(ValueError, match="not both"):
        buf.export(tmp_path / "bad.wav", config=cfg_true, clip_guard="limit")
    with pytest.raises(ValueError, match="not both"):
        buf.export(tmp_path / "bad2.wav", config=cfg_true, dither="none")
    with pytest.raises(ValueError, match="not both"):
        buf.export(
            tmp_path / "bad3.m4a",
            config=ExportConfig(format="m4a"),
            m4a_codec="aac_at",
        )
    with pytest.raises(ValueError, match="not both"):
        buf.export(
            tmp_path / "bad4.m4a",
            config=ExportConfig(format="m4a"),
            m4a_max_peak_dbfs=-1.5,
        )


def test_standalone_export_clip_guard_modes(tmp_path: Path) -> None:
    amp = float(10.0 ** (3.52 / 20.0))
    buf = _sine_buffer(seconds=0.2, freq_hz=440.0, amplitude=amp)

    raise_path = tmp_path / "nested" / "raise.wav"
    with pytest.raises(ValueError, match=r"\+3\.52 dBFS.*clipped samples"):
        buf.export(raise_path, bit_depth=16, clip_guard="raise")
    assert not raise_path.exists()
    assert not raise_path.parent.exists()

    limit_path = tmp_path / "limit.wav"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        buf.export(limit_path, bit_depth=16, clip_guard="limit", dither_seed=7)
    assert not caught
    loaded = AudioBuffer.load_wav(limit_path)
    assert float(np.max(np.abs(loaded.data))) < 1.0

    # Float subtypes bypass clip_guard="raise"
    float_path = tmp_path / "hot_double.wav"
    buf.export(float_path, bit_depth="DOUBLE", clip_guard="raise")
    assert sf.info(str(float_path)).subtype == "DOUBLE"


# ---------------------------------------------------------------------------
# 4. M4A option validation, forwarding, per-config overrides, and report.json
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3", "ogg", "aiff"])
def test_non_m4a_rejects_m4a_only_fields_fail_fast(tmp_path: Path, fmt: str) -> None:
    with pytest.raises(ValueError, match="m4a_codec"):
        ExportConfig(format=fmt, m4a_codec="aac_at")
    with pytest.raises(ValueError, match="m4a_max_peak_dbfs"):
        ExportConfig(format=fmt, m4a_max_peak_dbfs=-1.5)

    buf = _sine_buffer(seconds=0.1)
    out = tmp_path / "no_dir" / f"out.{fmt}"
    with pytest.raises(ValueError, match="m4a_codec"):
        buf.export(out, m4a_codec="aac_at")
    with pytest.raises(ValueError, match="m4a_max_peak_dbfs"):
        buf.export(out, m4a_max_peak_dbfs=-1.5)
    assert not out.parent.exists()


def test_session_render_metadata_m4a_forwards_codec_and_true_peak_trim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_mock_ffmpeg(monkeypatch)

    # 12 kHz tone with pi/4 phase produces inter-sample peaks ~3 dB above sample peak
    tone = _sine_buffer(
        seconds=2.0, freq_hz=12000.0, amplitude=0.8, phase_rad=np.pi / 4.0
    )
    sess = Session(bpm=120.0, bars=1.0, title="m4a_meta_parity")
    sess.add_track("tone", tone)

    out_dir = tmp_path / "meta_m4a"
    with pytest.warns(UserWarning, match=r"trimmed true peak"):
        bundle = sess.render(
            out_dir,
            bypass_mastering=True,
            write_report=True,
            export_m4a=True,
            m4a_bitrate="256k",
            m4a_codec="aac_at",
            m4a_max_peak_dbfs=-2.0,
            mix_subtype="PCM_16",
            stem_subtype="FLOAT",
            dither="noise_shaped",
            dither_seed=7,
            clip_guard="limit",
            metadata={"title": "Test"},
        )

    assert len(captured) == 1
    cmd, pcm = captured[0]
    assert cmd[cmd.index("-c:a") + 1] == "aac_at"
    assert cmd[cmd.index("-b:a") + 1] == "256k"
    assert "-aac_pns" not in cmd  # only added for native 'aac' codec
    assert "title=Test" in cmd

    piped_frames = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    piped_buf = AudioBuffer.from_frames_channels(piped_frames)
    assert measure_true_peak_dbtp(piped_buf) <= -2.0 + 1e-3

    expected_trim = compute_m4a_peak_trim_db(bundle.mix, -2.0)
    assert bundle.mix.peak_dbfs() < -2.0
    assert expected_trim < -0.5
    assert bundle.report is not None
    assert bundle.report.m4a_trim_db == pytest.approx(expected_trim, abs=1e-6)
    report_data = json.loads(bundle.report_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert report_data["m4a_trim_db"] == pytest.approx(expected_trim, abs=1e-6)

    # Verify WAV mix & float stem also honored all options
    assert sf.info(str(bundle.mix_path)).subtype == "PCM_16"
    assert sf.info(str(bundle.stems_dir / "tone.wav")).subtype == "FLOAT"


def test_session_render_multi_export_per_config_overrides_and_inheritance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_mock_ffmpeg(monkeypatch)

    amp = float(10.0 ** (2.5 / 20.0))
    sess = Session(bpm=128.0, bars=1.0, title="override_test")
    sess.add_track("tone", _sine_buffer(seconds=2.0, freq_hz=440.0, amplitude=amp))

    out_dir = tmp_path / "overrides"
    with pytest.warns(UserWarning, match=r"save_m4a trimmed true peak"):
        bundle = sess.render(
            out_dir,
            bypass_mastering=True,
            write_report=True,
            clip_guard="limit",
            dither_seed=42,
            m4a_codec="aac_at",
            m4a_max_peak_dbfs=-3.0,
            exports=[
                ExportConfig(format="wav", bit_depth=16, dither="noise_shaped"),
                ExportConfig(
                    format="m4a",
                    sample_rate=44100,
                    quality="256k",
                    m4a_max_peak_dbfs=-1.5,
                ),
            ],
        )

    # WAV inherited clip_guard="limit" and dither_seed=42 while overriding bit_depth & dither
    wav_path = bundle.exports["wav"]
    assert sf.info(str(wav_path)).subtype == "PCM_16"
    ref_wav = tmp_path / "ref_limited.wav"
    bundle.mix.save_wav(
        ref_wav,
        subtype="PCM_16",
        clip_guard="limit",
        dither="noise_shaped",
        dither_seed=42,
    )
    wav_pcm, _ = sf.read(str(wav_path), dtype="int16")
    ref_pcm, _ = sf.read(str(ref_wav), dtype="int16")
    assert np.array_equal(wav_pcm, ref_pcm)

    # M4A inherited m4a_codec="aac_at", overrode quality="256k" & m4a_max_peak_dbfs=-1.5
    assert len(captured) == 1
    cmd, _ = captured[0]
    assert cmd[cmd.index("-c:a") + 1] == "aac_at"
    assert cmd[cmd.index("-b:a") + 1] == "256k"
    assert cmd[cmd.index("-ar") + 1] == "44100"

    expected_trim = compute_m4a_peak_trim_db(bundle.mix, -1.5, sample_rate=44100)
    assert bundle.report is not None
    assert bundle.report.m4a_trim_db == pytest.approx(expected_trim, abs=1e-6)
    report_data = json.loads(bundle.report_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert report_data["m4a_trim_db"] == pytest.approx(expected_trim, abs=1e-6)


def test_session_render_omits_m4a_trim_db_when_no_m4a_written(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0, title="no_m4a_report")
    sess.add_track("tone", _sine_buffer(seconds=2.0, amplitude=0.5))

    bundle = sess.render(
        tmp_path / "wav_only",
        target_lufs=-14.0,
        write_report=True,
        m4a_max_peak_dbfs=-2.0,
        exports=[ExportConfig(format="wav", bit_depth=24)],
    )
    assert bundle.mix_m4a_path is None
    assert bundle.report is not None
    assert bundle.report.m4a_trim_db is None
    report_data = json.loads(bundle.report_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert report_data.get("m4a_trim_db") is None


def test_deprecated_get_cache_dir_warns_and_delegates(tmp_path: Path) -> None:
    from vibewhl.assets import get_assets_dir, get_cache_dir

    target = tmp_path / "custom_assets"
    with pytest.warns(DeprecationWarning, match="get_assets_dir"):
        resolved = get_cache_dir(target)
    assert resolved == get_assets_dir(target, create=False)
    assert not target.exists()


def test_session_wav_subtype_deprecation_and_conflict(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=0.5, title="wav_subtype_dep")
    sess.add_track("tone", _sine_buffer(seconds=1.0, amplitude=0.3))

    with pytest.warns(DeprecationWarning, match="mix_subtype") as rec:
        report = sess.validate(wav_subtype="PCM_16")
    assert len(rec) == 1
    assert report.ok

    with (
        pytest.warns(DeprecationWarning, match="mix_subtype"),
        pytest.raises(ValueError, match="Conflicting mix_subtype"),
    ):
        sess.validate(mix_subtype="PCM_24", wav_subtype="PCM_16")

    with (
        pytest.warns(DeprecationWarning, match="mix_subtype"),
        pytest.raises(ValueError, match="Conflicting mix_subtype"),
    ):
        sess.render(tmp_path / "conflict", mix_subtype="PCM_24", wav_subtype="PCM_16")


@pytest.mark.parametrize("fn_name", ["water_drop", "bed_squeak", "sparkle_chime"])
def test_foley_duration_alias_deprecation_and_conflict(fn_name: str) -> None:
    from vibewhl.instruments import foley

    fn = getattr(foley, fn_name)
    with pytest.warns(DeprecationWarning, match="duration_seconds"):
        buf_legacy = fn(duration=0.15)
    buf_canon = fn(duration_seconds=0.15)
    assert buf_legacy.num_samples == buf_canon.num_samples

    with (
        pytest.warns(DeprecationWarning, match="duration_seconds"),
        pytest.raises(ValueError, match="conflicting duration_seconds"),
    ):
        fn(duration_seconds=0.20, duration=0.15)
