"""Tests for Task #44: Runtime asset resolver, 7 asset surfaces, portable bundles (collect), and relink."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import Session, collect_session_assets, relink_session_assets
from vibewhl.cli import app
from vibewhl.core._asset_resolver import (
    ASSET_DIRS_ENV_VAR,
    MANIFEST_FILENAME,
    asset_resolver_context,
    compute_file_sha256,
    looks_like_filesystem_path,
    resolve_asset_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError
from vibewhl.core.playlist import AudioClip
from vibewhl.fx import FXChain
from vibewhl.instruments import (
    DrumKit,
    SampleInstrument,
    SFZInstrument,
    SoundFont,
    WavetableSynth,
)


def _write_test_wav(path: Path, freq: float = 440.0, duration_s: float = 0.1) -> Path:
    n = max(16, int(SAMPLE_RATE * duration_s))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = 0.25 * np.sin(2.0 * np.pi * freq * t)
    buf = AudioBuffer(np.vstack([wave, wave]).astype(np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.save_wav(path)
    return path


def _write_test_sfz(base_dir: Path) -> tuple[Path, Path, Path]:
    samples_dir = base_dir / "samples"
    wav_path = _write_test_wav(samples_dir / "c4.wav", freq=261.63, duration_s=0.05)
    inc_path = base_dir / "regions.inc"
    inc_path.write_text(
        "<region> sample=c4.wav key=60\n",
        encoding="utf-8",
    )
    sfz_path = base_dir / "piano.sfz"
    sfz_path.write_text(
        "<control>\ndefault_path=samples\n#include \"regions.inc\"\n",
        encoding="utf-8",
    )
    return sfz_path, inc_path, wav_path


def test_missing_filesystem_paths_raise_asset_not_found_not_key_error(
    tmp_path: Path,
) -> None:
    missing_wav = tmp_path / "does_not_exist.wav"
    assert looks_like_filesystem_path(missing_wav)
    assert looks_like_filesystem_path("assets/missing_loop.wav")
    assert not looks_like_filesystem_path("kick_909")

    # AudioClip
    with pytest.raises(AssetNotFoundError):
        AudioClip(str(missing_wav), start_beat=0.0)

    # SampleInstrument
    with pytest.raises(AssetNotFoundError):
        SampleInstrument(str(missing_wav))

    # DrumKit
    with pytest.raises(AssetNotFoundError):
        DrumKit(pads={36: str(missing_wav)})

    # WavetableSynth
    with pytest.raises(AssetNotFoundError):
        WavetableSynth(str(missing_wav))

    # convolution_reverb
    with pytest.raises(AssetNotFoundError):
        FXChain().convolution_reverb(ir_path=str(missing_wav))

    # SFZInstrument
    with pytest.raises(AssetNotFoundError):
        SFZInstrument(tmp_path / "missing.sfz")

    # SoundFont
    with pytest.raises(AssetNotFoundError):
        SoundFont(tmp_path / "missing.sf2")


def test_env_asset_dirs_and_manifest_remap_with_traversal_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alt_dir = tmp_path / "external_lib"
    _write_test_wav(alt_dir / "lead_loop.wav", freq=330.0)

    # 1. VIBEWHL_ASSET_DIRS env var resolves missing original path by basename
    monkeypatch.setenv(ASSET_DIRS_ENV_VAR, str(alt_dir))
    clip = AudioClip("/old/machine/lead_loop.wav", start_beat=0.0)
    assert clip.source_path == "/old/machine/lead_loop.wav"
    assert isinstance(clip.source, AudioBuffer)

    # 2. Manifest remap takes precedence
    monkeypatch.delenv(ASSET_DIRS_ENV_VAR, raising=False)
    manifest_dir = tmp_path / "proj"
    remapped_wav = _write_test_wav(manifest_dir / "assets" / "audio" / "remapped.wav")
    manifest_file = manifest_dir / MANIFEST_FILENAME
    manifest_file.write_text(
        json.dumps(
            {
                "version": 1,
                "assets": {
                    "/orig/path/sample.wav": {
                        "path": "assets/audio/remapped.wav",
                        "type": "audio",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with asset_resolver_context(manifest_path=manifest_file, trace=True) as state:
        inst = SampleInstrument("/orig/path/sample.wav")
        assert inst.source == "/orig/path/sample.wav"
        assert any(
            r.original_path == "/orig/path/sample.wav"
            and r.status == "remapped"
            and r.resolved_path == str(remapped_wav.resolve())
            for r in state.records
        )

    # 3. Path traversal in manifest is rejected
    bad_manifest = manifest_dir / "bad.assets.json"
    bad_manifest.write_text(
        json.dumps({"version": 1, "assets": {"/a.wav": "../../outside.wav"}}),
        encoding="utf-8",
    )
    with (
        asset_resolver_context(manifest_path=bad_manifest),
        pytest.raises(ParameterValidationError, match="escapes manifest root"),
    ):
        resolve_asset_path("/a.wav")


def test_sfz_transitive_trace_and_non_fatal_batch_audit(tmp_path: Path) -> None:
    sfz_dir = tmp_path / "sfz_bank"
    sfz_path, inc_path, wav_path = _write_test_sfz(sfz_dir)

    with asset_resolver_context(trace=True) as state:
        sfz = SFZInstrument(sfz_path)
        assert sfz.source_path == str(sfz_path)
        traced_types = {r.asset_type for r in state.records}
        assert "sfz" in traced_types
        assert "sfz_include" in traced_types
        assert "sfz_default_path" in traced_types
        assert "sfz_sample" in traced_types
        resolved_paths = {r.resolved_path for r in state.records if r.resolved_path}
        assert str(sfz_path.resolve()) in resolved_paths
        assert str(inc_path.resolve()) in resolved_paths
        assert str(wav_path.resolve()) in resolved_paths

    # Non-fatal batch audit mode records all missing assets without raising
    with asset_resolver_context(audit=True) as audit_state:
        AudioClip(tmp_path / "missing_clip.wav", start_beat=0.0)
        SampleInstrument(tmp_path / "missing_sampler.wav")
        DrumKit(pads={36: str(tmp_path / "missing_kick.wav")})
        WavetableSynth(tmp_path / "missing_wt.wav")
        FXChain().convolution_reverb(ir_path=tmp_path / "missing_ir.wav")
        SFZInstrument(tmp_path / "missing_bank.sfz")
        SoundFont(tmp_path / "missing_gm.sf2")

        missing = audit_state.missing_records()
        assert len(missing) >= 7
        surfaces = {r.source_surface for r in missing}
        assert {
            "AudioClip",
            "SampleInstrument",
            "DrumKit",
            "WavetableSynth",
            "convolution_reverb",
            "SFZInstrument",
            "SoundFont",
        }.issubset(surfaces)


def test_collect_bundle_auto_discovery_and_relink_cli(tmp_path: Path) -> None:
    src_dir = tmp_path / "orig_assets"
    clip_wav = _write_test_wav(src_dir / "vox.wav", freq=440.0)
    ir_wav = _write_test_wav(src_dir / "hall_ir.wav", freq=220.0, duration_s=0.05)
    kick_wav = _write_test_wav(src_dir / "kick.wav", freq=80.0, duration_s=0.05)
    wt_wav = _write_test_wav(src_dir / "wt.wav", freq=110.0, duration_s=0.05)
    sfz_path, _, _ = _write_test_sfz(src_dir / "piano_sfz")

    proj_dir = tmp_path / "project"
    proj_dir.mkdir()
    script_path = proj_dir / "song.py"
    script_path.write_text(
        f"""
from vibewhl.assembly import Session
from vibewhl.core.playlist import AudioClip
from vibewhl.fx import FXChain
from vibewhl.instruments import DrumKit, SFZInstrument, WavetableSynth

def build_session():
    s = Session(bpm=120.0, bars=1, title="bundle_test")
    s.add_track(
        "vox",
        clips=[AudioClip({str(clip_wav)!r}, start_beat=0.0)],
        fx=FXChain().convolution_reverb(ir_path={str(ir_wav)!r}),
    )
    s.add_instrument_track("drums", DrumKit(pads={{36: {str(kick_wav)!r}}}))
    s.add_instrument_track("wt", WavetableSynth({str(wt_wav)!r}))
    s.add_instrument_track("piano", SFZInstrument({str(sfz_path)!r}))
    return s
""",
        encoding="utf-8",
    )

    bundle_dir = tmp_path / "portable_bundle"
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["collect", str(script_path), "--out", str(bundle_dir), "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["script"] == "song.py"
    assert len(data["collected"]) >= 5
    manifest_file = bundle_dir / MANIFEST_FILENAME
    assert manifest_file.is_file()
    assert (bundle_dir / "song.py").is_file()

    # Delete original source files — bundle must still load via auto-discovered vibewhl.assets.json!
    for p in (clip_wav, ir_wav, kick_wav, wt_wav):
        p.unlink()

    dry_render = runner.invoke(
        app,
        ["render", str(bundle_dir / "song.py"), "--dry-run", "--json"],
    )
    assert dry_render.exit_code == 0, dry_render.output
    dry_render_payload = json.loads(dry_render.output)
    assert dry_render_payload["dry_run"] is True

    # Test relink: move one bundled asset to a new directory (renamed!) and relink by SHA-256
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    vox_entry = manifest["assets"][str(clip_wav)]
    bundled_vox = bundle_dir / vox_entry["path"]
    expected_hash = vox_entry["sha256"]
    assert compute_file_sha256(bundled_vox) == expected_hash

    relocated_dir = tmp_path / "relocated_archive" / "nested"
    relocated_dir.mkdir(parents=True)
    relocated_vox = relocated_dir / "renamed_vox_copy.wav"
    relocated_vox.write_bytes(bundled_vox.read_bytes())
    bundled_vox.unlink()

    # Dry-run relink should detect sha256 match without modifying manifest
    dry_res = runner.invoke(
        app,
        [
            "relink",
            str(bundle_dir),
            "--search-dir",
            str(tmp_path / "relocated_archive"),
            "--dry-run",
            "--json",
        ],
    )
    assert dry_res.exit_code == 0, dry_res.output
    dry_data = json.loads(dry_res.output)
    assert dry_data["dry_run"] is True
    assert len(dry_data["relinked"]) == 1
    assert dry_data["relinked"][0]["match_method"] == "sha256"
    assert not bundled_vox.exists()

    # Real relink updates vibewhl.assets.json
    relink_res = runner.invoke(
        app,
        [
            "relink",
            str(bundle_dir),
            "--search-dir",
            str(tmp_path / "relocated_archive"),
            "--json",
        ],
    )
    assert relink_res.exit_code == 0, relink_res.output
    relink_data = json.loads(relink_res.output)
    assert len(relink_data["relinked"]) == 1
    assert relink_data["still_missing"] == []

    # After relink, loading the bundled script succeeds again!
    render_after = runner.invoke(
        app,
        ["render", str(bundle_dir / "song.py"), "--dry-run", "--json"],
    )
    assert render_after.exit_code == 0, render_after.output

    # Also test Session.collect_assets() and Session.relink_assets() Python API directly
    s = Session(bpm=120.0, bars=1)
    s.add_track(
        "vox", clips=[AudioClip(str(relocated_vox), start_beat=0.0)]
    )
    py_bundle = tmp_path / "py_bundle"
    py_collect = s.collect_assets(py_bundle)
    assert len(py_collect["collected"]) == 1
    py_relink = s.relink_assets([relocated_dir], dry_run=True)
    assert len(py_relink["already_ok"]) == 1
    assert collect_session_assets is not None
    assert relink_session_assets is not None
