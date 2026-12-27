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
        '<control>\ndefault_path=samples\n#include "regions.inc"\n',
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
    s.add_track("vox", clips=[AudioClip(str(relocated_vox), start_beat=0.0)])
    py_bundle = tmp_path / "py_bundle"
    py_collect = s.collect_assets(py_bundle)
    assert len(py_collect["collected"]) == 1
    py_relink = s.relink_assets([relocated_dir], dry_run=True)
    assert len(py_relink["already_ok"]) == 1
    assert collect_session_assets is not None
    assert relink_session_assets is not None


def test_asset_resolver_enforces_root_containment_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absolute, tilde, symlink, and relative '..' escapes are blocked unless opted in."""
    outside_dir = tmp_path / "outside"
    outside_wav = _write_test_wav(outside_dir / "secret.wav", freq=440.0)
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()

    # 1. Absolute manifest target raises ParameterValidationError by default
    abs_manifest = proj_dir / "abs.assets.json"
    abs_manifest.write_text(
        json.dumps({"version": 1, "assets": {"inst.wav": str(outside_wav)}}),
        encoding="utf-8",
    )
    with (
        asset_resolver_context(manifest_path=abs_manifest),
        pytest.raises(ParameterValidationError, match="escapes manifest root"),
    ):
        resolve_asset_path("inst.wav")

    # Explicit opt-in allows trusted external manifest target
    with asset_resolver_context(manifest_path=abs_manifest, allow_external_paths=True):
        assert resolve_asset_path("inst.wav") == outside_wav.resolve()

    # 2. Tilde-prefixed manifest target raises ParameterValidationError by default
    fake_home = tmp_path / "fake_home"
    home_wav = _write_test_wav(fake_home / "home_secret.wav", freq=330.0)
    monkeypatch.setenv("HOME", str(fake_home))
    tilde_manifest = proj_dir / "tilde.assets.json"
    tilde_manifest.write_text(
        json.dumps({"version": 1, "assets": {"inst.wav": "~/home_secret.wav"}}),
        encoding="utf-8",
    )
    with (
        asset_resolver_context(manifest_path=tilde_manifest),
        pytest.raises(ParameterValidationError, match="escapes manifest root"),
    ):
        resolve_asset_path("inst.wav")
    assert home_wav.is_file()

    # 3. Symlink inside base_dir pointing outside is rejected by default
    sym_link = proj_dir / "link.wav"
    sym_link.symlink_to(outside_wav)
    sym_manifest = proj_dir / "sym.assets.json"
    sym_manifest.write_text(
        json.dumps({"version": 1, "assets": {"inst.wav": "link.wav"}}),
        encoding="utf-8",
    )
    with (
        asset_resolver_context(manifest_path=sym_manifest),
        pytest.raises(ParameterValidationError, match="escapes manifest root"),
    ):
        resolve_asset_path("inst.wav")

    # 4. Relative '..' traversal against base_dir or search_dirs must not resolve outside_wav
    search_sub = tmp_path / "search_root"
    search_sub.mkdir()
    with asset_resolver_context(base_dir=proj_dir, search_dirs=[search_sub]):
        assert resolve_asset_path("../outside/secret.wav", must_exist=False) is None
        with pytest.raises(AssetNotFoundError):
            resolve_asset_path("../outside/secret.wav", must_exist=True)

    # 5. vibewhl collect must not copy external files referenced by an untrusted manifest
    untrusted_dir = tmp_path / "untrusted_proj"
    untrusted_dir.mkdir()
    (untrusted_dir / MANIFEST_FILENAME).write_text(
        json.dumps({"version": 1, "assets": {"vox.wav": str(outside_wav)}}),
        encoding="utf-8",
    )
    script = untrusted_dir / "song.py"
    script.write_text(
        """
from vibewhl.assembly import Session
from vibewhl.core.playlist import AudioClip

def build_session():
    s = Session(bpm=120.0, bars=1)
    s.add_track("vox", clips=[AudioClip("vox.wav", start_beat=0.0)])
    return s
""",
        encoding="utf-8",
    )
    out_bundle = tmp_path / "collected_untrusted"
    runner = CliRunner()
    res = runner.invoke(
        app, ["collect", str(script), "--out", str(out_bundle), "--json"]
    )
    assert res.exit_code != 0
    assert not out_bundle.exists()


def test_asset_provider_protocol_discovers_all_six_new_surfaces(
    tmp_path: Path,
) -> None:
    """Solution #7: AssetProviderProtocol + discover_session_assets covers all 6 newly added surfaces."""
    from vibewhl.assembly import Session
    from vibewhl.assembly.asset_bundle import discover_session_assets
    from vibewhl.core._asset_resolver import AssetProviderProtocol
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.comping import TakeLane
    from vibewhl.core.playlist import AudioClip
    from vibewhl.fx import FXChain
    from vibewhl.fx.effect_rack import AudioEffectRack, EffectChain
    from vibewhl.instruments import (
        DrumKit,
        GranularSynth,
        InstrumentRack,
        RackLayer,
        SampleInstrument,
        SFZInstrument,
        SoundFont,
        SpectralSynth,
        WavetableSynth,
    )

    # All 10 classes implement AssetProviderProtocol
    for cls in (
        TakeLane,
        AudioEffectRack,
        InstrumentRack,
        GranularSynth,
        SpectralSynth,
        SampleInstrument,
        DrumKit,
        WavetableSynth,
        SFZInstrument,
        SoundFont,
    ):
        assert hasattr(cls, "iter_assets")

    ir_post_master = _write_test_wav(tmp_path / "ir_post_master.wav", freq=220.0)
    ir_rack_chain = _write_test_wav(tmp_path / "ir_rack_chain.wav", freq=260.0)
    ir_rack_post = _write_test_wav(tmp_path / "ir_rack_post.wav", freq=300.0)
    take_wav = _write_test_wav(tmp_path / "take1.wav", freq=330.0)
    granular_wav = _write_test_wav(tmp_path / "grain.wav", freq=370.0)
    spectral_wav = _write_test_wav(tmp_path / "spectral.wav", freq=410.0)
    rack_layer_wav = _write_test_wav(tmp_path / "layer_sample.wav", freq=440.0)

    s = Session(bpm=120.0, bars=1)
    # 1. Session.post_master_fx
    s.post_master_fx = FXChain().convolution_reverb(ir_path=str(ir_post_master))

    # 2. AudioEffectRack (parallel chain + post_fx)
    rack_fx = AudioEffectRack(
        chains=[
            EffectChain(
                name="wet",
                fx=FXChain().convolution_reverb(ir_path=str(ir_rack_chain)),
            )
        ],
        post_fx=FXChain().convolution_reverb(ir_path=str(ir_rack_post)),
    )
    assert isinstance(rack_fx, AssetProviderProtocol)

    # 3. TakeLane.takes
    lane = TakeLane(name="vox_takes")
    lane.add_take(AudioClip(str(take_wav), start_beat=0.0))
    assert isinstance(lane, AssetProviderProtocol)
    s.add_track("vox", AudioBuffer.silence(4800), fx=FXChain().effect_rack(rack_fx))
    s.playlist.add_take_lane("vox", lane)

    # 4. InstrumentRack layer
    inst_rack = InstrumentRack(
        layers=[RackLayer(instrument=SampleInstrument(str(rack_layer_wav)), name="s1")]
    )
    assert isinstance(inst_rack, AssetProviderProtocol)
    s.add_track("rack_trk", instrument=inst_rack)

    # 5. GranularSynth
    gran = GranularSynth(source=str(granular_wav))
    assert isinstance(gran, AssetProviderProtocol)
    s.add_track("gran_trk", instrument=gran)

    # 6. SpectralSynth
    spec = SpectralSynth(source=str(spectral_wav))
    assert isinstance(spec, AssetProviderProtocol)
    s.add_track("spec_trk", instrument=spec)

    discovered = discover_session_assets(s)
    found_resolved = {
        d.resolved_path for d in discovered if d.resolved_path is not None
    }
    for expected in (
        ir_post_master,
        ir_rack_chain,
        ir_rack_post,
        take_wav,
        granular_wav,
        spectral_wav,
        rack_layer_wav,
    ):
        assert expected.resolve() in found_resolved


def test_freeze_fingerprint_tuning_drumkit_routing_and_portable_paths(
    tmp_path: Path,
) -> None:
    """Solution #7: Track.tuning, DrumKit pad routing, and host-independent _serialize_path."""
    from vibewhl.assembly import Session
    from vibewhl.assembly._session_freeze import track_freeze_fingerprint
    from vibewhl.core.freeze import FREEZE_CACHE_VERSION, _serialize_path
    from vibewhl.instruments import DrumKit, SampleInstrument, Synth
    from vibewhl.theory.tuning import TuningSystem

    assert FREEZE_CACHE_VERSION == 7

    # 1. Track.tuning change invalidates freeze fingerprint
    s1 = Session(bpm=120.0, bars=1)
    s1.add_track(
        "lead",
        instrument=Synth("lead"),
        tuning=TuningSystem.preset("12tet", reference_hz=440.0),
    )
    fp_440 = track_freeze_fingerprint(s1, s1.tracks["lead"], "pre_fader")
    s1.tracks["lead"].tuning = TuningSystem.preset("12tet", reference_hz=432.0)
    fp_432 = track_freeze_fingerprint(s1, s1.tracks["lead"], "pre_fader")
    assert fp_440 != fp_432

    # 2. DrumKit pad output_bus and sends change invalidate freeze fingerprint
    kit = DrumKit()
    s2 = Session(bpm=120.0, bars=1)
    s2.add_track("drums", instrument=kit)
    fp_base = track_freeze_fingerprint(s2, s2.tracks["drums"], "pre_fader")
    kit.set_pad(36, "kick", output_bus="kick_bus")
    fp_bus = track_freeze_fingerprint(s2, s2.tracks["drums"], "pre_fader")
    assert fp_bus != fp_base
    kit.set_pad(36, "kick", output_bus="kick_bus", sends={"reverb": -6.0})
    fp_send = track_freeze_fingerprint(s2, s2.tracks["drums"], "pre_fader")
    assert fp_send != fp_bus

    # 3. Byte-identical WAV files in different directories produce identical _serialize_path & fingerprint
    dir_a = tmp_path / "host_a"
    dir_b = tmp_path / "host_b"
    dir_a.mkdir()
    dir_b.mkdir()
    wav_a = _write_test_wav(dir_a / "clip.wav", freq=440.0)
    wav_b = dir_b / "clip.wav"
    wav_b.write_bytes(wav_a.read_bytes())

    assert _serialize_path(wav_a) == _serialize_path(wav_b)
    assert "path" not in _serialize_path(wav_a)
    # Missing file still emits deterministic fallback
    missing_path = tmp_path / "does_not_exist.wav"
    missing_payload = _serialize_path(missing_path)
    assert missing_payload == {"path": str(missing_path)}

    sa = Session(bpm=120.0, bars=1)
    sa.add_track("smp", instrument=SampleInstrument(str(wav_a)))
    sb = Session(bpm=120.0, bars=1)
    sb.add_track("smp", instrument=SampleInstrument(str(wav_b)))
    assert track_freeze_fingerprint(
        sa, sa.tracks["smp"], "pre_fader"
    ) == track_freeze_fingerprint(sb, sb.tracks["smp"], "pre_fader")


def test_relink_deterministic_sorted_tiebreak_and_export_date_override(
    tmp_path: Path,
) -> None:
    """Solution #7: canonical sorted relink tie-break and explicit export_date override."""
    from vibewhl.assembly import Session
    from vibewhl.assembly.asset_bundle import relink_session_assets
    from vibewhl.core.playlist import AudioClip

    # Duplicate byte-identical files in two subdirs: 'a_first' must deterministically beat 'z_last'
    orig_wav = _write_test_wav(tmp_path / "orig.wav", freq=330.0)
    search_root = tmp_path / "lib"
    (search_root / "z_last").mkdir(parents=True)
    (search_root / "a_first").mkdir(parents=True)
    cand_z = search_root / "z_last" / "orig.wav"
    cand_a = search_root / "a_first" / "orig.wav"
    cand_z.write_bytes(orig_wav.read_bytes())
    cand_a.write_bytes(orig_wav.read_bytes())

    manifest = tmp_path / MANIFEST_FILENAME
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "assets": {
                    "/missing/orig.wav": {
                        "path": "assets/audio/orig.wav",
                        "type": "audio",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res = relink_session_assets(
        manifest,
        search_dirs=[search_root],
        allow_external_paths=True,
    )
    assert len(res["relinked"]) == 1
    assert res["relinked"][0]["resolved_path"] == str(cand_a.resolve())

    # export_date pins $date across mix, stem, bus stem, and variant exports
    from vibewhl.assembly import MixVariant
    from vibewhl.core.export import ExportConfig, ExportFormat

    s = Session(bpm=120.0, bars=1, title="demo")
    s.add_bus("music")
    s.add_track(
        "tone",
        clips=[AudioClip(str(orig_wav), start_beat=0.0)],
        bus="music",
    )
    out_dir = tmp_path / "exports"
    out_dir.mkdir()

    bundle = s.render(
        out_dir,
        exports=[
            ExportConfig(format=ExportFormat.WAV, filename="$project_$date.$format")
        ],
        stem_template="$track_$date",
        bus_stem_template="$bus_$date",
        save_bus_stems=True,
        variants=[MixVariant(name="alt", filename_template="$project_$variant_$date")],
        bypass_mastering=True,
        export_date="2026-01-15",
    )
    assert bundle.mix_path is not None
    assert Path(bundle.mix_path).name == "demo_2026-01-15.wav"
    assert (out_dir / "stems" / "tone_2026-01-15.wav").is_file()
    assert (out_dir / "bus_stems" / "music_2026-01-15.wav").is_file()
    assert "alt" in bundle.variants
    assert bundle.variants["alt"].mix_path is not None
    assert Path(bundle.variants["alt"].mix_path).name == "demo_alt_2026-01-15.wav"


def test_relink_ignores_out_of_root_symlinks_in_search_dirs(tmp_path: Path) -> None:
    """Wave 1 Task 2: out-of-root symlinks in search_dirs are never indexed or relinked."""
    from vibewhl.assembly.asset_bundle import relink_session_assets

    outside_dir = tmp_path / "outside_secret"
    outside_wav = _write_test_wav(outside_dir / "secret.wav", freq=440.0)
    outside_hash = compute_file_sha256(outside_wav)

    search_root = tmp_path / "search_root"
    search_root.mkdir()
    # Out-of-root symlink matching by name AND by SHA-256
    (search_root / "secret.wav").symlink_to(outside_wav)
    # Dangling symlink must be skipped cleanly without raising
    (search_root / "dangling.wav").symlink_to(tmp_path / "does_not_exist.wav")

    # In-root regular file + in-root symlink (resolved name is legit.wav)
    in_root_dir = search_root / "sub"
    in_root_dir.mkdir()
    in_root_wav = _write_test_wav(in_root_dir / "legit.wav", freq=220.0)
    (search_root / "legit_link.wav").symlink_to(in_root_wav)

    for allow_ext in (False, True):
        proj_dir = tmp_path / f"proj_{allow_ext}"
        proj_dir.mkdir()
        manifest = proj_dir / MANIFEST_FILENAME
        manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "assets": {
                        "/missing/secret.wav": {
                            "path": "assets/audio/secret.wav",
                            "sha256": outside_hash,
                            "type": "audio",
                        },
                        "/missing/legit.wav": {
                            "path": "assets/audio/legit.wav",
                            "type": "audio",
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        res = relink_session_assets(
            manifest,
            search_dirs=[search_root],
            allow_external_paths=allow_ext,
        )
        relinked_keys = {r["original_path"] for r in res["relinked"]}
        missing_keys = {m["original_path"] for m in res["still_missing"]}
        # Out-of-root symlink must NEVER be relinked (neither by name nor SHA-256)
        assert "/missing/secret.wav" not in relinked_keys
        assert "/missing/secret.wav" in missing_keys
        assert not (proj_dir / "assets" / "audio" / "secret.wav").exists()
        # In-root file / symlink still relinks cleanly
        assert "/missing/legit.wav" in relinked_keys
