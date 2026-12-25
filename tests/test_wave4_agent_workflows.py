"""Comprehensive Wave 4 regression tests for Part G (Agent-Friendly Workflows & Architecture G1-G10)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import (
    ControlRoomConfig,
    MixVariant,
    RenderJob,
    RenderQueue,
    SendRoute,
    Session,
    collect_session_assets,
    relink_session_assets,
    replace_drums,
)
from vibewhl.assembly.render_queue import RenderJobResult
from vibewhl.cli import CLIExitCode
from vibewhl.cli import app as cli_app
from vibewhl.core._asset_resolver import asset_resolver_context, iter_fx_assets
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    CorruptAudioError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.export import ExportConfig
from vibewhl.core.playlist import AudioClip
from vibewhl.core.stems import (
    analyze_drum_transients,
    get_stem_backend,
    register_stem_backend,
    separate_stems,
)
from vibewhl.fx import FXChain
from vibewhl.fx.amp_cab import cabinet_ir
from vibewhl.instruments import BeatSlicer, DrumSynth, MultiZoneSampler, SampleZone

runner = CliRunner()


def _make_sine_buf(duration_s: float = 0.25, freq_hz: float = 440.0) -> AudioBuffer:
    n = max(1, int(SAMPLE_RATE * duration_s))
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    s = (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def _make_rich_session() -> Session:
    s = Session(bpm=124.0, bars=4.0, title="Wave4 Inspect")
    s.playlist.add_key_marker(0.0, "C", "major")
    s.playlist.add_section("Intro", 0.0, 8.0)
    s.playlist.add_section("Drop", 8.0, 16.0)
    s.add_bus("drums_bus", fx=FXChain().compressor(threshold_db=-12.0, ratio=3.0))
    s.add_aux("hall", fx=FXChain().highpass(200.0))
    s.add_track(
        "kick",
        _make_sine_buf(0.25, 60.0),
        bus="drums_bus",
        sends={"hall": SendRoute(target="hall", gain_db=-8.0, tap="pre_fx", mute=True)},
        fx=FXChain().highpass(30.0).gain(0.0),
    )
    s.add_track(
        "lead",
        _make_sine_buf(0.25, 440.0),
        pan_mode="dual",
        pan_l=-0.5,
        pan_r=0.5,
    )
    s.set_control_room(
        enabled=True,
        mono=True,
        dim_db=-12.0,
        fx=FXChain().highpass(40.0),
    )
    return s


# ---------------------------------------------------------------------------
# G1 & G2: Session introspection filtering, compact mode, pagination & mix state
# ---------------------------------------------------------------------------


def test_g1_g2_session_inspect_filtering_compact_pagination_and_mix_state() -> None:
    s = _make_rich_session()

    # Full inspect exposes SendRoute tap/mute, control_room.fx_stage_details, playlist.key_map
    full = s.inspect()
    kick_sends = full["tracks"]["kick"]["sends"]
    assert "hall" in kick_sends
    assert kick_sends["hall"]["tap"] == "pre_fx"
    assert kick_sends["hall"]["mute"] is True
    assert "fx_stage_details" in full["control_room"]
    assert len(full["control_room"]["fx_stage_details"]) == 1
    assert full["playlist"]["key_map"]

    # Section & track filtering
    filtered = s.inspect(sections=["tracks", "control_room"], tracks=["kick"])
    assert set(filtered.keys()) == {"tracks", "control_room"}
    assert list(filtered["tracks"].keys()) == ["kick"]

    # Pagination metadata on tracks
    paged = s.inspect(sections=["tracks"], offset=0, limit=1)
    assert len(paged["tracks"]) == 1
    assert paged["pagination"] == {
        "total_tracks": 2,
        "offset": 0,
        "limit": 1,
        "returned_tracks": 1,
        "has_more": True,
    }

    # Compact mode keeps summary well under 2 KB and omits fx_stage_details
    compact = s.inspect(compact=True)
    compact_json = json.dumps(compact)
    assert len(compact_json) < 2048
    assert "fx_stage_details" not in compact["tracks"]["kick"]
    assert "fx_stage_details" not in compact["control_room"]

    # inspect_text renders Key Map, Control Room, and send tap/mute badges
    txt = s.inspect_text()
    assert "Key Map:" in txt
    assert "Control Room:" in txt
    assert "pre_fx" in txt

    # list_targets exposes mute + pan_l/pan_r and supports category/search/compact/pagination
    all_targets = s.list_targets()
    target_names = {t["target"] for t in all_targets}
    assert "kick.mute" in target_names
    assert "bus:drums_bus.mute" in target_names
    assert "lead.pan_l" in target_names
    assert "lead.pan_r" in target_names
    assert s._resolve_target("kick.mute") is not None
    assert s._resolve_target("bus:drums_bus.mute") is not None
    assert s._resolve_target("lead.pan_l") is not None

    bus_targets = s.list_targets(category="mute", search="drums_bus")
    assert [t["target"] for t in bus_targets] == ["bus:drums_bus.mute"]
    compact_targets = s.list_targets(compact=True)
    assert len(compact_targets) == len(all_targets)
    assert len(json.dumps(compact_targets)) < len(json.dumps(all_targets))
    paged_targets = s.list_targets(offset=1, limit=2)
    assert len(paged_targets) == 2


# ---------------------------------------------------------------------------
# G3: RenderQueue error parsing, manifest validation, and multi-script flags
# ---------------------------------------------------------------------------


def test_g3_render_queue_validation_and_error_parsing(tmp_path: Path) -> None:
    # Unknown manifest key raises ParameterValidationError
    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(
        json.dumps({"jobs": [{"script": "a.py", "bogus_key": 123}]}),
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError, match="Unknown RenderJob"):
        RenderQueue.from_manifest(bad_manifest)

    # Malformed JSON raises ParameterValidationError (not raw JSONDecodeError)
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ParameterValidationError, match="Malformed JSON"):
        RenderQueue.from_manifest(malformed)

    # Invalid format raises ParameterValidationError
    with pytest.raises(ParameterValidationError, match="Unsupported RenderJob.format"):
        RenderJob(script=tmp_path / "song.py", format="nope")

    # Non-finite target_lufs raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        RenderJob(script=tmp_path / "song.py", target_lufs=float("nan"))

    # Conflicting section + bars raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        RenderJob(script=tmp_path / "song.py", section="Chorus", bars="0:4")

    # RenderJobResult.to_dict preserves payload
    res = RenderJobResult(
        name="demo",
        script="demo.py",
        status="error",
        error="Script failed",
        payload={"error_code": "INVALID_ARGUMENT"},
    )
    assert res.to_dict()["payload"] == {"error_code": "INVALID_ARGUMENT"}

    # Multi-script vibewhl render pre-validates conflicting --section and --bars
    s1 = tmp_path / "s1.py"
    s2 = tmp_path / "s2.py"
    s1.write_text("x = 1\n", encoding="utf-8")
    s2.write_text("x = 2\n", encoding="utf-8")
    cli_res = runner.invoke(
        cli_app,
        ["render", str(s1), str(s2), "--section", "Intro", "--bars", "0:4", "--json"],
    )
    assert cli_res.exit_code == int(CLIExitCode.INVALID_ARGUMENT)
    err_data = json.loads(cli_res.stdout)
    assert err_data["error_code"] == "INVALID_ARGUMENT"


# ---------------------------------------------------------------------------
# G4: Preflight validation for delays, wildcards, clips, and control room
# ---------------------------------------------------------------------------


def test_g4_preflight_validation_delays_wildcards_clips_control_room() -> None:
    s = Session(bpm=120.0, bars=4.0, title="G4 Preflight")
    t1 = s.add_track("t1", _make_sine_buf(0.25))
    t1.delay_ms = float("nan")
    clip = AudioClip(source=_make_sine_buf(0.25), start_beat=0.0)
    clip.start_beat = -2.0
    clip.trim_start_sec = 0.5
    clip.trim_end_sec = 0.2
    clip.stretch_rate = 0.0
    s.add_track("t2", clips=[clip])
    s.set_control_room(enabled=True, dim_db=0.0)
    # Force non-finite dim_db bypassing __post_init__ to test preflight validator
    object.__setattr__(s.control_room, "dim_db", float("inf"))

    report = s.validate()
    codes = {i.code for i in report.issues}
    assert "invalid_channel_delay" in codes
    assert "invalid_audio_clip" in codes
    assert "invalid_control_room_dim_db" in codes
    clip_locs = {i.location for i in report.issues if i.code == "invalid_audio_clip"}
    assert any("start_beat" in loc for loc in clip_locs)
    assert any("trim_end_sec" in loc for loc in clip_locs)
    assert any("stretch_rate" in loc for loc in clip_locs)

    # Wildcard template validation in render plan
    s2 = Session(bpm=120.0, bars=1.0, title="G4 Wildcard")
    s2.add_track("t1", _make_sine_buf(0.25))
    dry_report = s2.render(
        "outputs/_unused",
        dry_run=True,
        variants=[MixVariant(name="v1", filename_template="$unknown_token.wav")],
        exports=[ExportConfig(format="wav", filename="$bogus.wav")],
    )
    assert not dry_report.ok
    wc_codes = {i.code for i in dry_report.errors}
    assert "invalid_wildcard_template" in wc_codes


# ---------------------------------------------------------------------------
# G5: Typed VibewhlError & eager validation in PR #200 modules
# ---------------------------------------------------------------------------


def test_g5_typed_errors_and_eager_validation() -> None:
    # stems.py
    with pytest.raises(ParameterValidationError):
        register_stem_backend("", lambda b, m: {})
    with pytest.raises(TypeValidationError):
        register_stem_backend("bad_fn", "not_callable")  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        get_stem_backend("nonexistent_backend_xyz")
    with pytest.raises(TypeValidationError):
        separate_stems("not_a_buffer")  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        separate_stems(_make_sine_buf(0.1), mode="9stem")  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        analyze_drum_transients(_make_sine_buf(0.1), bpm=0.0)

    # _session_monitor.py
    with pytest.raises(ParameterValidationError):
        ControlRoomConfig(dim_db=float("nan"))
    s = Session(bpm=120.0, bars=1.0)
    s.add_track("t1", _make_sine_buf(0.1))
    with pytest.raises(ParameterValidationError):
        s.compare_ab(_make_sine_buf(0.1), reference_name="missing_ref")

    # drum_replace.py
    with pytest.raises(TypeValidationError):
        replace_drums("not_a_buffer", DrumSynth(name="808"))  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        replace_drums(_make_sine_buf(0.1), DrumSynth(name="808"), dry_wet=2.0)
    with pytest.raises(ParameterValidationError):
        replace_drums(
            _make_sine_buf(0.1), DrumSynth(name="808"), classes=["invalid_cls"]
        )


# ---------------------------------------------------------------------------
# G7 & G8: CLI render --dry-run paths, error envelopes, guards, pagination & --compact
# ---------------------------------------------------------------------------


def test_g7_cli_dry_run_paths_corrupt_midi_and_mutating_guards(tmp_path: Path) -> None:
    # 1. Partial render --dry-run resolved_paths match partial filename (no stems)
    script = tmp_path / "song.py"
    script.write_text(
        "import numpy as np\n"
        "from vibewhl.assembly import Session\n"
        "from vibewhl.core.buffer import AudioBuffer, SAMPLE_RATE\n"
        "def build_session():\n"
        "    s = Session(bpm=120.0, bars=2.0)\n"
        "    t = np.arange(SAMPLE_RATE // 4, dtype=np.float32) / SAMPLE_RATE\n"
        "    sig = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)\n"
        "    s.add_track('bass', AudioBuffer(np.vstack([sig, sig])))\n"
        "    return s\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_partial"
    res_part = runner.invoke(
        cli_app,
        [
            "render",
            str(script),
            "-o",
            str(out_dir),
            "--bars",
            "0:1",
            "--tracks",
            "bass",
            "--format",
            "flac",
            "--dry-run",
            "--json",
            "--compact",
        ],
    )
    assert res_part.exit_code == 0, res_part.output
    lines = [ln for ln in res_part.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    data_part = json.loads(lines[0])
    assert data_part["resolved_paths"] == [str(out_dir / "mix_bars_0-1_bass.flac")]

    # 2. Standalone AudioBuffer --dry-run reports resolved_paths
    buf_script = tmp_path / "buf_script.py"
    buf_script.write_text(
        "import numpy as np\n"
        "from vibewhl.core.buffer import AudioBuffer\n"
        "buf = AudioBuffer(np.zeros((2, 4800), dtype=np.float32))\n",
        encoding="utf-8",
    )
    res_buf = runner.invoke(
        cli_app,
        [
            "render",
            str(buf_script),
            "-o",
            str(tmp_path / "buf_out"),
            "--dry-run",
            "--json",
        ],
    )
    assert res_buf.exit_code == 0, res_buf.output
    assert json.loads(res_buf.stdout)["resolved_paths"] == [
        str(tmp_path / "buf_out" / "mix.wav")
    ]

    # 3. Failed --dry-run emits standard CLIError envelope
    empty_script = tmp_path / "empty.py"
    empty_script.write_text("x = 42\n", encoding="utf-8")
    res_fail = runner.invoke(
        cli_app, ["render", str(empty_script), "--dry-run", "--json"]
    )
    assert res_fail.exit_code == int(CLIExitCode.INVALID_ARGUMENT)
    fail_data = json.loads(res_fail.stdout)
    assert fail_data["dry_run"] is True
    assert fail_data["ok"] is False
    assert fail_data["error_code"] == "VALIDATION_ERROR"
    assert fail_data["category"] == "validation"

    # 4. Corrupt MIDI in init --from is classified as CORRUPT_AUDIO
    bad_mid = tmp_path / "corrupt.mid"
    bad_mid.write_bytes(b"NOT_A_MIDI_FILE_BYTES")
    res_mid = runner.invoke(
        cli_app, ["init", str(tmp_path / "proj_mid"), "--from", str(bad_mid), "--json"]
    )
    assert res_mid.exit_code == int(CLIExitCode.CORRUPT_AUDIO)
    mid_err = json.loads(res_mid.stdout)
    assert mid_err["error_code"] == "CORRUPT_AUDIO"

    # 5. collect rejects invalid --type and relink rejects missing --search-dir
    res_bad_type = runner.invoke(
        cli_app,
        [
            "collect",
            str(script),
            "-o",
            str(tmp_path / "bundle"),
            "--type",
            "bogus",
            "--json",
        ],
    )
    assert res_bad_type.exit_code != 0

    bundle_dir = tmp_path / "bundle_ok"
    res_col = runner.invoke(
        cli_app, ["collect", str(script), "-o", str(bundle_dir), "--dry-run", "--json"]
    )
    assert res_col.exit_code == 0, res_col.output
    assert not (bundle_dir / "vibewhl.assets.json").exists()

    res_col_real = runner.invoke(
        cli_app, ["collect", str(script), "-o", str(bundle_dir), "--json"]
    )
    assert res_col_real.exit_code == 0, res_col_real.output
    # Second collect without --force fails with FILE_EXISTS
    res_col_dup = runner.invoke(
        cli_app, ["collect", str(script), "-o", str(bundle_dir), "--json"]
    )
    assert res_col_dup.exit_code != 0
    assert json.loads(res_col_dup.stdout)["error_code"] == "FILE_EXISTS"

    res_relink_bad = runner.invoke(
        cli_app,
        [
            "relink",
            str(bundle_dir),
            "--search-dir",
            str(tmp_path / "does_not_exist"),
            "--json",
        ],
    )
    assert res_relink_bad.exit_code != 0

    # 6. separate-stems & replace-drums --dry-run and --force overwrite guards
    wav_in = tmp_path / "drums.wav"
    _make_sine_buf(0.2, 100.0).save_wav(wav_in)
    stems_dir = tmp_path / "sep_stems"
    res_stems_dry = runner.invoke(
        cli_app,
        [
            "separate-stems",
            str(wav_in),
            "-o",
            str(stems_dir),
            "--mode",
            "2stem",
            "--dry-run",
            "--json",
            "--compact",
        ],
    )
    assert res_stems_dry.exit_code == 0, res_stems_dry.output
    assert not stems_dir.exists()

    out_drums = tmp_path / "out_drums.wav"
    out_drums.write_bytes(b"existing")
    res_dr_guard = runner.invoke(
        cli_app,
        ["replace-drums", str(wav_in), "-o", str(out_drums), "--json"],
    )
    assert res_dr_guard.exit_code != 0
    assert json.loads(res_dr_guard.stdout)["error_code"] == "FILE_EXISTS"


def test_g8_cli_discovery_json_dedup_pagination_fields_and_compact() -> None:
    # Default catalog --json emits compact summary fields; --fields without --full caps presets & deduplicates render_parameters
    res_cat = runner.invoke(
        cli_app,
        [
            "catalog",
            "--kind",
            "instruments",
            "--fields",
            "presets,preset_count,presets_truncated,render_parameters",
            "--json",
            "--compact",
        ],
    )
    assert res_cat.exit_code == 0, res_cat.output
    lines = [ln for ln in res_cat.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    cat_data = json.loads(lines[0])
    rds = cat_data["instruments"]["render_drumsynth"]
    assert rds["presets_truncated"] is True
    assert len(rds["presets"]) == 48
    assert rds["preset_count"] > 48
    assert rds["render_parameters"] == []

    # Paginated catalog emits pagination envelope
    res_cat_p = runner.invoke(
        cli_app,
        ["catalog", "--kind", "effects", "--limit", "3", "--offset", "1", "--json"],
    )
    assert res_cat_p.exit_code == 0, res_cat_p.output
    p_data = json.loads(res_cat_p.stdout)
    assert "pagination" in p_data
    assert p_data["pagination"]["effects"]["limit"] == 3
    assert p_data["pagination"]["effects"]["offset"] == 1
    assert p_data["pagination"]["effects"]["returned"] == 3
    assert p_data["pagination"]["effects"]["has_more"] is True

    # banks --fields + pagination + subcommand --compact
    res_b = runner.invoke(
        cli_app,
        [
            "banks",
            "--fields",
            "tier,license",
            "--limit",
            "2",
            "--offset",
            "0",
            "--json",
            "--compact",
        ],
    )
    assert res_b.exit_code == 0, res_b.output
    blines = [ln for ln in res_b.stdout.splitlines() if ln.strip()]
    assert len(blines) == 1
    b_data = json.loads(blines[0])
    assert b_data["pagination"]["returned"] == 2
    assert b_data["pagination"]["has_more"] is True
    for info in b_data["items"].values():
        assert set(info.keys()) == {"tier", "license"}


# ---------------------------------------------------------------------------
# G10: cabinet_ir, MultiZoneSampler, and BeatSlicer asset protocol integration
# ---------------------------------------------------------------------------


def test_g10_cabinet_ir_multizone_and_beatslicer_asset_protocol(tmp_path: Path) -> None:
    ir_dir = tmp_path / "irs"
    ir_dir.mkdir()
    ir_file = ir_dir / "cab_4x12.wav"
    _make_sine_buf(0.05, 800.0).save_wav(ir_file)

    # cabinet_ir resolves via asset_resolver_context search_dirs
    buf = _make_sine_buf(0.1, 220.0)
    with asset_resolver_context(search_dirs=[ir_dir]):
        processed = cabinet_ir(buf, ir_path="cab_4x12.wav")
    assert processed.num_samples == buf.num_samples

    # cabinet_ir raises typed AssetNotFoundError / CorruptAudioError (not raw LibsndfileError)
    with pytest.raises(AssetNotFoundError):
        cabinet_ir(buf, ir_path=str(tmp_path / "missing_ir.wav"))
    bad_ir = tmp_path / "bad_ir.wav"
    bad_ir.write_bytes(b"corrupt_wav_data")
    with pytest.raises(CorruptAudioError):
        cabinet_ir(buf, ir_path=str(bad_ir))

    # iter_fx_assets discovers cabinet_ir
    chain = FXChain().cabinet_ir(ir_path=str(ir_file))
    fx_refs = list(iter_fx_assets(chain, surface_prefix="track:gtr"))
    assert any(
        r.asset_type == "ir" and str(ir_file) in r.original_path for r in fx_refs
    )

    # MultiZoneSampler & BeatSlicer implement iter_assets and participate in collect_session_assets
    smp_file = tmp_path / "zone_hit.wav"
    _make_sine_buf(0.1, 330.0).save_wav(smp_file)
    mz = MultiZoneSampler([SampleZone(source=str(smp_file), root_note=60)])
    mz_refs = list(mz.iter_assets())
    assert len(mz_refs) == 1 and str(smp_file) in mz_refs[0].original_path

    bs = BeatSlicer(
        source=str(smp_file),
        num_slices=2,
        slice_fx={0: FXChain().cabinet_ir(ir_path=str(ir_file))},
    )
    bs_refs = list(bs.iter_assets())
    assert len(bs_refs) == 2
    assert {r.asset_type for r in bs_refs} == {"audio", "ir"}

    # Full Session asset collection discovers all three
    s = Session(bpm=120.0, bars=1.0)
    s.add_track("mz", mz, fx=FXChain().cabinet_ir(str(ir_file)))
    s.add_track("bs", bs)
    col = collect_session_assets(s, tmp_path / "portable_bundle")
    collected_origs = {c["original_path"] for c in col["collected"]}
    assert str(smp_file) in collected_origs
    assert str(ir_file) in collected_origs

    # Relink validates non-existent search_dir raises AssetNotFoundError
    with pytest.raises(AssetNotFoundError):
        relink_session_assets(tmp_path / "portable_bundle", [tmp_path / "no_such_dir"])
