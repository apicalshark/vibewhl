"""CLI tests for text/--json output, pagination, and command option contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl import cli
from vibewhl.assembly.catalog import effect_catalog, instrument_catalog
from vibewhl.assets import IR_REGISTRY
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.instruments.genres import GENRE_PALETTES

runner = CliRunner()


def test_banks_text_and_json(tmp_path: Path) -> None:
    res_text = runner.invoke(cli.app, ["banks", "--dir", str(tmp_path)])
    assert res_text.exit_code == 0, res_text.output
    assert "sf2:generaluser-gs" in res_text.output
    assert "ir:openair-york-minster" in res_text.output

    res_json = runner.invoke(cli.app, ["banks", "--dir", str(tmp_path), "--json"])
    assert res_json.exit_code == 0, res_json.output
    envelope = json.loads(res_json.output)
    assert envelope["ok"] is True
    data = envelope["items"]
    assert len(data) == 103

    required_fields = {"kind", "version", "cached", "license", "path"}
    for key, entry in data.items():
        assert required_fields.issubset(entry.keys()), (
            f"Missing fields for {key}: {entry}"
        )
        assert isinstance(entry["kind"], str)
        assert isinstance(entry["version"], str)
        assert isinstance(entry["cached"], bool)
        assert isinstance(entry["license"], str)
        assert isinstance(entry["path"], str)

    ir_keys = [k for k in data if k.startswith("ir:openair-")]
    assert len(ir_keys) == len(IR_REGISTRY) == 8
    for ir_key in ir_keys:
        assert data[ir_key]["kind"] == "ir"


def test_genres_text_and_json() -> None:
    res_text = runner.invoke(cli.app, ["genres"])
    assert res_text.exit_code == 0, res_text.output
    assert "orchestral" in res_text.output
    assert "LUFS" in res_text.output

    res_json = runner.invoke(cli.app, ["genres", "--json"])
    assert res_json.exit_code == 0, res_json.output
    envelope = json.loads(res_json.output)
    assert envelope["ok"] is True
    data = envelope["items"]
    assert set(data.keys()) == set(GENRE_PALETTES.keys())
    for name, palette in data.items():
        expected = GENRE_PALETTES[name]
        assert palette["name"] == expected.name
        assert palette["description"] == expected.description
        assert palette["sfz_banks"] == list(expected.sfz_banks)
        assert palette["synths"] == list(expected.synths)
        assert palette["default_groove"] == expected.default_groove
        assert palette["reverb_preset"] == expected.reverb_preset
        assert palette["target_lufs"] == expected.target_lufs
        assert palette["target_lra_range"] == list(expected.target_lra_range)


def test_fetch_assets_ir_and_sfz_do_not_download_default_sf2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_ensure_ir(
        name: str, *, cache_dir: Path | None = None, force: bool = False
    ) -> Path:
        calls.append(("ir", name))
        p = tmp_path / "irs" / f"{name}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFF" + b"\x00" * 100)
        return p

    def fake_ensure_sfz(
        name: str, *, cache_dir: Path | None = None, force: bool = False
    ) -> Path:
        calls.append(("sfz", name))
        d = tmp_path / "sfz" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "patch1.sfz").write_text("<region> sample=a.wav\n", encoding="utf-8")
        return d

    def fake_ensure_sf2(
        name: str, *, cache_dir: Path | None = None, force: bool = False
    ) -> Path:
        calls.append(("sf2", name))
        p = tmp_path / "soundfonts" / f"{name}.sf2"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"SF2" + b"\x00" * 200)
        return p

    monkeypatch.setattr(cli, "ensure_ir", fake_ensure_ir)
    monkeypatch.setattr(cli, "ensure_sfz_bank", fake_ensure_sfz)
    monkeypatch.setattr(cli, "ensure_soundfont", fake_ensure_sf2)

    # --ir alone invokes ensure_ir without ensure_soundfont
    res_ir = runner.invoke(
        cli.app, ["fetch-assets", "--ir", "openair-york-minster", "--json"]
    )
    assert res_ir.exit_code == 0, res_ir.output
    data_ir = json.loads(res_ir.output)
    assert calls == [("ir", "openair-york-minster")]
    assert "ir" in data_ir and "soundfont" not in data_ir
    assert data_ir["ir"]["name"] == "openair-york-minster"
    assert data_ir["ir"]["path"].endswith("openair-york-minster.wav")
    assert data_ir["ir"]["size_bytes"] == 104

    # --sfz alone invokes ensure_sfz_bank without ensure_soundfont
    calls.clear()
    res_sfz = runner.invoke(cli.app, ["fetch-assets", "--sfz", "sso", "--json"])
    assert res_sfz.exit_code == 0, res_sfz.output
    data_sfz = json.loads(res_sfz.output)
    assert calls == [("sfz", "sso")]
    assert "sfz" in data_sfz and "soundfont" not in data_sfz
    assert data_sfz["sfz"]["name"] == "sso"
    assert data_sfz["sfz"]["sfz_patch_count"] == 1


def test_fetch_genre_text_and_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_ensure_genre_banks(
        genre: str,
        *,
        cache_dir: Path | None = None,
        force: bool = False,
    ) -> dict[str, Path]:
        pal = GENRE_PALETTES[genre]
        return {bank: tmp_path / "sfz" / bank for bank in pal.sfz_banks}

    monkeypatch.setattr(cli, "ensure_genre_banks", fake_ensure_genre_banks)

    res_text = runner.invoke(cli.app, ["fetch-genre", "orchestral"])
    assert res_text.exit_code == 0, res_text.output
    assert "Ready genre 'orchestral'" in res_text.output

    res_json = runner.invoke(cli.app, ["fetch-genre", "orchestral", "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["genre"] == "orchestral"
    assert data["palette"]["name"] == "orchestral"
    assert set(data["banks"].keys()) == set(GENRE_PALETTES["orchestral"].sfz_banks)
    assert all(isinstance(v, str) for v in data["banks"].values())

    res_bad = runner.invoke(cli.app, ["fetch-genre", "no_such_genre", "--json"])
    assert res_bad.exit_code != 0
    assert "Unknown genre" in res_bad.output


def test_sounds_text_and_json_pagination() -> None:
    # Default text summary preserved
    res_summary = runner.invoke(cli.app, ["sounds"])
    assert res_summary.exit_code == 0, res_summary.output
    assert "Synths (" in res_summary.output
    assert "Bundled Sounds (" in res_summary.output

    # Text filtered mode preserved
    res_text_cat = runner.invoke(
        cli.app, ["sounds", "--category", "drumsynth", "--limit", "5"]
    )
    assert res_text_cat.exit_code == 0, res_text_cat.output
    assert "Sample matches (764 total, showing up to 5):" in res_text_cat.output

    # JSON drumsynth pagination: final page (offset 600, limit 200 -> 164 items)
    res_last = runner.invoke(
        cli.app,
        [
            "sounds",
            "--category",
            "drumsynth",
            "--limit",
            "200",
            "--offset",
            "600",
            "--json",
        ],
    )
    assert res_last.exit_code == 0, res_last.output
    data_last = json.loads(res_last.output)
    assert data_last["total"] == 764
    assert data_last["offset"] == 600
    assert data_last["limit"] == 200
    assert data_last["has_more"] is False
    assert len(data_last["items"]) == 164
    for item in data_last["items"]:
        assert {"id", "name", "category", "kind", "tags"} == set(item.keys())
        assert item["category"] == "drumsynth"
        assert isinstance(item["tags"], list)

    # JSON drumsynth middle page: has_more is True
    res_mid = runner.invoke(
        cli.app,
        [
            "sounds",
            "--category",
            "drumsynth",
            "--limit",
            "200",
            "--offset",
            "200",
            "--json",
        ],
    )
    assert res_mid.exit_code == 0, res_mid.output
    data_mid = json.loads(res_mid.output)
    assert data_mid["total"] == 764
    assert data_mid["has_more"] is True
    assert len(data_mid["items"]) == 200

    # Paginate all 1,014 bundled samples without query/category
    seen_ids: list[str] = []
    offset = 0
    while True:
        res_page = runner.invoke(
            cli.app,
            ["sounds", "--limit", "200", "--offset", str(offset), "--json"],
        )
        assert res_page.exit_code == 0, res_page.output
        page = json.loads(res_page.output)
        assert page["total"] == 1014
        if offset == 0:
            assert "synths" in page
            assert "kits" in page
            assert "wavetables" in page
            assert "categories" in page
        seen_ids.extend(item["id"] for item in page["items"])
        if not page["has_more"]:
            break
        offset += page["limit"]
    assert len(seen_ids) == 1014
    assert len(set(seen_ids)) == 1014

    # Negative offset rejected
    res_neg = runner.invoke(cli.app, ["sounds", "--offset", "-1", "--json"])
    assert res_neg.exit_code == 2


def test_catalog_text_full_kind_and_json() -> None:
    # Default concise text output preserved
    res_text = runner.invoke(cli.app, ["catalog"])
    assert res_text.exit_code == 0, res_text.output
    assert f"Instruments ({len(instrument_catalog())}):" in res_text.output
    assert f"Effects ({len(effect_catalog())}):" in res_text.output
    assert "more)" in res_text.output

    # --full text mode shows untruncated presets and parameter details
    res_full = runner.invoke(cli.app, ["catalog", "--full", "--kind", "instruments"])
    assert res_full.exit_code == 0, res_full.output
    assert f"Instruments ({len(instrument_catalog())}):" in res_full.output
    assert "Effects (" not in res_full.output
    assert "more)" not in res_full.output
    assert "parameters:" in res_full.output

    # --kind effects filters to effects only
    res_fx = runner.invoke(cli.app, ["catalog", "--kind", "effects", "--json"])
    assert res_fx.exit_code == 0, res_fx.output
    data_fx = json.loads(res_fx.output)
    assert data_fx["instruments"] == {}
    assert len(data_fx["effects"]) == len(effect_catalog())

    # Invalid --kind exits non-zero
    res_bad_kind = runner.invoke(cli.app, ["catalog", "--kind", "bogus"])
    assert res_bad_kind.exit_code == 2
    assert "Invalid --kind" in res_bad_kind.output

    # Full JSON output (--full) matches live instrument_catalog() and effect_catalog()
    res_json = runner.invoke(cli.app, ["catalog", "--full", "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["instruments"] == json.loads(json.dumps(instrument_catalog()))
    assert data["effects"] == json.loads(json.dumps(effect_catalog()))

    assert len(data["instruments"]) == len(instrument_catalog())
    assert len(data["instruments"]) >= 10
    total_presets = sum(
        len(entry.get("presets", [])) for entry in data["instruments"].values()
    )
    assert total_presets >= 190

    assert len(data["effects"]) == len(effect_catalog())
    assert len(data["effects"]) >= 62
    for name, effect in data["effects"].items():
        assert effect["description"].strip(), f"Effect '{name}' has empty description"

    all_params: list[dict[str, Any]] = []
    for entry in data["instruments"].values():
        all_params.extend(entry.get("parameters", []))
        all_params.extend(entry.get("render_parameters", []))
    for entry in data["effects"].values():
        all_params.extend(entry.get("parameters", []))
    assert len(all_params) >= 440
    for p in all_params:
        assert {"name", "annotation", "default", "required", "choices"}.issubset(
            p.keys()
        )


def test_analyze_text_and_json_backward_compat(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sine = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    AudioBuffer(np.stack([sine, sine])).save_wav(wav_path)

    res_text = runner.invoke(cli.app, ["analyze", str(wav_path)])
    assert res_text.exit_code == 0, res_text.output
    assert "Audio Analysis" in res_text.output

    res_json = runner.invoke(cli.app, ["analyze", str(wav_path), "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["sample_rate"] == SAMPLE_RATE
    assert "integrated_lufs" in data
    assert "true_peak_dbtp" in data

    res_missing = runner.invoke(
        cli.app, ["analyze", str(tmp_path / "missing.wav"), "--json"]
    )
    assert res_missing.exit_code == 3
    assert "file not found" in res_missing.output.lower()


def test_all_registered_cli_commands_expose_ctx_and_json_option() -> None:
    import inspect

    import typer

    commands = cli.app.registered_commands
    assert len(commands) == 46
    for cmd_info in commands:
        fn = cmd_info.callback
        assert fn is not None
        sig = inspect.signature(fn)
        assert "ctx" in sig.parameters, f"Command {fn.__name__} missing ctx parameter"
        assert "json_out" in sig.parameters, (
            f"Command {fn.__name__} missing json_out parameter"
        )
        json_param = sig.parameters["json_out"]
        # Verify --json is declared in the Annotated OptionInfo metadata
        from typing import get_args, get_type_hints

        resolved_hint = get_type_hints(fn, include_extras=True).get(
            "json_out", json_param.annotation
        )
        has_json_opt = any(
            isinstance(meta, typer.models.OptionInfo)
            and (meta.default == "--json" or "--json" in (meta.param_decls or ()))
            for meta in get_args(resolved_hint)[1:]
        )
        assert (
            has_json_opt
            or "--json" in str(json_param.annotation)
            or isinstance(json_param.default, typer.models.OptionInfo)
        ), f"Command {fn.__name__} json_out parameter does not expose --json"


def test_render_interactive_mode_preserves_script_stdout(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj_sfx_text"
    init_res = runner.invoke(cli.app, ["init", str(proj_dir), "--template", "sfx"])
    assert init_res.exit_code == 0, init_res.output
    script = proj_dir / "song.py"

    render_res = runner.invoke(cli.app, ["render", str(script)])
    assert render_res.exit_code == 0, render_res.output
    assert "Mastered mix:" in render_res.stdout
    assert "Render complete (1 bundle(s)):" in render_res.stdout


def test_task6_render_missing_script_json_stderr_and_ok_envelope(
    tmp_path: Path,
) -> None:
    # 1. Missing single script exits with FILE_NOT_FOUND (code 3) and ok=False.
    missing = tmp_path / "does_not_exist.py"
    res_missing = runner.invoke(cli.app, ["render", str(missing), "--json"])
    assert res_missing.exit_code == int(cli.CLIExitCode.FILE_NOT_FOUND)
    err_payload = json.loads(res_missing.stdout)
    assert err_payload["ok"] is False
    assert err_payload["error_code"] == "FILE_NOT_FOUND"

    # 2. render --json keeps script print() in script_stdout and does not pollute stderr.
    script = tmp_path / "noisy_render.py"
    script.write_text(
        "import numpy as np\n"
        "from vibewhl.core.buffer import AudioBuffer\n"
        "print('hello from script stdout')\n"
        "audio = AudioBuffer(np.zeros((2, 4800), dtype=np.float32), sample_rate=48000)\n",
        encoding="utf-8",
    )
    out_wav = tmp_path / "out.wav"
    res_render = runner.invoke(
        cli.app, ["render", str(script), "-o", str(out_wav), "--json"]
    )
    assert res_render.exit_code == 0, res_render.output
    render_payload = json.loads(res_render.stdout)
    assert render_payload["ok"] is True
    assert "hello from script stdout" in render_payload.get("script_stdout", "")
    assert "hello from script stdout" not in (res_render.stderr or "")

    # 3. analyze --json emits ok=True on stdout while -o report.json stays unwrapped for --compare.
    rep_file = tmp_path / "baseline_report.json"
    res_an = runner.invoke(
        cli.app, ["analyze", str(out_wav), "--json", "-o", str(rep_file)]
    )
    assert res_an.exit_code == 0, res_an.output
    an_stdout = json.loads(res_an.stdout)
    assert an_stdout["ok"] is True
    saved_report = json.loads(rep_file.read_text(encoding="utf-8"))
    assert "ok" not in saved_report

    res_cmp = runner.invoke(
        cli.app, ["analyze", str(out_wav), "--compare", str(rep_file), "--json"]
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    cmp_payload = json.loads(res_cmp.stdout)
    assert cmp_payload["ok"] is True

    # 4. Corrupt audio file exits with CORRUPT_AUDIO (code 4) and ok=False.
    corrupt_mp3 = tmp_path / "corrupt.mp3"
    corrupt_mp3.write_bytes(b"not valid mp3 audio data at all" * 10)
    res_corrupt = runner.invoke(cli.app, ["analyze", str(corrupt_mp3), "--json"])
    assert res_corrupt.exit_code == int(cli.CLIExitCode.CORRUPT_AUDIO)
    corrupt_payload = json.loads(res_corrupt.stdout)
    assert corrupt_payload["ok"] is False
    assert corrupt_payload["error_code"] == "CORRUPT_AUDIO"


def test_task8_serialization_finite_guards_and_workflow_cli_commands(
    tmp_path: Path,
) -> None:
    import math

    import numpy as np

    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.pattern import CCEvent, Pattern, PitchBendEvent
    from vibewhl.core.reverse_engineer import mrstft_mel_loss, stereo_metrics
    from vibewhl.core.stems import DrumHit, DrumTransientAnalysis, StemSeparationResult
    from vibewhl.core.warp import WarpMarker
    from vibewhl.theory.events import NoteEvent
    from vibewhl.theory.groove import GrooveTemplate

    # 1. Dataclass to_dict / from_dict / to_json round-trips
    hit = DrumHit(
        time_sec=0.5,
        beat=1.0,
        sample_index=24000,
        peak_db=-3.0,
        velocity=110,
        drum_class="kick",
        midi_note=36,
        spectral_centroid_hz=95.0,
    )
    assert DrumHit.from_dict(json.loads(hit.to_json())) == hit

    dta = DrumTransientAnalysis(
        hits=[hit], bpm=120.0, sample_rate=48000, duration_sec=2.0
    )
    assert DrumTransientAnalysis.from_dict(json.loads(dta.to_json())) == dta

    wm = WarpMarker(source_sec=1.25, dest_beat=2.5)
    assert WarpMarker.from_dict(json.loads(wm.to_json())) == wm

    pat = Pattern(
        name="lead",
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        cc_events=[CCEvent(controller=74, value=64, beat=0.5)],
        pitch_bends=[PitchBendEvent(semitones=1.0, beat=0.25)],
        length_beats=4.0,
        tracks={
            "alt": [
                NoteEvent(pitch=64, start_beat=1.0, duration_beats=0.5, velocity=90)
            ]
        },
    )
    pat_rt = Pattern.from_dict(json.loads(pat.to_json()))
    assert pat_rt == pat

    gt = GrooveTemplate(
        name="custom",
        swing_16th=0.12,
        timing_offsets_beats=(0.0, 0.02),
        velocity_scales=(1.0, 0.9),
    )
    assert GrooveTemplate.from_dict(json.loads(gt.to_json())) == gt

    buf = AudioBuffer(np.zeros((2, 4800), dtype=np.float32), sample_rate=48000)
    ssr = StemSeparationResult(
        stems={"drums": buf, "bass": buf},
        mode="2stem",
        backend="spectral",
        sample_rate=48000,
    )
    ssr_dict = json.loads(ssr.to_json())
    assert ssr_dict["mode"] == "2stem"
    assert ssr_dict["stems"]["drums"]["num_samples"] == 4800
    assert "data" not in ssr_dict["stems"]["drums"]

    # 2. Finite guards in mrstft_mel_loss, stereo_metrics, and _emit_json(allow_nan=False)
    bad_arr = np.full((2, 2048), np.nan, dtype=np.float32)
    bad_arr[0, :10] = np.inf
    bad_arr[1, :10] = -np.inf
    loss = mrstft_mel_loss(bad_arr, bad_arr)
    assert all(math.isfinite(v) for v in loss.values())
    sm = stereo_metrics(bad_arr)
    assert all(math.isfinite(v) for v in sm.values())

    with pytest.raises(ValueError):
        cli._emit_json({"bad": float("nan")})

    # 3. Four new thin CLI workflow commands: transcribe, extract-groove, warp, reverse-engineer
    t = np.linspace(0.0, 0.5, 24000, endpoint=False, dtype=np.float32)
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_in = tmp_path / "tone.wav"
    AudioBuffer(np.vstack([tone, tone]), sample_rate=48000).save_wav(wav_in)

    # Dry-run checks for all 4 commands
    for cmd_args in (
        [
            "transcribe",
            str(wav_in),
            str(tmp_path / "tr_dry.json"),
            "--dry-run",
            "--json",
            "--compact",
        ],
        ["extract-groove", str(wav_in), "--dry-run", "--json", "--compact"],
        [
            "warp",
            str(wav_in),
            "-o",
            str(tmp_path / "warped.wav"),
            "--source-bpm",
            "120",
            "--target-bpm",
            "128",
            "--dry-run",
            "--json",
            "--compact",
        ],
        ["reverse-engineer", str(wav_in), "--dry-run", "--json", "--compact"],
    ):
        res = runner.invoke(cli.app, cmd_args)
        assert res.exit_code == 0, f"{cmd_args}: {res.output}"
        d = json.loads(res.stdout)
        assert d["ok"] is True
        assert d["dry_run"] is True

    # Real execution for extract-groove, warp, reverse-engineer, transcribe
    groove_out = tmp_path / "groove.json"
    res_g = runner.invoke(
        cli.app,
        ["extract-groove", str(wav_in), "-o", str(groove_out), "--json", "--compact"],
    )
    assert res_g.exit_code == 0, res_g.output
    assert json.loads(res_g.stdout)["ok"] is True
    assert groove_out.exists()

    # Existing output without --force exits with FILE_EXISTS error envelope
    res_g_exists = runner.invoke(
        cli.app,
        ["extract-groove", str(wav_in), "-o", str(groove_out), "--json"],
    )
    assert res_g_exists.exit_code != 0
    g_exists_payload = json.loads(res_g_exists.stdout)
    assert g_exists_payload["ok"] is False
    assert g_exists_payload["error_code"] == "FILE_EXISTS"

    warp_out = tmp_path / "warped.wav"
    res_w = runner.invoke(
        cli.app,
        [
            "warp",
            str(wav_in),
            "-o",
            str(warp_out),
            "--source-bpm",
            "120",
            "--target-bpm",
            "130",
            "--json",
        ],
    )
    assert res_w.exit_code == 0, res_w.output
    assert json.loads(res_w.stdout)["ok"] is True
    assert warp_out.exists()

    res_re = runner.invoke(cli.app, ["reverse-engineer", str(wav_in), "--json"])
    assert res_re.exit_code == 0, res_re.output
    re_data = json.loads(res_re.stdout)
    assert re_data["ok"] is True
    assert "stereo" in re_data

    tr_out = tmp_path / "transcribed.json"
    res_tr = runner.invoke(
        cli.app,
        ["transcribe", str(wav_in), str(tr_out), "--mode", "drums", "--json"],
    )
    assert res_tr.exit_code == 0, res_tr.output
    assert json.loads(res_tr.stdout)["ok"] is True
    assert tr_out.exists()
