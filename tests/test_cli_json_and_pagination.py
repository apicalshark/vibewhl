"""Comprehensive CLI tests for all eight vibewhl commands (text and --json modes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl import cli
from vibewhl.assembly.catalog import effect_catalog, instrument_catalog
from vibewhl.assets import DEFAULT_SOUNDFONT, IR_REGISTRY
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.instruments.genres import GENRE_PALETTES

runner = CliRunner()


def test_doctor_text_and_json() -> None:
    res_text = runner.invoke(cli.app, ["doctor"])
    assert res_text.exit_code == 0, res_text.output
    assert "Python" in res_text.output
    assert "48000 Hz" in res_text.output
    assert "DawDreamer" in res_text.output

    res_json = runner.invoke(cli.app, ["doctor", "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["ok"] is True
    by_name = {c["name"]: c for c in data["checks"]}
    assert by_name["DawDreamer"]["status"] == "ok"
    assert by_name["Pedalboard"]["status"] == "ok"
    assert by_name["Soundbanks"]["status"] == "ok"
    assert "ffmpeg" in data


def test_banks_text_and_json(tmp_path: Path) -> None:
    res_text = runner.invoke(cli.app, ["banks", "--dir", str(tmp_path)])
    assert res_text.exit_code == 0, res_text.output
    assert "sf2:generaluser-gs" in res_text.output
    assert "ir:openair-york-minster" in res_text.output

    res_json = runner.invoke(cli.app, ["banks", "--dir", str(tmp_path), "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert len(data) == 102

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
    data = json.loads(res_json.output)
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

    # No asset options defaults to DEFAULT_SOUNDFONT (text mode)
    calls.clear()
    res_default = runner.invoke(cli.app, ["fetch-assets"])
    assert res_default.exit_code == 0, res_default.output
    assert calls == [("sf2", DEFAULT_SOUNDFONT)]
    assert f"Ready SF2 '{DEFAULT_SOUNDFONT}'" in res_default.output

    # Text mode with --ir
    calls.clear()
    res_ir_text = runner.invoke(
        cli.app, ["fetch-assets", "--ir", "openair-york-minster"]
    )
    assert res_ir_text.exit_code == 0, res_ir_text.output
    assert calls == [("ir", "openair-york-minster")]
    assert "Ready IR 'openair-york-minster'" in res_ir_text.output


def test_fetch_assets_invalid_ir_exits_nonzero() -> None:
    res = runner.invoke(
        cli.app, ["fetch-assets", "--ir", "nonexistent-ir-xyz", "--json"]
    )
    assert res.exit_code != 0
    assert "Unknown OpenAIR IR" in res.output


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
    assert len(commands) == 18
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
        annotation_str = str(json_param.annotation)
        assert "--json" in annotation_str or isinstance(
            json_param.default, typer.models.OptionInfo
        ), f"Command {fn.__name__} json_out parameter does not expose --json"


@pytest.mark.parametrize("template", ["house", "ambient", "sfx"])
def test_init_templates_render_json_isolates_stdout(
    tmp_path: Path, template: str
) -> None:
    proj_dir = tmp_path / f"proj_{template}"
    init_res = runner.invoke(
        cli.app, ["init", str(proj_dir), "--template", template, "--json"]
    )
    assert init_res.exit_code == 0, init_res.output
    init_data = json.loads(init_res.stdout)
    script = Path(init_data["script_path"])
    assert script.is_file()

    render_res = runner.invoke(cli.app, ["render", str(script), "--json"])
    assert render_res.exit_code == 0, render_res.output
    data = json.loads(render_res.stdout)
    assert data["script"] == str(script)
    assert data["format"] == "wav"
    assert len(data["bundles"]) == 1
    bundle = data["bundles"][0]
    assert bundle["format"] == "wav"
    assert Path(bundle["mix_path"]).is_file()
    assert bundle["exports"]["wav"] == bundle["mix_path"]
    assert "Mastered mix:" in render_res.stderr
    assert render_res.stdout.lstrip().startswith("{")
    assert "Mastered mix:" in data.get("script_stdout", "")


def test_render_interactive_mode_preserves_script_stdout(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj_sfx_text"
    init_res = runner.invoke(cli.app, ["init", str(proj_dir), "--template", "sfx"])
    assert init_res.exit_code == 0, init_res.output
    script = proj_dir / "song.py"

    render_res = runner.invoke(cli.app, ["render", str(script)])
    assert render_res.exit_code == 0, render_res.output
    assert "Mastered mix:" in render_res.stdout
    assert "Render complete (1 bundle(s)):" in render_res.stdout


def test_render_multi_format_without_ffmpeg_and_invalid_format(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from vibewhl.core.export import ExportFormat

    script = tmp_path / "song.py"
    script.write_text(
        "import numpy as np\n"
        "from vibewhl import AudioBuffer, SAMPLE_RATE, Session\n"
        "def build_session() -> Session:\n"
        "    s = Session(bpm=120.0, bars=0.25, title='Multi-Format Test')\n"
        "    t = np.arange(SAMPLE_RATE // 2, dtype=np.float32) / SAMPLE_RATE\n"
        "    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)\n"
        "    s.add_track('tone', AudioBuffer(np.vstack([tone, tone])))\n"
        "    return s\n",
        encoding="utf-8",
    )

    # Prove native formats do not require ffmpeg
    monkeypatch.setattr(cli.shutil, "which", lambda _cmd: None)

    for fmt in ("wav", "flac", "mp3", "ogg", "aiff"):
        out_dir = tmp_path / f"out_{fmt}"
        res = runner.invoke(
            cli.app,
            ["render", str(script), "-o", str(out_dir), "--format", fmt, "--json"],
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["format"] == fmt
        assert len(data["bundles"]) == 1
        bundle = data["bundles"][0]
        assert bundle["format"] == fmt
        assert fmt in bundle["exports"]
        exported_path = Path(bundle["exports"][fmt])
        assert exported_path.is_file()
        assert exported_path.suffix == f".{fmt}"
        assert Path(bundle["mix_path"]).is_file()

    # Single-file output infers format from extension without leaving stray mix.wav
    single_out_dir = tmp_path / "single_flac"
    single_flac = single_out_dir / "custom.flac"
    res_single = runner.invoke(
        cli.app, ["render", str(script), "-o", str(single_flac), "--json"]
    )
    assert res_single.exit_code == 0, res_single.output
    single_data = json.loads(res_single.stdout)
    assert single_data["format"] == "flac"
    assert single_flac.is_file()
    assert list(single_out_dir.iterdir()) == [single_flac]

    # Invalid format exits with INVALID_ARGUMENT (2) and lists all 6 ExportFormat values
    res_invalid = runner.invoke(
        cli.app, ["render", str(script), "--format", "invalid", "--json"]
    )
    assert res_invalid.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    err_payload = json.loads(res_invalid.stdout)
    assert err_payload["error_code"] == "INVALID_ARGUMENT"
    assert err_payload["valid_values"] == [f.value for f in ExportFormat]

    # Standalone AudioBuffer script supports multi-format export
    buf_script = tmp_path / "buf_only.py"
    buf_script.write_text(
        "import numpy as np\n"
        "from vibewhl.core.buffer import AudioBuffer\n"
        "print('building buffer')\n"
        "buf = AudioBuffer(np.zeros((2, 4800), dtype=np.float32))\n",
        encoding="utf-8",
    )
    buf_out_dir = tmp_path / "buf_flac"
    res_buf = runner.invoke(
        cli.app,
        [
            "render",
            str(buf_script),
            "-o",
            str(buf_out_dir),
            "--format",
            "flac",
            "--json",
        ],
    )
    assert res_buf.exit_code == 0, res_buf.output
    buf_data = json.loads(res_buf.stdout)
    assert buf_data["format"] == "flac"
    assert Path(buf_data["path"]).is_file()
    assert Path(buf_data["path"]).suffix == ".flac"
    assert buf_data["exports"] == {"flac": buf_data["path"]}
    assert "building buffer" in res_buf.stderr
