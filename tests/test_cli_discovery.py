"""Tests for CLI discovery commands (`sounds`, `catalog`, `banks`) and effect docstrings."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from vibewhl.assembly.catalog import (
    effect_catalog,
    export_catalog,
    instrument_catalog,
    midi_fx_catalog,
)
from vibewhl.cli import app

_PEDALBOARD_EFFECTS = (
    "highpass",
    "lowpass",
    "peak_eq",
    "low_shelf",
    "high_shelf",
    "compressor",
    "chorus",
    "delay",
    "reverb",
    "distortion",
    "gain",
    "pitch_shift",
)


def test_every_effect_catalog_entry_has_non_empty_description() -> None:
    effects = effect_catalog()
    assert effects, "effect_catalog() should not be empty"
    blank = [
        name
        for name, entry in effects.items()
        if not (entry.get("description") or "").strip()
    ]
    assert blank == [], f"Effects missing descriptions: {blank}"
    for name in _PEDALBOARD_EFFECTS:
        assert name in effects
        assert effects[name]["description"].strip()


def test_cli_catalog_descriptions_and_clean_empty_presets() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["catalog"])
    assert res.exit_code == 0, res.output

    # SampleInstrument and BeatSlicer have empty presets and must not show trailing '| presets:'.
    for line in res.output.splitlines():
        if "SampleInstrument" in line or "BeatSlicer" in line:
            assert "| presets:" not in line, f"Unexpected presets suffix: {line}"

    # All 12 Pedalboard stages must appear with non-empty descriptions.
    effects = effect_catalog()
    for name in _PEDALBOARD_EFFECTS:
        desc = effects[name]["description"]
        assert desc in res.output, f"Missing description for {name}: {desc}"


def test_cli_catalog_json() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["catalog", "--json", "--full"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["ok"] is True
    assert set(data.keys()) == {
        "ok",
        "instruments",
        "effects",
        "midi_fx",
        "modulators",
        "export",
        "subsystems",
    }
    assert data["instruments"] == json.loads(json.dumps(instrument_catalog()))
    assert data["effects"] == json.loads(json.dumps(effect_catalog()))
    assert data["midi_fx"] == json.loads(json.dumps(midi_fx_catalog()))
    assert data["export"] == json.loads(json.dumps(export_catalog()))

    res_q = runner.invoke(app, ["catalog", "reverb", "--json", "--full"])
    assert res_q.exit_code == 0, res_q.output
    data_q = json.loads(res_q.output)
    assert data_q["instruments"] == json.loads(json.dumps(instrument_catalog("reverb")))
    assert data_q["effects"] == json.loads(json.dumps(effect_catalog("reverb")))
    assert data_q["midi_fx"] == json.loads(json.dumps(midi_fx_catalog("reverb")))
    assert data_q["export"] == json.loads(json.dumps(export_catalog("reverb")))


def test_cli_sounds_query_filters_all_families() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["sounds", "--query", "supersaw"])
    assert res.exit_code == 0, res.output
    for synth_name in (
        "supersaw",
        "hyper_supersaw",
        "kawaii_supersaw",
        "lynx_supersaw",
    ):
        assert synth_name in res.output
    assert "instruments/supersaw_lead" in res.output
    assert "Synths (4):" in res.output
    assert "vibewhl Procedural Kits (" in res.output
    assert "Bundled Wavetables (" in res.output
    assert "Sample matches (" in res.output


def test_cli_sounds_categories_and_invalid_category() -> None:
    runner = CliRunner()

    res_synths = runner.invoke(
        app, ["sounds", "--category", "synths", "--query", "supersaw"]
    )
    assert res_synths.exit_code == 0, res_synths.output
    assert "Synths (4):" in res_synths.output
    assert "Sample matches" not in res_synths.output

    res_kits = runner.invoke(app, ["sounds", "--category", "kits", "--query", "808"])
    assert res_kits.exit_code == 0, res_kits.output
    assert "vibewhl Procedural Kits (" in res_kits.output
    assert "b-808-clean" in res_kits.output

    res_wt = runner.invoke(app, ["sounds", "--category", "wavetables"])
    assert res_wt.exit_code == 0, res_wt.output
    assert "Bundled Wavetables (4):" in res_wt.output
    assert "moog" in res_wt.output

    res_bad = runner.invoke(app, ["sounds", "--category", "nonexistent"])
    assert res_bad.exit_code == 2
    err_text = (
        res_bad.stderr
        if hasattr(res_bad, "stderr") and res_bad.stderr
        else res_bad.output
    )
    assert "nonexistent" in err_text
    assert "synths" in err_text
    assert "kits" in err_text
    assert "wavetables" in err_text
    assert "drums" in err_text


def test_cli_sounds_default_and_json() -> None:
    runner = CliRunner()
    res_default = runner.invoke(app, ["sounds"])
    assert res_default.exit_code == 0, res_default.output
    assert "Synths (" in res_default.output
    assert "vibewhl Procedural Kits (" in res_default.output
    assert "Bundled Wavetables (" in res_default.output
    assert "Bundled Sounds (" in res_default.output

    res_json = runner.invoke(app, ["sounds", "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert "supersaw" in data["synths"]
    assert "b-808-clean" in data["kits"]
    assert "moog" in data["wavetables"]
    assert data["total"] > 0
    assert "categories" in data

    res_q_json = runner.invoke(app, ["sounds", "--query", "supersaw", "--json"])
    assert res_q_json.exit_code == 0, res_q_json.output
    q_data = json.loads(res_q_json.output)
    assert set(q_data["synths"]) == {
        "supersaw",
        "hyper_supersaw",
        "kawaii_supersaw",
        "lynx_supersaw",
    }
    assert any(s["id"] == "instruments/supersaw_lead" for s in q_data["items"])


def test_cli_banks_filters_json_and_errors(tmp_path: Path) -> None:
    runner = CliRunner()

    # --kind sf2
    res_sf2 = runner.invoke(
        app, ["banks", "--dir", str(tmp_path), "--kind", "sf2", "--json"]
    )
    assert res_sf2.exit_code == 0, res_sf2.output
    sf2_envelope = json.loads(res_sf2.output)
    assert sf2_envelope["ok"] is True
    sf2_data = sf2_envelope["items"]
    assert sf2_data
    assert all(k.startswith("sf2:") for k in sf2_data)

    # --kind sfz excludes starter-sfz
    res_sfz = runner.invoke(
        app, ["banks", "--dir", str(tmp_path), "--kind", "sfz", "--json"]
    )
    assert res_sfz.exit_code == 0, res_sfz.output
    sfz_data = json.loads(res_sfz.output)["items"]
    assert sfz_data
    assert all(k.startswith("sfz:") for k in sfz_data)

    # --kind starter-sfz --ready-only
    res_starter = runner.invoke(
        app,
        [
            "banks",
            "--dir",
            str(tmp_path),
            "--kind",
            "starter-sfz",
            "--ready-only",
            "--json",
        ],
    )
    assert res_starter.exit_code == 0, res_starter.output
    starter_data = json.loads(res_starter.output)["items"]
    assert starter_data
    assert all(
        k.startswith("starter-sfz:") and v["cached"] is True
        for k, v in starter_data.items()
    )

    # --query piano
    res_piano = runner.invoke(
        app, ["banks", "--dir", str(tmp_path), "--query", "piano", "--json"]
    )
    assert res_piano.exit_code == 0, res_piano.output
    piano_data = json.loads(res_piano.output)["items"]
    assert piano_data
    assert all("piano" in f"{k} {json.dumps(v)}".lower() for k, v in piano_data.items())

    # --ready-only with downloadable sf2 in empty dir -> 0 matches
    res_empty = runner.invoke(
        app, ["banks", "--dir", str(tmp_path), "--kind", "sf2", "--ready-only"]
    )
    assert res_empty.exit_code == 0, res_empty.output
    assert "0 matches" in res_empty.output

    # Invalid --kind
    res_bad = runner.invoke(app, ["banks", "--dir", str(tmp_path), "--kind", "unknown"])
    assert res_bad.exit_code == 2
    err_text = (
        res_bad.stderr
        if hasattr(res_bad, "stderr") and res_bad.stderr
        else res_bad.output
    )
    assert "unknown" in err_text
    for valid_kind in ("starter-sfz", "sf2", "sfz", "ir"):
        assert valid_kind in err_text
