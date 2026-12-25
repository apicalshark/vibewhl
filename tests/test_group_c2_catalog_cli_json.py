"""Tests for Phase 2 Group C Batch 2 (#24, #25, #27): unified catalog, bounds, compact CLI JSON, phase_hotspots cap."""

from __future__ import annotations

import importlib
import json
from enum import Enum

import pytest
from typer.testing import CliRunner

from vibewhl.assembly.catalog import (
    CatalogRegistry,
    effect_catalog,
    export_catalog,
    get_catalog_registry,
    instrument_catalog,
    midi_fx_catalog,
    subsystem_catalog,
)
from vibewhl.cli import app
from vibewhl.core.analysis import PhaseHotspot, ReferenceComparison
from vibewhl.core.catalog import _extract_literal_choices


class _SampleMode(Enum):
    FAST = "fast"
    QUALITY = "quality"


def test_extract_literal_choices_supports_enum_and_union() -> None:
    assert _extract_literal_choices(_SampleMode) == ["fast", "quality"]
    assert _extract_literal_choices(_SampleMode | str | None) == ["fast", "quality"]


def test_effect_catalog_standalone_deprecated_capabilities_and_aliases() -> None:
    default_ec = effect_catalog()
    assert not any(k.startswith("standalone:") for k in default_ec)
    assert "get_channel_chain" not in default_ec
    assert "CHANNEL_CHAIN_PRESETS" not in default_ec
    assert "ParallelFX" in default_ec
    assert "MasterPipeline" in default_ec

    # Stage capabilities and param_aliases
    comp = default_ec["compressor"]
    assert set(comp["capabilities"].keys()) == {
        "stream_safe",
        "supports_sidechain_context",
        "sidechain_param",
        "has_internal_mix",
    }
    assert isinstance(comp["param_aliases"], dict)
    for param in comp["parameters"]:
        assert "aliases" in param
        assert "unit" in param

    # Canonical stage with matching standalone function gets standalone_callable
    assert "standalone_callable" in default_ec["master_bus"]
    assert default_ec["master_bus"]["standalone_callable"].endswith("master_bus")

    # Opt-in standalone and deprecated entries
    with_standalone = effect_catalog(include_standalone=True)
    assert "standalone:master_bus" in with_standalone

    with_deprecated = effect_catalog(include_deprecated=True)
    assert with_deprecated["get_channel_chain"]["deprecated"] is True
    assert with_deprecated["CHANNEL_CHAIN_PRESETS"]["deprecated"] is True


def test_instrument_catalog_capability_details_and_instrument_rack() -> None:
    ic = instrument_catalog()
    assert "InstrumentRack" in ic
    for name, entry in ic.items():
        # Preserve the 5 canonical capabilities keys
        assert set(entry["capabilities"].keys()) == {
            "cc_events",
            "pitch_bends",
            "tuning",
            "param_automation",
            "timeline",
        }, f"{name} capabilities keys drifted"
        assert isinstance(entry.get("capability_details"), dict)
        assert entry["capability_details"], f"{name} missing capability_details"


def test_subsystem_catalog_and_catalog_registry_kinds() -> None:
    subs = subsystem_catalog()
    for key in (
        "streaming_io",
        "track_freeze",
        "transcription",
        "score_and_dawproject",
        "elastic_warp",
        "hook_registries",
        "delivery_presets",
        "stem_separation",
        "drum_replacement",
        "asset_bundle",
        "render_queue",
        "session_monitor",
    ):
        assert key in subs
        assert subs[key]["kind"] == "subsystem"
        for sym in subs[key]["symbols"]:
            parts = sym.split(".")
            resolved = None
            for split_idx in range(len(parts) - 1, 0, -1):
                try:
                    obj: object = importlib.import_module(".".join(parts[:split_idx]))
                except ModuleNotFoundError:
                    continue
                for attr in parts[split_idx:]:
                    obj = getattr(obj, attr)
                resolved = obj
                break
            assert resolved is not None, f"Failed to resolve catalog symbol {sym!r}"

    reg = get_catalog_registry()
    assert isinstance(reg, CatalogRegistry)
    valid = set(reg.valid_kinds())

    # Every concrete kind emitted by any catalog must be accepted by CatalogRegistry
    all_groups = reg.query(include_standalone=True, include_deprecated=True)
    for grp_entries in all_groups.values():
        for entry in grp_entries.values():
            kind = entry["kind"]
            assert kind in valid, (
                f"Emitted kind {kind!r} not in CatalogRegistry.valid_kinds()"
            )

    # Concrete kind query works
    sub_only = reg.query(kind="subsystem")
    assert sub_only["subsystems"]
    assert not sub_only["instruments"]
    assert not sub_only["effects"]


def test_parameter_bound_coverage_thresholds() -> None:
    def numeric_coverage(cat: dict[str, dict]) -> float:
        num_tot = 0
        num_bnd = 0
        for entry in cat.values():
            for p in entry.get("parameters", []):
                ann = p.get("annotation") or ""
                is_num = any(
                    t in ann.split(" | ") for t in ("float", "int")
                ) or ann in ("float", "int")
                if is_num:
                    num_tot += 1
                    if p.get("range") is not None or p.get("choices") is not None:
                        num_bnd += 1
        return (num_bnd / num_tot) if num_tot else 1.0

    assert numeric_coverage(instrument_catalog()) >= 0.85
    assert numeric_coverage(effect_catalog()) >= 0.85
    assert numeric_coverage(midi_fx_catalog()) >= 0.75
    assert numeric_coverage(export_catalog()) >= 0.60


def test_cli_compact_summary_fields_limit_offset_and_sounds_cleanup() -> None:
    runner = CliRunner()

    # Global --compact produces single-line JSON
    res = runner.invoke(
        app,
        ["--compact", "catalog", "--kind", "subsystem", "--json"],
    )
    assert res.exit_code == 0, res.output
    lines = [ln for ln in res.output.splitlines() if ln.strip()]
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert "streaming_io" in data["subsystems"]

    # --summary, --fields, --limit, --offset on catalog
    res_proj = runner.invoke(
        app,
        [
            "catalog",
            "--kind",
            "subsystems",
            "--summary",
            "--fields",
            "name,kind,preset_count",
            "--limit",
            "2",
            "--offset",
            "1",
            "--json",
        ],
    )
    assert res_proj.exit_code == 0, res_proj.output
    proj = json.loads(res_proj.output)
    assert len(proj["subsystems"]) == 2
    for entry in proj["subsystems"].values():
        assert set(entry.keys()) == {"name", "kind", "preset_count"}

    # --summary, --limit, --offset on banks returns pagination envelope
    res_banks = runner.invoke(
        app,
        ["--compact", "banks", "--summary", "--limit", "2", "--offset", "0", "--json"],
    )
    assert res_banks.exit_code == 0, res_banks.output
    bank_lines = [ln for ln in res_banks.output.splitlines() if ln.strip()]
    assert len(bank_lines) == 1
    banks_envelope = json.loads(bank_lines[0])
    assert "items" in banks_envelope and "pagination" in banks_envelope
    banks_data = banks_envelope["items"]
    assert len(banks_data) <= 2
    assert banks_envelope["pagination"]["returned"] == len(banks_data)
    assert banks_envelope["pagination"]["offset"] == 0
    assert banks_envelope["pagination"]["limit"] == 2
    for info in banks_data.values():
        assert set(info.keys()) == {
            "tier",
            "category",
            "cached",
            "license",
            "description",
        }

    # sounds --json removes the 4 duplicate alias keys
    res_sounds = runner.invoke(app, ["sounds", "--json"])
    assert res_sounds.exit_code == 0, res_sounds.output
    sdata = json.loads(res_sounds.output)
    for canonical in ("items", "total", "kits", "categories"):
        assert canonical in sdata
    for removed in ("samples", "samples_total", "drum_kits", "sample_categories"):
        assert removed not in sdata


def test_phase_hotspots_capped_in_none_and_downsampled_modes() -> None:
    from dataclasses import replace

    from vibewhl.core.analysis import analyze_audio
    from vibewhl.core.buffer import AudioBuffer

    hotspots = [
        PhaseHotspot(
            start_sec=float(i),
            end_sec=float(i) + 0.5,
            min_correlation=-0.1 - 0.05 * ((i * 7) % 15),
            mean_correlation=-0.2,
        )
        for i in range(15)
    ]

    base_report = analyze_audio(AudioBuffer.silence(48000))
    report = replace(base_report, phase_hotspots=hotspots)

    full = report.to_dict(curve_mode="full")
    assert len(full["phase_hotspots"]) == 15
    assert "phase_hotspots_truncated" not in full

    for mode in ("none", "downsampled"):
        capped = report.to_dict(curve_mode=mode, max_phase_hotspots=10)
        assert len(capped["phase_hotspots"]) == 10
        assert capped["phase_hotspots_total"] == 15
        assert capped["phase_hotspots_truncated"] is True
        corrs = [h["min_correlation"] for h in capped["phase_hotspots"]]
        assert corrs == sorted(corrs)

    comp = ReferenceComparison(
        target_label="test",
        target_kind="genre",
        integrated_lufs_delta=0.0,
        lra_lu_delta=0.0,
        spectral_tilt_delta=0.0,
        side_to_mid_ratio_db_delta=0.0,
        band_deltas_db={},
        third_octave_centers_hz=[],
        third_octave_deltas_db=[],
        checks={"phase_safety": "warn"},
        warnings=[],
        phase_hotspots=hotspots,
    )
    comp_none = comp.to_dict(curve_mode="none", max_phase_hotspots=5)
    assert len(comp_none["phase_hotspots"]) == 5
    assert comp_none["phase_hotspots_total"] == 15
    assert comp_none["phase_hotspots_truncated"] is True
    corrs = [h["min_correlation"] for h in comp_none["phase_hotspots"]]
    assert corrs == sorted(corrs)

    with pytest.raises(ValueError, match="max_phase_hotspots"):
        report.to_dict(curve_mode="none", max_phase_hotspots=0)


def test_catalog_cli_excludes_deprecated_fx_stage_by_default() -> None:
    runner = CliRunner()
    res_default = runner.invoke(
        app, ["catalog", "channel_utility", "--kind", "effects", "--json"]
    )
    assert res_default.exit_code == 0, res_default.output
    data_default = json.loads(res_default.output)
    assert "channel_utility" not in data_default["effects"]

    res_canonical = runner.invoke(
        app, ["catalog", "track_utility", "--kind", "effects", "--json"]
    )
    assert res_canonical.exit_code == 0, res_canonical.output
    data_canonical = json.loads(res_canonical.output)
    assert "track_utility" in data_canonical["effects"]
