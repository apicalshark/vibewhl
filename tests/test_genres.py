"""Tests for multi-genre soundbank palettes and console presets."""

from __future__ import annotations

import pytest

from vibewhl.assembly.session import Session
from vibewhl.assets import SFZ_BANK_REGISTRY
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    configure_genre_console,
    get_genre_palette,
)


def test_all_genre_palettes_reference_valid_sfz_banks() -> None:
    assert len(GENRE_PALETTES) >= 6
    for name, pal in GENRE_PALETTES.items():
        assert pal.name == name
        assert len(pal.sfz_banks) >= 2
        for bank in pal.sfz_banks:
            assert bank in SFZ_BANK_REGISTRY, f"{bank} missing from SFZ_BANK_REGISTRY"


def test_configure_genre_console_wires_buses_and_auxes() -> None:
    session = Session(bpm=95.0, bars=4.0)
    with pytest.warns(DeprecationWarning, match="create_studio_session"):
        pal = configure_genre_console(session, "jazz_lofi")
    assert pal.default_groove == "jazz_swing"
    info = session.inspect()
    assert "space" in info["buses"] and info["buses"]["space"]["is_aux"] is True
    assert "delay" in info["buses"] and info["buses"]["delay"]["is_aux"] is True
    assert (
        "drums" in info["buses"] and "bass" in info["buses"] and "inst" in info["buses"]
    )

    with pytest.raises(ValueError):
        get_genre_palette("nonexistent_genre")


def test_world_genre_palettes_cover_all_world_synths_and_registries() -> None:
    from vibewhl.instruments import SYNTH_PRESETS, WORLD_SYNTH_PRESETS
    from vibewhl.theory import GROOVE_PRESETS, RHYTHM_PATTERNS, SCALES, TUNING_PRESETS

    assert len(GENRE_PALETTES) == 15
    expected_world = {
        "east_asian",
        "south_asian",
        "middle_eastern",
        "latin_caribbean",
        "african_polyrhythm",
        "balkan_klezmer",
        "ambient_experimental",
    }
    assert expected_world.issubset(set(GENRE_PALETTES))

    referenced_synths: set[str] = set()
    for name, pal in GENRE_PALETTES.items():
        assert pal.default_tuning in TUNING_PRESETS, (
            f"{name} invalid tuning {pal.default_tuning}"
        )
        assert pal.default_groove in GROOVE_PRESETS, (
            f"{name} invalid groove {pal.default_groove}"
        )
        assert len(pal.default_meter) == 2 and pal.default_meter[0] > 0
        for scale in pal.recommended_scales:
            assert scale in SCALES, f"{name} invalid scale {scale}"
        for pat in pal.rhythm_patterns:
            assert pat in RHYTHM_PATTERNS, f"{name} invalid rhythm pattern {pat}"
        for synth in pal.synths:
            assert synth in SYNTH_PRESETS, f"{name} invalid synth {synth}"
            referenced_synths.add(synth)

    missing_world = set(WORLD_SYNTH_PRESETS) - referenced_synths
    assert not missing_world, (
        f"Unreferenced WORLD_SYNTH_PRESETS: {sorted(missing_world)}"
    )


def test_create_studio_session_applies_genre_tuning_and_meter_and_preserves_overrides() -> (
    None
):
    from vibewhl.assembly.workflow import create_studio_session
    from vibewhl.theory.meter import MeterMap
    from vibewhl.theory.tuning import TuningSystem

    # Non-12-TET + odd meter palette
    s_sa = create_studio_session(bpm=104.0, bars=2.0, genre="south_asian")
    assert s_sa.tuning is not None
    assert getattr(s_sa.tuning, "description", "") != ""
    assert s_sa.meter_map is not None
    assert s_sa.meter_map.meter_at_bar(0).numerator == 7
    assert s_sa.meter_map.meter_at_bar(0).denominator == 8

    # Caller overrides take precedence
    custom_tuning = TuningSystem.preset("12-TET")
    custom_meter = MeterMap.uniform(3, 4)
    s_override = create_studio_session(
        bpm=104.0,
        bars=2.0,
        genre="south_asian",
        tuning=custom_tuning,
        meter_map=custom_meter,
    )
    assert s_override.tuning is custom_tuning
    assert s_override.meter_map is custom_meter

    # Explicit beats_per_bar override suppresses palette default_meter
    s_bpb = create_studio_session(
        bpm=120.0,
        bars=2.0,
        beats_per_bar=5,
        genre="balkan_klezmer",
    )
    assert s_bpb.beats_per_bar == 5
    assert s_bpb.meter_map is None


def test_world_and_workflow_starter_templates_listed_and_parseable() -> None:
    import ast

    from vibewhl.cli_templates import STARTER_TEMPLATES, list_templates

    entries = list_templates()
    by_name = {e["name"]: e for e in entries}
    for name in (
        "east_asian",
        "south_asian",
        "middle_eastern",
        "latin_caribbean",
        "african_polyrhythm",
        "balkan_klezmer",
        "ambient_experimental",
    ):
        assert name in STARTER_TEMPLATES
        assert by_name[name]["category"] == "genre"
        assert "tuning" in by_name[name]
        assert "meter" in by_name[name]
        ast.parse(STARTER_TEMPLATES[name])

    for wf in ("podcast", "film_score", "mastering"):
        assert wf in STARTER_TEMPLATES
        assert by_name[wf]["category"] == "workflow"
        ast.parse(STARTER_TEMPLATES[wf])
