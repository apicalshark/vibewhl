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
