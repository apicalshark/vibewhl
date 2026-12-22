"""Tests for multi-genre soundbank palettes and console presets."""

from __future__ import annotations

import pytest

from vibewhl.assets import SFZ_BANK_REGISTRY
from vibewhl.core.session import Session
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
    pal = configure_genre_console(session, "jazz_lofi")
    assert pal.default_groove == "jazz_swing"
    info = session.inspect()
    assert "aux_room" in info["buses"] and info["buses"]["aux_room"]["is_aux"] is True
    assert "aux_echo" in info["buses"] and info["buses"]["aux_echo"]["is_aux"] is True
    for bus_name in ("drums", "bass", "keys", "leads"):
        assert bus_name in info["buses"] and info["buses"][bus_name]["is_aux"] is False

    with pytest.raises(ValueError):
        get_genre_palette("nonexistent_genre")
