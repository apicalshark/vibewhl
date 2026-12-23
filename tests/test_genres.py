"""Tests for multi-genre soundbank palettes and console presets."""

from __future__ import annotations

import pytest

from vibewhl import create_studio_session
from vibewhl.assets import SFZ_BANK_REGISTRY
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    get_genre_palette,
)


def test_all_genre_palettes_reference_valid_sfz_banks() -> None:
    assert len(GENRE_PALETTES) >= 6
    for name, pal in GENRE_PALETTES.items():
        assert pal.name == name
        assert len(pal.sfz_banks) >= 2
        for bank in pal.sfz_banks:
            assert bank in SFZ_BANK_REGISTRY, f"{bank} missing from SFZ_BANK_REGISTRY"


def test_create_studio_session_genre_wires_buses_and_auxes() -> None:
    pal = get_genre_palette("jazz_lofi")
    assert pal.default_groove == "jazz_swing"
    session = create_studio_session(bpm=95.0, bars=4.0, genre="jazz_lofi")
    info = session.inspect()
    assert "aux_room" in info["buses"] and info["buses"]["aux_room"]["is_aux"] is True
    assert "aux_echo" in info["buses"] and info["buses"]["aux_echo"]["is_aux"] is True
    assert {"drums", "bass", "keys", "leads"}.issubset(info["buses"])

    with pytest.raises(ValueError):
        get_genre_palette("nonexistent_genre")
