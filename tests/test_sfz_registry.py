"""Tests for the expanded CC / FOSS SFZ_BANK_REGISTRY catalog."""

from __future__ import annotations

from vibewhl.assets import SFZ_BANK_REGISTRY

LEGACY_KEYS = {
    "sso",
    "vsco2-ce",
    "salamander-piano",
    "splendid-piano",
    "virtuosity-drums",
    "karoryfer-meatbass",
    "karoryfer-emilyguitar",
    "karoryfer-growlybass",
    "karoryfer-shinyguitar",
    "karoryfer-black-green-guitars",
    "jrhodes3c",
    "freepats-spanish-guitar",
    "freepats-clean-guitar",
    "freepats-synth-perc",
}

FORBIDDEN_LICENSE_TOKENS = ("commercial", "proprietary", "freemium", "custom")


def test_sfz_registry_preserves_legacy_keys() -> None:
    missing = LEGACY_KEYS - set(SFZ_BANK_REGISTRY)
    assert not missing, f"Missing legacy SFZ keys: {sorted(missing)}"


def test_sfz_registry_expanded_and_valid() -> None:
    assert len(SFZ_BANK_REGISTRY) >= 65
    seen_filenames: set[str] = set()
    for key, spec in SFZ_BANK_REGISTRY.items():
        assert spec.name == key
        assert spec.filename.endswith(".zip")
        assert spec.filename not in seen_filenames, (
            f"Duplicate filename: {spec.filename}"
        )
        seen_filenames.add(spec.filename)
        assert spec.url.startswith("https://")
        assert spec.url.endswith(".zip")
        assert spec.version
        assert spec.min_bytes >= 1024
        lic_lower = spec.license.lower()
        for bad in FORBIDDEN_LICENSE_TOKENS:
            assert bad not in lic_lower, (
                f"Non-FOSS license token '{bad}' in {key}: {spec.license}"
            )
