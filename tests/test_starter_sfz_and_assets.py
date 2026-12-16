"""Tests for Option A soundbank dir placement, version locking, and bundled offline starter SFZ patches."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from platformdirs import user_data_dir

from vibewhl import (
    NoteEvent,
    SFZInstrument,
    Timeline,
    get_assets_dir,
    get_starter_sfz,
    list_soundbanks,
    list_starter_sfz,
)
from vibewhl.assets import (
    BANK_MANIFEST_FILENAME,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    _extract_zip_safe,
    _is_sfz_bank_ready,
)


def test_assets_dir_option_a_resolution_never_home_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VIBEWHL_ASSETS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    # 1. No ./soundbanks and no env var -> OS user data dir (never ~/.cache)
    expected_user_dir = Path(user_data_dir("vibewhl", appauthor=False)) / "soundbanks"
    assets = get_assets_dir(create=False)
    assert assets == expected_user_dir
    assert ".cache" not in assets.parts

    # 2. Existing project-local ./soundbanks takes precedence over user data dir
    local_banks = tmp_path / "soundbanks"
    local_banks.mkdir()
    assert get_assets_dir(create=False) == local_banks

    # 3. VIBEWHL_ASSETS_DIR overrides existing ./soundbanks
    custom = tmp_path / "custom_banks"
    monkeypatch.setenv("VIBEWHL_ASSETS_DIR", str(custom))
    assert get_assets_dir(create=False) == custom

    # 4. Explicit argument overrides env var
    explicit = tmp_path / "explicit_banks"
    assert get_assets_dir(explicit, create=False) == explicit
    assert not explicit.exists()


def test_soundbank_registry_urls_are_pinned_and_versioned() -> None:
    for registry in (SOUNDFONT_REGISTRY, SFZ_BANK_REGISTRY):
        for name, spec in registry.items():
            assert spec.version, f"{name} missing version"
            assert "/refs/heads/" not in spec.url, f"{name} uses unpinned branch archive URL"
            assert "/main/" not in spec.url, f"{name} uses unpinned main branch URL"


def test_sfz_manifest_version_invalidation_and_zip_slip_guard(tmp_path: Path) -> None:
    spec = SFZ_BANK_REGISTRY["sso"]
    bank_dir = tmp_path / "sso"
    bank_dir.mkdir()
    (bank_dir / "violin.sfz").write_text("<region> sample=a.wav\n", encoding="utf-8")

    # Matching manifest version -> ready
    manifest_path = bank_dir / BANK_MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps({"name": spec.name, "version": spec.version, "sha256": "abc"}),
        encoding="utf-8",
    )
    assert _is_sfz_bank_ready(bank_dir, spec) is True

    # Stale manifest version -> invalidated
    manifest_path.write_text(
        json.dumps({"name": spec.name, "version": "outdated-sha", "sha256": "abc"}),
        encoding="utf-8",
    )
    assert _is_sfz_bank_ready(bank_dir, spec) is False

    # Zip-slip guard rejects traversal paths
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(RuntimeError, match="Unsafe path"):
        _extract_zip_safe(evil_zip, tmp_path / "extract_target")


def test_all_bundled_starter_sfz_patches_render_offline() -> None:
    patches = list_starter_sfz()
    assert len(patches) >= 11
    assert {"piano", "steel_guitar", "strings", "cello", "violin", "drum_kit"}.issubset(patches)

    tl = Timeline(bpm=120.0)
    for name in ("piano", "steel_guitar", "strings", "drum_kit"):
        path = get_starter_sfz(name)
        assert path.exists()
        inst = SFZInstrument(path)
        pitch = 36 if name == "drum_kit" else 60
        notes = [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=1.0, velocity=100)]
        buf = inst.render(notes, timeline=tl, duration_beats=1.5, tail_seconds=0.0)
        assert buf.num_samples == tl.beats_to_samples(1.5)
        assert np.all(np.isfinite(buf.data))
        assert buf.peak_dbfs() > -30.0, f"Silent starter SFZ render for '{name}'"

    # list_soundbanks includes starter SFZ entries without creating ./soundbanks
    banks = list_soundbanks()
    assert "starter-sfz:piano" in banks
    assert banks["starter-sfz:piano"]["cached"] is True
