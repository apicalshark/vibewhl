"""Regression tests for StudioBundle SFZ bank resolution and directory containment."""

from __future__ import annotations

from pathlib import Path

import pytest

from vibewhl.instruments.studio import StudioBundle


def test_sfz_bank_dir_rejects_cache_traversal_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    sfz_root = cache_dir / "sfz"
    sfz_root.mkdir(parents=True)

    escaped_bank = cache_dir / "escaped_bank"
    escaped_bank.mkdir()
    (escaped_bank / "inert_marker.sfz").write_text("<region>\n", encoding="utf-8")

    # Symlink inside <cache_dir>/sfz pointing outside sfz_root
    symlink_bank = sfz_root / "symlink_escape"
    symlink_bank.symlink_to(escaped_bank, target_is_directory=True)

    # Isolate CWD so relative traversal paths do not match existing CWD directories
    isolated_cwd = tmp_path / "isolated_cwd"
    isolated_cwd.mkdir()
    monkeypatch.chdir(isolated_cwd)

    with pytest.raises(ValueError, match="escapes SFZ cache directory"):
        StudioBundle.list_sfz_patches("../escaped_bank", cache_dir=cache_dir)

    with pytest.raises(ValueError, match="escapes SFZ cache directory"):
        StudioBundle.list_sfz_patches("nonexistent/..", cache_dir=cache_dir)

    with pytest.raises(ValueError, match="escapes SFZ cache directory"):
        StudioBundle.list_sfz_patches("symlink_escape", cache_dir=cache_dir)


def test_sfz_bank_dir_allows_contained_custom_cache_and_explicit_local_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    custom_bank = cache_dir / "sfz" / "custom_strings"
    custom_bank.mkdir(parents=True)
    patch_file = custom_bank / "Violin.sfz"
    patch_file.write_text("<region>\n", encoding="utf-8")

    isolated_cwd = tmp_path / "isolated_cwd"
    isolated_cwd.mkdir()
    monkeypatch.chdir(isolated_cwd)

    # Contained custom bank in <cache_dir>/sfz works
    patches = StudioBundle.list_sfz_patches("custom_strings", cache_dir=cache_dir)
    assert patches == [patch_file.resolve()]

    # Explicit existing local directory continues to work unchanged
    local_dir = tmp_path / "my_local_sfz_bank"
    local_dir.mkdir()
    local_patch = local_dir / "Flute.sfz"
    local_patch.write_text("<region>\n", encoding="utf-8")

    local_patches = StudioBundle.list_sfz_patches(local_dir, cache_dir=cache_dir)
    assert local_patches == [local_patch.resolve()]
