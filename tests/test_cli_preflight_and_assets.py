"""Tests for offline CLI dry-run, decoupled asset flags, static size metadata, and doctor ffmpeg diagnostics."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from vibewhl import assets, cli
from vibewhl.assets import (
    BANK_MANIFEST_FILENAME,
    DEFAULT_SOUNDFONT,
    IR_REGISTRY,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    AssetSpec,
    list_soundbanks,
    plan_assets,
)
from vibewhl.cli import app
from vibewhl.instruments.genres import GENRE_PALETTES, plan_genre_banks

runner = CliRunner()


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"Unexpected network call: args={args}, kwargs={kwargs}")

    monkeypatch.setattr(httpx, "stream", _boom)
    monkeypatch.setattr(httpx, "get", _boom)
    monkeypatch.setattr(httpx, "head", _boom)


def test_fetch_assets_sfz_dry_run_json_is_offline_and_decoupled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_network(monkeypatch)
    target_dir = tmp_path / "no_create_dir"

    result = runner.invoke(
        app,
        [
            "fetch-assets",
            "--sfz",
            "sso",
            "--dry-run",
            "--json",
            "--dir",
            str(target_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert not target_dir.exists()

    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["assets_dir"] == str(target_dir)
    assert payload["item_count"] == 1
    assert payload["download_count"] == 1
    assert payload["cached_count"] == 0
    assert payload["has_lower_bound_estimates"] is True
    assert len(payload["items"]) == 1

    item = payload["items"][0]
    assert item["key"] == "sfz:sso"
    assert item["name"] == "sso"
    assert item["kind"] == "sfz"
    assert item["cached"] is False
    assert item["will_download"] is True
    assert item["destination"] == str(target_dir / "sfz" / "sso")
    assert item["url"] == SFZ_BANK_REGISTRY["sso"].url
    assert item["min_bytes"] == SFZ_BANK_REGISTRY["sso"].min_bytes
    assert item["estimated_download_bytes"] == SFZ_BANK_REGISTRY["sso"].min_bytes
    assert item["size_estimate_kind"] == "min_bytes_lower_bound"
    assert item["sha256_pinned"] is True


def test_fetch_assets_dry_run_text_labels_min_bytes_lower_bound_and_expected_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_network(monkeypatch)
    target_dir = tmp_path / "dry_text_dir"

    # Unset expected_download_bytes -> must label min_bytes as lower bound
    res_lower = runner.invoke(
        app,
        ["fetch-assets", "--sfz", "sso", "--dry-run", "--dir", str(target_dir)],
    )
    assert res_lower.exit_code == 0, res_lower.output
    assert "min_bytes lower bound" in res_lower.stdout
    assert "sfz:sso" in res_lower.stdout
    assert not target_dir.exists()

    # Populated expected_download_bytes & expected_unpacked_bytes -> displays expected sizes
    custom_spec = AssetSpec(
        name="sso",
        filename=SFZ_BANK_REGISTRY["sso"].filename,
        url=SFZ_BANK_REGISTRY["sso"].url,
        license=SFZ_BANK_REGISTRY["sso"].license,
        version=SFZ_BANK_REGISTRY["sso"].version,
        sha256=SFZ_BANK_REGISTRY["sso"].sha256,
        min_bytes=5_000_000,
        expected_download_bytes=120_000_000,
        expected_unpacked_bytes=240_000_000,
    )
    monkeypatch.setitem(SFZ_BANK_REGISTRY, "sso", custom_spec)

    res_expected = runner.invoke(
        app,
        [
            "fetch-assets",
            "--sfz",
            "sso",
            "--dry-run",
            "--json",
            "--dir",
            str(target_dir),
        ],
    )
    assert res_expected.exit_code == 0, res_expected.output
    data = json.loads(res_expected.stdout)
    assert data["has_lower_bound_estimates"] is False
    assert data["total_expected_download_bytes"] == 120_000_000
    assert data["total_expected_unpacked_bytes"] == 240_000_000
    assert data["items"][0]["size_estimate_kind"] == "expected"
    assert data["items"][0]["estimated_download_bytes"] == 120_000_000
    assert data["items"][0]["estimated_disk_bytes"] == 240_000_000

    res_expected_text = runner.invoke(
        app,
        ["fetch-assets", "--sfz", "sso", "--dry-run", "--dir", str(target_dir)],
    )
    assert res_expected_text.exit_code == 0, res_expected_text.output
    assert "expected download 120.00 MB, unpacked 240.00 MB" in res_expected_text.stdout
    assert "min_bytes lower bound" not in res_expected_text.stdout


def test_fetch_assets_sfz_skips_default_soundfont_and_supports_repeatable_sfz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_ensure_sfz(
        name: str, *, cache_dir: Path | None = None, force: bool = False
    ) -> Path:
        calls.append(("sfz", name))
        bank_dir = (cache_dir or tmp_path) / "sfz" / name
        bank_dir.mkdir(parents=True, exist_ok=True)
        (bank_dir / "patch.sfz").write_text("<region> sample=a.wav\n", encoding="utf-8")
        return bank_dir

    def forbid_sf2(*args: object, **kwargs: object) -> Path:
        raise AssertionError(
            "ensure_soundfont must not be called when --sfz is passed without --soundfont"
        )

    monkeypatch.setattr(cli, "ensure_sfz_bank", fake_ensure_sfz)
    monkeypatch.setattr(cli, "ensure_soundfont", forbid_sf2)

    res_single = runner.invoke(
        app, ["fetch-assets", "--sfz", "sso", "--dir", str(tmp_path)]
    )
    assert res_single.exit_code == 0, res_single.output
    assert calls == [("sfz", "sso")]

    calls.clear()
    res_multi = runner.invoke(
        app,
        ["fetch-assets", "--sfz", "sso", "--sfz", "vsco2-ce", "--dir", str(tmp_path)],
    )
    assert res_multi.exit_code == 0, res_multi.output
    assert calls == [("sfz", "sso"), ("sfz", "vsco2-ce")]


def test_fetch_assets_default_fetches_generaluser_gs_and_no_soundfont_opts_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf2_calls: list[str] = []

    def fake_ensure_sf2(
        name: str = DEFAULT_SOUNDFONT,
        *,
        cache_dir: Path | None = None,
        force: bool = False,
    ) -> Path:
        sf2_calls.append(name)
        sf_path = (
            (cache_dir or tmp_path) / "soundfonts" / SOUNDFONT_REGISTRY[name].filename
        )
        sf_path.parent.mkdir(parents=True, exist_ok=True)
        sf_path.write_bytes(b"\x00" * 1024)
        return sf_path

    monkeypatch.setattr(cli, "ensure_soundfont", fake_ensure_sf2)

    # No flags -> backward-compatible fallback to DEFAULT_SOUNDFONT
    res_default = runner.invoke(app, ["fetch-assets", "--dir", str(tmp_path)])
    assert res_default.exit_code == 0, res_default.output
    assert sf2_calls == ["generaluser-gs"]

    # --no-soundfont opts out cleanly
    sf2_calls.clear()
    res_opt_out = runner.invoke(
        app, ["fetch-assets", "--no-soundfont", "--dir", str(tmp_path)]
    )
    assert res_opt_out.exit_code == 0, res_opt_out.output
    assert sf2_calls == []

    # Combining --soundfont with --no-soundfont is rejected
    res_conflict = runner.invoke(
        app,
        [
            "fetch-assets",
            "--soundfont",
            "generaluser-gs",
            "--no-soundfont",
            "--dir",
            str(tmp_path),
        ],
    )
    assert res_conflict.exit_code != 0


def test_fetch_assets_ir_prefetches_without_soundfont_and_is_repeatable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ir_calls: list[str] = []

    def fake_ensure_ir(
        name: str, *, cache_dir: Path | None = None, force: bool = False
    ) -> Path:
        ir_calls.append(name)
        ir_path = (cache_dir or tmp_path) / "irs" / IR_REGISTRY[name].filename
        ir_path.parent.mkdir(parents=True, exist_ok=True)
        ir_path.write_bytes(b"RIFF" + b"\x00" * 2048)
        return ir_path

    def forbid_sf2(*args: object, **kwargs: object) -> Path:
        raise AssertionError(
            "ensure_soundfont must not be called when --ir is passed without --soundfont"
        )

    monkeypatch.setattr(cli, "ensure_ir", fake_ensure_ir)
    monkeypatch.setattr(cli, "ensure_soundfont", forbid_sf2)

    res_single = runner.invoke(
        app,
        ["fetch-assets", "--ir", "openair-york-minster", "--dir", str(tmp_path)],
    )
    assert res_single.exit_code == 0, res_single.output
    assert ir_calls == ["openair-york-minster"]
    assert "openair-york-minster" in res_single.stdout

    ir_calls.clear()
    res_multi = runner.invoke(
        app,
        [
            "fetch-assets",
            "--ir",
            "openair-york-minster",
            "--ir",
            "openair-usina-symphony",
            "--dir",
            str(tmp_path),
        ],
    )
    assert res_multi.exit_code == 0, res_multi.output
    assert ir_calls == ["openair-york-minster", "openair-usina-symphony"]


def test_fetch_genre_dry_run_json_lists_all_orchestral_banks_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_network(monkeypatch)
    target_dir = tmp_path / "genre_dry_run"

    def forbid_sfz(*args: object, **kwargs: object) -> Path:
        raise AssertionError(
            "ensure_sfz_bank must not be called in fetch-genre --dry-run"
        )

    def forbid_genre(*args: object, **kwargs: object) -> dict[str, Path]:
        raise AssertionError(
            "ensure_genre_banks must not be called in fetch-genre --dry-run"
        )

    monkeypatch.setattr(assets, "ensure_sfz_bank", forbid_sfz)
    monkeypatch.setattr(cli, "ensure_genre_banks", forbid_genre)

    result = runner.invoke(
        app,
        ["fetch-genre", "orchestral", "--dry-run", "--json", "--dir", str(target_dir)],
    )
    assert result.exit_code == 0, result.output
    assert not target_dir.exists()

    payload = json.loads(result.stdout)
    expected_banks = list(GENRE_PALETTES["orchestral"].sfz_banks)
    assert payload["dry_run"] is True
    assert payload["genre"] == "orchestral"
    assert payload["item_count"] == len(expected_banks)
    assert [item["name"] for item in payload["items"]] == expected_banks
    assert all(item["kind"] == "sfz" for item in payload["items"])
    assert all(
        item["destination"] == str(target_dir / "sfz" / item["name"])
        for item in payload["items"]
    )

    # Direct Python helper also works offline
    direct_plan = plan_genre_banks("orchestral", cache_dir=target_dir)
    assert [item.name for item in direct_plan] == expected_banks
    assert not target_dir.exists()


def test_list_soundbanks_includes_size_and_sha256_pin_fields_and_preserves_existing_keys(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "banks_meta"

    # Empty cache (not created on disk)
    banks = list_soundbanks(cache_dir=cache_dir)
    assert not cache_dir.exists()

    required_existing = {"kind", "version", "cached", "license", "path"}
    required_new = {
        "min_bytes",
        "expected_download_bytes",
        "expected_unpacked_bytes",
        "cached_bytes",
        "sha256_pinned",
    }

    for key, info in banks.items():
        assert required_existing.issubset(info.keys()), f"{key} missing existing keys"
        assert required_new.issubset(info.keys()), f"{key} missing new metadata keys"
        assert isinstance(info["kind"], str)
        assert isinstance(info["version"], str)
        assert isinstance(info["cached"], bool)
        assert isinstance(info["license"], str)
        assert isinstance(info["path"], str)
        assert isinstance(info["min_bytes"], int)
        assert isinstance(info["cached_bytes"], int)
        assert isinstance(info["sha256_pinned"], bool)

    assert banks["sf2:generaluser-gs"]["sha256_pinned"] is True
    assert (
        banks["sf2:generaluser-gs"]["min_bytes"]
        == SOUNDFONT_REGISTRY["generaluser-gs"].min_bytes
    )
    assert banks["sf2:generaluser-gs"]["cached"] is False
    assert banks["sf2:generaluser-gs"]["cached_bytes"] == 0
    assert banks["sfz:sso"]["sha256_pinned"] is True
    assert (
        banks["ir:openair-york-minster"]["min_bytes"]
        == IR_REGISTRY["openair-york-minster"].min_bytes
    )

    # Populate a cached SFZ bank and verify cached_bytes & plan_assets reflect it
    sso_dir = cache_dir / "sfz" / "sso"
    sso_dir.mkdir(parents=True)
    sfz_file = sso_dir / "violin.sfz"
    sfz_file.write_text("<region> sample=v.wav\n", encoding="utf-8")
    manifest_file = sso_dir / BANK_MANIFEST_FILENAME
    manifest_file.write_text(
        json.dumps(
            {
                "name": "sso",
                "version": SFZ_BANK_REGISTRY["sso"].version,
                "sha256": SFZ_BANK_REGISTRY["sso"].sha256,
            }
        ),
        encoding="utf-8",
    )
    expected_bytes = sfz_file.stat().st_size + manifest_file.stat().st_size

    banks_after = list_soundbanks(cache_dir=cache_dir)
    assert banks_after["sfz:sso"]["cached"] is True
    assert banks_after["sfz:sso"]["cached_bytes"] == expected_bytes

    plan = plan_assets(sfz_banks=["sso"], cache_dir=cache_dir)
    assert len(plan) == 1
    assert plan[0].cached is True
    assert plan[0].will_download is False
    assert plan[0].cached_bytes == expected_bytes
    assert plan[0].estimated_download_bytes == 0


def test_doctor_reports_ffmpeg_found_and_missing_in_text_and_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Case 1: ffmpeg found on PATH
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )

    res_found_text = runner.invoke(app, ["doctor"])
    assert res_found_text.exit_code == 0, res_found_text.output
    assert "FFmpeg:" in res_found_text.stdout
    assert "/usr/bin/ffmpeg" in res_found_text.stdout
    assert ".m4a export: ready" in res_found_text.stdout

    res_found_json = runner.invoke(app, ["doctor", "--json"])
    assert res_found_json.exit_code == 0, res_found_json.output
    found_data = json.loads(res_found_json.stdout)
    assert found_data["ffmpeg"]["found"] is True
    assert found_data["ffmpeg"]["path"] == "/usr/bin/ffmpeg"
    assert found_data["ffmpeg"]["m4a_export_ready"] is True

    # Case 2: ffmpeg missing from PATH
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    res_missing_text = runner.invoke(app, ["doctor"])
    assert res_missing_text.exit_code == 0, res_missing_text.output
    assert "FFmpeg:" in res_missing_text.stdout
    assert "missing on PATH" in res_missing_text.stdout
    assert ".m4a export: unavailable" in res_missing_text.stdout

    res_missing_json = runner.invoke(app, ["doctor", "--json"])
    assert res_missing_json.exit_code == 0, res_missing_json.output
    missing_data = json.loads(res_missing_json.stdout)
    assert missing_data["ffmpeg"]["found"] is False
    assert missing_data["ffmpeg"]["path"] is None
    assert missing_data["ffmpeg"]["m4a_export_ready"] is False
