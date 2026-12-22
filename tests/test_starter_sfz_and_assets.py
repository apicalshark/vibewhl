"""Tests for Option A soundbank dir placement, version locking, and bundled offline starter SFZ patches."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

import httpx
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
    IR_REGISTRY,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    AssetSpec,
    _download_atomic,
    _extract_zip_safe,
    _is_sfz_bank_ready,
    ensure_sfz_bank,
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


_SHA256_LOWER_RE = re.compile(r"^[0-9a-f]{64}$")


def test_soundbank_registry_urls_are_pinned_and_versioned() -> None:
    for reg_name, registry in (
        ("SOUNDFONT_REGISTRY", SOUNDFONT_REGISTRY),
        ("SFZ_BANK_REGISTRY", SFZ_BANK_REGISTRY),
        ("IR_REGISTRY", IR_REGISTRY),
    ):
        for name, spec in registry.items():
            assert spec.version, f"{reg_name}[{name}] missing version"
            assert spec.version != "latest", f"{reg_name}[{name}] must not use unpinned 'latest' version"
            assert spec.url.startswith("https://"), f"{reg_name}[{name}] URL must use https://: {spec.url}"
            for mirror in spec.mirrors:
                assert mirror.startswith("https://"), f"{reg_name}[{name}] mirror must use https://: {mirror}"
            assert _SHA256_LOWER_RE.fullmatch(spec.sha256), (
                f"{reg_name}[{name}] must pin a 64-character lowercase hex sha256; got {spec.sha256!r}"
            )
            assert "/refs/heads/" not in spec.url, f"{name} uses unpinned branch archive URL"
            assert "/main/" not in spec.url, f"{name} uses unpinned main branch URL"


def test_asset_spec_rejects_http_and_missing_sha256() -> None:
    valid_sha = "0" * 64
    with pytest.raises(ValueError, match="https://"):
        AssetSpec(
            name="bad-http",
            filename="bad.bin",
            url="http://example.com/bad.bin",
            license="MIT",
            version="1.0",
            sha256=valid_sha,
        )
    with pytest.raises(ValueError, match="https://"):
        AssetSpec(
            name="bad-mirror",
            filename="bad.bin",
            url="https://example.com/bad.bin",
            mirrors=("http://mirror.example.com/bad.bin",),
            license="MIT",
            version="1.0",
            sha256=valid_sha,
        )
    with pytest.raises(ValueError, match="SHA-256"):
        AssetSpec(
            name="bad-sha",
            filename="bad.bin",
            url="https://example.com/bad.bin",
            license="MIT",
            version="1.0",
            sha256="",
        )


def test_download_atomic_enforces_https_redirects_and_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"verified soundbank payload bytes" * 64
    payload_sha256 = hashlib.sha256(payload).hexdigest()

    # 1. Cleartext http:// URL rejected before writing anything
    dest_http = tmp_path / "http_reject.bin"
    with pytest.raises(ValueError, match="https://"):
        _download_atomic(
            "http://example.com/asset.bin",
            dest_http,
            min_bytes=1,
            sha256=payload_sha256,
        )
    assert not dest_http.exists()
    assert list(tmp_path.iterdir()) == []

    # 2. Cleartext http:// mirror rejected up front
    dest_mirror = tmp_path / "mirror_reject.bin"
    with pytest.raises(ValueError, match="https://"):
        _download_atomic(
            "https://example.com/asset.bin",
            dest_mirror,
            min_bytes=1,
            sha256=payload_sha256,
            mirrors=("http://mirror.example.com/asset.bin",),
        )
    assert not dest_mirror.exists()

    # 3. Missing / None / malformed sha256 rejected
    dest_nosha = tmp_path / "nosha.bin"
    with pytest.raises(ValueError, match="SHA-256"):
        _download_atomic(
            "https://example.com/asset.bin",
            dest_nosha,
            min_bytes=1,
            sha256=None,
        )
    assert not dest_nosha.exists()

    # Mock httpx.Client transport to test redirects and integrity deterministically offline
    real_client = httpx.Client

    def make_client_factory(handler):
        transport = httpx.MockTransport(handler)

        def _client(*args, **kwargs):
            kwargs["transport"] = transport
            return real_client(*args, **kwargs)

        return _client

    # 4. HTTPS-to-HTTP redirect downgrade rejected with no file left behind
    def downgrade_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.com/start":
            return httpx.Response(302, headers={"Location": "http://example.com/cleartext.bin"})
        return httpx.Response(200, content=payload)

    monkeypatch.setattr(httpx, "Client", make_client_factory(downgrade_handler))
    dest_downgrade = tmp_path / "downgrade.bin"
    with pytest.raises(ValueError, match="https://"):
        _download_atomic(
            "https://example.com/start",
            dest_downgrade,
            min_bytes=1,
            sha256=payload_sha256,
        )
    assert not dest_downgrade.exists()
    assert list(tmp_path.iterdir()) == []

    # 5. Excessive redirect chain (> 5 hops) rejected
    def loop_handler(request: httpx.Request) -> httpx.Response:
        hop = int(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(302, headers={"Location": f"https://example.com/hop/{hop + 1}"})

    monkeypatch.setattr(httpx, "Client", make_client_factory(loop_handler))
    dest_loop = tmp_path / "loop.bin"
    with pytest.raises(RuntimeError, match="Too many redirects"):
        _download_atomic(
            "https://example.com/hop/0",
            dest_loop,
            min_bytes=1,
            sha256=payload_sha256,
        )
    assert not dest_loop.exists()

    # 6. SHA-256 mismatch raises RuntimeError and cleans up temporary file
    def ok_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.com/redirect":
            return httpx.Response(302, headers={"Location": "/final.bin"})
        return httpx.Response(200, content=payload)

    monkeypatch.setattr(httpx, "Client", make_client_factory(ok_handler))
    dest_mismatch = tmp_path / "mismatch.bin"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _download_atomic(
            "https://example.com/final.bin",
            dest_mismatch,
            min_bytes=1,
            sha256="f" * 64,
        )
    assert not dest_mismatch.exists()
    assert list(tmp_path.iterdir()) == []

    # 7. Valid HTTPS-to-HTTPS redirect with matching SHA-256 succeeds atomically
    dest_ok = tmp_path / "ok.bin"
    out_path, out_digest = _download_atomic(
        "https://example.com/redirect",
        dest_ok,
        min_bytes=1,
        sha256=payload_sha256,
    )
    assert out_path == dest_ok
    assert out_digest == payload_sha256
    assert dest_ok.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir()] == ["ok.bin"]


def test_sfz_manifest_version_invalidation_and_zip_slip_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = SFZ_BANK_REGISTRY["sso"]
    bank_dir = tmp_path / "sso"
    bank_dir.mkdir()
    (bank_dir / "violin.sfz").write_text("<region> sample=a.wav\n", encoding="utf-8")

    # Legacy .extracted marker without a verified manifest -> rejected
    legacy_marker = bank_dir / ".extracted"
    legacy_marker.write_text("legacy\n", encoding="utf-8")
    assert _is_sfz_bank_ready(bank_dir, spec) is False
    legacy_marker.unlink()

    # Matching manifest version and pinned sha256 -> ready
    manifest_path = bank_dir / BANK_MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps({"name": spec.name, "version": spec.version, "sha256": spec.sha256}),
        encoding="utf-8",
    )
    assert _is_sfz_bank_ready(bank_dir, spec) is True

    # Mismatched sha256 -> invalidated
    manifest_path.write_text(
        json.dumps({"name": spec.name, "version": spec.version, "sha256": "0" * 64}),
        encoding="utf-8",
    )
    assert _is_sfz_bank_ready(bank_dir, spec) is False

    # Stale manifest version -> invalidated
    manifest_path.write_text(
        json.dumps({"name": spec.name, "version": "outdated-sha", "sha256": spec.sha256}),
        encoding="utf-8",
    )
    assert _is_sfz_bank_ready(bank_dir, spec) is False

    # ensure_sfz_bank rejects a cached ZIP whose digest does not match spec.sha256
    cache_root = tmp_path / "cache_test"
    bad_zip = cache_root / "sfz" / spec.filename
    bad_zip.parent.mkdir(parents=True)
    bad_zip.write_bytes(b"0" * spec.min_bytes)
    download_called = False

    def fail_download(*_args, **_kwargs):
        nonlocal download_called
        download_called = True
        raise RuntimeError("re-download triggered for untrusted cached zip")

    from vibewhl import assets as assets_mod

    monkeypatch.setattr(assets_mod, "_download_atomic", fail_download)
    with pytest.raises(RuntimeError, match="re-download triggered"):
        ensure_sfz_bank("sso", cache_dir=cache_root)
    assert download_called is True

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
