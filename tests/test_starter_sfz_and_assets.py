"""Tests for Option A soundbank dir placement, version locking, and bundled offline starter SFZ patches."""

from __future__ import annotations

import hashlib
import io
import json
import os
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
    ensure_ir,
    ensure_sfz_bank,
    ensure_soundfont,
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
            assert spec.version != "latest", (
                f"{reg_name}[{name}] must not use unpinned 'latest' version"
            )
            assert spec.url.startswith("https://"), (
                f"{reg_name}[{name}] URL must use https://: {spec.url}"
            )
            for mirror in spec.mirrors:
                assert mirror.startswith("https://"), (
                    f"{reg_name}[{name}] mirror must use https://: {mirror}"
                )
            assert _SHA256_LOWER_RE.fullmatch(spec.sha256), (
                f"{reg_name}[{name}] must pin a 64-character lowercase hex sha256; got {spec.sha256!r}"
            )
            assert "/refs/heads/" not in spec.url, (
                f"{name} uses unpinned branch archive URL"
            )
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
            return httpx.Response(
                302, headers={"Location": "http://example.com/cleartext.bin"}
            )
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
        return httpx.Response(
            302, headers={"Location": f"https://example.com/hop/{hop + 1}"}
        )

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
        json.dumps(
            {"name": spec.name, "version": "outdated-sha", "sha256": spec.sha256}
        ),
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
    assert {"piano", "steel_guitar", "strings", "cello", "violin", "drum_kit"}.issubset(
        patches
    )

    tl = Timeline(bpm=120.0)
    for name in ("piano", "steel_guitar", "strings", "drum_kit"):
        path = get_starter_sfz(name)
        assert path.exists()
        inst = SFZInstrument(path)
        pitch = 36 if name == "drum_kit" else 60
        notes = [
            NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=1.0, velocity=100)
        ]
        buf = inst.render(notes, timeline=tl, duration_beats=1.5, tail_seconds=0.0)
        assert buf.num_samples == tl.beats_to_samples(1.5)
        assert np.all(np.isfinite(buf.data))
        assert buf.peak_dbfs() > -30.0, f"Silent starter SFZ render for '{name}'"

    # list_soundbanks includes starter SFZ entries without creating ./soundbanks
    banks = list_soundbanks()
    assert "starter-sfz:piano" in banks
    assert banks["starter-sfz:piano"]["cached"] is True


def test_extract_zip_safe_valid_archive_including_small_high_ratio_and_empty_files(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "valid.zip"
    extract_dir = tmp_path / "extracted"
    sfz_text = (
        "<region> sample=violin.wav\n" * 4000
    )  # ~108 KiB, compresses at high ratio (< 1 MiB)
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        zf.writestr("bank/", "")
        zf.writestr("bank/violin.sfz", sfz_text)
        zf.writestr("bank/empty.txt", b"")
        zf.writestr("bank/sub/sample.bin", b"\x01\x02\x03\x04")

    _extract_zip_safe(zip_path, extract_dir)
    assert (extract_dir / "bank" / "violin.sfz").read_text(encoding="utf-8") == sfz_text
    assert (extract_dir / "bank" / "empty.txt").read_bytes() == b""
    assert (
        extract_dir / "bank" / "sub" / "sample.bin"
    ).read_bytes() == b"\x01\x02\x03\x04"


def test_extract_zip_safe_rejects_high_ratio_archive(tmp_path: Path) -> None:
    zip_path = tmp_path / "bomb.zip"
    extract_dir = tmp_path / "extract_bomb"
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        zf.writestr("zeros.bin", b"\x00" * (4 * 1024 * 1024))

    with pytest.raises(RuntimeError, match="compression ratio"):
        _extract_zip_safe(zip_path, extract_dir)
    assert not (extract_dir / "zeros.bin").exists()


def test_extract_zip_safe_rejects_entry_count_entry_size_and_total_size(
    tmp_path: Path,
) -> None:
    # 1. Excessive entry count
    many_zip = tmp_path / "many.zip"
    with zipfile.ZipFile(many_zip, "w") as zf:
        for idx in range(5):
            zf.writestr(f"f{idx}.txt", "x")
    with pytest.raises(RuntimeError, match="too many entries"):
        _extract_zip_safe(many_zip, tmp_path / "out_many", max_entries=3)

    # 2. Oversized single entry
    big_entry_zip = tmp_path / "big_entry.zip"
    with zipfile.ZipFile(big_entry_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("big.bin", b"A" * 4096)
    out_entry = tmp_path / "out_entry"
    with pytest.raises(RuntimeError, match="maximum entry size"):
        _extract_zip_safe(big_entry_zip, out_entry, max_entry_bytes=2048)
    assert not (out_entry / "big.bin").exists()

    # 3. Oversized total payload across multiple entries
    big_total_zip = tmp_path / "big_total.zip"
    with zipfile.ZipFile(big_total_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("part1.bin", b"A" * 2048)
        zf.writestr("part2.bin", b"B" * 2048)
    out_total = tmp_path / "out_total"
    with pytest.raises(RuntimeError, match="maximum total extracted size"):
        _extract_zip_safe(
            big_total_zip, out_total, max_entry_bytes=4096, max_total_bytes=3000
        )
    assert not (out_total / "part1.bin").exists()
    assert not (out_total / "part2.bin").exists()


def test_extract_zip_safe_streaming_catches_spoofed_header_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path = tmp_path / "spoofed.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("first.bin", os.urandom(1024))
        zf.writestr("second.bin", b"tiny-declared")

    orig_open = zipfile.ZipFile.open

    def spoofed_open(
        self: zipfile.ZipFile, name: str | zipfile.ZipInfo, mode: str = "r"
    ):
        filename = name.filename if isinstance(name, zipfile.ZipInfo) else name
        if filename == "second.bin":
            return io.BytesIO(b"\x5a" * (200 * 1024))
        return orig_open(self, name, mode)

    monkeypatch.setattr(zipfile.ZipFile, "open", spoofed_open)

    extract_dir = tmp_path / "spoofed_out"
    with pytest.raises(RuntimeError, match="maximum entry size"):
        _extract_zip_safe(zip_path, extract_dir, max_entry_bytes=64 * 1024)
    assert not (extract_dir / "first.bin").exists()
    assert not (extract_dir / "second.bin").exists()


def test_download_atomic_enforces_max_bytes_with_and_without_content_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload_4mib = b"\x5a" * (4 * 1024 * 1024)
    payload_ok = b"\x2a" * 4096
    sha_ok = hashlib.sha256(payload_ok).hexdigest()
    sha_dummy = "a" * 64

    class _StreamBody(httpx.SyncByteStream):
        def __init__(self, data: bytes) -> None:
            self._data = data

        def __iter__(self):
            for offset in range(0, len(self._data), 65536):
                yield self._data[offset : offset + 65536]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oversized-header":
            return httpx.Response(
                200,
                headers={"Content-Length": str(len(payload_4mib))},
                stream=_StreamBody(payload_4mib),
                request=request,
            )
        if request.url.path == "/oversized-stream":
            return httpx.Response(
                200,
                stream=_StreamBody(payload_4mib),
                request=request,
            )
        if request.url.path == "/ok":
            return httpx.Response(
                200,
                headers={"Content-Length": str(len(payload_ok))},
                content=payload_ok,
                request=request,
            )
        return httpx.Response(404, request=request)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: real_client(transport=transport, **kw),
    )

    base_url = "https://example.invalid"

    # 1. Oversized with Content-Length header
    dest_hdr = tmp_path / "oversized_hdr.bin"
    with pytest.raises(RuntimeError, match="exceeds maximum allowed size"):
        _download_atomic(
            f"{base_url}/oversized-header",
            dest_hdr,
            min_bytes=1024,
            max_bytes=1024 * 1024,
            sha256=sha_dummy,
        )
    assert not dest_hdr.exists()
    assert not list(tmp_path.glob(".oversized_hdr.bin.*.tmp"))

    # 2. Oversized streamed response without Content-Length header
    dest_stream = tmp_path / "oversized_stream.bin"
    with pytest.raises(RuntimeError, match="exceeds maximum allowed size"):
        _download_atomic(
            f"{base_url}/oversized-stream",
            dest_stream,
            min_bytes=1024,
            max_bytes=1024 * 1024,
            sha256=sha_dummy,
        )
    assert not dest_stream.exists()
    assert not list(tmp_path.glob(".oversized_stream.bin.*.tmp"))

    # 3. Valid download within [min_bytes, max_bytes]
    dest_ok = tmp_path / "valid.bin"
    path, digest = _download_atomic(
        f"{base_url}/ok",
        dest_ok,
        min_bytes=1024,
        max_bytes=1024 * 1024,
        sha256=sha_ok,
    )
    assert path == dest_ok
    assert digest == sha_ok
    assert dest_ok.read_bytes() == payload_ok
    assert not list(tmp_path.glob(".valid.bin.*.tmp"))


def test_asset_spec_max_bytes_propagated_to_download_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vibewhl import assets

    seen_max_bytes: list[int | None] = []

    def fake_download(_url: str, dest: Path, **kwargs: object) -> tuple[Path, str]:
        seen_max_bytes.append(kwargs.get("max_bytes"))  # type: ignore[arg-type]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest, "w") as zf:
                zf.writestr("patch.sfz", "<region> sample=a.wav\n")
        elif dest.name.endswith(".candidate"):
            import soundfile as sf

            sf.write(dest, np.zeros((128, 2), dtype=np.float32), 48000, format="WAV")
        else:
            dest.write_bytes(b"\x00" * 2048)
        return dest, "deadbeef"

    monkeypatch.setattr(assets, "_download_atomic", fake_download)

    sf2_spec = AssetSpec(
        name="test-sf2",
        filename="test.sf2",
        url="https://example.invalid/test.sf2",
        license="MIT",
        version="1.0",
        sha256="a" * 64,
        min_bytes=1024,
        max_bytes=123_456,
    )
    sfz_spec = AssetSpec(
        name="test-sfz",
        filename="test.zip",
        url="https://example.invalid/test.zip",
        license="MIT",
        version="1.0",
        sha256="b" * 64,
        min_bytes=16,
        max_bytes=234_567,
    )
    ir_spec = AssetSpec(
        name="test-ir",
        filename="test.wav",
        url="https://example.invalid/test.wav",
        license="MIT",
        version="1.0",
        sha256="c" * 64,
        min_bytes=16,
        max_bytes=345_678,
    )

    monkeypatch.setitem(SOUNDFONT_REGISTRY, "test-sf2", sf2_spec)
    monkeypatch.setitem(SFZ_BANK_REGISTRY, "test-sfz", sfz_spec)
    monkeypatch.setitem(IR_REGISTRY, "test-ir", ir_spec)

    ensure_soundfont("test-sf2", cache_dir=tmp_path)
    ensure_sfz_bank("test-sfz", cache_dir=tmp_path)
    ensure_ir("test-ir", cache_dir=tmp_path)

    assert seen_max_bytes == [123_456, 234_567, 345_678]


def test_asset_and_synth_lookup_errors_include_fuzzy_suggestions(
    tmp_path: Path,
) -> None:
    from vibewhl.assets import ensure_ir, ensure_sfz_bank, ensure_soundfont
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth

    with pytest.raises(
        ValueError,
        match=r"Unknown SoundFont 'generaluser-g'.*Did you mean:.*'generaluser-gs'",
    ):
        ensure_soundfont("generaluser-g", cache_dir=tmp_path)

    with pytest.raises(ValueError) as sfz_exc:
        ensure_sfz_bank("salamander-pian", cache_dir=tmp_path)
    sfz_msg = str(sfz_exc.value)
    assert "Unknown SFZ bank 'salamander-pian'." in sfz_msg
    assert "Did you mean:" in sfz_msg
    assert "salamander-piano" in sfz_msg
    # Large SFZ registry is capped instead of dumping all 50+ keys.
    assert f"of {len(SFZ_BANK_REGISTRY)})" in sfz_msg

    with pytest.raises(
        ValueError,
        match=r"Unknown OpenAIR IR 'openair-york-minste'.*Did you mean:.*'openair-york-minster'",
    ):
        ensure_ir("openair-york-minste", cache_dir=tmp_path)

    with pytest.raises(ValueError) as synth_exc:
        Synth("supersw")
    synth_msg = str(synth_exc.value)
    assert "Unknown synth preset 'supersw'." in synth_msg
    assert "Did you mean:" in synth_msg
    assert "'supersaw'" in synth_msg
    if len(SYNTH_PRESETS) > 12:
        assert f"of {len(SYNTH_PRESETS)})" in synth_msg
