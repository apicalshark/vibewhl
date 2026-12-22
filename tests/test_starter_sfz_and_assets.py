"""Tests for Option A soundbank dir placement, version locking, and bundled offline starter SFZ patches."""

from __future__ import annotations

import io
import json
import os
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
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


def test_extract_zip_safe_valid_archive_including_small_high_ratio_and_empty_files(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "valid.zip"
    extract_dir = tmp_path / "extracted"
    sfz_text = "<region> sample=violin.wav\n" * 4000  # ~108 KiB, compresses at high ratio (< 1 MiB)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("bank/", "")
        zf.writestr("bank/violin.sfz", sfz_text)
        zf.writestr("bank/empty.txt", b"")
        zf.writestr("bank/sub/sample.bin", b"\x01\x02\x03\x04")

    _extract_zip_safe(zip_path, extract_dir)
    assert (extract_dir / "bank" / "violin.sfz").read_text(encoding="utf-8") == sfz_text
    assert (extract_dir / "bank" / "empty.txt").read_bytes() == b""
    assert (extract_dir / "bank" / "sub" / "sample.bin").read_bytes() == b"\x01\x02\x03\x04"


def test_extract_zip_safe_rejects_high_ratio_archive(tmp_path: Path) -> None:
    zip_path = tmp_path / "bomb.zip"
    extract_dir = tmp_path / "extract_bomb"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("zeros.bin", b"\x00" * (4 * 1024 * 1024))

    with pytest.raises(RuntimeError, match="compression ratio"):
        _extract_zip_safe(zip_path, extract_dir)
    assert not (extract_dir / "zeros.bin").exists()


def test_extract_zip_safe_rejects_entry_count_entry_size_and_total_size(tmp_path: Path) -> None:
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
        _extract_zip_safe(big_total_zip, out_total, max_entry_bytes=4096, max_total_bytes=3000)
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

    def spoofed_open(self: zipfile.ZipFile, name: str | zipfile.ZipInfo, mode: str = "r"):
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
    tmp_path: Path,
) -> None:
    payload_4mib = b"\x5a" * (4 * 1024 * 1024)
    payload_ok = b"\x2a" * 4096

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/oversized-header":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload_4mib)))
                self.end_headers()
                try:
                    self.wfile.write(payload_4mib)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path == "/oversized-stream":
                # HTTP/1.0 response without Content-Length streams until closed
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                try:
                    for offset in range(0, len(payload_4mib), 65536):
                        self.wfile.write(payload_4mib[offset : offset + 65536])
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path == "/ok":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload_ok)))
                self.end_headers()
                self.wfile.write(payload_ok)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"

        # 1. Oversized with Content-Length header
        dest_hdr = tmp_path / "oversized_hdr.bin"
        with pytest.raises(RuntimeError, match="exceeds maximum allowed size"):
            _download_atomic(
                f"{base_url}/oversized-header",
                dest_hdr,
                min_bytes=1024,
                max_bytes=1024 * 1024,
            )
        assert not dest_hdr.exists()
        assert not dest_hdr.with_suffix(dest_hdr.suffix + ".part").exists()

        # 2. Oversized streamed response without Content-Length header
        dest_stream = tmp_path / "oversized_stream.bin"
        with pytest.raises(RuntimeError, match="exceeds maximum allowed size"):
            _download_atomic(
                f"{base_url}/oversized-stream",
                dest_stream,
                min_bytes=1024,
                max_bytes=1024 * 1024,
            )
        assert not dest_stream.exists()
        assert not dest_stream.with_suffix(dest_stream.suffix + ".part").exists()

        # 3. Valid download within [min_bytes, max_bytes]
        dest_ok = tmp_path / "valid.bin"
        path, _digest = _download_atomic(
            f"{base_url}/ok",
            dest_ok,
            min_bytes=1024,
            max_bytes=1024 * 1024,
        )
        assert path == dest_ok
        assert dest_ok.read_bytes() == payload_ok
        assert not dest_ok.with_suffix(dest_ok.suffix + ".part").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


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
        min_bytes=1024,
        max_bytes=123_456,
    )
    sfz_spec = AssetSpec(
        name="test-sfz",
        filename="test.zip",
        url="https://example.invalid/test.zip",
        license="MIT",
        version="1.0",
        min_bytes=16,
        max_bytes=234_567,
    )
    ir_spec = AssetSpec(
        name="test-ir",
        filename="test.wav",
        url="https://example.invalid/test.wav",
        license="MIT",
        version="1.0",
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

