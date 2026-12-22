"""Tests for Option A soundbank dir placement, version locking, and bundled offline starter SFZ patches."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import numpy as np
import pytest
from platformdirs import user_data_dir
from typer.testing import CliRunner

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
    AssetSpec,
    _download_atomic,
    _extract_zip_safe,
    _is_sfz_bank_ready,
    create_http_client,
    ensure_sfz_bank,
)
from vibewhl.cli import app as cli_app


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


class _CountingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address, handler_cls) -> None:
        super().__init__(server_address, handler_cls)
        self.accepted_connections = 0
        self._conn_lock = threading.Lock()

    def get_request(self):
        sock, addr = super().get_request()
        with self._conn_lock:
            self.accepted_connections += 1
        return sock, addr


def test_download_atomic_pools_connections_and_avoids_module_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"vibewhl-pooled-payload" * 128

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def forbid_module_stream(*_args, **_kwargs):
        raise AssertionError("module-level httpx.stream must not be called")

    monkeypatch.setattr(httpx, "stream", forbid_module_stream)

    server = _CountingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        expected_sha = hashlib.sha256(payload).hexdigest()
        # Shared pooled client reuses a single TCP connection across 4 downloads.
        with create_http_client() as client:
            for idx in range(4):
                dest = tmp_path / f"asset_{idx}.bin"
                path, digest = _download_atomic(
                    f"http://127.0.0.1:{port}/file_{idx}",
                    dest,
                    min_bytes=128,
                    sha256=expected_sha,
                    client=client,
                )
                assert path == dest
                assert digest == expected_sha
                assert dest.read_bytes() == payload
        assert server.accepted_connections == 1

        # Default managed client path (client=None) also avoids module-level httpx.stream.
        dest_default = tmp_path / "default_client.bin"
        _, digest_default = _download_atomic(
            f"http://127.0.0.1:{port}/default",
            dest_default,
            min_bytes=128,
            sha256=expected_sha,
        )
        assert digest_default == expected_sha
        assert list(tmp_path.rglob("*.part")) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_download_atomic_mirror_fallback_and_part_file_cleanup(tmp_path: Path) -> None:
    good_payload = b"valid-mirror-bytes" * 200
    good_sha = hashlib.sha256(good_payload).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/bad-sha":
                body = b"corrupt-payload" * 200
            elif self.path == "/too-small":
                body = b"tiny"
            elif self.path == "/good":
                body = good_payload
            else:
                body = b"error"
                self.send_response(500)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = _CountingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        dest = tmp_path / "recovered.bin"
        path, digest = _download_atomic(
            f"http://127.0.0.1:{port}/bad-sha",
            dest,
            min_bytes=128,
            sha256=good_sha,
            mirrors=(
                f"http://127.0.0.1:{port}/too-small",
                f"http://127.0.0.1:{port}/good",
            ),
        )
        assert path == dest
        assert digest == good_sha
        assert dest.read_bytes() == good_payload
        assert list(tmp_path.rglob("*.part")) == []

        # When all candidates fail, no .part file is left behind.
        failed_dest = tmp_path / "failed.bin"
        with pytest.raises(RuntimeError, match="too small"):
            _download_atomic(
                f"http://127.0.0.1:{port}/bad-sha",
                failed_dest,
                min_bytes=128,
                sha256=good_sha,
                mirrors=(f"http://127.0.0.1:{port}/too-small",),
            )
        assert not failed_dest.exists()
        assert list(tmp_path.rglob("*.part")) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_ensure_sfz_bank_per_bank_locking_serializes_same_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("sso/violin.sfz", "<region> sample=violin.wav\n")
        zf.writestr("sso/violin.wav", b"\x00" * 2048)
    zip_bytes = buf.getvalue()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    hits = 0
    hits_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            nonlocal hits
            with hits_lock:
                hits += 1
            time.sleep(0.08)
            self.send_response(200)
            self.send_header("Content-Length", str(len(zip_bytes)))
            self.end_headers()
            self.wfile.write(zip_bytes)

    server = _CountingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setitem(
            SFZ_BANK_REGISTRY,
            "sso",
            AssetSpec(
                name="sso",
                filename="sso-test.zip",
                url=f"http://127.0.0.1:{port}/sso-test.zip",
                license="test",
                version="test-v1",
                sha256=zip_sha,
                min_bytes=64,
            ),
        )
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(ensure_sfz_bank, "sso", cache_dir=tmp_path)
                for _ in range(4)
            ]
            dirs = [f.result() for f in futures]

        assert len(set(dirs)) == 1
        assert hits == 1
        assert _is_sfz_bank_ready(dirs[0], SFZ_BANK_REGISTRY["sso"])
        assert list(tmp_path.rglob("*.part")) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_fetch_assets_cli_downloads_sfz_and_soundfont_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vibewhl.cli as cli_mod

    barrier = threading.Barrier(2, timeout=5.0)
    seen_clients: list[httpx.Client | None] = []
    clients_lock = threading.Lock()

    def fake_ensure_sfz_bank(
        name: str,
        *,
        cache_dir: str | Path | None = None,
        force: bool = False,
        client: httpx.Client | None = None,
    ) -> Path:
        barrier.wait()
        # Finish SFZ after SF2 to verify CLI output order stays deterministic.
        time.sleep(0.05)
        with clients_lock:
            seen_clients.append(client)
        bank_dir = Path(cache_dir or tmp_path) / "sfz" / name
        bank_dir.mkdir(parents=True, exist_ok=True)
        (bank_dir / "violin.sfz").write_text("<region>\n", encoding="utf-8")
        return bank_dir

    def fake_ensure_soundfont(
        name: str,
        *,
        cache_dir: str | Path | None = None,
        force: bool = False,
        client: httpx.Client | None = None,
    ) -> Path:
        barrier.wait()
        with clients_lock:
            seen_clients.append(client)
        sf2 = Path(cache_dir or tmp_path) / "soundfonts" / f"{name}.sf2"
        sf2.parent.mkdir(parents=True, exist_ok=True)
        sf2.write_bytes(b"\x00" * 1024)
        return sf2

    monkeypatch.setattr(cli_mod, "ensure_sfz_bank", fake_ensure_sfz_bank)
    monkeypatch.setattr(cli_mod, "ensure_soundfont", fake_ensure_soundfont)

    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        ["fetch-assets", "--sfz", "sso", "--soundfont", "generaluser-gs", "--dir", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0].startswith("Ready SFZ bank 'sso':")
    assert "(1 .sfz patches)" in lines[0]
    assert lines[1].startswith("Ready SF2 'generaluser-gs':")
    assert len(seen_clients) == 2
    assert isinstance(seen_clients[0], httpx.Client)
    assert seen_clients[0] is seen_clients[1]
