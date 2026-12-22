"""Tests for multi-genre soundbank palettes and console presets."""

from __future__ import annotations

import hashlib
import io
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vibewhl.assets import SFZ_BANK_REGISTRY, AssetSpec, _is_sfz_bank_ready
from vibewhl.core.session import Session
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    configure_genre_console,
    ensure_genre_banks,
    get_genre_palette,
)


def _make_sfz_zip_bytes(bank_name: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{bank_name}/patch.sfz", f"<region> sample={bank_name}.wav\n")
        zf.writestr(f"{bank_name}/{bank_name}.wav", b"\x00" * 2048)
    return buf.getvalue()


class _CountingThreadingHTTPServer(ThreadingHTTPServer):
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
    assert "space" in info["buses"] and info["buses"]["space"]["is_aux"] is True
    assert "delay" in info["buses"] and info["buses"]["delay"]["is_aux"] is True
    assert "drums" in info["buses"] and "bass" in info["buses"] and "inst" in info["buses"]

    with pytest.raises(ValueError):
        get_genre_palette("nonexistent_genre")


def test_ensure_genre_banks_parallel_order_and_pooled_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pal = get_genre_palette("jazz_lofi")
    payloads = {bank: _make_sfz_zip_bytes(bank) for bank in pal.sfz_banks}
    # Reverse latencies so later banks finish before earlier banks.
    delays = {
        bank: 0.04 * (len(pal.sfz_banks) - idx)
        for idx, bank in enumerate(pal.sfz_banks)
    }

    lock = threading.Lock()
    active = 0
    max_active = 0
    request_count = 0

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            nonlocal active, max_active, request_count
            bank = self.path.lstrip("/").removesuffix(".zip")
            data = payloads[bank]
            with lock:
                active += 1
                max_active = max(max_active, active)
                request_count += 1
            try:
                time.sleep(delays[bank])
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            finally:
                with lock:
                    active -= 1

    server = _CountingThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        for bank in pal.sfz_banks:
            digest = hashlib.sha256(payloads[bank]).hexdigest()
            monkeypatch.setitem(
                SFZ_BANK_REGISTRY,
                bank,
                AssetSpec(
                    name=bank,
                    filename=f"{bank}.zip",
                    url=f"http://127.0.0.1:{port}/{bank}.zip",
                    license="test",
                    version="test-v1",
                    sha256=digest,
                    min_bytes=64,
                ),
            )

        result = ensure_genre_banks("jazz_lofi", cache_dir=tmp_path, max_workers=4)

        assert list(result.keys()) == list(pal.sfz_banks)
        assert max_active >= 2
        assert max_active <= 4
        assert request_count == len(pal.sfz_banks)
        # 5 banks with max_workers=4 must reuse at least one pooled keep-alive connection.
        assert server.accepted_connections < request_count

        for bank, bank_dir in result.items():
            assert _is_sfz_bank_ready(bank_dir, SFZ_BANK_REGISTRY[bank])
        assert list(tmp_path.rglob("*.part")) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_ensure_genre_banks_mirror_fallback_and_deterministic_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pal = get_genre_palette("orchestral")  # 3 banks: salamander-piano, sso, vsco2-ce
    payloads = {bank: _make_sfz_zip_bytes(bank) for bank in pal.sfz_banks}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/fail-slow/"):
                time.sleep(0.08)
                body = b"slow failure"
                self.send_response(500)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/fail-fast/"):
                body = b"fast failure"
                self.send_response(503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/corrupt/"):
                body = b"not a valid archive"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            bank = self.path.removeprefix("/ok/").removesuffix(".zip")
            data = payloads[bank]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = _CountingThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Case 1: One bank has a corrupt primary URL but a healthy mirror -> succeeds cleanly.
        fallback_dir = tmp_path / "fallback"
        for idx, bank in enumerate(pal.sfz_banks):
            digest = hashlib.sha256(payloads[bank]).hexdigest()
            url = (
                f"http://127.0.0.1:{port}/corrupt/{bank}.zip"
                if idx == 1
                else f"http://127.0.0.1:{port}/ok/{bank}.zip"
            )
            mirrors = (f"http://127.0.0.1:{port}/ok/{bank}.zip",) if idx == 1 else ()
            monkeypatch.setitem(
                SFZ_BANK_REGISTRY,
                bank,
                AssetSpec(
                    name=bank,
                    filename=f"{bank}.zip",
                    url=url,
                    mirrors=mirrors,
                    license="test",
                    version="test-v1",
                    sha256=digest,
                    min_bytes=64,
                ),
            )

        res = ensure_genre_banks("orchestral", cache_dir=fallback_dir)
        assert list(res.keys()) == list(pal.sfz_banks)
        assert list(fallback_dir.rglob("*.part")) == []

        # Case 2: Bank 0 fails slowly (HTTP 500), bank 1 succeeds, bank 2 fails quickly (HTTP 503).
        # Deterministic error propagation must raise bank 0's 500 error, and bank 1 remains intact.
        err_dir = tmp_path / "errors"
        for idx, bank in enumerate(pal.sfz_banks):
            digest = hashlib.sha256(payloads[bank]).hexdigest()
            if idx == 0:
                url = f"http://127.0.0.1:{port}/fail-slow/{bank}.zip"
            elif idx == 2:
                url = f"http://127.0.0.1:{port}/fail-fast/{bank}.zip"
            else:
                url = f"http://127.0.0.1:{port}/ok/{bank}.zip"
            monkeypatch.setitem(
                SFZ_BANK_REGISTRY,
                bank,
                AssetSpec(
                    name=bank,
                    filename=f"{bank}.zip",
                    url=url,
                    license="test",
                    version="test-v1",
                    sha256=digest,
                    min_bytes=64,
                ),
            )

        with pytest.raises(Exception, match="500"):
            ensure_genre_banks("orchestral", cache_dir=err_dir)

        sibling_bank = pal.sfz_banks[1]
        assert _is_sfz_bank_ready(err_dir / "sfz" / sibling_bank, SFZ_BANK_REGISTRY[sibling_bank])
        assert list(err_dir.rglob("*.part")) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_ensure_genre_banks_rejects_non_positive_max_workers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_workers"):
        ensure_genre_banks("orchestral", cache_dir=tmp_path, max_workers=0)
