"""Tests for Option A soundbank dir placement, version locking, and bundled offline starter SFZ patches."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Self

import httpx
import numpy as np
import pytest
import soundfile as sf
from platformdirs import user_data_dir
from typer.testing import CliRunner

from vibewhl import (
    IR_REGISTRY,
    SAMPLE_RATE,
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
    DEFAULT_SOUNDFONT,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    OfflineAssetError,
    _download_atomic,
    _extract_zip_safe,
    _is_sfz_bank_ready,
    ensure_ir,
    ensure_sfz_bank,
    ensure_soundfont,
)
from vibewhl.cli import _TerminalProgress, app
from vibewhl.instruments.genres import ensure_genre_banks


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

    # Matching manifest version and pinned sha256 -> ready
    manifest_path = bank_dir / BANK_MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps({"name": spec.name, "version": spec.version, "sha256": spec.sha256 or "abc"}),
        encoding="utf-8",
    )
    assert _is_sfz_bank_ready(bank_dir, spec) is True

    # Stale manifest version -> invalidated
    manifest_path.write_text(
        json.dumps({"name": spec.name, "version": "outdated-sha", "sha256": spec.sha256 or "abc"}),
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


class _FakeStreamResponse:
    """Minimal fake httpx streaming response for deterministic downloader tests."""

    def __init__(
        self,
        url: str,
        *,
        status_code: int = 200,
        chunks: list[bytes | Exception] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.url = httpx.URL(url)
        self.status_code = status_code
        self._chunks = chunks or []
        self.headers = httpx.Headers(headers or {})
        self.request = httpx.Request("GET", url)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self.request,
                response=httpx.Response(
                    self.status_code,
                    headers=self.headers,
                    request=self.request,
                ),
            )

    def iter_bytes(self, chunk_size: int = 65536):
        del chunk_size
        for item in self._chunks:
            if isinstance(item, Exception):
                raise item
            yield item


def test_download_atomic_retries_transient_errors_with_backoff_and_mirror_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"A" * 2048
    expected_sha = hashlib.sha256(payload).hexdigest()
    primary = "https://primary.example.com/bank.zip"
    mirror = "https://mirror.example.com/bank.zip"

    calls: list[tuple[str, str | None]] = []
    sleeps: list[float] = []

    def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("vibewhl.assets.time.sleep", fake_sleep)
    monkeypatch.setattr("vibewhl.assets.random.uniform", lambda _a, b: b)

    def fake_stream(method: str, url: str, **kwargs):
        assert method == "GET"
        headers = kwargs.get("headers") or {}
        calls.append((url, headers.get("Range")))
        if url == primary:
            idx = sum(1 for u, _ in calls if u == primary)
            if idx == 1:
                raise httpx.ReadTimeout("timed out")
            if idx == 2:
                return _FakeStreamResponse(url, status_code=429, headers={"Retry-After": "1.5"})
            if idx == 3:
                return _FakeStreamResponse(url, status_code=503)
            return _FakeStreamResponse(url, status_code=502)
        return _FakeStreamResponse(
            url,
            status_code=200,
            chunks=[payload[:1024], payload[1024:]],
            headers={"Content-Length": str(len(payload))},
        )

    monkeypatch.setattr("vibewhl.assets.httpx.stream", fake_stream)

    dest = tmp_path / "bank.zip"
    progress_events: list[tuple[int, int | None]] = []
    out_path, digest = _download_atomic(
        primary,
        dest,
        min_bytes=1024,
        sha256=expected_sha,
        mirrors=(mirror,),
        max_retries=3,
        backoff_base=0.5,
        backoff_max=10.0,
        progress_callback=lambda done, total: progress_events.append((done, total)),
    )

    assert out_path == dest
    assert digest == expected_sha
    assert dest.read_bytes() == payload
    # Primary tried 4 times (initial + 3 retries), then mirror succeeded
    assert [u for u, _ in calls] == [primary, primary, primary, primary, mirror]
    # 3 backoff sleeps on primary: attempt 0 -> 0.5 + 0.125 = 0.625, attempt 1 -> Retry-After 1.5, attempt 2 -> 2.0 + 0.5 = 2.5
    assert sleeps == pytest.approx([0.625, 1.5, 2.5])
    assert progress_events[0] == (0, len(payload))
    assert progress_events[-1] == (len(payload), len(payload))


def test_download_atomic_resumes_from_part_file_with_http_206(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"0123456789abcdef" * 200  # 3200 bytes
    expected_sha = hashlib.sha256(payload).hexdigest()
    url = "https://cdn.example.com/archive.zip"
    dest = tmp_path / "archive.zip"
    part = dest.with_suffix(dest.suffix + ".part")

    seen_ranges: list[str | None] = []
    attempt_num = 0

    def fake_stream(_method: str, req_url: str, **kwargs):
        nonlocal attempt_num
        attempt_num += 1
        headers = kwargs.get("headers") or {}
        seen_ranges.append(headers.get("Range"))
        if attempt_num == 1:
            return _FakeStreamResponse(
                req_url,
                status_code=200,
                chunks=[payload[:1200], httpx.RemoteProtocolError("connection dropped")],
                headers={"Content-Length": str(len(payload))},
            )
        assert headers.get("Range") == "bytes=1200-"
        return _FakeStreamResponse(
            req_url,
            status_code=206,
            chunks=[payload[1200:]],
            headers={
                "Content-Range": f"bytes 1200-{len(payload) - 1}/{len(payload)}",
                "Content-Length": str(len(payload) - 1200),
            },
        )

    monkeypatch.setattr("vibewhl.assets.httpx.stream", fake_stream)

    progress_events: list[tuple[int, int | None]] = []
    out_path, digest = _download_atomic(
        url,
        dest,
        min_bytes=1024,
        sha256=expected_sha,
        backoff_base=0.0,
        progress_callback=lambda done, total: progress_events.append((done, total)),
    )

    assert out_path == dest
    assert digest == expected_sha
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert seen_ranges == [None, "bytes=1200-"]
    assert (1200, len(payload)) in progress_events
    assert progress_events[-1] == (len(payload), len(payload))


def test_download_atomic_falls_back_to_full_download_on_http_200_and_416(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"Z" * 2048
    expected_sha = hashlib.sha256(payload).hexdigest()
    url = "https://cdn.example.com/full.zip"

    # Case 1: Server ignores Range and responds with 200 OK
    dest_200 = tmp_path / "case200.zip"
    part_200 = dest_200.with_suffix(dest_200.suffix + ".part")
    part_200.write_bytes(b"stale-prefix")
    ranges_200: list[str | None] = []

    def fake_stream_200(_method: str, req_url: str, **kwargs):
        ranges_200.append((kwargs.get("headers") or {}).get("Range"))
        return _FakeStreamResponse(
            req_url,
            status_code=200,
            chunks=[payload],
            headers={"Content-Length": str(len(payload))},
        )

    monkeypatch.setattr("vibewhl.assets.httpx.stream", fake_stream_200)
    _, digest_200 = _download_atomic(
        url, dest_200, min_bytes=1024, sha256=expected_sha, backoff_base=0.0
    )
    assert digest_200 == expected_sha
    assert dest_200.read_bytes() == payload
    assert ranges_200 == [f"bytes={len(b'stale-prefix')}-"]

    # Case 2: Server returns 416 Range Not Satisfiable -> delete .part and restart cleanly
    dest_416 = tmp_path / "case416.zip"
    part_416 = dest_416.with_suffix(dest_416.suffix + ".part")
    part_416.write_bytes(b"X" * 4096)
    ranges_416: list[str | None] = []

    def fake_stream_416(_method: str, req_url: str, **kwargs):
        rng = (kwargs.get("headers") or {}).get("Range")
        ranges_416.append(rng)
        if rng is not None:
            return _FakeStreamResponse(req_url, status_code=416)
        return _FakeStreamResponse(
            req_url,
            status_code=200,
            chunks=[payload],
            headers={"Content-Length": str(len(payload))},
        )

    monkeypatch.setattr("vibewhl.assets.httpx.stream", fake_stream_416)
    _, digest_416 = _download_atomic(
        url, dest_416, min_bytes=1024, sha256=expected_sha, backoff_base=0.0
    )
    assert digest_416 == expected_sha
    assert dest_416.read_bytes() == payload
    assert ranges_416 == ["bytes=4096-", None]


def test_download_atomic_enforces_https_and_cleans_corrupt_part_on_sha256_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"B" * 2048
    expected_sha = hashlib.sha256(payload).hexdigest()

    # Plain http:// rejected by default before any network call
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("httpx.stream must not be called for plain http://")

    monkeypatch.setattr("vibewhl.assets.httpx.stream", fail_if_called)
    with pytest.raises(ValueError, match="HTTPS is required"):
        _download_atomic("http://insecure.example.com/file.zip", tmp_path / "insecure.zip")

    # Explicit allow_http=True permits http://
    monkeypatch.setattr(
        "vibewhl.assets.httpx.stream",
        lambda _m, u, **_kw: _FakeStreamResponse(u, status_code=200, chunks=[payload]),
    )
    dest_http = tmp_path / "allowed_http.zip"
    _, digest_http = _download_atomic(
        "http://insecure.example.com/file.zip",
        dest_http,
        min_bytes=1024,
        sha256=expected_sha,
        allow_http=True,
    )
    assert digest_http == expected_sha

    # HTTPS -> HTTP redirect downgrade rejected by default
    monkeypatch.setattr(
        "vibewhl.assets.httpx.stream",
        lambda _m, _u, **_kw: _FakeStreamResponse(
            "http://downgraded.example.com/file.zip", status_code=200, chunks=[payload]
        ),
    )
    with pytest.raises(ValueError, match="HTTPS is required"):
        _download_atomic("https://secure.example.com/file.zip", tmp_path / "downgraded.zip")

    # SHA-256 mismatch deletes corrupt .part file
    dest_bad = tmp_path / "corrupt.zip"
    part_bad = dest_bad.with_suffix(dest_bad.suffix + ".part")
    monkeypatch.setattr(
        "vibewhl.assets.httpx.stream",
        lambda _m, u, **_kw: _FakeStreamResponse(u, status_code=200, chunks=[payload]),
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _download_atomic(
            "https://secure.example.com/file.zip",
            dest_bad,
            min_bytes=1024,
            sha256="0" * 64,
        )
    assert not dest_bad.exists()
    assert not part_bad.exists()

    # Network error preserves .part file for resume
    dest_net = tmp_path / "interrupted.zip"
    part_net = dest_net.with_suffix(dest_net.suffix + ".part")
    monkeypatch.setattr(
        "vibewhl.assets.httpx.stream",
        lambda _m, u, **_kw: _FakeStreamResponse(
            u, status_code=200, chunks=[b"partial-bytes", httpx.ReadTimeout("stall")]
        ),
    )
    with pytest.raises(httpx.ReadTimeout):
        _download_atomic(
            "https://secure.example.com/file.zip",
            dest_net,
            min_bytes=1024,
            max_retries=0,
            backoff_base=0.0,
        )
    assert not dest_net.exists()
    assert part_net.exists()
    assert part_net.read_bytes() == b"partial-bytes"


def test_offline_mode_serves_cached_assets_without_httpx_and_fails_fast_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbid_network(*_args, **_kwargs):
        raise AssertionError("httpx.stream must never be invoked in offline mode")

    monkeypatch.setattr("vibewhl.assets.httpx.stream", forbid_network)

    # 1. Missing assets fail fast with OfflineAssetError under both offline=True and VIBEWHL_OFFLINE=1
    empty_dir = tmp_path / "empty"
    with pytest.raises(OfflineAssetError, match="Offline mode"):
        ensure_soundfont(DEFAULT_SOUNDFONT, cache_dir=empty_dir, offline=True)
    with pytest.raises(OfflineAssetError, match="Offline mode"):
        ensure_sfz_bank("sso", cache_dir=empty_dir, offline=True)
    with pytest.raises(OfflineAssetError, match="Offline mode"):
        ensure_ir("openair-york-minster", cache_dir=empty_dir, offline=True)
    with pytest.raises(OfflineAssetError, match="Offline mode"):
        ensure_genre_banks("orchestral", cache_dir=empty_dir, offline=True)

    monkeypatch.setenv("VIBEWHL_OFFLINE", "1")
    with pytest.raises(OfflineAssetError, match="Offline mode"):
        ensure_soundfont(DEFAULT_SOUNDFONT, cache_dir=empty_dir)
    with pytest.raises(OfflineAssetError, match="Offline mode"):
        ensure_sfz_bank("sso", cache_dir=empty_dir)
    with pytest.raises(OfflineAssetError, match="Offline mode"):
        ensure_ir("openair-york-minster", cache_dir=empty_dir)

    # 2. Cached valid assets succeed in offline mode with zero network calls
    cached_dir = tmp_path / "cached"
    sf_spec = SOUNDFONT_REGISTRY[DEFAULT_SOUNDFONT]
    sf_path = cached_dir / "soundfonts" / sf_spec.filename
    sf_path.parent.mkdir(parents=True, exist_ok=True)
    sf_bytes = b"SF2DATA"
    sf_path.write_bytes(sf_bytes)
    monkeypatch.setitem(
        SOUNDFONT_REGISTRY,
        DEFAULT_SOUNDFONT,
        type(sf_spec)(
            name=sf_spec.name,
            filename=sf_spec.filename,
            url=sf_spec.url,
            license=sf_spec.license,
            version=sf_spec.version,
            sha256=hashlib.sha256(sf_bytes).hexdigest(),
            min_bytes=len(sf_bytes),
        ),
    )
    assert ensure_soundfont(DEFAULT_SOUNDFONT, cache_dir=cached_dir) == sf_path
    assert ensure_soundfont(DEFAULT_SOUNDFONT, cache_dir=cached_dir, offline=True) == sf_path

    sso_spec = SFZ_BANK_REGISTRY["sso"]
    sso_dir = cached_dir / "sfz" / "sso"
    sso_dir.mkdir(parents=True, exist_ok=True)
    (sso_dir / "violin.sfz").write_text("<region> sample=a.wav\n", encoding="utf-8")
    (sso_dir / BANK_MANIFEST_FILENAME).write_text(
        json.dumps({"name": sso_spec.name, "version": sso_spec.version, "sha256": sso_spec.sha256}),
        encoding="utf-8",
    )
    assert ensure_sfz_bank("sso", cache_dir=cached_dir) == sso_dir

    ir_spec = IR_REGISTRY["openair-york-minster"]
    ir_path = cached_dir / "irs" / ir_spec.filename
    ir_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(ir_path, np.zeros((256, 2), dtype=np.float32), SAMPLE_RATE, format="WAV")
    ir_sha = hashlib.sha256(ir_path.read_bytes()).hexdigest()
    monkeypatch.setitem(
        IR_REGISTRY,
        "openair-york-minster",
        type(ir_spec)(
            name=ir_spec.name,
            filename=ir_spec.filename,
            url=ir_spec.url,
            license=ir_spec.license,
            version=ir_spec.version,
            sha256=ir_sha,
            min_bytes=128,
        ),
    )
    assert ensure_ir("openair-york-minster", cache_dir=cached_dir) == ir_path


def test_all_78_registry_entries_enforce_https_and_pin_sha256() -> None:
    sha256_pattern = re.compile(r"^[0-9a-f]{64}$")
    total = 0
    for registry in (SOUNDFONT_REGISTRY, SFZ_BANK_REGISTRY, IR_REGISTRY):
        for name, spec in registry.items():
            total += 1
            assert spec.url.startswith("https://"), f"{name} must use https://, got {spec.url}"
            for mirror in spec.mirrors:
                assert mirror.startswith("https://"), f"{name} mirror must use https://, got {mirror}"
            assert spec.sha256 is not None, f"{name} is missing pinned sha256"
            assert sha256_pattern.match(spec.sha256), f"{name} has invalid sha256: {spec.sha256!r}"
    assert total == 78


def test_cli_fetch_assets_and_fetch_genre_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = CliRunner()

    sfz_calls: list[dict[str, object]] = []
    sf2_calls: list[dict[str, object]] = []
    genre_calls: list[dict[str, object]] = []

    fake_bank_dir = tmp_path / "sfz" / "sso"
    fake_bank_dir.mkdir(parents=True)
    (fake_bank_dir / "violin.sfz").write_text("<region>\n", encoding="utf-8")

    fake_sf2 = tmp_path / "soundfonts" / "GeneralUser-GS.sf2"
    fake_sf2.parent.mkdir(parents=True)
    fake_sf2.write_bytes(b"0" * 1024)

    def fake_ensure_sfz(name: str, **kwargs):
        sfz_calls.append({"name": name, **kwargs})
        return fake_bank_dir

    def fake_ensure_sf2(name: str, **kwargs):
        sf2_calls.append({"name": name, **kwargs})
        return fake_sf2

    def fake_ensure_genre(genre: str, **kwargs):
        genre_calls.append({"genre": genre, **kwargs})
        return {"sso": fake_bank_dir}

    monkeypatch.setattr("vibewhl.cli.ensure_sfz_bank", fake_ensure_sfz)
    monkeypatch.setattr("vibewhl.cli.ensure_soundfont", fake_ensure_sf2)
    monkeypatch.setattr("vibewhl.cli.ensure_genre_banks", fake_ensure_genre)

    # 1. --sfz sso downloads ONLY sso and never calls ensure_soundfont
    res = runner.invoke(app, ["fetch-assets", "--sfz", "sso"])
    assert res.exit_code == 0, res.output
    assert len(sfz_calls) == 1
    assert sfz_calls[0]["name"] == "sso"
    assert sfz_calls[0]["offline"] is None
    assert len(sf2_calls) == 0

    # 2. Bare fetch-assets downloads DEFAULT_SOUNDFONT (generaluser-gs)
    sfz_calls.clear()
    sf2_calls.clear()
    res = runner.invoke(app, ["fetch-assets"])
    assert res.exit_code == 0, res.output
    assert len(sfz_calls) == 0
    assert len(sf2_calls) == 1
    assert sf2_calls[0]["name"] == DEFAULT_SOUNDFONT

    # 3. --offline and --quiet flags forward cleanly on fetch-assets and fetch-genre
    sfz_calls.clear()
    res = runner.invoke(app, ["fetch-assets", "--sfz", "sso", "--offline", "--quiet"])
    assert res.exit_code == 0, res.output
    assert sfz_calls[0]["offline"] is True
    assert sfz_calls[0]["progress_callback"] is None

    res = runner.invoke(app, ["fetch-genre", "orchestral", "--offline", "--quiet"])
    assert res.exit_code == 0, res.output
    assert len(genre_calls) == 1
    assert genre_calls[0]["genre"] == "orchestral"
    assert genre_calls[0]["offline"] is True
    assert genre_calls[0]["progress_callback"] is None

    # 4. _TerminalProgress writes progress when enabled and suppresses when disabled
    prog_off = _TerminalProgress("test", enabled=False)
    prog_off(500_000, 1_000_000)
    prog_off.finish()
    assert capsys.readouterr().err == ""

    prog_on = _TerminalProgress("test", enabled=True)
    prog_on(500_000, 1_000_000)
    prog_on(1_000_000, 1_000_000)
    prog_on.finish()
    err_out = capsys.readouterr().err
    assert "Downloading test:" in err_out
    assert "100.0%" in err_out

