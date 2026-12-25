"""Unit tests for fetch-assets/fetch-genre CLI flags, OpenAIR IR support, and progress streaming."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from vibewhl import cli
from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    IR_REGISTRY,
    ProgressEvent,
    _download_atomic,
    _extract_zip_safe,
)
from vibewhl.instruments import genres

runner = CliRunner()


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakePipe(io.StringIO):
    def isatty(self) -> bool:
        return False


class _FakeStreamResponse:
    def __init__(
        self,
        chunks: list[bytes],
        headers: dict[str, str] | None = None,
        status_error: Exception | None = None,
    ) -> None:
        self._chunks = chunks
        self.headers = headers or {}
        self._status_error = status_error
        self.status_code = 200

    def raise_for_status(self) -> None:
        if self._status_error is not None:
            raise self._status_error

    def iter_bytes(self, chunk_size: int = 65536):
        del chunk_size
        yield from self._chunks


def test_fetch_assets_sfz_only_does_not_download_soundfont(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sfz_calls: list[dict[str, object]] = []
    sf_calls: list[object] = []

    def fake_ensure_sfz(
        name: str,
        *,
        cache_dir=None,
        force: bool = False,
        on_progress=None,
    ) -> Path:
        sfz_calls.append(
            {
                "name": name,
                "cache_dir": cache_dir,
                "force": force,
                "on_progress": on_progress,
            }
        )
        bank_dir = Path(cache_dir or tmp_path) / "sfz" / name
        bank_dir.mkdir(parents=True, exist_ok=True)
        (bank_dir / "violin.sfz").write_text(
            "<region> sample=a.wav\n", encoding="utf-8"
        )
        return bank_dir

    def fake_ensure_sf(*args, **kwargs) -> Path:
        sf_calls.append((args, kwargs))
        raise AssertionError(
            "ensure_soundfont must not be called when only --sfz is passed"
        )

    monkeypatch.setattr(cli, "ensure_sfz_bank", fake_ensure_sfz)
    monkeypatch.setattr(cli, "ensure_soundfont", fake_ensure_sf)

    result = runner.invoke(
        cli.app, ["fetch-assets", "--sfz", "sso", "--dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert len(sfz_calls) == 1
    assert sfz_calls[0]["name"] == "sso"
    assert sfz_calls[0]["on_progress"] is not None
    assert sf_calls == []
    assert f"Assets directory: {tmp_path}" in result.output
    assert "Ready SFZ bank 'sso'" in result.output


def test_fetch_assets_ir_downloads_and_prints_saved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ir_calls: list[dict[str, object]] = []

    def fake_ensure_ir(
        name: str,
        *,
        cache_dir=None,
        force: bool = False,
        on_progress=None,
    ) -> Path:
        ir_calls.append(
            {
                "name": name,
                "cache_dir": cache_dir,
                "force": force,
                "on_progress": on_progress,
            }
        )
        out = Path(cache_dir or tmp_path) / "irs" / IR_REGISTRY[name].filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF" + b"\x00" * 2048)
        return out

    def fail_sf(*args, **kwargs):
        raise AssertionError(
            "ensure_soundfont must not be called when only --ir is passed"
        )

    monkeypatch.setattr(cli, "ensure_ir", fake_ensure_ir)
    monkeypatch.setattr(cli, "ensure_soundfont", fail_sf)

    result = runner.invoke(
        cli.app,
        ["fetch-assets", "--ir", "openair-york-minster", "--dir", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    assert len(ir_calls) == 1
    assert ir_calls[0]["name"] == "openair-york-minster"
    expected_path = tmp_path / "irs" / IR_REGISTRY["openair-york-minster"].filename
    assert str(expected_path) in result.output
    assert "Ready IR 'openair-york-minster'" in result.output


def test_fetch_assets_unknown_ir_prints_valid_names_and_exits_nonzero(
    tmp_path: Path,
) -> None:
    result = runner.invoke(
        cli.app,
        ["fetch-assets", "--ir", "does-not-exist", "--dir", str(tmp_path)],
    )
    assert result.exit_code != 0
    assert "Unknown OpenAIR IR" in result.output
    for ir_name in IR_REGISTRY:
        assert ir_name in result.output

    result_json = runner.invoke(
        cli.app,
        ["fetch-assets", "--ir", "does-not-exist", "--dir", str(tmp_path), "--json"],
    )
    assert result_json.exit_code != 0
    assert "Unknown OpenAIR IR" in result_json.output


def test_fetch_assets_bare_defaults_to_default_soundfont_with_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf_calls: list[str] = []

    def fake_ensure_sf(
        name: str = DEFAULT_SOUNDFONT,
        *,
        cache_dir=None,
        force: bool = False,
        on_progress=None,
    ) -> Path:
        del force, on_progress
        sf_calls.append(name)
        out = Path(cache_dir or tmp_path) / "soundfonts" / "GeneralUser-GS.sf2"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00" * 4096)
        return out

    monkeypatch.setattr(cli, "ensure_soundfont", fake_ensure_sf)

    result = runner.invoke(cli.app, ["fetch-assets", "--dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert sf_calls == [DEFAULT_SOUNDFONT]
    assert f"defaulting to SoundFont '{DEFAULT_SOUNDFONT}'" in result.output
    assert f"Assets directory: {tmp_path}" in result.output
    assert f"Ready SF2 '{DEFAULT_SOUNDFONT}'" in result.output


def test_fetch_assets_and_fetch_genre_quiet_suppresses_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_callbacks: list[object] = []

    def fake_ensure_sf(
        name: str = DEFAULT_SOUNDFONT,
        *,
        cache_dir=None,
        force: bool = False,
        on_progress=None,
    ) -> Path:
        del name, force
        seen_callbacks.append(on_progress)
        out = Path(cache_dir or tmp_path) / "soundfonts" / "GeneralUser-GS.sf2"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00" * 1024)
        return out

    def fake_ensure_genre(
        genre: str,
        *,
        cache_dir=None,
        force: bool = False,
        on_progress=None,
    ) -> dict[str, Path]:
        del genre, force
        seen_callbacks.append(on_progress)
        return {"sso": Path(cache_dir or tmp_path) / "sfz" / "sso"}

    monkeypatch.setattr(cli, "ensure_soundfont", fake_ensure_sf)
    monkeypatch.setattr(cli, "ensure_genre_banks", fake_ensure_genre)

    res_assets = runner.invoke(
        cli.app, ["fetch-assets", "--quiet", "--dir", str(tmp_path)]
    )
    assert res_assets.exit_code == 0
    assert res_assets.output == ""

    res_genre = runner.invoke(
        cli.app, ["fetch-genre", "orchestral", "-q", "--dir", str(tmp_path)]
    )
    assert res_genre.exit_code == 0
    assert res_genre.output == ""
    assert seen_callbacks == [None, None]


def test_download_atomic_progress_with_and_without_content_length_and_mirror_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = b"a" * 600 + b"b" * 700
    expected_sha = hashlib.sha256(payload).hexdigest()

    # 1. With Content-Length and primary failing -> mirror succeeds
    def fake_stream_with_len(_self: object, _method: str, url: str, **_kwargs):
        @contextmanager
        def _cm():
            if "primary" in url:
                yield _FakeStreamResponse(
                    [],
                    status_error=httpx.ConnectError("primary down"),
                )
            else:
                yield _FakeStreamResponse(
                    [payload[:600], payload[600:]],
                    headers={"content-length": str(len(payload))},
                )

        return _cm()

    monkeypatch.setattr(httpx.Client, "stream", fake_stream_with_len)
    monkeypatch.setattr("vibewhl.assets.time.sleep", lambda _sec: None)
    events: list[ProgressEvent] = []
    dest = tmp_path / "dl" / "asset.bin"
    out_path, digest = _download_atomic(
        "https://primary.example/asset.bin",
        dest,
        min_bytes=1024,
        sha256=expected_sha,
        mirrors=("https://mirror.example/asset.bin",),
        on_progress=events.append,
        asset_name="test-asset",
    )
    assert out_path == dest
    assert digest == expected_sha
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(dest.suffix + ".part").exists()
    assert events[0] == ProgressEvent("download", "test-asset", 0, len(payload), False)
    assert events[1] == ProgressEvent(
        "download", "test-asset", 600, len(payload), False
    )
    assert events[2] == ProgressEvent(
        "download", "test-asset", len(payload), len(payload), False
    )
    assert events[-1] == ProgressEvent(
        "download", "test-asset", len(payload), len(payload), True
    )

    # 2. Without Content-Length
    def fake_stream_no_len(_self: object, _method: str, _url: str, **_kwargs):
        @contextmanager
        def _cm():
            yield _FakeStreamResponse([payload[:500], payload[500:]], headers={})

        return _cm()

    monkeypatch.setattr(httpx.Client, "stream", fake_stream_no_len)
    no_len_events: list[ProgressEvent] = []
    dest2 = tmp_path / "dl" / "asset2.bin"
    _download_atomic(
        "https://example.com/asset2.bin",
        dest2,
        min_bytes=1024,
        sha256=expected_sha,
        on_progress=no_len_events.append,
        asset_name="unknown-len",
    )
    assert no_len_events[0] == ProgressEvent("download", "unknown-len", 0, None, False)
    assert no_len_events[-1] == ProgressEvent(
        "download", "unknown-len", len(payload), None, True
    )

    # 3. Silent when on_progress is None
    dest3 = tmp_path / "dl" / "asset3.bin"
    _download_atomic(
        "https://example.com/asset3.bin", dest3, min_bytes=1024, sha256=expected_sha
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_extract_zip_safe_emits_progress_and_keeps_zip_slip_guard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "bank.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("sub/a.sfz", "<region>\n")
        zf.writestr("sub/b.wav", b"1234")

    events: list[ProgressEvent] = []
    target = tmp_path / "out"
    _extract_zip_safe(archive, target, on_progress=events.append, asset_name="sso")
    assert (target / "sub" / "a.sfz").exists()
    assert (target / "sub" / "b.wav").exists()
    assert events == [
        ProgressEvent("extract", "sso", 0, 2, False),
        ProgressEvent("extract", "sso", 1, 2, False),
        ProgressEvent("extract", "sso", 2, 2, False),
        ProgressEvent("extract", "sso", 2, 2, True),
    ]

    # Silent when on_progress is None
    _extract_zip_safe(archive, tmp_path / "out_silent")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""

    # Zip-slip guard still blocks malicious archives even with on_progress
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    evil_events: list[ProgressEvent] = []
    with pytest.raises(RuntimeError, match="Unsafe path"):
        _extract_zip_safe(evil, tmp_path / "evil_out", on_progress=evil_events.append)
    assert evil_events == []


def test_ensure_genre_banks_forwards_on_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forwarded: list[tuple[str, object]] = []

    def fake_ensure_sfz(
        bank: str,
        *,
        cache_dir=None,
        force: bool = False,
        on_progress=None,
    ) -> Path:
        del cache_dir, force
        forwarded.append((bank, on_progress))
        return tmp_path / bank

    monkeypatch.setattr(genres, "ensure_sfz_bank", fake_ensure_sfz)

    def cb(_event: ProgressEvent) -> None:
        return None

    result = genres.ensure_genre_banks("orchestral", cache_dir=tmp_path, on_progress=cb)
    assert set(result.keys()) == set(genres.get_genre_palette("orchestral").sfz_banks)
    assert all(passed_cb is cb for _, passed_cb in forwarded)


def test_cli_progress_reporter_tty_and_non_tty_modes() -> None:
    # 1. Interactive TTY with known Content-Length
    tty_buf = _FakeTTY()
    with cli._CLIProgressReporter(stream=tty_buf) as rep:
        rep(ProgressEvent("download", "generaluser-gs", 0, 2048, False))
        rep(ProgressEvent("download", "generaluser-gs", 1024, 2048, False))
        rep(ProgressEvent("download", "generaluser-gs", 2048, 2048, False))
        rep(ProgressEvent("download", "generaluser-gs", 2048, 2048, True))
    tty_out = tty_buf.getvalue()
    assert "Downloading generaluser-gs" in tty_out
    assert "1.0 KB / 2.0 KB" in tty_out
    assert "100%" in tty_out

    # 2. Interactive TTY with missing Content-Length
    tty_unknown = _FakeTTY()
    with cli._CLIProgressReporter(stream=tty_unknown) as rep:
        rep(ProgressEvent("download", "openair-york-minster", 0, None, False))
        rep(ProgressEvent("download", "openair-york-minster", 1536, None, False))
        rep(ProgressEvent("download", "openair-york-minster", 1536, None, True))
    unknown_out = tty_unknown.getvalue()
    assert "Downloading openair-york-minster" in unknown_out
    assert "1.5 KB" in unknown_out
    assert "(done)" in unknown_out

    # 3. Interactive TTY for zip extraction
    tty_extract = _FakeTTY()
    with cli._CLIProgressReporter(stream=tty_extract) as rep:
        rep(ProgressEvent("extract", "sso", 0, 4, False))
        rep(ProgressEvent("extract", "sso", 2, 4, False))
        rep(ProgressEvent("extract", "sso", 4, 4, False))
        rep(ProgressEvent("extract", "sso", 4, 4, True))
    extract_out = tty_extract.getvalue()
    assert "Extracting sso" in extract_out
    assert "2 / 4 files" in extract_out
    assert "4 / 4 files" in extract_out

    # 4. Non-TTY fallback: clean plain-text lines, zero ANSI escape codes or carriage returns
    pipe_buf = _FakePipe()
    with cli._CLIProgressReporter(stream=pipe_buf) as rep:
        rep(ProgressEvent("download", "sso", 0, 4096, False))
        rep(ProgressEvent("download", "sso", 2048, 4096, False))
        rep(ProgressEvent("download", "sso", 4096, 4096, False))
        rep(ProgressEvent("download", "sso", 4096, 4096, True))
        rep(ProgressEvent("extract", "sso", 0, 3, False))
        rep(ProgressEvent("extract", "sso", 1, 3, False))
        rep(ProgressEvent("extract", "sso", 3, 3, True))
    pipe_out = pipe_buf.getvalue()
    assert "\x1b" not in pipe_out
    assert "\r" not in pipe_out
    assert pipe_out.splitlines() == [
        "Downloading sso (4.0 KB)...",
        "Downloaded sso (4.0 KB).",
        "Extracting sso (3 files)...",
        "Extracted sso (3 files).",
    ]


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_help_text_matches_get_assets_dir_precedence() -> None:
    help_assets = runner.invoke(cli.app, ["fetch-assets", "--help"])
    assert help_assets.exit_code == 0
    assets_out = re.sub(
        r"\s+", " ", _ANSI_RE.sub("", help_assets.output).replace("│", " ")
    )
    assert "--ir" in assets_out
    assert "--quiet" in assets_out
    assert "-q" in assets_out
    assert "[default: generaluser-gs]" not in assets_out
    assert "VIBEWHL_ASSETS_DIR" in assets_out
    assert "./soundbanks" in assets_out
    assert "OS user data dir" in assets_out

    help_genre = runner.invoke(cli.app, ["fetch-genre", "--help"])
    assert help_genre.exit_code == 0
    genre_out = re.sub(
        r"\s+", " ", _ANSI_RE.sub("", help_genre.output).replace("│", " ")
    )
    assert "--quiet" in genre_out
    assert "-q" in genre_out
    assert "VIBEWHL_ASSETS_DIR" in genre_out
    assert "./soundbanks" in genre_out
    assert "OS user data dir" in genre_out
