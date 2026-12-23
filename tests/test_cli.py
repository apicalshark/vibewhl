"""Tests for the vibewhl CLI error boundary, --debug flag, and structured doctor checks."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl import cli
from vibewhl.cli import app

runner = CliRunner()


def _assert_clean_cli_error(result, *, expected_hint_substring: str) -> None:
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Error:" in result.stderr
    assert "Hint:" in result.stderr
    assert expected_hint_substring in result.stderr
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.output


def test_fetch_assets_invalid_soundfont_shows_clean_error() -> None:
    res = runner.invoke(app, ["fetch-assets", "--soundfont", "invalid_name"])
    _assert_clean_cli_error(res, expected_hint_substring="vibewhl banks")
    assert "Unknown SoundFont 'invalid_name'" in res.stderr


def test_fetch_assets_invalid_sfz_shows_clean_error() -> None:
    res = runner.invoke(app, ["fetch-assets", "--sfz", "invalid_sfz"])
    _assert_clean_cli_error(res, expected_hint_substring="vibewhl banks")
    assert "Unknown SFZ bank 'invalid_sfz'" in res.stderr


def test_fetch_genre_invalid_genre_shows_clean_error() -> None:
    res = runner.invoke(app, ["fetch-genre", "invalid_genre"])
    _assert_clean_cli_error(res, expected_hint_substring="vibewhl genres")
    assert "Unknown genre 'invalid_genre'" in res.stderr


def test_analyze_non_audio_file_shows_clean_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "README.md"
    bad_file.write_text("# Not a WAV file\n", encoding="utf-8")

    res = runner.invoke(app, ["analyze", str(bad_file)])
    _assert_clean_cli_error(res, expected_hint_substring="WAV")


def test_analyze_missing_file_shows_clean_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.wav"
    res = runner.invoke(app, ["analyze", str(missing)])
    _assert_clean_cli_error(res, expected_hint_substring="exists")
    assert "Audio file not found" in res.stderr


def test_debug_flag_reraises_and_resets_between_invocations(tmp_path: Path) -> None:
    bad_file = tmp_path / "README.md"
    bad_file.write_text("# Not audio\n", encoding="utf-8")

    debug_res = runner.invoke(app, ["--debug", "analyze", str(bad_file)])
    assert debug_res.exit_code != 0
    assert isinstance(debug_res.exception, sf.LibsndfileError)
    assert "Error:" not in debug_res.stderr

    # Subsequent invocation without --debug must return to concise error handling.
    normal_res = runner.invoke(app, ["analyze", str(bad_file)])
    _assert_clean_cli_error(normal_res, expected_hint_substring="WAV")


def test_debug_flag_prints_full_traceback_in_subprocess(tmp_path: Path) -> None:
    bad_file = tmp_path / "README.md"
    bad_file.write_text("# Not audio\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-c", "import sys; from vibewhl.cli import app; sys.exit(app())", "--debug", "analyze", str(bad_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Traceback (most recent call last):" in proc.stderr
    assert "LibsndfileError" in proc.stderr


@pytest.mark.parametrize(
    ("exc", "hint_fragment"),
    [
        (httpx.ConnectError("connection refused"), "network connection"),
        (zipfile.BadZipFile("corrupt zip"), "--force"),
        (PermissionError("permission denied"), "permissions"),
        (OSError("disk full"), "disk space"),
        (RuntimeError("ffmpeg executable not found on PATH"), "ffmpeg"),
        (RuntimeError("unexpected runtime state"), "vibewhl doctor"),
    ],
)
def test_error_boundary_handles_expected_runtime_exceptions(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    hint_fragment: str,
) -> None:
    def _boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(cli, "ensure_soundfont", _boom)
    res = runner.invoke(app, ["fetch-assets"])
    _assert_clean_cli_error(res, expected_hint_substring=hint_fragment)


@pytest.mark.parametrize("exc_cls", [TypeError, AttributeError])
def test_error_boundary_does_not_mask_programming_bugs(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[Exception],
) -> None:
    def _bug(*args, **kwargs):
        raise exc_cls("internal bug")

    monkeypatch.setattr(cli, "list_soundbanks", _bug)
    res = runner.invoke(app, ["banks"])
    assert res.exit_code != 0
    assert isinstance(res.exception, exc_cls)
    assert "Error:" not in res.stderr


@pytest.mark.parametrize(
    ("argv", "patch_target", "patch_attr"),
    [
        (["banks"], "vibewhl.cli", "list_soundbanks"),
        (["sounds"], "vibewhl.instruments.sample_library", "list_sample_categories"),
        (["catalog"], "vibewhl.core.catalog", "instrument_catalog"),
    ],
)
def test_other_commands_use_shared_error_boundary(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    patch_target: str,
    patch_attr: str,
) -> None:
    import importlib

    mod = importlib.import_module(patch_target)

    def _boom(*args, **kwargs):
        raise OSError("simulated io error")

    monkeypatch.setattr(mod, patch_attr, _boom)
    res = runner.invoke(app, argv)
    _assert_clean_cli_error(res, expected_hint_substring="permissions")


def test_genres_command_uses_shared_error_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenDict(dict):
        def items(self):
            raise RuntimeError("broken registry")

    monkeypatch.setattr(cli, "GENRE_PALETTES", _BrokenDict())
    res = runner.invoke(app, ["genres"])
    _assert_clean_cli_error(res, expected_hint_substring="vibewhl doctor")


def test_doctor_text_and_json_happy_path() -> None:
    text_res = runner.invoke(app, ["doctor"])
    assert text_res.exit_code == 0, text_res.output
    for name in ("Python", "Pedalboard", "MeltySynth", "DawDreamer", "Soundbanks", "ffmpeg", "libfluidsynth"):
        assert name in text_res.stdout

    json_res = runner.invoke(app, ["doctor", "--json"])
    assert json_res.exit_code == 0, json_res.output
    payload = json.loads(json_res.stdout)
    assert payload["ok"] is True
    checks = payload["checks"]
    assert isinstance(checks, list)
    names = [c["name"] for c in checks]
    assert names == ["Python", "Pedalboard", "MeltySynth", "DawDreamer", "Soundbanks", "ffmpeg", "libfluidsynth"]
    for check in checks:
        assert set(check.keys()) == {"name", "required", "status", "detail", "hint"}
        assert isinstance(check["required"], bool)
        assert check["status"] in {"ok", "warn", "fail"}
        assert isinstance(check["detail"], str) and check["detail"]
        assert check["hint"] is None or isinstance(check["hint"], str)


def test_doctor_isolates_faust_compile_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FailingProc:
        def set_dsp_string(self, code: str) -> None:
            pass

        def compile(self) -> None:
            raise RuntimeError("libfaust failed to initialize")

    monkeypatch.setattr(
        "vibewhl.core.faust_util.make_faust_processor_quiet",
        lambda engine, name: _FailingProc(),
    )

    text_res = runner.invoke(app, ["doctor"])
    assert text_res.exit_code == 1
    assert "[FAIL] DawDreamer" in text_res.stdout
    assert "libfaust failed to initialize" in text_res.stdout
    assert "Soundbanks" in text_res.stdout
    assert "ffmpeg" in text_res.stdout
    assert "libfluidsynth" in text_res.stdout
    assert "Traceback" not in text_res.output

    json_res = runner.invoke(app, ["doctor", "--json"])
    assert json_res.exit_code == 1
    payload = json.loads(json_res.stdout)
    assert payload["ok"] is False
    by_name = {c["name"]: c for c in payload["checks"]}
    assert by_name["DawDreamer"]["status"] == "fail"
    assert by_name["DawDreamer"]["required"] is True
    assert by_name["DawDreamer"]["hint"]
    assert by_name["Soundbanks"]["status"] == "ok"
    assert "ffmpeg" in by_name
    assert "libfluidsynth" in by_name


def test_doctor_optional_dependencies_warn_without_failing(monkeypatch: pytest.MonkeyPatch) -> None:
    from vibewhl.instruments import soundfont as soundfont_mod

    monkeypatch.setattr(cli.shutil, "which", lambda cmd: None)
    monkeypatch.setattr(soundfont_mod, "_HAS_FLUIDSYNTH", False)

    res = runner.invoke(app, ["doctor", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is True
    by_name = {c["name"]: c for c in payload["checks"]}
    assert by_name["ffmpeg"]["required"] is False
    assert by_name["ffmpeg"]["status"] == "warn"
    assert by_name["ffmpeg"]["hint"]
    assert by_name["libfluidsynth"]["required"] is False
    assert by_name["libfluidsynth"]["status"] == "warn"
    assert by_name["libfluidsynth"]["hint"]

    monkeypatch.setattr(cli.shutil, "which", lambda cmd: "/usr/bin/ffmpeg")
    monkeypatch.setattr(soundfont_mod, "_HAS_FLUIDSYNTH", True)

    res_ok = runner.invoke(app, ["doctor", "--json"])
    assert res_ok.exit_code == 0, res_ok.output
    by_name_ok = {c["name"]: c for c in json.loads(res_ok.stdout)["checks"]}
    assert by_name_ok["ffmpeg"]["status"] == "ok"
    assert by_name_ok["ffmpeg"]["hint"] is None
    assert by_name_ok["libfluidsynth"]["status"] == "ok"
    assert by_name_ok["libfluidsynth"]["hint"] is None
