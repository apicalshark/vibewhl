"""Tests for the unified CLI error boundary, exit codes, and Pydantic JSON error envelope."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from soundfile import LibsndfileError
from typer.testing import CliRunner

from vibewhl.assets import (
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    ensure_sfz_bank,
    ensure_soundfont,
)
from vibewhl.cli import CLIError, CLIExitCode, app
from vibewhl.core.analysis import analyze_audio
from vibewhl.instruments.genres import GENRE_PALETTES, get_genre_palette
from vibewhl.instruments.sample_library import list_sample_categories, list_samples

runner = CliRunner()


def _assert_no_traceback(text: str) -> None:
    assert "Traceback (most recent call last)" not in text
    assert "╭─" not in text
    assert "╰─" not in text
    assert "locals" not in text.lower()


def _assert_single_line_stderr(res) -> str:
    assert res.stdout == "", f"Expected clean stdout on plain-text failure, got: {res.stdout!r}"
    lines = [line for line in res.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, f"Expected single-line stderr, got {len(lines)} lines: {res.stderr!r}"
    _assert_no_traceback(res.stderr)
    return lines[0]


def _parse_json_error(res) -> CLIError:
    assert res.stderr == "", f"Expected clean stderr in JSON error mode, got: {res.stderr!r}"
    _assert_no_traceback(res.output)
    payload = json.loads(res.stdout)
    return CLIError.model_validate(payload)


def test_app_disables_typer_pretty_exceptions() -> None:
    assert app.pretty_exceptions_enable is False


def test_fetch_genre_invalid_plain_and_json() -> None:
    res_plain = runner.invoke(app, ["fetch-genre", "nonexistent-genre"])
    assert res_plain.exit_code == CLIExitCode.INVALID_ARGUMENT
    line = _assert_single_line_stderr(res_plain)
    assert "INVALID_ARGUMENT" in line
    assert "nonexistent-genre" in line

    res_json = runner.invoke(app, ["--json", "fetch-genre", "nonexistent-genre"])
    assert res_json.exit_code == CLIExitCode.INVALID_ARGUMENT
    err = _parse_json_error(res_json)
    assert err.error_code == "INVALID_ARGUMENT"
    assert err.category == "invalid_argument"
    assert "nonexistent-genre" in err.message
    assert err.hint
    assert err.valid_values == sorted(GENRE_PALETTES)


def test_fetch_assets_invalid_sfz_and_soundfont() -> None:
    res_sfz = runner.invoke(app, ["fetch-assets", "--sfz", "nonexistent-sfz"])
    assert res_sfz.exit_code == CLIExitCode.INVALID_ARGUMENT
    line_sfz = _assert_single_line_stderr(res_sfz)
    assert "nonexistent-sfz" in line_sfz

    res_sfz_json = runner.invoke(app, ["--json", "fetch-assets", "--sfz", "nonexistent-sfz"])
    assert res_sfz_json.exit_code == CLIExitCode.INVALID_ARGUMENT
    err_sfz = _parse_json_error(res_sfz_json)
    assert err_sfz.error_code == "INVALID_ARGUMENT"
    assert err_sfz.category == "invalid_argument"
    assert err_sfz.valid_values == sorted(SFZ_BANK_REGISTRY)

    res_sf2 = runner.invoke(app, ["fetch-assets", "--soundfont", "nonexistent-sf2"])
    assert res_sf2.exit_code == CLIExitCode.INVALID_ARGUMENT
    line_sf2 = _assert_single_line_stderr(res_sf2)
    assert "nonexistent-sf2" in line_sf2

    res_sf2_json = runner.invoke(app, ["--json", "fetch-assets", "--soundfont", "nonexistent-sf2"])
    assert res_sf2_json.exit_code == CLIExitCode.INVALID_ARGUMENT
    err_sf2 = _parse_json_error(res_sf2_json)
    assert err_sf2.error_code == "INVALID_ARGUMENT"
    assert err_sf2.category == "invalid_argument"
    assert err_sf2.valid_values == sorted(SOUNDFONT_REGISTRY)


def test_analyze_missing_file_plain_and_json(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.wav"

    res_plain = runner.invoke(app, ["analyze", str(missing)])
    assert res_plain.exit_code == CLIExitCode.FILE_NOT_FOUND
    line = _assert_single_line_stderr(res_plain)
    assert "FILE_NOT_FOUND" in line
    assert "does_not_exist.wav" in line

    res_local_json = runner.invoke(app, ["analyze", str(missing), "--json"])
    assert res_local_json.exit_code == CLIExitCode.FILE_NOT_FOUND
    err_local = _parse_json_error(res_local_json)
    assert err_local.error_code == "FILE_NOT_FOUND"
    assert err_local.category == "file_not_found"
    assert "does_not_exist.wav" in err_local.message
    assert err_local.hint
    assert err_local.valid_values is None

    res_global_json = runner.invoke(app, ["--json", "analyze", str(missing)])
    assert res_global_json.exit_code == CLIExitCode.FILE_NOT_FOUND
    err_global = _parse_json_error(res_global_json)
    assert err_global == err_local


def test_analyze_corrupt_wav_plain_and_json(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"RIFF\x00\x00\x00\x00NOT_A_VALID_WAV_PAYLOAD")

    res_plain = runner.invoke(app, ["analyze", str(corrupt)])
    assert res_plain.exit_code == CLIExitCode.CORRUPT_AUDIO
    line = _assert_single_line_stderr(res_plain)
    assert "CORRUPT_AUDIO" in line

    res_local_json = runner.invoke(app, ["analyze", str(corrupt), "--json"])
    assert res_local_json.exit_code == CLIExitCode.CORRUPT_AUDIO
    err_local = _parse_json_error(res_local_json)
    assert err_local.error_code == "CORRUPT_AUDIO"
    assert err_local.category == "corrupt_audio"
    assert err_local.message
    assert "\n" not in err_local.message
    assert err_local.hint

    res_global_json = runner.invoke(app, ["--json", "analyze", str(corrupt)])
    assert res_global_json.exit_code == CLIExitCode.CORRUPT_AUDIO
    err_global = _parse_json_error(res_global_json)
    assert err_global == err_local


def test_sounds_invalid_category_valid_category_and_empty_query() -> None:
    expected_categories = sorted(list_sample_categories())
    assert expected_categories

    res_plain = runner.invoke(app, ["sounds", "--category", "nonexistent-category"])
    assert res_plain.exit_code == CLIExitCode.INVALID_ARGUMENT
    line = _assert_single_line_stderr(res_plain)
    assert "nonexistent-category" in line
    for cat in expected_categories:
        assert cat in line

    res_json = runner.invoke(app, ["--json", "sounds", "--category", "nonexistent-category"])
    assert res_json.exit_code == CLIExitCode.INVALID_ARGUMENT
    err = _parse_json_error(res_json)
    assert err.error_code == "INVALID_ARGUMENT"
    assert err.category == "invalid_argument"
    assert err.valid_values == expected_categories

    # Valid category (case-insensitive) exits 0
    res_valid = runner.invoke(app, ["sounds", "--category", expected_categories[0].upper(), "--limit", "3"])
    assert res_valid.exit_code == CLIExitCode.OK, res_valid.output
    assert "Sample matches" in res_valid.output

    # Valid query with zero matches continues to exit 0
    res_empty = runner.invoke(app, ["sounds", "--query", "zzz_definitely_no_match_99999"])
    assert res_empty.exit_code == CLIExitCode.OK, res_empty.output
    assert "Sample matches (0 total" in res_empty.output


def test_keyerror_oserror_and_runtime_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    import vibewhl.cli as cli_mod

    monkeypatch.setattr(cli_mod, "list_soundbanks", lambda **_kw: (_ for _ in ()).throw(KeyError("missing_bank")))
    res_key = runner.invoke(app, ["--json", "banks"])
    assert res_key.exit_code == CLIExitCode.INVALID_ARGUMENT
    err_key = _parse_json_error(res_key)
    assert err_key.error_code == "INVALID_ARGUMENT"
    assert err_key.category == "invalid_argument"
    assert "missing_bank" in err_key.message

    monkeypatch.setattr(cli_mod, "list_soundbanks", lambda **_kw: (_ for _ in ()).throw(PermissionError("access denied")))
    res_os = runner.invoke(app, ["--json", "banks"])
    assert res_os.exit_code == CLIExitCode.RUNTIME_ERROR
    err_os = _parse_json_error(res_os)
    assert err_os.error_code == "IO_ERROR"
    assert err_os.category == "io_error"
    assert "access denied" in err_os.message

    monkeypatch.setattr(cli_mod, "list_soundbanks", lambda **_kw: (_ for _ in ()).throw(RuntimeError("engine exploded")))
    res_rt_plain = runner.invoke(app, ["banks"])
    assert res_rt_plain.exit_code == CLIExitCode.RUNTIME_ERROR
    line_rt = _assert_single_line_stderr(res_rt_plain)
    assert "RUNTIME_ERROR" in line_rt
    assert "engine exploded" in line_rt

    res_rt_json = runner.invoke(app, ["--json", "banks"])
    assert res_rt_json.exit_code == CLIExitCode.RUNTIME_ERROR
    err_rt = _parse_json_error(res_rt_json)
    assert err_rt.error_code == "RUNTIME_ERROR"
    assert err_rt.category == "runtime_error"
    assert "engine exploded" in err_rt.message


def test_debug_mode_flag_and_envvar_reraise(monkeypatch: pytest.MonkeyPatch) -> None:
    import vibewhl.cli as cli_mod

    monkeypatch.setattr(cli_mod, "list_soundbanks", lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")))

    res_flag = runner.invoke(app, ["--debug", "banks"])
    assert res_flag.exit_code != 0
    assert isinstance(res_flag.exception, RuntimeError)
    assert str(res_flag.exception) == "boom"

    res_env = runner.invoke(app, ["banks"], env={"VIBEWHL_DEBUG": "1"})
    assert res_env.exit_code != 0
    assert isinstance(res_env.exception, RuntimeError)
    assert str(res_env.exception) == "boom"

    with pytest.raises(RuntimeError, match="boom"):
        runner.invoke(app, ["--debug", "banks"], catch_exceptions=False)


def test_cli_smoke_happy_paths() -> None:
    for args in (["genres"], ["banks"], ["sounds"], ["catalog"]):
        res = runner.invoke(app, args)
        assert res.exit_code == CLIExitCode.OK, f"{args} failed: {res.output}"


def test_library_functions_preserve_native_exceptions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown genre"):
        get_genre_palette("nonexistent-genre")
    with pytest.raises(ValueError, match="Unknown SoundFont"):
        ensure_soundfont("nonexistent-sf2")
    with pytest.raises(ValueError, match="Unknown SFZ bank"):
        ensure_sfz_bank("nonexistent-sfz")

    corrupt = tmp_path / "corrupt_lib.wav"
    corrupt.write_bytes(b"not a wav file")
    with pytest.raises(LibsndfileError):
        analyze_audio(corrupt)

    assert list_samples(category="nonexistent-category") == []
