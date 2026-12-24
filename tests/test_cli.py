"""Tests for the vibewhl CLI error boundary, --debug flag, and structured doctor checks."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import httpx
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl import cli
from vibewhl.cli import app

runner = CliRunner()


def _assert_clean_cli_error(
    result,
    *,
    expected_hint_substring: str,
    expected_exit_code: int = 1,
) -> None:
    assert result.exit_code == expected_exit_code
    assert result.stdout == ""
    assert "Error [" in result.stderr
    assert "Hint:" in result.stderr
    assert expected_hint_substring in result.stderr
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.output


def test_fetch_assets_invalid_soundfont_shows_clean_error() -> None:
    res = runner.invoke(app, ["fetch-assets", "--soundfont", "invalid_name"])
    _assert_clean_cli_error(
        res, expected_hint_substring="vibewhl banks", expected_exit_code=2
    )
    assert "Unknown SoundFont 'invalid_name'" in res.stderr


def test_fetch_assets_invalid_sfz_shows_clean_error() -> None:
    res = runner.invoke(app, ["fetch-assets", "--sfz", "invalid_sfz"])
    _assert_clean_cli_error(
        res, expected_hint_substring="vibewhl banks", expected_exit_code=2
    )
    assert "Unknown SFZ bank 'invalid_sfz'" in res.stderr


def test_fetch_genre_invalid_genre_shows_clean_error() -> None:
    res = runner.invoke(app, ["fetch-genre", "invalid_genre"])
    _assert_clean_cli_error(
        res, expected_hint_substring="vibewhl genres", expected_exit_code=2
    )
    assert "Unknown genre 'invalid_genre'" in res.stderr


def test_analyze_non_audio_file_shows_clean_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "README.md"
    bad_file.write_text("# Not a WAV file\n", encoding="utf-8")

    res = runner.invoke(app, ["analyze", str(bad_file)])
    _assert_clean_cli_error(res, expected_hint_substring="WAV", expected_exit_code=4)


def test_analyze_missing_file_shows_clean_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.wav"
    res = runner.invoke(app, ["analyze", str(missing)])
    _assert_clean_cli_error(res, expected_hint_substring="exists", expected_exit_code=3)
    assert "Audio file not found" in res.stderr


def test_debug_flag_reraises_and_resets_between_invocations(tmp_path: Path) -> None:
    bad_file = tmp_path / "README.md"
    bad_file.write_text("# Not audio\n", encoding="utf-8")

    debug_res = runner.invoke(app, ["--debug", "analyze", str(bad_file)])
    assert debug_res.exit_code != 0
    assert isinstance(debug_res.exception, sf.LibsndfileError)
    assert "Error [" not in debug_res.stderr

    # Subsequent invocation without --debug must return to concise error handling.
    normal_res = runner.invoke(app, ["analyze", str(bad_file)])
    _assert_clean_cli_error(
        normal_res, expected_hint_substring="WAV", expected_exit_code=4
    )


def test_debug_flag_prints_full_traceback_in_subprocess(tmp_path: Path) -> None:
    bad_file = tmp_path / "README.md"
    bad_file.write_text("# Not audio\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from vibewhl.cli import app; sys.exit(app())",
            "--debug",
            "analyze",
            str(bad_file),
        ],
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


@pytest.mark.parametrize("exc_cls", [AttributeError])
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


def test_cli_error_contract_handles_type_error_dsp_error_and_asset_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibewhl.core.errors import (
        AssetNotFoundError,
        DSPExecutionError,
        TypeValidationError,
    )

    cases = [
        (
            TypeError("expected float, got str"),
            int(cli.CLIExitCode.INVALID_ARGUMENT),
            "INVALID_ARGUMENT",
            "invalid_argument",
        ),
        (
            TypeValidationError("bad type", parameter="gain_db"),
            int(cli.CLIExitCode.INVALID_ARGUMENT),
            "INVALID_TYPE",
            "invalid_argument",
        ),
        (
            DSPExecutionError("FluidSynth failed to render"),
            int(cli.CLIExitCode.RUNTIME_ERROR),
            "DSP_EXECUTION_ERROR",
            "runtime_error",
        ),
        (
            AssetNotFoundError("Missing bank file", path="missing.sf2"),
            int(cli.CLIExitCode.FILE_NOT_FOUND),
            "FILE_NOT_FOUND",
            "file_not_found",
        ),
    ]
    for exc, expected_exit, expected_code, expected_cat in cases:

        def _raise(*args, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(cli, "list_soundbanks", _raise)
        res = runner.invoke(app, ["--json", "banks"])
        assert res.exit_code == expected_exit
        payload = json.loads(res.stdout)
        assert payload["error_code"] == expected_code
        assert payload["category"] == expected_cat


@pytest.mark.parametrize(
    ("argv", "patch_target", "patch_attr"),
    [
        (["banks"], "vibewhl.cli", "list_soundbanks"),
        (["sounds"], "vibewhl.instruments.sample_library", "list_sample_categories"),
        (["catalog"], "vibewhl.assembly.catalog", "instrument_catalog"),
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


def test_genres_command_uses_shared_error_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenDict(dict):
        def items(self):
            raise RuntimeError("broken registry")

    monkeypatch.setattr(cli, "GENRE_PALETTES", _BrokenDict())
    res = runner.invoke(app, ["genres"])
    _assert_clean_cli_error(res, expected_hint_substring="vibewhl doctor")


def test_doctor_text_and_json_happy_path() -> None:
    text_res = runner.invoke(app, ["doctor"])
    assert text_res.exit_code == 0, text_res.output
    for name in (
        "Python",
        "Pedalboard",
        "MeltySynth",
        "DawDreamer",
        "Soundbanks",
        "ffmpeg",
        "libfluidsynth",
    ):
        assert name in text_res.stdout

    json_res = runner.invoke(app, ["doctor", "--json"])
    assert json_res.exit_code == 0, json_res.output
    payload = json.loads(json_res.stdout)
    assert payload["ok"] is True
    checks = payload["checks"]
    assert isinstance(checks, list)
    names = [c["name"] for c in checks]
    assert names == [
        "Python",
        "Pedalboard",
        "MeltySynth",
        "DawDreamer",
        "Soundbanks",
        "ffmpeg",
        "libfluidsynth",
    ]
    for check in checks:
        assert set(check.keys()) == {"name", "required", "status", "detail", "hint"}
        assert isinstance(check["required"], bool)
        assert check["status"] in {"ok", "info", "warn", "fail"}
        assert isinstance(check["detail"], str) and check["detail"]
        assert check["hint"] is None or isinstance(check["hint"], str)


def test_doctor_direct_python_call_and_global_json_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.doctor()
    text_out = capsys.readouterr().out
    assert "Python" in text_out
    assert "DawDreamer" in text_out

    cli.doctor(json_out=True)
    direct_payload = json.loads(capsys.readouterr().out)
    assert direct_payload["ok"] is True

    global_json_res = runner.invoke(app, ["--json", "doctor"])
    assert global_json_res.exit_code == 0, global_json_res.output
    global_payload = json.loads(global_json_res.stdout)
    assert global_payload["ok"] is True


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


def test_doctor_optional_dependencies_report_info_without_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibewhl.instruments import soundfont as soundfont_mod

    monkeypatch.setattr(cli.shutil, "which", lambda cmd: None)
    monkeypatch.setattr(soundfont_mod, "_HAS_FLUIDSYNTH", False)

    res = runner.invoke(app, ["doctor", "--json"])
    assert res.exit_code == 0, res.output
    assert "apt install" not in res.stdout.lower()
    assert "brew install" not in res.stdout.lower()
    payload = json.loads(res.stdout)
    assert payload["ok"] is True
    assert not any(c["status"] == "warn" for c in payload["checks"])
    by_name = {c["name"]: c for c in payload["checks"]}
    assert by_name["ffmpeg"]["required"] is False
    assert by_name["ffmpeg"]["status"] == "info"
    assert by_name["ffmpeg"]["hint"]
    assert by_name["libfluidsynth"]["required"] is False
    assert by_name["libfluidsynth"]["status"] == "info"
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


# --- PR #50: Structured JSON error envelopes, semantic exit codes, global --json ---


def test_global_json_flag_emits_structured_error_envelopes(tmp_path: Path) -> None:
    # Missing file -> exit 3 + FILE_NOT_FOUND JSON on stdout
    missing = tmp_path / "missing.wav"
    res_missing = runner.invoke(app, ["--json", "analyze", str(missing)])
    assert res_missing.exit_code == int(cli.CLIExitCode.FILE_NOT_FOUND)
    payload_missing = json.loads(res_missing.stdout)
    assert payload_missing["error_code"] == "FILE_NOT_FOUND"
    assert payload_missing["category"] == "file_not_found"

    # Corrupt audio -> exit 4 + CORRUPT_AUDIO JSON on stdout
    bad = tmp_path / "bad.wav"
    bad.write_text("not wav", encoding="utf-8")
    res_corrupt = runner.invoke(app, ["--json", "analyze", str(bad)])
    assert res_corrupt.exit_code == int(cli.CLIExitCode.CORRUPT_AUDIO)
    payload_corrupt = json.loads(res_corrupt.stdout)
    assert payload_corrupt["error_code"] == "CORRUPT_AUDIO"
    assert payload_corrupt["category"] == "corrupt_audio"

    # Invalid argument -> exit 2 + INVALID_ARGUMENT JSON on stdout with valid_values
    res_invalid = runner.invoke(
        app, ["--json", "sounds", "--category", "nonexistent_cat"]
    )
    assert res_invalid.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    payload_invalid = json.loads(res_invalid.stdout)
    assert payload_invalid["error_code"] == "INVALID_ARGUMENT"
    assert payload_invalid["valid_values"] is not None


def test_global_json_works_for_subcommands() -> None:
    res = runner.invoke(app, ["--json", "genres"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert "orchestral" in data

    res_doc = runner.invoke(app, ["--json", "doctor"])
    assert res_doc.exit_code == 0, res_doc.output
    assert json.loads(res_doc.stdout)["ok"] is True


def test_env_vibewhl_debug_reraises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VIBEWHL_DEBUG", "1")
    missing = tmp_path / "nope.wav"
    res = runner.invoke(app, ["analyze", str(missing)])
    assert res.exit_code != 0
    assert isinstance(res.exception, FileNotFoundError)


# --- PR #32: init, render, preview, sounds --preview, playback fallback ---


def test_init_and_render_to_custom_wav_leaves_no_stray_mix_wav(tmp_path: Path) -> None:
    proj_dir = tmp_path / "my_song"
    init_res = runner.invoke(app, ["init", str(proj_dir), "--template", "sfx"])
    assert init_res.exit_code == 0, init_res.output
    script = proj_dir / "song.py"
    assert script.is_file()

    # Render directly to a custom file path: must NOT leave a stray mix.wav in out_dir
    out_dir = tmp_path / "custom_out"
    custom_wav = out_dir / "custom.wav"
    render_res = runner.invoke(app, ["render", str(script), "-o", str(custom_wav)])
    assert render_res.exit_code == 0, render_res.output
    assert custom_wav.is_file()
    assert not (out_dir / "mix.wav").exists()
    # No leftover temporary directories
    assert list(out_dir.iterdir()) == [custom_wav]


@pytest.mark.parametrize("template_name", ["house", "ambient", "sfx"])
def test_init_and_render_starter_templates_emit_zero_deprecation_warnings(
    tmp_path: Path,
    template_name: str,
) -> None:
    proj_dir = tmp_path / f"proj_{template_name}"
    out_wav = tmp_path / f"{template_name}.wav"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        init_res = runner.invoke(
            app, ["init", str(proj_dir), "--template", template_name]
        )
        assert init_res.exit_code == 0, init_res.output
        script = proj_dir / "song.py"
        assert script.is_file()

        render_res = runner.invoke(app, ["render", str(script), "-o", str(out_wav)])
        assert render_res.exit_code == 0, render_res.output
        assert out_wav.is_file()

    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecations == [], [str(w.message) for w in deprecations]


def test_render_rejects_conflicting_format_and_extension(tmp_path: Path) -> None:
    script = tmp_path / "dummy.py"
    script.write_text("x = 1\n", encoding="utf-8")
    res = runner.invoke(
        app, ["render", str(script), "--format", "m4a", "-o", str(tmp_path / "foo.wav")]
    )
    assert res.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert "Conflicting --format" in res.stderr


def test_preview_and_sounds_preview_write_wav(tmp_path: Path) -> None:
    out1 = tmp_path / "bass.wav"
    res1 = runner.invoke(app, ["preview", "sub_bass", "-o", str(out1), "-d", "0.2"])
    assert res1.exit_code == 0, res1.output
    assert out1.is_file()

    out2 = tmp_path / "bass2.wav"
    res2 = runner.invoke(app, ["sounds", "--preview", "sub_bass", "-o", str(out2)])
    assert res2.exit_code == 0, res2.output
    assert out2.is_file()


def test_play_audio_iterates_all_available_backends_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from vibewhl.core import playback
    from vibewhl.core.buffer import AudioBuffer

    buf = AudioBuffer.silence(2048)
    tried: list[str] = []

    monkeypatch.setattr(
        playback, "detect_playback_backends", lambda: ["sounddevice", "ffplay", "aplay"]
    )
    monkeypatch.setattr(
        playback,
        "_play_sounddevice",
        lambda _buf: (
            tried.append("sounddevice"),
            playback.PlaybackResult(False, "sounddevice", error="no device"),
        )[1],
    )

    def _fake_subproc(backend: str, wav_path: Path) -> playback.PlaybackResult:
        tried.append(backend)
        if backend == "ffplay":
            return playback.PlaybackResult(False, backend, error="ffplay failed")
        return playback.PlaybackResult(True, backend)

    monkeypatch.setattr(playback, "_play_subprocess", _fake_subproc)
    res = playback.play_audio(buf)
    assert res.played is True
    assert res.backend == "aplay"
    assert tried == ["sounddevice", "ffplay", "aplay"]


def test_preview_without_out_uses_unique_temp_file_and_ignores_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    monkeypatch.setenv("TEMP", str(tmp_dir))
    monkeypatch.setenv("TMP", str(tmp_dir))
    monkeypatch.setattr(tempfile, "tempdir", None)

    canary = tmp_path / "canary.txt"
    canary.write_text("CANARY_UNTOUCHED\n", encoding="utf-8")
    symlink_path = tmp_dir / "vibewhl-preview-sub_bass.wav"
    symlink_path.symlink_to(canary)

    res1 = runner.invoke(app, ["preview", "sub_bass", "-d", "0.1", "--json"])
    assert res1.exit_code == 0, res1.output
    payload1 = json.loads(res1.stdout)
    path1 = Path(payload1["path"])

    assert canary.read_text(encoding="utf-8") == "CANARY_UNTOUCHED\n"
    assert path1 != symlink_path
    assert path1.parent == tmp_dir
    assert path1.name.startswith("vibewhl-preview-sub_bass-")
    assert path1.suffix == ".wav"
    assert path1.is_file()
    assert not path1.is_symlink()
    assert sf.info(str(path1)).format == "WAV"
    if os.name == "posix":
        assert stat.S_IMODE(path1.stat().st_mode) == 0o600

    # A second preview creates a distinct file and prints the actual path in text output.
    res2 = runner.invoke(app, ["preview", "sub_bass", "-d", "0.1"])
    assert res2.exit_code == 0, res2.output
    marker = "Saved WAV preview: "
    assert marker in res2.stdout
    path2 = Path(res2.stdout.split(marker, 1)[1].strip())
    assert path2 != path1
    assert path2 != symlink_path
    assert path2.parent == tmp_dir
    assert path2.is_file()
    assert canary.read_text(encoding="utf-8") == "CANARY_UNTOUCHED\n"


def test_preview_play_fallback_uses_unique_temp_file_and_ignores_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from vibewhl.core.playback import PlaybackResult

    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    monkeypatch.setenv("TEMP", str(tmp_dir))
    monkeypatch.setenv("TMP", str(tmp_dir))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(
        "vibewhl.core.playback.play_audio",
        lambda _buf, wav_path=None: PlaybackResult(
            played=False, error="no audio device"
        ),
    )

    canary = tmp_path / "canary.txt"
    canary.write_text("CANARY_UNTOUCHED\n", encoding="utf-8")
    symlink_path = tmp_dir / "vibewhl-preview-sub_bass.wav"
    symlink_path.symlink_to(canary)

    res = runner.invoke(app, ["preview", "sub_bass", "-d", "0.1", "--play", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    fallback_path = Path(payload["path"])

    assert payload["played"] is False
    assert canary.read_text(encoding="utf-8") == "CANARY_UNTOUCHED\n"
    assert fallback_path != symlink_path
    assert fallback_path.parent == tmp_dir
    assert fallback_path.is_file()
    assert sf.info(str(fallback_path)).format == "WAV"


def test_save_default_preview_cleans_up_temp_file_on_write_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from vibewhl.core.buffer import AudioBuffer

    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    monkeypatch.setenv("TEMP", str(tmp_dir))
    monkeypatch.setenv("TMP", str(tmp_dir))
    monkeypatch.setattr(tempfile, "tempdir", None)

    def _boom(*args, **kwargs) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(AudioBuffer, "save_wav_file", _boom)

    with pytest.raises(OSError, match="disk full"):
        cli._save_default_preview(AudioBuffer.silence(1024), "sub_bass")

    assert list(tmp_dir.iterdir()) == []


# --- Unified CLI error boundary for Click/Typer parsing errors & FILE_EXISTS ---


def test_click_bad_parameter_choice_and_range_emit_json_error() -> None:
    # Choice option error with global --json populates valid_values
    res_tier = runner.invoke(app, ["--json", "banks", "--tier", "bogus"])
    assert res_tier.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert res_tier.stderr == ""
    payload_tier = json.loads(res_tier.stdout)
    assert payload_tier["error_code"] == "INVALID_ARGUMENT"
    assert payload_tier["category"] == "invalid_argument"
    assert payload_tier["valid_values"] == ["studio", "standard", "starter", "legacy"]
    assert payload_tier["hint"]

    # Range option error with local --json
    res_dur = runner.invoke(
        app, ["preview", "b-kick-house", "--duration", "999", "--json"]
    )
    assert res_dur.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert res_dur.stderr == ""
    payload_dur = json.loads(res_dur.stdout)
    assert payload_dur["error_code"] == "INVALID_ARGUMENT"
    assert payload_dur["category"] == "invalid_argument"
    assert "30" in payload_dur["message"]


def test_click_usage_and_root_option_errors_emit_json_and_respect_separator() -> None:
    # Unknown subcommand with global --json
    res_cmd = runner.invoke(app, ["--json", "no-such-command"])
    assert res_cmd.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert res_cmd.stderr == ""
    payload_cmd = json.loads(res_cmd.stdout)
    assert payload_cmd["error_code"] == "INVALID_ARGUMENT"
    assert payload_cmd["category"] == "invalid_argument"

    # Unknown root option before --json (handled in VibewhlGroup.make_context)
    res_root = runner.invoke(app, ["--not-a-real-flag", "--json"])
    assert res_root.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert res_root.stderr == ""
    payload_root = json.loads(res_root.stdout)
    assert payload_root["error_code"] == "INVALID_ARGUMENT"
    assert payload_root["category"] == "invalid_argument"

    # --json after '--' must NOT activate JSON error mode
    res_after_sep = runner.invoke(app, ["banks", "--", "--json"])
    assert res_after_sep.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert res_after_sep.stdout == ""
    assert res_after_sep.stderr != ""

    # Without --json, Click/Rich stderr behavior is preserved
    res_plain = runner.invoke(app, ["banks", "--tier", "bogus"])
    assert res_plain.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert res_plain.stdout == ""
    assert res_plain.stderr != ""


def test_click_choice_type_compat_extracts_valid_values() -> None:
    class _FakeChoice:
        choices = ("alpha", "beta", "gamma")

    class _FakeParam:
        type = _FakeChoice()

        def get_error_hint(self, ctx=None) -> str:
            return "'--mode'"

    exc = cli._BadParameter("Invalid choice", param=_FakeParam())  # type: ignore[arg-type]
    err, code = cli._map_click_exception_to_cli_error(exc)
    assert code == cli.CLIExitCode.INVALID_ARGUMENT
    assert err.error_code == "INVALID_ARGUMENT"
    assert err.category == "invalid_argument"
    assert err.valid_values == ["alpha", "beta", "gamma"]


def test_init_twice_without_force_emits_file_exists_json(tmp_path: Path) -> None:
    proj_dir = tmp_path / "existing_proj"
    first = runner.invoke(app, ["init", str(proj_dir), "--json"])
    assert first.exit_code == 0, first.output

    second = runner.invoke(app, ["init", str(proj_dir), "--json"])
    assert second.exit_code == int(cli.CLIExitCode.RUNTIME_ERROR)
    assert second.stderr == ""
    payload = json.loads(second.stdout)
    assert payload["error_code"] == "FILE_EXISTS"
    assert payload["category"] == "file_exists"
    assert "--force" in payload["hint"]


def test_direct_subprocess_cli_json_parsing_error() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from vibewhl.cli import app; app()",
            "--json",
            "banks",
            "--tier",
            "bogus",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == int(cli.CLIExitCode.INVALID_ARGUMENT)
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    assert payload["error_code"] == "INVALID_ARGUMENT"
    assert payload["category"] == "invalid_argument"
    assert payload["valid_values"] == ["studio", "standard", "starter", "legacy"]
