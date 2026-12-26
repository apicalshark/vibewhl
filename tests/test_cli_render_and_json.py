"""Tests for render stdout isolation, script error envelopes, session discovery, flags, and sounds --preview --json."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl import cli
from vibewhl.cli import app

runner = CliRunner()


# --- Requirement 1 & 7: Starter templates, stdout isolation, zero deprecations, zero clipping ---


@pytest.mark.parametrize("template", ["house", "ambient", "sfx"])
def test_starter_templates_render_json_cleanly_without_warnings_or_clipping(
    tmp_path: Path,
    template: str,
) -> None:
    proj_dir = tmp_path / template
    init_res = runner.invoke(
        app, ["init", str(proj_dir), "--template", template, "--json"]
    )
    assert init_res.exit_code == 0, init_res.output
    init_payload = json.loads(init_res.stdout)
    script = Path(init_payload["script_path"])
    assert script.is_file()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        render_res = runner.invoke(app, ["render", str(script), "--json"])

    assert render_res.exit_code == 0, render_res.output
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecations == [], (
        f"Unexpected DeprecationWarnings for {template}: {[str(w.message) for w in deprecations]}"
    )

    assert render_res.stdout.lstrip().startswith("{")
    assert render_res.stderr == ""
    payload = json.loads(render_res.stdout)
    assert payload["script"] == str(script)
    assert payload["format"] == "wav"
    assert len(payload["bundles"]) == 1
    assert "Mastered mix:" in payload.get("script_stdout", "")

    bundle = payload["bundles"][0]
    assert bundle["format"] == "wav"
    mix_path = Path(bundle["mix_path"])
    assert mix_path.is_file()
    assert bundle["exports"]["wav"] == bundle["mix_path"]

    if template == "house":
        drums_stem = Path(bundle["stems_dir"]) / "drums.wav"
        assert drums_stem.is_file()
        data, _sr = sf.read(drums_stem, always_2d=True)
        peak = float(np.max(np.abs(data)))
        clipped = int(np.sum(np.abs(data) >= 1.0))
        assert clipped == 0, f"drums.wav clipped {clipped} samples (peak={peak:.4f})"
        assert peak < 1.0


def test_starter_template_direct_python_execution(tmp_path: Path) -> None:
    proj_dir = tmp_path / "direct_sfx"
    init_res = runner.invoke(app, ["init", str(proj_dir), "--template", "sfx"])
    assert init_res.exit_code == 0, init_res.output
    script = proj_dir / "song.py"

    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Mastered mix:" in proc.stdout
    assert "Stems:" in proc.stdout


# --- Requirement 2: Script exception boundary & --debug behavior ---


@pytest.mark.parametrize(
    ("code", "expected_exc_type", "expected_error_code", "expected_line"),
    [
        ("def broken(:\n    pass\n", "SyntaxError", "SCRIPT_SYNTAX_ERROR", 1),
        ("x = 1\ny = undefined_symbol_xyz\n", "NameError", "SCRIPT_ERROR", 2),
        ("x = 'a' + 1\n", "TypeError", "SCRIPT_ERROR", 1),
        ("x = None\nx.missing_method()\n", "AttributeError", "SCRIPT_ERROR", 2),
        (
            "import nonexistent_module_xyz_123\n",
            "ModuleNotFoundError",
            "SCRIPT_ERROR",
            1,
        ),
        ("x = 1 / 0\n", "ZeroDivisionError", "SCRIPT_ERROR", 1),
    ],
)
def test_render_catches_script_exceptions_as_structured_cli_error(
    tmp_path: Path,
    code: str,
    expected_exc_type: str,
    expected_error_code: str,
    expected_line: int,
) -> None:
    script = tmp_path / "broken_song.py"
    script.write_text(code, encoding="utf-8")

    # --json mode
    res_json = runner.invoke(app, ["render", str(script), "--json"])
    assert res_json.exit_code != 0
    assert "Traceback" not in res_json.stdout
    assert "Traceback" not in res_json.stderr
    err = json.loads(res_json.stdout)
    assert err["error_code"] == expected_error_code
    assert err["category"] == "runtime_error"
    assert err["exception_type"] == expected_exc_type
    assert err["line"] == expected_line
    assert err["file"] and err["file"].endswith("broken_song.py")
    assert err["message"]
    assert err["hint"]

    # Plain-text mode
    res_text = runner.invoke(app, ["render", str(script)])
    assert res_text.exit_code != 0
    assert res_text.stdout == ""
    assert f"Error [{expected_error_code}]" in res_text.stderr
    assert "Location:" in res_text.stderr
    assert "Hint:" in res_text.stderr
    assert "Traceback" not in res_text.stderr


def test_render_debug_flag_and_env_reraise_script_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = tmp_path / "name_err.py"
    script.write_text("value = missing_var_abc\n", encoding="utf-8")

    res_debug = runner.invoke(app, ["--debug", "render", str(script), "--json"])
    assert res_debug.exit_code != 0
    assert isinstance(res_debug.exception, NameError)

    monkeypatch.setenv("VIBEWHL_DEBUG", "1")
    res_env = runner.invoke(app, ["render", str(script), "--json"])
    assert res_env.exit_code != 0
    assert isinstance(res_env.exception, NameError)


# --- Requirement 3: Shared session discovery (build_session / create_session) ---


@pytest.mark.parametrize("factory_name", ["build_session", "create_session"])
def test_render_discovers_session_factory_without_explicit_render_call(
    tmp_path: Path,
    factory_name: str,
) -> None:
    script = tmp_path / f"{factory_name}_song.py"
    script.write_text(
        f"""from vibewhl import AudioBuffer, Session
import numpy as np

def {factory_name}() -> Session:
    print("building session via {factory_name}")
    s = Session(bpm=120.0, bars=1.0, title="Factory Test")
    t = np.linspace(0.0, 2.0, 96000, dtype=np.float32)
    wave = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    s.add_track("tone", AudioBuffer(np.vstack([wave, wave])), fader_db=-6.0)
    return s
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / f"out_{factory_name}"
    res = runner.invoke(app, ["render", str(script), "-o", str(out_dir), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert len(payload["bundles"]) == 1
    assert Path(payload["bundles"][0]["mix_path"]).is_file()
    assert f"building session via {factory_name}" in payload.get("script_stdout", "")


# --- Requirement 4: Multi-format export (wav, flac, mp3, ogg, aiff, m4a) ---


@pytest.mark.parametrize("fmt", ["flac", "mp3", "ogg", "aiff"])
def test_render_exports_all_supported_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fmt: str,
) -> None:
    # Prove native formats do not require ffmpeg
    monkeypatch.setattr(cli.shutil, "which", lambda _cmd: None)

    script = tmp_path / "tone.py"
    script.write_text(
        """from vibewhl import AudioBuffer, Session
import numpy as np

def build_session() -> Session:
    s = Session(bpm=120.0, bars=1.0, title="Format Test")
    t = np.linspace(0.0, 2.0, 96000, dtype=np.float32)
    wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    s.add_track("tone", AudioBuffer(np.vstack([wave, wave])), fader_db=-6.0)
    return s
""",
        encoding="utf-8",
    )

    # Directory output with --format
    out_dir = tmp_path / f"dir_{fmt}"
    res = runner.invoke(
        app, ["render", str(script), "-o", str(out_dir), "--format", fmt, "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["format"] == fmt
    bundle = payload["bundles"][0]
    export_path = Path(bundle["export_path"])
    assert export_path.is_file()
    assert export_path.suffix == f".{fmt}"
    assert bundle["exports"][fmt] == str(export_path)

    # Direct file output with extension
    file_dir = tmp_path / f"file_{fmt}"
    target_file = file_dir / f"custom.{fmt}"
    res_file = runner.invoke(
        app, ["render", str(script), "-o", str(target_file), "--json"]
    )
    assert res_file.exit_code == 0, res_file.output
    assert target_file.is_file()
    assert list(file_dir.iterdir()) == [target_file]


def test_render_standalone_audio_buffer_multi_format_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda _cmd: None)
    buf_script = tmp_path / "buf_only.py"
    buf_script.write_text(
        "import numpy as np\n"
        "from vibewhl.core.buffer import AudioBuffer\n"
        "print('building buffer')\n"
        "buf = AudioBuffer(np.zeros((2, 4800), dtype=np.float32))\n",
        encoding="utf-8",
    )
    buf_out_dir = tmp_path / "buf_flac"
    res_buf = runner.invoke(
        app,
        [
            "render",
            str(buf_script),
            "-o",
            str(buf_out_dir),
            "--format",
            "flac",
            "--json",
        ],
    )
    assert res_buf.exit_code == 0, res_buf.output
    buf_data = json.loads(res_buf.stdout)
    assert buf_data["format"] == "flac"
    assert Path(buf_data["path"]).is_file()
    assert Path(buf_data["path"]).suffix == ".flac"
    assert buf_data["exports"] == {"flac": buf_data["path"]}
    assert res_buf.stderr == ""
    assert "building buffer" in buf_data.get("script_stdout", "")


def test_render_rejects_invalid_format_before_running_script(tmp_path: Path) -> None:
    script = tmp_path / "should_not_run.py"
    script.write_text("raise RuntimeError('should not execute')\n", encoding="utf-8")

    res = runner.invoke(app, ["render", str(script), "--format", "wma", "--json"])
    assert res.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    err = json.loads(res.stdout)
    assert err["error_code"] == "INVALID_ARGUMENT"
    assert set(err["valid_values"]) == {
        "wav",
        "rf64",
        "w64",
        "flac",
        "mp3",
        "ogg",
        "opus",
        "aiff",
        "m4a",
    }


# --- Requirement 5: --dry-run, --bars, and --tracks ---


def test_render_dry_run_validates_without_writing_files(tmp_path: Path) -> None:
    proj_dir = tmp_path / "dry_house"
    init_res = runner.invoke(app, ["init", str(proj_dir), "--template", "sfx"])
    assert init_res.exit_code == 0, init_res.output
    script = proj_dir / "song.py"

    res = runner.invoke(app, ["render", str(script), "--dry-run", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert payload["ok"] is True
    assert payload["issues"] == []
    assert not (proj_dir / "outputs").exists()


def test_render_dry_run_on_build_session_only_script(tmp_path: Path) -> None:
    script = tmp_path / "factory_only.py"
    script.write_text(
        """from vibewhl import AudioBuffer, Session
import numpy as np

def build_session() -> Session:
    s = Session(bpm=120.0, bars=2.0)
    wave = np.zeros((2, 48000), dtype=np.float32)
    s.add_track("pad", AudioBuffer(wave))
    return s
""",
        encoding="utf-8",
    )

    res = runner.invoke(app, ["render", str(script), "--dry-run", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert payload["ok"] is True
    assert not (tmp_path / "outputs").exists()


def test_render_bars_and_tracks_partial_render(tmp_path: Path) -> None:
    script = tmp_path / "multi_track.py"
    script.write_text(
        """from vibewhl import AudioBuffer, Session
import numpy as np

def build_session() -> Session:
    s = Session(bpm=120.0, bars=4.0, title="Multi Track")
    # 4 bars at 120 bpm = 8 seconds = 384000 samples
    t = np.linspace(0.0, 8.0, 384000, dtype=np.float32)
    drums = (0.25 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    pad = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    s.add_track("drums", AudioBuffer(np.vstack([drums, drums])), fader_db=-6.0)
    s.add_track("pad", AudioBuffer(np.vstack([pad, pad])), fader_db=-6.0)
    return s
""",
        encoding="utf-8",
    )

    out_file = tmp_path / "preview.flac"
    res = runner.invoke(
        app,
        [
            "render",
            str(script),
            "--bars",
            "1:3",
            "--tracks",
            "drums",
            "-o",
            str(out_file),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["format"] == "flac"
    assert payload["bars"] == [1.0, 3.0]
    assert payload["tracks"] == ["drums"]
    assert out_file.is_file()
    # 2 bars at 120 bpm = 4.0 seconds
    assert payload["bundles"][0]["duration_seconds"] == pytest.approx(4.0, abs=0.05)


@pytest.mark.parametrize("bad_bars", ["4:2", "-1:2", "abc", "1"])
def test_render_rejects_invalid_bars_before_running_script(
    tmp_path: Path, bad_bars: str
) -> None:
    script = tmp_path / "should_not_run.py"
    script.write_text("raise RuntimeError('should not execute')\n", encoding="utf-8")

    res = runner.invoke(app, ["render", str(script), "--bars", bad_bars, "--json"])
    assert res.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    err = json.loads(res.stdout)
    assert err["error_code"] == "INVALID_ARGUMENT"


def test_render_rejects_unknown_track_with_valid_values(tmp_path: Path) -> None:
    script = tmp_path / "tracks.py"
    script.write_text(
        """from vibewhl import AudioBuffer, Session
import numpy as np

def build_session() -> Session:
    s = Session(bpm=120.0, bars=1.0)
    s.add_track("drums", AudioBuffer(np.zeros((2, 48000), dtype=np.float32)))
    s.add_track("bass", AudioBuffer(np.zeros((2, 48000), dtype=np.float32)))
    return s
""",
        encoding="utf-8",
    )

    res = runner.invoke(app, ["render", str(script), "--tracks", "lead", "--json"])
    assert res.exit_code == int(cli.CLIExitCode.INVALID_ARGUMENT)
    err = json.loads(res.stdout)
    assert err["error_code"] == "INVALID_ARGUMENT"
    assert err["valid_values"] == ["bass", "drums"]


# --- Requirement 6: sounds --preview --json ---


def test_sounds_preview_json_embeds_preview_object(tmp_path: Path) -> None:
    preview_out = tmp_path / "kick_preview.wav"
    res = runner.invoke(
        app,
        [
            "sounds",
            "--query",
            "kick",
            "--preview",
            "b-kick-house",
            "-o",
            str(preview_out),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert "preview" in payload
    preview = payload["preview"]
    assert preview["sound_id"] == "b-kick-house"
    assert preview["path"] == str(preview_out)
    assert preview["duration_seconds"] > 0
    assert preview_out.is_file()
