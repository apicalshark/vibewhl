"""Tests for Batch 3: Task #41 (wildcards + render queue) and Task #43 (import scaffolding + genre templates)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import (
    MixVariant,
    RenderJob,
    RenderQueue,
    Session,
    export_dawproject,
)
from vibewhl.cli import app
from vibewhl.core import (
    SAMPLE_RATE,
    AudioBuffer,
    ExportConfig,
    ExportFormat,
    NoteEvent,
    WildcardContext,
    export_midi,
    resolve_wildcard_template,
)
from vibewhl.instruments import GENRE_PALETTES

runner = CliRunner()


def _tone(seconds: float = 0.5, freq: float = 440.0, amp: float = 0.2) -> AudioBuffer:
    n = max(1, round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([sig, sig], axis=0), sample_rate=SAMPLE_RATE)


def _write_tiny_session_script(path: Path, title: str = "Demo") -> Path:
    path.write_text(
        f"""from pathlib import Path
import numpy as np
from vibewhl.assembly import Session
from vibewhl.core import AudioBuffer, SAMPLE_RATE

def build_session():
    s = Session(bpm=120.0, bars=1.0, title={title!r})
    n = s.total_samples
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    s.add_track("lead", AudioBuffer(np.stack([sig, sig], axis=0), sample_rate=SAMPLE_RATE))
    return s
""",
        encoding="utf-8",
    )
    return path


class TestTask41WildcardsAndRenderQueue:
    """Task #41: shared wildcard resolver, partial defaults, dry-run paths, multi-script, render-queue."""

    def test_wildcard_resolver_sanitization_and_rejection(self, tmp_path: Path) -> None:
        ctx = WildcardContext(
            project="My Song / v2",
            track="Lead Vox",
            bus="Drums",
            region="Chorus 1",
            variant="tv_mix",
            tempo=128.0,
            date="2026-12-24",
            format="flac",
            samplerate=48000,
            bitdepth="24bit",
        )
        resolved = resolve_wildcard_template(
            "$project_$track_$tempo_$date_$samplerate_$bitdepth.$format",
            ctx,
            root_dir=tmp_path,
        )
        assert resolved == "My_Song_v2_Lead_Vox_128bpm_2026-12-24_48000_24bit.flac"

        # Unknown token rejected
        with pytest.raises(ValueError, match="Unknown wildcard"):
            resolve_wildcard_template("$project_$bogus.wav", ctx, root_dir=tmp_path)

        # Path traversal rejected
        with pytest.raises(ValueError, match="escapes"):
            resolve_wildcard_template("../escape_$project.wav", ctx, root_dir=tmp_path)

    def test_session_export_stems_and_variant_wildcards(self, tmp_path: Path) -> None:
        sess = Session(bpm=124.0, bars=1.0, title="NeonPulse")
        sess.add_bus("music")
        sess.add_track("synth", _tone(2.0), bus="music")

        bundle = sess.render(
            tmp_path / "out",
            exports=[
                ExportConfig(
                    format=ExportFormat.WAV, filename="$project_$tempo.$format"
                )
            ],
            save_bus_stems=True,
            stem_template="$project_$track",
            bus_stem_template="$project_$bus",
            variants=[
                MixVariant(
                    name="tv",
                    filename_template="$project_$variant_$tempo",
                )
            ],
            bypass_mastering=True,
        )
        assert bundle.mix_path.name == "NeonPulse_124bpm.wav"
        assert (tmp_path / "out" / "stems" / "NeonPulse_synth.wav").is_file()
        assert (tmp_path / "out" / "bus_stems" / "NeonPulse_music.wav").is_file()
        assert bundle.variants["tv"].mix_path.name == "NeonPulse_tv_124bpm.wav"

    def test_cli_partial_defaults_dry_run_and_render_queue(
        self, tmp_path: Path
    ) -> None:
        s1 = _write_tiny_session_script(tmp_path / "song_a.py", "SongA")
        s2 = _write_tiny_session_script(tmp_path / "song_b.py", "SongB")

        # 1. Partial render distinct default filename for --bars
        part_dir = tmp_path / "partial_out"
        res_part = runner.invoke(
            app,
            [
                "render",
                str(s1),
                "--bars",
                "0:1",
                "-o",
                str(part_dir),
                "--bypass-mastering",
                "--json",
            ],
        )
        assert res_part.exit_code == 0, res_part.output
        part_data = json.loads(res_part.stdout)
        assert Path(part_data["bundles"][0]["mix_path"]).name == "mix_bars_0-1.wav"

        # 2. --dry-run prints resolved output paths
        res_dry = runner.invoke(
            app,
            ["render", str(s1), "-o", str(tmp_path / "dry_out"), "--dry-run", "--json"],
        )
        assert res_dry.exit_code == 0, res_dry.output
        dry_data = json.loads(res_dry.stdout)
        assert dry_data["dry_run"] is True
        assert any(p.endswith("mix.wav") for p in dry_data["resolved_paths"])

        # 3. YAML render-queue via CLI + Python RenderQueue API
        manifest = tmp_path / "queue.yaml"
        manifest.write_text(
            f"""jobs:
  - name: song_a
    script: {s1.name}
    out: q_out_a
    bypass_mastering: true
  - name: song_b
    script: {s2.name}
    out: q_out_b
    bypass_mastering: true
""",
            encoding="utf-8",
        )
        res_q = runner.invoke(
            app,
            ["render-queue", str(manifest), "--workers", "2", "--json"],
        )
        assert res_q.exit_code == 0, res_q.output
        q_data = json.loads(res_q.stdout)
        assert q_data["ok"] is True
        assert q_data["succeeded"] == 2
        assert (tmp_path / "q_out_a" / "mix.wav").is_file()
        assert (tmp_path / "q_out_b" / "mix.wav").is_file()

        # Python API sanity check
        rq = RenderQueue([RenderJob(script=s1, out=tmp_path / "api_dry", dry_run=True)])
        summary = rq.run(dry_run=True)
        assert summary.ok
        assert summary.results[0].status == "dry_run"


class TestTask43ScaffoldingAndGenreTemplates:
    """Task #43: --list-templates, all 8 GENRE_PALETTES, init --from, import-dawproject --scaffold."""

    def test_list_templates_includes_all_genre_palettes(self) -> None:
        res = runner.invoke(app, ["init", "--list-templates", "--json"])
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        names = {t["name"] for t in payload["templates"]}
        for required in ("house", "ambient", "sfx", *GENRE_PALETTES.keys()):
            assert required in names

    def test_scaffold_genre_template_and_refuse_overwrite(self, tmp_path: Path) -> None:
        proj = tmp_path / "anime_proj"
        res = runner.invoke(app, ["init", str(proj), "-t", "anime_pop", "--json"])
        assert res.exit_code == 0, res.output
        song_py = proj / "song.py"
        assert song_py.is_file()

        # Dry-run validate the generated script offline
        res_dry = runner.invoke(app, ["render", str(song_py), "--dry-run", "--json"])
        assert res_dry.exit_code == 0, res_dry.output

        # Refuses overwrite without --force
        res_fail = runner.invoke(app, ["init", str(proj), "-t", "rock"])
        assert res_fail.exit_code != 0

        # Succeeds with --force
        res_force = runner.invoke(app, ["init", str(proj), "-t", "rock", "--force"])
        assert res_force.exit_code == 0, res_force.output

    def test_init_from_midi_stems_and_dawproject_scaffold(self, tmp_path: Path) -> None:
        # 1. MIDI source
        midi_path = tmp_path / "sketch.mid"
        export_midi(
            {
                "lead": [
                    NoteEvent(
                        pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100
                    )
                ]
            },
            midi_path,
            bpm=120.0,
        )
        midi_proj = tmp_path / "from_midi"
        res_m = runner.invoke(
            app, ["init", str(midi_proj), "--from", str(midi_path), "--json"]
        )
        assert res_m.exit_code == 0, res_m.output
        assert (midi_proj / "assets" / "sketch.mid").is_file()
        assert (midi_proj / "song.py").is_file()
        assert (
            runner.invoke(
                app, ["render", str(midi_proj / "song.py"), "--dry-run"]
            ).exit_code
            == 0
        )

        # 2. Audio stems directory
        stems_src = tmp_path / "raw_stems"
        stems_src.mkdir()
        _tone(0.5, freq=110.0).save_wav(stems_src / "bass_sub.wav")
        _tone(0.5, freq=440.0).save_wav(stems_src / "kick_drum.wav")
        stems_proj = tmp_path / "from_stems"
        res_s = runner.invoke(
            app, ["init", str(stems_proj), "--from", str(stems_src), "--json"]
        )
        assert res_s.exit_code == 0, res_s.output
        assert (stems_proj / "assets" / "bass_sub.wav").is_file()
        assert (stems_proj / "assets" / "kick_drum.wav").is_file()
        assert (
            runner.invoke(
                app, ["render", str(stems_proj / "song.py"), "--dry-run"]
            ).exit_code
            == 0
        )

        # 3. DAWproject via import-dawproject --scaffold
        dp_sess = Session(bpm=120.0, bars=1.0, title="DP Demo")
        dp_sess.add_track("tone", _tone(2.0))
        dp_archive = tmp_path / "demo.dawproject"
        export_dawproject(dp_sess, dp_archive)
        dp_proj = tmp_path / "from_dp"
        res_dp = runner.invoke(
            app,
            [
                "import-dawproject",
                str(dp_archive),
                "--scaffold",
                str(dp_proj),
                "--json",
            ],
        )
        assert res_dp.exit_code == 0, res_dp.output
        dp_payload = json.loads(res_dp.stdout)
        assert "scaffold" in dp_payload
        assert (dp_proj / "assets" / "demo.dawproject").is_file()
        assert (dp_proj / "song.py").is_file()
        assert (
            runner.invoke(
                app, ["render", str(dp_proj / "song.py"), "--dry-run"]
            ).exit_code
            == 0
        )

    def test_scaffold_from_source_escapes_malicious_filenames_in_docstrings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Filenames containing triple quotes, backslashes, or newlines cannot inject code."""
        import ast

        from vibewhl.assembly import Session, export_dawproject
        from vibewhl.core.midi_io import export_midi
        from vibewhl.core.timeline import NoteEvent

        monkeypatch.chdir(tmp_path)
        runner = CliRunner()
        canary = tmp_path / "canary_executed.txt"
        payload = 'demo""";open("canary_executed.txt","w").write("INERT_CANARY");"""\\\n\'\'\''

        # 1. MIDI branch
        midi_path = tmp_path / f"{payload}.mid"
        export_midi(
            {"lead": [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]},
            midi_path,
            bpm=120.0,
        )
        midi_out = tmp_path / "out_midi"
        res_m = runner.invoke(app, ["init", str(midi_out), "--from", str(midi_path)])
        assert res_m.exit_code == 0, res_m.output
        tree_m = ast.parse((midi_out / "song.py").read_text(encoding="utf-8"))
        assert isinstance(tree_m.body[0], ast.Expr)
        assert isinstance(tree_m.body[0].value, ast.Constant)
        assert isinstance(tree_m.body[0].value.value, str)
        assert isinstance(tree_m.body[1], ast.ImportFrom)
        res_m_dry = runner.invoke(
            app, ["render", str(midi_out / "song.py"), "--dry-run"]
        )
        assert res_m_dry.exit_code == 0, res_m_dry.output
        assert not canary.exists()

        # 2. Audio stem directory branch
        stems_dir = tmp_path / f"stems_{payload}"
        stems_dir.mkdir()
        _tone(0.25, freq=220.0).save_wav(stems_dir / "kick.wav")
        stems_out = tmp_path / "out_stems"
        res_s = runner.invoke(app, ["init", str(stems_out), "--from", str(stems_dir)])
        assert res_s.exit_code == 0, res_s.output
        tree_s = ast.parse((stems_out / "song.py").read_text(encoding="utf-8"))
        assert isinstance(tree_s.body[0], ast.Expr)
        assert isinstance(tree_s.body[0].value, ast.Constant)
        assert isinstance(tree_s.body[0].value.value, str)
        assert isinstance(tree_s.body[1], ast.ImportFrom)
        res_s_dry = runner.invoke(
            app, ["render", str(stems_out / "song.py"), "--dry-run"]
        )
        assert res_s_dry.exit_code == 0, res_s_dry.output
        assert not canary.exists()

        # 3. DAWproject branch
        dp_sess = Session(bpm=120.0, bars=1.0, title="Safe")
        dp_sess.add_track("tone", _tone(1.0))
        dp_path = tmp_path / f"{payload}.dawproject"
        export_dawproject(dp_sess, dp_path)
        dp_out = tmp_path / "out_dp"
        res_dp = runner.invoke(
            app, ["import-dawproject", str(dp_path), "--scaffold", str(dp_out)]
        )
        assert res_dp.exit_code == 0, res_dp.output
        tree_dp = ast.parse((dp_out / "song.py").read_text(encoding="utf-8"))
        assert isinstance(tree_dp.body[0], ast.Expr)
        assert isinstance(tree_dp.body[0].value, ast.Constant)
        assert isinstance(tree_dp.body[0].value.value, str)
        assert isinstance(tree_dp.body[1], ast.ImportFrom)
        res_dp_dry = runner.invoke(
            app, ["render", str(dp_out / "song.py"), "--dry-run"]
        )
        assert res_dp_dry.exit_code == 0, res_dp_dry.output
        assert not canary.exists()

    def test_rpp_scaffolding_rejects_symlinks_and_allows_regular_media(
        self, tmp_path: Path
    ) -> None:
        """RPP scaffolding rejects symlinked media dirs/files and still copies regular media."""
        from vibewhl.cli_templates import scaffold_from_source
        from vibewhl.core.errors import ParameterValidationError

        runner = CliRunner()
        external_dir = tmp_path / "external_outside"
        external_dir.mkdir()
        canary = external_dir / "canary.txt"
        canary.write_text("inert-canary-marker\n", encoding="utf-8")

        minimal_rpp = '<REAPER_PROJECT 0.1 "7.0" 0\n  TEMPO 120 4 4\n>\n'

        # 1. Symlinked file inside <stem>_media/ rejected via init --from and direct call
        untrusted_a = tmp_path / "untrusted_a"
        (untrusted_a / "demo_media").mkdir(parents=True)
        (untrusted_a / "demo.rpp").write_text(minimal_rpp, encoding="utf-8")
        (untrusted_a / "demo_media" / "canary.txt").symlink_to(canary)

        out_a = tmp_path / "out_a"
        with pytest.raises(ParameterValidationError, match="Symlink"):
            scaffold_from_source(untrusted_a / "demo.rpp", out_a)
        assert not (out_a / "assets" / "demo_media").exists()

        res_a = runner.invoke(
            app,
            [
                "init",
                str(tmp_path / "cli_out_a"),
                "--from",
                str(untrusted_a / "demo.rpp"),
            ],
        )
        assert res_a.exit_code != 0
        assert not (
            tmp_path / "cli_out_a" / "assets" / "demo_media" / "canary.txt"
        ).exists()

        # 2. Symlinked <stem>_media directory rejected via import-rpp --scaffold
        untrusted_b = tmp_path / "untrusted_b"
        untrusted_b.mkdir()
        (untrusted_b / "demo.rpp").write_text(minimal_rpp, encoding="utf-8")
        (untrusted_b / "demo_media").symlink_to(external_dir)

        out_b = tmp_path / "out_b"
        res_b = runner.invoke(
            app,
            ["import-rpp", str(untrusted_b / "demo.rpp"), "--scaffold", str(out_b)],
        )
        assert res_b.exit_code != 0
        assert not (out_b / "assets" / "demo_media" / "canary.txt").exists()

        # 3. Nested symlinked subdirectory rejected
        untrusted_c = tmp_path / "untrusted_c"
        (untrusted_c / "demo_media").mkdir(parents=True)
        (untrusted_c / "demo.rpp").write_text(minimal_rpp, encoding="utf-8")
        (untrusted_c / "demo_media" / "nested_link").symlink_to(external_dir)

        out_c = tmp_path / "out_c"
        with pytest.raises(ParameterValidationError, match="Symlink"):
            scaffold_from_source(untrusted_c / "demo.rpp", out_c)
        assert not (out_c / "assets" / "demo_media").exists()

        # 4. Broken symlink inside <stem>_media/ rejected
        untrusted_d = tmp_path / "untrusted_d"
        (untrusted_d / "demo_media").mkdir(parents=True)
        (untrusted_d / "demo.rpp").write_text(minimal_rpp, encoding="utf-8")
        (untrusted_d / "demo_media" / "broken.wav").symlink_to(
            tmp_path / "does_not_exist.wav"
        )

        out_d = tmp_path / "out_d"
        with pytest.raises(ParameterValidationError, match="Symlink"):
            scaffold_from_source(untrusted_d / "demo.rpp", out_d)
        assert not (out_d / "assets" / "demo_media").exists()

        # 5. Valid regular <stem>_media/ directory scaffolds cleanly
        valid_dir = tmp_path / "valid_rpp"
        (valid_dir / "demo_media" / "sub").mkdir(parents=True)
        (valid_dir / "demo.rpp").write_text(minimal_rpp, encoding="utf-8")
        _tone(0.1).save_wav(valid_dir / "demo_media" / "sub" / "clip.wav")

        out_ok = tmp_path / "out_ok"
        res_ok = runner.invoke(
            app, ["init", str(out_ok), "--from", str(valid_dir / "demo.rpp")]
        )
        assert res_ok.exit_code == 0, res_ok.output
        assert (out_ok / "assets" / "demo_media" / "sub" / "clip.wav").is_file()

    def test_scaffold_from_source_rejects_symlinks_across_all_source_types(
        self, tmp_path: Path
    ) -> None:
        """Wave 1 Task 1: scaffold_from_source rejects symlinked sources and stem entries."""
        from vibewhl.cli_templates import scaffold_from_source
        from vibewhl.core.errors import ParameterValidationError

        outside = tmp_path / "outside"
        outside.mkdir()
        secret_wav = outside / "secret.wav"
        _tone(0.1).save_wav(secret_wav)

        # 1. Symlinked stem file inside stem directory
        stems_sym_file = tmp_path / "stems_sym_file"
        stems_sym_file.mkdir()
        (stems_sym_file / "kick.wav").symlink_to(secret_wav)
        out_1 = tmp_path / "out_sym_file"
        with pytest.raises(ParameterValidationError, match="Symlink"):
            scaffold_from_source(stems_sym_file, out_1)
        assert not (out_1 / "assets").exists()

        # 2. Broken symlink inside stem directory (even non-audio extension)
        stems_broken = tmp_path / "stems_broken"
        stems_broken.mkdir()
        _tone(0.1).save_wav(stems_broken / "good.wav")
        (stems_broken / "dangling.wav").symlink_to(tmp_path / "missing_target.wav")
        out_2 = tmp_path / "out_broken"
        with pytest.raises(ParameterValidationError, match="Symlink"):
            scaffold_from_source(stems_broken, out_2)
        assert not (out_2 / "assets").exists()

        # 3. Symlinked stem directory itself (both API and CLI)
        real_stems = tmp_path / "real_stems"
        real_stems.mkdir()
        _tone(0.1).save_wav(real_stems / "bass.wav")
        sym_stems = tmp_path / "sym_stems"
        sym_stems.symlink_to(real_stems)
        out_3 = tmp_path / "out_sym_dir"
        with pytest.raises(ParameterValidationError, match="Symlink"):
            scaffold_from_source(sym_stems, out_3)
        res_cli = runner.invoke(
            app, ["init", str(tmp_path / "cli_sym_dir"), "--from", str(sym_stems)]
        )
        assert res_cli.exit_code != 0

        # 4. Symlinked single-file source (.mid)
        real_mid = tmp_path / "real.mid"
        export_midi(
            {"lead": [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]},
            real_mid,
            bpm=120.0,
        )
        sym_mid = tmp_path / "sym.mid"
        sym_mid.symlink_to(real_mid)
        with pytest.raises(ParameterValidationError, match="Symlink"):
            scaffold_from_source(sym_mid, tmp_path / "out_sym_mid")

        # 5. Valid regular stem directory still succeeds
        out_ok = tmp_path / "out_valid_stems"
        info = scaffold_from_source(real_stems, out_ok)
        assert (out_ok / "assets" / "bass.wav").is_file()
        assert Path(info["script_path"]).is_file()

    def test_scaffold_rejects_filename_path_traversal(self, tmp_path: Path) -> None:
        """Wave 1 Task 6: scaffold_session & scaffold_from_source reject escaping filenames."""
        from vibewhl.cli_templates import scaffold_from_source, scaffold_session
        from vibewhl.core.errors import ParameterValidationError

        midi_path = tmp_path / "src.mid"
        export_midi(
            {"lead": [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]},
            midi_path,
            bpm=120.0,
        )

        bad_names = [
            "../escaped.py",
            str(tmp_path / "abs_escaped.py"),
            "sub/song.py",
            r"sub\song.py",
            "song\x00.py",
            "",
            ".",
            "..",
        ]
        proj = tmp_path / "proj"
        for bad in bad_names:
            with pytest.raises(ParameterValidationError):
                scaffold_session(proj, template="house", filename=bad)
            with pytest.raises(ParameterValidationError):
                scaffold_from_source(midi_path, proj, filename=bad)

        assert not (tmp_path / "escaped.py").exists()
        assert not (tmp_path / "abs_escaped.py").exists()

        # Symlink target at destination script path is also rejected
        proj.mkdir(parents=True, exist_ok=True)
        outside_target = tmp_path / "outside_script.py"
        outside_target.write_text("# original\n", encoding="utf-8")
        (proj / "song.py").symlink_to(outside_target)
        with pytest.raises(ParameterValidationError, match="symlink"):
            scaffold_session(proj, template="house", filename="song.py", force=True)
        with pytest.raises(ParameterValidationError, match="symlink"):
            scaffold_from_source(midi_path, proj, filename="song.py", force=True)
        assert outside_target.read_text(encoding="utf-8") == "# original\n"
