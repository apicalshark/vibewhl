"""Tests for Phase 2 Group B (#7, #16, #17, #20, #22)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly.session import (
    MixVariant,
    RenderProgressEvent,
    Session,
)
from vibewhl.cli import app
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import multitap_echo, tape_delay
from vibewhl.fx.master import DELIVERY_PRESETS, DeliveryPreset, resolve_delivery_preset
from vibewhl.fx.reverb import ping_pong_delay, shimmer_reverb, supermassive_reverb

runner = CliRunner()


def _impulse(duration_sec: float = 0.25) -> AudioBuffer:
    n = int(SAMPLE_RATE * duration_sec)
    data = np.zeros((2, n), dtype=np.float32)
    t = np.arange(min(n, 2000), dtype=np.float32) / SAMPLE_RATE
    burst = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) * np.hanning(t.size)).astype(
        np.float32
    )
    data[0, : burst.size] = burst
    data[1, : burst.size] = burst
    return AudioBuffer(data)


def _tone(
    duration_sec: float = 1.0, amp: float = 0.2, freq: float = 220.0
) -> AudioBuffer:
    n = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


# ---------------------------------------------------------------------------
# #7 FX tail preservation & Session tail
# ---------------------------------------------------------------------------


def test_fx_processors_preserve_tail_and_cap() -> None:
    imp = _impulse(0.2)
    n0 = imp.num_samples

    # Exact finite tail on multitap_echo
    echo_default = multitap_echo(imp, taps_ms=(150.0,), gains=(0.5,), mix=0.5)
    assert echo_default.num_samples == n0
    echo_tail = multitap_echo(
        imp, taps_ms=(150.0,), gains=(0.5,), mix=0.5, preserve_tail=True
    )
    assert echo_tail.num_samples > n0

    # Explicit tail_sec cap on tape_delay and ping_pong_delay
    td = tape_delay(
        imp, delay_seconds=0.12, feedback=0.4, preserve_tail=True, tail_sec=0.3
    )
    assert td.num_samples == n0 + round(0.3 * SAMPLE_RATE)

    pp = ping_pong_delay(
        imp, delay_seconds=0.1, feedback=0.4, preserve_tail=True, tail_sec=0.25
    )
    assert pp.num_samples == n0 + round(0.25 * SAMPLE_RATE)

    # Shimmer and supermassive tail_sec
    sh = shimmer_reverb(imp, rt60_sec=1.0, mix=0.5, tail_sec=0.2)
    assert sh.num_samples == n0 + round(0.2 * SAMPLE_RATE)
    sm = supermassive_reverb(imp, rt60_sec=1.0, mix=0.5, tail_sec=0.2)
    assert sm.num_samples == n0 + round(0.2 * SAMPLE_RATE)

    # Pedalboard Delay/Reverb flush via FXChain
    pb_chain = FXChain().delay(delay_seconds=0.1, feedback=0.4, mix=0.5, tail_sec=0.3)
    pb_out = pb_chain.process(imp)
    assert pb_out.num_samples == n0 + round(0.3 * SAMPLE_RATE)

    with pytest.raises(ValueError, match="tail_sec"):
        ping_pong_delay(imp, tail_sec=-1.0)


def test_session_render_preserve_tail_and_lufs(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1)
    s.add_track(
        "lead",
        audio=_tone(1.0, amp=0.25),
        fx=FXChain().ping_pong_delay(delay_seconds=0.15, feedback=0.4, mix=0.4),
    )
    b_no_tail = s.render(tmp_path / "no_tail", target_lufs=-14.0)
    b_tail = s.render(tmp_path / "with_tail", target_lufs=-14.0, tail_sec=0.5)
    assert b_tail.mix.num_samples == b_no_tail.mix.num_samples + round(
        0.5 * SAMPLE_RATE
    )

    b_auto = s.render(tmp_path / "auto_tail", target_lufs=-14.0, preserve_tail=True)
    assert b_auto.mix.num_samples >= b_no_tail.mix.num_samples


# ---------------------------------------------------------------------------
# #16 Loudness normalization, delivery presets, and variants
# ---------------------------------------------------------------------------


def test_buffer_normalize_modes() -> None:
    buf = _tone(1.0, amp=0.1)
    peak_n = buf.normalize(mode="peak", target=-3.0)
    assert np.isclose(peak_n.peak_dbfs(), -3.0, atol=0.05)

    rms_n = buf.normalize(mode="rms", target=-12.0)
    assert np.isclose(rms_n.rms_dbfs(), -12.0, atol=0.1)

    lufs_n = buf.normalize(mode="lufs", target=-16.0, max_true_peak_dbtp=-1.0)
    assert lufs_n.peak_dbfs() <= -0.95

    tp_n = buf.normalize(mode="true_peak", target=-2.0)
    assert tp_n.peak_dbfs() <= -1.95

    # Silent buffer returns unchanged
    silent = AudioBuffer.silence(4800)
    assert np.all(silent.normalize(mode="lufs", target=-14.0).data == 0.0)


def test_delivery_presets_and_variants(tmp_path: Path) -> None:
    for name in (
        "spotify",
        "apple_music",
        "youtube",
        "club",
        "ebu_r128",
        "atsc_a85",
        "podcast_stereo",
        "cd_master",
    ):
        assert name in DELIVERY_PRESETS
        p = resolve_delivery_preset(name)
        assert isinstance(p, DeliveryPreset)

    s = Session(bpm=120.0, bars=1)
    s.add_track("drums", audio=_tone(1.5, amp=0.2, freq=100.0))
    s.add_track("vocal", audio=_tone(1.5, amp=0.2, freq=660.0))

    bundle = s.render(
        tmp_path / "out",
        delivery_preset="spotify",
        variants=[
            MixVariant(name="instrumental", exclude_tracks=("vocal",)),
            MixVariant(
                name="acapella",
                include_tracks=("vocal",),
                delivery_preset="youtube",
            ),
        ],
    )
    assert set(bundle.variants.keys()) == {"instrumental", "acapella"}
    assert (tmp_path / "out" / "variants" / "instrumental" / "mix.wav").exists()
    assert (tmp_path / "out" / "variants" / "acapella" / "mix.wav").exists()
    # Original track mutes must be restored after variant renders
    assert not s.tracks["drums"].mute
    assert not s.tracks["vocal"].mute


# ---------------------------------------------------------------------------
# #17 & #20 Progress reporting, RenderPlan preflight, CLI overrides & dry-run
# ---------------------------------------------------------------------------


def test_render_progress_events_ordered(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1)
    s.add_track("pad", audio=_tone(1.0, amp=0.2))
    events: list[RenderProgressEvent] = []
    s.render(tmp_path / "prog", on_progress=events.append)
    stages = [e.stage for e in events]
    assert stages == ["validate", "mix_graph", "mastering", "export", "complete"]

    p_events: list[RenderProgressEvent] = []
    s.render_preview(bars=(0, 1), master=True, on_progress=p_events.append)
    p_stages = [e.stage for e in p_events]
    assert p_stages == ["validate", "mix_graph", "mastering", "complete"]


def test_session_validate_preflight_catches_timeline_and_render_plan_errors() -> None:
    s = Session(bpm=120.0, bars=1)
    s.add_track("lead", audio=_tone(0.5))
    s.bpm = -5.0
    s.bars = 0
    s.tracks["lead"].fader_db = float("nan")
    report = s.validate(
        delivery_preset="nonexistent_preset",
        mix_subtype="INVALID_SUBTYPE",
        save_bus_stems=["no_such_bus"],
        tail_sec=-2.0,
        variants=[MixVariant(name="../bad", exclude_tracks=("ghost",))],
    )
    codes = {i.code for i in report.errors}
    assert "invalid_timeline" in codes
    assert "invalid_bars" in codes
    assert "invalid_mixer_value" in codes
    assert "invalid_delivery_preset" in codes
    assert "invalid_mix_subtype" in codes
    assert "unknown_bus_stem" in codes
    assert "invalid_tail_sec" in codes
    assert "invalid_variant_name" in codes
    assert "unknown_variant_track" in codes


def test_cli_render_overrides_section_and_dry_run_no_target(tmp_path: Path) -> None:
    script = tmp_path / "song.py"
    script.write_text(
        "import numpy as np\n"
        "from vibewhl.assembly.session import Session\n"
        "from vibewhl.core.buffer import AudioBuffer, SAMPLE_RATE\n"
        "from vibewhl.core.playlist import Section\n"
        "s = Session(bpm=120.0, bars=2)\n"
        "s.playlist.sections.sections.append(Section(name='intro', start_beat=0.0, length_beats=4.0))\n"
        "t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE\n"
        "w = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)\n"
        "s.add_track('pad', audio=AudioBuffer(np.vstack([w, w])))\n"
        "session = s\n",
        encoding="utf-8",
    )

    # Conflicting --section and --bars
    res_conflict = runner.invoke(
        app, ["render", str(script), "--section", "intro", "--bars", "0:1"]
    )
    assert res_conflict.exit_code != 0

    # Render with --section and --delivery-preset and --json
    out_dir = tmp_path / "sec_out"
    res_sec = runner.invoke(
        app,
        [
            "render",
            str(script),
            "-o",
            str(out_dir),
            "--section",
            "intro",
            "--delivery-preset",
            "spotify",
            "--json",
        ],
    )
    assert res_sec.exit_code == 0, res_sec.output
    payload = json.loads(res_sec.stdout)
    assert payload["section"] == "intro"
    assert len(payload["bundles"]) == 1

    # Dry-run on script with no Session/AudioBuffer -> no_render_target + non-zero exit
    empty_script = tmp_path / "empty.py"
    empty_script.write_text("x = 1 + 1\n", encoding="utf-8")
    res_empty = runner.invoke(app, ["render", str(empty_script), "--dry-run", "--json"])
    assert res_empty.exit_code != 0
    empty_payload = json.loads(res_empty.stdout)
    assert empty_payload["ok"] is False
    assert any(e["code"] == "no_render_target" for e in empty_payload["issues"])


# ---------------------------------------------------------------------------
# #22 python -m vibewhl entrypoint
# ---------------------------------------------------------------------------


def test_python_m_vibewhl_entrypoint() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "vibewhl", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "render" in proc.stdout
