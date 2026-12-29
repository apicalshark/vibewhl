"""Wave 2 (11 tasks) regression and verification tests:
Render Matrix, Batch Audio Processor, and Dialogue Post-Production.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl.assembly import (
    MixVariant,
    Session,
    batch_process_audio,
    export_dawproject,
    import_dawproject,
)
from vibewhl.cli import app as cli_app
from vibewhl.core import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    CorruptAudioError,
    DeliveryPreset,
    LookupValidationError,
    ParameterValidationError,
    Timeline,
    TypeValidationError,
    VibewhlError,
    tighten_multitrack_pauses,
)
from vibewhl.fx import MASTER_LOOKS, FXChain, MasterLook, dialogue_automix


def _sine(
    freq_hz: float, duration_sec: float, amp: float = 0.2, sr: int = SAMPLE_RATE
) -> np.ndarray:
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return np.vstack([sig, sig])


def _sine_buf(freq_hz: float, duration_sec: float, amp: float = 0.2) -> AudioBuffer:
    return AudioBuffer(_sine(freq_hz, duration_sec, amp, SAMPLE_RATE), SAMPLE_RATE)


# ---------------------------------------------------------------------------
# A. Render Matrix (Tasks 1 & 2)
# ---------------------------------------------------------------------------


def test_render_matrix_renders_each_variant_once_with_shared_cache_no_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """render_matrix_batch shares MixGraphCacheState across variants, never calls session.clone(),
    and renders each unique variant mix graph once regardless of how many sections reference it.
    """
    session = Session(title="matrix_perf", bpm=120.0, bars=4.0)
    session.playlist.sections.add_section("Intro", 0.0, 4.0)
    session.playlist.sections.add_section("Verse", 4.0, 4.0)
    session.playlist.sections.add_section("Chorus", 8.0, 8.0)
    session.add_track("drums", audio=_sine_buf(110.0, 8.0, amp=0.2))
    session.add_track("vox", audio=_sine_buf(440.0, 8.0, amp=0.15))
    session.add_mix_variant(MixVariant(name="Full"))
    session.add_mix_variant(MixVariant(name="Inst", exclude_tracks=("vox",)))
    session.set_render_matrix(
        {
            "full": ["Full", "Inst"],
            "Intro": ["Full", "Inst"],
            "Verse": ["Full", "Inst"],
            "Chorus": ["Full", "Inst"],
        }
    )

    clone_calls = 0
    orig_clone = Session.clone

    def _spy_clone(self: Session, *args: Any, **kwargs: Any) -> Session:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    mix_graph_calls: list[dict[str, Any]] = []
    orig_render_graph = Session._render_mix_graph

    def _spy_render_graph(self: Session, *args: Any, **kwargs: Any) -> Any:
        mix_graph_calls.append(
            {
                "has_base_cache": kwargs.get("base_cache") is not None,
                "has_out_cache": kwargs.get("out_cache") is not None,
            }
        )
        return orig_render_graph(self, *args, **kwargs)

    monkeypatch.setattr(Session, "clone", _spy_clone)
    monkeypatch.setattr(Session, "_render_mix_graph", _spy_render_graph)

    out_dir = tmp_path / "matrix_out"
    bundles = session.render_matrix_batch(out_dir, bypass_mastering=True)

    assert len(bundles) == 8
    assert clone_calls == 0
    # Only 2 unique variants -> mix graph rendered exactly twice (not 8 times!)
    assert len(mix_graph_calls) == 2
    assert mix_graph_calls[0]["has_out_cache"] is True
    assert mix_graph_calls[1]["has_base_cache"] is True
    for key, bundle in bundles.items():
        assert bundle.mix_path.is_file(), f"Missing mix.wav for {key}"


def test_render_matrix_dry_run_and_path_traversal_safety(tmp_path: Path) -> None:
    """Dry-run never crashes on full regions and never writes WAV files; path traversal is rejected."""
    session = Session(title="matrix_safe", bpm=120.0, bars=2.0)
    session.playlist.sections.add_section("Intro", 0.0, 4.0)
    session.add_track("lead", audio=_sine_buf(330.0, 4.0, amp=0.15))
    session.add_mix_variant(MixVariant(name="Main"))
    session.set_render_matrix({"full": ["Main"], "Intro": ["Main"]})

    dry_dir = tmp_path / "never_created"
    res = session.render_matrix_batch(dry_dir, dry_run=True, bypass_mastering=True)
    assert res == {}
    assert not dry_dir.exists()

    # Path traversal names must raise structured VibewhlError
    for bad_name in ("../escape", "a/b", "a\\b", "/abs", "..", "."):
        with pytest.raises(VibewhlError):
            session.add_mix_variant(MixVariant(name=bad_name))
        with pytest.raises(VibewhlError):
            session.set_render_matrix({bad_name: ["Main"]})


def test_render_matrix_cli_dry_run_validates_variants_and_regions(
    tmp_path: Path,
) -> None:
    """CLI render --dry-run validates --variants and --render-matrix regions/variants."""
    script_path = tmp_path / "song.py"
    script_path.write_text(
        """
import numpy as np
from vibewhl.assembly import MixVariant, Session
from vibewhl.core import AudioBuffer, SAMPLE_RATE

buf = AudioBuffer(np.full((2, SAMPLE_RATE), 0.1, dtype=np.float32), SAMPLE_RATE)
session = Session(title="cli_dry", bpm=120.0, bars=2.0)
session.playlist.sections.add_section("Intro", 0.0, 4.0)
session.add_track("lead", audio=buf)
session.add_mix_variant(MixVariant(name="Main"))
session.set_render_matrix({"Intro": ["Main"]})
""",
        encoding="utf-8",
    )
    runner = CliRunner()

    bad_var = runner.invoke(
        cli_app,
        [
            "render",
            str(script_path),
            "--out",
            str(tmp_path / "o1"),
            "--variants",
            "DoesNotExist",
            "--dry-run",
        ],
    )
    assert bad_var.exit_code != 0

    bad_reg = runner.invoke(
        cli_app,
        [
            "render",
            str(script_path),
            "--out",
            str(tmp_path / "o2"),
            "--render-matrix",
            "--section",
            "MissingSection",
            "--dry-run",
        ],
    )
    assert bad_reg.exit_code != 0


def test_mix_variant_non_string_fields_preserved_in_inspect_and_dawproject(
    tmp_path: Path,
) -> None:
    """Non-string MasterLook, DeliveryPreset, master_chain, and post_master_fx round-trip cleanly."""
    session = Session(title="mv_rich", bpm=120.0, bars=2.0)
    session.add_track("lead", audio=_sine_buf(440.0, 2.0, amp=0.15))

    custom_look = MasterLook(name="custom_warm", low_110_db=1.8, air_10000_db=-0.5)
    custom_preset = DeliveryPreset(
        name="custom_broadcast",
        target_lufs=-23.0,
        ceiling_dbtp=-1.5,
        tolerance_lufs=0.5,
        description="Custom broadcast preset",
    )
    m_chain = FXChain().highpass(30.0)
    p_fx = FXChain().gain(-1.0)

    session.add_mix_variant(
        MixVariant(
            name="Broadcast",
            master_look=custom_look,
            delivery_preset=custom_preset,
            master_chain=m_chain,
            post_master_fx=p_fx,
        )
    )

    insp = session.inspect()
    mv_insp = insp["mix_variants"]["Broadcast"]
    assert mv_insp["master_look"]["name"] == "custom_warm"
    assert mv_insp["delivery_preset"]["name"] == "custom_broadcast"
    assert mv_insp["master_chain"] is not None
    assert mv_insp["post_master_fx"] is not None

    dp_path = tmp_path / "mv_rich.dawproject"
    export_dawproject(session, dp_path)
    restored, _ = import_dawproject(dp_path)

    mv_r = restored.mix_variants["Broadcast"]
    assert isinstance(mv_r.master_look, MasterLook)
    assert mv_r.master_look.name == "custom_warm"
    assert mv_r.master_look.low_110_db == pytest.approx(1.8)
    assert isinstance(mv_r.delivery_preset, DeliveryPreset)
    assert mv_r.delivery_preset.name == "custom_broadcast"
    assert mv_r.delivery_preset.target_lufs == pytest.approx(-23.0)
    assert isinstance(mv_r.master_chain, FXChain)
    assert len(mv_r.master_chain.stages) == 1
    assert isinstance(mv_r.post_master_fx, FXChain)
    assert len(mv_r.post_master_fx.stages) == 1


# ---------------------------------------------------------------------------
# B. Batch Audio Processor (Tasks 3, 4, 5)
# ---------------------------------------------------------------------------


def test_batch_processor_parallel_deterministic_order_and_hires_pcm32(
    tmp_path: Path,
) -> None:
    """Batch processor preserves deterministic order with max_workers>1, keeps 96 kHz native SR,
    and writes true PCM_32 integer PCM (not FLOAT).
    """
    in_dir = tmp_path / "hires_in"
    in_dir.mkdir()
    sr_96k = 96000
    names = ["a_tone.wav", "b_tone.wav", "c_tone.wav"]
    for idx, fname in enumerate(names):
        arr = _sine(220.0 + idx * 110.0, 0.5, amp=0.2, sr=sr_96k)
        sf.write(in_dir / fname, arr.T, sr_96k, subtype="PCM_24")

    out_dir = tmp_path / "hires_out"
    rep = batch_process_audio(
        [in_dir],
        out_dir,
        output_format="wav",
        subtype="PCM_32",
        max_workers=2,
    )
    assert rep.ok is True
    assert rep.processed == 3
    assert [Path(item.source).name for item in rep.items] == names

    for fname in names:
        info = sf.info(out_dir / fname)
        assert info.samplerate == sr_96k
        assert info.subtype == "PCM_32"


def test_batch_processor_fx_tail_padding_and_unmastered_peak_guard(
    tmp_path: Path,
) -> None:
    """FX tail padding extends output for reverb/delay tails, and unmastered hot audio is headroom-guarded."""
    in_dir = tmp_path / "tail_in"
    in_dir.mkdir()
    # Short 0.3s impulse-like burst
    burst = _sine(440.0, 0.3, amp=0.4, sr=SAMPLE_RATE)
    sf.write(in_dir / "burst.wav", burst.T, SAMPLE_RATE, subtype="PCM_24")

    out_tail = tmp_path / "tail_out"
    rep_tail = batch_process_audio(
        [in_dir / "burst.wav"],
        out_tail,
        fx=FXChain().delay(delay_seconds=0.25, feedback=0.45, mix=0.5),
        output_format="wav",
    )
    assert rep_tail.ok is True
    info_tail = sf.info(out_tail / "burst.wav")
    assert info_tail.frames > int(0.3 * SAMPLE_RATE)

    # Hot float WAV (> 0 dBFS) exported unmastered to PCM_16 must not hard-clip
    hot_path = tmp_path / "hot.wav"
    hot_arr = _sine(300.0, 0.4, amp=1.8, sr=SAMPLE_RATE)
    sf.write(hot_path, hot_arr.T, SAMPLE_RATE, subtype="FLOAT")

    out_hot = tmp_path / "hot_out"
    rep_hot = batch_process_audio(
        [hot_path],
        out_hot,
        output_format="wav",
        subtype="PCM_16",
    )
    assert rep_hot.ok is True
    data_written, _ = sf.read(out_hot / "hot.wav", dtype="float32")
    assert float(np.max(np.abs(data_written))) <= 1.0
    # Verify waveform was scaled rather than hard-clipped flat at 1.0
    clipped_samples = int(np.sum(np.abs(data_written) >= 0.9999))
    assert clipped_samples == 0


def test_batch_processor_dry_run_validation_errors_and_cli_contracts(
    tmp_path: Path,
) -> None:
    """Dry-run rejects corrupt audio and bad master_look; overwrite raises FileExistsError;
    CLI --compact emits valid compact JSON and --help advertises only valid MASTER_LOOKS.
    """
    good_wav = tmp_path / "good.wav"
    sf.write(good_wav, _sine(220.0, 0.4, 0.2).T, SAMPLE_RATE)

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"NOT_A_VALID_RIFF_WAV_FILE")

    with pytest.raises(CorruptAudioError):
        batch_process_audio([corrupt_wav], tmp_path / "o1", dry_run=True)

    with pytest.raises(VibewhlError):
        batch_process_audio(
            [good_wav], tmp_path / "o2", master_look="nonexistent_look", dry_run=True
        )

    # Overwrite collision raises FileExistsError
    existing_out = tmp_path / "existing"
    existing_out.mkdir()
    (existing_out / "good.wav").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        batch_process_audio([good_wav], existing_out, force=False)

    runner = CliRunner()
    # --compact without --json must still emit valid compact JSON
    res_compact = runner.invoke(
        cli_app,
        [
            "batch-process",
            str(good_wav),
            "--out-dir",
            str(tmp_path / "compact_out"),
            "--dry-run",
            "--compact",
        ],
    )
    assert res_compact.exit_code == 0, res_compact.output
    parsed = json.loads(res_compact.output)
    assert parsed["dry_run"] is True
    assert "\n" not in res_compact.output.strip()

    # --help must not advertise invalid mastering look names
    res_help = runner.invoke(
        cli_app,
        ["batch-process", "--help"],
        env={"NO_COLOR": "1", "FORCE_COLOR": "0", "TERM": "dumb"},
    )
    clean_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res_help.output)
    assert res_help.exit_code == 0
    assert "'transparent'" not in clean_help
    assert "'warm'" not in clean_help
    for valid_hint in ("balanced", "warm_tape", "punchy"):
        assert valid_hint in MASTER_LOOKS


# ---------------------------------------------------------------------------
# C. Dialogue Automix & Pause Tightening (Tasks 6, 7, 8, 9)
# ---------------------------------------------------------------------------


def test_dialogue_automix_simplification_serialization_and_errors() -> None:
    """dialogue_automix simplifies AutomationPoint curves, supports to_dict/to_json,
    and raises structured VibewhlError on invalid weights or timelines.
    """
    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    # Constant speaker A and quiet room noise on speaker B -> smooth curve should decimate heavily
    sig_a = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    sig_b = (0.01 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
    tracks = {
        "host": AudioBuffer(np.vstack([sig_a, sig_a]), SAMPLE_RATE),
        "guest": AudioBuffer(np.vstack([sig_b, sig_b]), SAMPLE_RATE),
    }

    res = dialogue_automix(tracks, hop_ms=10.0)
    # Raw 3s at 10ms hop would be 300 points; RDP simplification should reduce dramatically
    assert len(res.gain_lanes["host"].points) < 50
    assert len(res.gain_lanes["guest"].points) < 50
    assert res.mix.data.dtype == np.float32

    d = res.to_dict()
    assert "tracks" in d and "gain_lanes" in d and "pre_level_db" in d
    parsed = json.loads(res.to_json(compact=True))
    assert parsed["mix"]["num_samples"] == n

    # Unknown/misspelled weight key -> LookupValidationError (VibewhlError)
    with pytest.raises(LookupValidationError):
        dialogue_automix(tracks, weights={"hosst": 1.0})

    # Non-mapping weights -> TypeValidationError (VibewhlError)
    with pytest.raises(TypeValidationError):
        dialogue_automix(tracks, weights=[1.0, 1.0])  # type: ignore[arg-type]

    # Invalid timeline -> TypeValidationError (VibewhlError)
    with pytest.raises(TypeValidationError):
        dialogue_automix(tracks, timeline="bad_timeline")  # type: ignore[arg-type]


def test_tighten_multitrack_pauses_no_cumulative_drift_preserves_clip_fields_and_serializes() -> (
    None
):
    """Multiple pauses with crossfade keep ripple-shifted AudioClip starts aligned with spliced audio,
    preserve all AudioClip fields, serialize to dict/JSON, and validate inputs with VibewhlError.
    """
    tl = Timeline(bpm=120.0)  # 2 beats/sec -> 1 sec = 2 beats
    speech_dur = 0.25
    speech = _sine_buf(320.0, speech_dur, amp=0.3)

    # 4 speech clips separated by 3 shared pauses of 0.8s each
    # Starts in sec: 0.0, 1.05, 2.10, 3.15 -> beats: 0.0, 2.1, 4.2, 6.3
    clips = [
        AudioClip(
            source=speech,
            start_beat=0.0,
            pitch_semitones=2.0,
            groove="mpc_swing",
            mute=False,
            gain_db=-1.5,
        ),
        AudioClip(
            source=speech,
            start_beat=2.1,
            pitch_semitones=-3.0,
            groove="mpc_swing",
            gain_db=0.5,
        ),
        AudioClip(
            source=speech,
            start_beat=4.2,
            pitch_semitones=1.5,
            stretch_rate=1.0,
            gain_db=-0.5,
        ),
        AudioClip(
            source=speech,
            start_beat=6.3,
            pitch_semitones=-1.0,
            groove="jazz_swing",
            gain_db=1.0,
        ),
    ]

    res = tighten_multitrack_pauses(
        {"host": clips},
        threshold_db=-40.0,
        max_gap_ms=150.0,
        crossfade_ms=25.0,
        timeline=tl,
    )
    assert len(res.pauses_tightened) == 3
    assert all(ed.crossfade_overlap_sec > 0.0 for ed in res.pauses_tightened)

    shifted = res.clips["host"]
    assert len(shifted) == 4
    # Verify non-basic AudioClip fields were preserved (not dropped)
    assert shifted[0].pitch_semitones == pytest.approx(2.0)
    assert shifted[0].groove == "mpc_swing"
    assert shifted[1].pitch_semitones == pytest.approx(-3.0)
    assert shifted[3].groove == "jazz_swing"

    # Verify last clip's shifted end time matches the spliced buffer's actual duration
    # (zero cumulative crossfade drift across all 3 pauses!)
    last_clip_end_sec = float(tl.beats_to_seconds(shifted[-1].start_beat)) + speech_dur
    assert last_clip_end_sec == pytest.approx(res.new_duration_sec, abs=0.002)

    # Serialization
    d = res.to_dict()
    assert len(d["pauses_tightened"]) == 3
    assert "crossfade_overlap_sec" in d["pauses_tightened"][0]
    parsed = json.loads(res.to_json(compact=True))
    assert parsed["total_removed_sec"] == pytest.approx(res.total_removed_sec)

    # Structured errors
    with pytest.raises(TypeValidationError):
        tighten_multitrack_pauses({"host": speech}, timeline="invalid")  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        tighten_multitrack_pauses({"   ": speech})
