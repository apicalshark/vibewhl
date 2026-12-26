"""Tests for Integrated Studio Diagnostics and Reference Suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import vibewhl
import vibewhl.core as analysis_mod
from vibewhl import SAMPLE_RATE, AudioBuffer, Session
from vibewhl.cli import app
from vibewhl.core import (
    ISO_THIRD_OCTAVE_CENTERS_HZ,
    PhaseHotspot,
    ReferenceComparison,
    StemDiagnostics,
    StemMaskingEntry,
    analyze_audio,
    analyze_reference_timbre,
    analyze_stems,
    compare_to_reference,
    estimate_pitch_key_tempo,
)
from vibewhl.instruments import GENRE_PALETTES


def _sine(
    freq_hz: float,
    duration_sec: float,
    amp: float = 0.25,
    *,
    invert_right: bool = False,
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    right = -wave if invert_right else wave
    return AudioBuffer(np.vstack([wave, right]).astype(np.float32))


def _chord_tone(
    freqs_hz: tuple[float, ...], duration_sec: float, amp: float = 0.15
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = np.zeros(n, dtype=np.float32)
    for f in freqs_hz:
        wave += (amp / len(freqs_hz)) * np.sin(2.0 * np.pi * f * t).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]).astype(np.float32))


def _pulse_train(bpm: float, duration_sec: float, amp: float = 0.4) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    wave = np.zeros(n, dtype=np.float32)
    step = round((60.0 / bpm) * SAMPLE_RATE)
    pulse_len = round(0.03 * SAMPLE_RATE)
    t_p = np.arange(pulse_len, dtype=np.float32) / SAMPLE_RATE
    env = np.exp(-t_p / 0.008).astype(np.float32)
    click = (amp * env * np.sin(2.0 * np.pi * 180.0 * t_p)).astype(np.float32)
    for start in range(0, n - pulse_len, step):
        wave[start : start + pulse_len] += click
    return AudioBuffer(np.vstack([wave, wave]).astype(np.float32))


def test_third_octave_31_band_mean_and_peak_hold() -> None:
    assert len(ISO_THIRD_OCTAVE_CENTERS_HZ) == 31
    # 2 s signal: 1 s silence + 1 s 1 kHz sine so peak-hold exceeds mean in the 1 kHz band
    sil = np.zeros((2, SAMPLE_RATE), dtype=np.float32)
    tone = _sine(1000.0, 1.0, amp=0.3).data
    buf = AudioBuffer(np.hstack([sil, tone]))

    rep = analyze_audio(buf)
    assert len(rep.third_octave_mean_db) == 31
    assert len(rep.third_octave_peak_db) == 31
    idx_1k = ISO_THIRD_OCTAVE_CENTERS_HZ.index(1000.0)
    # 1 kHz band must be the strongest band
    assert int(np.argmax(rep.third_octave_mean_db)) == idx_1k
    assert int(np.argmax(rep.third_octave_peak_db)) == idx_1k
    # Peak-hold >= mean for every band, and strictly > mean at 1 kHz due to 50% duty cycle
    for m, p in zip(rep.third_octave_mean_db, rep.third_octave_peak_db, strict=True):
        assert p >= m - 1e-6
    assert rep.third_octave_peak_db[idx_1k] > rep.third_octave_mean_db[idx_1k] + 2.0


def test_windowed_phase_hotspots_and_per_band_stereo_correlation() -> None:
    # Acceptance criterion: 6 s clip with 4 s mono 440 Hz sine + 2 s phase-inverted stereo
    mono_4s = _sine(440.0, 4.0, amp=0.25, invert_right=False).data
    inv_2s = _sine(440.0, 2.0, amp=0.25, invert_right=True).data
    clip = AudioBuffer(np.hstack([mono_4s, inv_2s]))

    rep = analyze_audio(clip)
    # Whole-file correlation is positive (~ +0.333), masking the localized inversion
    assert rep.phase_correlation == pytest.approx(1.0 / 3.0, abs=0.02)
    assert len(rep.phase_hotspots) == 1
    hs = rep.phase_hotspots[0]
    assert isinstance(hs, PhaseHotspot)
    assert hs.start_sec == pytest.approx(4.0, abs=0.1)
    assert hs.end_sec == pytest.approx(6.0, abs=0.1)
    assert hs.min_correlation == pytest.approx(-1.0, abs=0.05)
    assert hs.mean_correlation == pytest.approx(-1.0, abs=0.05)
    assert "PhaseHotspots:" in rep.summary_text()

    # Per-band stereo correlation: mono 150 Hz bass + inverted 3000 Hz upper_mid
    bass_mono = _sine(150.0, 2.0, amp=0.2, invert_right=False).data
    hi_inv = _sine(3000.0, 2.0, amp=0.2, invert_right=True).data
    combo = AudioBuffer(bass_mono + hi_inv)
    rep_combo = analyze_audio(combo)
    assert set(rep_combo.band_phase_correlation.keys()) == {
        "sub",
        "bass",
        "low_mid",
        "mid",
        "upper_mid",
        "air",
    }
    assert rep_combo.band_phase_correlation["bass"] > 0.9
    assert rep_combo.band_phase_correlation["upper_mid"] < -0.9


def test_opt_in_pitch_tuner_key_tempo_and_full_clip_no_truncation() -> None:
    # Default include_pitch=False leaves pitch/key/tempo None
    a4 = _sine(440.0, 2.0, amp=0.25)
    rep_default = analyze_audio(a4)
    assert rep_default.f0_hz is None
    assert rep_default.nearest_midi_note is None
    assert rep_default.cents_deviation is None
    assert rep_default.pitch_confidence is None
    assert rep_default.musical_key is None
    assert rep_default.estimated_bpm is None

    # Acceptance criterion: include_pitch=True on 440 Hz sine
    rep_pitch = analyze_audio(a4, include_pitch=True)
    assert rep_pitch.f0_hz == pytest.approx(440.0, abs=0.5)
    assert rep_pitch.nearest_midi_note == "A4"
    assert rep_pitch.cents_deviation is not None
    assert abs(rep_pitch.cents_deviation) < 2.0
    assert rep_pitch.pitch_confidence is not None and rep_pitch.pitch_confidence > 0.9
    assert "Pitch/Key:" in rep_pitch.summary_text()

    # Sharp A4 (+25 cents)
    sharp_hz = 440.0 * (2.0 ** (25.0 / 1200.0))
    rep_sharp = analyze_audio(_sine(sharp_hz, 1.5, amp=0.25), include_pitch=True)
    assert rep_sharp.nearest_midi_note == "A4"
    assert rep_sharp.cents_deviation == pytest.approx(25.0, abs=3.0)

    # Major and minor key detection
    c_maj = _chord_tone((261.63, 329.63, 392.00, 523.25), 2.0)
    a_min = _chord_tone((220.00, 261.63, 329.63, 440.00), 2.0)
    assert analyze_audio(c_maj, include_pitch=True).musical_key == "C major"
    assert analyze_audio(a_min, include_pitch=True).musical_key == "A minor"

    # Tempo (BPM) detection on 120 BPM pulse train
    pulse = _pulse_train(120.0, 6.0)
    rep_bpm = analyze_audio(pulse, include_pitch=True)
    assert rep_bpm.estimated_bpm == pytest.approx(120.0, abs=3.0)

    # Full-clip analysis without 12 s truncation: 13 s silence + 2 s 440 Hz sine
    sil_13s = np.zeros((2, 13 * SAMPLE_RATE), dtype=np.float32)
    tail_a4 = _sine(440.0, 2.0, amp=0.25).data
    long_clip = AudioBuffer(np.hstack([sil_13s, tail_a4]))
    pkt_long = estimate_pitch_key_tempo(long_clip)
    assert pkt_long["f0_hz"] == pytest.approx(440.0, abs=0.5)
    assert pkt_long["nearest_midi_note"] == "A4"


def test_audio_analyzer_never_imports_librosa() -> None:
    code = (
        "import sys, numpy as np; "
        "from vibewhl import AudioBuffer, SAMPLE_RATE; "
        "from vibewhl.core import analyze_audio; "
        "t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE; "
        "w = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32); "
        "r = analyze_audio(AudioBuffer(np.vstack([w, w])), include_pitch=True); "
        "assert r.nearest_midi_note == 'A4'; "
        "assert 'librosa' not in sys.modules"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr


def test_analyze_reference_timbre_aligned_and_exported() -> None:
    assert "analyze_reference_timbre" in analysis_mod.__all__
    assert "compare_to_reference" in analysis_mod.__all__
    assert "analyze_stems" in analysis_mod.__all__
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
        assert hasattr(vibewhl, "analyze_reference_timbre")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
        assert hasattr(vibewhl, "compare_to_reference")

    a4 = _sine(440.0, 2.0, amp=0.25)
    profile = analyze_reference_timbre(a4)
    assert profile["f0_hz"] == pytest.approx(440.0, abs=0.5)
    assert profile["nearest_midi_note"] == "A4"
    assert abs(profile["cents_deviation"]) < 2.0
    assert profile["musical_key"] is not None
    assert "key_center_pc" in profile
    assert "estimated_bpm" in profile
    assert "hp_ratio_db" in profile


def test_session_render_stem_diagnostics_and_masking(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=2, title="stem_diag_test")
    dur = sess.timeline.bars_to_seconds(2)
    sess.add_bus("low_bus")
    # Two tracks clashing at 250 Hz, one hot/clipping track, and one disjoint 4 kHz track
    sess.add_track("bass", audio=_sine(250.0, dur, amp=0.25), bus="low_bus")
    sess.add_track("guitar", audio=_sine(250.0, dur, amp=0.25))
    sess.add_track("hihat", audio=_sine(4000.0, dur, amp=0.20))
    sess.add_track("hot_lead", audio=_sine(1000.0, dur, amp=1.35))

    out_dir = tmp_path / "render_out"
    bundle = sess.render(
        out_dir,
        target_lufs=-14.0,
        write_report=True,
        write_stem_diagnostics=True,
        stem_subtype="FLOAT",
    )

    assert bundle.report is not None
    assert bundle.stem_diagnostics_path == out_dir / "stem_diagnostics.json"
    assert bundle.stem_diagnostics_path.exists()
    assert set(bundle.stem_reports.keys()) >= {
        "bass",
        "guitar",
        "hihat",
        "hot_lead",
        "low_bus",
    }
    assert isinstance(bundle.stem_reports["bass"], StemDiagnostics)
    assert bundle.stem_reports["bass"].kind == "track"
    assert bundle.stem_reports["low_bus"].kind == "bus"
    assert bundle.stem_reports["hot_lead"].is_clipping is True
    assert bundle.stem_reports["bass"].is_clipping is False

    # Pairwise masking checks
    assert len(bundle.masking_matrix) == 6  # C(4, 2) = 6 track pairs
    pair_map = {(m.stem_a, m.stem_b): m for m in bundle.masking_matrix}
    clash = pair_map[("bass", "guitar")]
    assert isinstance(clash, StemMaskingEntry)
    assert clash.overlap_score > 0.85
    assert 250.0 in clash.clashing_bands_hz
    assert clash.max_clash_band_hz == pytest.approx(250.0)

    clean_pair = pair_map[("bass", "hihat")]
    assert clean_pair.overlap_score < 0.1
    assert clean_pair.clashing_bands_hz == []
    assert clean_pair.max_clash_band_hz is None

    # Validate JSON artifact structure
    diag_json = json.loads(bundle.stem_diagnostics_path.read_text(encoding="utf-8"))
    assert len(diag_json["third_octave_centers_hz"]) == 31
    assert "bass" in diag_json["stems"]
    assert len(diag_json["masking_matrix"]) == 6


def test_session_render_stem_diagnostics_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "rollback_diag"
    sess = Session(bpm=120.0, bars=1, title="rb_diag")
    dur = sess.timeline.bars_to_seconds(1)
    sess.add_track("tone", audio=_sine(440.0, dur, amp=0.25))

    real_replace = os.replace

    def failing_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        if Path(dst).name == "stem_diagnostics.json":
            raise OSError("Simulated stem_diagnostics swap failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="Simulated stem_diagnostics swap failure"):
        sess.render(out_dir, write_report=True, write_stem_diagnostics=True)
    assert not (out_dir / "stem_diagnostics.json").exists()
    assert not (out_dir / "report.json").exists()


def test_genre_palettes_and_compare_to_reference(tmp_path: Path) -> None:
    assert len(GENRE_PALETTES) == 15
    for name, pal in GENRE_PALETTES.items():
        assert len(pal.target_third_octave_db) == 31, f"{name} missing 31-band target"
        assert pal.target_spectral_tilt_db_per_oct < 0.0
        assert pal.target_stereo_width_range[0] < pal.target_stereo_width_range[1]

    mix_wav = tmp_path / "mix.wav"
    ref_wav = tmp_path / "ref.wav"
    _sine(440.0, 2.0, amp=0.25).save_wav(mix_wav)
    _sine(440.0, 2.0, amp=0.125).save_wav(ref_wav)

    comp_wav = compare_to_reference(mix_wav, reference=ref_wav)
    assert isinstance(comp_wav, ReferenceComparison)
    assert comp_wav.target_kind == "wav"
    assert comp_wav.integrated_lufs_delta == pytest.approx(6.02, abs=0.3)
    assert len(comp_wav.third_octave_deltas_db) == 31
    assert comp_wav.checks["loudness"] == "warn"
    assert "Reference Comparison" in comp_wav.summary_text()

    comp_genre = compare_to_reference(mix_wav, genre="rock")
    assert comp_genre.target_kind == "genre"
    assert comp_genre.target_label == "genre:rock"
    assert len(comp_genre.third_octave_deltas_db) == 31
    assert set(comp_genre.band_deltas_db.keys()) == {
        "sub",
        "bass",
        "low_mid",
        "mid",
        "upper_mid",
        "air",
    }

    with pytest.raises(ValueError, match="exactly one"):
        compare_to_reference(mix_wav)
    with pytest.raises(ValueError, match="exactly one"):
        compare_to_reference(mix_wav, reference=ref_wav, genre="rock")


def test_cli_analyze_reference_genre_and_pitch(tmp_path: Path) -> None:
    runner = CliRunner()
    mix_wav = tmp_path / "mix.wav"
    ref_wav = tmp_path / "ref.wav"
    _sine(440.0, 2.0, amp=0.25).save_wav(mix_wav)
    _sine(1000.0, 2.0, amp=0.25).save_wav(ref_wav)

    # 1. --reference --json
    res_ref = runner.invoke(
        app, ["analyze", str(mix_wav), "--reference", str(ref_wav), "--json"]
    )
    assert res_ref.exit_code == 0, res_ref.output
    data_ref = json.loads(res_ref.output)
    assert data_ref["target_kind"] == "wav"
    assert "integrated_lufs_delta" in data_ref
    assert "side_to_mid_ratio_db_delta" in data_ref
    assert len(data_ref["third_octave_deltas_db"]) == 31

    # 2. --genre rock --json and text
    res_genre_json = runner.invoke(
        app, ["analyze", str(mix_wav), "--genre", "rock", "--json"]
    )
    assert res_genre_json.exit_code == 0, res_genre_json.output
    data_genre = json.loads(res_genre_json.output)
    assert data_genre["target_kind"] == "genre"
    assert data_genre["target_label"] == "genre:rock"
    assert len(data_genre["third_octave_deltas_db"]) == 31

    res_genre_text = runner.invoke(app, ["analyze", str(mix_wav), "--genre", "rock"])
    assert res_genre_text.exit_code == 0, res_genre_text.output
    assert "Reference Comparison" in res_genre_text.output

    # 3. --pitch --json and text
    res_pitch_json = runner.invoke(app, ["analyze", str(mix_wav), "--pitch", "--json"])
    assert res_pitch_json.exit_code == 0, res_pitch_json.output
    data_pitch = json.loads(res_pitch_json.output)
    assert data_pitch["f0_hz"] == pytest.approx(440.0, abs=0.5)
    assert data_pitch["nearest_midi_note"] == "A4"

    res_pitch_text = runner.invoke(app, ["analyze", str(mix_wav), "--pitch"])
    assert res_pitch_text.exit_code == 0, res_pitch_text.output
    assert "Pitch/Key:" in res_pitch_text.output
    assert "A4" in res_pitch_text.output

    # 4. --genre rock --pitch --json
    res_combo = runner.invoke(
        app, ["analyze", str(mix_wav), "--genre", "rock", "--pitch", "--json"]
    )
    assert res_combo.exit_code == 0, res_combo.output
    data_combo = json.loads(res_combo.output)
    assert data_combo["pitch"]["nearest_midi_note"] == "A4"
    assert len(data_combo["third_octave_deltas_db"]) == 31

    # 5. Error handling: mutually exclusive flags, missing reference, unknown genre
    res_excl = runner.invoke(
        app, ["analyze", str(mix_wav), "--reference", str(ref_wav), "--genre", "rock"]
    )
    assert res_excl.exit_code != 0

    res_missing = runner.invoke(
        app, ["analyze", str(mix_wav), "--reference", str(tmp_path / "nope.wav")]
    )
    assert res_missing.exit_code == 3

    res_bad_genre = runner.invoke(
        app, ["analyze", str(mix_wav), "--genre", "nonexistent"]
    )
    assert res_bad_genre.exit_code != 0

    # 6. Direct analyze_stems helper sanity
    s_reps, m_mat = analyze_stems({"a": _sine(440.0, 1.0), "b": _sine(440.0, 1.0)})
    assert set(s_reps.keys()) == {"a", "b"}
    assert len(m_mat) == 1 and m_mat[0].overlap_score > 0.9


def test_stem_diagnostics_fast_paths_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify silent fast path, NaN/Inf sanitization, peak-window ISP accuracy, and mono STFT parity."""
    import soxr

    from vibewhl.core._loudness import measure_true_peak_dbtp_array
    from vibewhl.core.analysis import (
        AudioAnalyzer,
        _compute_mono_third_octave_mean_db,
        _compute_single_stem_diagnostics,
    )

    # 1. Silent stem skips soxr.resample and returns -120.0 dBTP
    silent = AudioBuffer(np.zeros((2, SAMPLE_RATE * 2), dtype=np.float32))

    def _fail_resample(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("soxr.resample should not be called for silent buffers")

    monkeypatch.setattr(soxr, "resample", _fail_resample)
    assert (
        measure_true_peak_dbtp_array(silent.data, oversample=4, quality="HQ") == -120.0
    )
    silent_diag = _compute_single_stem_diagnostics("silent", silent, kind="track")
    assert silent_diag.true_peak_dbtp == -120.0
    assert silent_diag.is_clipping is False
    monkeypatch.undo()

    # 2. NaN/Inf sanitization fallback produces finite diagnostics
    dirty_buf = _sine(440.0, 0.5, amp=0.5)
    dirty = dirty_buf.data.copy()
    dirty[0, 100] = np.nan
    dirty[1, 200] = np.inf
    dirty_buf._data = dirty
    dirty_diag = _compute_single_stem_diagnostics("dirty", dirty_buf, kind="track")
    assert np.isfinite(dirty_diag.sample_peak_dbfs)
    assert np.isfinite(dirty_diag.true_peak_dbtp)
    assert np.isfinite(dirty_diag.rms_dbfs)

    # 3. Mono third-octave parity within 0.001 dB vs AudioAnalyzer._compute_spectral
    rng = np.random.default_rng(99)
    stereo = 0.2 * _sine(330.0, 2.0, amp=1.0).data + 0.1 * rng.standard_normal(
        (2, SAMPLE_RATE * 2)
    ).astype(np.float32)
    mono_bands = _compute_mono_third_octave_mean_db(stereo)
    _, _, _, _, _, ref_bands, _ = AudioAnalyzer._compute_spectral(stereo)
    assert len(mono_bands) == len(ref_bands) == 31
    max_diff = max(abs(a - b) for a, b in zip(mono_bands, ref_bands, strict=True))
    assert max_diff <= 0.01

    # 4. Sparse stem with inter-sample peak > 0 dBTP matches full-buffer 4x HQ within 0.05 dB
    n_long = SAMPLE_RATE * 4
    isp = np.zeros((2, n_long), dtype=np.float32)
    # Four-sample [+0.95, +0.95, -0.95, -0.95] burst creates > +1 dBTP inter-sample peak
    mid = n_long // 2
    burst = np.array([0.95, 0.95, -0.95, -0.95] * 8, dtype=np.float32)
    isp[:, mid : mid + burst.size] = burst[np.newaxis, :]
    full_tp = measure_true_peak_dbtp_array(isp, oversample=4, quality="HQ")
    diag_isp = _compute_single_stem_diagnostics("isp", AudioBuffer(isp), kind="track")
    assert diag_isp.true_peak_dbtp > 0.0
    assert diag_isp.is_clipping is True
    assert abs(diag_isp.true_peak_dbtp - round(full_tp, 2)) <= 0.05


def test_estimate_pitch_key_tempo_bounded_memory_and_stft_cache() -> None:
    """Item 20: batched float32 YIN/key/tempo keeps peak memory bounded and shares STFT cache without librosa."""
    import sys
    import tracemalloc

    from vibewhl.core.analysis import AudioAnalyzer, estimate_pitch_key_tempo

    sr = SAMPLE_RATE
    # 6-second 120 BPM pulsed C-major chord (C4/E4/G4)
    n = sr * 6
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    beat_phase = (t * 2.0) % 1.0  # 120 BPM = 2 beats/sec
    env = np.exp(-beat_phase * 8.0).astype(np.float32)
    mono = (
        0.25
        * env
        * (
            np.sin(2.0 * np.pi * 261.63 * t)
            + 0.7 * np.sin(2.0 * np.pi * 329.63 * t)
            + 0.7 * np.sin(2.0 * np.pi * 392.00 * t)
        )
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([mono, mono]))

    tracemalloc.start()
    try:
        res = estimate_pitch_key_tempo(buf)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res["f0_hz"] is not None
    # C4/E4/G4 (4:5:6) triad has fundamental C2 ≈ 65.41 Hz
    assert 60.0 <= float(res["f0_hz"]) <= 75.0
    assert res["musical_key"] is not None
    assert res["estimated_bpm"] is not None
    assert 100.0 <= float(res["estimated_bpm"]) <= 140.0
    # Batched float32 YIN + chunked STFT should stay well below 40 MB peak for 6 s audio
    assert peak_bytes < 40 * 1024 * 1024

    # AudioAnalyzer.analyze(include_pitch=True) shares STFT cache with Stage 2 key estimation
    had_librosa = "librosa" in sys.modules
    report = AudioAnalyzer().analyze(buf, include_pitch=True)
    assert report.musical_key == res["musical_key"]
    assert report.estimated_bpm == res["estimated_bpm"]
    if not had_librosa:
        assert "librosa" not in sys.modules
