from pathlib import Path

from vibewhl.assets import DEFAULT_SOUNDFONT, SOUNDFONT_REGISTRY, ensure_soundfont
from vibewhl.instruments._vendor import meltysynth


def test_assets_caches_default_soundfont_and_meltysynth_imports() -> None:
    assert DEFAULT_SOUNDFONT in SOUNDFONT_REGISTRY
    assert hasattr(meltysynth, "Synthesizer")

    sf2_path: Path = ensure_soundfont(DEFAULT_SOUNDFONT)
    assert sf2_path.exists()
    assert sf2_path.stat().st_size >= SOUNDFONT_REGISTRY[DEFAULT_SOUNDFONT].min_bytes


def test_soundfont_renders_drums_and_piano_to_canonical_buffer() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import SoundFont

    tl = Timeline(bpm=120.0, beats_per_bar=4)
    sf = SoundFont.default()

    drum_notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115, channel=9),
        NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25, velocity=90, channel=9),
        NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110, channel=9),
        NoteEvent(pitch=42, start_beat=1.5, duration_beats=0.25, velocity=90, channel=9),
    ]
    drums = sf.render(drum_notes, timeline=tl, duration_beats=2.0)
    assert drums.shape == (2, SAMPLE_RATE)
    assert drums.data.dtype == np.float32
    assert float(np.max(np.abs(drums.data))) > 0.05

    piano_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
    ]
    piano = sf.render(piano_notes, timeline=tl, duration_beats=2.0, programs={0: 0})
    assert piano.shape == (2, SAMPLE_RATE)
    assert float(np.max(np.abs(piano.data))) > 0.05


def test_faust_synths_render_all_five_patches() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth

    expected = {"supersaw", "reese_bass", "fm_bell", "pluck", "acid_303"}
    assert expected.issubset(set(SYNTH_PRESETS))

    tl = Timeline(bpm=120.0, beats_per_bar=4)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.8, velocity=105),
        NoteEvent(pitch=55, start_beat=0.5, duration_beats=0.8, velocity=100),
    ]

    for preset in sorted(expected):
        synth = Synth(preset)
        buf = synth.render(notes, timeline=tl, duration_beats=2.0)
        assert buf.shape == (2, SAMPLE_RATE), f"{preset}: bad shape {buf.shape}"
        assert buf.data.dtype == np.float32
        peak = float(np.max(np.abs(buf.data)))
        assert peak > 0.01, f"{preset}: silent output (peak={peak})"


def test_faust_sfx_render_all_eight_generators() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS

    expected = {
        "riser",
        "downlifter",
        "sub_drop",
        "impact",
        "laser",
        "wind",
        "vinyl_crackle",
        "shimmer",
    }
    assert expected.issubset(set(SFX_PRESETS))

    for kind in sorted(expected):
        buf = SFX.render(kind, duration_seconds=1.5)
        assert buf.shape == (2, int(1.5 * SAMPLE_RATE)), f"{kind}: bad shape {buf.shape}"
        assert buf.data.dtype == np.float32
        peak = float(np.max(np.abs(buf.data)))
        assert peak > 0.005, f"{kind}: silent output (peak={peak})"

    # Envelope direction sanity: riser swells up, downlifter decays down
    riser = SFX.render("riser", duration_seconds=2.0)
    q = riser.num_samples // 4
    rms_start = float(np.sqrt(np.mean(riser.data[:, :q] ** 2)))
    rms_end = float(np.sqrt(np.mean(riser.data[:, -q:] ** 2)))
    assert rms_end > rms_start * 2.0

    down = SFX.render("downlifter", duration_seconds=2.0)
    rms_d_start = float(np.sqrt(np.mean(down.data[:, :q] ** 2)))
    rms_d_end = float(np.sqrt(np.mean(down.data[:, -q:] ** 2)))
    assert rms_d_start > rms_d_end * 2.0


def test_eight_bar_arrangement_mixes_sf2_drums_faust_synths_and_riser(tmp_path: Path) -> None:
    import numpy as np
    import pyloudnorm as pyln

    from vibewhl import (
        SAMPLE_RATE,
        SFX,
        AudioBuffer,
        FXChain,
        NoteEvent,
        Session,
        SoundFont,
        Synth,
        measure_true_peak_dbtp,
    )

    session = Session(bpm=128.0, bars=8, title="Milestone 2 8-Bar Demo")
    tl = session.timeline

    # 1. SF2 2-bar drum pattern tiled 4x across 8 bars
    sf = SoundFont.default()
    drum_2bar_notes: list[NoteEvent] = []
    for beat in range(8):
        drum_2bar_notes.append(NoteEvent(pitch=36, start_beat=float(beat), duration_beats=0.4, velocity=118, channel=9))
        drum_2bar_notes.append(NoteEvent(pitch=42, start_beat=beat + 0.5, duration_beats=0.2, velocity=85, channel=9))
        if beat % 2 == 1:
            drum_2bar_notes.append(NoteEvent(pitch=38, start_beat=float(beat), duration_beats=0.4, velocity=112, channel=9))
    drum_2bar = sf.render(drum_2bar_notes, timeline=tl, duration_beats=8.0)
    drums_8bar = AudioBuffer(np.tile(drum_2bar.data, (1, 4))).pad_or_trim(session.total_samples)

    # 2. Faust reese_bass across 8 bars (Am - F - C - G, 2 bars each)
    bass_notes = [
        NoteEvent(pitch=33, start_beat=0.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=29, start_beat=8.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=36, start_beat=16.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=31, start_beat=24.0, duration_beats=7.8, velocity=110),
    ]
    bass_buf = Synth("reese_bass").render(bass_notes, timeline=tl, duration_beats=32.0)

    # 3. Faust supersaw lead chords on bars 4..8 (drop section)
    lead_notes = [
        NoteEvent(pitch=57, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=60, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=64, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=62, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=65, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=69, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=60, start_beat=24.0, duration_beats=7.5, velocity=100),
        NoteEvent(pitch=64, start_beat=24.0, duration_beats=7.5, velocity=100),
        NoteEvent(pitch=67, start_beat=24.0, duration_beats=7.5, velocity=100),
    ]
    lead_buf = Synth("supersaw").render(lead_notes, timeline=tl, duration_beats=32.0)

    # 4. 4-bar procedural riser leading into the bar-4 drop
    riser_buf = SFX.render("riser", duration_seconds=tl.bars_to_seconds(4.0))

    session.add_track("drums", drums_8bar, gain_db=0.0)
    session.add_track("bass", bass_buf, gain_db=-2.0, fx=FXChain().highpass(32.0))
    session.add_track(
        "lead",
        lead_buf,
        gain_db=-4.0,
        fx=FXChain().highpass(180.0).reverb(room_size=0.5, wet_level=0.22, dry_level=0.85),
    )
    session.add_track("riser", riser_buf, gain_db=-6.0, offset_beats=0.0)
    session.add_sidechain(target="bass", trigger="drums", threshold_db=-22.0, ratio=7.0)

    bundle = session.render(
        out_dir=tmp_path / "eight_bar_demo",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
    )

    assert bundle.mix_path.exists()
    for stem_name in ("drums", "bass", "lead", "riser"):
        assert (bundle.stems_dir / f"{stem_name}.wav").exists()

    lufs = float(pyln.Meter(SAMPLE_RATE).integrated_loudness(bundle.mix.to_frames_channels().astype(np.float64)))
    tp = measure_true_peak_dbtp(bundle.mix)
    assert abs(lufs - (-10.5)) <= 0.2
    assert tp <= -1.0


def test_wavetable_modulated_filter_audio_parity_and_coeff_reuse(monkeypatch: object) -> None:
    import numpy as np
    from scipy import signal

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.instruments import wavetable as wt_mod
    from vibewhl.instruments.wavetable import _apply_resonant_lowpass, _rbj_lowpass_sos

    rng = np.random.default_rng(42)
    n = SAMPLE_RATE  # 1 second stereo harmonic-rich signal
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    saw_l = sum((1.0 / k) * np.sin(2.0 * np.pi * 110.0 * k * t) for k in range(1, 25))
    saw_r = sum((1.0 / k) * np.sin(2.0 * np.pi * 110.5 * k * t + 0.3) for k in range(1, 25))
    stereo = np.stack([saw_l, saw_r], axis=0).astype(np.float32) * 0.25
    stereo += rng.normal(0.0, 0.01, size=stereo.shape).astype(np.float32)

    # Fast 150ms sweep from 6000 Hz down to 350 Hz followed by flat sustain
    sweep_n = int(0.15 * SAMPLE_RATE)
    cutoff_curve = np.concatenate(
        [
            np.geomspace(6000.0, 350.0, sweep_n),
            np.full(n - sweep_n, 350.0),
        ]
    )
    q = 3.0

    # Reference 128-sample per-channel 1D sosfilt implementation
    ref = np.zeros_like(stereo)
    zi_ref = np.zeros((1, 2, 2), dtype=np.float64)
    for pos in range(0, n, 128):
        end = min(n, pos + 128)
        fc = float(cutoff_curve[min(pos + (end - pos) // 2, cutoff_curve.size - 1)])
        sos = _rbj_lowpass_sos(fc, q)
        y_l, zi_ref[:, 0, :] = signal.sosfilt(sos, stereo[0, pos:end].astype(np.float64), zi=zi_ref[:, 0, :])
        y_r, zi_ref[:, 1, :] = signal.sosfilt(sos, stereo[1, pos:end].astype(np.float64), zi=zi_ref[:, 1, :])
        ref[0, pos:end] = y_l.astype(np.float32)
        ref[1, pos:end] = y_r.astype(np.float32)

    # Count coefficient designs to confirm sustain blocks reuse SOS
    design_calls = 0
    orig_design = wt_mod._rbj_lowpass_sos

    def _counting_design(fc: float, res_q: float) -> np.ndarray:
        nonlocal design_calls
        design_calls += 1
        return orig_design(fc, res_q)

    monkeypatch.setattr(wt_mod, "_rbj_lowpass_sos", _counting_design)  # type: ignore[attr-defined]
    actual = _apply_resonant_lowpass(stereo, cutoff_curve, q)

    assert actual.shape == stereo.shape
    assert actual.dtype == np.float32
    assert np.all(np.isfinite(actual))
    # Total 512-sample blocks = ceil(48000 / 512) = 94; sustain is flat so far fewer designs run
    assert design_calls < 30

    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

    def _centroid(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64)))
        freqs = np.fft.rfftfreq(x.size, 1.0 / SAMPLE_RATE)
        return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))

    for ch in (0, 1):
        rms_ratio = _rms(actual[ch]) / _rms(ref[ch])
        assert 0.95 <= rms_ratio <= 1.05
        cent_ratio = _centroid(actual[ch]) / _centroid(ref[ch])
        assert 0.95 <= cent_ratio <= 1.05





