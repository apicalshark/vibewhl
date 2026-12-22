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


def test_soundfont_fluidsynth_reuses_instance_and_matches_fresh_renders() -> None:
    import numpy as np
    import pytest

    from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    sf2_path = ensure_soundfont(DEFAULT_SOUNDFONT)
    tl = Timeline(bpm=120.0, beats_per_bar=4)

    scenarios: list[dict[str, object]] = [
        {
            "name": "drums_ch9_bank128_non_aligned",
            "notes": [
                NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115, channel=9),
                NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.5, velocity=110, channel=9),
            ],
            "duration_seconds": 0.401,  # non-multiple of 64 samples
            "programs": {9: 0},
            "banks": {9: 128},
            "gain": 0.85,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "name": "piano_with_sustain_and_pitch_bend_no_release",
            "notes": [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110, channel=0),
                NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=105, channel=0),
            ],
            "duration_seconds": 0.503,  # non-multiple of 64 samples, notes/pedal held past end
            "programs": {0: 0},
            "banks": {0: 0},
            "gain": 0.35,
            "cc_events": [CCEvent(beat=0.0, controller=64, value=127, channel=0)],
            "pitch_bends": [PitchBendEvent(beat=0.0, semitones=2.0, channel=0)],
        },
        {
            "name": "strings_clean_after_sustain_and_bend",
            "notes": [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=95, channel=0),
            ],
            "duration_seconds": 0.4,
            "programs": {0: 48},
            "banks": {0: 0},
            "gain": 0.75,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "name": "bass_ch1_different_gain",
            "notes": [
                NoteEvent(pitch=40, start_beat=0.05, duration_beats=0.5, velocity=100, channel=1),
            ],
            "duration_seconds": 0.417,
            "programs": {1: 33},
            "banks": {1: 0},
            "gain": 0.50,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "name": "silent_render_has_zero_voice_bleed",
            "notes": [],
            "duration_seconds": 0.2,
            "programs": {0: 0},
            "banks": {0: 0},
            "gain": 0.85,
            "cc_events": None,
            "pitch_bends": None,
        },
    ]

    with SoundFont(sf2_path, backend="fluidsynth") as shared_sf:
        for sc in scenarios:
            reused = shared_sf.render(
                sc["notes"],  # type: ignore[arg-type]
                timeline=tl,
                duration_seconds=sc["duration_seconds"],  # type: ignore[arg-type]
                programs=sc["programs"],  # type: ignore[arg-type]
                banks=sc["banks"],  # type: ignore[arg-type]
                gain=sc["gain"],  # type: ignore[arg-type]
                cc_events=sc["cc_events"],  # type: ignore[arg-type]
                pitch_bends=sc["pitch_bends"],  # type: ignore[arg-type]
            )
            with SoundFont(sf2_path, backend="fluidsynth") as fresh_sf:
                fresh = fresh_sf.render(
                    sc["notes"],  # type: ignore[arg-type]
                    timeline=tl,
                    duration_seconds=sc["duration_seconds"],  # type: ignore[arg-type]
                    programs=sc["programs"],  # type: ignore[arg-type]
                    banks=sc["banks"],  # type: ignore[arg-type]
                    gain=sc["gain"],  # type: ignore[arg-type]
                    cc_events=sc["cc_events"],  # type: ignore[arg-type]
                    pitch_bends=sc["pitch_bends"],  # type: ignore[arg-type]
                )

            assert reused.shape == fresh.shape, sc["name"]
            diff = np.abs(reused.data - fresh.data)
            rms_diff = float(np.sqrt(np.mean(diff**2)))
            max_diff = float(np.max(diff))
            assert rms_diff < 5e-4, f"{sc['name']}: rms_diff={rms_diff}"
            assert max_diff < 5e-3, f"{sc['name']}: max_diff={max_diff}"


def test_soundfont_fluidsynth_calls_sfload_once_across_five_renders(monkeypatch) -> None:
    import pytest

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont, _fs

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    sfload_calls = 0
    orig_sfload = _fs.Synth.sfload

    def counting_sfload(self, *args, **kwargs):
        nonlocal sfload_calls
        sfload_calls += 1
        return orig_sfload(self, *args, **kwargs)

    monkeypatch.setattr(_fs.Synth, "sfload", counting_sfload)

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    with SoundFont.default() as sf:
        for prog in range(5):
            buf = sf.render(notes, timeline=tl, duration_beats=1.0, programs={0: prog})
            assert buf.num_samples > 0

    assert sfload_calls == 1


def test_soundfont_close_context_manager_and_lazy_reinit(monkeypatch) -> None:
    import gc

    import numpy as np
    import pytest

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont, _fs

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    delete_calls = 0
    sfload_calls = 0
    orig_delete = _fs.Synth.delete
    orig_sfload = _fs.Synth.sfload

    def counting_delete(self, *args, **kwargs):
        nonlocal delete_calls
        delete_calls += 1
        return orig_delete(self, *args, **kwargs)

    def counting_sfload(self, *args, **kwargs):
        nonlocal sfload_calls
        sfload_calls += 1
        return orig_sfload(self, *args, **kwargs)

    monkeypatch.setattr(_fs.Synth, "delete", counting_delete)
    monkeypatch.setattr(_fs.Synth, "sfload", counting_sfload)

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    sf = SoundFont.default()
    # Lazy: no synth created until first render
    assert sf._fs_synth is None
    assert sfload_calls == 0

    buf1 = sf.render(notes, timeline=tl, duration_beats=1.0)
    assert sf._fs_synth is not None
    assert sfload_calls == 1
    assert delete_calls == 0

    # Explicit close deletes native synth and is idempotent
    sf.close()
    assert sf._fs_synth is None
    assert delete_calls == 1
    sf.close()
    assert delete_calls == 1

    # Subsequent render lazily re-initializes cleanly
    buf2 = sf.render(notes, timeline=tl, duration_beats=1.0)
    assert sf._fs_synth is not None
    assert sfload_calls == 2
    assert float(np.max(np.abs(buf2.data))) > 0.01
    assert float(np.max(np.abs(buf2.data - buf1.data))) < 1e-4

    # Dropping references triggers weakref.finalize cleanup on GC
    del sf
    gc.collect()
    assert delete_calls == 2


def test_soundfont_recovers_after_render_exception_and_is_thread_safe(monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import pytest

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont, _fs

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    # 1. Exception during render tears down cached synth so next render succeeds cleanly
    with SoundFont.default() as sf:
        sf.render(notes, timeline=tl, duration_beats=0.5)
        first_synth = sf._fs_synth
        assert first_synth is not None

        orig_noteon = _fs.Synth.noteon

        def failing_noteon(self, *args, **kwargs):
            raise RuntimeError("injected synth failure")

        monkeypatch.setattr(_fs.Synth, "noteon", failing_noteon)
        with pytest.raises(RuntimeError, match="injected synth failure"):
            sf.render(notes, timeline=tl, duration_beats=0.5)
        assert sf._fs_synth is None

        monkeypatch.setattr(_fs.Synth, "noteon", orig_noteon)
        recovered = sf.render(notes, timeline=tl, duration_beats=0.5)
        assert sf._fs_synth is not None
        assert sf._fs_synth is not first_synth
        assert float(np.max(np.abs(recovered.data))) > 0.01

    # 2. Concurrent renders on one shared SoundFont serialize safely via per-instance lock
    sfload_calls = 0
    orig_sfload = _fs.Synth.sfload

    def counting_sfload(self, *args, **kwargs):
        nonlocal sfload_calls
        sfload_calls += 1
        return orig_sfload(self, *args, **kwargs)

    monkeypatch.setattr(_fs.Synth, "sfload", counting_sfload)

    with SoundFont.default() as shared_sf:
        def _worker(prog: int) -> float:
            buf = shared_sf.render(notes, timeline=tl, duration_beats=0.5, programs={0: prog})
            return float(np.max(np.abs(buf.data)))

        with ThreadPoolExecutor(max_workers=4) as pool:
            peaks = list(pool.map(_worker, range(8)))

    assert all(p > 0.01 for p in peaks)
    assert sfload_calls == 1





