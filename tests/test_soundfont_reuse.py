from __future__ import annotations

import gc
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from vibewhl.assets import DEFAULT_SOUNDFONT, ensure_soundfont
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments import soundfont as sf_mod
from vibewhl.instruments.soundfont import SoundFont

pytestmark = pytest.mark.skipif(
    not sf_mod._HAS_FLUIDSYNTH,
    reason="libfluidsynth / pyfluidsynth not available",
)


def _fresh_render(
    sf2_path: Any,
    notes: list[NoteEvent],
    *,
    timeline: Timeline,
    duration_seconds: float,
    programs: dict[int, int] | None = None,
    banks: dict[int, int] | None = None,
    gain: float = 0.65,
    cc_events: list[CCEvent] | None = None,
    pitch_bends: list[PitchBendEvent] | None = None,
) -> np.ndarray:
    with SoundFont(sf2_path, backend="fluidsynth") as fresh:
        buf = fresh.render(
            notes,
            timeline=timeline,
            duration_seconds=duration_seconds,
            programs=programs,
            banks=banks,
            gain=gain,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
        )
        return buf.data.copy()


def test_soundfont_reuse_matches_fresh_instances_with_zero_state_bleed() -> None:
    sf2_path = ensure_soundfont(DEFAULT_SOUNDFONT)
    tl = Timeline(bpm=120.0)

    # Dirty render: long-release strings, sustain pedal held, low expression,
    # modwheel, pan, volume, pitch bend, unreleased active notes, and
    # non-64-sample-aligned duration (12000 samples % 64 == 32).
    dirty_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=4.0, velocity=120, channel=0),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=4.0, velocity=115, channel=0),
    ]
    dirty_cc = [
        CCEvent(controller=64, value=127, beat=0.0, channel=0),
        CCEvent(controller=11, value=15, beat=0.0, channel=0),
        CCEvent(controller=1, value=100, beat=0.0, channel=0),
        CCEvent(controller=10, value=0, beat=0.0, channel=0),
        CCEvent(controller=7, value=40, beat=0.0, channel=0),
    ]
    dirty_bends = [PitchBendEvent(semitones=1.5, beat=0.0, channel=0)]

    cases = [
        {
            "notes": [
                NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=100, channel=0),
                NoteEvent(pitch=67, start_beat=0.5, duration_beats=1.0, velocity=95, channel=0),
            ],
            "duration_seconds": 1.0,
            "programs": {0: 0},
            "banks": None,
            "gain": 0.35,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "notes": [
                NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115, channel=9),
                NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.5, velocity=110, channel=9),
            ],
            "duration_seconds": 0.75,
            "programs": {9: 0},
            "banks": {9: 128},
            "gain": 0.85,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "notes": [
                NoteEvent(pitch=45, start_beat=0.0, duration_beats=1.2, velocity=105, channel=0),
            ],
            "duration_seconds": 0.85,  # 40800 samples (40800 % 64 == 32)
            "programs": {0: 33},
            "banks": {0: 0},
            "gain": 0.65,
            "cc_events": [CCEvent(controller=11, value=90, beat=0.25, channel=0)],
            "pitch_bends": [PitchBendEvent(semitones=-1.0, beat=0.5, channel=0)],
        },
    ]

    with SoundFont(sf2_path, backend="fluidsynth") as sf:
        # 1. Prime with dirty state + non-aligned sample length
        sf.render(
            dirty_notes,
            timeline=tl,
            duration_seconds=12000 / 48000.0,
            programs={0: 48},
            gain=0.9,
            cc_events=dirty_cc,
            pitch_bends=dirty_bends,
        )

        # 2. Immediately render silence: must have zero bleed from held strings
        silence = sf.render([], timeline=tl, duration_seconds=0.5, programs={0: 0}, gain=0.8)
        assert float(np.max(np.abs(silence.data))) <= 1e-4

        # 3. Re-dirty state before each varied case and compare against fresh instance
        for case in cases:
            sf.render(
                dirty_notes,
                timeline=tl,
                duration_seconds=12001 / 48000.0,
                programs={0: 48},
                gain=0.95,
                cc_events=dirty_cc,
                pitch_bends=dirty_bends,
            )
            reused = sf.render(
                case["notes"],
                timeline=tl,
                duration_seconds=case["duration_seconds"],
                programs=case["programs"],
                banks=case["banks"],
                gain=case["gain"],
                cc_events=case["cc_events"],
                pitch_bends=case["pitch_bends"],
            )
            fresh = _fresh_render(
                sf2_path,
                case["notes"],
                timeline=tl,
                duration_seconds=case["duration_seconds"],
                programs=case["programs"],
                banks=case["banks"],
                gain=case["gain"],
                cc_events=case["cc_events"],
                pitch_bends=case["pitch_bends"],
            )
            assert reused.data.shape == fresh.shape
            diff = reused.data - fresh
            rms_diff = float(np.sqrt(np.mean(diff**2)))
            max_diff = float(np.max(np.abs(diff)))
            corr = float(np.corrcoef(reused.data.ravel(), fresh.ravel())[0, 1])
            assert rms_diff <= 5e-4, f"RMS state bleed detected: rms_diff={rms_diff}"
            assert max_diff <= 1e-2, f"Peak mismatch detected: max_diff={max_diff}"
            assert corr >= 0.9999, f"Waveform correlation too low: corr={corr}"


def test_soundfont_concurrent_renders_are_thread_safe_and_isolated() -> None:
    sf2_path = ensure_soundfont(DEFAULT_SOUNDFONT)
    tl = Timeline(bpm=120.0)

    specs = [
        (0, 0, 60, 0.50, 0.4),
        (0, 24, 64, 0.75, 0.6),
        (0, 48, 55, 0.60, 0.8),
        (9, 0, 36, 0.85, 0.5),
        (0, 33, 43, 0.55, 0.7),
        (0, 73, 72, 0.70, 0.45),
    ]

    # Precompute single-threaded fresh reference renders
    references: list[np.ndarray] = []
    for ch, prog, pitch, gain, dur in specs:
        notes = [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=0.8, velocity=100, channel=ch)]
        references.append(
            _fresh_render(
                sf2_path,
                notes,
                timeline=tl,
                duration_seconds=dur,
                programs={ch: prog},
                gain=gain,
            )
        )

    with SoundFont(sf2_path, backend="fluidsynth") as sf:
        def _worker(idx: int) -> tuple[int, np.ndarray]:
            spec_idx = idx % len(specs)
            ch, prog, pitch, gain, dur = specs[spec_idx]
            notes = [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=0.8, velocity=100, channel=ch)]
            buf = sf.render(
                notes,
                timeline=tl,
                duration_seconds=dur,
                programs={ch: prog},
                gain=gain,
            )
            return spec_idx, buf.data

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(18)))

    for spec_idx, rendered in results:
        ref = references[spec_idx]
        assert rendered.shape == ref.shape
        diff = rendered - ref
        rms_diff = float(np.sqrt(np.mean(diff**2)))
        max_diff = float(np.max(np.abs(diff)))
        corr = float(np.corrcoef(rendered.ravel(), ref.ravel())[0, 1])
        assert rms_diff <= 5e-4, f"Concurrent RMS mismatch on spec {spec_idx}: rms_diff={rms_diff}"
        assert max_diff <= 1e-2, f"Concurrent peak mismatch on spec {spec_idx}: max_diff={max_diff}"
        assert corr >= 0.9999, f"Concurrent correlation too low on spec {spec_idx}: corr={corr}"


def test_soundfont_close_and_context_manager_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    sf2_path = ensure_soundfont(DEFAULT_SOUNDFONT)
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100, channel=0)]

    delete_calls = 0
    real_delete = sf_mod._delete_fluidsynth

    def _counting_delete(synth: Any) -> None:
        nonlocal delete_calls
        delete_calls += 1
        real_delete(synth)

    monkeypatch.setattr(sf_mod, "_delete_fluidsynth", _counting_delete)

    # 1. Context manager exit calls delete exactly once; repeated close() is safe no-op
    with SoundFont(sf2_path, backend="fluidsynth") as sf:
        buf = sf.render(notes, timeline=tl, duration_seconds=0.25)
        assert buf.num_samples == 12000
        assert delete_calls == 0

    assert delete_calls == 1
    sf.close()
    sf.close()
    assert delete_calls == 1

    # Subsequent render after close() lazily re-initializes a fresh native synth
    buf_reinit = sf.render(notes, timeline=tl, duration_seconds=0.25)
    assert buf_reinit.num_samples == 12000
    assert sf._fs_synth is not None
    sf.close()
    assert delete_calls == 2

    # 2. Context manager cleans up even when an exception occurs inside the block
    with (
        pytest.raises(ValueError, match="boom"),
        SoundFont(sf2_path, backend="fluidsynth") as sf_err,
    ):
        sf_err.render(notes, timeline=tl, duration_seconds=0.1)
        raise ValueError("boom")
    assert delete_calls == 3

    # 3. Closing an unused SoundFont (lazy synth never created) is a safe no-op
    sf_unused = SoundFont(sf2_path, backend="fluidsynth")
    sf_unused.close()
    sf_unused.close()
    assert delete_calls == 3

    # 4. Closing a meltysynth backend instance works cleanly and allows subsequent renders
    sf_melty = SoundFont(sf2_path, backend="meltysynth")
    sf_melty.close()
    buf_melty = sf_melty.render(notes, timeline=tl, duration_seconds=0.1)
    assert buf_melty.num_samples == 4800


def test_soundfont_weakref_finalizer_cleans_up_on_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    sf2_path = ensure_soundfont(DEFAULT_SOUNDFONT)
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100, channel=0)]

    delete_calls = 0
    real_delete = sf_mod._delete_fluidsynth

    def _counting_delete(synth: Any) -> None:
        nonlocal delete_calls
        delete_calls += 1
        real_delete(synth)

    monkeypatch.setattr(sf_mod, "_delete_fluidsynth", _counting_delete)

    # Case A: No explicit close() -> weakref.finalize deletes on GC
    sf = SoundFont(sf2_path, backend="fluidsynth")
    sf.render(notes, timeline=tl, duration_seconds=0.1)
    assert delete_calls == 0
    del sf
    gc.collect()
    assert delete_calls == 1

    # Case B: Explicit close() followed by GC -> delete still called only once total
    sf2 = SoundFont(sf2_path, backend="fluidsynth")
    sf2.render(notes, timeline=tl, duration_seconds=0.1)
    sf2.close()
    assert delete_calls == 2
    del sf2
    gc.collect()
    assert delete_calls == 2


def test_soundfont_reuses_single_synth_across_ten_renders() -> None:
    sf2_path = ensure_soundfont(DEFAULT_SOUNDFONT)
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100, channel=0),
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=2.0, velocity=95, channel=0),
        NoteEvent(pitch=67, start_beat=2.0, duration_beats=2.0, velocity=95, channel=0),
        NoteEvent(pitch=72, start_beat=3.0, duration_beats=2.0, velocity=100, channel=0),
    ]

    with SoundFont(sf2_path, backend="fluidsynth") as sf:
        t0 = time.perf_counter()
        first_synth = None
        for i in range(10):
            buf = sf.render(notes, timeline=tl, duration_seconds=4.0, programs={0: i % 16})
            assert buf.num_samples == 4 * 48000
            if first_synth is None:
                first_synth = sf._fs_synth
            else:
                assert sf._fs_synth is first_synth
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert first_synth is not None
        assert elapsed_ms < 1000.0, f"10x 4.0s cached renders unexpectedly slow: {elapsed_ms:.1f} ms"
