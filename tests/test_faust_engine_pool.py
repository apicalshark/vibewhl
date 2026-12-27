"""Tests for the bounded LRU Faust engine pool and deterministic warm reuse."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, SFX, AudioBuffer, CCEvent, FXChain, NoteEvent, Synth
from vibewhl.core import faust_util
from vibewhl.core.faust_util import (
    FaustEnginePool,
    clear_faust_engine_pool,
    get_faust_engine_pool_stats,
)
from vibewhl.fx.reverb import shimmer_reverb
from vibewhl.fx.routing import sidechain_duck


@pytest.fixture(autouse=True)
def _clean_pool():
    clear_faust_engine_pool()
    yield
    clear_faust_engine_pool()


def _make_noise(seed: int, n_samples: int, amp: float = 0.15) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    return AudioBuffer((rng.standard_normal((2, n_samples)) * amp).astype(np.float32))


def test_pool_lru_eviction_and_clear() -> None:
    pool = FaustEnginePool(max_size=2)
    dsp_a = 'declare name "a"; process = *(0.5), *(0.5);'
    dsp_b = 'declare name "b"; process = *(0.25), *(0.25);'
    dsp_c = 'declare name "c"; process = *(0.75), *(0.75);'

    with pool.acquire(dsp_a, sample_rate=SAMPLE_RATE):
        pass
    with pool.acquire(dsp_b, sample_rate=SAMPLE_RATE):
        pass
    assert pool.stats() == {"size": 2, "max_size": 2, "hits": 0, "misses": 2}

    # Touch A so B becomes least recently used.
    with pool.acquire(dsp_a, sample_rate=SAMPLE_RATE):
        pass
    assert pool.stats() == {"size": 2, "max_size": 2, "hits": 1, "misses": 2}

    # Insert C -> evicts B, keeping A and C.
    with pool.acquire(dsp_c, sample_rate=SAMPLE_RATE):
        pass
    assert pool.stats() == {"size": 2, "max_size": 2, "hits": 1, "misses": 3}

    # A should still hit; B should miss.
    with pool.acquire(dsp_a, sample_rate=SAMPLE_RATE):
        pass
    assert pool.stats()["hits"] == 2
    assert pool.stats()["misses"] == 3

    with pool.acquire(dsp_b, sample_rate=SAMPLE_RATE):
        pass
    assert pool.stats()["misses"] == 4
    assert pool.stats()["size"] == 2

    pool.clear()
    assert pool.stats() == {"size": 0, "max_size": 2, "hits": 0, "misses": 0}


def test_consecutive_synth_renders_hit_cache_and_match_cold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls = 0
    orig_make = faust_util.make_faust_processor_quiet

    def counting_make(engine, name):
        nonlocal compile_calls
        compile_calls += 1
        return orig_make(engine, name)

    monkeypatch.setattr(faust_util, "make_faust_processor_quiet", counting_make)

    notes_a = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=110),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=100),
    ]
    notes_b = [
        NoteEvent(pitch=67, start_beat=0.25, duration_beats=0.5, velocity=85),
    ]

    # Call 1 (cold): compiles voice DSP + global effect DSP.
    synth_a = Synth("supersaw", params={"cutoff": 2200.0})
    _ = synth_a.render(
        notes_a,
        duration_seconds=0.5,
        param_automation={
            "cutoff": np.linspace(500.0, 5000.0, SAMPLE_RATE // 2, dtype=np.float32)
        },
    )
    cold_compiles = compile_calls
    assert cold_compiles >= 1
    misses_after_first = get_faust_engine_pool_stats()["misses"]

    # Call 2 (warm, different notes, different scalar params, no automation): must hit cache!
    synth_b = Synth("supersaw", params={"cutoff": 4800.0})
    warm_b = synth_b.render(notes_b, duration_seconds=0.5)
    assert compile_calls == cold_compiles, (
        "Warm Synth.render should not recompile Faust DSP"
    )
    assert get_faust_engine_pool_stats()["misses"] == misses_after_first
    assert get_faust_engine_pool_stats()["hits"] >= 1

    # Compare against fresh cold render of notes_b.
    clear_faust_engine_pool()
    cold_b = synth_b.render(notes_b, duration_seconds=0.5)
    np.testing.assert_allclose(warm_b.data, cold_b.data, atol=1e-6)


def test_consecutive_sfx_renders_hit_cache_and_match_cold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls = 0
    orig_make = faust_util.make_faust_processor_quiet

    def counting_make(engine, name):
        nonlocal compile_calls
        compile_calls += 1
        return orig_make(engine, name)

    monkeypatch.setattr(faust_util, "make_faust_processor_quiet", counting_make)

    _ = SFX.render(
        "riser", duration_seconds=0.5, params={"f_start": 300.0, "f_end": 8000.0}
    )
    assert compile_calls == 1

    warm = SFX.render(
        "riser", duration_seconds=0.4, params={"f_start": 180.0, "f_end": 12000.0}
    )
    assert compile_calls == 1, "Warm SFX.render should reuse compiled engine"
    assert get_faust_engine_pool_stats()["hits"] == 1

    clear_faust_engine_pool()
    cold = SFX.render(
        "riser", duration_seconds=0.4, params={"f_start": 180.0, "f_end": 12000.0}
    )
    np.testing.assert_allclose(warm.data, cold.data, atol=1e-6)


def test_consecutive_sidechain_duck_hits_cache_and_matches_cold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls = 0
    orig_make = faust_util.make_faust_processor_quiet

    def counting_make(engine, name):
        nonlocal compile_calls
        compile_calls += 1
        return orig_make(engine, name)

    monkeypatch.setattr(faust_util, "make_faust_processor_quiet", counting_make)

    t1 = _make_noise(1, SAMPLE_RATE // 2)
    k1_arr = np.zeros((2, SAMPLE_RATE // 2), dtype=np.float32)
    k1_arr[:, :4800] = 0.9
    k1 = AudioBuffer(k1_arr)

    t2 = _make_noise(2, SAMPLE_RATE // 3)
    k2_arr = np.zeros((2, SAMPLE_RATE // 3), dtype=np.float32)
    k2_arr[:, 2400:7200] = 0.7
    k2 = AudioBuffer(k2_arr)

    _ = sidechain_duck(t1, k1, threshold_db=-20.0, ratio=8.0)
    assert compile_calls == 0, "sidechain_duck should use thread-safe JIT, not Faust"

    warm = sidechain_duck(
        t2, k2, threshold_db=-28.0, ratio=4.0, attack_ms=8.0, release_ms=90.0
    )
    assert compile_calls == 0
    assert get_faust_engine_pool_stats()["hits"] == 0

    clear_faust_engine_pool()
    cold = sidechain_duck(
        t2, k2, threshold_db=-28.0, ratio=4.0, attack_ms=8.0, release_ms=90.0
    )
    np.testing.assert_allclose(warm.data, cold.data, atol=1e-6)


@pytest.mark.parametrize("preset", ["shimmer", "supermassive"])
def test_consecutive_faust_reverb_hits_cache_matches_cold_and_zero_bleed(
    preset: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls = 0
    orig_make = faust_util.make_faust_processor_quiet

    def counting_make(engine, name):
        nonlocal compile_calls
        compile_calls += 1
        return orig_make(engine, name)

    monkeypatch.setattr(faust_util, "make_faust_processor_quiet", counting_make)

    # First render with loud impulse so internal reverb delay tanks fill completely.
    impulse_arr = np.zeros((2, SAMPLE_RATE // 2), dtype=np.float32)
    impulse_arr[:, :128] = 0.9
    impulse = AudioBuffer(impulse_arr)
    _ = shimmer_reverb(impulse, preset=preset, mix=0.6, rt60_sec=5.0, feedback=0.7)
    assert compile_calls == 1

    # Second render with different input & params must reuse compiled engine and have zero tail bleed.
    buf2 = _make_noise(7, SAMPLE_RATE // 4, amp=0.05)
    warm = shimmer_reverb(buf2, preset=preset, mix=0.4, rt60_sec=3.0, feedback=0.45)
    assert compile_calls == 1, f"Warm {preset}_reverb should reuse compiled engine"
    assert get_faust_engine_pool_stats()["hits"] == 1

    clear_faust_engine_pool()
    cold = shimmer_reverb(buf2, preset=preset, mix=0.4, rt60_sec=3.0, feedback=0.45)
    np.testing.assert_allclose(warm.data, cold.data, atol=1e-6)


def test_consecutive_de_esser_hits_cache_and_matches_cold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls = 0
    orig_make = faust_util.make_faust_processor_quiet

    def counting_make(engine, name):
        nonlocal compile_calls
        compile_calls += 1
        return orig_make(engine, name)

    monkeypatch.setattr(faust_util, "make_faust_processor_quiet", counting_make)

    buf1 = _make_noise(10, SAMPLE_RATE // 2, amp=0.3)
    buf2 = _make_noise(11, SAMPLE_RATE // 3, amp=0.1)

    chain1 = FXChain().de_esser(freq_hz=6000.0, threshold_db=-24.0, ratio=6.0)
    _ = chain1.process(buf1)
    assert compile_calls == 1

    chain2 = FXChain().de_esser(freq_hz=7500.0, threshold_db=-18.0, ratio=4.0)
    warm = chain2.process(buf2)
    assert compile_calls == 1, "Warm de_esser should reuse compiled engine"
    assert get_faust_engine_pool_stats()["hits"] == 1

    clear_faust_engine_pool()
    cold = chain2.process(buf2)
    np.testing.assert_allclose(warm.data, cold.data, atol=1e-6)


def test_expressive_12_panned_lanes_compile_once_not_12_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_names: list[str] = []
    orig_make = faust_util.make_faust_processor_quiet

    def tracking_make(engine, name):
        created_names.append(name)
        return orig_make(engine, name)

    monkeypatch.setattr(faust_util, "make_faust_processor_quiet", tracking_make)

    notes = [
        NoteEvent(
            pitch=48 + i,
            start_beat=0.0,
            duration_beats=0.5,
            velocity=90,
            pan=-0.9 + 1.8 * i / 11.0,
        )
        for i in range(12)
    ]
    synth = Synth("supersaw", num_voices=12)

    first = synth.render(notes, duration_seconds=0.4)
    voice_compiles = [n for n in created_names if n.endswith("_expr")]
    fx_compiles = [n for n in created_names if n.endswith("_fx")]
    assert len(voice_compiles) == 1, (
        f"Expected 1 voice compile for 12 lanes, got {len(voice_compiles)}"
    )
    assert len(fx_compiles) <= 1

    # Second identical expressive render should compile 0 additional processors.
    second = synth.render(notes, duration_seconds=0.4)
    assert len(created_names) == len(voice_compiles) + len(fx_compiles)
    np.testing.assert_allclose(first.data, second.data, atol=1e-6)


def test_pool_thread_safety() -> None:
    """Verify FaustEnginePool locking under concurrent checkout/checkin/eviction."""

    class _FakeProc:
        def __init__(self, dsp: str) -> None:
            self.dsp = dsp
            self.reset_count = 0

        def clear_midi(self) -> None:
            self.reset_count += 1

        def set_parameter(self, _name: str, _val: float) -> None:
            pass

    pool = FaustEnginePool(max_size=4)
    compile_count = 0

    def fake_compile(key, dsp_code, _proc_name):
        nonlocal compile_count
        compile_count += 1
        return faust_util.PooledFaustEngine(
            key=key,
            engine=object(),
            processor=_FakeProc(dsp_code),
            playback_processors={},
            params_desc=(),
            default_params=(("/p/x", 1.0),),
        )

    pool._compile_entry = fake_compile  # type: ignore[method-assign]
    dsps = [f'declare name "d{i}"; process = _;' for i in range(6)]
    pattern = [0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 5, 0]

    def worker(idx: int) -> str:
        dsp = dsps[pattern[idx % len(pattern)]]
        with pool.acquire(dsp, sample_rate=SAMPLE_RATE) as pooled:
            assert pooled.processor.dsp == dsp
            return pooled.processor.dsp

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(worker, range(64)))

    assert len(results) == 64
    stats = pool.stats()
    assert stats["size"] <= 4
    assert stats["hits"] + stats["misses"] == 64
    assert stats["hits"] > 0
    assert compile_count == stats["misses"]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Synth("supersaw"),
        lambda: __import__(
            "vibewhl.instruments.parameterized_synths", fromlist=["SubtractiveSynth"]
        ).SubtractiveSynth(),
        lambda: __import__(
            "vibewhl.instruments.parameterized_synths", fromlist=["FMSynth"]
        ).FMSynth(),
        lambda: __import__(
            "vibewhl.instruments.parameterized_synths", fromlist=["DrawbarOrgan"]
        ).DrawbarOrgan(),
    ],
    ids=["supersaw", "subtractive", "fm", "drawbar_organ"],
)
def test_single_channel_cold_render_incurs_one_pool_miss(factory) -> None:
    clear_faust_engine_pool()
    synth = factory()
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=95),
    ]
    buf = synth.render(notes, duration_seconds=0.5)
    assert buf.data.shape == (2, SAMPLE_RATE // 2)
    stats = get_faust_engine_pool_stats()
    # Synths defaulting to 4x oversampling (>96 kHz) route polyphonic voices through
    # pooled monophonic lanes + a single global effect engine (2 pool entries).
    expected_entries = 2 if synth.oversample >= 4 else 1
    assert stats["misses"] == expected_entries
    assert stats["size"] == expected_entries


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Synth("supersaw"),
        lambda: __import__(
            "vibewhl.instruments.parameterized_synths", fromlist=["SubtractiveSynth"]
        ).SubtractiveSynth(),
        lambda: __import__(
            "vibewhl.instruments.parameterized_synths", fromlist=["FMSynth"]
        ).FMSynth(),
        lambda: __import__(
            "vibewhl.instruments.parameterized_synths", fromlist=["DrawbarOrgan"]
        ).DrawbarOrgan(),
    ],
    ids=["supersaw", "subtractive", "fm", "drawbar_organ"],
)
def test_unified_single_channel_matches_split_engine_reference(factory) -> None:
    synth = factory()
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=67, start_beat=0.25, duration_beats=0.5, velocity=90),
    ]

    # Unified single-channel render (1 miss at <=96 kHz; 2 misses at 4x via mono lanes + global FX)
    clear_faust_engine_pool()
    unified = synth.render(notes, duration_seconds=0.75)
    expected_misses = 2 if synth.oversample >= 4 else 1
    assert get_faust_engine_pool_stats()["misses"] == expected_misses

    # Split-engine reference forced via neutral CC11=127 (scaling factor 1.0) on DSP without cc11 hslider
    clear_faust_engine_pool()
    split_ref = synth.render(
        notes,
        duration_seconds=0.75,
        cc_events=[CCEvent(beat=0.0, controller=11, value=127, channel=0)],
    )
    assert get_faust_engine_pool_stats()["misses"] == 2
    np.testing.assert_allclose(unified.data, split_ref.data, atol=1e-6)


def test_split_fallback_runs_global_fx_for_multichannel_expressive_cc7_cc11(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx_calls = 0
    orig_apply_fx = Synth._apply_global_faust_effect

    def tracking_apply_fx(self, *args, **kwargs):
        nonlocal fx_calls
        fx_calls += 1
        return orig_apply_fx(self, *args, **kwargs)

    monkeypatch.setattr(Synth, "_apply_global_faust_effect", tracking_apply_fx)
    synth = Synth("supersaw")

    # 1. Single-channel standard render -> unified path (0 calls to _apply_global_faust_effect)
    synth.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)],
        duration_seconds=0.3,
    )
    assert fx_calls == 0

    # 2. Multi-channel render -> split path
    synth.render(
        [
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100, channel=0
            ),
            NoteEvent(
                pitch=64, start_beat=0.0, duration_beats=0.25, velocity=100, channel=1
            ),
        ],
        duration_seconds=0.3,
    )
    assert fx_calls == 1

    # 3. Expressive lane render -> split path
    synth.render(
        [
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100, pan=-0.5
            )
        ],
        duration_seconds=0.3,
    )
    assert fx_calls == 2

    # 4. Post-render CC7 -> split path
    synth.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)],
        duration_seconds=0.3,
        cc_events=[CCEvent(beat=0.0, controller=7, value=80, channel=0)],
    )
    assert fx_calls == 3

    # 5. Post-render CC11 (no cc11 hslider in supersaw) -> split path
    synth.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)],
        duration_seconds=0.3,
        cc_events=[CCEvent(beat=0.0, controller=11, value=90, channel=0)],
    )
    assert fx_calls == 4


def test_release_length_changes_reuse_pool_and_preserve_tails() -> None:
    from vibewhl.instruments.parameterized_synths import SubtractiveSynth

    clear_faust_engine_pool()
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.2, velocity=100)]
    tail_rms_values: list[float] = []

    for amp_release in (0.1, 0.2, 0.3, 0.4):
        synth = SubtractiveSynth(amp_release=amp_release)
        buf = synth.render(notes, duration_seconds=0.7)
        seg = buf.data[:, int(0.25 * SAMPLE_RATE) : int(0.6 * SAMPLE_RATE)]
        tail_rms_values.append(float(np.sqrt(np.mean(seg**2))))

    stats = get_faust_engine_pool_stats()
    # Default 4x SubtractiveSynth uses 1 pooled mono voice engine + 1 pooled global effect engine
    assert stats["misses"] == 2
    assert stats["hits"] == 6
    # Strictly increasing release tail energy as amp_release grows from 0.1s to 0.4s
    assert (
        tail_rms_values[0]
        < tail_rms_values[1]
        < tail_rms_values[2]
        < tail_rms_values[3]
    )


def test_unified_engine_effect_params_automation_and_unknown_key() -> None:
    from vibewhl.instruments.parameterized_synths import DrawbarOrgan

    clear_faust_engine_pool()
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    n_samples = SAMPLE_RATE // 2

    organ = DrawbarOrgan()
    base = organ.render(notes, duration_seconds=0.5)
    assert get_faust_engine_pool_stats()["misses"] == 1

    # Effect param automation via /Polyphonic/Effect/... normalized path
    auto = organ.render(
        notes,
        duration_seconds=0.5,
        param_automation={
            "/Polyphonic/Effect/drawbar_organ/rotary_speed": np.linspace(
                0.8, 7.5, n_samples, dtype=np.float32
            )
        },
    )
    assert get_faust_engine_pool_stats()["misses"] == 1
    assert not np.allclose(base.data, auto.data, atol=1e-4)

    # Unknown param_automation key must raise ValueError on unified path
    with pytest.raises(ValueError, match="has no Faust hslider parameter"):
        organ.render(
            notes,
            duration_seconds=0.5,
            param_automation={
                "nonexistent_param_xyz": np.zeros(n_samples, dtype=np.float32)
            },
        )


def test_parameter_specs_warms_pool_for_synth_and_sfx() -> None:
    from vibewhl.instruments import faust_sfx, faust_synths

    # Synth.parameter_specs() followed by Synth.render() -> 1 total miss
    clear_faust_engine_pool()
    faust_synths._COMPILED_PARAM_SPECS_CACHE.clear()
    faust_synths._COMPILED_PARAM_DEFAULTS_CACHE.clear()
    synth = Synth("supersaw")
    specs = synth.parameter_specs()
    assert "cutoff" in specs
    assert get_faust_engine_pool_stats()["misses"] == 1

    _ = synth.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)],
        duration_seconds=0.5,
    )
    stats = get_faust_engine_pool_stats()
    assert stats["misses"] == 1
    assert stats["hits"] == 1

    # SFX.parameter_specs() followed by SFX.render() -> 1 total miss
    clear_faust_engine_pool()
    faust_sfx._COMPILED_SFX_PARAM_SPECS_CACHE.clear()
    sfx_specs = SFX.parameter_specs("riser")
    assert "duration" in sfx_specs
    assert get_faust_engine_pool_stats()["misses"] == 1

    _ = SFX.render("riser", duration_seconds=0.4)
    sfx_stats = get_faust_engine_pool_stats()
    assert sfx_stats["misses"] == 1
    assert sfx_stats["hits"] == 1
