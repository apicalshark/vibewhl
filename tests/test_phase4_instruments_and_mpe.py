"""Comprehensive tests for Phase 4 Instrument & MPE solutions: #20, #22, #24, and #27."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.cli_preview import render_preview
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline
from vibewhl.instruments.drum_kit import DrumKit, DrumPad, DrumPadLayer
from vibewhl.instruments.drum_synth import DRUM_SYNTH_MODELS, DrumSynth, ds_patch
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.parameterized_synths import (
    DrawbarOrgan,
    FMOperator,
    FMSynth,
    SubtractiveSynth,
    SynthModRoute,
)
from vibewhl.instruments.physical_synth import PhysicalSynth
from vibewhl.instruments.sampler import MultiZoneSampler, SampleZone
from vibewhl.instruments.spectral_synth import SPECTRAL_PRESETS, SpectralSynth
from vibewhl.instruments.wavetable import WavetableSynth


def _peak(buf: AudioBuffer) -> float:
    return float(np.max(np.abs(buf.data)))


def _make_sine_buf(seconds: float = 0.5, freq_hz: float = 440.0) -> AudioBuffer:
    t = np.arange(round(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    sig = (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]), SAMPLE_RATE)


# ---------------------------------------------------------------------------
# #20: DrumSynth (7 models) & DrumKit velocity modulation + pad automation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", DRUM_SYNTH_MODELS)
def test_drum_synth_all_models_and_preset_roundtrip(model: str) -> None:
    tl = Timeline(bpm=120.0)
    ds = DrumSynth(model=model)
    notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=60),
        NoteEvent(pitch=36, start_beat=0.5, duration_beats=0.25, velocity=120),
    ]
    out = ds.render(notes, timeline=tl, duration_beats=1.5)
    assert np.isfinite(out.data).all()
    assert _peak(out) > 0.01

    rebuilt = DrumSynth.from_preset(ds.to_preset(name=f"ds_{model}"))
    assert rebuilt.inspect()["model"] == model
    out2 = rebuilt.render(notes, timeline=tl, duration_beats=1.5)
    assert np.allclose(out2.data, out.data, atol=1e-4)


def test_drum_kit_velocity_modulation_and_ds_patch() -> None:
    tl = Timeline(bpm=120.0)
    kick_buf = DrumSynth(model="kick").render(
        [NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=110)],
        timeline=tl,
        duration_beats=0.5,
    )
    kit = DrumKit(
        pads={
            36: DrumPad(
                layers=[DrumPadLayer(buffer=kick_buf)],
                filter_cutoff_hz=2000.0,
                vel_to_pitch_st=3.0,
                vel_to_filter_hz=4000.0,
                vel_to_decay=0.4,
            ),
        }
    )
    assert ds_patch("kick", pitch_hz=55.0).model == "kick"
    soft = kit.render(
        [NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=35)],
        timeline=tl,
        duration_beats=1.0,
    )
    hard = kit.render(
        [NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=125)],
        timeline=tl,
        duration_beats=1.0,
    )
    assert _peak(hard) > _peak(soft)
    assert np.isfinite(hard.data).all()


# ---------------------------------------------------------------------------
# #22: MultiZoneSampler & GranularSynth upgrades
# ---------------------------------------------------------------------------


def test_sampler_choke_xfade_release_warp_and_mod_routes() -> None:
    tl = Timeline(bpm=120.0)
    wave_a = _make_sine_buf(0.5, 440.0)
    wave_b = _make_sine_buf(0.5, 660.0)
    smp = MultiZoneSampler(
        [
            SampleZone(
                source=wave_a,
                root_note=60,
                lokey=48,
                hikey=64,
                hi_key_xfade=4,
                choke_group=1,
                warp_mode="complex",
            ),
            SampleZone(
                source=wave_b,
                root_note=67,
                lokey=60,
                hikey=76,
                lo_key_xfade=4,
                choke_group=1,
                trigger_mode="attack",
            ),
            SampleZone(
                source=wave_b,
                root_note=60,
                lokey=48,
                hikey=76,
                trigger_mode="release",
            ),
        ],
        mod_routes=[{"source": "lfo1", "target": "cutoff", "amount": 0.35}],
    )
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.4, velocity=100),
        NoteEvent(pitch=62, start_beat=0.2, duration_beats=0.4, velocity=100),
    ]
    out = smp.render(notes, timeline=tl, duration_beats=1.5)
    assert np.isfinite(out.data).all()
    assert _peak(out) > 0.01
    assert len(smp.mod_routes) == 1


def test_granular_reverse_prob_tempo_sync_and_mod_routes() -> None:
    tl = Timeline(bpm=120.0)
    wave = _make_sine_buf(0.6, 330.0)
    gr = GranularSynth(
        wave,
        reverse_prob=0.5,
        grain_rate_note="1/16",
        grain_size_note="1/32",
        voice_mode="legato",
        glide_ms=40.0,
        mod_routes=[{"source": "pressure", "target": "density", "amount": 0.45}],
    )
    notes = [
        NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=0.5,
            velocity=100,
            expression=NoteExpression(pressure=[(0.0, 0.2), (0.5, 0.9)]),
        ),
        NoteEvent(pitch=65, start_beat=0.35, duration_beats=0.5, velocity=105),
    ]
    out = gr.render(notes, timeline=tl, duration_beats=1.5)
    assert np.isfinite(out.data).all()
    assert _peak(out) > 0.01


# ---------------------------------------------------------------------------
# #24: PhysicalSynth true-stereo width, SpectralSynth evolution & filter, cli_preview
# ---------------------------------------------------------------------------


def test_physical_synth_true_stereo_and_spectral_evolution_and_cli_preview() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=0.6,
            velocity=105,
            expression=NoteExpression(
                pressure=[(0.0, 0.1), (0.6, 0.95)],
                timbre=[(0.0, 0.15), (0.6, 0.9)],
            ),
        )
    ]

    ps_mono = PhysicalSynth(preset="marimba", stereo_width=0.0)
    ps_wide = PhysicalSynth(preset="marimba", stereo_width=1.0)
    out_mono = ps_mono.render(notes, timeline=tl, duration_beats=1.5)
    out_wide = ps_wide.render(notes, timeline=tl, duration_beats=1.5)
    side_mono = float(np.sqrt(np.mean((out_mono.data[0] - out_mono.data[1]) ** 2)))
    side_wide = float(np.sqrt(np.mean((out_wide.data[0] - out_wide.data[1]) ** 2)))
    assert side_wide > side_mono + 1e-4

    sp_name = next(iter(SPECTRAL_PRESETS))
    sp = SpectralSynth(
        preset=sp_name,
        filter_mode="bandpass",
        filter_env_amount=0.5,
        scan_speed=1.2,
        mod_routes=[{"source": "timbre", "target": "tilt", "amount": 0.5}],
    )
    out_sp = sp.render(notes, timeline=tl, duration_beats=1.5)
    assert np.isfinite(out_sp.data).all()
    assert _peak(out_sp) > 0.01

    # CLI preview namespaces for physical and spectral
    prev_p = render_preview("physical:marimba", duration=0.3)
    prev_s = render_preview(f"spectral:{sp_name}", duration=0.3)
    assert _peak(prev_p.buffer) > 0.01 and _peak(prev_s.buffer) > 0.01


# ---------------------------------------------------------------------------
# #27: Voice modes (poly/mono/legato/retrigger), glide_ms, MPE, Sub/FM features
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("voice_mode", ["poly", "mono", "legato", "retrigger"])
def test_voice_modes_and_glide_across_synths(voice_mode: str) -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=0.5,
            velocity=100,
            expression=NoteExpression(
                pressure=[(0.0, 0.2), (0.5, 0.9)],
                timbre=[(0.0, 0.2), (0.5, 0.85)],
            ),
        ),
        NoteEvent(pitch=67, start_beat=0.35, duration_beats=0.5, velocity=110),
    ]
    sub = SubtractiveSynth(
        osc_sync=0.5,
        osc_fm_amount=0.25,
        ring_mod_amount=0.2,
        voice_mode=voice_mode,
        glide_ms=50.0,
        mod_routes=[
            SynthModRoute("pressure", "cutoff", 0.4),
            SynthModRoute("timbre", "pw", 0.3),
        ],
    )
    out_sub = sub.render(notes, timeline=tl, duration_beats=1.5)
    assert np.isfinite(out_sub.data).all() and _peak(out_sub) > 0.01
    assert (
        SubtractiveSynth.from_preset(sub.to_preset()).inspect()["voice_mode"]
        == voice_mode
    )


def test_fm_operator_waveforms_filter_and_all_7_synths_mpe() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=0.5,
            velocity=105,
            expression=NoteExpression(
                pressure=[(0.0, 0.1), (0.5, 0.95)],
                timbre=[(0.0, 0.1), (0.5, 0.9)],
            ),
        ),
        NoteEvent(pitch=64, start_beat=0.4, duration_beats=0.4, velocity=105),
    ]

    fm_sine = FMSynth(algorithm=5, op1=FMOperator(waveform="sine"), filter_mode="off")
    fm_saw_filt = FMSynth(
        algorithm=5,
        op1=FMOperator(waveform="saw"),
        op4=FMOperator(waveform="square", feedback=0.25),
        filter_mode="lp24",
        cutoff=1400.0,
        resonance=0.35,
        voice_mode="legato",
        glide_ms=35.0,
        mod_routes=[
            SynthModRoute("pressure", "mod_index", 0.4),
            SynthModRoute("timbre", "cutoff", 0.4),
        ],
    )
    out_sine = fm_sine.render(notes, timeline=tl, duration_beats=1.5)
    out_saw = fm_saw_filt.render(notes, timeline=tl, duration_beats=1.5)
    assert _peak(out_saw) > 0.01
    assert not np.allclose(out_sine.data, out_saw.data)
    rebuilt_fm = FMSynth.from_preset(fm_saw_filt.to_preset())
    assert rebuilt_fm.inspect()["filter_mode"] == "lp24"
    assert rebuilt_fm.inspect()["operators"][0]["waveform"] == "saw"

    # Organ, Wavetable, Synth
    for inst in (
        DrawbarOrgan(preset="jazz_888", voice_mode="mono", glide_ms=25.0),
        WavetableSynth(
            "moog",
            voice_mode="legato",
            glide_ms=45.0,
            mod_routes=[{"source": "pressure", "target": "morph", "amount": 0.4}],
        ),
        Synth("saw_lead", voice_mode="mono", glide_ms=30.0),
    ):
        out = inst.render(notes, timeline=tl, duration_beats=1.5)
        assert np.isfinite(out.data).all() and _peak(out) > 0.01
