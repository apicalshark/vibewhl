"""Unit tests for Aquanode Wave 3 FX processors and curated Aquanode studio palettes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vibewhl.assembly import (
    AQUANODE_PALETTES,
    effect_catalog,
    get_aquanode_palette,
    list_aquanode_palettes,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.fx import (
    ADelaySR,
    AlphaBetaFX,
    AnyFM,
    AquaChorus,
    AquaFilter,
    AquatonReverb,
    AudioStretcher,
    AutoMorphEQ,
    BandpassModulator,
    BandSplitter,
    BeatRepeat,
    BeatStretcher,
    BloomReverb,
    CenterComb,
    CepstralIR,
    ChorusVerb83,
    Circulator,
    ClipFold,
    ClipPreserve,
    CombFilterStereo,
    DubEcho,
    Ensemble,
    EqualLoudness,
    FETComp,
    FilterTableEQ,
    FlowEQ,
    FreeDelay,
    FullFilter,
    FXChain,
    Graphic7EQ,
    IRConvolve,
    IRForge,
    LiquidChorus,
    LivePitchFormant,
    ModalBody,
    MultibandDelay,
    NoiseExciter,
    NyquistFolder,
    OptoComp,
    PanFilter,
    PhorestPhaser,
    PitchControlEQ,
    PitchLockFilter,
    PlayableEQ,
    PrecisionUtility,
    ProgramEQ,
    QuadratureStereo,
    ResonanceSuppressor,
    ResonateBank,
    Reverser,
    Rotary,
    ShimmerReverb,
    SidechainComp,
    SineRetuner,
    SmoothHall,
    SplineFolder,
    SpringerReverb,
    SpringTank,
    SRReduce,
    StereoPhaser,
    Stutter,
    TapeEcho,
    TapElectric,
    TapeStop,
    TapeWobble,
    ThreeBandComp,
    TranceGate,
    VitaFX,
    VocodeBank,
    WarmLadder,
)


def _make_test_buffer(duration_s: float = 0.25) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    env = np.exp(-3.0 * t)
    sig_l = (
        0.4
        * env
        * (
            np.sin(2.0 * math.pi * 220.0 * t)
            + 0.4 * np.sin(2.0 * math.pi * 660.0 * t)
            + 0.2 * np.sin(2.0 * math.pi * 2400.0 * t)
        )
    )
    sig_r = (
        0.4
        * env
        * (
            np.sin(2.0 * math.pi * 221.5 * t)
            + 0.35 * np.sin(2.0 * math.pi * 880.0 * t)
            + 0.15 * np.sin(2.0 * math.pi * 3100.0 * t)
        )
    )
    return AudioBuffer(np.vstack([sig_l, sig_r]).astype(np.float32))


SAME_LEN_PROCESSORS = [
    # Reverbs & Delays (13)
    AquatonReverb(decay_s=0.6),
    BloomReverb(decay_s=0.6, bloom_s=0.1),
    SmoothHall(decay_s=0.6),
    ShimmerReverb(decay_s=0.5),
    SpringerReverb(decay_s=0.5),
    SpringTank(decay_s=0.5),
    ADelaySR(delay_ms=45.0),
    DubEcho(delay_ms=60.0, spring_splash=0.2),
    TapeEcho(delay_ms=55.0),
    MultibandDelay(low_delay_ms=30.0, mid_delay_ms=50.0, high_delay_ms=70.0),
    FreeDelay(delay_l_ms=40.0, delay_r_ms=55.0),
    BeatRepeat(bpm=120.0, grid_beats=0.125, repeats=2),
    ChorusVerb83(decay_s=0.5),
    # Filters, EQs & Resonance/Convolution (22)
    BandpassModulator(),
    AutoMorphEQ(morph=0.4),
    FlowEQ(),
    FullFilter(mode="lp", cutoff_hz=1200.0, drive=1.5),
    PlayableEQ(midi_note=57),
    PitchControlEQ(),
    PitchLockFilter(),
    CenterComb(),
    CombFilterStereo(),
    EqualLoudness(),
    FilterTableEQ(),
    Graphic7EQ(gains_db=(2.0, 1.0, -1.5, 0.0, 1.5, 2.0, 1.0)),
    ProgramEQ(),
    ResonanceSuppressor(),
    WarmLadder(),
    AquaFilter(),
    PanFilter(),
    ResonateBank(),
    ModalBody(body_type="underwater"),
    CepstralIR(ir_len=256),
    IRConvolve(),
    IRForge(ir_type="underwater", duration_s=0.25),
    # Distortion/Lo-Fi (6)
    ClipPreserve(),
    SplineFolder(),
    NyquistFolder(),
    ClipFold(),
    SRReduce(),
    NoiseExciter(),
    # Modulation/Space (10)
    LiquidChorus(),
    AquaChorus(),
    PhorestPhaser(),
    StereoPhaser(),
    Circulator(),
    Ensemble(),
    Rotary(),
    TapeWobble(),
    TapElectric(delay_ms=40.0),
    QuadratureStereo(shift_hz=12.0),
    # Glitch/Gate/Vocoder/Multi-FX (8)
    TapeStop(mode="stop"),
    Stutter(bpm=120.0),
    Reverser(bpm=120.0, chunk_beats=0.25),
    TranceGate(bpm=128.0),
    VocodeBank(bands=8),
    AlphaBetaFX(delay_ms=40.0),
    VitaFX(),
    AnyFM(mode="fm"),
    # Dynamics/Utility/Pitch (8)
    FETComp(),
    OptoComp(),
    ThreeBandComp(),
    SidechainComp(),
    PrecisionUtility(gain_db=1.5, pan=0.15, width=1.2, mono_below_hz=120.0),
    BandSplitter(low_gain_db=1.5, mid_gain_db=-1.0, high_gain_db=2.0),
    SineRetuner(target_midi=60),
    LivePitchFormant(pitch_semitones=3.0, formant_semitones=-2.0),
]


@pytest.mark.parametrize(
    "processor",
    SAME_LEN_PROCESSORS,
    ids=[type(p).__name__ for p in SAME_LEN_PROCESSORS],
)
def test_aquanode_fx_processor_contract_and_determinism(processor) -> None:
    buf = _make_test_buffer(0.15)
    out1 = processor(buf)
    out2 = processor.process(buf)

    assert isinstance(out1, AudioBuffer)
    assert out1.sample_rate == SAMPLE_RATE
    assert out1.data.dtype == np.float32
    assert out1.data.shape == buf.data.shape
    assert np.all(np.isfinite(out1.data))
    np.testing.assert_array_equal(out1.data, out2.data)

    empty = processor(AudioBuffer.silence(0))
    assert empty.num_samples == 0


@pytest.mark.parametrize(
    "stretcher",
    [
        BeatStretcher(stretch_ratio=1.5, bpm=120.0),
        AudioStretcher(stretch_ratio=1.25, n_fft=512, hop_length=128),
    ],
    ids=["BeatStretcher", "AudioStretcher"],
)
def test_aquanode_time_stretchers(stretcher) -> None:
    buf = _make_test_buffer(0.15)
    out1 = stretcher(buf)
    out2 = stretcher.process(buf)

    assert out1.sample_rate == SAMPLE_RATE
    assert out1.data.dtype == np.float32
    assert out1.data.shape[0] == 2
    assert out1.num_samples == round(buf.num_samples * stretcher.stretch_ratio)
    assert np.all(np.isfinite(out1.data))
    np.testing.assert_array_equal(out1.data, out2.data)


def test_aquanode_fx_helpers_chain_and_catalog() -> None:
    buf = _make_test_buffer(0.12)
    ir = IRForge(ir_type="plate", duration_s=0.15).generate()
    assert ir.data.shape[0] == 2
    assert np.all(np.isfinite(ir.data))

    mp = CepstralIR.extract_minimum_phase_ir(ir, ir_len=256)
    assert mp.data.shape == (2, 256)

    low, mid, high = BandSplitter().split(buf)
    recombined = low.data + mid.data + high.data
    # Genuine causal LR4 3-band crossover sums with flat allpass magnitude (0 dB ripple)
    in_rms = float(np.sqrt(np.mean(buf.data**2)))
    out_rms = float(np.sqrt(np.mean(recombined**2)))
    assert abs(out_rms - in_rms) / max(in_rms, 1e-9) < 0.03

    chain = FXChain().add_stage(AquaFilter()).add_stage(AquatonReverb(decay_s=0.4))
    rendered = chain.process(buf)
    assert rendered.data.shape == buf.data.shape
    assert np.all(np.isfinite(rendered.data))

    ec = effect_catalog()
    for name in (
        "AquatonReverb",
        "DubEcho",
        "WarmLadder",
        "ResonateBank",
        "IRForge",
        "SplineFolder",
        "VocodeBank",
        "ThreeBandComp",
        "LivePitchFormant",
    ):
        assert name in ec

    with pytest.raises(ParameterValidationError):
        FullFilter(mode="invalid_mode")


def test_aquanode_palettes_registry() -> None:
    assert len(AQUANODE_PALETTES) >= 7
    pal = get_aquanode_palette("aquatic_ambient")
    assert "AquatonReverb" in pal.fx_chain
    assert "SpectralSmoothe" in pal.spectral_fx
    assert pal.bpm_range[0] < pal.bpm_range[1]

    dub_pals = list_aquanode_palettes(tag="dub")
    assert any(p.name == "deep_ocean_dub" for p in dub_pals)

    with pytest.raises(LookupValidationError):
        get_aquanode_palette("nonexistent_palette")
