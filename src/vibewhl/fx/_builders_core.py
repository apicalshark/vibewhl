"""Fluent FXChain stage builder methods (part 1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from pedalboard import (
    BrickwallLimiter,
    Chorus,
    Compressor,
    Delay,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    NoiseGate,
    PeakFilter,
    PitchShift,
    Reverb,
)

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.faust_util import acquire_faust_engine
from vibewhl.core.params import Param
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx import racks as _racks
from vibewhl.fx.oversample import oversampled_process
from vibewhl.fx.reverb import (
    convolve_reverb,
    mono_below_hz,
    validate_convolution_reverb_params,
)
from vibewhl.fx.validation import (
    MAX_GAIN_DB,
    MAX_THRESHOLD_DB,
    MIN_GAIN_DB,
    MIN_THRESHOLD_DB,
    validate_db,
    validate_drive_db,
    validate_finite,
    validate_hz,
    validate_non_negative,
    validate_positive,
    validate_range,
    validate_ratio,
    validate_time,
)

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


_FAUST_DE_ESSER_DSP = """
declare name "deesser";
import("stdfaust.lib");

split_hz = hslider("split_hz", 4500.0, 2000.0, 10000.0, 10.0);
thresh   = hslider("thresh", -24.0, -60.0, 0.0, 0.5);
ratio    = hslider("ratio", 6.0, 1.0, 20.0, 0.1);
att      = hslider("attack", 0.002, 0.0005, 0.05, 0.0005);
rel      = hslider("release", 0.04, 0.005, 0.25, 0.005);

deess_ch(x) = x : fi.crossover2LR4(split_hz) : (_, compress_high) : +
with {
    compress_high(h) = h * (h : co.compression_gain_mono(ratio, thresh, att, rel));
};

process = deess_ch, deess_ch;
"""


def _run_faust_de_esser(
    buf: AudioBuffer,
    freq_hz: float,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
) -> AudioBuffer:
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    # Set crossover slightly below target sibilance frequency so target sits cleanly in high band.
    split_hz = float(np.clip(freq_hz * 0.65, 2000.0, 10000.0))

    params = {
        "split_hz": split_hz,
        "thresh": float(threshold_db),
        "ratio": float(ratio),
        "attack": float(attack_ms) / 1000.0,
        "release": float(release_ms) / 1000.0,
    }
    with acquire_faust_engine(
        _FAUST_DE_ESSER_DSP,
        sample_rate=SAMPLE_RATE,
        block_size=512,
        num_voices=0,
        playback_names=("in",),
        processor_name="deesser",
    ) as pooled:
        engine = pooled.engine
        deess = pooled.processor
        playback = pooled.set_playback_data("in", buf.data)

        for desc in pooled.params_desc:
            name = desc["name"]
            for key, val in params.items():
                if name.endswith(f"/{key}"):
                    deess.set_parameter(name, val)

        engine.load_graph([(playback, []), (deess, ["in"])])
        engine.render(buf.duration_seconds)
        out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


class _FXBuilders0Mixin:
    """Mixin providing fluent FXChain stage builder methods."""

    def highpass(
        self,
        cutoff_hz: Annotated[
            float,
            Param(min=0.0, unit="Hz", description="High-pass filter cutoff frequency"),
        ] = 80.0,
    ) -> FXChain:
        """Apply a Pedalboard high-pass filter removing frequencies below `cutoff_hz`."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        return self.add_plugin(HighpassFilter(cutoff_frequency_hz=cutoff_hz))

    def lowpass(
        self,
        cutoff_hz: Annotated[
            float,
            Param(min=0.0, unit="Hz", description="Low-pass filter cutoff frequency"),
        ] = 16000.0,
    ) -> FXChain:
        """Apply a Pedalboard low-pass filter removing frequencies above `cutoff_hz`."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        return self.add_plugin(LowpassFilter(cutoff_frequency_hz=cutoff_hz))

    def peak_eq(
        self,
        cutoff_hz: Annotated[
            float,
            Param(
                min=0.0,
                unit="Hz",
                description="Center frequency of the peaking EQ band",
            ),
        ],
        gain_db: Annotated[
            float,
            Param(unit="dB", description="Boost or cut gain at the center frequency"),
        ],
        q: Annotated[
            float, Param(min=0.0, unit="Q", description="Filter quality factor (> 0)")
        ] = 1.0,
    ) -> FXChain:
        """Apply a Pedalboard parametric peaking EQ bell filter."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        gain_db = validate_db("gain_db", gain_db)
        q = validate_positive("q", q)
        return self.add_plugin(
            PeakFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q)
        )

    def low_shelf(
        self,
        cutoff_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Low-shelf corner frequency")
        ],
        gain_db: Annotated[
            float, Param(unit="dB", description="Low-shelf boost or cut gain")
        ],
        q: Annotated[
            float, Param(min=0.0, unit="Q", description="Filter quality factor (> 0)")
        ] = 0.707,
    ) -> FXChain:
        """Apply a Pedalboard low-shelf EQ filter boosting or cutting lows."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        gain_db = validate_db("gain_db", gain_db)
        q = validate_positive("q", q)
        return self.add_plugin(
            LowShelfFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q)
        )

    def high_shelf(
        self,
        cutoff_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="High-shelf corner frequency")
        ],
        gain_db: Annotated[
            float, Param(unit="dB", description="High-shelf boost or cut gain")
        ],
        q: Annotated[
            float, Param(min=0.0, unit="Q", description="Filter quality factor (> 0)")
        ] = 0.707,
    ) -> FXChain:
        """Apply a Pedalboard high-shelf EQ filter boosting or cutting highs."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        gain_db = validate_db("gain_db", gain_db)
        q = validate_positive("q", q)
        return self.add_plugin(
            HighShelfFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q)
        )

    def compressor(
        self,
        threshold_db: Annotated[
            float, Param(unit="dB", description="Compression threshold level")
        ] = -18.0,
        ratio: Annotated[
            float,
            Param(min=1.0, unit="ratio", description="Compression ratio (>= 1.0)"),
        ] = 3.5,
        attack_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Compressor attack time")
        ] = 8.0,
        release_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Compressor release time")
        ] = 90.0,
    ) -> FXChain:
        """Apply a Pedalboard dynamic range compressor."""
        threshold_db = validate_db(
            "threshold_db",
            threshold_db,
            min_db=MIN_THRESHOLD_DB,
            max_db=MAX_THRESHOLD_DB,
        )
        ratio = validate_ratio("ratio", ratio)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
        release_ms = validate_time(
            "release_ms", release_ms, allow_zero=False, unit="ms"
        )
        return self.add_plugin(
            Compressor(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def noise_gate(
        self,
        threshold_db: float = -40.0,
        ratio: float = 10.0,
        attack_ms: float = 1.0,
        release_ms: float = 100.0,
    ) -> FXChain:
        """Pedalboard NoiseGate attenuating signal segments below ``threshold_db``."""
        return self.add_plugin(
            NoiseGate(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def limiter(
        self,
        ceiling_db: float = -1.0,
        release_ms: float = 100.0,
        lookahead_ms: float = 5.0,
        true_peak: bool = True,
    ) -> FXChain:
        """Pedalboard BrickwallLimiter enforcing a peak or true-peak ceiling."""
        return self.add_plugin(
            BrickwallLimiter(
                ceiling_db=ceiling_db,
                release_ms=release_ms,
                lookahead_ms=lookahead_ms,
                true_peak=true_peak,
            )
        )

    def clipper(
        self,
        ceiling_db: float = -1.0,
        drive_db: float = 0.0,
        oversample: int = 4,
        mix: float = 1.0,
    ) -> FXChain:
        """Oversampled tanh soft clipper backed by :func:`vibewhl.fx.effects.soft_clipper`."""
        _ext_fx._validate_soft_clipper_params(
            ceiling_db=ceiling_db,
            drive_db=drive_db,
            oversample=oversample,
            mix=mix,
        )
        return self.add_stage(
            lambda b: _ext_fx.soft_clipper(
                b,
                ceiling_db=ceiling_db,
                drive_db=drive_db,
                oversample=oversample,
                mix=mix,
            )
        )

    def multiband_compressor(
        self,
        crossover_hz: Sequence[float] = (200.0, 4000.0),
        *,
        bands: Sequence[_ext_fx.MultibandBand | Mapping[str, Any]] | None = None,
        threshold_db: float | Sequence[float] = -18.0,
        ratio: float | Sequence[float] = 2.0,
        attack_ms: float | Sequence[float] = 10.0,
        release_ms: float | Sequence[float] = 100.0,
        makeup_db: float | Sequence[float] = 0.0,
        bypass: bool | Sequence[bool] = False,
        mix: float = 1.0,
    ) -> FXChain:
        """Parametric 2-to-4-band LR4 multiband compressor with per-band controls."""
        _ext_fx._resolve_mbc_config(
            crossover_hz=crossover_hz,
            bands=bands,
            threshold_db=threshold_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            makeup_db=makeup_db,
            bypass=bypass,
            mix=mix,
        )
        return self.add_stage(
            lambda b: _ext_fx.multiband_compressor(
                b,
                crossover_hz=crossover_hz,
                bands=bands,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                makeup_db=makeup_db,
                bypass=bypass,
                mix=mix,
            )
        )

    def chorus(
        self,
        rate_hz: Annotated[
            float,
            Param(
                min=0.0, max=100.0, unit="Hz", description="Chorus LFO modulation rate"
            ),
        ] = 1.0,
        depth: Annotated[
            float,
            Param(
                min=0.0, max=1.0, unit="ratio", description="Chorus modulation depth"
            ),
        ] = 0.2,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet chorus mix"),
        ] = 0.2,
    ) -> FXChain:
        """Apply a Pedalboard stereo chorus modulation effect."""
        rate_hz = validate_hz("rate_hz", rate_hz, allow_zero=True)
        depth = validate_range("depth", depth, min_value=0.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_plugin(Chorus(rate_hz=rate_hz, depth=depth, mix=mix))

    def delay(
        self,
        delay_seconds: Annotated[
            float,
            Param(min=0.0, max=30.0, unit="s", description="Delay time in seconds"),
        ] = 0.25,
        feedback: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Delay feedback amount"),
        ] = 0.25,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet delay mix"),
        ] = 0.15,
    ) -> FXChain:
        """Apply a Pedalboard stereo feedback delay line."""
        delay_seconds = validate_time(
            "delay_seconds", delay_seconds, allow_zero=True, unit="s"
        )
        feedback = validate_range("feedback", feedback, min_value=0.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_plugin(
            Delay(delay_seconds=delay_seconds, feedback=feedback, mix=mix)
        )

    def reverb(
        self,
        room_size: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Virtual room size"),
        ] = 0.5,
        damping: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="High-frequency tail damping",
            ),
        ] = 0.5,
        wet_level: Annotated[
            float | None,
            Param(
                min=0.0, max=1.0, unit="ratio", description="Wet reverb signal level"
            ),
        ] = None,
        dry_level: Annotated[
            float | None,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Dry pass-through signal level",
            ),
        ] = None,
        width: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Stereo reverb width"),
        ] = 1.0,
        *,
        mix: Annotated[
            float | None,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet reverb mix"),
        ] = None,
    ) -> FXChain:
        """Apply a Pedalboard algorithmic Freeverb stereo reverb."""
        room_size = validate_range("room_size", room_size, min_value=0.0, max_value=1.0)
        damping = validate_range("damping", damping, min_value=0.0, max_value=1.0)
        width = validate_range("width", width, min_value=0.0, max_value=1.0)
        if mix is not None:
            if wet_level is not None or dry_level is not None:
                raise ValueError(
                    "FXChain.reverb: cannot specify both 'mix' and legacy 'wet_level'/'dry_level' parameters"
                )
            m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
            eff_wet = m
            eff_dry = 1.0 - m
        else:
            eff_wet = (
                0.25
                if wet_level is None
                else validate_range(
                    "wet_level", wet_level, min_value=0.0, max_value=1.0
                )
            )
            eff_dry = (
                0.85
                if dry_level is None
                else validate_range(
                    "dry_level", dry_level, min_value=0.0, max_value=1.0
                )
            )
        return self.add_plugin(
            Reverb(
                room_size=room_size,
                damping=damping,
                wet_level=eff_wet,
                dry_level=eff_dry,
                width=width,
            )
        )

    def distortion(
        self,
        drive_db: Annotated[
            float,
            Param(
                unit="dB",
                description="Input drive gain into hyperbolic tangent waveshaper",
            ),
        ] = 12.0,
    ) -> FXChain:
        """Apply oversampled tanh waveshaping distortion."""
        drive_db = validate_drive_db("drive_db", drive_db)
        lin_gain = float(10.0 ** (drive_db / 20.0))
        os_factor = 8 if drive_db > 15.0 else 4

        def _process_distortion(buf: AudioBuffer) -> AudioBuffer:
            if buf.num_samples == 0:
                return AudioBuffer.silence(0)
            wet = oversampled_process(
                buf.data.astype(np.float64),
                lambda sig: np.tanh(sig * lin_gain),
                oversample=os_factor,
            )
            return AudioBuffer(wet.astype(np.float32))

        return self.add_stage(_process_distortion, name="distortion")

    def gain(
        self,
        gain_db: Annotated[
            float, Param(unit="dB", description="Output gain adjustment")
        ] = 0.0,
    ) -> FXChain:
        """Apply linear Pedalboard output gain in decibels."""
        gain_db = validate_db(
            "gain_db", gain_db, min_db=MIN_GAIN_DB, max_db=MAX_GAIN_DB
        )
        return self.add_plugin(Gain(gain_db=gain_db))

    def pitch_shift(
        self,
        semitones: Annotated[
            float,
            Param(
                min=-72.0, max=72.0, unit="semitones", description="Pitch shift amount"
            ),
        ] = 0.0,
        *,
        formant_shift: Annotated[
            float | None,
            Param(
                min=-24.0,
                max=24.0,
                unit="semitones",
                description="Optional formant shift in semitones (0.0 preserves original formants)",
            ),
        ] = None,
        algorithm: Annotated[
            str,
            Param(
                description="Pitch-shift engine: 'pedalboard' (default), 'complex', 'tones', or 'beats'"
            ),
        ] = "pedalboard",
    ) -> FXChain:
        """Shift audio pitch in semitones with optional formant preservation and algorithm selection."""
        semitones = validate_range(
            "semitones", semitones, min_value=-72.0, max_value=72.0, unit="semitones"
        )
        algo = str(algorithm).strip().lower()
        valid_algos = ("pedalboard", "complex", "tones", "beats", "elastic")
        if algo not in valid_algos:
            raise ValueError(
                f"Unknown pitch_shift algorithm {algorithm!r}; expected one of: {', '.join(valid_algos)}"
            )
        if formant_shift is not None:
            formant_shift = validate_range(
                "formant_shift",
                formant_shift,
                min_value=-24.0,
                max_value=24.0,
                unit="semitones",
            )
        if algo == "pedalboard" and formant_shift is None:
            return self.add_plugin(PitchShift(semitones=semitones))

        warp_mode = "complex" if algo in ("pedalboard", "elastic") else algo

        def _elastic_pitch_shift(buf: AudioBuffer) -> AudioBuffer:
            from vibewhl.core.warp import pitch_shift_buffer

            return pitch_shift_buffer(
                buf,
                semitones,
                formant_shift=formant_shift,
                warp_mode=warp_mode,
            )

        return self.add_stage(_elastic_pitch_shift, name="pitch_shift")

    def de_esser(
        self,
        freq_hz: Annotated[
            float,
            Param(
                min=2000.0,
                max=10000.0,
                unit="Hz",
                description="Sibilance band split frequency",
            ),
        ] = 6500.0,
        threshold_db: Annotated[
            float,
            Param(
                min=-60.0,
                max=0.0,
                unit="dB",
                description="De-esser detection threshold",
            ),
        ] = -24.0,
        ratio: Annotated[
            float,
            Param(
                min=1.0,
                max=20.0,
                unit="ratio",
                description="Sibilance attenuation ratio",
            ),
        ] = 6.0,
        attack_ms: Annotated[
            float,
            Param(min=0.1, max=50.0, unit="ms", description="De-esser attack time"),
        ] = 2.0,
        release_ms: Annotated[
            float,
            Param(min=5.0, max=500.0, unit="ms", description="De-esser release time"),
        ] = 40.0,
    ) -> FXChain:
        """Split-band Faust de-esser attenuating sibilance while preserving low/mid body."""
        freq_hz = validate_hz("freq_hz", freq_hz)
        threshold_db = validate_db(
            "threshold_db",
            threshold_db,
            min_db=MIN_THRESHOLD_DB,
            max_db=MAX_THRESHOLD_DB,
        )
        ratio = validate_ratio("ratio", ratio)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
        release_ms = validate_time(
            "release_ms", release_ms, allow_zero=False, unit="ms"
        )
        return self.add_stage(
            lambda b: _run_faust_de_esser(
                b,
                freq_hz=freq_hz,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def convolution_reverb(
        self,
        preset: str = "concert_hall",
        *,
        wet: Annotated[
            float | None,
            Param(min=0.0, unit="ratio", description="Wet reverb send level"),
        ] = None,
        dry: Annotated[
            float | None, Param(min=0.0, unit="ratio", description="Dry signal level")
        ] = None,
        mix: Annotated[
            float | None,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend"),
        ] = None,
        rt60_sec: Annotated[
            float | None,
            Param(min=0.05, unit="s", description="Optional reverb decay time (RT60)"),
        ] = None,
        pre_delay_ms: Annotated[
            float | None,
            Param(
                min=0.0, unit="ms", description="Optional pre-delay before wet onset"
            ),
        ] = None,
        hp_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=21600.0,
                unit="Hz",
                description="Wet-return high-pass frequency",
            ),
        ] = 250.0,
        lp_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=21600.0,
                unit="Hz",
                description="Wet-return low-pass frequency",
            ),
        ] = 7500.0,
        ir_path: str | Path | None = None,
        ir_name: str | None = None,
        true_stereo: bool = True,
        preserve_tail: bool = False,
        tail_sec: float | None = None,
    ) -> FXChain:
        """True stereo convolution reverb with Abbey Road wet-return filtering."""
        if mix is not None and (wet is not None or dry is not None):
            raise ValueError(
                "FXChain.convolution_reverb: cannot specify both 'mix' and legacy 'wet'/'dry' parameters"
            )
        hp_hz = validate_hz("hp_hz", hp_hz, allow_zero=True)
        lp_hz = validate_hz("lp_hz", lp_hz, allow_zero=False)
        if wet is not None:
            wet = validate_finite("wet", wet)
        if dry is not None:
            dry = validate_finite("dry", dry)
        if mix is not None:
            mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        if rt60_sec is not None:
            rt60_sec = validate_time("rt60_sec", rt60_sec, allow_zero=False, unit="s")
        if pre_delay_ms is not None:
            pre_delay_ms = validate_time(
                "pre_delay_ms", pre_delay_ms, allow_zero=True, unit="ms"
            )
        if tail_sec is not None:
            val = float(tail_sec)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"tail_sec must be a non-negative finite duration in seconds; got {tail_sec}"
                )
        validate_convolution_reverb_params(
            preset=preset,
            rt60_sec=rt60_sec,
            pre_delay_ms=pre_delay_ms,
            hp_hz=hp_hz,
            lp_hz=lp_hz,
            ir_path=ir_path,
            ir_name=ir_name,
        )
        return self.add_stage(
            lambda b: convolve_reverb(
                b,
                preset=preset,
                wet=wet,
                dry=dry,
                mix=mix,
                rt60_sec=rt60_sec,
                pre_delay_ms=pre_delay_ms,
                true_stereo=true_stereo,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
                ir_path=ir_path,
                ir_name=ir_name,
                preserve_tail=preserve_tail,
                tail_sec=tail_sec,
            )
        )

    def mono_below(
        self,
        cutoff_hz: Annotated[
            float,
            Param(
                min=30.0,
                max=500.0,
                unit="Hz",
                description="Frequency below which stereo is collapsed to mono",
            ),
        ] = 120.0,
    ) -> FXChain:
        """Collapse low frequencies below `cutoff_hz` to mono for tight sub phase coherence."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        return self.add_stage(lambda b: mono_below_hz(b, cutoff_hz=cutoff_hz))

    def stereo_width(
        self,
        width: Annotated[
            float,
            Param(
                min=0.0,
                unit="ratio",
                description="Mid/Side stereo width (0.0=mono, 1.0=original)",
            ),
        ] = 1.2,
        *,
        mono_below_hz: float | None = None,
    ) -> FXChain:
        """Adjust Mid/Side stereo width (`0.0`=mono, `1.0`=original, `1.5`=wide)."""
        width = validate_non_negative("width", width)
        return self.add_stage(
            lambda b: b.apply_width(width, mono_below_hz=mono_below_hz)
        )

    def multiband_comp(
        self,
        *,
        ratio_lo: float = 2.0,
        ratio_mid: float = 2.2,
        ratio_hi: float = 2.5,
        thresh_lo: float = 0.22,
        thresh_mid: float = 0.18,
        thresh_hi: float = 0.12,
        low_hz: float = 200.0,
        high_hz: float = 4000.0,
    ) -> FXChain:
        """3-band LR4 mastering multiband compressor."""
        from vibewhl.fx._master_dsp import apply_3band_mbc

        return self.add_stage(
            lambda b: apply_3band_mbc(
                b,
                ratio_lo=ratio_lo,
                ratio_mid=ratio_mid,
                ratio_hi=ratio_hi,
                thresh_lo=thresh_lo,
                thresh_mid=thresh_mid,
                thresh_hi=thresh_hi,
                low_hz=low_hz,
                high_hz=high_hz,
            ),
            name="multiband_comp",
        )

    def tape_warmth(self, warmth: float = 0.0, *, oversample: int = 4) -> FXChain:
        """Gentle even-harmonic warm tape saturation with HF roll-off and DC blocker."""
        from vibewhl.fx._master_dsp import apply_tape_warmth

        return self.add_stage(
            lambda b: apply_tape_warmth(b, warmth=warmth, oversample=oversample),
            name="tape_warmth",
        )

    def ultrasonic_lowpass(self, cutoff_hz: float = 18500.0, order: int = 4) -> FXChain:
        """Butterworth ultrasonic lowpass filter to clean dense HF peaks before limiting."""
        from vibewhl.fx._master_dsp import apply_ultrasonic_lowpass

        return self.add_stage(
            lambda b: apply_ultrasonic_lowpass(b, cutoff_hz=cutoff_hz, order=order),
            name="ultrasonic_lowpass",
        )

    def soft_clipper(
        self,
        ceiling_db: float = -0.9,
        oversample: int = 4,
        drive_db: float = 0.0,
    ) -> FXChain:
        """Oversampled tanh soft-clipper to tame transients without aliasing."""
        from vibewhl.fx._master_dsp import apply_soft_clipper

        return self.add_stage(
            lambda b: apply_soft_clipper(
                b,
                ceiling_db=ceiling_db,
                oversample=oversample,
                drive_db=drive_db,
            ),
            name="soft_clipper",
        )

    def mid_side_eq(
        self,
        *,
        mid_hp_hz: float | None = None,
        mid_low_hz: float = 120.0,
        mid_low_db: float = 0.0,
        mid_peak_hz: float = 1000.0,
        mid_peak_db: float = 0.0,
        mid_peak_q: float = 1.0,
        mid_high_hz: float = 8000.0,
        mid_high_db: float = 0.0,
        side_hp_hz: float | None = None,
        side_low_hz: float = 120.0,
        side_low_db: float = 0.0,
        side_peak_hz: float = 2500.0,
        side_peak_db: float = 0.0,
        side_peak_q: float = 1.0,
        side_high_hz: float = 8000.0,
        side_high_db: float = 0.0,
    ) -> FXChain:
        """Independent Mid/Side EQ with high-pass, low-shelf, peak, and high-shelf filters."""
        return self.add_stage(
            lambda b: _racks.mid_side_eq(
                b,
                mid_hp_hz=mid_hp_hz,
                mid_low_hz=mid_low_hz,
                mid_low_db=mid_low_db,
                mid_peak_hz=mid_peak_hz,
                mid_peak_db=mid_peak_db,
                mid_peak_q=mid_peak_q,
                mid_high_hz=mid_high_hz,
                mid_high_db=mid_high_db,
                side_hp_hz=side_hp_hz,
                side_low_hz=side_low_hz,
                side_low_db=side_low_db,
                side_peak_hz=side_peak_hz,
                side_peak_db=side_peak_db,
                side_peak_q=side_peak_q,
                side_high_hz=side_high_hz,
                side_high_db=side_high_db,
            )
        )

    def multiband_imager(
        self,
        crossovers: Sequence[float] = (140.0, 3500.0),
        widths: Sequence[float] = (0.0, 1.0, 1.25),
        *,
        linear_phase: bool = False,
    ) -> FXChain:
        """Multiband stereo imager applying per-band width across configurable crossovers."""
        return self.add_stage(
            lambda b: _racks.multiband_imager(
                b, crossovers=crossovers, widths=widths, linear_phase=linear_phase
            )
        )
