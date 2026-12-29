"""Polyphonic bandlimited Wavetable Synthesizer powered by mipmap wavetables.

Phase 4C capabilities:
- Built-in `.bin` mipmaps (`moog`, `saw`, `sqr`, `tri`) AND custom wavetables from
  1D `np.ndarray` or single-cycle `.wav`/`.flac`/`.ogg` files (including bundled
  `shapes/...` / `waveforms/...` samples), automatically converted to bandlimited mipmaps.
- Resonant 2-pole low-pass filter (`cutoff_hz`, `resonance`, `env_amount`) with
  dedicated filter ADSR envelope.
- `param_automation` / `LFO` / `AutomationLane` modulation of `morph` and `cutoff_hz`.
- Microtonal `TuningSystem` (`tuning=...`), `PitchBendEvent`, and per-note `fine_pitch_cents`.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np

from vibewhl.core._asset_resolver import (
    AssetReference,
    looks_like_filesystem_path,
    resolve_asset_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import _rbj_lowpass_sos as _core_rbj_lowpass_sos
from vibewhl.core.dsp import rbj_section_coeffs as _rbj_section_coeffs
from vibewhl.core.dsp import timevarying_biquad_run as _timevarying_biquad_run
from vibewhl.core.params import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments._wavetable_bank import (
    VALID_SUB_WAVEFORMS,
    VALID_WARP_MODES,
    VALID_WT_FILTER_MODES,
    VALID_WT_LFO_WAVEFORMS,
    WavetableBank,
    apply_multimode_filter,
    apply_phase_warp,
    apply_post_wave_warp,
    eval_lfo_curve,
    load_bank_frames_from_path,
    render_sub_osc,
    select_warp_oversample,
    warp_rate_multiplier,
)
from vibewhl.instruments.parameterized_synths import SynthModRoute
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_note_expression_post,
    build_cc_curve,
    build_note_expression_curves,
    build_pitch_bend_curve,
    extend_for_sustain_seconds,
)
from vibewhl.instruments.sample_library import (
    list_wavetables,
    load_wavetable,
    resolve_sample,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

WavetableSource = str | Path | np.ndarray | WavetableBank


def _rbj_lowpass_sos(
    cutoff_hz: float,
    q: float = 0.707,
    *,
    fc_min: float = 30.0,
) -> np.ndarray:
    """Build a 2-pole RBJ low-pass SOS matrix with wavetable's 30 Hz floor."""
    return _core_rbj_lowpass_sos(cutoff_hz, q, fc_min=fc_min)


_OVERSAMPLED_TABLE_SIZE = 2048
# Half-octave spaced max-harmonic limits (20 tables -> ~160 KB per bank, <256 KB).
# Table 0 is fundamental-only (for frequencies above ~10 kHz).
_MIPMAP_MAX_HARMONICS: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    6,
    8,
    11,
    16,
    22,
    32,
    45,
    64,
    90,
    128,
    181,
    256,
    362,
    512,
    724,
    1023,
)
_BUILTIN_OVERSAMPLED_CACHE: dict[str, tuple[np.ndarray, ...]] = {}


_MIPMAP_CACHE_MAX: int = 128
_MIPMAP_CONTENT_CACHE: OrderedDict[
    tuple[tuple[int, ...], bytes], tuple[np.ndarray, ...]
] = OrderedDict()


def build_bandlimited_mipmaps(waveform: np.ndarray) -> tuple[np.ndarray, ...]:
    """Build a fixed-size 2048-sample FFT-bandlimited mipmap bank from any 1D single-cycle waveform."""
    arr = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError("Custom wavetable array must contain at least 2 samples.")
    raw_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    cache_key = (
        raw_f32.shape,
        hashlib.blake2b(raw_f32.tobytes(), digest_size=16).digest(),
    )
    cached = _MIPMAP_CONTENT_CACHE.get(cache_key)
    if cached is not None:
        _MIPMAP_CONTENT_CACHE.move_to_end(cache_key)
        return cached
    # Remove DC offset and normalize peak to 1.0
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-8:
        arr = arr / peak

    base_n = _OVERSAMPLED_TABLE_SIZE
    if arr.size >= base_n:
        # Use direct rfft on high-resolution waveforms (e.g. 6144-sample built-ins)
        # to avoid pre-FFT linear-interpolation distortion.
        spec = np.fft.rfft(arr)
        scale = float(base_n) / float(arr.size)
    else:
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, base_n, endpoint=False)
        base = np.interp(x_new, x_old, arr, period=1.0)
        spec = np.fft.rfft(base)
        scale = 1.0

    mipmaps: list[np.ndarray] = []
    half_n = base_n // 2
    for max_harm in _MIPMAP_MAX_HARMONICS:
        trunc = np.zeros(half_n + 1, dtype=np.complex128)
        n_copy = min(max_harm + 1, spec.size, trunc.size)
        trunc[1:n_copy] = spec[1:n_copy] * scale
        tbl = np.fft.irfft(trunc, n=base_n).astype(np.float32)
        tbl -= np.float32(np.mean(tbl))
        t_peak = float(np.max(np.abs(tbl)))
        if t_peak > 1e-8:
            tbl /= np.float32(t_peak)
        mipmaps.append(tbl)
    result = tuple(mipmaps)
    _MIPMAP_CONTENT_CACHE[cache_key] = result
    if len(_MIPMAP_CONTENT_CACHE) > _MIPMAP_CACHE_MAX:
        _MIPMAP_CONTENT_CACHE.popitem(last=False)
    return result


def _load_builtin_oversampled(name: str) -> tuple[np.ndarray, ...]:
    """Convert and cache a built-in wavetable's finest cycle into a fixed-size oversampled bank."""
    key = name.lower()
    cached = _BUILTIN_OVERSAMPLED_CACHE.get(key)
    if cached is not None:
        return cached
    raw_tables = load_wavetable(name)
    finest = raw_tables[-1]
    bank = build_bandlimited_mipmaps(finest)
    _BUILTIN_OVERSAMPLED_CACHE[key] = bank
    return bank


def _load_wavetable_source(
    source: WavetableSource,
    *,
    allow_filesystem: bool = True,
) -> tuple[np.ndarray, ...]:
    """Load built-in mipmaps, 1D numpy array, or single-cycle `.wav`/`.flac`/`.ogg` file."""
    if isinstance(source, WavetableBank):
        return source.frames[0]
    if isinstance(source, np.ndarray):
        arr = source[0] if source.ndim == 2 and source.shape[0] > 0 else source
        return build_bandlimited_mipmaps(arr)

    if isinstance(source, str) and source.lower() in list_wavetables():
        return _load_builtin_oversampled(source)

    cand: Path | None = None
    if allow_filesystem:
        from vibewhl.core._hooks import get_asset_resolver_handlers

        resolve_asset, _, is_audit = get_asset_resolver_handlers()
        resolved_wt = resolve_asset(
            source,
            asset_type="wavetable",
            source_surface="WavetableSynth",
            must_exist=False,
        )
        if resolved_wt is not None and resolved_wt.is_file():
            cand = resolved_wt
        elif isinstance(source, str):
            # Try resolving against bundled sample library (e.g. "shapes/additive.wav")
            try:
                cand = resolve_sample(source).path
            except (FileNotFoundError, KeyError, ValueError):
                pass
        if cand is None and is_audit():
            from vibewhl.core._asset_resolver import looks_like_filesystem_path

            if looks_like_filesystem_path(source):
                return _load_builtin_oversampled("moog")
    elif isinstance(source, str):
        # Registry/bundled lookup only without probing arbitrary filesystem paths
        try:
            cand = resolve_sample(source).path
        except (FileNotFoundError, KeyError, ValueError):
            cand = None

    if cand is not None and cand.exists() and cand.is_file():
        frames = load_bank_frames_from_path(cand)
        return build_bandlimited_mipmaps(frames[0])

    if allow_filesystem and isinstance(source, str) and source.strip():
        try:
            return _load_builtin_oversampled(source)
        except (FileNotFoundError, KeyError, ValueError):
            pass

    from vibewhl.core.errors import AssetNotFoundError

    raise AssetNotFoundError(
        f"Wavetable '{source}' not found as a built-in mipmap, audio file, or bundled sample.",
        path=str(source),
        location="WavetableSynth",
    )


def _load_wavetable_bank(
    source: WavetableSource,
    *,
    allow_filesystem: bool = True,
    frame_size: int = 2048,
) -> WavetableBank:
    """Load any wavetable source (2D array, ``.wt``, multi-frame audio, or built-in) into a ``WavetableBank``."""
    if isinstance(source, WavetableBank):
        return source
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            if source.shape[0] < 1:
                raise ValueError("2D wavetable array must have at least 1 frame.")
            return WavetableBank(
                [build_bandlimited_mipmaps(source[i]) for i in range(source.shape[0])],
                name="custom_bank",
            )
        return WavetableBank([build_bandlimited_mipmaps(source)], name="custom")

    if isinstance(source, str) and source.lower() in list_wavetables():
        return WavetableBank(
            [_load_builtin_oversampled(source)],
            name=source.lower(),
            source_ref=source,
        )

    cand: Path | None = None
    if allow_filesystem:
        from vibewhl.core._hooks import get_asset_resolver_handlers

        resolve_asset, _, is_audit = get_asset_resolver_handlers()
        resolved_wt = resolve_asset(
            source,
            asset_type="wavetable",
            source_surface="WavetableSynth",
            must_exist=False,
        )
        if resolved_wt is not None and resolved_wt.is_file():
            cand = resolved_wt
        elif isinstance(source, str):
            try:
                cand = resolve_sample(source).path
            except (FileNotFoundError, KeyError, ValueError):
                pass
        if cand is None and is_audit():
            from vibewhl.core._asset_resolver import looks_like_filesystem_path

            if looks_like_filesystem_path(source):
                return WavetableBank(
                    [_load_builtin_oversampled("moog")],
                    name="audit_placeholder",
                    source_ref=str(source),
                )
    elif isinstance(source, str):
        try:
            cand = resolve_sample(source).path
        except (FileNotFoundError, KeyError, ValueError):
            cand = None

    if cand is not None and cand.exists() and cand.is_file():
        raw_frames = load_bank_frames_from_path(cand, frame_size=frame_size)
        return WavetableBank(
            [build_bandlimited_mipmaps(fr) for fr in raw_frames],
            name=cand.stem,
            source_ref=str(source),
        )

    if allow_filesystem and isinstance(source, str) and source.strip():
        try:
            return WavetableBank(
                [_load_builtin_oversampled(source)],
                name=source.lower(),
                source_ref=source,
            )
        except (FileNotFoundError, KeyError, ValueError):
            pass

    from vibewhl.core.errors import AssetNotFoundError

    raise AssetNotFoundError(
        f"Wavetable '{source}' not found as a built-in mipmap, audio file, or bundled sample.",
        path=str(source),
        location="WavetableSynth",
    )


def _select_mipmap(mipmaps: tuple[np.ndarray, ...], freq_hz: float) -> np.ndarray:
    """Pick the highest-harmonic bandlimited mipmap strictly below Nyquist for `freq_hz`."""
    safe_freq = max(15.0, float(freq_hz))
    if (
        len(mipmaps) == len(_MIPMAP_MAX_HARMONICS)
        and mipmaps[0].size == _OVERSAMPLED_TABLE_SIZE
        and mipmaps[-1].size == _OVERSAMPLED_TABLE_SIZE
    ):
        # Strict 20 kHz audible-band Nyquist guard keeps 2048-sample linear-interpolation
        # aliasing below -80 dBc from C4 to C8.
        max_allowed = int((SAMPLE_RATE * 0.4167) / safe_freq)
        chosen_idx = 0
        for idx, max_harm in enumerate(_MIPMAP_MAX_HARMONICS):
            if max_harm <= max_allowed:
                chosen_idx = idx
            else:
                break
        return mipmaps[chosen_idx]

    # Safe fallback for legacy variable-size mipmap tuples:
    # a table of size N can carry up to N/2 harmonics, so (N/2)*freq <= SR/2 -> N <= SR/freq.
    period = SAMPLE_RATE / safe_freq
    chosen = mipmaps[0]
    for tbl in mipmaps:
        if tbl.size <= period:
            chosen = tbl
        else:
            break
    return chosen


def _pad_cyclic_table(table: np.ndarray) -> np.ndarray:
    """Return an `n + 1` sample float32 cyclic copy with `table[0]` appended."""
    arr = np.asarray(table, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    padded = np.empty(arr.size + 1, dtype=np.float32)
    padded[:-1] = arr
    padded[-1] = arr[0]
    return padded


def _sample_table(
    table: np.ndarray,
    phase: np.ndarray,
    *,
    padded: bool = False,
) -> np.ndarray:
    """Linearly interpolate a periodic 1D wavetable at normalized phase in [0, 1)."""
    if padded:
        tbl = table
        n = tbl.size - 1
    else:
        tbl = _pad_cyclic_table(table)
        n = table.size

    pos = np.remainder(phase, 1.0)
    pos *= n
    floored = np.floor(pos)
    pos -= floored
    frac = pos.astype(np.float32)
    idx0 = floored.astype(np.int32)
    idx0[idx0 >= n] = 0

    s0 = tbl[idx0]
    idx0 += 1
    s1 = tbl[idx0]
    s1 -= s0
    s1 *= frac
    s1 += s0
    return s1


_sample_table._is_standard_periodic_linear = True  # type: ignore[attr-defined]


def _adsr_curve(
    note_n: int,
    voice_n: int,
    *,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float,
) -> np.ndarray:
    env = np.zeros(voice_n, dtype=np.float32)
    att_n = max(1, round(attack_s * SAMPLE_RATE))
    dec_n = max(1, round(decay_s * SAMPLE_RATE))
    rel_n = max(1, round(release_s * SAMPLE_RATE))
    gate_end = min(voice_n, max(1, note_n))
    a_end = min(gate_end, att_n)
    env[:a_end] = np.linspace(0.0, 1.0, a_end, dtype=np.float32)
    d_end = min(gate_end, a_end + dec_n)
    if d_end > a_end:
        env[a_end:d_end] = np.linspace(1.0, sustain, d_end - a_end, dtype=np.float32)
    if gate_end > d_end:
        env[d_end:gate_end] = sustain
    r_end = min(voice_n, gate_end + rel_n)
    if r_end > gate_end:
        start_v = float(env[gate_end - 1])
        env[gate_end:r_end] = np.linspace(
            start_v, 0.0, r_end - gate_end, dtype=np.float32
        )
    return env


def _apply_resonant_lowpass(
    stereo: np.ndarray,
    cutoff_curve_hz: np.ndarray,
    resonance_q: float,
) -> np.ndarray:
    """Apply resonant 2-pole low-pass filter with static or per-sample time-varying cutoff."""
    if cutoff_curve_hz.size == 0 or stereo.shape[1] == 0:
        return stereo
    if float(np.max(cutoff_curve_hz) - np.min(cutoff_curve_hz)) < 1.0:
        fc = float(cutoff_curve_hz[0])
        if fc >= SAMPLE_RATE * 0.44 and resonance_q <= 0.75:
            return stereo
        from scipy import signal

        sos = _rbj_lowpass_sos(fc, resonance_q, fc_min=30.0)
        return signal.sosfilt(sos, stereo, axis=1).astype(np.float32)

    n = stereo.shape[1]
    fc_curve = np.asarray(cutoff_curve_hz, dtype=np.float64).reshape(-1)
    if fc_curve.size < n:
        fc_curve = np.pad(fc_curve, (0, n - fc_curve.size), mode="edge")
    elif fc_curve.size > n:
        fc_curve = fc_curve[:n]
    fc_curve = np.clip(fc_curve, 30.0, SAMPLE_RATE * 0.45)
    q_val = float(np.clip(resonance_q, 0.5, 14.0))
    b0, b1, b2, a1, a2 = _rbj_section_coeffs(fc_curve, 0, q_val)
    stacked = (
        b0[np.newaxis, :],
        b1[np.newaxis, :],
        b2[np.newaxis, :],
        a1[np.newaxis, :],
        a2[np.newaxis, :],
    )
    return _timevarying_biquad_run(stereo, stacked).astype(np.float32)


class WavetableSynth(ExpressiveInstrumentMixin):
    """Polyphonic bandlimited wavetable synth with custom tables, filter ADSR, resonance, and LFO/automation."""

    def __init__(
        self,
        wavetable: WavetableSource = "moog",
        *,
        wavetable_b: WavetableSource | None = None,
        morph: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Dual-wavetable morph position",
            ),
        ] = 0.0,
        unison_detune_cents: Annotated[
            float, Param(unit="cents", description="Stereo unison detune spread")
        ] = 10.0,
        cutoff_hz: Annotated[
            float,
            Param(
                min=30.0,
                max=21600.0,
                unit="Hz",
                description="Resonant low-pass filter cutoff",
            ),
        ] = 4200.0,
        resonance: Annotated[
            float,
            Param(
                min=0.5, max=14.0, unit="Q", description="Low-pass filter resonance Q"
            ),
        ] = 0.707,
        env_amount: Annotated[
            float,
            Param(
                min=-20000.0,
                max=20000.0,
                unit="Hz",
                description="Filter envelope cutoff modulation depth",
            ),
        ] = 0.0,
        attack_s: Annotated[
            float, Param(min=0.0, unit="s", description="Amp envelope attack time")
        ] = 0.01,
        decay_s: Annotated[
            float, Param(min=0.0, unit="s", description="Amp envelope decay time")
        ] = 0.22,
        sustain: Annotated[
            float,
            Param(
                min=0.0, max=1.0, unit="ratio", description="Amp envelope sustain level"
            ),
        ] = 0.72,
        release_s: Annotated[
            float, Param(min=0.0, unit="s", description="Amp envelope release time")
        ] = 0.25,
        flt_attack_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope attack time"),
        ] = None,
        flt_decay_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope decay time"),
        ] = None,
        flt_sustain: Annotated[
            float | None,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Filter envelope sustain level",
            ),
        ] = None,
        flt_release_s: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Filter envelope release time"),
        ] = None,
        morph_mod: Any | None = None,
        cutoff_mod: Any | None = None,
        position: float | None = None,
        warp_mode: Annotated[
            str,
            Param(
                choices=(
                    "none",
                    "sync",
                    "bend_plus",
                    "bend_minus",
                    "pwm",
                    "fold",
                    "fm",
                ),
                description="Oscillator 1 phase warp mode",
            ),
        ] = "none",
        warp_amount: Annotated[
            float, Param(min=0.0, max=1.0, description="Oscillator 1 warp amount")
        ] = 0.0,
        unison_voices: Annotated[
            int, Param(min=1, max=8, unit="voices", description="Unison voice count")
        ] = 3,
        unison_spread: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Unison stereo spread"),
        ] = 0.8,
        osc2_wavetable: WavetableSource | None = None,
        osc2_level: Annotated[
            float, Param(min=0.0, max=1.0, description="Oscillator 2 mix level")
        ] = 0.0,
        osc2_semitones: Annotated[
            float,
            Param(
                min=-48.0,
                max=48.0,
                unit="semitones",
                description="Oscillator 2 pitch offset",
            ),
        ] = 0.0,
        osc2_detune_cents: Annotated[
            float,
            Param(
                min=-100.0,
                max=100.0,
                unit="cents",
                description="Oscillator 2 fine detune",
            ),
        ] = 0.0,
        osc2_position: Annotated[
            float,
            Param(min=0.0, max=1.0, description="Oscillator 2 wavetable position"),
        ] = 0.0,
        osc2_warp_mode: Annotated[
            str,
            Param(
                choices=(
                    "none",
                    "sync",
                    "bend_plus",
                    "bend_minus",
                    "pwm",
                    "fold",
                    "fm",
                ),
                description="Oscillator 2 phase warp mode",
            ),
        ] = "none",
        osc2_warp_amount: Annotated[
            float, Param(min=0.0, max=1.0, description="Oscillator 2 warp amount")
        ] = 0.0,
        sub_level: Annotated[
            float, Param(min=0.0, max=1.0, description="Sub oscillator mix level")
        ] = 0.0,
        sub_octave: Annotated[
            int,
            Param(min=-2, max=0, unit="octaves", description="Sub oscillator octave"),
        ] = -1,
        sub_waveform: Annotated[
            str,
            Param(
                choices=("sine", "tri", "square", "saw"),
                description="Sub oscillator waveform",
            ),
        ] = "sine",
        filter_mode: Annotated[
            str,
            Param(
                choices=("lp12", "lp24", "bp12", "hp12", "notch"),
                description="Filter topology mode",
            ),
        ] = "lp12",
        filter_drive: Annotated[
            float, Param(min=0.0, max=1.0, description="Filter input drive")
        ] = 0.0,
        lfo1_rate: Annotated[
            float, Param(min=0.01, max=40.0, unit="Hz", description="LFO 1 rate")
        ] = 2.0,
        lfo1_waveform: Annotated[
            str,
            Param(
                choices=("sine", "tri", "saw", "square", "s_h"),
                description="LFO 1 waveform",
            ),
        ] = "sine",
        lfo2_rate: Annotated[
            float, Param(min=0.01, max=40.0, unit="Hz", description="LFO 2 rate")
        ] = 0.5,
        lfo2_waveform: Annotated[
            str,
            Param(
                choices=("sine", "tri", "saw", "square", "s_h"),
                description="LFO 2 waveform",
            ),
        ] = "tri",
        mod_routes: Sequence[SynthModRoute | Mapping[str, Any]] | None = None,
        frame_size: Annotated[
            int,
            Param(
                min=64,
                max=16384,
                unit="samples",
                description="Wavetable frame size in samples",
            ),
        ] = 2048,
        voice_mode: str = "poly",
        glide_ms: float = 0.0,
    ) -> None:
        from vibewhl.instruments._voice_mod import validate_voice_mode

        has_b = wavetable_b is not None and not (
            isinstance(wavetable_b, str) and not wavetable_b.strip()
        )
        self.wavetable = (
            wavetable
            if isinstance(wavetable, str)
            else (wavetable.name if isinstance(wavetable, WavetableBank) else "custom")
        )
        self.wavetable_b = (
            wavetable_b
            if (isinstance(wavetable_b, str) and has_b)
            else (None if not has_b else "custom_b")
        )
        self._wavetable_source: str | None = (
            str(wavetable)
            if isinstance(wavetable, (str, Path))
            else (
                wavetable.source_ref if isinstance(wavetable, WavetableBank) else None
            )
        )
        self._wavetable_b_source: str | None = (
            str(wavetable_b)
            if (has_b and isinstance(wavetable_b, (str, Path)))
            else None
        )
        eff_pos = float(np.clip(position if position is not None else morph, 0.0, 1.0))
        self.morph = eff_pos
        self.position = eff_pos
        self.unison_detune_cents = float(unison_detune_cents)
        self.unison_voices = max(1, min(8, int(unison_voices)))
        self.unison_spread = float(np.clip(unison_spread, 0.0, 1.0))

        self.warp_mode = str(warp_mode).strip().lower()
        if self.warp_mode not in VALID_WARP_MODES:
            raise ValueError(
                f"Unsupported warp_mode '{self.warp_mode}'. Valid: {VALID_WARP_MODES}"
            )
        self.warp_amount = float(np.clip(warp_amount, 0.0, 1.0))

        self.osc2_wavetable = (
            osc2_wavetable
            if isinstance(osc2_wavetable, str)
            else (
                osc2_wavetable.name
                if isinstance(osc2_wavetable, WavetableBank)
                else ("custom_osc2" if osc2_wavetable is not None else None)
            )
        )
        self._osc2_wavetable_source: str | None = (
            str(osc2_wavetable)
            if isinstance(osc2_wavetable, (str, Path))
            else (
                osc2_wavetable.source_ref
                if isinstance(osc2_wavetable, WavetableBank)
                else None
            )
        )
        self.osc2_level = float(np.clip(osc2_level, 0.0, 1.5))
        self.osc2_semitones = float(osc2_semitones)
        self.osc2_detune_cents = float(osc2_detune_cents)
        self.osc2_position = float(np.clip(osc2_position, 0.0, 1.0))
        self.osc2_warp_mode = str(osc2_warp_mode).strip().lower()
        if self.osc2_warp_mode not in VALID_WARP_MODES:
            raise ValueError(
                f"Unsupported osc2_warp_mode '{self.osc2_warp_mode}'. Valid: {VALID_WARP_MODES}"
            )
        self.osc2_warp_amount = float(np.clip(osc2_warp_amount, 0.0, 1.0))

        self.sub_level = float(np.clip(sub_level, 0.0, 1.5))
        self.sub_octave = int(np.clip(sub_octave, -2, 0))
        self.sub_waveform = str(sub_waveform).strip().lower()
        if self.sub_waveform not in VALID_SUB_WAVEFORMS:
            raise ValueError(
                f"Unsupported sub_waveform '{self.sub_waveform}'. Valid: {VALID_SUB_WAVEFORMS}"
            )

        self.filter_mode = str(filter_mode).strip().lower()
        if self.filter_mode not in VALID_WT_FILTER_MODES:
            raise ValueError(
                f"Unsupported filter_mode '{self.filter_mode}'. Valid: {VALID_WT_FILTER_MODES}"
            )
        self.filter_drive = float(np.clip(filter_drive, 0.0, 1.0))
        self.lfo1_rate = max(0.01, float(lfo1_rate))
        self.lfo1_waveform = str(lfo1_waveform).strip().lower()
        self.lfo2_rate = max(0.01, float(lfo2_rate))
        self.lfo2_waveform = str(lfo2_waveform).strip().lower()
        for wf in (self.lfo1_waveform, self.lfo2_waveform):
            if wf not in VALID_WT_LFO_WAVEFORMS:
                raise ValueError(
                    f"Unsupported LFO waveform '{wf}'. Valid: {VALID_WT_LFO_WAVEFORMS}"
                )

        self.mod_routes: tuple[SynthModRoute, ...] = self._parse_mod_routes(mod_routes)
        self.frame_size = max(64, int(frame_size))
        self.voice_mode = validate_voice_mode(voice_mode)
        self.glide_ms = max(0.0, float(glide_ms))

        self.cutoff_hz = float(cutoff_hz)
        self.resonance = float(np.clip(resonance, 0.5, 14.0))
        self.env_amount = float(env_amount)
        self.attack_s = float(attack_s)
        self.decay_s = float(decay_s)
        self.sustain = float(sustain)
        self.release_s = float(release_s)
        self.flt_attack_s = (
            self.attack_s if flt_attack_s is None else float(flt_attack_s)
        )
        self.flt_decay_s = self.decay_s if flt_decay_s is None else float(flt_decay_s)
        self.flt_sustain = self.sustain if flt_sustain is None else float(flt_sustain)
        self.flt_release_s = (
            self.release_s if flt_release_s is None else float(flt_release_s)
        )
        self.morph_mod = morph_mod
        self.cutoff_mod = cutoff_mod

        self._bank_a: WavetableBank = _load_wavetable_bank(
            wavetable, frame_size=self.frame_size
        )
        self._mipmaps_a = self._bank_a.frames[0]
        self._mipmaps_b = (
            _load_wavetable_source(wavetable_b)
            if has_b and wavetable_b is not None
            else None
        )
        self._bank_osc2: WavetableBank | None = (
            _load_wavetable_bank(osc2_wavetable, frame_size=self.frame_size)
            if osc2_wavetable is not None
            else None
        )
        self._padded_mipmaps_a: dict[int, np.ndarray] = {
            id(tbl): _pad_cyclic_table(tbl) for tbl in self._mipmaps_a
        }
        self._padded_mipmaps_b: dict[int, np.ndarray] | None = (
            {id(tbl): _pad_cyclic_table(tbl) for tbl in self._mipmaps_b}
            if self._mipmaps_b is not None
            else None
        )

    @staticmethod
    def _parse_mod_routes(
        routes: Sequence[SynthModRoute | Mapping[str, Any]] | None,
    ) -> tuple[SynthModRoute, ...]:
        if not routes:
            return ()
        out: list[SynthModRoute] = []
        for item in routes:
            if isinstance(item, SynthModRoute):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(
                    SynthModRoute(
                        source=str(item["source"]).strip().lower(),
                        target=str(item["target"]).strip().lower(),
                        amount=float(item.get("amount", 0.0)),
                        via=(
                            str(item["via"]).strip().lower()
                            if item.get("via") is not None
                            else None
                        ),
                    )
                )
            else:
                raise TypeError(
                    f"WavetableSynth mod_routes entries must be SynthModRoute or dict, got {type(item).__name__}"
                )
        return tuple(out)

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for WavetableSynth."""
        return {
            "wavetable": (
                str(self.wavetable)
                if isinstance(self.wavetable, (str, Path))
                else type(self.wavetable).__name__
            ),
            "wavetable_b": (
                str(self.wavetable_b)
                if isinstance(self.wavetable_b, (str, Path))
                else (
                    type(self.wavetable_b).__name__
                    if self.wavetable_b is not None
                    else None
                )
            ),
            "morph": float(self.morph),
            "position": float(self.position),
            "num_frames": int(self._bank_a.num_frames),
            "warp_mode": self.warp_mode,
            "warp_amount": float(self.warp_amount),
            "unison_voices": int(self.unison_voices),
            "unison_detune_cents": float(self.unison_detune_cents),
            "unison_spread": float(self.unison_spread),
            "osc2_wavetable": self.osc2_wavetable,
            "osc2_level": float(self.osc2_level),
            "osc2_semitones": float(self.osc2_semitones),
            "osc2_position": float(self.osc2_position),
            "sub_level": float(self.sub_level),
            "sub_octave": int(self.sub_octave),
            "sub_waveform": self.sub_waveform,
            "filter_mode": self.filter_mode,
            "filter_drive": float(self.filter_drive),
            "cutoff_hz": float(self.cutoff_hz),
            "resonance": float(self.resonance),
            "env_amount": float(self.env_amount),
            "attack_s": float(self.attack_s),
            "decay_s": float(self.decay_s),
            "sustain": float(self.sustain),
            "release_s": float(self.release_s),
            "flt_attack_s": float(self.flt_attack_s),
            "flt_decay_s": float(self.flt_decay_s),
            "flt_sustain": float(self.flt_sustain),
            "flt_release_s": float(self.flt_release_s),
            "lfo1_rate": float(self.lfo1_rate),
            "lfo1_waveform": self.lfo1_waveform,
            "lfo2_rate": float(self.lfo2_rate),
            "lfo2_waveform": self.lfo2_waveform,
            "mod_route_count": len(self.mod_routes),
            "has_morph_mod": self.morph_mod is not None,
            "has_cutoff_mod": self.cutoff_mod is not None,
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
        }

    def supported_note_expressions(self) -> frozenset[str]:
        return frozenset(
            {"pitch_bend", "timbre", "pressure", "vibrato", "pan", "fine_pitch"}
        )

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "morph": ParameterSpec("morph", 0.0, min_value=0.0, max_value=1.0),
            "position": ParameterSpec("position", 0.0, min_value=0.0, max_value=1.0),
            "warp_amount": ParameterSpec(
                "warp_amount", 0.0, min_value=0.0, max_value=1.0
            ),
            "osc2_level": ParameterSpec(
                "osc2_level", 0.0, min_value=0.0, max_value=1.5
            ),
            "osc2_position": ParameterSpec(
                "osc2_position", 0.0, min_value=0.0, max_value=1.0
            ),
            "sub_level": ParameterSpec("sub_level", 0.0, min_value=0.0, max_value=1.5),
            "filter_drive": ParameterSpec(
                "filter_drive", 0.0, min_value=0.0, max_value=1.0
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                4200.0,
                min_value=30.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                "resonance", 0.707, min_value=0.5, max_value=14.0
            ),
            "unison_detune_cents": ParameterSpec(
                "unison_detune_cents", 10.0, min_value=0.0, max_value=None, unit="cents"
            ),
            "env_amount": ParameterSpec(
                "env_amount", 0.0, min_value=None, max_value=None
            ),
            "attack_s": ParameterSpec(
                "attack_s", 0.01, min_value=0.0, max_value=None, unit="s"
            ),
            "decay_s": ParameterSpec(
                "decay_s", 0.22, min_value=0.0, max_value=None, unit="s"
            ),
            "sustain": ParameterSpec("sustain", 0.72, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec(
                "release_s", 0.25, min_value=0.0, max_value=None, unit="s"
            ),
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "morph": ParameterSpec("morph", self.morph, min_value=0.0, max_value=1.0),
            "position": ParameterSpec(
                "position", self.position, min_value=0.0, max_value=1.0
            ),
            "warp_amount": ParameterSpec(
                "warp_amount", self.warp_amount, min_value=0.0, max_value=1.0
            ),
            "osc2_level": ParameterSpec(
                "osc2_level", self.osc2_level, min_value=0.0, max_value=1.5
            ),
            "osc2_position": ParameterSpec(
                "osc2_position", self.osc2_position, min_value=0.0, max_value=1.0
            ),
            "sub_level": ParameterSpec(
                "sub_level", self.sub_level, min_value=0.0, max_value=1.5
            ),
            "filter_drive": ParameterSpec(
                "filter_drive", self.filter_drive, min_value=0.0, max_value=1.0
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                self.cutoff_hz,
                min_value=30.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                "resonance", self.resonance, min_value=0.5, max_value=14.0
            ),
            "unison_detune_cents": ParameterSpec(
                "unison_detune_cents",
                self.unison_detune_cents,
                min_value=0.0,
                max_value=None,
                unit="cents",
            ),
            "env_amount": ParameterSpec(
                "env_amount", self.env_amount, min_value=None, max_value=None
            ),
            "attack_s": ParameterSpec(
                "attack_s", self.attack_s, min_value=0.0, max_value=None, unit="s"
            ),
            "decay_s": ParameterSpec(
                "decay_s", self.decay_s, min_value=0.0, max_value=None, unit="s"
            ),
            "sustain": ParameterSpec(
                "sustain", self.sustain, min_value=0.0, max_value=1.0
            ),
            "release_s": ParameterSpec(
                "release_s", self.release_s, min_value=0.0, max_value=None, unit="s"
            ),
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this WavetableSynth configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        params: dict[str, Any] = {
            "morph": self.morph,
            "position": self.position,
            "warp_mode": self.warp_mode,
            "warp_amount": self.warp_amount,
            "unison_voices": self.unison_voices,
            "unison_detune_cents": self.unison_detune_cents,
            "unison_spread": self.unison_spread,
            "osc2_level": self.osc2_level,
            "osc2_semitones": self.osc2_semitones,
            "osc2_detune_cents": self.osc2_detune_cents,
            "osc2_position": self.osc2_position,
            "osc2_warp_mode": self.osc2_warp_mode,
            "osc2_warp_amount": self.osc2_warp_amount,
            "sub_level": self.sub_level,
            "sub_octave": self.sub_octave,
            "sub_waveform": self.sub_waveform,
            "filter_mode": self.filter_mode,
            "filter_drive": self.filter_drive,
            "cutoff_hz": self.cutoff_hz,
            "resonance": self.resonance,
            "env_amount": self.env_amount,
            "attack_s": self.attack_s,
            "decay_s": self.decay_s,
            "sustain": self.sustain,
            "release_s": self.release_s,
            "flt_attack_s": self.flt_attack_s,
            "flt_decay_s": self.flt_decay_s,
            "flt_sustain": self.flt_sustain,
            "flt_release_s": self.flt_release_s,
            "lfo1_rate": self.lfo1_rate,
            "lfo1_waveform": self.lfo1_waveform,
            "lfo2_rate": self.lfo2_rate,
            "lfo2_waveform": self.lfo2_waveform,
            "frame_size": self.frame_size,
            "voice_mode": self.voice_mode,
            "glide_ms": self.glide_ms,
        }
        if self.mod_routes:
            params["mod_routes"] = [
                {
                    "source": r.source,
                    "target": r.target,
                    "amount": float(r.amount),
                    **({"via": r.via} if r.via is not None else {}),
                }
                for r in self.mod_routes
            ]
        if self._wavetable_b_source is not None:
            params["wavetable_b"] = self._wavetable_b_source
        if self._osc2_wavetable_source is not None:
            params["osc2_wavetable"] = self._osc2_wavetable_source
        return Preset(
            name=name or f"wavetable_{self.wavetable}",
            kind="wavetable",
            tags=list(tags or []),
            instrument=self._wavetable_source or self.wavetable,
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> WavetableSynth:
        """Reconstruct a ``WavetableSynth`` from a ``Preset`` preserving all engine settings."""
        from vibewhl.instruments._preset_validation import (
            _validate_preset_paths,
            _validate_preset_source,
        )

        _validate_preset_paths(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        raw_a = preset.instrument or "moog"
        validated_a, is_bundled_a = _validate_preset_source(
            raw_a,
            kind=preset.kind,
            preset_name=preset.name,
            field_name="instrument",
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        params = dict(preset.params)
        raw_b = params.pop("wavetable_b", None)
        has_b = raw_b is not None and not (isinstance(raw_b, str) and not raw_b.strip())
        validated_b: str | None = None
        is_bundled_b = False
        if has_b:
            validated_b, is_bundled_b = _validate_preset_source(
                str(raw_b),
                kind=preset.kind,
                preset_name=preset.name,
                field_name="params.wavetable_b",
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
            )

        raw_osc2 = params.pop("osc2_wavetable", None)
        has_osc2 = raw_osc2 is not None and not (
            isinstance(raw_osc2, str) and not raw_osc2.strip()
        )
        validated_osc2: str | None = None
        is_bundled_osc2 = False
        if has_osc2:
            validated_osc2, is_bundled_osc2 = _validate_preset_source(
                str(raw_osc2),
                kind=preset.kind,
                preset_name=preset.name,
                field_name="params.osc2_wavetable",
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
            )

        fsize = int(params.get("frame_size", 2048))
        bank_a = _load_wavetable_bank(
            validated_a, allow_filesystem=not is_bundled_a, frame_size=fsize
        )
        mipmaps_b = (
            _load_wavetable_source(validated_b, allow_filesystem=not is_bundled_b)
            if validated_b is not None
            else None
        )
        bank_osc2 = (
            _load_wavetable_bank(
                validated_osc2, allow_filesystem=not is_bundled_osc2, frame_size=fsize
            )
            if validated_osc2 is not None
            else None
        )
        inst = cls("moog", **params)
        inst.wavetable = validated_a
        inst._wavetable_source = validated_a
        inst._bank_a = bank_a
        inst._mipmaps_a = bank_a.frames[0]
        inst._padded_mipmaps_a = {
            id(tbl): _pad_cyclic_table(tbl) for tbl in inst._mipmaps_a
        }
        if validated_b is not None:
            inst.wavetable_b = validated_b
            inst._wavetable_b_source = validated_b
            inst._mipmaps_b = mipmaps_b
            inst._padded_mipmaps_b = (
                {id(tbl): _pad_cyclic_table(tbl) for tbl in mipmaps_b}
                if mipmaps_b is not None
                else None
            )
        if validated_osc2 is not None and bank_osc2 is not None:
            inst.osc2_wavetable = validated_osc2
            inst._osc2_wavetable_source = validated_osc2
            inst._bank_osc2 = bank_osc2
        return inst

    def _render_voice(
        self,
        freq_hz: float,
        note_n: int,
        voice_n: int,
        *,
        morph_curve: np.ndarray | None = None,
        cutoff_curve: np.ndarray | None = None,
        pb_semis_curve: np.ndarray | None = None,
        velocity: float = 1.0,
        pitch_midi: int = 60,
        cc1_curve: np.ndarray | None = None,
        cc74_curve: np.ndarray | None = None,
        cc11_curve: np.ndarray | None = None,
        warp_curve: np.ndarray | None = None,
        osc2_pos_curve: np.ndarray | None = None,
        osc2_lvl_curve: np.ndarray | None = None,
        sub_lvl_curve: np.ndarray | None = None,
        drive_curve: np.ndarray | None = None,
        pressure_curve: np.ndarray | None = None,
        timbre_curve: np.ndarray | None = None,
    ) -> np.ndarray:
        amp_env = _adsr_curve(
            note_n,
            voice_n,
            attack_s=self.attack_s,
            decay_s=self.decay_s,
            sustain=self.sustain,
            release_s=self.release_s,
        )
        need_flt_env = abs(self.env_amount) > 1e-4 or any(
            r.source == "filter_env" or r.via == "filter_env" for r in self.mod_routes
        )
        flt_env = (
            _adsr_curve(
                note_n,
                voice_n,
                attack_s=self.flt_attack_s,
                decay_s=self.flt_decay_s,
                sustain=self.flt_sustain,
                release_s=self.flt_release_s,
            )
            if need_flt_env
            else None
        )

        # Evaluate SynthModRoute modulation matrix if configured
        mod_offsets: dict[str, np.ndarray] = {}
        if self.mod_routes:
            lfo1 = (
                eval_lfo_curve(self.lfo1_waveform, self.lfo1_rate, voice_n)
                if any(r.source == "lfo1" or r.via == "lfo1" for r in self.mod_routes)
                else None
            )
            lfo2 = (
                eval_lfo_curve(self.lfo2_waveform, self.lfo2_rate, voice_n)
                if any(r.source == "lfo2" or r.via == "lfo2" for r in self.mod_routes)
                else None
            )
            keytrack_val = float(np.clip((pitch_midi - 60.0) / 36.0, -1.0, 1.0))

            def _src_arr(name: str) -> np.ndarray:
                if name == "lfo1" and lfo1 is not None:
                    return lfo1
                if name == "lfo2" and lfo2 is not None:
                    return lfo2
                if name == "amp_env":
                    return amp_env
                if name == "filter_env" and flt_env is not None:
                    return flt_env
                if name in ("vel", "velocity"):
                    return np.full(voice_n, float(velocity), dtype=np.float32)
                if name in ("key", "keytrack"):
                    return np.full(voice_n, keytrack_val, dtype=np.float32)
                if name == "cc1" and cc1_curve is not None:
                    return cc1_curve
                if name == "cc74" and cc74_curve is not None:
                    return cc74_curve
                if name == "cc11" and cc11_curve is not None:
                    return cc11_curve
                if name in ("pressure", "aftertouch") and pressure_curve is not None:
                    return pressure_curve[:voice_n].astype(np.float32, copy=False)
                if name in ("timbre", "slide") and timbre_curve is not None:
                    return (
                        timbre_curve[:voice_n].astype(np.float32, copy=False) * 2.0
                        - 1.0
                    )
                return np.zeros(voice_n, dtype=np.float32)

            for route in self.mod_routes:
                if abs(route.amount) <= 1e-9:
                    continue
                val = _src_arr(route.source) * np.float32(route.amount)
                if route.via is not None:
                    val = val * _src_arr(route.via)
                tgt = route.target
                if tgt == "morph":
                    tgt = "position"
                elif tgt == "cutoff":
                    tgt = "cutoff_hz"
                if tgt in mod_offsets:
                    mod_offsets[tgt] = mod_offsets[tgt] + val
                else:
                    mod_offsets[tgt] = val.copy()

        # Effective pitch bend (including pitch modulation routes)
        eff_pb = pb_semis_curve
        if "pitch" in mod_offsets:
            p_mod = mod_offsets["pitch"] * np.float32(12.0)
            eff_pb = p_mod if eff_pb is None else (eff_pb + p_mod)

        # Effective position / morph and warp
        m_arr: np.ndarray | float = (
            np.clip(morph_curve, 0.0, 1.0).astype(np.float32)
            if morph_curve is not None
            else self.position
        )
        if "position" in mod_offsets:
            m_arr = np.clip(
                (
                    m_arr
                    if isinstance(m_arr, np.ndarray)
                    else np.full(voice_n, float(m_arr), dtype=np.float32)
                )
                + mod_offsets["position"],
                0.0,
                1.0,
            ).astype(np.float32)

        w_arr: np.ndarray | float = (
            np.clip(warp_curve, 0.0, 1.0).astype(np.float32)
            if warp_curve is not None
            else self.warp_amount
        )
        if "warp_amount" in mod_offsets:
            w_arr = np.clip(
                (
                    w_arr
                    if isinstance(w_arr, np.ndarray)
                    else np.full(voice_n, float(w_arr), dtype=np.float32)
                )
                + mod_offsets["warp_amount"],
                0.0,
                1.0,
            ).astype(np.float32)

        det = float(2.0 ** (self.unison_detune_cents / 1200.0))
        unison_max = max(det, 1.0 / det)
        has_pb = (
            eff_pb is not None
            and eff_pb.size > 0
            and float(np.max(np.abs(eff_pb))) > 1e-4
        )
        if has_pb:
            assert eff_pb is not None
            f_inst = freq_hz * np.power(2.0, eff_pb.astype(np.float64) / 12.0)
            max_freq_hz = float(np.max(f_inst)) * unison_max
            base_phase = np.cumsum(f_inst / SAMPLE_RATE)
        else:
            f_inst = None
            max_freq_hz = freq_hz * unison_max
            t = np.arange(voice_n, dtype=np.float64) / SAMPLE_RATE
            base_phase = freq_hz * t

        def _peak_warp_amt(amt: np.ndarray | float) -> float:
            if isinstance(amt, np.ndarray):
                return float(np.max(amt)) if amt.size > 0 else 0.0
            return float(amt)

        def _upsample_1d(arr: np.ndarray, factor: int) -> np.ndarray:
            n_in = arr.size
            if factor <= 1:
                return arr
            if n_in <= 1:
                return np.repeat(arr, factor)
            # Linearly extrapolate one extra point at the end so all factor sub-samples
            # advance smoothly without flat end clamping.
            last_step = arr[-1] - arr[-2]
            arr_ext = np.empty(n_in + 1, dtype=np.float64)
            arr_ext[:n_in] = arr
            arr_ext[n_in] = arr[-1] + last_step
            x_in = np.arange(n_in + 1, dtype=np.float64)
            x_os = np.arange(n_in * factor, dtype=np.float64) / float(factor)
            out = np.interp(x_os, x_in, arr_ext)
            return out.astype(arr.dtype, copy=False)

        def _render_warped_osc(
            ph: np.ndarray,
            *,
            base_freq_hz: float,
            warp_mode: str,
            warp_amt: np.ndarray | float,
            pos_val: np.ndarray | float,
            bank: WavetableBank,
            mipmaps_a: tuple[np.ndarray, ...] | None = None,
            padded_mipmaps_a: dict[int, np.ndarray] | None = None,
            mipmaps_b: tuple[np.ndarray, ...] | None = None,
            padded_mipmaps_b: dict[int, np.ndarray] | None = None,
        ) -> np.ndarray:
            peak_amt = _peak_warp_amt(warp_amt)
            os_factor = (
                select_warp_oversample(base_freq_hz, warp_mode, peak_amt)
                if voice_n >= 8
                else 1
            )
            eff_mult = (
                warp_rate_multiplier(warp_mode, peak_amt) if os_factor > 1 else 1.0
            )
            mipmap_freq = base_freq_hz * eff_mult

            def _eval(
                eval_ph: np.ndarray,
                eval_w: np.ndarray | float,
                eval_pos: np.ndarray | float,
            ) -> np.ndarray:
                w_ph = apply_phase_warp(eval_ph, warp_mode, eval_w)
                if bank.num_frames > 1 or mipmaps_a is None:
                    sig = bank.sample_at(
                        w_ph, mipmap_freq, eval_pos, _select_mipmap, _sample_table
                    )
                else:
                    tbl_a = _select_mipmap(mipmaps_a, mipmap_freq)
                    padded_a = (
                        padded_mipmaps_a.get(id(tbl_a))
                        if padded_mipmaps_a is not None
                        else None
                    )
                    if padded_a is None:
                        padded_a = _pad_cyclic_table(tbl_a)
                    sig = _sample_table(padded_a, w_ph, padded=True)
                    if mipmaps_b is not None and (
                        isinstance(eval_pos, np.ndarray) or eval_pos > 1e-4
                    ):
                        tbl_b = _select_mipmap(mipmaps_b, mipmap_freq)
                        padded_b_local = (
                            padded_mipmaps_b.get(id(tbl_b))
                            if padded_mipmaps_b is not None
                            else None
                        )
                        if padded_b_local is None:
                            padded_b_local = _pad_cyclic_table(tbl_b)
                        sig = (
                            sig * (1.0 - eval_pos)
                            + _sample_table(padded_b_local, w_ph, padded=True)
                            * eval_pos
                        )
                return apply_post_wave_warp(sig, warp_mode, eval_w, phase=eval_ph)

            if os_factor <= 1:
                return _eval(ph, warp_amt, pos_val)

            import soxr

            ph_os = _upsample_1d(ph, os_factor)
            w_os: np.ndarray | float = (
                _upsample_1d(warp_amt, os_factor)
                if isinstance(warp_amt, np.ndarray)
                else warp_amt
            )
            pos_os: np.ndarray | float = (
                _upsample_1d(pos_val, os_factor)
                if isinstance(pos_val, np.ndarray)
                else pos_val
            )
            sig_os = _eval(ph_os, w_os, pos_os)
            down = soxr.resample(
                np.ascontiguousarray(sig_os, dtype=np.float32),
                SAMPLE_RATE * os_factor,
                SAMPLE_RATE,
                quality="HQ",
            )
            if down.size >= voice_n:
                return down[:voice_n].astype(np.float32, copy=False)
            return np.pad(down, (0, voice_n - down.size)).astype(np.float32)

        def _osc1(ph: np.ndarray) -> np.ndarray:
            return _render_warped_osc(
                ph,
                base_freq_hz=max_freq_hz,
                warp_mode=self.warp_mode,
                warp_amt=w_arr,
                pos_val=m_arr,
                bank=self._bank_a,
                mipmaps_a=self._mipmaps_a,
                padded_mipmaps_a=self._padded_mipmaps_a,
                mipmaps_b=self._mipmaps_b,
                padded_mipmaps_b=self._padded_mipmaps_b,
            )

        if self.unison_voices == 3 and abs(self.unison_spread - 0.8) <= 1e-6:
            if has_pb and f_inst is not None:
                l_det_phase = np.cumsum((f_inst / det) / SAMPLE_RATE)
                r_det_phase = np.cumsum((f_inst * det) / SAMPLE_RATE)
            else:
                t_u = np.arange(voice_n, dtype=np.float64) / SAMPLE_RATE
                l_det_phase = (freq_hz / det) * t_u
                r_det_phase = (freq_hz * det) * t_u
            center = 0.6 * _osc1(base_phase)
            left = center + 0.4 * _osc1(l_det_phase)
            right = center + 0.4 * _osc1(r_det_phase)
        elif self.unison_voices == 1:
            mono_u = _osc1(base_phase)
            left = mono_u
            right = mono_u.copy()
        else:
            left = np.zeros(voice_n, dtype=np.float32)
            right = np.zeros(voice_n, dtype=np.float32)
            n_u = self.unison_voices
            norm_u = 1.0 / float(np.sqrt(n_u))
            t_u = np.arange(voice_n, dtype=np.float64) / SAMPLE_RATE
            for ui in range(n_u):
                frac = (2.0 * ui / float(n_u - 1)) - 1.0  # [-1, +1]
                u_det = float(2.0 ** ((frac * self.unison_detune_cents) / 1200.0))
                if has_pb and f_inst is not None:
                    u_ph = np.cumsum((f_inst * u_det) / SAMPLE_RATE)
                else:
                    u_ph = (freq_hz * u_det) * t_u
                sig_u = _osc1(u_ph) * np.float32(norm_u)
                pan_u = frac * self.unison_spread
                ang = (pan_u + 1.0) * (np.pi * 0.25)
                left += sig_u * np.float32(np.cos(ang))
                right += sig_u * np.float32(np.sin(ang))

        # Optional Oscillator 2
        osc2_lvl: np.ndarray | float = (
            osc2_lvl_curve if osc2_lvl_curve is not None else self.osc2_level
        )
        if "osc2_level" in mod_offsets:
            osc2_lvl = np.clip(
                (
                    osc2_lvl
                    if isinstance(osc2_lvl, np.ndarray)
                    else np.full(voice_n, float(osc2_lvl), dtype=np.float32)
                )
                + mod_offsets["osc2_level"],
                0.0,
                1.5,
            ).astype(np.float32)
        has_osc2_lvl = (
            isinstance(osc2_lvl, np.ndarray) and float(np.max(osc2_lvl)) > 1e-5
        ) or (not isinstance(osc2_lvl, np.ndarray) and float(osc2_lvl) > 1e-5)
        if has_osc2_lvl:
            bank2 = self._bank_osc2 if self._bank_osc2 is not None else self._bank_a
            o2_mult = float(
                2.0 ** ((self.osc2_semitones + self.osc2_detune_cents / 100.0) / 12.0)
            )
            o2_phase = base_phase * o2_mult
            o2_pos: np.ndarray | float = (
                osc2_pos_curve if osc2_pos_curve is not None else self.osc2_position
            )
            if "osc2_position" in mod_offsets:
                o2_pos = np.clip(
                    (
                        o2_pos
                        if isinstance(o2_pos, np.ndarray)
                        else np.full(voice_n, float(o2_pos), dtype=np.float32)
                    )
                    + mod_offsets["osc2_position"],
                    0.0,
                    1.0,
                ).astype(np.float32)
            o2_sig = _render_warped_osc(
                o2_phase,
                base_freq_hz=max_freq_hz * o2_mult,
                warp_mode=self.osc2_warp_mode,
                warp_amt=self.osc2_warp_amount,
                pos_val=o2_pos,
                bank=bank2,
            )
            o2_scaled = (o2_sig * osc2_lvl).astype(np.float32)
            left = left + o2_scaled
            right = right + o2_scaled

        # Optional Sub Oscillator
        sub_lvl: np.ndarray | float = (
            sub_lvl_curve if sub_lvl_curve is not None else self.sub_level
        )
        if "sub_level" in mod_offsets:
            sub_lvl = np.clip(
                (
                    sub_lvl
                    if isinstance(sub_lvl, np.ndarray)
                    else np.full(voice_n, float(sub_lvl), dtype=np.float32)
                )
                + mod_offsets["sub_level"],
                0.0,
                1.5,
            ).astype(np.float32)
        has_sub_lvl = (
            isinstance(sub_lvl, np.ndarray) and float(np.max(sub_lvl)) > 1e-5
        ) or (not isinstance(sub_lvl, np.ndarray) and float(sub_lvl) > 1e-5)
        if has_sub_lvl:
            sub_sig = (
                render_sub_osc(
                    base_phase,
                    self.sub_waveform,
                    self.sub_octave,
                    max_freq_hz=max_freq_hz,
                )
                * sub_lvl
            ).astype(np.float32)
            left = left + sub_sig
            right = right + sub_sig

        stereo_raw = np.vstack([left, right]).astype(np.float32)
        # Causal 10 Hz DC blocker removes asymmetric warp DC before amp_env gating.
        if stereo_raw.shape[1] >= 4:
            from scipy import signal

            sos_dc = signal.butter(
                1, 10.0, btype="highpass", fs=SAMPLE_RATE, output="sos"
            )
            stereo_raw = signal.sosfilt(
                sos_dc, stereo_raw.astype(np.float64), axis=1
            ).astype(np.float32)

        amp_mult = amp_env.copy()
        if "amp" in mod_offsets:
            amp_mult = np.clip(amp_mult * (1.0 + mod_offsets["amp"]), 0.0, 2.0).astype(
                np.float32
            )
        stereo = stereo_raw * amp_mult[np.newaxis, :]

        # Compute base + modulated + filter-envelope cutoff curve
        if cutoff_curve is not None:
            fc_arr = cutoff_curve.astype(np.float64).copy()
        else:
            fc_arr = np.full(voice_n, self.cutoff_hz, dtype=np.float64)

        if abs(self.env_amount) > 1e-4 and flt_env is not None:
            flt_e64 = flt_env.astype(np.float64)
            if abs(self.env_amount) <= 10.0:
                fc_arr = fc_arr * np.power(2.0, self.env_amount * flt_e64)
            else:
                fc_arr = fc_arr + self.env_amount * flt_e64

        if "cutoff_hz" in mod_offsets:
            fc_arr = fc_arr * np.power(
                2.0, mod_offsets["cutoff_hz"].astype(np.float64) * 4.0
            )

        fc_arr = np.clip(fc_arr, 30.0, SAMPLE_RATE * 0.45)
        eff_res = self.resonance
        if "resonance" in mod_offsets:
            eff_res = float(
                np.clip(
                    self.resonance + float(np.mean(mod_offsets["resonance"])) * 6.0,
                    0.5,
                    14.0,
                )
            )
        eff_drive = (
            float(np.mean(drive_curve))
            if drive_curve is not None
            else self.filter_drive
        )
        if self.filter_mode == "lp12" and eff_drive <= 1e-4:
            stereo = _apply_resonant_lowpass(stereo, fc_arr, eff_res)
        else:
            stereo = apply_multimode_filter(
                stereo, fc_arr, eff_res, mode=self.filter_mode, drive=eff_drive
            )
        return stereo * 0.45

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[Any] | None = None,
        polytouch_events: Sequence[Any] | None = None,
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        """Render polyphonic `NoteEvent`s using bandlimited mipmap wavetables."""
        tl = timeline or Timeline()

        ch_cc_map: dict[int, list[CCEvent]] = {}
        ch_sustain_downs: dict[int, list[float]] = {}
        ch_sustain_ups: dict[int, list[float]] = {}
        if cc_events:
            for c in cc_events:
                ch_cc_map.setdefault(int(c.channel), []).append(c)
            for ch, evs in ch_cc_map.items():
                ch_sustain_downs[ch] = sorted(
                    tl.beats_to_seconds(c.beat)
                    for c in evs
                    if c.controller == 64 and c.value >= 64
                )
                ch_sustain_ups[ch] = sorted(
                    tl.beats_to_seconds(c.beat)
                    for c in evs
                    if c.controller == 64 and c.value < 64
                )

        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            max_end_s = 0.0
            for n in notes:
                ch = int(n.channel)
                n_start_s = tl.note_start_seconds(n)
                n_end_s = n_start_s + tl.note_duration_seconds(n)
                downs = ch_sustain_downs.get(ch)
                if downs:
                    downs_before = [d for d in downs if d <= n_end_s]
                    if downs_before:
                        ups = ch_sustain_ups.get(ch, [])
                        ups_after = [u for u in ups if u > downs_before[-1]]
                        if ups_after and ups_after[0] > n_end_s:
                            n_end_s = ups_after[0]
                max_end_s = max(max_end_s, n_end_s)
            total_sec = max_end_s + max(self.release_s, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return AudioBuffer.silence(0)

        auto = self._evaluate_param_automation(
            param_automation,
            tl,
            total_samples,
            aliases={"cutoff": "cutoff_hz"},
        )

        # Evaluate optional position / morph / cutoff modulators & param_automation
        morph_full: np.ndarray | None = auto.get("position")
        if morph_full is None:
            morph_full = auto.get("morph")
        warp_full: np.ndarray | None = auto.get("warp_amount")
        osc2_pos_full: np.ndarray | None = auto.get("osc2_position")
        osc2_lvl_full: np.ndarray | None = auto.get("osc2_level")
        sub_lvl_full: np.ndarray | None = auto.get("sub_level")
        drive_full: np.ndarray | None = auto.get("filter_drive")
        cc1_full = (
            build_cc_curve(cc_events, 1, 0, tl, total_samples)
            if (cc_events and self.mod_routes)
            else None
        )
        cc74_full = (
            build_cc_curve(cc_events, 74, 64, tl, total_samples)
            if (cc_events and self.mod_routes)
            else None
        )
        cc11_full = (
            build_cc_curve(cc_events, 11, 127, tl, total_samples)
            if (cc_events and self.mod_routes)
            else None
        )
        if morph_full is None and self.morph_mod is not None:
            morph_full = self._evaluate_control_source(
                self.morph_mod, tl, total_samples, target="morph"
            )
        if (
            morph_full is None
            and cc_events
            and any(int(c.controller) == 1 for c in cc_events)
        ):
            morph_full = self._build_cc_curve(cc_events, 1, 0, tl, total_samples)

        cutoff_full: np.ndarray | None = auto.get("cutoff_hz")
        if cutoff_full is None and self.cutoff_mod is not None:
            cutoff_full = self._evaluate_control_source(
                self.cutoff_mod, tl, total_samples, target="cutoff_hz"
            )
        if (
            cutoff_full is None
            and cc_events
            and any(int(c.controller) == 74 for c in cc_events)
        ):
            cc74 = self._build_cc_curve(cc_events, 74, 64, tl, total_samples)
            lo_fc, hi_fc = 30.0, SAMPLE_RATE * 0.45
            cutoff_full = (
                lo_fc * np.power(hi_fc / lo_fc, cc74.astype(np.float64))
            ).astype(np.float32)

        res_full = auto.get("resonance")
        detune_full = auto.get("unison_detune_cents")
        env_amt_full = auto.get("env_amount")
        att_full = auto.get("attack_s")
        dec_full = auto.get("decay_s")
        sus_full = auto.get("sustain")
        rel_full = auto.get("release_s")

        pb_by_channel: dict[int, np.ndarray | None] = {}
        if pitch_bends:

            def _get_pb_curve(channel: int) -> np.ndarray | None:
                if channel not in pb_by_channel:
                    ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == channel]
                    pb_by_channel[channel] = (
                        build_pitch_bend_curve(ch_pbs, tl, total_samples)
                        if ch_pbs
                        else None
                    )
                return pb_by_channel[channel]
        else:

            def _get_pb_curve(channel: int) -> np.ndarray | None:
                return None

        cc_gain_by_channel: dict[int, np.ndarray | None] = {}
        if ch_cc_map:

            def _get_cc_gain_curve(channel: int) -> np.ndarray | None:
                if channel not in cc_gain_by_channel:
                    ch_cc = ch_cc_map.get(channel)
                    curve: np.ndarray | None = None
                    if ch_cc:
                        if any(c.controller == 11 for c in ch_cc):
                            curve = build_cc_curve(
                                ch_cc,
                                11,
                                127,
                                tl,
                                total_samples,
                                hold_default_before_first=True,
                            )
                        if any(c.controller == 7 for c in ch_cc):
                            cc7 = build_cc_curve(
                                ch_cc,
                                7,
                                100,
                                tl,
                                total_samples,
                                hold_default_before_first=True,
                            )
                            curve = cc7 if curve is None else (curve * cc7)
                    cc_gain_by_channel[channel] = curve
                return cc_gain_by_channel[channel]
        else:

            def _get_cc_gain_curve(channel: int) -> np.ndarray | None:
                return None

        from vibewhl.instruments._voice_mod import (
            allocate_voices,
            build_glide_semitones_ms,
        )

        allocated = allocate_voices(
            notes, voice_mode=self.voice_mode, glide_ms=self.glide_ms
        )
        out = np.zeros((2, total_samples), dtype=np.float32)
        orig_res = self.resonance
        orig_det = self.unison_detune_cents
        orig_env = self.env_amount
        orig_att = self.attack_s
        orig_dec = self.decay_s
        orig_sus = self.sustain
        orig_rel = self.release_s

        try:
            for note, prev_pitch_alloc, _is_tie in allocated:
                start_idx = tl.beats_to_samples(note.start_beat)
                if start_idx >= total_samples:
                    continue
                if res_full is not None:
                    self.resonance = float(res_full[start_idx])
                if detune_full is not None:
                    self.unison_detune_cents = float(detune_full[start_idx])
                if env_amt_full is not None:
                    self.env_amount = float(env_amt_full[start_idx])
                if att_full is not None:
                    self.attack_s = float(att_full[start_idx])
                if dec_full is not None:
                    self.decay_s = float(dec_full[start_idx])
                if sus_full is not None:
                    self.sustain = float(sus_full[start_idx])
                if rel_full is not None:
                    self.release_s = float(rel_full[start_idx])

                rel_n = round(self.release_s * SAMPLE_RATE)
                ch = int(note.channel)
                note_n = tl.note_duration_samples(note)
                sustain_downs_s = ch_sustain_downs.get(ch)
                if sustain_downs_s:
                    start_s = tl.note_start_seconds(note)
                    base_end_s = start_s + tl.note_duration_seconds(note)
                    ext_end_s = extend_for_sustain_seconds(
                        base_end_s,
                        sustain_downs_s,
                        ch_sustain_ups.get(ch, []),
                        total_sec,
                    )
                    if ext_end_s > base_end_s:
                        note_n = tl.seconds_to_samples(ext_end_s - start_s)
                voice_n = min(note_n + rel_n, total_samples - start_idx)
                if voice_n <= 0:
                    continue
                freq = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                vel = float(np.clip(note.velocity, 1, 127)) / 127.0

                m_seg = (
                    morph_full[start_idx : start_idx + voice_n]
                    if morph_full is not None
                    else None
                )
                c_seg = (
                    cutoff_full[start_idx : start_idx + voice_n]
                    if cutoff_full is not None
                    else None
                )
                pb_ch = _get_pb_curve(ch)
                pb_seg = (
                    pb_ch[start_idx : start_idx + voice_n]
                    if pb_ch is not None
                    else None
                )
                (
                    expr_pb,
                    expr_timbre,
                    expr_pres,
                    mod_x_off,
                    mod_y_off,
                ) = build_note_expression_curves(
                    note,
                    prev_pitch=prev_pitch_alloc,
                    start_idx=start_idx,
                    voice_len=voice_n,
                    tl=tl,
                )
                if expr_pres is None and (aftertouch_events or polytouch_events):
                    from vibewhl.instruments.protocol import ChannelMidiCache

                    if "_at_midi_cache" not in locals():
                        _at_midi_cache = ChannelMidiCache(
                            None,
                            None,
                            tl,
                            total_samples,
                            aftertouch_events=aftertouch_events,
                            polytouch_events=polytouch_events,
                        )
                    p_full = _at_midi_cache.pressure_for_note(ch, int(note.pitch))
                    if p_full is not None:
                        expr_pres = p_full[start_idx : start_idx + voice_n]
                if expr_pb is not None:
                    pb_seg = expr_pb if pb_seg is None else (pb_seg + expr_pb)
                elif prev_pitch_alloc is not None and self.glide_ms > 1e-3:
                    g_curve = build_glide_semitones_ms(
                        prev_pitch_alloc, float(note.pitch), self.glide_ms, voice_n
                    )
                    if g_curve is not None:
                        pb_seg = g_curve if pb_seg is None else (pb_seg + g_curve)

                voice = (
                    self._render_voice(
                        freq,
                        note_n,
                        voice_n,
                        morph_curve=m_seg,
                        cutoff_curve=c_seg,
                        pb_semis_curve=pb_seg,
                        velocity=vel,
                        pitch_midi=int(note.pitch),
                        cc1_curve=(
                            cc1_full[start_idx : start_idx + voice_n]
                            if cc1_full is not None
                            else None
                        ),
                        cc74_curve=(
                            cc74_full[start_idx : start_idx + voice_n]
                            if cc74_full is not None
                            else None
                        ),
                        cc11_curve=(
                            cc11_full[start_idx : start_idx + voice_n]
                            if cc11_full is not None
                            else None
                        ),
                        warp_curve=(
                            warp_full[start_idx : start_idx + voice_n]
                            if warp_full is not None
                            else None
                        ),
                        osc2_pos_curve=(
                            osc2_pos_full[start_idx : start_idx + voice_n]
                            if osc2_pos_full is not None
                            else None
                        ),
                        osc2_lvl_curve=(
                            osc2_lvl_full[start_idx : start_idx + voice_n]
                            if osc2_lvl_full is not None
                            else None
                        ),
                        sub_lvl_curve=(
                            sub_lvl_full[start_idx : start_idx + voice_n]
                            if sub_lvl_full is not None
                            else None
                        ),
                        drive_curve=(
                            drive_full[start_idx : start_idx + voice_n]
                            if drive_full is not None
                            else None
                        ),
                        pressure_curve=expr_pres,
                        timbre_curve=expr_timbre,
                    )
                    * vel
                )
                voice = apply_note_expression_post(
                    voice,
                    timbre_curve=expr_timbre,
                    pressure_curve=expr_pres,
                    mod_x_offset=mod_x_off,
                    mod_y_offset=mod_y_off,
                    resample_pitch=False,
                )

                cc_gain_ch = _get_cc_gain_curve(ch)
                if cc_gain_ch is not None:
                    voice *= cc_gain_ch[np.newaxis, start_idx : start_idx + voice_n]

                if abs(note.pan) > 1e-3:
                    p_norm = float(np.clip(note.pan, -1.0, 1.0))
                    angle = (p_norm + 1.0) * (np.pi / 4.0)
                    voice[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                    voice[1] *= float(np.sin(angle)) * np.sqrt(2.0)

                out[:, start_idx : start_idx + voice_n] += voice
        finally:
            self.resonance = orig_res
            self.unison_detune_cents = orig_det
            self.env_amount = orig_env
            self.attack_s = orig_att
            self.decay_s = orig_dec
            self.sustain = orig_sus
            self.release_s = orig_rel

        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)

        # Soft knee ceiling instead of hard clip: linear to +/-0.8, tanh-asymptotic
        # to +/-1.0. Single voices (peak <=0.45) are untouched; dense polyphony
        # (which previously hard-clipped up to 5% of samples) is bounded smoothly.
        mag = np.abs(out)
        over = mag > 0.8
        if np.any(over):
            out = out.copy()
            out[over] = np.sign(out[over]) * (
                0.8 + 0.2 * np.tanh((mag[over] - 0.8) / 0.2)
            )
        return AudioBuffer(out.astype(np.float32))

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external wavetable files referenced by oscillator banks."""
        for attr in (
            "_wavetable_source",
            "_wavetable_b_source",
            "_osc2_wavetable_source",
        ):
            src = getattr(self, attr, None)
            if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
                resolved = resolve_asset_path(
                    src,
                    asset_type="wavetable",
                    source_surface="WavetableSynth",
                    must_exist=False,
                )
                yield AssetReference(
                    original_path=str(src),
                    asset_type="wavetable",
                    source_surface="WavetableSynth",
                    resolved_path=resolved,
                )
