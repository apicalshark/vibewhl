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

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import soundfile as sf

from vibewhl.core._biquad import coeffs_to_sos, rbj_biquad_coeffs
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import rbj_section_coeffs as _rbj_section_coeffs
from vibewhl.core.dsp import timevarying_biquad_run as _timevarying_biquad_run
from vibewhl.core.params import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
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

WavetableSource = str | Path | np.ndarray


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


def build_bandlimited_mipmaps(waveform: np.ndarray) -> tuple[np.ndarray, ...]:
    """Build a fixed-size 2048-sample FFT-bandlimited mipmap bank from any 1D single-cycle waveform."""
    arr = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError("Custom wavetable array must contain at least 2 samples.")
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
    return tuple(mipmaps)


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
    if isinstance(source, np.ndarray):
        return build_bandlimited_mipmaps(source)

    if isinstance(source, str) and source.lower() in list_wavetables():
        return _load_builtin_oversampled(source)

    cand: Path | None = None
    if allow_filesystem:
        cand = Path(source).expanduser()
        if not cand.exists() and isinstance(source, str):
            # Try resolving against bundled sample library (e.g. "shapes/additive.wav")
            try:
                cand = resolve_sample(source).path
            except (FileNotFoundError, KeyError, ValueError):
                pass
    elif isinstance(source, str):
        # Registry/bundled lookup only without probing arbitrary filesystem paths
        try:
            cand = resolve_sample(source).path
        except (FileNotFoundError, KeyError, ValueError):
            cand = None

    if cand is not None and cand.exists() and cand.is_file():
        data, _ = sf.read(str(cand), dtype="float32", always_2d=True)
        mono = data[:, 0] if data.shape[1] == 1 else np.mean(data[:, :2], axis=1)
        return build_bandlimited_mipmaps(mono)

    if allow_filesystem and isinstance(source, str) and source.strip():
        try:
            return _load_builtin_oversampled(source)
        except (FileNotFoundError, ValueError):
            pass

    raise FileNotFoundError(
        f"Wavetable '{source}' not found as a built-in mipmap, audio file, or bundled sample."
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


def _rbj_lowpass_sos(cutoff_hz: float, q: float) -> np.ndarray:
    return coeffs_to_sos(
        rbj_biquad_coeffs("lowpass", cutoff_hz, q=q, fc_min=30.0, q_min=0.5, q_max=14.0)
    )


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

        sos = _rbj_lowpass_sos(fc, resonance_q)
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
            Param(unit="Hz", description="Filter envelope cutoff modulation depth"),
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
    ) -> None:
        has_b = wavetable_b is not None and not (
            isinstance(wavetable_b, str) and not wavetable_b.strip()
        )
        self.wavetable = wavetable if isinstance(wavetable, str) else "custom"
        self.wavetable_b = (
            wavetable_b
            if (isinstance(wavetable_b, str) and has_b)
            else (None if not has_b else "custom_b")
        )
        self._wavetable_source: str | None = (
            str(wavetable) if isinstance(wavetable, (str, Path)) else None
        )
        self._wavetable_b_source: str | None = (
            str(wavetable_b)
            if (has_b and isinstance(wavetable_b, (str, Path)))
            else None
        )
        self.morph = float(np.clip(morph, 0.0, 1.0))
        self.unison_detune_cents = float(unison_detune_cents)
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

        self._mipmaps_a = _load_wavetable_source(wavetable)
        self._mipmaps_b = (
            _load_wavetable_source(wavetable_b)
            if has_b and wavetable_b is not None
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
            "unison_detune_cents": float(self.unison_detune_cents),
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
            "has_morph_mod": self.morph_mod is not None,
            "has_cutoff_mod": self.cutoff_mod is not None,
        }

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "morph": ParameterSpec("morph", 0.0, min_value=0.0, max_value=1.0),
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
            "unison_detune_cents": self.unison_detune_cents,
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
        }
        if self._wavetable_b_source is not None:
            params["wavetable_b"] = self._wavetable_b_source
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
        from vibewhl.core.presets import _validate_preset_paths, _validate_preset_source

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

        mipmaps_a = _load_wavetable_source(
            validated_a, allow_filesystem=not is_bundled_a
        )
        mipmaps_b = (
            _load_wavetable_source(validated_b, allow_filesystem=not is_bundled_b)
            if validated_b is not None
            else None
        )
        inst = cls("moog", **params)
        inst.wavetable = validated_a
        inst._wavetable_source = validated_a
        inst._mipmaps_a = mipmaps_a
        if validated_b is not None:
            inst.wavetable_b = validated_b
            inst._wavetable_b_source = validated_b
            inst._mipmaps_b = mipmaps_b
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
    ) -> np.ndarray:
        det = float(2.0 ** (self.unison_detune_cents / 1200.0))
        unison_max = max(det, 1.0 / det)

        if (
            pb_semis_curve is not None
            and pb_semis_curve.size > 0
            and float(np.max(np.abs(pb_semis_curve))) > 1e-4
        ):
            f_inst = freq_hz * np.power(2.0, pb_semis_curve.astype(np.float64) / 12.0)
            max_freq_hz = float(np.max(f_inst)) * unison_max
            base_phase = np.cumsum(f_inst / SAMPLE_RATE)
            l_det_phase = np.cumsum((f_inst / det) / SAMPLE_RATE)
            r_det_phase = np.cumsum((f_inst * det) / SAMPLE_RATE)
        else:
            max_freq_hz = freq_hz * unison_max
            t = np.arange(voice_n, dtype=np.float64) / SAMPLE_RATE
            base_phase = freq_hz * t
            l_det_phase = (freq_hz / det) * t
            r_det_phase = (freq_hz * det) * t

        tbl_a = _select_mipmap(self._mipmaps_a, max_freq_hz)
        padded_a = self._padded_mipmaps_a.get(id(tbl_a))
        if padded_a is None:
            padded_a = _pad_cyclic_table(tbl_a)

        padded_b: np.ndarray | None = None
        if self._mipmaps_b is not None:
            tbl_b = _select_mipmap(self._mipmaps_b, max_freq_hz)
            padded_b = (
                self._padded_mipmaps_b.get(id(tbl_b))
                if self._padded_mipmaps_b is not None
                else None
            )
            if padded_b is None:
                padded_b = _pad_cyclic_table(tbl_b)

        m_arr: np.ndarray | float = (
            np.clip(morph_curve, 0.0, 1.0).astype(np.float32)
            if morph_curve is not None
            else self.morph
        )

        def _osc(ph: np.ndarray) -> np.ndarray:
            sig = _sample_table(padded_a, ph, padded=True)
            if padded_b is not None and (isinstance(m_arr, np.ndarray) or m_arr > 1e-4):
                sig = (
                    sig * (1.0 - m_arr)
                    + _sample_table(padded_b, ph, padded=True) * m_arr
                )
            return sig

        center = 0.6 * _osc(base_phase)
        left = center + 0.4 * _osc(l_det_phase)
        right = center + 0.4 * _osc(r_det_phase)

        amp_env = _adsr_curve(
            note_n,
            voice_n,
            attack_s=self.attack_s,
            decay_s=self.decay_s,
            sustain=self.sustain,
            release_s=self.release_s,
        )
        stereo = np.vstack([left, right]).astype(np.float32) * amp_env[np.newaxis, :]

        # Compute base + modulated + filter-envelope cutoff curve
        if cutoff_curve is not None:
            fc_arr = cutoff_curve.astype(np.float64).copy()
        else:
            fc_arr = np.full(voice_n, self.cutoff_hz, dtype=np.float64)

        if abs(self.env_amount) > 1e-4:
            flt_env = _adsr_curve(
                note_n,
                voice_n,
                attack_s=self.flt_attack_s,
                decay_s=self.flt_decay_s,
                sustain=self.flt_sustain,
                release_s=self.flt_release_s,
            ).astype(np.float64)
            if abs(self.env_amount) <= 10.0:
                fc_arr = fc_arr * np.power(2.0, self.env_amount * flt_env)
            else:
                fc_arr = fc_arr + self.env_amount * flt_env

        fc_arr = np.clip(fc_arr, 30.0, SAMPLE_RATE * 0.45)
        stereo = _apply_resonant_lowpass(stereo, fc_arr, self.resonance)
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
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )

        # Evaluate optional morph / cutoff modulators & param_automation
        morph_full: np.ndarray | None = auto.get("morph")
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

        out = np.zeros((2, total_samples), dtype=np.float32)
        prev_pitch_by_ch: dict[int, float] = {}
        orig_res = self.resonance
        orig_det = self.unison_detune_cents
        orig_env = self.env_amount
        orig_att = self.attack_s
        orig_dec = self.decay_s
        orig_sus = self.sustain
        orig_rel = self.release_s

        try:
            for note in notes:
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
                    prev_pitch=prev_pitch_by_ch.get(ch),
                    start_idx=start_idx,
                    voice_len=voice_n,
                    tl=tl,
                )
                prev_pitch_by_ch[ch] = float(note.pitch)
                if expr_pb is not None:
                    pb_seg = expr_pb if pb_seg is None else (pb_seg + expr_pb)

                voice = (
                    self._render_voice(
                        freq,
                        note_n,
                        voice_n,
                        morph_curve=m_seg,
                        cutoff_curve=c_seg,
                        pb_semis_curve=pb_seg,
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
