"""Layer 3 playable ModularSynth instrument backed by AquanodeModularPatch."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vibewhl.core.aquanode_modular import (
    _MODULAR_PROCESSOR_REGISTRY,
    AnalogEG,
    AquanodeModularPatch,
    SkewLFO,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.params import ParameterSpec
from vibewhl.core.presets import Preset
from vibewhl.core.timeline import (
    AftertouchEvent,
    CCEvent,
    NoteEvent,
    PitchBendEvent,
    PolyAftertouchEvent,
    Timeline,
)
from vibewhl.instruments._voice_mod import allocate_voices
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    resolve_note_hz,
)


def build_modular_starter_patch(
    name: str = "subtractive_lead",
) -> tuple[AquanodeModularPatch, list[dict[str, Any]]]:
    """Build a named starter :class:`AquanodeModularPatch` and its default macro bindings."""
    key = str(name).strip().lower()
    patch = AquanodeModularPatch(name=key, block_size=256, sample_rate=SAMPLE_RATE)

    if key == "subtractive_lead":
        patch.add_node(
            "osc",
            _MODULAR_PROCESSOR_REGISTRY["osc_polyblep"],
            params={"waveform": "saw", "freq_hz": 261.625565, "gain": 0.55},
            signal_kind="audio",
            processor_name="osc_polyblep",
        )
        patch.add_node(
            "filter",
            _MODULAR_PROCESSOR_REGISTRY["svf_filter"],
            params={"mode": "lp", "cutoff_hz": 2400.0, "resonance": 0.35, "drive": 1.2},
            signal_kind="audio",
            processor_name="svf_filter",
        )
        patch.add_cv_block(
            "env",
            AnalogEG(attack_s=0.008, decay_s=0.22, sustain=0.65, release_s=0.18),
        )
        patch.add_node(
            "vca",
            _MODULAR_PROCESSOR_REGISTRY["vca"],
            params={"gain": 0.9},
            signal_kind="audio",
            processor_name="vca",
        )
        patch.add_node(
            "delay",
            _MODULAR_PROCESSOR_REGISTRY["delay_line"],
            params={"delay_ms": 180.0, "feedback": 0.28, "mix": 0.2},
            signal_kind="audio",
            processor_name="delay_line",
        )
        patch.connect("osc", "filter", dst_port="in")
        patch.connect("env", "filter", dst_port="cutoff", signal_kind="cv", gain=0.6)
        patch.connect("filter", "vca", dst_port="in")
        patch.connect("env", "vca", dst_port="cv", signal_kind="cv", gain=1.0)
        patch.connect("vca", "delay", dst_port="in")
        patch.output_node = "delay"
        bindings = [
            {
                "macro": 1,
                "node_id": "filter",
                "param": "cutoff_hz",
                "min": 200.0,
                "max": 8000.0,
            },
            {
                "macro": 2,
                "node_id": "filter",
                "param": "resonance",
                "min": 0.05,
                "max": 0.9,
            },
            {"macro": 3, "node_id": "delay", "param": "mix", "min": 0.0, "max": 0.6},
            {"macro": 4, "node_id": "filter", "param": "drive", "min": 0.8, "max": 3.5},
        ]
        return patch, bindings

    if key == "west_coast_fold":
        patch.add_node(
            "osc",
            _MODULAR_PROCESSOR_REGISTRY["osc_polyblep"],
            params={"waveform": "sine", "freq_hz": 261.625565, "gain": 0.7},
            signal_kind="audio",
            processor_name="osc_polyblep",
        )
        patch.add_node(
            "folder",
            _MODULAR_PROCESSOR_REGISTRY["wavefolder"],
            params={"drive": 3.2, "symmetry": 0.1, "mix": 0.9},
            signal_kind="audio",
            processor_name="wavefolder",
        )
        patch.add_node(
            "filter",
            _MODULAR_PROCESSOR_REGISTRY["svf_filter"],
            params={"mode": "lp", "cutoff_hz": 3600.0, "resonance": 0.2},
            signal_kind="audio",
            processor_name="svf_filter",
        )
        patch.add_cv_block(
            "env",
            AnalogEG(attack_s=0.004, decay_s=0.26, sustain=0.5, release_s=0.22),
        )
        patch.add_node(
            "vca",
            _MODULAR_PROCESSOR_REGISTRY["vca"],
            params={"gain": 0.85},
            signal_kind="audio",
            processor_name="vca",
        )
        patch.add_node(
            "pan",
            _MODULAR_PROCESSOR_REGISTRY["pan_stereo"],
            params={"pan": 0.0},
            signal_kind="audio",
            processor_name="pan_stereo",
        )
        patch.connect("osc", "folder", dst_port="in")
        patch.connect("env", "folder", dst_port="cv", signal_kind="cv", gain=1.0)
        patch.connect("folder", "filter", dst_port="in")
        patch.connect("filter", "vca", dst_port="in")
        patch.connect("env", "vca", dst_port="cv", signal_kind="cv", gain=1.0)
        patch.connect("vca", "pan", dst_port="in")
        patch.output_node = "pan"
        bindings = [
            {"macro": 1, "node_id": "folder", "param": "drive", "min": 1.0, "max": 8.0},
            {
                "macro": 2,
                "node_id": "folder",
                "param": "symmetry",
                "min": -0.5,
                "max": 0.5,
            },
            {
                "macro": 3,
                "node_id": "filter",
                "param": "cutoff_hz",
                "min": 300.0,
                "max": 9000.0,
            },
            {"macro": 4, "node_id": "pan", "param": "pan", "min": -0.8, "max": 0.8},
        ]
        return patch, bindings

    if key == "poly_pad":
        patch.add_node(
            "osc_a",
            _MODULAR_PROCESSOR_REGISTRY["osc_polyblep"],
            params={
                "waveform": "saw",
                "freq_hz": 261.625565,
                "detune_cents": -7.0,
                "gain": 0.4,
            },
            signal_kind="audio",
            processor_name="osc_polyblep",
        )
        patch.add_node(
            "osc_b",
            _MODULAR_PROCESSOR_REGISTRY["osc_polyblep"],
            params={
                "waveform": "triangle",
                "freq_hz": 261.625565,
                "detune_cents": 7.0,
                "gain": 0.45,
            },
            signal_kind="audio",
            processor_name="osc_polyblep",
        )
        patch.add_node(
            "mix",
            _MODULAR_PROCESSOR_REGISTRY["mixer_audio"],
            params={"gain_a": 0.6, "gain_b": 0.6, "master_gain": 0.9},
            signal_kind="audio",
            processor_name="mixer_audio",
        )
        patch.add_cv_block("lfo", SkewLFO(rate_hz=0.35, depth=0.35))
        patch.add_node(
            "filter",
            _MODULAR_PROCESSOR_REGISTRY["svf_filter"],
            params={"mode": "lp", "cutoff_hz": 1600.0, "resonance": 0.25},
            signal_kind="audio",
            processor_name="svf_filter",
        )
        patch.add_cv_block(
            "env",
            AnalogEG(attack_s=0.12, decay_s=0.30, sustain=0.8, release_s=0.42),
        )
        patch.add_node(
            "vca",
            _MODULAR_PROCESSOR_REGISTRY["vca"],
            params={"gain": 0.8},
            signal_kind="audio",
            processor_name="vca",
        )
        patch.add_node(
            "delay",
            _MODULAR_PROCESSOR_REGISTRY["delay_line"],
            params={"delay_ms": 260.0, "feedback": 0.38, "mix": 0.28},
            signal_kind="audio",
            processor_name="delay_line",
        )
        patch.connect("osc_a", "mix", dst_port="a")
        patch.connect("osc_b", "mix", dst_port="b")
        patch.connect("mix", "filter", dst_port="in")
        patch.connect("lfo", "filter", dst_port="cutoff", signal_kind="cv", gain=0.4)
        patch.connect("filter", "vca", dst_port="in")
        patch.connect("env", "vca", dst_port="cv", signal_kind="cv", gain=1.0)
        patch.connect("vca", "delay", dst_port="in")
        patch.output_node = "delay"
        bindings = [
            {
                "macro": 1,
                "node_id": "filter",
                "param": "cutoff_hz",
                "min": 250.0,
                "max": 6000.0,
            },
            {
                "macro": 2,
                "node_id": "filter",
                "param": "resonance",
                "min": 0.05,
                "max": 0.8,
            },
            {"macro": 3, "node_id": "delay", "param": "mix", "min": 0.0, "max": 0.6},
        ]
        return patch, bindings

    if key == "acid_bass":
        patch.add_node(
            "osc",
            _MODULAR_PROCESSOR_REGISTRY["osc_polyblep"],
            params={"waveform": "saw", "freq_hz": 130.812783, "gain": 0.65},
            signal_kind="audio",
            processor_name="osc_polyblep",
        )
        patch.add_node(
            "filter",
            _MODULAR_PROCESSOR_REGISTRY["svf_filter"],
            params={"mode": "lp", "cutoff_hz": 700.0, "resonance": 0.72, "drive": 1.6},
            signal_kind="audio",
            processor_name="svf_filter",
        )
        patch.add_node(
            "folder",
            _MODULAR_PROCESSOR_REGISTRY["wavefolder"],
            params={"drive": 1.4, "mix": 0.25},
            signal_kind="audio",
            processor_name="wavefolder",
        )
        patch.add_cv_block(
            "env",
            AnalogEG(attack_s=0.003, decay_s=0.14, sustain=0.25, release_s=0.09),
        )
        patch.add_node(
            "vca",
            _MODULAR_PROCESSOR_REGISTRY["vca"],
            params={"gain": 0.95},
            signal_kind="audio",
            processor_name="vca",
        )
        patch.connect("osc", "filter", dst_port="in")
        patch.connect("env", "filter", dst_port="cutoff", signal_kind="cv", gain=1.0)
        patch.connect("filter", "folder", dst_port="in")
        patch.connect("folder", "vca", dst_port="in")
        patch.connect("env", "vca", dst_port="cv", signal_kind="cv", gain=1.0)
        patch.output_node = "vca"
        bindings = [
            {
                "macro": 1,
                "node_id": "filter",
                "param": "cutoff_hz",
                "min": 120.0,
                "max": 3500.0,
            },
            {
                "macro": 2,
                "node_id": "filter",
                "param": "resonance",
                "min": 0.1,
                "max": 0.92,
            },
            {"macro": 3, "node_id": "folder", "param": "drive", "min": 1.0, "max": 5.0},
        ]
        return patch, bindings

    available = ", ".join(MODULAR_SYNTH_PRESETS)
    raise LookupValidationError(
        f"Unknown ModularSynth starter patch {name!r}; expected one of: {available}"
    )


MODULAR_SYNTH_PRESETS: tuple[str, ...] = (
    "subtractive_lead",
    "west_coast_fold",
    "poly_pad",
    "acid_bass",
)


@dataclass
class ModularSynth(ExpressiveInstrumentMixin):
    """Playable polyphonic/monophonic modular synthesizer wrapping :class:`AquanodeModularPatch`.

    Conforms to :class:`InstrumentProtocol`, supports ``allocate_voices()`` voice
    modes (``poly``, ``mono``, ``legato``, ``retrigger``), ``macro_1``..``macro_8``
    parameter bindings, channel/poly aftertouch, pitch bend, microtonal tuning,
    and JSON ``Preset`` round-trip via ``kind="modular_synth"``.
    """

    patch: AquanodeModularPatch | None = None
    starter_patch: str = "subtractive_lead"
    voice_mode: str = "poly"
    glide_ms: float = 0.0
    release_sec: float = 0.2
    gain_db: float = 0.0
    pitch_bend_range: float = 2.0
    macro_1: float = 0.5
    macro_2: float = 0.5
    macro_3: float = 0.5
    macro_4: float = 0.5
    macro_5: float = 0.5
    macro_6: float = 0.5
    macro_7: float = 0.5
    macro_8: float = 0.5
    macro_bindings: list[dict[str, Any]] = field(default_factory=list)
    name: str = "modular_synth"

    def __post_init__(self) -> None:
        if self.patch is None:
            built, default_bindings = build_modular_starter_patch(self.starter_patch)
            self.patch = built
            if not self.macro_bindings:
                self.macro_bindings = default_bindings
        for i in range(1, 9):
            attr = f"macro_{i}"
            val = float(np.clip(float(getattr(self, attr)), 0.0, 1.0))
            setattr(self, attr, val)

    @classmethod
    def from_starter_patch(
        cls,
        starter_patch: str = "subtractive_lead",
        **kwargs: Any,
    ) -> ModularSynth:
        """Instantiate a :class:`ModularSynth` from a built-in starter patch name."""
        return cls(starter_patch=starter_patch, **kwargs)

    def parameter_defaults(self) -> dict[str, float]:
        defaults: dict[str, float] = {
            f"macro_{i}": float(getattr(self, f"macro_{i}")) for i in range(1, 9)
        }
        defaults["gain_db"] = float(self.gain_db)
        return defaults

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        specs: dict[str, ParameterSpec] = {
            f"macro_{i}": ParameterSpec(
                name=f"macro_{i}",
                default=float(getattr(self, f"macro_{i}")),
                min_value=0.0,
                max_value=1.0,
            )
            for i in range(1, 9)
        }
        specs["gain_db"] = ParameterSpec(
            name="gain_db", default=float(self.gain_db), min_value=-60.0, max_value=24.0
        )
        return specs

    def _apply_macros_to_patch(
        self,
        patch: AquanodeModularPatch,
        macro_values: Sequence[float],
    ) -> None:
        for binding in self.macro_bindings:
            m_idx = int(binding.get("macro", 1)) - 1
            if not (0 <= m_idx < len(macro_values)):
                continue
            nid = str(binding.get("node_id", ""))
            param = str(binding.get("param", ""))
            if nid not in patch._nodes or not param:
                continue
            lo = float(binding.get("min", 0.0))
            hi = float(binding.get("max", 1.0))
            v = float(np.clip(macro_values[m_idx], 0.0, 1.0))
            patch._nodes[nid].params[param] = lo + v * (hi - lo)

    def render(
        self,
        notes: Sequence[NoteEvent],
        timeline: Timeline | None = None,
        *,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        tail_sec: float | None = None,
        total_samples: int | None = None,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        pitch_bend_events: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[AftertouchEvent] | None = None,
        polytouch_events: Sequence[PolyAftertouchEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
        param_overrides: Mapping[str, float | np.ndarray] | None = None,
    ) -> AudioBuffer:
        assert self.patch is not None
        tl = timeline if timeline is not None else Timeline(bpm=120.0)
        eff_tail_s = max(
            0.0,
            float(tail_sec if tail_sec is not None else tail_seconds),
        )
        tail_samps = round(eff_tail_s * SAMPLE_RATE)

        allocated = allocate_voices(
            notes,
            voice_mode=self.voice_mode,
            glide_ms=self.glide_ms,
        )

        # Compute explicit requested length from total_samples / duration_seconds / duration_beats
        explicit_len = 0
        if total_samples is not None:
            explicit_len = max(explicit_len, int(total_samples))
        if duration_seconds is not None:
            explicit_len = max(
                explicit_len, round(max(0.0, float(duration_seconds)) * SAMPLE_RATE)
            )
        if duration_beats is not None:
            explicit_len = max(
                explicit_len, int(tl.beats_to_samples(max(0.0, float(duration_beats))))
            )

        if not allocated:
            n_out = explicit_len + (tail_samps if explicit_len > 0 else 0)
            return AudioBuffer.silence(max(0, n_out))

        rel_samples = max(64, round(max(0.01, float(self.release_sec)) * SAMPLE_RATE))
        max_end = 0
        voice_spans: list[tuple[NoteEvent, int, int, float | None, bool]] = []
        for note, prev_pitch, is_tie in allocated:
            s_on = max(0, int(tl.beats_to_samples(float(note.start_beat))))
            s_off = max(
                s_on + 1,
                int(
                    tl.beats_to_samples(
                        float(note.start_beat) + float(note.duration_beats)
                    )
                ),
            )
            max_end = max(max_end, s_off + rel_samples)
            voice_spans.append((note, s_on, s_off, prev_pitch, is_tie))

        if explicit_len > 0:
            n_total = explicit_len + tail_samps
        else:
            n_total = max_end + tail_samps
        if n_total <= 0:
            return AudioBuffer.silence(0)

        # Merge param_automation and legacy param_overrides
        merged_overrides: dict[str, Any] = {}
        if param_automation:
            merged_overrides.update(param_automation)
        if param_overrides:
            merged_overrides.update(param_overrides)

        def _eval_param_scalar(key: str, default_val: float) -> float:
            if key not in merged_overrides:
                return default_val
            ov = merged_overrides[key]
            if hasattr(ov, "evaluate"):
                arr = np.asarray(ov.evaluate(tl, n_total), dtype=np.float64)
                return float(np.mean(arr)) if arr.size > 0 else default_val
            if isinstance(ov, np.ndarray):
                return float(np.mean(ov)) if ov.size > 0 else default_val
            return float(ov)

        # Resolve macro values (including scalar, array, or AutomationLane overrides)
        macro_vals: list[float] = []
        for i in range(1, 9):
            key = f"macro_{i}"
            base_m = _eval_param_scalar(key, float(getattr(self, key)))
            macro_vals.append(float(np.clip(base_m, 0.0, 1.0)))

        eff_gain_db = _eval_param_scalar("gain_db", float(self.gain_db))

        # Optional aftertouch modulation boost for macro_1
        at_boost = 0.0
        if aftertouch_events:
            at_boost = max(
                at_boost, max(float(e.value) for e in aftertouch_events) / 127.0
            )
        if polytouch_events:
            at_boost = max(
                at_boost, max(float(e.value) for e in polytouch_events) / 127.0
            )
        if at_boost > 0.0:
            macro_vals[0] = float(np.clip(macro_vals[0] + 0.35 * at_boost, 0.0, 1.0))

        # Pitch bend curve (supports both InstrumentProtocol pitch_bends and legacy pitch_bend_events)
        eff_pb_events = pitch_bends if pitch_bends is not None else pitch_bend_events
        pb_curve = (
            self._build_pitch_bend_curve(
                eff_pb_events,
                tl,
                n_total,
            )
            * float(self.pitch_bend_range)
            if eff_pb_events
            else None
        )

        # Sustain pedal extension
        sustain_downs, sustain_ups = (
            self._extract_sustain_windows(cc_events, tl) if cc_events else ([], [])
        )

        # Pre-apply macros once on a lightweight shallow template clone
        template_patch = self.patch._shallow_clone()
        self._apply_macros_to_patch(template_patch, macro_vals)

        mix = np.zeros((2, n_total), dtype=np.float64)
        for note, s_on, s_off, _prev_pitch, _is_tie in voice_spans:
            eff_off = self._extend_for_sustain(
                s_off, sustain_downs, sustain_ups, n_total
            )
            v_len = max(64, (eff_off - s_on) + rel_samples)
            if s_on >= n_total:
                continue
            v_len = min(v_len, n_total - s_on)

            voice_patch = template_patch._shallow_clone()

            # Set oscillator pitch(es) from MIDI note + tuning + pitch bend
            pb_semi = (
                float(np.mean(pb_curve[s_on : min(n_total, eff_off)]))
                if pb_curve is not None and eff_off > s_on
                else 0.0
            )
            note_hz = resolve_note_hz(
                int(note.pitch),
                float(note.fine_pitch_cents) + pb_semi * 100.0,
                tuning,
            )
            gate_samps = max(1, eff_off - s_on)
            for node in voice_patch._nodes.values():
                if node.processor_name == "osc_polyblep":
                    node.params["freq_hz"] = float(note_hz)
                elif node.processor_name == "midi_to_cv":
                    node.params["pitch"] = float(note.pitch) + pb_semi
                    node.params["velocity"] = float(note.velocity)
                    node.params["gate_start"] = 0
                    node.params["gate_end"] = gate_samps
                elif (
                    node.processor_name == "cv_block"
                    and "gate_samples" not in node.params
                ):
                    blk_data = node.params.get("block")
                    if isinstance(blk_data, Mapping) and blk_data.get("type") in (
                        "AnalogEG",
                        "DXEnvelope",
                        "DXPitchEG",
                    ):
                        node.params["gate_samples"] = gate_samps

            v_buf = voice_patch.render(v_len)
            vel_gain = max(0.05, float(note.velocity) / 127.0)
            # Smooth voice release fade over the last rel_samples
            v_arr = v_buf.data.astype(np.float64) * vel_gain
            if v_len > gate_samps:
                tail_n = v_len - gate_samps
                fade = np.linspace(1.0, 0.0, tail_n, dtype=np.float64)
                v_arr[:, gate_samps:] *= fade[np.newaxis, :]
            mix[:, s_on : s_on + v_len] += v_arr

        # Apply gain_db and gentle headroom scaling
        gain_lin = float(10.0 ** (eff_gain_db / 20.0))
        mix *= gain_lin
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 0.98:
            mix = np.tanh(mix / 0.98) * 0.98
        return AudioBuffer(mix.astype(np.float32))

    def inspect(self) -> dict[str, Any]:
        assert self.patch is not None
        return {
            "class": "ModularSynth",
            "name": self.name,
            "starter_patch": self.starter_patch,
            "voice_mode": self.voice_mode,
            "glide_ms": float(self.glide_ms),
            "node_count": len(self.patch._nodes),
            "cable_count": len(self.patch._cables),
            "output_node": self.patch.output_node,
            "macros": {
                f"macro_{i}": float(getattr(self, f"macro_{i}")) for i in range(1, 9)
            },
        }

    def to_preset(self, name: str | None = None) -> Preset:
        assert self.patch is not None
        return Preset(
            name=name or self.name,
            kind="modular_synth",
            params={
                "patch": self.patch.to_dict(),
                "starter_patch": self.starter_patch,
                "voice_mode": self.voice_mode,
                "glide_ms": float(self.glide_ms),
                "release_sec": float(self.release_sec),
                "gain_db": float(self.gain_db),
                "pitch_bend_range": float(self.pitch_bend_range),
                "macro_bindings": copy.deepcopy(self.macro_bindings),
                **{
                    f"macro_{i}": float(getattr(self, f"macro_{i}"))
                    for i in range(1, 9)
                },
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> ModularSynth:
        if preset.kind != "modular_synth":
            raise ParameterValidationError(
                f"ModularSynth.from_preset expected kind='modular_synth', got {preset.kind!r}"
            )
        p = preset.params
        patch_data = p.get("patch")
        patch = (
            AquanodeModularPatch.from_dict(patch_data)
            if isinstance(patch_data, Mapping)
            else None
        )
        kwargs: dict[str, Any] = {
            "patch": patch,
            "starter_patch": str(p.get("starter_patch", "subtractive_lead")),
            "voice_mode": str(p.get("voice_mode", "poly")),
            "glide_ms": float(p.get("glide_ms", 0.0)),
            "release_sec": float(p.get("release_sec", 0.2)),
            "gain_db": float(p.get("gain_db", 0.0)),
            "pitch_bend_range": float(p.get("pitch_bend_range", 2.0)),
            "macro_bindings": copy.deepcopy(list(p.get("macro_bindings") or [])),
            "name": preset.name,
        }
        for i in range(1, 9):
            key = f"macro_{i}"
            if key in p:
                kwargs[key] = float(p[key])
        return cls(**kwargs)
