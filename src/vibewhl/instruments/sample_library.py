"""Bundled sample, DrumSynth patch, and mipmap wavetable loader."""

from __future__ import annotations

from vibewhl.core.buffer import AudioBuffer
from vibewhl.instruments._sample_index import (
    AUDIO_EXTENSIONS,
    DATA_DIR,
    SAMPLES_DIR,
    WAVETABLES_DIR,
    SoundEntry,
    list_sample_categories,
    list_samples,
    list_wavetables,
    load_wavetable,
    parse_bpm_from_name,
    resolve_sample,
)

__all__ = [
    "AUDIO_EXTENSIONS",
    "DATA_DIR",
    "SAMPLES_DIR",
    "WAVETABLES_DIR",
    "SoundEntry",
    "list_sample_categories",
    "list_samples",
    "list_wavetables",
    "load_sample",
    "load_wavetable",
    "parse_bpm_from_name",
    "resolve_sample",
]


def load_sample(name_or_id: str) -> AudioBuffer:
    """Load a bundled audio sample or synthesize a DrumSynth `.ds` patch to AudioBuffer."""
    entry = resolve_sample(name_or_id)
    if entry.kind == "audio":
        return AudioBuffer.load_wav(entry.path)
    from vibewhl.instruments.drumsynth import render_drumsynth

    return render_drumsynth(entry.path)
