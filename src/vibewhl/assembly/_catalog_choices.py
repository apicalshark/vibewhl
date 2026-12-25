"""Deterministic string-enum choice enrichment for catalog entries."""

from __future__ import annotations

from typing import Any


def _enrich_catalog_choices(entries: dict[str, dict[str, Any]]) -> None:
    """Deterministically populate explicit ``choices`` for known string-enum params."""
    from vibewhl.fx.master import DELIVERY_PRESETS, MASTER_LOOKS
    from vibewhl.theory.harmony import SCALES

    pitch_classes = [
        "C",
        "C#",
        "Db",
        "D",
        "D#",
        "Eb",
        "E",
        "F",
        "F#",
        "Gb",
        "G",
        "G#",
        "Ab",
        "A",
        "A#",
        "B",
    ]
    scale_names = sorted(SCALES)
    delivery_presets = sorted(DELIVERY_PRESETS)
    master_looks = sorted(MASTER_LOOKS)
    specific_choices: dict[tuple[str, str], list[str]] = {
        ("AnyFM", "mode"): ["rm", "am", "fm", "pm"],
        ("FullFilter", "mode"): ["lp", "hp", "bp", "notch"],
        ("PitchLockFilter", "mode"): ["lp", "hp", "bp", "notch"],
        ("SpectralFilter", "mode"): [
            "brickwall_lp",
            "brickwall_hp",
            "bandpass",
            "notch",
            "comb",
        ],
        ("SpectralCompare", "mode"): ["match", "diff", "subtract"],
        ("TapeStop", "mode"): ["stop", "start", "both"],
        ("ModalBody", "body_type"): [
            "acoustic_guitar",
            "violin",
            "cello",
            "marimba",
            "bell",
            "plate",
        ],
        ("NoiseExciter", "color"): ["bright", "dark", "pink", "white", "brown"],
        ("SpectralMorph", "phase_source"): ["a", "b", "blend"],
        ("pitch_shift", "algorithm"): ["pedalboard", "phase_vocoder", "world"],
        ("measure_true_peak_dbtp", "quality"): ["VHQ", "HQ", "MQ", "LQ", "QQ"],
        ("match_eq", "genre"): [
            "pop",
            "rock",
            "electronic",
            "hiphop",
            "jazz",
            "classical",
            "ambient",
            "metal",
        ],
        ("arpgen", "pattern"): [
            "up",
            "down",
            "up_down",
            "down_up",
            "random",
            "chord",
        ],
        ("bassgen", "style"): [
            "house",
            "techno",
            "dnb",
            "hiphop",
            "trap",
            "funk",
            "jazz",
            "rock",
            "ambient",
            "acid",
        ],
        ("drumgen", "style"): [
            "house",
            "techno",
            "dnb",
            "hiphop",
            "trap",
            "funk",
            "jazz",
            "rock",
            "ambient",
            "acid",
        ],
        ("cadence", "cadence"): [
            "ii_v_i",
            "i_v_vi_iv",
            "i_iv_v_i",
            "vi_iv_i_v",
            "deceptive",
            "plagal",
        ],
        ("groove", "groove"): [
            "mpc_swing",
            "straight",
            "triplet",
            "shuffled",
            "laid_back",
            "pushed",
        ],
        ("retune", "system"): [
            "just",
            "pythagorean",
            "meantone",
            "equal",
            "werckmeister",
        ],
        ("mnemosyne", "variation"): [
            "transpose",
            "invert",
            "retrograde",
            "augment",
            "diminish",
            "mutate",
        ],
        ("gater", "mode"): ["index", "probability", "euclidean", "pattern"],
        ("sidecar", "mode"): ["thirds", "fifths", "octaves", "power", "triad"],
        ("t0x1c", "mode"): ["chord", "arp", "bass", "lead", "drums"],
        ("t0x1c", "chord_type"): [
            "auto3",
            "triad",
            "seventh",
            "sus2",
            "sus4",
            "power",
        ],
        ("t0x1c", "drum_style"): [
            "techno",
            "house",
            "breaks",
            "dnb",
            "trap",
            "electro",
        ],
        ("HexerDrumSynth", "engine"): ["drum", "perc", "synth"],
        ("PhysicalSynth", "exciter"): ["pluck", "bow", "strike", "blow", "noise"],
        ("PhysicalSynth", "resonator"): [
            "string",
            "membrane",
            "bar",
            "tube",
            "plate",
        ],
        ("convolution_reverb", "preset"): [
            "concert_hall",
            "small_room",
            "plate",
            "cathedral",
            "chamber",
            "spring",
        ],
        ("convolve_reverb", "preset"): [
            "concert_hall",
            "small_room",
            "plate",
            "cathedral",
            "chamber",
            "spring",
        ],
        ("generate_ir", "preset"): [
            "concert_hall",
            "small_room",
            "plate",
            "cathedral",
            "chamber",
            "spring",
        ],
        ("shimmer_reverb", "preset"): [
            "shimmer",
            "angelic",
            "dark_shimmer",
            "ethereal",
        ],
        ("supermassive_reverb", "preset"): [
            "supermassive",
            "nebula",
            "black_hole",
            "infinite",
        ],
        ("AquatiqueSynth", "table_a"): [
            "saw",
            "sine",
            "triangle",
            "square",
            "bell",
            "metallic",
            "vocal",
        ],
        ("AquatiqueSynth", "table_c"): [
            "metallic",
            "saw",
            "sine",
            "triangle",
            "square",
            "bell",
            "vocal",
        ],
        ("WavetableMorphSynth", "table_a"): [
            "saw",
            "sine",
            "triangle",
            "square",
            "bell",
            "metallic",
            "vocal",
        ],
        ("WavetableMorphSynth", "table_b"): [
            "bell",
            "saw",
            "sine",
            "triangle",
            "square",
            "metallic",
            "vocal",
        ],
        ("WavetableMorphSynth", "morph_mode"): [
            "spectral",
            "linear",
            "crossfade",
            "phase",
        ],
        ("CelloSynth", "articulation"): [
            "arco",
            "pizzicato",
            "spiccato",
            "tremolo",
            "sul_ponticello",
        ],
        ("WindSynth", "model"): [
            "flute",
            "clarinet",
            "oboe",
            "recorder",
            "shakuhachi",
            "pan_flute",
        ],
        ("PianoModelSynth", "voicing"): ["grand", "upright", "felt", "tack", "bright"],
        ("AquaDrumkitSynth", "engine"): ["analog", "fm", "physical", "hybrid"],
        ("HeisseLuftSynth", "voice"): ["soprano", "alto", "tenor", "bass", "choir"],
        ("HeiligsBlechleSynth", "voice"): [
            "trumpet",
            "horn",
            "trombone",
            "tuba",
            "fluegelhorn",
        ],
        ("HeilandzackSynth", "pull"): ["chorale", "principal", "flute", "reed", "full"],
        ("PustekuchenSynth", "instrument"): [
            "bass_flute",
            "concert_flute",
            "piccolo",
            "alto_flute",
        ],
        ("GrainPianoSynth", "halo"): [
            "off",
            "warm",
            "shimmer",
            "cathedral",
            "crystalline",
        ],
    }
    generic_choices: dict[str, list[str]] = {
        "voice_mode": ["poly", "mono", "legato"],
        "warp_mode": [
            "beats",
            "tones",
            "texture",
            "repitch",
            "complex",
            "complex_pro",
        ],
        "key": pitch_classes,
        "scale": scale_names,
        "scale_mode": scale_names,
        "delivery_preset": delivery_presets,
        "look": master_looks,
        "master_look": master_looks,
        "wave": ["sine", "triangle", "saw", "square", "sample_hold"],
        "ir_type": ["room", "hall", "plate", "chamber", "cathedral", "spring"],
        "maqam": ["hijaz", "bayati", "rast", "nahawand", "kurd", "saba", "sikah"],
        "sat_mode": ["warm", "tape", "tube", "hard", "clean"],
        "hh_mode": ["excl", "free"],
        "curve": ["arch", "rising", "falling", "wave", "flat", "random"],
        "contour": ["arch", "rising", "falling", "wave", "flat", "random"],
        "shape": ["arch", "rising", "falling", "wave", "flat", "random"],
    }

    for entry_name, entry in entries.items():
        presets = [str(p) for p in (entry.get("presets") or []) if isinstance(p, str)]
        for field in ("parameters", "render_parameters"):
            params = entry.get(field)
            if not isinstance(params, list):
                continue
            for p in params:
                if not isinstance(p, dict) or p.get("choices"):
                    continue
                if p.get("value_type") != "str":
                    continue
                pname = str(p.get("name", ""))
                default = p.get("default")
                base_name = (
                    entry_name.split(":", 1)[1]
                    if entry_name.startswith("standalone:")
                    else entry_name
                )
                resolved: list[str] | None = specific_choices.get(
                    (entry_name, pname)
                ) or specific_choices.get((base_name, pname))
                if resolved is None and pname in ("preset", "kit", "kind") and presets:
                    resolved = list(presets)
                if resolved is None and pname == "mode" and default in scale_names:
                    resolved = list(scale_names)
                if resolved is None and pname in generic_choices:
                    resolved = list(generic_choices[pname])
                if resolved is not None:
                    if isinstance(default, str) and default not in resolved:
                        resolved = [default, *resolved]
                    p["choices"] = resolved
