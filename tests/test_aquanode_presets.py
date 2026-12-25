"""Offline deterministic tests for Aquanode Soundscapes asset registration and preset/MIDI loaders."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import mido
import numpy as np
import pytest

from vibewhl.assets import (
    BANK_MANIFEST_FILENAME,
    PRESET_PACK_REGISTRY,
    is_preset_pack_cached,
    list_preset_pack_files,
    list_soundbanks,
    locate_aquanode_soundscapes_files,
    plan_assets,
)
from vibewhl.core.errors import AssetNotFoundError, CorruptAudioError
from vibewhl.instruments import (
    AlphaPreset,
    DX7Patch,
    VitalPreset,
    WavetableBank,
    extract_vital_wavetables,
    load_alpha_fxp,
    load_aquanode_midi_pattern,
    load_dx7_bank,
    load_vital_preset,
    parse_dx7_sysex,
    parse_fxp_preset,
    parse_vital_preset,
    vital_preset_to_synth_config,
)


def _build_dx7_packed_voice(
    name: str,
    *,
    algorithm: int = 5,
    feedback: int = 4,
    transpose: int = 24,
) -> bytes:
    buf = bytearray(128)
    # 6 operators stored OP6..OP1 (17 bytes each)
    for op_i in range(6):
        off = op_i * 17
        buf[off : off + 4] = bytes([95, 60, 40, 50])  # EG rates
        buf[off + 4 : off + 8] = bytes([99, 85, 70, 0])  # EG levels
        buf[off + 8] = 39  # brk pt
        buf[off + 9] = 0
        buf[off + 10] = 0
        buf[off + 11] = 0
        buf[off + 12] = (7 << 3) | 1  # detune=0 (7), rate_scl=1
        buf[off + 13] = (3 << 2) | 0  # key_vel_sens=3, amp_mod_sens=0
        buf[off + 14] = 95 if op_i == 5 else 80  # output level
        buf[off + 15] = ((op_i + 1) << 1) | 0  # ratio mode, coarse=op_i+1
        buf[off + 16] = 0  # fine
    buf[102:106] = bytes([99, 99, 99, 99])
    buf[106:110] = bytes([50, 50, 50, 50])
    buf[110] = (algorithm - 1) & 0x1F
    buf[111] = (1 << 3) | (feedback & 0x07)
    buf[112:116] = bytes([35, 0, 0, 0])
    buf[116] = 3 << 4
    buf[117] = transpose & 0x7F
    encoded_name = name.ljust(10)[:10].encode("ascii")
    buf[118:128] = encoded_name
    return bytes(buf)


def _build_dx7_32_voice_syx() -> bytes:
    payload = b"".join(
        _build_dx7_packed_voice(f"AQUA {i + 1:02d}", algorithm=(i % 32) + 1)
        for i in range(32)
    )
    chk = (-sum(payload)) & 0x7F
    return bytes([0xF0, 0x43, 0x00, 0x09, 0x20, 0x00]) + payload + bytes([chk, 0xF7])


def _build_dx7_single_voice_syx(name: str = "SOLO BELL", algorithm: int = 16) -> bytes:
    payload = bytearray(155)
    for op_i in range(6):
        off = op_i * 21
        payload[off : off + 4] = bytes([99, 70, 50, 60])
        payload[off + 4 : off + 8] = bytes([99, 80, 60, 0])
        payload[off + 15] = 4  # key vel sens
        payload[off + 16] = 92  # output level
        payload[off + 17] = 0  # ratio mode
        payload[off + 18] = op_i + 1  # coarse
        payload[off + 19] = 5  # fine
        payload[off + 20] = 9  # detune = +2
    payload[126:130] = bytes([99, 99, 99, 99])
    payload[130:134] = bytes([50, 50, 50, 50])
    payload[134] = algorithm - 1
    payload[135] = 5  # feedback
    payload[136] = 1  # osc sync
    payload[144] = 24  # transpose
    payload[145:155] = name.ljust(10)[:10].encode("ascii")
    chk = (-sum(payload)) & 0x7F
    return (
        bytes([0xF0, 0x43, 0x00, 0x00, 0x01, 0x1B])
        + bytes(payload)
        + bytes([chk, 0xF7])
    )


def _build_vital_json_dict() -> dict[str, object]:
    x = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    frame0 = np.sin(x).astype("<f4")
    frame1 = (0.7 * np.sin(x) + 0.3 * np.sin(3.0 * x)).astype("<f4")
    return {
        "preset_name": "Abyssal Glass",
        "author": "Aquanode",
        "comments": "CC0 test preset",
        "preset_style": "Pad",
        "settings": {
            "env_1_attack": 0.05,
            "env_1_decay": 0.4,
            "env_1_sustain": 0.75,
            "env_1_release": 0.5,
            "filter_1_cutoff": 84.0,
            "filter_1_resonance": 0.32,
            "chorus_on": 1.0,
            "chorus_dry_wet": 0.4,
        },
        "wavetables": [
            {
                "name": "Glass Morph",
                "groups": [
                    {
                        "components": [
                            {
                                "keyframes": [
                                    {
                                        "position": 0,
                                        "wave_data": base64.b64encode(
                                            frame0.tobytes()
                                        ).decode("ascii"),
                                    },
                                    {
                                        "position": 256,
                                        "wave_data": base64.b64encode(
                                            frame1.tobytes()
                                        ).decode("ascii"),
                                    },
                                ]
                            }
                        ]
                    }
                ],
            }
        ],
        "modulations": [{"source": "lfo_1", "destination": "filter_1_cutoff"}],
    }


def _build_fxp_bytes(
    *,
    fmt: bytes = b"FxCk",
    name: str = "Liquid Pad",
    params: tuple[float, ...] = (0.65, 0.4, 0.2, 0.5, 0.1, 0.3, 0.8, 0.35, 0.4),
    chunk: bytes = b"ALPHA3CHUNKDATA1234567890",
) -> bytes:
    name_bytes = name.encode("latin-1")[:28].ljust(28, b"\x00")
    if fmt == b"FxCk":
        body = struct.pack(f">{len(params)}f", *params)
        num_params = len(params)
    else:
        body = struct.pack(">I", len(chunk)) + chunk
        num_params = 0
    header = struct.pack(
        ">4sI4sI4sII",
        b"CcnK",
        48 + len(body),
        fmt,
        1,
        b"Alp3",
        300,
        num_params,
    )
    return header + name_bytes + body


def test_dx7_sysex_32_voice_and_single_voice(tmp_path: Path) -> None:
    syx32 = _build_dx7_32_voice_syx()
    assert len(syx32) == 4104
    patches = parse_dx7_sysex(syx32, verify_checksum=True)
    assert len(patches) == 32
    assert isinstance(patches[0], DX7Patch)
    assert patches[0].name == "AQUA 01"
    assert patches[0].algorithm == 1
    assert patches[31].algorithm == 32
    assert len(patches[0].operators) == 6
    assert patches[0].operators[0].output_level == 95  # OP1

    syx_path = tmp_path / "bank.syx"
    syx_path.write_bytes(syx32)
    loaded = load_dx7_bank(syx_path, verify_checksum=True)
    assert len(loaded) == 32
    assert loaded[4].name == "AQUA 05"

    syx1 = _build_dx7_single_voice_syx("SOLO BELL", algorithm=16)
    assert len(syx1) == 163
    single = parse_dx7_sysex(syx1, verify_checksum=True)
    assert len(single) == 1
    assert single[0].name == "SOLO BELL"
    assert single[0].algorithm == 16
    assert single[0].operators[0].detune == 2

    with pytest.raises(CorruptAudioError):
        parse_dx7_sysex(b"not a syx")
    with pytest.raises(AssetNotFoundError):
        load_dx7_bank(tmp_path / "missing.syx")


def test_vital_preset_parsing_and_wavetable_extraction(tmp_path: Path) -> None:
    raw_dict = _build_vital_json_dict()
    preset = parse_vital_preset(json.dumps(raw_dict))
    assert isinstance(preset, VitalPreset)
    assert preset.name == "Abyssal Glass"
    assert preset.author == "Aquanode"
    assert len(preset.wavetables) == 1
    assert preset.wavetables[0].frames.shape == (2, 2048)
    assert preset.wavetables[0].frames.dtype == np.float32
    assert len(preset.modulations) == 1

    vital_path = tmp_path / "abyssal.vital"
    vital_path.write_text(json.dumps(raw_dict), encoding="utf-8")
    loaded = load_vital_preset(vital_path)
    banks = extract_vital_wavetables(loaded)
    assert len(banks) == 1
    assert isinstance(banks[0], WavetableBank)
    assert len(banks[0].frames) == 2

    cfg = vital_preset_to_synth_config(loaded)
    assert 80.0 <= cfg["cutoff_hz"] <= 18000.0
    assert 0.0 <= cfg["resonance"] <= 0.92
    assert len(cfg["wavetable_banks"]) == 1


def test_alpha_fxp_parsing_fxck_and_fpch(tmp_path: Path) -> None:
    fxck_bytes = _build_fxp_bytes(fmt=b"FxCk", name="Warm Liquid")
    preset = parse_fxp_preset(fxck_bytes)
    assert isinstance(preset, AlphaPreset)
    assert preset.name == "Warm Liquid"
    assert preset.fx_id == "Alp3"
    assert preset.format_magic == "FxCk"
    assert len(preset.params) == 9
    assert 120.0 <= preset.mapped_params["cutoff_hz"] <= 14000.0

    fpch_bytes = _build_fxp_bytes(fmt=b"FPCh", name="Chunky Bass")
    fxp_path = tmp_path / "chunky.fxp"
    fxp_path.write_bytes(fpch_bytes)
    loaded = load_alpha_fxp(fxp_path)
    assert loaded.name == "Chunky Bass"
    assert loaded.format_magic == "FPCh"
    assert loaded.chunk.startswith(b"ALPHA3")
    assert "cutoff_hz" in loaded.mapped_params

    with pytest.raises(CorruptAudioError):
        parse_fxp_preset(b"BAD!" + b"\x00" * 60)


def test_aquanode_midi_pattern_loader(tmp_path: Path) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(118), time=0))
    tr.append(mido.Message("note_on", note=60, velocity=96, time=0))
    tr.append(mido.Message("note_off", note=60, velocity=0, time=480))
    tr.append(mido.Message("note_on", note=64, velocity=88, time=0))
    tr.append(mido.Message("note_off", note=64, velocity=0, time=480))
    mid.tracks.append(tr)
    mid_path = tmp_path / "dub_pattern.MID"
    mid.save(str(mid_path))

    pattern = load_aquanode_midi_pattern(mid_path)
    assert pattern.name == "dub_pattern"
    assert pattern.bpm == pytest.approx(118.0, abs=0.2)
    assert len(pattern.notes) == 2
    assert [n.pitch for n in pattern.notes] == [60, 64]
    assert pattern.timeline.bpm == pytest.approx(118.0, abs=0.2)


def test_preset_pack_registry_plan_and_file_locators(tmp_path: Path) -> None:
    assert "aquanode-soundscapes" in PRESET_PACK_REGISTRY
    spec = PRESET_PACK_REGISTRY["aquanode-soundscapes"]
    assert spec.version == "c050fabf402a"
    assert len(spec.sha256) == 64
    assert "CC0-1.0" in spec.license

    plan = plan_assets(preset_packs=("aquanode-soundscapes",), cache_dir=tmp_path)
    assert len(plan) == 1
    assert plan[0].key == "preset-pack:aquanode-soundscapes"
    assert plan[0].kind == "preset-pack"
    assert plan[0].cached is False
    assert plan[0].will_download is True

    banks = list_soundbanks(cache_dir=tmp_path, kind="preset-pack")
    assert "preset-pack:aquanode-soundscapes" in banks
    assert banks["preset-pack:aquanode-soundscapes"]["cached"] is False

    # Simulate an installed pack directory and verify file discovery + cache status
    pack_dir = tmp_path / "preset_packs" / "aquanode-soundscapes"
    (pack_dir / "dx7").mkdir(parents=True)
    (pack_dir / "vital").mkdir(parents=True)
    (pack_dir / "alpha").mkdir(parents=True)
    (pack_dir / "midi").mkdir(parents=True)
    (pack_dir / "dx7" / "aqua.syx").write_bytes(b"syx")
    (pack_dir / "vital" / "pad.vital").write_text("{}", encoding="utf-8")
    (pack_dir / "alpha" / "lead.fxp").write_bytes(b"fxp")
    (pack_dir / "midi" / "arp.MID").write_bytes(b"mid")
    (pack_dir / BANK_MANIFEST_FILENAME).write_text(
        json.dumps({"name": spec.name, "version": spec.version, "sha256": spec.sha256}),
        encoding="utf-8",
    )

    assert is_preset_pack_cached("aquanode-soundscapes", cache_dir=tmp_path) == pack_dir
    all_files = list_preset_pack_files(pack_dir)
    assert len(all_files) == 4
    located = locate_aquanode_soundscapes_files(cache_dir=tmp_path)
    assert len(located["syx"]) == 1
    assert len(located["vital"]) == 1
    assert len(located["fxp"]) == 1
    assert len(located["mid"]) == 1
