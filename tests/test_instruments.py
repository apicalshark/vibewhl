from pathlib import Path

from vibewhl.assets import DEFAULT_SOUNDFONT, SOUNDFONT_REGISTRY, ensure_soundfont
from vibewhl.instruments._vendor import meltysynth


def test_assets_caches_default_soundfont_and_meltysynth_imports() -> None:
    assert DEFAULT_SOUNDFONT in SOUNDFONT_REGISTRY
    assert hasattr(meltysynth, "Synthesizer")

    sf2_path: Path = ensure_soundfont(DEFAULT_SOUNDFONT)
    assert sf2_path.exists()
    assert sf2_path.stat().st_size >= SOUNDFONT_REGISTRY[DEFAULT_SOUNDFONT].min_bytes


def test_soundfont_renders_drums_and_piano_to_canonical_buffer() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import SoundFont

    tl = Timeline(bpm=120.0, beats_per_bar=4)
    sf = SoundFont.default()

    drum_notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115, channel=9),
        NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25, velocity=90, channel=9),
        NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110, channel=9),
        NoteEvent(pitch=42, start_beat=1.5, duration_beats=0.25, velocity=90, channel=9),
    ]
    drums = sf.render(drum_notes, timeline=tl, duration_beats=2.0)
    assert drums.shape == (2, SAMPLE_RATE)
    assert drums.data.dtype == np.float32
    assert float(np.max(np.abs(drums.data))) > 0.05

    piano_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
    ]
    piano = sf.render(piano_notes, timeline=tl, duration_beats=2.0, programs={0: 0})
    assert piano.shape == (2, SAMPLE_RATE)
    assert float(np.max(np.abs(piano.data))) > 0.05


def test_faust_synths_render_all_five_patches() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth

    expected = {"supersaw", "reese_bass", "fm_bell", "pluck", "acid_303"}
    assert expected.issubset(set(SYNTH_PRESETS))

    tl = Timeline(bpm=120.0, beats_per_bar=4)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.8, velocity=105),
        NoteEvent(pitch=55, start_beat=0.5, duration_beats=0.8, velocity=100),
    ]

    for preset in sorted(expected):
        synth = Synth(preset)
        buf = synth.render(notes, timeline=tl, duration_beats=2.0)
        assert buf.shape == (2, SAMPLE_RATE), f"{preset}: bad shape {buf.shape}"
        assert buf.data.dtype == np.float32
        peak = float(np.max(np.abs(buf.data)))
        assert peak > 0.01, f"{preset}: silent output (peak={peak})"


def test_faust_sfx_render_all_eight_generators() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS

    expected = {
        "riser",
        "downlifter",
        "sub_drop",
        "impact",
        "laser",
        "wind",
        "vinyl_crackle",
        "shimmer",
    }
    assert expected.issubset(set(SFX_PRESETS))

    for kind in sorted(expected):
        buf = SFX.render(kind, duration_seconds=1.5)
        assert buf.shape == (2, int(1.5 * SAMPLE_RATE)), f"{kind}: bad shape {buf.shape}"
        assert buf.data.dtype == np.float32
        peak = float(np.max(np.abs(buf.data)))
        assert peak > 0.005, f"{kind}: silent output (peak={peak})"

    # Envelope direction sanity: riser swells up, downlifter decays down
    riser = SFX.render("riser", duration_seconds=2.0)
    q = riser.num_samples // 4
    rms_start = float(np.sqrt(np.mean(riser.data[:, :q] ** 2)))
    rms_end = float(np.sqrt(np.mean(riser.data[:, -q:] ** 2)))
    assert rms_end > rms_start * 2.0

    down = SFX.render("downlifter", duration_seconds=2.0)
    rms_d_start = float(np.sqrt(np.mean(down.data[:, :q] ** 2)))
    rms_d_end = float(np.sqrt(np.mean(down.data[:, -q:] ** 2)))
    assert rms_d_start > rms_d_end * 2.0


def test_eight_bar_arrangement_mixes_sf2_drums_faust_synths_and_riser(tmp_path: Path) -> None:
    import numpy as np
    import pyloudnorm as pyln

    from vibewhl import (
        SAMPLE_RATE,
        SFX,
        AudioBuffer,
        FXChain,
        NoteEvent,
        Session,
        SoundFont,
        Synth,
        measure_true_peak_dbtp,
    )

    session = Session(bpm=128.0, bars=8, title="Milestone 2 8-Bar Demo")
    tl = session.timeline

    # 1. SF2 2-bar drum pattern tiled 4x across 8 bars
    sf = SoundFont.default()
    drum_2bar_notes: list[NoteEvent] = []
    for beat in range(8):
        drum_2bar_notes.append(NoteEvent(pitch=36, start_beat=float(beat), duration_beats=0.4, velocity=118, channel=9))
        drum_2bar_notes.append(NoteEvent(pitch=42, start_beat=beat + 0.5, duration_beats=0.2, velocity=85, channel=9))
        if beat % 2 == 1:
            drum_2bar_notes.append(NoteEvent(pitch=38, start_beat=float(beat), duration_beats=0.4, velocity=112, channel=9))
    drum_2bar = sf.render(drum_2bar_notes, timeline=tl, duration_beats=8.0)
    drums_8bar = AudioBuffer(np.tile(drum_2bar.data, (1, 4))).pad_or_trim(session.total_samples)

    # 2. Faust reese_bass across 8 bars (Am - F - C - G, 2 bars each)
    bass_notes = [
        NoteEvent(pitch=33, start_beat=0.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=29, start_beat=8.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=36, start_beat=16.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=31, start_beat=24.0, duration_beats=7.8, velocity=110),
    ]
    bass_buf = Synth("reese_bass").render(bass_notes, timeline=tl, duration_beats=32.0)

    # 3. Faust supersaw lead chords on bars 4..8 (drop section)
    lead_notes = [
        NoteEvent(pitch=57, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=60, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=64, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=62, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=65, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=69, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=60, start_beat=24.0, duration_beats=7.5, velocity=100),
        NoteEvent(pitch=64, start_beat=24.0, duration_beats=7.5, velocity=100),
        NoteEvent(pitch=67, start_beat=24.0, duration_beats=7.5, velocity=100),
    ]
    lead_buf = Synth("supersaw").render(lead_notes, timeline=tl, duration_beats=32.0)

    # 4. 4-bar procedural riser leading into the bar-4 drop
    riser_buf = SFX.render("riser", duration_seconds=tl.bars_to_seconds(4.0))

    session.add_track("drums", drums_8bar, gain_db=0.0)
    session.add_track("bass", bass_buf, gain_db=-2.0, fx=FXChain().highpass(32.0))
    session.add_track(
        "lead",
        lead_buf,
        gain_db=-4.0,
        fx=FXChain().highpass(180.0).reverb(room_size=0.5, wet_level=0.22, dry_level=0.85),
    )
    session.add_track("riser", riser_buf, gain_db=-6.0, offset_beats=0.0)
    session.add_sidechain(target="bass", trigger="drums", threshold_db=-22.0, ratio=7.0)

    bundle = session.render(
        out_dir=tmp_path / "eight_bar_demo",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
    )

    assert bundle.mix_path.exists()
    for stem_name in ("drums", "bass", "lead", "riser"):
        assert (bundle.stems_dir / f"{stem_name}.wav").exists()

    lufs = float(pyln.Meter(SAMPLE_RATE).integrated_loudness(bundle.mix.to_frames_channels().astype(np.float64)))
    tp = measure_true_peak_dbtp(bundle.mix)
    assert abs(lufs - (-10.5)) <= 0.2
    assert tp <= -1.0


def test_soundfont_fluidsynth_7thorder_sinc_and_float32_and_meltysynth_banks(tmp_path: Path) -> None:
    """SoundFont enables INTERP_7THORDER + fluid_synth_write_float on FluidSynth and forwards banks on MeltySynth."""
    import ctypes
    from unittest.mock import patch

    import numpy as np

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments import soundfont as sf_mod
    from vibewhl.instruments.soundfont import INTERP_7THORDER, SoundFont

    dummy_sf2 = tmp_path / "dummy.sf2"
    dummy_sf2.write_bytes(b"RIFF")

    # 1. Verify FluidSynth configures INTERP_7THORDER and renders float32 via fluid_synth_write_float
    interp_calls: list[tuple[object, int, int]] = []
    write_float_calls: list[int] = []
    get_samples_called = False

    class _FakeFL:
        @staticmethod
        def fluid_synth_set_interp_method(synth_ptr: object, chan: int, method: int) -> int:
            interp_calls.append((synth_ptr, chan, method))
            return 0

        @staticmethod
        def fluid_synth_write_float(
            _synth_ptr: object,
            length: int,
            lout: int,
            _loff: int,
            _lincr: int,
            rout: int,
            _roff: int,
            _rincr: int,
        ) -> int:
            write_float_calls.append(length)
            l_arr = (ctypes.c_float * length).from_address(lout)
            r_arr = (ctypes.c_float * length).from_address(rout)
            for i in range(length):
                l_arr[i] = 0.25
                r_arr[i] = -0.25
            return 0

    class _FakeFluidSynth:
        def __init__(self, gain: float = 0.65, samplerate: float = 48000.0) -> None:
            self.synth = 0x1234
            self.gain = gain
            self.samplerate = samplerate

        def setting(self, _key: str, _val: object) -> None:
            return None

        def sfload(self, _path: str) -> int:
            return 1

        def program_select(self, _ch: int, _sfid: int, _bank: int, _prog: int) -> None:
            return None

        def noteon(self, _ch: int, _pitch: int, _vel: int) -> None:
            return None

        def noteoff(self, _ch: int, _pitch: int) -> None:
            return None

        def cc(self, _ch: int, _ctrl: int, _val: int) -> None:
            return None

        def pitch_bend(self, _ch: int, _val: int) -> None:
            return None

        def get_samples(self, _chunk: int) -> np.ndarray:
            nonlocal get_samples_called
            get_samples_called = True
            return np.zeros(_chunk * 2, dtype=np.int16)

        def delete(self) -> None:
            return None

    class _FakeFSModule:
        _fl = _FakeFL()
        Synth = _FakeFluidSynth

    with patch.object(sf_mod, "_fs", _FakeFSModule()), patch.object(sf_mod, "_HAS_FLUIDSYNTH", True):
        inst_fs = SoundFont(dummy_sf2, backend="fluidsynth")
        tl = Timeline(bpm=120.0)
        buf_fs = inst_fs.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)],
            timeline=tl,
            duration_seconds=0.05,
        )
        assert interp_calls == [(0x1234, -1, INTERP_7THORDER)]
        assert sum(write_float_calls) == buf_fs.num_samples
        assert not get_samples_called
        assert buf_fs.data.dtype == np.float32
        assert np.allclose(buf_fs.data[0], 0.25)
        assert np.allclose(buf_fs.data[1], -0.25)

    # 2. Verify MeltySynth accepts and applies `banks` via MIDI CC0 Bank Select
    midi_msgs: list[tuple[int, int, int, int]] = []

    class _FakeMeltySynth:
        def __init__(self, _sf: object, _settings: object) -> None:
            return None

        def process_midi_message(self, ch: int, cmd: int, data1: int, data2: int) -> None:
            midi_msgs.append((ch, cmd, data1, data2))

        def note_on(self, _ch: int, _pitch: int, _vel: int) -> None:
            return None

        def note_off(self, _ch: int, _pitch: int) -> None:
            return None

        def render(self, _l_arr: object, _r_arr: object) -> None:
            return None

    with (
        patch.object(sf_mod, "_load_meltysynth_cached", return_value=object()),
        patch.object(sf_mod.ms, "Synthesizer", _FakeMeltySynth),
    ):
        inst_ms = SoundFont(dummy_sf2, backend="meltysynth")
        tl = Timeline(bpm=120.0)
        inst_ms.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100, channel=0)],
            timeline=tl,
            duration_seconds=0.05,
            programs={0: 5},
            banks={0: 2, 9: 128},
        )
        # Bank select CC0 must be sent before program change
        assert (0, 0xB0, 0x00, 2) in midi_msgs
        assert (9, 0xB0, 0x00, 0) in midi_msgs
        assert (0, 0xC0, 5, 0) in midi_msgs
        assert midi_msgs.index((0, 0xB0, 0x00, 2)) < midi_msgs.index((0, 0xC0, 5, 0))





