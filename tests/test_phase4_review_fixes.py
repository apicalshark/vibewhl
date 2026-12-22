"""Regression tests for Phase 4 code review fixes."""

from __future__ import annotations

import pytest

from vibewhl.instruments._tuning import resolve_note_hz


class TestTuningSignatureInspection:
    def test_two_arg_method_receives_zero_cents(self) -> None:
        calls: list[tuple[int, float]] = []

        class TwoArgTuning:
            def note_to_hz(self, pitch: int, cents: float) -> float:
                calls.append((pitch, cents))
                return 440.0 * (2.0 ** ((pitch - 69 + cents / 100.0) / 12.0))

        hz = resolve_note_hz(69, 0.0, TwoArgTuning())
        assert hz == pytest.approx(440.0)
        assert calls == [(69, 0.0)]

    def test_one_arg_method_applies_cents_multiplier(self) -> None:
        calls: list[int] = []

        class OneArgTuning:
            def note_to_hz(self, pitch: int) -> float:
                calls.append(pitch)
                return 440.0

        hz = resolve_note_hz(69, 100.0, OneArgTuning())
        assert calls == [69]
        assert hz == pytest.approx(440.0 * (2.0 ** (100.0 / 1200.0)))

    def test_type_error_inside_two_arg_method_propagates(self) -> None:
        class BrokenTwoArgTuning:
            def note_to_hz(self, pitch: int, cents: float = 0.0) -> float:
                raise TypeError("internal bug in tuning")

        with pytest.raises(TypeError, match="internal bug in tuning"):
            resolve_note_hz(69, 25.0, BrokenTwoArgTuning())


class TestWavetableFixes:
    def test_mipmap_harmonic_limit_excludes_aliasing_at_midi_108(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.instruments.wavetable import (
            _select_mipmap,
            build_bandlimited_mipmaps,
        )

        # Sawtooth-like rich waveform with harmonics up to Nyquist of base table
        n = 2048
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        saw = 2.0 * t - 1.0
        mipmaps = build_bandlimited_mipmaps(saw)

        freq_c8 = 440.0 * (2.0 ** ((108 - 69) / 12.0))  # ~4186.01 Hz
        tbl = _select_mipmap(mipmaps, freq_c8)
        spec = np.abs(np.fft.rfft(tbl))
        # Any harmonic k with k * freq_c8 > SAMPLE_RATE / 2 must have ~0 energy
        for k in range(1, spec.size):
            if k * freq_c8 > SAMPLE_RATE * 0.5:
                assert spec[k] < 1e-4, f"Harmonic {k} ({k * freq_c8:.1f} Hz) exceeds Nyquist"

    def test_render_voice_selects_mipmap_for_upward_bend_and_unison(self) -> None:
        import numpy as np

        from vibewhl.instruments import wavetable as wt_mod

        selected_freqs: list[float] = []
        orig_select = wt_mod._select_mipmap

        def spy_select(mipmaps, freq_hz: float):
            selected_freqs.append(freq_hz)
            return orig_select(mipmaps, freq_hz)

        synth = wt_mod.WavetableSynth("saw", unison_detune_cents=120.0)
        pb = np.linspace(0.0, 12.0, 256, dtype=np.float32)  # +1 octave bend
        wt_mod._select_mipmap = spy_select
        try:
            synth._render_voice(440.0, 256, 256, pb_semis_curve=pb)
        finally:
            wt_mod._select_mipmap = orig_select

        expected_max = 440.0 * 2.0 * (2.0 ** (120.0 / 1200.0))
        assert selected_freqs
        assert selected_freqs[0] >= expected_max - 1e-3

    def test_empty_control_arrays_produce_zeros_without_pad_error(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.wavetable import WavetableSynth

        synth = WavetableSynth("saw", wavetable_b="tri", morph_mod=np.array([], dtype=np.float32))
        notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5)]
        buf = synth.render(
            notes,
            timeline=Timeline(bpm=120.0),
            param_automation={
                "morph": np.array([], dtype=np.float32),
                "cutoff_hz": np.array([], dtype=np.float32),
            },
        )
        assert buf.num_samples > 0
        assert np.all(np.isfinite(buf.data))

    def test_modulated_resonant_lowpass_matches_per_block_reference(self) -> None:
        import numpy as np
        from scipy import signal

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.instruments.wavetable import (
            _adsr_curve,
            _apply_resonant_lowpass,
            _rbj_lowpass_sos,
            _rbj_lowpass_sos_batch,
        )

        def reference_per_block(
            stereo: np.ndarray,
            cutoff_curve_hz: np.ndarray,
            resonance_q: float,
        ) -> np.ndarray:
            if cutoff_curve_hz.size == 0 or stereo.shape[1] == 0:
                return stereo
            n = stereo.shape[1]
            block = 128
            out = np.zeros_like(stereo)
            zi = np.zeros((1, 2, 2), dtype=np.float64)
            for pos in range(0, n, block):
                end = min(n, pos + block)
                fc = float(cutoff_curve_hz[min(pos + (end - pos) // 2, cutoff_curve_hz.size - 1)])
                sos = _rbj_lowpass_sos(fc, resonance_q)
                y_l, zi[:, 0, :] = signal.sosfilt(
                    sos, stereo[0, pos:end].astype(np.float64), zi=zi[:, 0, :]
                )
                y_r, zi[:, 1, :] = signal.sosfilt(
                    sos, stereo[1, pos:end].astype(np.float64), zi=zi[:, 1, :]
                )
                out[0, pos:end] = y_l.astype(np.float32)
                out[1, pos:end] = y_r.astype(np.float32)
            return out

        # 1. Batch SOS matches scalar _rbj_lowpass_sos
        test_fcs = np.array([10.0, 30.0, 440.0, 2500.0, 18000.0, 30000.0], dtype=np.float64)
        for q_val in (0.1, 0.707, 4.5, 20.0):
            batch = _rbj_lowpass_sos_batch(test_fcs, q_val)
            assert batch.shape == (test_fcs.size, 1, 6)
            for i, fc in enumerate(test_fcs):
                np.testing.assert_allclose(batch[i], _rbj_lowpass_sos(float(fc), q_val), rtol=1e-12, atol=1e-12)

        rng = np.random.default_rng(42)

        # 2. Filter ADSR with constant sustain plateau + trailing partial block (< 128 samples)
        n_adsr = 128 * 30 + 37
        stereo_adsr = rng.uniform(-0.5, 0.5, size=(2, n_adsr)).astype(np.float32)
        env = _adsr_curve(
            128 * 22,
            n_adsr,
            attack_s=0.01,
            decay_s=0.03,
            sustain=0.25,
            release_s=0.02,
        ).astype(np.float64)
        fc_adsr = 400.0 * np.power(2.0, 3.0 * env)
        got_adsr = _apply_resonant_lowpass(stereo_adsr, fc_adsr, 3.5)
        ref_adsr = reference_per_block(stereo_adsr, fc_adsr, 3.5)
        assert got_adsr.dtype == np.float32
        assert got_adsr.shape == stereo_adsr.shape
        np.testing.assert_allclose(got_adsr, ref_adsr, atol=1e-4, rtol=1e-4)

        # 3. Fast sweep with clamped endpoints and short trailing block
        n_sweep = 128 * 10 + 19
        stereo_sweep = rng.uniform(-0.5, 0.5, size=(2, n_sweep)).astype(np.float32)
        fc_sweep = np.linspace(10.0, SAMPLE_RATE * 0.6, n_sweep, dtype=np.float64)
        got_sweep = _apply_resonant_lowpass(stereo_sweep, fc_sweep, 6.0)
        ref_sweep = reference_per_block(stereo_sweep, fc_sweep, 6.0)
        np.testing.assert_allclose(got_sweep, ref_sweep, atol=1e-5, rtol=1e-5)

        # 4. Slow ramp (< 1.0 Hz per block) must not drift cumulatively
        n_slow = 128 * 40
        stereo_slow = rng.uniform(-0.5, 0.5, size=(2, n_slow)).astype(np.float32)
        fc_slow = np.linspace(800.0, 812.0, n_slow, dtype=np.float64)  # 0.3 Hz/block
        got_slow = _apply_resonant_lowpass(stereo_slow, fc_slow, 2.0)
        ref_slow = reference_per_block(stereo_slow, fc_slow, 2.0)
        np.testing.assert_allclose(got_slow, ref_slow, atol=2e-3, rtol=2e-3)

        # 5. Empty cutoff curve and empty stereo inputs return without error
        empty_fc = np.array([], dtype=np.float64)
        assert _apply_resonant_lowpass(stereo_sweep, empty_fc, 2.0) is stereo_sweep
        empty_stereo = np.zeros((2, 0), dtype=np.float32)
        assert _apply_resonant_lowpass(empty_stereo, fc_sweep, 2.0) is empty_stereo

    def test_render_voice_reuses_center_oscillator_evaluation(self) -> None:
        from vibewhl.instruments import wavetable as wt_mod

        call_count = 0
        orig_sample = wt_mod._sample_table

        def spy_sample(table, phase):
            nonlocal call_count
            call_count += 1
            return orig_sample(table, phase)

        synth = wt_mod.WavetableSynth("saw", unison_detune_cents=12.0)
        wt_mod._sample_table = spy_sample
        try:
            voice = synth._render_voice(440.0, 256, 256)
        finally:
            wt_mod._sample_table = orig_sample

        assert call_count == 3
        assert voice.shape == (2, 256)


class TestDrumKitFixes:
    def test_downward_tuning_minus_36_semitones_not_clamped_to_8000hz(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
        from vibewhl.instruments.drum_kit import DrumKit

        # 0.1s buffer -> at -36 semitones (ratio 0.125, src_rate 6000 Hz), output is 8x longer
        raw = AudioBuffer(np.ones((2, 4800), dtype=np.float32) * 0.5)
        kit = DrumKit({})
        kit.set_pad(36, raw, tune_semitones=-36.0)
        tuned = kit.pads[36]
        expected_len = round(4800 * (SAMPLE_RATE / 6000.0))  # 38400, NOT 28800 (8000 Hz clamp)
        assert abs(tuned.num_samples - expected_len) <= 16

    def test_empty_drum_pad_rejected_without_mutating_existing_pad(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import AudioBuffer
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.drum_kit import DrumKit, DrumPad

        raw = AudioBuffer(np.ones((2, 1000), dtype=np.float32) * 0.5)
        kit = DrumKit({36: raw})
        with pytest.raises(ValueError, match="layer"):
            kit.set_pad(36, DrumPad(layers=[]))

        # Both pads and pad_configs still point to original valid pad, and render succeeds
        assert kit.pads[36].num_samples == 1000
        assert len(kit.pad_configs[36].layers) == 1
        buf = kit.render([NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25)], timeline=Timeline(bpm=120.0))
        assert float(np.max(np.abs(buf.data))) > 0.1

    def test_set_pad_drum_pad_roundtrip_no_double_processing_and_rejects_kwargs(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import AudioBuffer
        from vibewhl.instruments.drum_kit import DrumKit

        raw = AudioBuffer(np.ones((2, 1000), dtype=np.float32) * 0.5)
        kit = DrumKit({})
        kit.set_pad(36, raw, gain_db=-6.0)
        cfg = kit.pad_configs[36]
        peak_before = float(np.max(np.abs(cfg.primary_buffer.data)))

        # Passing DrumPad from pad_configs back into set_pad does not double-process
        kit.set_pad(37, cfg)
        assert float(np.max(np.abs(kit.pads[37].data))) == pytest.approx(peak_before)

        # Passing processing kwargs with a pre-processed DrumPad is rejected
        with pytest.raises(ValueError):
            kit.set_pad(38, cfg, gain_db=-6.0)

    def test_round_robin_tracks_independently_per_velocity_pool(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import AudioBuffer
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.drum_kit import DrumKit

        soft_a = AudioBuffer(np.full((2, 200), 0.1, dtype=np.float32))
        soft_b = AudioBuffer(np.full((2, 200), 0.2, dtype=np.float32))
        loud_a = AudioBuffer(np.full((2, 200), 0.6, dtype=np.float32))
        loud_b = AudioBuffer(np.full((2, 200), 0.9, dtype=np.float32))

        kit = DrumKit({})
        kit.set_pad(
            38,
            [
                (1, 64, soft_a),
                (1, 64, soft_b),
                (65, 127, loud_a),
                (65, 127, loud_b),
            ],
        )
        # Alternating soft, loud, soft, loud -> should hit soft_a, loud_a, soft_b, loud_b
        tl = Timeline(bpm=120.0)
        notes = [
            NoteEvent(pitch=38, start_beat=0.0, duration_beats=0.1, velocity=50),
            NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.1, velocity=100),
            NoteEvent(pitch=38, start_beat=2.0, duration_beats=0.1, velocity=50),
            NoteEvent(pitch=38, start_beat=3.0, duration_beats=0.1, velocity=100),
        ]
        buf = kit.render(notes, timeline=tl, duration_beats=4.0)
        s0 = tl.beats_to_samples(0.0)
        s1 = tl.beats_to_samples(1.0)
        s2 = tl.beats_to_samples(2.0)
        s3 = tl.beats_to_samples(3.0)
        assert buf.data[0, s0 + 10] == pytest.approx(0.1 * (50 / 127.0), abs=1e-4)
        assert buf.data[0, s1 + 10] == pytest.approx(0.6 * (100 / 127.0), abs=1e-4)
        assert buf.data[0, s2 + 10] == pytest.approx(0.2 * (50 / 127.0), abs=1e-4)
        assert buf.data[0, s3 + 10] == pytest.approx(0.9 * (100 / 127.0), abs=1e-4)


class TestSFZFixes:
    def _write_wav(self, path, data) -> None:
        import soundfile as sf

        from vibewhl.core.buffer import SAMPLE_RATE

        sf.write(str(path), data, SAMPLE_RATE, subtype="FLOAT")

    def test_non_finite_opcodes_rejected_without_overflow(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.instruments.sfz import parse_sfz

        wav = tmp_path / "a.wav"
        self._write_wav(wav, np.zeros((480, 2), dtype=np.float32))
        sfz = tmp_path / "bad_nums.sfz"
        sfz.write_text(
            "<region> sample=a.wav key=60 group=inf off_by=nan "
            "xfin_lovel=inf xfin_hivel=nan xfout_lovel=inf xfout_hivel=-inf "
            "cutoff=nan resonance=inf lorand=nan hirand=inf amp_random=inf rt_decay=nan "
            "amp_velcurve_64=nan cutoff_cc1=inf\n",
            encoding="utf-8",
        )
        regions = parse_sfz(sfz)
        assert len(regions) == 1
        r = regions[0]
        assert r.group is None
        assert r.off_by is None
        assert r.xfin_lovel == 0
        assert r.xfin_hivel == 0
        assert r.xfout_lovel == 127
        assert r.xfout_hivel == 127
        assert r.cutoff is None
        assert r.resonance == 0.0
        assert r.lorand == 0.0
        assert r.hirand == 1.0
        assert r.amp_random == 0.0
        assert r.rt_decay == 0.0
        assert r.amp_velcurve == {}
        assert r.cutoff_cc == {}

    def test_cutoff_cc_and_oncc_scope_precedence(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.instruments.sfz import parse_sfz

        wav = tmp_path / "a.wav"
        self._write_wav(wav, np.zeros((480, 2), dtype=np.float32))
        sfz = tmp_path / "precedence.sfz"
        # Global sets cutoff_cc1, group overrides with cutoff_oncc1, region overrides with cutoff_cc1
        sfz.write_text(
            "<global> cutoff_cc1=100\n"
            "<group> cutoff_oncc1=2400\n"
            "<region> sample=a.wav key=60 cutoff_cc1=600\n",
            encoding="utf-8",
        )
        regions = parse_sfz(sfz)
        assert regions[0].cutoff_cc[1] == pytest.approx(600.0)

    def test_cutoff_cc_holds_default_zero_before_first_event(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        # High-frequency tone (8 kHz) so a 400 Hz LPF attenuates it heavily, whereas +6000 cents opens it
        t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        tone = np.sin(2.0 * np.pi * 8000.0 * t).astype(np.float32)
        wav = tmp_path / "hi.wav"
        self._write_wav(wav, np.column_stack([tone, tone]))
        sfz = tmp_path / "flt.sfz"
        sfz.write_text(
            "<region> sample=hi.wav key=60 cutoff=400 cutoff_cc74=6000\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)  # 1 beat = 0.5s
        # Note plays beats 0..2; CC74=127 arrives at beat 1 (0.5s)
        buf = inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100)],
            timeline=tl,
            cc_events=[CCEvent(beat=1.0, controller=74, value=127)],
            duration_beats=2.0,
            tail_seconds=0.0,
        )
        # First 0.4s (before beat 1) should be dark (cutoff ~400 Hz), after 0.6s bright (cutoff opened)
        early_rms = float(np.sqrt(np.mean(buf.data[:, 2000:16000] ** 2)))
        late_rms = float(np.sqrt(np.mean(buf.data[:, 28000:42000] ** 2)))
        assert late_rms > early_rms * 5.0

    def test_keyswitch_derived_from_release_regions_when_enabled(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        tone = np.full((SAMPLE_RATE // 4, 2), 0.5, dtype=np.float32)
        self._write_wav(tmp_path / "rel.wav", tone)
        sfz = tmp_path / "rel_sw.sfz"
        sfz.write_text(
            "<region> sample=rel.wav key=60 trigger=release sw_lokey=24 sw_hikey=25 sw_default=24 sw_last=25\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        # Without switching to 25, default_sw=24 means sw_last=25 does NOT match
        buf_def = inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5)],
            timeline=tl,
            enable_release_triggers=True,
            duration_beats=1.5,
        )
        assert float(np.max(np.abs(buf_def.data))) < 1e-6

        # Sending keyswitch note 25 activates sw_last=25
        buf_sw = inst.render(
            [
                NoteEvent(pitch=25, start_beat=0.0, duration_beats=0.1),
                NoteEvent(pitch=60, start_beat=0.25, duration_beats=0.5),
            ],
            timeline=tl,
            enable_release_triggers=True,
            duration_beats=1.5,
        )
        assert float(np.max(np.abs(buf_sw.data))) > 0.1

    def test_oneshot_downward_pitch_bend_extends_beyond_unbent_length(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        # 2000-sample one-shot -> at -12 semitones (0.5x speed), should last ~4000 samples
        tone = np.full((2000, 2), 0.5, dtype=np.float32)
        self._write_wav(tmp_path / "shot.wav", tone)
        sfz = tmp_path / "shot.sfz"
        sfz.write_text("<region> sample=shot.wav key=60 loop_mode=one_shot\n", encoding="utf-8")
        inst = SFZInstrument(sfz)
        buf = inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5)],
            timeline=Timeline(bpm=120.0),
            pitch_bends=[PitchBendEvent(beat=0.0, semitones=-12.0)],
            duration_seconds=0.2,
            tail_seconds=0.0,
        )
        # Sample 3000 is beyond unbent 2000 but well within bent ~4000
        assert float(np.max(np.abs(buf.data[:, 2500:3500]))) > 0.1

    def test_loop_sizing_handles_large_upward_pitch_bend(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        # Short 4000-sample looped tone; +12 semitones needs 2x source samples
        t = np.arange(4000, dtype=np.float32) / SAMPLE_RATE
        tone = np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        self._write_wav(tmp_path / "loop.wav", np.column_stack([tone, tone]))
        sfz = tmp_path / "loop.sfz"
        sfz.write_text(
            "<region> sample=loop.wav key=60 loop_mode=loop_continuous loop_start=500 loop_end=3500\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        buf = inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)],
            timeline=Timeline(bpm=120.0),
            pitch_bends=[PitchBendEvent(beat=0.0, semitones=12.0)],
            duration_beats=1.0,
            tail_seconds=0.0,
        )
        # Near end of 0.5s note (samples 20000..23000) must still have audio (not cut off at 1.35x)
        tail_rms = float(np.sqrt(np.mean(buf.data[:, 20000:23000] ** 2)))
        assert tail_rms > 0.05

    def test_explicit_lpf_2p_high_cutoff_with_resonance_is_not_bypassed(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        rng = np.random.default_rng(0)
        noise = rng.uniform(-0.3, 0.3, size=(SAMPLE_RATE // 2, 2)).astype(np.float32)
        self._write_wav(tmp_path / "n.wav", noise)
        sfz_no_flt = tmp_path / "no_flt.sfz"
        sfz_no_flt.write_text("<region> sample=n.wav key=60\n", encoding="utf-8")
        sfz_hi_res = tmp_path / "hi_res.sfz"
        sfz_hi_res.write_text(
            "<region> sample=n.wav key=60 fil_type=lpf_2p cutoff=21500 resonance=18\n",
            encoding="utf-8",
        )
        notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5)]
        tl = Timeline(bpm=120.0)
        b_no = SFZInstrument(sfz_no_flt).render(notes, timeline=tl, duration_beats=0.5, tail_seconds=0.0)
        b_res = SFZInstrument(sfz_hi_res).render(notes, timeline=tl, duration_beats=0.5, tail_seconds=0.0)
        assert float(np.max(np.abs(b_no.data - b_res.data))) > 1e-2

    def test_missing_sample_does_not_choke_earlier_voice(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        tone = np.full((SAMPLE_RATE, 2), 0.5, dtype=np.float32)
        self._write_wav(tmp_path / "open.wav", tone)
        sfz = tmp_path / "choke_missing.sfz"
        sfz.write_text(
            "<region> sample=open.wav key=46 group=1 off_by=2 loop_mode=one_shot\n"
            "<region> sample=does_not_exist.wav key=42 group=2 loop_mode=one_shot\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        buf = inst.render(
            [
                NoteEvent(pitch=46, start_beat=0.0, duration_beats=0.5),
                NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25),
            ],
            timeline=tl,
            duration_beats=1.5,
            tail_seconds=0.0,
        )
        # Missing sample on key 42 must NOT choke key 46 at beat 0.5 (sample 12000)
        after_rms = float(np.sqrt(np.mean(buf.data[:, 16000:24000] ** 2)))
        assert after_rms > 0.1

    def test_release_region_chokes_voice_started_between_note_on_and_off(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        tone = np.full((SAMPLE_RATE, 2), 0.5, dtype=np.float32)
        self._write_wav(tmp_path / "a.wav", tone)
        self._write_wav(tmp_path / "b.wav", tone)
        self._write_wav(tmp_path / "rel.wav", np.full((240, 2), 0.05, dtype=np.float32))
        sfz = tmp_path / "rel_choke.sfz"
        sfz.write_text(
            "<region> sample=a.wav key=60 loop_mode=one_shot\n"
            "<region> sample=rel.wav key=60 trigger=release group=9\n"
            "<region> sample=b.wav key=62 off_by=9 off_mode=fast loop_mode=one_shot\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        # Note 60 starts at beat 0, ends at beat 1.0 (release group=9 fires at beat 1.0 = 24000)
        # Note 62 starts at beat 0.5 (12000) with off_by=9; should be choked at beat 1.0!
        buf = inst.render(
            [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0),
                NoteEvent(pitch=62, start_beat=0.5, duration_beats=0.5),
            ],
            timeline=tl,
            enable_release_triggers=True,
            duration_beats=2.0,
            tail_seconds=0.0,
        )
        # Wait: note 60 is one_shot (1.0s = 48000 samples). To isolate note 62 being choked,
        # let's compare with enable_release_triggers=False: difference after beat 1.0 should be large
        buf_no_rel = inst.render(
            [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0),
                NoteEvent(pitch=62, start_beat=0.5, duration_beats=0.5),
            ],
            timeline=tl,
            enable_release_triggers=False,
            duration_beats=2.0,
            tail_seconds=0.0,
        )
        # After beat 1.1 (sample 26400), note 62 was choked in `buf` so `buf` is quieter than `buf_no_rel`
        rms_choked = float(np.sqrt(np.mean(buf.data[:, 26400:36000] ** 2)))
        rms_unchoked = float(np.sqrt(np.mean(buf_no_rel.data[:, 26400:36000] ** 2)))
        assert rms_unchoked > rms_choked * 1.4

    def test_release_regions_apply_lorand_hirand(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        self._write_wav(tmp_path / "r1.wav", np.full((1000, 2), 0.2, dtype=np.float32))
        self._write_wav(tmp_path / "r2.wav", np.full((1000, 2), 0.8, dtype=np.float32))
        sfz = tmp_path / "rel_rand.sfz"
        sfz.write_text(
            "<region> sample=r1.wav key=60 trigger=release lorand=0.0 hirand=0.5\n"
            "<region> sample=r2.wav key=60 trigger=release lorand=0.5 hirand=1.0\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        buf = inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=127)],
            timeline=tl,
            enable_release_triggers=True,
            duration_beats=1.0,
            tail_seconds=0.0,
            gain=1.0,
        )
        # Exactly ONE of r1 (0.2) or r2 (0.8) must fire, NOT both summed (1.0)
        peak = float(np.max(np.abs(buf.data)))
        assert peak < 0.85

    def test_corrupt_release_sample_does_not_invoke_ffmpeg_or_fail_attacks(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        self._write_wav(tmp_path / "atk.wav", np.full((SAMPLE_RATE // 4, 2), 0.5, dtype=np.float32))
        (tmp_path / "bad_rel.wav").write_bytes(b"not a valid audio file at all")
        sfz = tmp_path / "corrupt_rel.sfz"
        sfz.write_text(
            "<region> sample=atk.wav key=60\n"
            "<region> sample=bad_rel.wav key=60 trigger=release\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        buf = inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25)],
            timeline=Timeline(bpm=120.0),
            enable_release_triggers=True,
            duration_beats=1.0,
        )
        assert float(np.max(np.abs(buf.data))) > 0.1


class TestFaustSynthFixes:
    def test_cc_curve_sr_holds_default_before_first_event_and_applies_at_beat_zero(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import CCEvent, Timeline
        from vibewhl.instruments.faust_synths import _build_cc_curve_sr

        tl = Timeline(bpm=120.0)  # 1 beat = 0.5s
        sr = 1000
        # First event at beat 1.0 (sample 500) -> samples 0..499 must hold default_val (0)
        c_late = _build_cc_curve_sr(
            [CCEvent(beat=1.0, controller=74, value=127)], 74, 0, tl, 1000, sr
        )
        assert float(np.max(c_late[:490])) == pytest.approx(0.0)
        assert float(c_late[500]) == pytest.approx(1.0)

        # Event at beat 0.0 -> applies immediately at sample 0
        c_zero = _build_cc_curve_sr(
            [CCEvent(beat=0.0, controller=74, value=127), CCEvent(beat=1.0, controller=74, value=0)],
            74,
            0,
            tl,
            1000,
            sr,
        )
        assert float(c_zero[0]) == pytest.approx(1.0)
        assert float(c_zero[250]) == pytest.approx(0.5, abs=0.02)
        assert float(c_zero[500]) == pytest.approx(0.0)

    def test_voice_stealing_truncates_stolen_gate_at_replacement_release(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        # Simple instant-release sine DSP so audio stops immediately when gate drops
        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gain = hslider("gain", 0.5, 0, 1, 0.01);
gate = button("gate");
process = (os.osc(freq) * gain * gate) <: _, _;
effect = _, _;
"""
        synth = Synth("test_steal", dsp_code=dsp, num_voices=1)
        tl = Timeline(bpm=120.0)  # 1 beat = 0.5s
        # Note A: 0.0..2.0 (1.0s), Note B steals lane 0 at 0.25..0.50 (0.125s..0.25s)
        notes = [
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, fine_pitch_cents=1.0),
            NoteEvent(pitch=72, start_beat=0.25, duration_beats=0.25, fine_pitch_cents=1.0),
        ]
        buf = synth.render(notes, timeline=tl, duration_beats=2.0)
        # After beat 0.75 (0.375s = sample 18000), Note B has ended and Note A was stolen -> must be silent
        after_rms = float(np.sqrt(np.mean(buf.data[:, int(0.4 * SAMPLE_RATE) :] ** 2)))
        assert after_rms < 1e-4

    def test_short_note_between_block_boundaries_still_triggers(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gain = hslider("gain", 0.5, 0, 1, 0.01);
gate = button("gate");
process = (os.osc(freq) * gain * gate) <: _, _;
effect = _, _;
"""
        synth = Synth("test_short", dsp_code=dsp, num_voices=2)
        tl = Timeline(bpm=120.0)  # 1 beat = 0.5s = 24000 samples
        # Start at sample 10, end at sample 40 (wholly inside [0, 64) block)
        start_beat = 10.0 / (0.5 * SAMPLE_RATE)
        dur_beats = 30.0 / (0.5 * SAMPLE_RATE)
        notes = [NoteEvent(pitch=69, start_beat=start_beat, duration_beats=dur_beats, fine_pitch_cents=1.0)]
        buf = synth.render(notes, timeline=tl, duration_seconds=0.05)
        assert float(np.max(np.abs(buf.data))) > 0.1

    def test_expressive_path_applies_global_faust_effect_once(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gain = hslider("gain", 0.5, 0, 1, 0.01);
gate = button("gate");
process = (os.osc(freq) * gain * gate) <: _, _;
effect = *(0.2), *(0.2);
"""
        synth = Synth("test_fx", dsp_code=dsp, num_voices=2)
        tl = Timeline(bpm=120.0)
        notes = [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127, fine_pitch_cents=1.0)]
        buf = synth.render(notes, timeline=tl, duration_beats=0.5)
        # Global effect multiplies by 0.2 -> peak must be ~0.2, not ~1.0
        peak = float(np.max(np.abs(buf.data)))
        assert 0.15 < peak < 0.25

    def test_multichannel_cc_and_pitch_bend_isolated_per_channel(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        tl = Timeline(bpm=120.0)
        synth = Synth("supersaw")
        # Channel 0 note plays at full volume; channel 1 has CC7=0 (muted)
        notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100, channel=0)]
        buf_clean = synth.render(notes, timeline=tl, duration_beats=0.5)
        buf_other_ch_cc = synth.render(
            notes,
            timeline=tl,
            duration_beats=0.5,
            cc_events=[CCEvent(beat=0.0, controller=7, value=0, channel=1)],
        )
        # Channel 1 CC7=0 must NOT mute channel 0's audio!
        assert float(np.max(np.abs(buf_other_ch_cc.data))) == pytest.approx(
            float(np.max(np.abs(buf_clean.data))), rel=1e-3
        )

    def test_unsorted_expression_points_are_sorted_by_offset(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline
        from vibewhl.instruments.faust_synths import Synth

        tl = Timeline(bpm=120.0)
        synth = Synth("supersaw")
        n_sorted = NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=1.0,
            expression=NoteExpression(
                pitch=[(0.0, 0.0), (0.5, 200.0), (1.0, 400.0)],
                pressure=[(0.0, 0.2), (0.5, 0.8), (1.0, 1.0)],
            ),
        )
        n_unsorted = NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=1.0,
            expression=NoteExpression(
                pitch=[(1.0, 400.0), (0.0, 0.0), (0.5, 200.0)],
                pressure=[(1.0, 1.0), (0.0, 0.2), (0.5, 0.8)],
            ),
        )
        b1 = synth.render([n_sorted], timeline=tl, duration_beats=1.0)
        b2 = synth.render([n_unsorted], timeline=tl, duration_beats=1.0)
        assert float(np.max(np.abs(b1.data - b2.data))) < 1e-5

    def test_inferred_duration_extends_for_known_cc64_release(self) -> None:
        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        tl = Timeline(bpm=120.0)  # 1 beat = 0.5s
        synth = Synth("rhodes_ep")
        # Note ends at beat 0.5 (0.25s), sustain held from 0.0 until beat 2.0 (1.0s)
        notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5)]
        ccs = [
            CCEvent(beat=0.0, controller=64, value=127),
            CCEvent(beat=2.0, controller=64, value=0),
        ]
        buf = synth.render(notes, timeline=tl, cc_events=ccs, tail_seconds=0.1)
        # Must be at least 1.0s + 0.1s = 1.1s (52800 samples), not 0.35s
        assert buf.num_samples >= round(1.09 * SAMPLE_RATE)

    def test_vocal_formant_reads_note_expression_timbre(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline
        from vibewhl.instruments.faust_synths import Synth

        tl = Timeline(bpm=120.0)
        synth = Synth("vocal_formant")
        n_low = NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=1.0,
            expression=NoteExpression(timbre=[(0.0, 0.0), (1.0, 0.0)]),
        )
        n_high = NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=1.0,
            expression=NoteExpression(timbre=[(0.0, 1.0), (1.0, 1.0)]),
        )
        b_low = synth.render([n_low], timeline=tl, duration_beats=1.0)
        b_high = synth.render([n_high], timeline=tl, duration_beats=1.0)
        assert float(np.max(np.abs(b_low.data - b_high.data))) > 1e-2

    def test_pressure_zero_at_release_stays_muted_during_dsp_release_tail(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline
        from vibewhl.instruments.faust_synths import Synth

        # Long release DSP so if gain jumps back up at note-off, audio reappears loudly
        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gain = hslider("gain", 0.5, 0, 1, 0.01);
gate = button("gate");
env = en.adsr(0.005, 0.05, 1.0, 0.5, gate);
process = (os.osc(freq) * gain * env) <: _, _;
effect = _, _;
"""
        synth = Synth("test_pres", dsp_code=dsp, num_voices=1)
        tl = Timeline(bpm=120.0)
        note = NoteEvent(
            pitch=69,
            start_beat=0.0,
            duration_beats=0.5,
            velocity=127,
            expression=NoteExpression(pressure=[(0.0, 0.0), (0.5, 0.0)]),
        )
        buf = synth.render([note], timeline=tl, duration_beats=1.5)
        # During release tail (0.3s..0.7s), gain must stay 0.0 (not jump back to 1.0!)
        tail_rms = float(np.sqrt(np.mean(buf.data[:, int(0.3 * SAMPLE_RATE) :] ** 2)))
        assert tail_rms < 1e-4

    def test_expressive_note_at_or_beyond_render_length_is_skipped(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gain = hslider("gain", 0.5, 0, 1, 0.01);
gate = button("gate");
process = (os.osc(freq) * gain * gate) <: _, _;
effect = _, _;
"""
        synth = Synth("test_oob", dsp_code=dsp, num_voices=1)
        tl = Timeline(bpm=120.0)
        # Note starts at beat 2.0 (1.0s), render duration is only 0.5s
        notes = [NoteEvent(pitch=69, start_beat=2.0, duration_beats=1.0, fine_pitch_cents=1.0)]
        buf = synth.render(notes, timeline=tl, duration_seconds=0.5)
        assert float(np.max(np.abs(buf.data))) < 1e-6


class TestPhase4Round2DrumAndWavetable:
    def test_pad_configs_returns_defensive_copies_preventing_mutation(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import AudioBuffer
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.drum_kit import DrumKit

        raw = AudioBuffer(np.ones((2, 500), dtype=np.float32) * 0.5)
        kit = DrumKit({36: raw})
        leaked = kit.pad_configs[36]
        leaked.layers.clear()

        # Installed pad must remain untouched and renderable
        assert len(kit.pad_configs[36].layers) == 1
        assert kit.pads[36].num_samples == 500
        buf = kit.render([NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25)], timeline=Timeline(bpm=120.0))
        assert float(np.max(np.abs(buf.data))) > 0.1

    def test_custom_wavetable_high_freq_fallback_is_fundamental_only(self) -> None:
        import numpy as np

        from vibewhl.instruments.wavetable import (
            _select_mipmap,
            build_bandlimited_mipmaps,
        )

        n = 2048
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        saw = 2.0 * t - 1.0
        mipmaps = build_bandlimited_mipmaps(saw)

        # Above 12 kHz (e.g. 15 kHz), 2nd harmonic (30 kHz) exceeds 24 kHz Nyquist -> fundamental only
        tbl_hi = _select_mipmap(mipmaps, 15000.0)
        spec = np.abs(np.fft.rfft(tbl_hi))
        assert spec[1] > 1e-2
        assert float(np.max(spec[2:])) < 1e-4

        # Lower notes (e.g. 440 Hz) still get rich harmonics
        tbl_lo = _select_mipmap(mipmaps, 440.0)
        spec_lo = np.abs(np.fft.rfft(tbl_lo))
        assert float(np.max(spec_lo[2:])) > 1e-1

    def test_wavetable_empty_secondary_string_treated_as_none(self) -> None:
        from vibewhl.instruments.wavetable import WavetableSynth

        synth = WavetableSynth("saw", wavetable_b="")
        assert synth.wavetable_b is None
        assert synth._mipmaps_b is None

    def test_wavetable_pitch_bend_isolated_per_channel(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
        from vibewhl.instruments.wavetable import WavetableSynth

        synth = WavetableSynth("saw", unison_detune_cents=0.0)
        tl = Timeline(bpm=120.0)
        notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, channel=0)]
        b_clean = synth.render(notes, timeline=tl, duration_beats=0.5)
        b_other_ch = synth.render(
            notes,
            timeline=tl,
            duration_beats=0.5,
            pitch_bends=[PitchBendEvent(beat=0.0, semitones=12.0, channel=1)],
        )
        assert float(np.max(np.abs(b_clean.data - b_other_ch.data))) < 1e-6


class TestPhase4Round2SFZ:
    def _write_wav(self, path, data) -> None:
        import soundfile as sf

        from vibewhl.core.buffer import SAMPLE_RATE

        sf.write(str(path), data, SAMPLE_RATE, subtype="FLOAT")

    def test_cutoff_cc_isolated_per_channel(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        t = np.arange(SAMPLE_RATE // 2, dtype=np.float32) / SAMPLE_RATE
        tone = np.sin(2.0 * np.pi * 8000.0 * t).astype(np.float32)
        self._write_wav(tmp_path / "hi.wav", np.column_stack([tone, tone]))
        sfz = tmp_path / "flt_ch.sfz"
        sfz.write_text("<region> sample=hi.wav key=60 cutoff=400 cutoff_cc74=6000\n", encoding="utf-8")
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, channel=0)]
        b_clean = inst.render(notes, timeline=tl, duration_beats=1.0, tail_seconds=0.0)
        b_other_ch = inst.render(
            notes,
            timeline=tl,
            cc_events=[CCEvent(beat=0.0, controller=74, value=127, channel=1)],
            duration_beats=1.0,
            tail_seconds=0.0,
        )
        # Channel 1 CC74=127 must NOT open filter for channel 0 note
        assert float(np.max(np.abs(b_clean.data - b_other_ch.data))) < 1e-6

    def test_sfz_pitch_bend_isolated_per_channel(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        t = np.arange(SAMPLE_RATE // 2, dtype=np.float32) / SAMPLE_RATE
        tone = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        self._write_wav(tmp_path / "a4.wav", np.column_stack([tone, tone]))
        sfz = tmp_path / "pb_ch.sfz"
        sfz.write_text("<region> sample=a4.wav key=69\n", encoding="utf-8")
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        notes = [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.0, channel=0)]
        b_clean = inst.render(notes, timeline=tl, duration_beats=1.0, tail_seconds=0.0)
        b_other_ch = inst.render(
            notes,
            timeline=tl,
            pitch_bends=[PitchBendEvent(beat=0.0, semitones=12.0, channel=1)],
            duration_beats=1.0,
            tail_seconds=0.0,
        )
        assert float(np.max(np.abs(b_clean.data - b_other_ch.data))) < 1e-6

    def test_oneshot_bend_does_not_scan_entire_song_for_short_sample(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
        from vibewhl.instruments import sfz as sfz_mod

        # Short 2000-sample one-shot in a 10-second render; bend only occurs at 5s (well after one-shot ends)
        self._write_wav(tmp_path / "shot.wav", np.full((2000, 2), 0.5, dtype=np.float32))
        sfz = tmp_path / "shot.sfz"
        sfz.write_text("<region> sample=shot.wav key=60 loop_mode=one_shot\n", encoding="utf-8")
        inst = sfz_mod.SFZInstrument(sfz)

        called_lens: list[int] = []
        orig_resample = sfz_mod._apply_pitch_bend_resample

        def spy_resample(stereo, pb_semitones, out_len):
            called_lens.append(out_len)
            return orig_resample(stereo, pb_semitones, out_len)

        sfz_mod._apply_pitch_bend_resample = spy_resample
        try:
            inst.render(
                [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5)],
                timeline=Timeline(bpm=120.0),
                pitch_bends=[PitchBendEvent(beat=10.0, semitones=-12.0)],
                duration_seconds=10.0,
                tail_seconds=0.0,
            )
        finally:
            sfz_mod._apply_pitch_bend_resample = orig_resample

        # Because the bend at beat 10 (5s) is outside the bounded ~4000-sample window of the 2000-sample one-shot,
        # _apply_pitch_bend_resample should not even be called with a 480000-sample window!
        assert not called_lens or max(called_lens) < 10000

    def test_release_regions_respect_seq_length_and_seq_position(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        self._write_wav(tmp_path / "r1.wav", np.full((1000, 2), 0.2, dtype=np.float32))
        self._write_wav(tmp_path / "r2.wav", np.full((1000, 2), 0.7, dtype=np.float32))
        sfz = tmp_path / "rel_rr.sfz"
        sfz.write_text(
            "<region> sample=r1.wav key=60 trigger=release seq_length=2 seq_position=1\n"
            "<region> sample=r2.wav key=60 trigger=release seq_length=2 seq_position=2\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        buf = inst.render(
            [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=127),
                NoteEvent(pitch=60, start_beat=0.5, duration_beats=0.25, velocity=127),
            ],
            timeline=tl,
            enable_release_triggers=True,
            duration_beats=1.5,
            tail_seconds=0.0,
            gain=1.0,
        )
        # First release at beat 0.25 should play ONLY r1 (0.2), second at beat 0.75 ONLY r2 (0.7)
        s1 = tl.beats_to_samples(0.25)
        s2 = tl.beats_to_samples(0.75)
        assert float(buf.data[0, s1 + 100]) == pytest.approx(0.2, abs=1e-3)
        assert float(buf.data[0, s2 + 100]) == pytest.approx(0.7, abs=1e-3)

    def test_release_only_keyswitch_overlapping_attack_pitch_does_not_silence_attack(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        self._write_wav(tmp_path / "atk.wav", np.full((SAMPLE_RATE // 4, 2), 0.6, dtype=np.float32))
        self._write_wav(tmp_path / "rel.wav", np.full((1000, 2), 0.2, dtype=np.float32))
        sfz = tmp_path / "overlap_sw.sfz"
        # Release region declares sw_lokey=60 sw_hikey=60 overlapping playable attack key=60
        sfz.write_text(
            "<region> sample=atk.wav key=60\n"
            "<region> sample=rel.wav key=62 trigger=release sw_lokey=60 sw_hikey=60 sw_last=60\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz)
        tl = Timeline(bpm=120.0)
        buf = inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=127)],
            timeline=tl,
            enable_release_triggers=True,
            duration_beats=1.0,
            tail_seconds=0.0,
        )
        # Playable attack on key 60 must NOT be silenced by release-only sw_lokey=60
        assert float(np.max(np.abs(buf.data))) > 0.2


class TestPhase4Round2FaustSynths:
    """Round-2 review fixes for faust_synths.py (timbre reset, syntax-aware rewrite, fx automation, multi-ch fx)."""

    def test_replacement_note_without_timbre_resets_to_default(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline
        from vibewhl.instruments.faust_synths import Synth

        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
timbre = hslider("timbre", 0.2, 0.0, 1.0, 0.01);
env = en.adsr(0.002, 0.001, 1.0, 0.05, gate);
sig = os.osc(freq) * env * gain * timbre;
process = sig, sig;
effect = _, _;
"""
        synth = Synth(preset="custom_timbre", dsp_code=dsp, num_voices=1)
        tl = Timeline(bpm=120.0)
        notes = [
            NoteEvent(
                pitch=69,
                start_beat=0.0,
                duration_beats=2.0,
                velocity=127,
                expression=NoteExpression(timbre=[(0.0, 1.0), (2.0, 1.0)]),
            ),
            # Replacement note steals the lane mid-note with NO timbre expression -> must reset to default 0.2
            NoteEvent(
                pitch=69,
                start_beat=0.5,
                duration_beats=1.0,
                velocity=127,
            ),
        ]
        buf = synth.render(notes, timeline=tl, duration_beats=2.0, tail_seconds=0.0)
        s1_a, s1_b = tl.beats_to_samples(0.1), tl.beats_to_samples(0.4)
        s2_a, s2_b = tl.beats_to_samples(0.7), tl.beats_to_samples(1.3)
        rms1 = float(np.sqrt(np.mean(buf.data[:, s1_a:s1_b] ** 2)))
        rms2 = float(np.sqrt(np.mean(buf.data[:, s2_a:s2_b] ** 2)))
        assert rms1 > 0.5
        # Note 2 must use default timbre (~0.2), so its RMS is ~5x lower than Note 1 (~1.0)
        assert rms2 < rms1 * 0.35

    def test_same_line_process_rewrite_applies_effect_once_and_is_syntax_aware(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        # `process = ...` preceded by another definition on the same line, plus a comment
        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
// process = 0, 0;
sig = os.osc(freq) * gate * gain; process = sig, sig;
effect = *(0.25), *(0.25);
"""
        synth = Synth(preset="same_line_proc", dsp_code=dsp, num_voices=2)
        tl = Timeline(bpm=120.0)
        # Trigger expressive path with fine_pitch_cents
        buf = synth.render(
            [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127, fine_pitch_cents=1.0)],
            timeline=tl,
            duration_beats=0.5,
            tail_seconds=0.0,
        )
        peak = float(np.max(np.abs(buf.data)))
        # Dry peak is ~1.0; with effect = *(0.25) applied once, peak should be ~0.25
        assert 0.20 <= peak <= 0.30

    def test_effect_only_param_automation_applied_and_unknown_rejected(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
sig = os.osc(freq) * gate * gain;
process = sig, sig;
fx_gain = hslider("fx_gain", 0.1, 0.0, 1.0, 0.01);
effect = *(fx_gain), *(fx_gain);
"""
        synth = Synth(preset="fx_auto", dsp_code=dsp, num_voices=2)
        tl = Timeline(bpm=120.0)
        n_samples = tl.beats_to_samples(0.5)
        notes = [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127, fine_pitch_cents=1.0)]

        b_default = synth.render(notes, timeline=tl, duration_beats=0.5, tail_seconds=0.0)
        b_auto = synth.render(
            notes,
            timeline=tl,
            duration_beats=0.5,
            tail_seconds=0.0,
            param_automation={"fx_gain": np.full(n_samples, 0.9, dtype=np.float32)},
        )
        peak_def = float(np.max(np.abs(b_default.data)))
        peak_auto = float(np.max(np.abs(b_auto.data)))
        assert peak_def < 0.15
        assert peak_auto > 0.75

        with pytest.raises(ValueError, match="no Faust hslider parameter"):
            synth.render(
                notes,
                timeline=tl,
                duration_beats=0.5,
                tail_seconds=0.0,
                param_automation={"does_not_exist": np.zeros(n_samples, dtype=np.float32)},
            )

    def test_multichannel_nonlinear_effect_applied_once_to_summed_mix(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        # Each note outputs ~0.4 peak; nonlinear hard-clipper clips summed mix at 0.5
        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
sig = os.osc(freq) * gate * gain * 0.4;
process = sig, sig;
clip(x) = max(-0.5, min(0.5, x));
effect = clip, clip;
"""
        synth = Synth(preset="nonlin_fx", dsp_code=dsp, num_voices=4)
        tl = Timeline(bpm=120.0)

        # Default polyphonic path: two channels summing 0.4 + 0.4 = 0.8 must clip to 0.5
        notes_poly = [
            NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127, channel=0),
            NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127, channel=1),
        ]
        b_poly = synth.render(notes_poly, timeline=tl, duration_beats=0.5, tail_seconds=0.0)
        assert 0.48 <= float(np.max(np.abs(b_poly.data))) <= 0.51

        # Expressive path: same two channels summing 0.4 + 0.4 = 0.8 must also clip to 0.5
        notes_expr = [
            NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127, channel=0, fine_pitch_cents=1.0),
            NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127, channel=1, fine_pitch_cents=1.0),
        ]
        b_expr = synth.render(notes_expr, timeline=tl, duration_beats=0.5, tail_seconds=0.0)
        assert 0.48 <= float(np.max(np.abs(b_expr.data))) <= 0.51

        # Per-channel CC7=0 on channel 1 still silences channel 1 before global effect -> peak ~0.4
        b_cc7 = synth.render(
            notes_poly,
            timeline=tl,
            duration_beats=0.5,
            tail_seconds=0.0,
            cc_events=[CCEvent(beat=0.0, controller=7, value=0, channel=1)],
        )
        peak_cc7 = float(np.max(np.abs(b_cc7.data)))
        assert 0.35 <= peak_cc7 <= 0.43

    def test_replacement_note_respects_full_faust_name_timbre_param_override(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline
        from vibewhl.instruments.faust_synths import Synth

        # DSP default timbre is 0.1, but Synth params overrides it using the full Faust parameter name
        dsp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
timbre = hslider("timbre", 0.1, 0.0, 1.0, 0.01);
env = en.adsr(0.002, 0.001, 1.0, 0.05, gate);
sig = os.osc(freq) * env * gain * timbre;
process = sig, sig;
effect = _, _;
"""
        synth = Synth(
            preset="custom_timbre_fullname",
            dsp_code=dsp,
            params={"/dawdreamer/timbre": 0.5},
            num_voices=1,
        )
        tl = Timeline(bpm=120.0)
        notes = [
            NoteEvent(
                pitch=69,
                start_beat=0.0,
                duration_beats=2.0,
                velocity=127,
                expression=NoteExpression(timbre=[(0.0, 1.0), (2.0, 1.0)]),
            ),
            # Replacement note steals the lane with expression lacking timbre -> must reset to configured 0.5
            NoteEvent(
                pitch=69,
                start_beat=0.5,
                duration_beats=1.0,
                velocity=127,
                expression=NoteExpression(pitch=[(0.0, 0.0)]),
            ),
        ]
        buf = synth.render(notes, timeline=tl, duration_beats=2.0, tail_seconds=0.0)
        s1_a, s1_b = tl.beats_to_samples(0.1), tl.beats_to_samples(0.4)
        s2_a, s2_b = tl.beats_to_samples(0.7), tl.beats_to_samples(1.3)
        rms1 = float(np.sqrt(np.mean(buf.data[:, s1_a:s1_b] ** 2)))
        rms2 = float(np.sqrt(np.mean(buf.data[:, s2_a:s2_b] ** 2)))
        # Note 1 has timbre=1.0 (~0.707 RMS); Note 2 must use full-name override 0.5 (~0.354 RMS), not DSP default 0.1 (~0.071)
        assert rms1 > 0.65
        assert 0.42 * rms1 < rms2 < 0.58 * rms1


class TestPhase4Round3ReviewFixes:
    """Round-3 review fixes across drum_kit, wavetable, soundfont, sfz, faust_synths, and example."""

    def test_drum_kit_copies_layer_objects_in_pad_configs_and_set_pad(self) -> None:
        import numpy as np

        from vibewhl.core.buffer import AudioBuffer
        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.drum_kit import DrumKit, DrumPad, DrumPadLayer

        orig_buf = AudioBuffer(np.full((2, 1000), 0.5, dtype=np.float32))
        other_buf = AudioBuffer(np.full((2, 1000), 0.1, dtype=np.float32))
        kit = DrumKit()
        supplied = DrumPad(layers=[DrumPadLayer(buffer=orig_buf, lovel=0, hivel=127)])
        kit.set_pad(36, supplied)

        # Mutating supplied DrumPadLayer after set_pad must not affect installed pad
        supplied.layers[0].lovel = 120
        supplied.layers[0].buffer = other_buf

        # Mutating returned DrumPadLayer from pad_configs must not affect installed pad
        returned = kit.pad_configs[36]
        returned.layers[0].hivel = 10
        returned.layers[0].buffer = other_buf

        buf = kit.render([NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=64)], timeline=Timeline(bpm=120.0))
        assert float(np.max(np.abs(buf.data))) > 0.2

    def test_wavetable_binary_mipmap_fallback_for_path_qualified_name(self) -> None:
        from vibewhl.instruments.wavetable import WavetableSynth

        # Path-qualified name like "./moog" is not in list_wavetables() but resolves via load_wavetable()
        synth = WavetableSynth(wavetable="./moog", wavetable_b="./saw", morph=0.5)
        assert synth._mipmaps_a is not None
        assert synth._mipmaps_b is not None

    def test_soundfont_meltysynth_applies_gain_once(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.soundfont import SoundFont

        sf = SoundFont.default()
        sf.backend = "meltysynth"
        tl = Timeline(bpm=120.0)
        notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
        b_low = sf.render(notes, timeline=tl, duration_beats=0.5, gain=0.25)
        b_high = sf.render(notes, timeline=tl, duration_beats=0.5, gain=0.75)
        peak_low = float(np.max(np.abs(b_low.data)))
        peak_high = float(np.max(np.abs(b_high.data)))
        assert peak_low > 1e-4
        assert peak_high == pytest.approx(peak_low * 3.0, rel=1e-3)

    def test_sfz_pitch_shift_allows_minus_36_semitones_without_8000hz_floor(self, tmp_path) -> None:
        import numpy as np

        from vibewhl.instruments.sfz import SFZInstrument

        sfz = tmp_path / "dummy.sfz"
        sfz.write_text("", encoding="utf-8")
        inst = SFZInstrument(sfz)
        src = np.ones((2, 1000), dtype=np.float32) * 0.5
        shifted = inst._pitch_shift_sample(src, -36.0)
        # -36 semitones -> ratio 1/8 -> 8x longer (~8000 samples), NOT clamped at 8000 Hz (6x = 6000 samples)
        assert shifted.shape[1] >= 7800

    def test_sfz_attack_keyswitch_does_not_overwrite_distinct_release_keyswitch(self, tmp_path) -> None:
        import numpy as np
        import soundfile as sf

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        sf.write(str(tmp_path / "atk.wav"), np.full((1000, 2), 0.1, dtype=np.float32), 48000)
        sf.write(str(tmp_path / "rel.wav"), np.full((1000, 2), 0.6, dtype=np.float32), 48000)
        sfz_file = tmp_path / "split_sw.sfz"
        # Attack sw range is 24..25; release sw range is 28..29 with sw_default=28
        sfz_file.write_text(
            "<region> sample=atk.wav key=60 sw_lokey=24 sw_hikey=25 sw_last=24 sw_default=24\n"
            "<region> sample=rel.wav key=60 trigger=release sw_lokey=28 sw_hikey=29 sw_last=28 sw_default=28\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz_file)
        tl = Timeline(bpm=120.0)
        # Pressing attack keyswitch 24 must NOT overwrite current_rel_sw (which is 28)
        buf = inst.render(
            [
                NoteEvent(pitch=24, start_beat=0.0, duration_beats=0.1, velocity=100),
                NoteEvent(pitch=60, start_beat=0.25, duration_beats=0.25, velocity=127),
            ],
            timeline=tl,
            enable_release_triggers=True,
            duration_beats=1.0,
            tail_seconds=0.0,
            gain=1.0,
        )
        rel_idx = tl.beats_to_samples(0.5)
        assert float(np.max(np.abs(buf.data[:, rel_idx : rel_idx + 500]))) > 0.4

    def test_sfz_release_triggers_do_not_perturb_attack_random_selection(self, tmp_path) -> None:
        import numpy as np
        import soundfile as sf

        from vibewhl.core.timeline import NoteEvent, Timeline
        from vibewhl.instruments.sfz import SFZInstrument

        sf.write(str(tmp_path / "a1.wav"), np.full((1000, 2), 0.2, dtype=np.float32), 48000)
        sf.write(str(tmp_path / "a2.wav"), np.full((1000, 2), 0.8, dtype=np.float32), 48000)
        sf.write(str(tmp_path / "rel.wav"), np.full((100, 2), 0.0, dtype=np.float32), 48000)
        sfz_file = tmp_path / "rand_iso.sfz"
        sfz_file.write_text(
            "<region> sample=a1.wav key=60 lorand=0.0 hirand=0.5\n"
            "<region> sample=a2.wav key=60 lorand=0.5 hirand=1.0\n"
            "<region> sample=rel.wav key=60 trigger=release\n",
            encoding="utf-8",
        )
        inst = SFZInstrument(sfz_file)
        tl = Timeline(bpm=120.0)
        notes = [
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.1, velocity=127),
            NoteEvent(pitch=60, start_beat=0.25, duration_beats=0.1, velocity=127),
            NoteEvent(pitch=60, start_beat=0.5, duration_beats=0.1, velocity=127),
        ]
        b_no_rel = inst.render(notes, timeline=tl, enable_release_triggers=False, duration_beats=1.0, seed=7)
        b_with_rel = inst.render(notes, timeline=tl, enable_release_triggers=True, duration_beats=1.0, seed=7)
        assert float(np.max(np.abs(b_no_rel.data - b_with_rel.data))) < 1e-6

    def test_faust_precision_qualifier_and_1in_effect_and_wrapper_params(self) -> None:
        import numpy as np

        from vibewhl.core.timeline import CCEvent, NoteEvent, Timeline
        from vibewhl.instruments.faust_synths import Synth

        # 1. Precision qualifier on process & effect + 1-input stereo-output effect
        dsp_1in = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
singleprecision process = 0.0 * gate, 0.6 * gate;
singleprecision effect = _ <: *(0.5), *(0.5);
"""
        s1 = Synth(preset="prec_1in", dsp_code=dsp_1in, num_voices=2)
        tl = Timeline(bpm=120.0)
        b1 = s1.render(
            [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127)],
            timeline=tl,
            duration_beats=0.5,
            tail_seconds=0.0,
        )
        # Right channel (0.6) must NOT be skipped by 1-input effect: merged sum 0.6 * 0.5 = 0.3 on both channels
        assert 0.25 <= float(np.max(np.abs(b1.data[0]))) <= 0.35
        assert 0.25 <= float(np.max(np.abs(b1.data[1]))) <= 0.35

        # 2. Polyphonic wrapper full paths keep identical short names distinct in params & param_automation
        dsp_grp = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
process = 0.5 * gate, 0.5 * gate;
g_a = hslider("v:fx_a/level", 0.2, 0, 1, 0.01);
g_b = hslider("v:fx_b/level", 0.2, 0, 1, 0.01);
effect = *(g_a), *(g_b);
"""
        n_samp = tl.beats_to_samples(0.5)
        s2 = Synth(
            preset="fx_paths",
            dsp_code=dsp_grp,
            params={"/Sequencer/DSP2/dawdreamer/fx_a/level": 0.8},
            num_voices=2,
        )
        b2 = s2.render(
            [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127)],
            timeline=tl,
            duration_beats=0.5,
            tail_seconds=0.0,
            param_automation={"/Sequencer/DSP2/dawdreamer/fx_b/level": np.full(n_samp, 0.4, dtype=np.float32)},
        )
        assert float(np.max(np.abs(b2.data[0]))) == pytest.approx(0.4, abs=0.03)
        assert float(np.max(np.abs(b2.data[1]))) == pytest.approx(0.2, abs=0.03)

        # 3. Single-channel CC74 controls effect-only cutoff; voice key valid even when no lane executes
        dsp_fx_cc = """
import("stdfaust.lib");
freq = hslider("freq", 440, 20, 20000, 0.01);
gate = button("gate");
gain = hslider("gain", 0.5, 0, 1, 0.01);
voice_only = hslider("voice_only", 0.5, 0, 1, 0.01);
sig = os.sawtooth(freq) * gate * gain * voice_only;
process = sig, sig;
cutoff = hslider("cutoff", 500, 100, 10000, 1);
effect = fi.lowpass(2, cutoff), fi.lowpass(2, cutoff);
"""
        s3 = Synth(preset="fx_cc74", dsp_code=dsp_fx_cc, num_voices=2)
        notes_in = [NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=127)]
        b_dark = s3.render(
            notes_in,
            timeline=tl,
            duration_beats=0.5,
            cc_events=[CCEvent(beat=0.0, controller=74, value=0, channel=0)],
        )
        b_bright = s3.render(
            notes_in,
            timeline=tl,
            duration_beats=0.5,
            cc_events=[CCEvent(beat=0.0, controller=74, value=127, channel=0)],
        )
        assert float(np.max(np.abs(b_bright.data - b_dark.data))) > 0.05

        # Valid voice-only key accepted even when note starts past duration_beats (no expressive lane rendered)
        s3.render(
            [NoteEvent(pitch=69, start_beat=5.0, duration_beats=0.5, velocity=127, fine_pitch_cents=1.0)],
            timeline=tl,
            duration_beats=0.5,
            param_automation={"voice_only": np.full(n_samp, 0.7, dtype=np.float32)},
        )

