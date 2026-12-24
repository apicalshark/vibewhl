"""Comprehensive tests for Phase 5A: TuningSystem, MeterMap, world scales, and world rhythm/groove frameworks."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments._tuning import (
    TuningProtocol,
    hz_to_semitone_offset,
    resolve_note_hz,
)
from vibewhl.theory.groove import (
    GROOVE_PRESETS,
    RHYTHM_PATTERNS,
    GrooveTemplate,
    RhythmPattern,
    apply_groove,
    polyrhythm_events,
    render_rhythm_pattern,
    tuplet_events,
)
from vibewhl.theory.harmony import MAQAM_QUARTER_TONE_CENTS, SCALES, Key
from vibewhl.theory.meter import MeterChange, MeterMap, PolymeterOverlay
from vibewhl.theory.tuning import (
    TUNING_PRESETS,
    KeyboardMapping,
    TuningSystem,
    parse_kbm,
    parse_scl,
)


class TestTuningSystem(unittest.TestCase):
    def test_all_builtin_presets_and_protocol(self) -> None:
        expected = {
            "12-TET",
            "just_intonation",
            "pythagorean",
            "meantone",
            "24-TET",
            "22-shruti",
            "pelog",
            "pelog_5",
            "slendro",
        }
        self.assertTrue(expected.issubset(TUNING_PRESETS.keys()))
        for name in expected:
            ts = TuningSystem.preset(name)
            self.assertIsInstance(ts, TuningProtocol)
            self.assertGreater(ts.note_to_hz(69), 0.0)
            self.assertAlmostEqual(ts.note_to_hz(69), 440.0, places=6)

    def test_12tet_and_just_intonation_math(self) -> None:
        tet = TuningSystem.preset("12-TET")
        self.assertAlmostEqual(tet.note_to_hz(69), 440.0, places=6)
        self.assertAlmostEqual(tet.note_to_hz(60), 261.6255653, places=5)
        self.assertAlmostEqual(tet.cents_offset(64), 0.0, places=6)

        ji = TuningSystem.preset(
            "just_intonation", root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        # Major third C4->E4 = 5/4 (386.3137c)
        self.assertAlmostEqual(
            ji.note_to_hz(64) / ji.note_to_hz(60), 5.0 / 4.0, places=6
        )
        self.assertAlmostEqual(
            1200.0 * math.log2(ji.note_to_hz(64) / ji.note_to_hz(60)),
            386.31371386,
            places=4,
        )
        # Perfect fifth C4->G4 = 3/2
        self.assertAlmostEqual(
            ji.note_to_hz(67) / ji.note_to_hz(60), 3.0 / 2.0, places=6
        )

    def test_pythagorean_meantone_24tet_22shruti_pelog_slendro(self) -> None:
        pyth = TuningSystem.preset(
            "pythagorean", root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        self.assertAlmostEqual(
            pyth.note_to_hz(67) / pyth.note_to_hz(60), 3.0 / 2.0, places=6
        )

        mt = TuningSystem.preset(
            "meantone", root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        self.assertAlmostEqual(
            mt.note_to_hz(64) / mt.note_to_hz(60), 5.0 / 4.0, places=5
        )

        qt = TuningSystem.preset(
            "24-TET", root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        self.assertAlmostEqual(
            1200.0 * math.log2(qt.note_to_hz(61) / qt.note_to_hz(60)), 50.0, places=6
        )
        self.assertAlmostEqual(qt.note_to_hz(84) / qt.note_to_hz(60), 2.0, places=6)

        shruti = TuningSystem.preset(
            "22-shruti", root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        self.assertEqual(shruti.steps_per_period, 22)
        self.assertAlmostEqual(
            shruti.note_to_hz(82) / shruti.note_to_hz(60), 2.0, places=6
        )

        pelog = TuningSystem.preset(
            "pelog", root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        self.assertEqual(pelog.steps_per_period, 7)
        self.assertAlmostEqual(
            pelog.note_to_hz(67) / pelog.note_to_hz(60), 2.0, places=6
        )

        slendro = TuningSystem.preset(
            "slendro", root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        self.assertEqual(slendro.steps_per_period, 5)
        self.assertAlmostEqual(
            slendro.note_to_hz(65) / slendro.note_to_hz(60), 2.0, places=6
        )

    def test_scala_scl_and_kbm_parsing(self) -> None:
        scl_text = """! bohlen_pierce.scl
        Bohlen-Pierce 13-step tritave
        13
        !
        146.304
        292.608
        438.913
        585.217
        731.521
        877.825
        1024.130
        1170.434
        1316.738
        1463.042
        1609.347
        1755.651
        3/1  ! tritave period
        """
        parsed = parse_scl(scl_text)
        self.assertEqual(parsed.note_count, 13)
        self.assertAlmostEqual(parsed.cents[-1], 1200.0 * math.log2(3.0), places=6)

        ts = TuningSystem.from_scl(
            scl_text, root_midi=60, reference_midi=60, reference_hz=261.6255653
        )
        self.assertAlmostEqual(ts.note_to_hz(73) / ts.note_to_hz(60), 3.0, places=5)

        # File path loading + .kbm mapping with unmapped key 'x'
        just_scl = "! ji5.scl\n5-note JI\n5\n9/8\n5/4\n3/2\n5/3\n2\n"
        kbm_text = """! test.kbm
        7
        0
        127
        60
        60
        261.6255653
        5
        0
        x
        1
        2
        3
        4
        x
        """
        kbm = parse_kbm(kbm_text)
        self.assertEqual(kbm.map_size, 7)
        self.assertIsNone(kbm.mapping[1])

        with tempfile.TemporaryDirectory() as tmp:
            scl_file = Path(tmp) / "ji5.scl"
            kbm_file = Path(tmp) / "test.kbm"
            scl_file.write_text(just_scl, encoding="utf-8")
            kbm_file.write_text(kbm_text, encoding="utf-8")

            ts_err = TuningSystem.from_scl(
                scl_file, kbm=kbm_file, unmapped_policy="error"
            )
            self.assertAlmostEqual(
                ts_err.note_to_hz(62) / ts_err.note_to_hz(60), 9.0 / 8.0, places=6
            )
            with self.assertRaises(ValueError):
                ts_err.note_to_hz(61)

            ts_12 = TuningSystem.from_scl(
                scl_file, kbm=kbm_file, unmapped_policy="12tet"
            )
            self.assertAlmostEqual(
                ts_12.note_to_hz(61), 440.0 * (2.0 ** ((61 - 69) / 12.0)), places=5
            )

    def test_kbm_midi_bounds_validation(self) -> None:
        just_scl = "! ji5.scl\n5-note JI\n5\n9/8\n5/4\n3/2\n5/3\n2\n"

        invalid_headers = [
            # first_midi < 0
            (2, -1, 127, 60, 69),
            # first_midi > 127
            (2, 128, 128, 60, 69),
            # last_midi < 0
            (2, 0, -1, 60, 69),
            # last_midi > 127 (DoS reproducer)
            (2, 0, 50000, 60, 69),
            # first_midi > last_midi
            (2, 72, 60, 60, 69),
            # middle_midi out of 0..127
            (2, 0, 127, -1, 69),
            (2, 0, 127, 128, 69),
            # reference_midi out of 0..127
            (2, 0, 127, 60, -1),
            (2, 0, 127, 60, 128),
        ]
        for (
            map_size,
            first_midi,
            last_midi,
            middle_midi,
            reference_midi,
        ) in invalid_headers:
            with self.assertRaises(ValueError):
                KeyboardMapping(
                    map_size=map_size,
                    first_midi=first_midi,
                    last_midi=last_midi,
                    middle_midi=middle_midi,
                    reference_midi=reference_midi,
                    reference_hz=440.0,
                    formal_octave=1,
                    mapping=(0, None),
                )
            kbm_text = (
                f"{map_size}\n{first_midi}\n{last_midi}\n"
                f"{middle_midi}\n{reference_midi}\n440.0\n1\n0\nx\n"
            )
            with self.assertRaises(ValueError):
                parse_kbm(kbm_text)
            with self.assertRaises(ValueError):
                TuningSystem.from_kbm(just_scl, kbm_text, unmapped_policy="nearest")

    def test_kbm_nearest_policy_tie_breaking_bounds_and_all_unmapped(self) -> None:
        scl = "! oct.scl\n12-TET\n12\n" + "\n".join(
            f"{100.0 * i:.1f}" for i in range(1, 13)
        )

        # 4-key cycle: degree 0 at 60, 64, 68...; x at 61, 62, 63...
        kbm_cycle = "4\n60\n72\n60\n60\n261.6255653\n12\n0\nx\nx\nx\n"
        ts = TuningSystem.from_kbm(scl, kbm_cycle, unmapped_policy="nearest")

        # 61 is 1 step above 60, 3 below 64 -> nearest is 60
        self.assertEqual(ts._nearest_mapped_midi(61), 60)
        self.assertAlmostEqual(ts.note_to_hz(61), ts.note_to_hz(60), places=6)
        # 62 is equidistant (distance 2) from 60 and 64 -> lower note 60 wins
        self.assertEqual(ts._nearest_mapped_midi(62), 60)
        self.assertAlmostEqual(ts.note_to_hz(62), ts.note_to_hz(60), places=6)
        # 63 is 1 step below 64, 3 above 60 -> nearest is 64
        self.assertEqual(ts._nearest_mapped_midi(63), 64)
        self.assertAlmostEqual(ts.note_to_hz(63), ts.note_to_hz(64), places=6)

        # Out-of-range MIDI notes clamp to [first_midi, last_midi] before searching
        kbm_offset = "3\n60\n70\n60\n60\n261.6255653\n12\nx\nx\n0\n"
        ts_offset = TuningSystem.from_kbm(scl, kbm_offset, unmapped_policy="nearest")
        # Mapped keys in [60, 70] are 62, 65, 68
        self.assertEqual(ts_offset._nearest_mapped_midi(50), 62)
        self.assertEqual(ts_offset._nearest_mapped_midi(80), 68)

        # All-unmapped ('x') mapping returns None immediately and raises in note_to_hz
        kbm_all_x = "3\n0\n127\n60\n60\n261.6255653\n12\nx\nx\nx\n"
        ts_all_x = TuningSystem.from_kbm(scl, kbm_all_x, unmapped_policy="nearest")
        self.assertIsNone(ts_all_x._nearest_mapped_midi(60))
        with self.assertRaises(ValueError):
            ts_all_x.note_to_hz(60)

        # Narrow range with no mapped notes inside [lo, hi]
        kbm_none_in_range = "5\n60\n62\n60\n60\n261.6255653\n12\nx\nx\nx\n0\nx\n"
        ts_none = TuningSystem.from_kbm(
            scl, kbm_none_in_range, unmapped_policy="nearest"
        )
        self.assertIsNone(ts_none._nearest_mapped_midi(61))
        with self.assertRaises(ValueError):
            ts_none.note_to_hz(61)

        # Bound check: outward search checks O(map_size) keys, not full range(lo, hi + 1)
        kbm_wide = "2\n0\n127\n60\n60\n261.6255653\n12\n0\nx\n"
        ts_wide = TuningSystem.from_kbm(scl, kbm_wide, unmapped_policy="nearest")
        calls = 0
        orig = ts_wide._midi_to_degree_offset

        def counting_lookup(note: int) -> int | None:
            nonlocal calls
            calls += 1
            return orig(note)

        object.__setattr__(ts_wide, "_midi_to_degree_offset", counting_lookup)
        self.assertEqual(ts_wide._nearest_mapped_midi(61), 60)
        self.assertLessEqual(calls, 2 * ts_wide.kbm.map_size)  # type: ignore[union-attr]

    def test_instrument_tuning_bridge_and_key_integration(self) -> None:
        # Drives Synth / SFZInstrument / WavetableSynth via resolve_note_hz & hz_to_semitone_offset
        scl = "! quartertone_maqam.scl\nBayati 7-tone\n7\n150.0\n300.0\n500.0\n700.0\n800.0\n1000.0\n1200.0\n"
        ts = TuningSystem.from_scl(
            scl, root_midi=62, reference_midi=62, reference_hz=293.6647679
        )

        # Degree 1 (MIDI 63) is +150 cents above D4 (MIDI 62), i.e., +0.5 semitone sharp of 12-TET Eb4
        hz_63 = resolve_note_hz(63, 0.0, ts)
        self.assertAlmostEqual(hz_63 / 293.6647679, 2.0 ** (150.0 / 1200.0), places=6)
        sfz_semi_offset = hz_to_semitone_offset(hz_63, reference_midi=62)
        self.assertAlmostEqual(sfz_semi_offset, 1.5, places=5)

        # Fine pitch cents compose multiplicatively
        hz_63_plus_25 = resolve_note_hz(63, 25.0, ts)
        self.assertAlmostEqual(hz_63_plus_25 / hz_63, 2.0 ** (25.0 / 1200.0), places=6)

        # Key integration
        k = Key("D", "bayati", tuning=ts)
        self.assertAlmostEqual(k.note_to_hz(63), hz_63, places=6)
        freqs = k.scale_frequencies(60, 72)
        self.assertEqual(len(freqs), len(k.scale_notes(60, 72)))


class TestMeterMapAndTimeline(unittest.TestCase):
    def test_default_groupings_and_properties(self) -> None:
        cases = [
            (4, 4, (2, 2), 4.0, 1.0, (0.0, 2.0)),
            (3, 4, (3,), 3.0, 1.0, (0.0,)),
            (5, 4, (3, 2), 5.0, 1.0, (0.0, 3.0)),
            (6, 8, (3, 3), 3.0, 0.5, (0.0, 1.5)),
            (7, 8, (2, 2, 3), 3.5, 0.5, (0.0, 1.0, 2.0)),
            (9, 8, (2, 2, 2, 3), 4.5, 0.5, (0.0, 1.0, 2.0, 3.0)),
            (11, 16, (3, 3, 3, 2), 2.75, 0.25, (0.0, 0.75, 1.5, 2.25)),
            (12, 8, (3, 3, 3, 3), 6.0, 0.5, (0.0, 1.5, 3.0, 4.5)),
        ]
        for num, den, grouping, bpb, sub, offsets in cases:
            mc = MeterChange(bar=0, numerator=num, denominator=den)
            self.assertEqual(mc.accent_grouping, grouping, f"{num}/{den}")
            self.assertAlmostEqual(mc.beats_per_bar, bpb, places=9)
            self.assertAlmostEqual(mc.subdivision_beats, sub, places=9)
            self.assertEqual(mc.accent_beat_offsets, offsets)

    def test_mid_song_7_8_to_4_4_to_5_4_sample_exact(self) -> None:
        mmap = MeterMap(changes=[(4, 5, 4), (0, 7, 8), (2, 4, 4)])
        tl = Timeline(bpm=120.0, sample_rate=48000, meter_map=mmap)

        # 2 bars 7/8 = 7.0 beats -> 2 bars 4/4 = 15.0 beats -> 2 bars 5/4 = 25.0 beats
        self.assertAlmostEqual(tl.bar_beat_to_beats(0), 0.0)
        self.assertAlmostEqual(tl.bar_beat_to_beats(2), 7.0)
        self.assertAlmostEqual(tl.bar_beat_to_beats(4), 15.0)
        self.assertAlmostEqual(tl.bar_beat_to_beats(6), 25.0)

        # 120 BPM @ 48 kHz = 24000 samples/beat
        self.assertEqual(tl.bar_beat_to_samples(0, 0.0), 0)
        self.assertEqual(tl.bar_beat_to_samples(2, 0.0), 7 * 24000)
        self.assertEqual(tl.bar_beat_to_samples(4, 0.0), 15 * 24000)
        self.assertEqual(tl.bar_beat_to_samples(6, 0.0), 25 * 24000)
        self.assertEqual(tl.bars_to_samples(0.5), round(1.75 * 24000))

        # Round-trip inverse beats_to_bar_beat
        for bar, beat in [(0, 0.0), (1, 1.5), (2, 2.0), (4, 3.0), (5, 4.5)]:
            tot = tl.bar_beat_to_beats(bar, beat)
            r_bar, r_beat = tl.beats_to_bar_beat(tot)
            self.assertEqual(r_bar, bar)
            self.assertAlmostEqual(r_beat, beat, places=9)

    def test_polymeter_and_groove_accents(self) -> None:
        mmap_78 = MeterMap.uniform(7, 8, accent_grouping=(2, 2, 3))
        grid = mmap_78.polymetric_grid(3, 4, 0.0, 6.0)
        downbeats = [b for b, lvl in grid if lvl == "downbeat"]
        self.assertEqual(downbeats, [0.0, 3.0])

        overlay = PolymeterOverlay(numerator=5, denominator=8)
        g58 = overlay.grid(0.0, 5.0)
        self.assertEqual([b for b, lvl in g58 if lvl == "downbeat"], [0.0, 2.5])

        # Verify apply_groove honors 7/8 (2+2+3) accents at 0.0, 1.0, 2.0
        tpl = GrooveTemplate(
            name="test_78",
            timing_jitter_beats=0.0,
            velocity_jitter=0,
            downbeat_accent=1.20,
            backbeat_accent=1.10,
            offbeat_soften=0.80,
        )
        notes = [
            NoteEvent(pitch=60, start_beat=i * 0.5, duration_beats=0.5, velocity=100)
            for i in range(7)
        ]
        grooved = apply_groove(notes, tpl, meter_map=mmap_78, seed=1)
        vels = [n.velocity for n in grooved]
        # Pulses 0 (downbeat), 2 (group_accent @ 1.0), 4 (group_accent @ 2.0)
        self.assertEqual(vels[0], 120)
        self.assertEqual(vels[2], 110)
        self.assertEqual(vels[4], 110)
        self.assertEqual(vels[1], 100)
        self.assertEqual(vels[3], 100)
        self.assertEqual(vels[5], 100)
        self.assertEqual(vels[6], 100)

    def test_meter_validation(self) -> None:
        with self.assertRaises(ValidationError):
            MeterChange(bar=0, numerator=7, denominator=6)
        with self.assertRaises(ValidationError):
            MeterChange(bar=0, numerator=7, denominator=8, accent_grouping=(2, 2, 2))


class TestWorldScalesAndRhythms(unittest.TestCase):
    def test_world_scales_and_maqam_cents(self) -> None:
        expected_scales = [
            "hijaz",
            "bayati",
            "rast",
            "saba",
            "nahawand",
            "kurd",
            "bhairav",
            "kalyan",
            "kafi",
            "asavari",
            "todi",
            "purvi",
            "marwa",
            "bhairavi",
            "gong",
            "shang",
            "jiao",
            "zhi",
            "yu",
            "freygish",
            "ukrainian_dorian",
            "misheberak",
            "bebop_dominant",
            "bebop_major",
            "bebop_dorian",
            "bebop_minor",
        ]
        for name in expected_scales:
            self.assertIn(name, SCALES)
            ivs = SCALES[name]
            self.assertEqual(ivs[0], 0)
            self.assertTrue(all(0 <= x < 12 for x in ivs))
            self.assertTrue(all(ivs[i] < ivs[i + 1] for i in range(len(ivs) - 1)))
            self.assertGreater(len(Key("C", name).scale_notes(60, 72)), 0)

        self.assertEqual(MAQAM_QUARTER_TONE_CENTS["bayati"][1], 150.0)
        self.assertEqual(MAQAM_QUARTER_TONE_CENTS["rast"][2], 350.0)
        self.assertEqual(MAQAM_QUARTER_TONE_CENTS["rast"][6], 1050.0)
        self.assertEqual(MAQAM_QUARTER_TONE_CENTS["saba"][1], 150.0)

    def test_world_rhythm_patterns_and_builders(self) -> None:
        for pat_name in (
            "son_clave_3_2",
            "son_clave_2_3",
            "rumba_clave_3_2",
            "rumba_clave_2_3",
            "bossa_nova",
            "tresillo",
            "west_african_bell_12_8",
            "agogo_12_8",
            "tala_teental",
            "tala_jhaptal",
            "tala_rupak",
            "tala_adi",
            "aksak_7_8",
            "aksak_9_8",
            "aksak_11_8",
            "reggae_onedrop",
        ):
            self.assertIn(pat_name, RHYTHM_PATTERNS)

        for gname in ("reggae_onedrop", "bossa_nova", "afro_12_8", "balkan_aksak"):
            self.assertIn(gname, GROOVE_PRESETS)

        evs = render_rhythm_pattern(
            "tala_teental",
            start_beat=4.0,
            cycles=2,
            label_pitches={"sam": 36, "tali": 38, "khali": 42},
        )
        self.assertEqual(len(evs), 8)
        self.assertEqual(evs[0].pitch, 36)
        self.assertEqual(evs[2].pitch, 42)
        self.assertEqual(evs[4].start_beat, 20.0)

        # Polyrhythms 3:2, 4:3, 5:4
        for m, n in ((3, 2), (4, 3), (5, 4)):
            pevs = polyrhythm_events((m, n), span_beats=4.0, cycles=2, pitches=(60, 67))
            self.assertEqual(len(pevs), (m + n) * 2)

        # Tuplets (quintuplet over 2 beats)
        tevs = tuplet_events(
            [60, 62, 64, 67, 69], start_beat=1.0, over_beats=2.0, gate=1.0
        )
        self.assertEqual(len(tevs), 5)
        self.assertAlmostEqual(sum(e.duration_beats for e in tevs), 2.0, places=9)

        with self.assertRaises(ValueError):
            RhythmPattern("bad", cycle_beats=0.0, hits=())


class TestLynxInspiredUpgrades(unittest.TestCase):
    def test_key_transpose_diatonic(self) -> None:
        k = Key("C", "major")
        # C4-E4-G4 (+1 step) -> D4-F4-A4
        self.assertEqual(k.transpose_diatonic([60, 64, 67], 1), [62, 65, 69])
        # C4-E4-G4 (-1 step) -> B3-D4-F4
        self.assertEqual(k.transpose_diatonic([60, 64, 67], -1), [59, 62, 65])
        # +7 steps = exact octave up
        self.assertEqual(k.transpose_diatonic([60, 64, 67], 7), [72, 76, 79])

    def test_groove_pool_controls_and_extract_groove(self) -> None:
        from vibewhl.theory.groove import extract_groove

        # Create a swung 16th-note groove clip and extract its feel
        raw = [
            NoteEvent(pitch=42, start_beat=0.0, duration_beats=0.25, velocity=112),
            NoteEvent(
                pitch=42, start_beat=0.25 + 0.04, duration_beats=0.25, velocity=82
            ),
            NoteEvent(pitch=42, start_beat=0.50, duration_beats=0.25, velocity=96),
            NoteEvent(
                pitch=42, start_beat=0.75 + 0.04, duration_beats=0.25, velocity=82
            ),
            NoteEvent(pitch=42, start_beat=1.0, duration_beats=0.25, velocity=108),
        ]
        extracted = extract_groove(raw, name="mpc_test", grid_beats=0.25)
        self.assertAlmostEqual(extracted.swing_16th, 0.16, places=3)
        self.assertGreater(extracted.downbeat_accent, extracted.offbeat_soften)

        # Pre-quantize + global_amount=0.0 produces quantized straight beats with unchanged velocities
        off_grid = [
            NoteEvent(pitch=60, start_beat=0.29, duration_beats=0.25, velocity=100)
        ]
        q_only = apply_groove(
            off_grid,
            "mpc_swing",
            quantize=1.0,
            quantize_grid_beats=0.25,
            global_amount=0.0,
            seed=1,
        )
        self.assertAlmostEqual(q_only[0].start_beat, 0.25, places=6)
        self.assertEqual(q_only[0].velocity, 100)

    def test_keymap_and_nondestructive_pattern_clip_groove(self) -> None:
        from vibewhl.core.pattern import Pattern
        from vibewhl.core.playlist import (
            PatternClip,
            Playlist,
            expand_pattern_clip,
        )

        pl = Playlist()
        pl.add_key_marker(0.0, "C", "major", label="Intro")
        pl.key_map.modulate_at(32.0, 1, label="Final Chorus +1st")
        self.assertEqual(pl.key_at(0.0), Key("C", "major"))
        self.assertEqual(pl.key_at(31.5), Key("C", "major"))
        self.assertEqual(pl.key_at(32.0), Key("C#", "major"))

        pat = Pattern(
            notes=[
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
                NoteEvent(pitch=64, start_beat=0.25, duration_beats=0.25, velocity=100),
            ]
        )
        clip = PatternClip(
            pattern=pat, start_beat=0.0, groove="mpc_swing", groove_amount=1.0, seed=7
        )
        expanded, _, _ = expand_pattern_clip(clip)
        # Underlying Pattern must remain untouched (non-destructive)
        self.assertEqual(pat.notes[1].start_beat, 0.25)
        # Expanded offbeat 16th should be swung forward
        self.assertGreater(expanded[1].start_beat, 0.26)

    def test_interchange_report(self) -> None:
        from vibewhl.core.interchange import InterchangeReport

        rep = InterchangeReport(format="dawproject", direction="import")
        rep.add_converted("Track 1 (Lead)")
        self.assertTrue(rep.is_lossless)
        rep.add_approximated("effects", "Reverb", "Mapped to Schroeder reverb")
        rep.add_dropped("notes", "Per-note slide", "Not supported by target importer")
        self.assertFalse(rep.is_lossless)
        summary = rep.summary()
        self.assertIn("DAWPROJECT import", summary)
        self.assertIn("dropped=1", summary)


if __name__ == "__main__":
    unittest.main()


class TestReviewRegressionFixes(unittest.TestCase):
    """Regression tests covering code-review findings (Pydantic contract, odd-meter swing, KeyMap ops, tuning)."""

    def test_metermap_invalid_type_raises_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            MeterMap(changes="7/8")  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            MeterMap(changes=12345)  # type: ignore[arg-type]

    def test_odd_meter_7_8_swing_preserves_bar1_downbeat(self) -> None:
        mm = MeterMap(changes=[(0, 7, 8)])
        # Bar 1 downbeat is at beat 3.5; global 8th modulo would treat 3.5 as an offbeat.
        notes = [
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
            NoteEvent(pitch=62, start_beat=3.5, duration_beats=0.5, velocity=100),
        ]
        tpl = GrooveTemplate(
            name="swing8", swing_8th=0.25, timing_jitter_beats=0.0, velocity_jitter=0
        )
        grooved = apply_groove(notes, tpl, meter_map=mm, seed=42)
        self.assertAlmostEqual(grooved[0].start_beat, 0.0, places=6)
        self.assertAlmostEqual(grooved[1].start_beat, 3.5, places=6)

    def test_key_modulate_and_keymap_preserve_tuning_and_guard_beat0(self) -> None:
        from vibewhl.core.playlist import KeyMap

        ji = TUNING_PRESETS["just_intonation"]
        k = Key("C", "major", tuning=ji)
        m = k.modulate(2)
        self.assertIs(m.tuning, ji)

        km = KeyMap()
        km.add(0.0, "C", "major", tuning=ji)
        with self.assertRaises(ValueError):
            km.modulate_at(0.0, 2)
        mk = km.modulate_at(8.0, 2)
        self.assertIs(mk.key.tuning, ji)

    def test_playlist_arrangement_ops_update_keymap_and_clip_summary(self) -> None:
        from vibewhl.core.pattern import Pattern
        from vibewhl.core.playlist import PatternClip, Playlist, clip_summary

        pl = Playlist()
        pl.add_section("A", start_beat=0.0, length_beats=8.0)
        pl.add_section("B", start_beat=8.0, length_beats=8.0)
        pl.add_key_marker(0.0, "C", "major", label="intro")
        pl.add_key_marker(8.0, "D", "minor", label="verse")

        pat = Pattern(
            notes=[
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)
            ],
            name="lead",
        )
        clip = PatternClip(
            pattern=pat,
            start_beat=0.0,
            groove=next(iter(GROOVE_PRESETS)),
            groove_amount=0.8,
            groove_quantize=0.5,
        )
        pl.add_clip("lead", clip)
        summary = clip_summary(clip)
        self.assertEqual(summary["groove"], next(iter(GROOVE_PRESETS)))
        self.assertAlmostEqual(summary["groove_amount"], 0.8)
        self.assertAlmostEqual(summary["groove_quantize"], 0.5)

        pl.duplicate_section("A", new_name="A2")
        self.assertEqual(pl.key_at(16.0).tonic, "D")  # shifted right by 8 beats

        sliced = pl.slice_range(8.0, 20.0)
        self.assertIsNotNone(sliced.key_at(0.0))
        self.assertEqual(sliced.key_at(8.0).tonic, "D")

    def test_snap_to_scale_127_extract_groove_guard_and_interchange_info(self) -> None:
        from vibewhl.core.interchange import InterchangeReport
        from vibewhl.theory.groove import extract_groove

        # G9 is MIDI 127, in C major
        self.assertEqual(Key("C", "major").snap_to_scale(127), 127)
        with self.assertRaises(ValueError):
            extract_groove(
                [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5)],
                grid_beats=0.0,
            )

        rep = InterchangeReport(format="dawproject", direction="export")
        rep.add_info("meta", "tempo", "Exported 120 BPM")
        self.assertTrue(rep.is_lossless)
        self.assertIn("i [meta] tempo", rep.summary())


def _dominant_freq_hz(
    buf: Any, sr: int = 48000, start_s: float = 0.05, end_s: float = 0.45
) -> float:
    mono = buf.data.mean(axis=0)
    lo = min(len(mono), int(start_s * sr))
    hi = min(len(mono), int(end_s * sr))
    seg = mono[lo:hi]
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    peak_idx = int(np.argmax(spec[1:]) + 1)
    return float(freqs[peak_idx])


class TestSessionAndTrackTuning(unittest.TestCase):
    """Integration tests for Session/Track/KeyMarker microtonal tuning and inspection."""

    def _make_sine_sfz(self, tmp_dir: Path) -> Any:
        import soundfile as sf

        from vibewhl.instruments.sfz import SFZInstrument

        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        sine = (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        wav_path = tmp_dir / "a4_sine.wav"
        sf.write(str(wav_path), np.stack([sine, sine], axis=1), sr)
        sfz_path = tmp_dir / "sine.sfz"
        sfz_path.write_text(
            "<region>\n"
            "sample=a4_sine.wav\n"
            "pitch_keycenter=69\n"
            "lokey=0\n"
            "hikey=127\n"
            "loop_mode=loop_continuous\n"
            "ampeg_attack=0.005\n"
            "ampeg_release=0.02\n",
            encoding="utf-8",
        )
        return SFZInstrument(sfz_path)

    def test_session_tuning_renders_pitch_shifts_across_synth_sfz_wavetable(
        self,
    ) -> None:
        from vibewhl.assembly.session import Session
        from vibewhl.instruments.faust_synths import Synth
        from vibewhl.instruments.wavetable import WavetableSynth

        tuning_24tet = TuningSystem.preset("24-TET")
        note = NoteEvent(pitch=66, start_beat=0.0, duration_beats=1.5, velocity=110)
        expected_12tet = 440.0 * (2.0 ** ((66 - 69) / 12.0))
        expected_24tet = tuning_24tet.note_to_hz(66)

        sine_cycle = np.sin(
            2.0 * np.pi * np.arange(2048, dtype=np.float32) / 2048.0
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            engines: list[tuple[str, Any]] = [
                ("synth", Synth("sub_bass")),
                (
                    "wavetable",
                    WavetableSynth(sine_cycle, attack_s=0.005, release_s=0.02),
                ),
                ("sfz", self._make_sine_sfz(tmp_dir)),
            ]
            for name, engine in engines:
                s_default = Session(bpm=120.0, bars=1.0, title=f"{name}_12tet")
                s_default.add_track("tone", instrument=engine, pattern=[note])
                b_default = s_default.render(tmp_dir / f"{name}_default")

                s_micro = Session(
                    bpm=120.0, bars=1.0, tuning=tuning_24tet, title=f"{name}_24tet"
                )
                s_micro.add_track("tone", instrument=engine, pattern=[note])
                b_micro = s_micro.render(tmp_dir / f"{name}_micro")

                f_def = _dominant_freq_hz(b_default.stems["tone"])
                f_mic = _dominant_freq_hz(b_micro.stems["tone"])
                self.assertAlmostEqual(f_def, expected_12tet, delta=12.0, msg=name)
                self.assertAlmostEqual(f_mic, expected_24tet, delta=12.0, msg=name)

    def test_track_tuning_overrides_session_and_key_marker_tuning(self) -> None:
        from vibewhl.assembly.session import Session
        from vibewhl.instruments.wavetable import WavetableSynth

        session_tuning = TuningSystem.preset("24-TET")
        marker_tuning = TuningSystem.preset("just_intonation")

        def track_override_tuning(midi_note: int) -> float:
            # Shift up by +200 cents (whole tone)
            return 440.0 * (2.0 ** ((midi_note - 69 + 2) / 12.0))

        sine_cycle = np.sin(
            2.0 * np.pi * np.arange(2048, dtype=np.float32) / 2048.0
        ).astype(np.float32)
        wt = WavetableSynth(sine_cycle, attack_s=0.005, release_s=0.02)
        note = NoteEvent(pitch=66, start_beat=0.0, duration_beats=1.5, velocity=110)

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            sess = Session(bpm=120.0, bars=1.0, tuning=session_tuning)
            sess.playlist.add_key_marker(0.0, "C", "major", tuning=marker_tuning)
            sess.add_track(
                "overridden",
                instrument=wt,
                pattern=[note],
                tuning=track_override_tuning,
            )
            sess.add_track("inherited", instrument=wt, pattern=[note])
            bundle = sess.render(tmp_dir / "override")

            f_over = _dominant_freq_hz(bundle.stems["overridden"])
            f_inh = _dominant_freq_hz(bundle.stems["inherited"])
            self.assertAlmostEqual(f_over, track_override_tuning(66), delta=12.0)
            self.assertAlmostEqual(f_inh, marker_tuning.note_to_hz(66), delta=12.0)

    def test_mid_song_key_marker_tuning_splits_notes_by_span(self) -> None:
        from vibewhl.assembly.session import Session
        from vibewhl.instruments.wavetable import WavetableSynth

        tuning_24tet = TuningSystem.preset("24-TET")
        sine_cycle = np.sin(
            2.0 * np.pi * np.arange(2048, dtype=np.float32) / 2048.0
        ).astype(np.float32)
        wt = WavetableSynth(sine_cycle, attack_s=0.005, release_s=0.02)

        # At 120 BPM: beat 0..2 = 0.0..1.0s, beat 4..6 = 2.0..3.0s
        notes = [
            NoteEvent(pitch=66, start_beat=0.0, duration_beats=1.5, velocity=110),
            NoteEvent(pitch=66, start_beat=4.0, duration_beats=1.5, velocity=110),
        ]

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            sess = Session(bpm=120.0, bars=2.0)
            sess.playlist.add_key_marker(0.0, "C", "major", tuning=tuning_24tet)
            sess.playlist.add_key_marker(4.0, "C", "major", tuning=None)
            sess.add_track("melody", instrument=wt, pattern=notes)
            bundle = sess.render(tmp_dir / "mid_song")

            stem = bundle.stems["melody"]
            f_span1 = _dominant_freq_hz(stem, start_s=0.05, end_s=0.55)
            f_span2 = _dominant_freq_hz(stem, start_s=2.05, end_s=2.55)
            expected_12tet = 440.0 * (2.0 ** ((66 - 69) / 12.0))
            expected_24tet = tuning_24tet.note_to_hz(66)

            self.assertAlmostEqual(f_span1, expected_24tet, delta=12.0)
            self.assertAlmostEqual(f_span2, expected_12tet, delta=12.0)

    def test_session_inspect_and_inspect_text_report_session_and_track_tuning(
        self,
    ) -> None:
        from vibewhl.assembly.session import Session
        from vibewhl.core.buffer import AudioBuffer

        tuning_24tet = TuningSystem.preset("24-TET", reference_hz=432.0)

        def my_callable_tuning(midi_note: int) -> float:
            return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))

        class _CallableObj:
            def __call__(self, midi_note: int) -> float:
                return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))

        sess = Session(bpm=120.0, bars=2.0, tuning=tuning_24tet, title="tuned")
        sess.add_track("t_default", AudioBuffer.silence(4800))
        sess.add_track("t_fn", AudioBuffer.silence(4800), tuning=my_callable_tuning)
        sess.add_track("t_obj", AudioBuffer.silence(4800), tuning=_CallableObj())

        info = sess.inspect()
        ts = info["tuning_system"]
        self.assertEqual(ts["name"], "24-TET")
        self.assertEqual(ts["steps_per_period"], 24)
        self.assertAlmostEqual(ts["reference_hz"], 432.0)
        self.assertAlmostEqual(ts["period_cents"], 1200.0)

        self.assertIsNone(info["tracks"]["t_default"]["tuning"])
        self.assertEqual(info["tracks"]["t_fn"]["tuning"], "my_callable_tuning")
        self.assertEqual(info["tracks"]["t_obj"]["tuning"], "_CallableObj")

        text = sess.inspect_text()
        self.assertIn("Tuning: 24-TET", text)
        self.assertIn("tuning=my_callable_tuning", text)
        self.assertIn("tuning=_CallableObj", text)
        self.assertNotIn(
            "t_default: bus=master trim=+0.0dB fader=+0.0dB pan=+0.00 tuning=", text
        )

    def test_tuning_validation_rejects_invalid_values(self) -> None:
        from vibewhl.assembly.session import Session, Track
        from vibewhl.core.buffer import AudioBuffer

        bad_sess = Session(tuning=12345)  # type: ignore[arg-type]
        report = bad_sess.validate()
        self.assertFalse(report.ok)
        self.assertTrue(any(e.code == "invalid_tuning" for e in report.errors))

        with self.assertRaises(TypeError):
            Track(name="bad", tuning="not-a-tuning")  # type: ignore[arg-type]

        sess = Session()
        with self.assertRaises(TypeError):
            sess.add_track("bad_fn", AudioBuffer.silence(100), tuning=lambda: 440.0)  # type: ignore[arg-type]
