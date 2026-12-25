"""Tests for timepix4_reader on synthetic raw files (see timepix4_synth): word
decoding, the two containers, 48-bit time reconstruction and time binning.

The reader has its kernels twice, as loops for numba and in numpy.  Every test runs with
both, and TestKernels compares the two on words that no detector would write."""
import importlib.util
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from boost_corr.xpcs_aps_8idi.dataset import timepix4_reader as tpx4

try:
    from . import timepix4_synth as synth
except ImportError:  # run as a script
    import timepix4_synth as synth

T0 = 6_164_759_765  # a free-running tempus counter does not start at zero


def events_as_set(events):
    return sorted(zip(events.index.tolist(), events.t_sub.tolist()))


def expected_set(hits, cols=tpx4.COLS, col_offset=0):
    return sorted(
        (h["y"] * cols + h["x"] + col_offset, synth.expected_time(h)) for h in hits
    )


def use_kernels(which):
    return mock.patch.object(tpx4, "kernels", which)


class NumpyKernels:
    """Mixin: the tests of a class once more, with the numpy kernels."""

    def setUp(self):
        patcher = use_kernels(tpx4.KERNELS_NUMPY)
        patcher.start()
        self.addCleanup(patcher.stop)
        super().setUp()


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.rng = np.random.default_rng(7)

    def tearDown(self):
        self._tmp.cleanup()

    def read_aeon_single(self, words, **kw):
        path = self.dir / "run.tpx"
        synth.write_flat(path, words)
        kw.setdefault("drop_pixels", None)
        return tpx4.read_events(path, **kw)


class TestWordDecode(TempDirCase):
    def test_pixel_and_fine_time(self):
        hits = [
            {"x": 0, "y": 0, "tick": 100},
            {"x": 447, "y": 0, "tick": 200, "frise": 31, "us": 7, "ue": 0},
            {"x": 0, "y": 255, "tick": 300, "frise": 1, "us": 0, "ue": 7},
            {"x": 447, "y": 256, "tick": 400, "frise": 16, "us": 3, "ue": 5},
            {"x": 123, "y": 511, "tick": 500},
            {"x": 222, "y": 300, "tick": 70_000, "frise": 9},
        ]
        events = self.read_aeon_single(synth.aeon_words(hits))
        self.assertEqual(events.shape, (512, 448))
        self.assertEqual(events.stats["clock_origin"], "T0Sync")
        self.assertEqual(events_as_set(events), expected_set(hits))

    def test_filters(self):
        hits = [
            {"x": 10, "y": 10, "tick": 100, "tot": 1},  # 25 ns
            {"x": 11, "y": 10, "tick": 200, "tot": 8},  # 200 ns
            {"x": 12, "y": 10, "tick": 300, "tot": 0x7FF},  # saturated
            {"x": 222, "y": 511, "tick": 400, "tot": 1},  # digital pixel
        ]
        words = synth.aeon_words(hits)
        kept = self.read_aeon_single(words, tot_range_ns=(3.125, 100.0))
        self.assertEqual(events_as_set(kept), expected_set(hits[:1] + hits[3:]))
        self.assertEqual(kept.totals()["tot_cut"], 1)
        self.assertEqual(kept.totals()["saturated_tot"], 1)

        masked = self.read_aeon_single(words, drop_pixels="auto", tot_range_ns=None)
        self.assertEqual(events_as_set(masked), expected_set(hits[:2]))

        everything = self.read_aeon_single(words, drop_saturated_tot=False)
        self.assertEqual(everything.index.size, 4)


class TestTimeReconstruction(TempDirCase):
    def test_many_rollovers(self):
        hits = synth.random_hits(self.rng, 4000, 30, 6 * 65536)
        events = self.read_aeon_single(synth.aeon_words(hits))
        self.assertEqual(events_as_set(events), expected_set(hits))
        self.assertNotIn("heartbeats_missing", events.totals())

    def test_missing_heartbeats(self):
        hits = synth.random_hits(self.rng, 6000, 30, 8 * 65536)
        heartbeats = [hb for hb in synth.regular_heartbeats(0, 8 * 65536) if hb[0] > 0]
        # one lost, then two in a row lost: gaps of 2 and 3 periods
        lost = [heartbeats[3][0], heartbeats[8][0], heartbeats[9][0]]
        heartbeats = [hb for hb in heartbeats if hb[0] not in lost]
        events = self.read_aeon_single(synth.aeon_words(hits, heartbeats=heartbeats))
        self.assertEqual(events_as_set(events), expected_set(hits))
        totals = events.totals()
        self.assertEqual(totals["heartbeats_missing"], 2 * 3)  # both halves
        self.assertGreater(totals["placed_across_gap"], 0)

    def test_stale_and_out_of_order_heartbeats(self):
        hits = synth.random_hits(self.rng, 4000, 30, 6 * 65536)
        heartbeats = [hb for hb in synth.regular_heartbeats(0, 6 * 65536) if hb[0] > 0]
        # the 5th heartbeat is written one period late, after the 6th
        heartbeats[4] = (heartbeats[4][0], heartbeats[5][1] + 1)
        words = synth.aeon_words(hits, heartbeats=heartbeats, stale_after_reset=3)
        events = self.read_aeon_single(words)
        self.assertEqual(events_as_set(events), expected_set(hits))
        self.assertEqual(events.totals()["heartbeats_rejected"], 2 * (3 + 1))

    def test_hit_written_late(self):
        hits = synth.random_hits(self.rng, 3000, 30, 5 * 65536)
        late = {"x": 5, "y": 400, "tick": 100_000}
        words = synth.aeon_words(hits + [late]).tolist()
        # move the late hit 12000 ticks down the stream, past a heartbeat
        w_late = synth.hit_word(**late)
        words.remove(w_late)
        after = next(h for h in hits if synth.half_of(h["y"]) == 0 and h["tick"] > 112_000)
        words.insert(words.index(synth.hit_word(**after)), w_late)
        events = self.read_aeon_single(np.array(words, dtype=np.uint64))
        self.assertEqual(events_as_set(events), expected_set(hits + [late]))

    def test_hits_before_the_clock_restart_are_left_out(self):
        hits = synth.random_hits(self.rng, 500, 30, 65536)
        words = synth.aeon_words(hits).tolist()
        stray = synth.hit_word(x=1, y=1, tick=12345)
        events = self.read_aeon_single(np.array([stray] + words, dtype=np.uint64))
        self.assertEqual(events_as_set(events), expected_set(hits))
        self.assertEqual(events.totals()["before_clock_start"], 1)

    def test_lost_t0sync_and_first_heartbeats(self):
        """Half 1 lost its T0Sync and its heartbeats of the first 40 rollovers (R0292 and
        Ic0378 have such a half): the restart that half 0 records is that of both."""
        ticks = np.arange(300, 50 * 65536, 997)
        hits = [{"x": int(k % 448), "y": 100 if k % 2 else 400, "tick": int(t)}
                for k, t in enumerate(ticks)]
        first = 40 * 65536
        late = {synth.control_word(1, synth.HEARTBEAT, t)
                for t, _ in synth.regular_heartbeats(0, first) if 0 < t < first}
        lost = late | {synth.control_word(1, synth.T0SYNC, 0)}
        words = [w for w in synth.aeon_words(hits, stale_after_reset=2).tolist() if w not in lost]
        events = self.read_aeon_single(np.array(words, dtype=np.uint64))
        self.assertEqual(events_as_set(events), expected_set(hits))
        self.assertEqual(events.stats["files"]["run.tpx"]["half1"]["t0sync_missing"], 1)

    def test_half_without_any_clock_word(self):
        """Its hits cannot be timed, whatever the other half has."""
        hits = synth.random_hits(self.rng, 2000, 300, 20 * 65536)
        words = synth.aeon_words(hits)
        header = (words >> np.uint64(55)) & np.uint64(0xFF)
        lost = (header >= 0xE0) & (words >> np.uint64(63) == 1)
        events = self.read_aeon_single(words[~lost])
        timed = [h for h in hits if synth.half_of(h["y"]) == 0]
        self.assertEqual(events_as_set(events), expected_set(timed))
        self.assertEqual(events.totals()["no_heartbeat"], len(hits) - len(timed))


class TestContainers(TempDirCase):
    def test_tempus_capture(self):
        hits = synth.random_hits(self.rng, 5000, T0 + 100, T0 + 5 * 65536)
        top = synth.write_tempus(self.dir, "acq_r00001", hits, T0, T0 + 5 * 65536)
        self.assertTrue(tpx4.is_udp_capture(top))
        for given in (top, self.dir / "acq_r00001_BOT.bin", self.dir):
            events = tpx4.read_events(given, drop_pixels=None, tot_range_ns=None)
            self.assertEqual(events.detector, "tempus")
            self.assertEqual(events.shape, (512, 448))
            self.assertEqual(events.stats["clock_origin"], "chip counter")
            self.assertEqual(events_as_set(events), expected_set(hits))

    def test_tempus_hits_before_the_first_heartbeat(self):
        hits = synth.random_hits(self.rng, 3000, T0 + 100, T0 + 4 * 65536)
        heartbeats = synth.regular_heartbeats(T0, T0 + 4 * 65536, phase=17660)
        heartbeats = [hb for hb in heartbeats if hb[0] > T0 + 20_000]
        top = synth.write_tempus(self.dir, "acq", hits, T0, T0 + 4 * 65536, heartbeats)
        events = tpx4.read_events(top, drop_pixels=None, tot_range_ns=None)
        self.assertEqual(events_as_set(events), expected_set(hits))
        first = heartbeats[0][0]
        late_start = tpx4.read_events(top, drop_pixels=None, tot_range_ns=None,
                                      recover_head=False)
        self.assertEqual(events_as_set(late_start),
                         expected_set([h for h in hits if h["tick"] > first]))

    def test_tempus_defaults_and_wide_canvas(self):
        hits = [
            {"x": 3, "y": 4, "tick": T0 + 500, "tot": 1},
            {"x": 5, "y": 300, "tick": T0 + 900, "tot": 9},  # 225 ns, outside the cut
            {"x": 0, "y": 511, "tick": T0 + 950, "tot": 1},  # masked by default
        ] + [{"x": 7, "y": 8, "tick": T0 + 1000 + 40 * k, "tot": 1} for k in range(700)]
        top = synth.write_tempus(self.dir, "acq", hits, T0, T0 + 40_000)
        events = tpx4.read_events(top, canvas_cols=1024)
        self.assertEqual(events.shape, (512, 1024))
        self.assertEqual(events.stats["tot_range_ns"], tpx4.TOT_RANGE_TEMPUS)
        self.assertEqual(events_as_set(events), expected_set(hits[:1] + hits[3:], cols=1024))

    def test_a_rigaku_bin_is_not_a_capture(self):
        path = self.dir / "rigaku.bin"
        self.rng.integers(0, 2**62, 5014, dtype=np.int64).astype("<u8").tofile(path)
        self.assertFalse(tpx4.is_udp_capture(path))

    def test_three_chips(self):
        per_chip = [synth.random_hits(self.rng, 800, 30, 3 * 65536) for _ in range(3)]
        for chip, hits in enumerate(per_chip):
            synth.write_flat(self.dir / f"acq.tpx.{chip:03d}", synth.aeon_words(hits))
        events = tpx4.read_events(self.dir / "acq.tpx.001", drop_pixels=None)
        self.assertEqual((events.detector, events.num_chips), ("aeon750k", 3))
        self.assertEqual(events.shape, (512, 1352))
        expected = []
        for hits, offset in zip(per_chip, (904, 452, 0)):
            expected += expected_set(hits, cols=1352, col_offset=offset)
        self.assertEqual(events_as_set(events), sorted(expected))

    def test_missing_member_file(self):
        synth.write_flat(self.dir / "acq.tpx.000", synth.aeon_words([{"x": 1, "y": 1, "tick": 50}]))
        with self.assertRaises(FileNotFoundError):
            tpx4.read_events(self.dir / "acq.tpx.000")


class TestBinning(unittest.TestCase):
    def reference(self, events, bin_time_s, t0=None):
        t0 = events.t_sub.min() if t0 is None else t0
        frame = np.floor((events.t_sub - t0) / (bin_time_s * 1e9 / tpx4.UNIT_NS)).astype(np.int64)
        keep = frame >= 0
        npix = events.shape[0] * events.shape[1]
        key, count = np.unique(frame[keep] * npix + events.index[keep], return_counts=True)
        return key % npix, key // npix, count

    def check(self, events, bin_time_s, **kw):
        index, frame, count = events.binned(bin_time_s, **kw)
        ref = self.reference(events, bin_time_s, kw.get("t0_sub"))
        np.testing.assert_array_equal(index, ref[0])
        np.testing.assert_array_equal(frame, ref[1])
        np.testing.assert_array_equal(count, ref[2])
        self.assertTrue(np.all(np.diff(frame) >= 0))

    def test_small(self):
        rng = np.random.default_rng(1)
        events = tpx4.Tpx4Events(
            rng.integers(0, 40, 5000).astype(np.uint32),
            rng.integers(-300, 2_000_000, 5000), (5, 8))
        for bin_time_s in (76.6925e-9, 1e-6, 1e-4):
            self.check(events, bin_time_s)
        self.check(events, 1e-6, t0_sub=1000)  # hits before t0 are left out

    def test_threaded_buckets(self):
        rng = np.random.default_rng(2)
        n = 4_200_000  # enough for several buckets and two slices
        events = tpx4.Tpx4Events(
            rng.integers(0, 2000, n).astype(np.uint32),
            rng.integers(0, 10_000_000_000, n), (40, 50))
        for bin_time_s in (76.6925e-9, 2e-5, 5e-3):
            self.check(events, bin_time_s)

    def test_no_hits(self):
        events = tpx4.Tpx4Events(np.empty(0, np.uint32), np.empty(0, np.int64), (512, 448))
        index, frame, count = events.binned(1e-6)
        self.assertEqual((index.size, frame.size, count.size), (0, 0, 0))


class TestWordDecodeNumpy(NumpyKernels, TestWordDecode):
    pass


class TestTimeReconstructionNumpy(NumpyKernels, TestTimeReconstruction):
    pass


class TestContainersNumpy(NumpyKernels, TestContainers):
    pass


class TestBinningNumpy(NumpyKernels, TestBinning):
    pass


class TestKernels(TempDirCase):
    """The numpy kernels give what the loops give: the same hits in the same order, and
    the same counters."""

    def both(self, func):
        """func() with the loops and with the numpy kernels, these also in small chunks."""
        with use_kernels(tpx4.KERNELS_LOOPS):
            yield func()
        with use_kernels(tpx4.KERNELS_NUMPY), warnings.catch_warnings():
            warnings.simplefilter("error")
            yield func()
            for chunk in (1, 97, 1000):
                with mock.patch.object(tpx4, "_CHUNK", chunk):
                    yield func()

    def compare_files(self, path, **kw):
        first = None
        for index, t_sub, stats, _ in self.both(lambda: tpx4.decode_file(path, **kw)):
            if first is None:
                first = (index, t_sub, stats)
                continue
            np.testing.assert_array_equal(index, first[0])
            np.testing.assert_array_equal(t_sub, first[1])
            self.assertEqual(stats, first[2])
        return first

    def messy_words(self, n_random):
        """A stream with gaps and stale heartbeats, and random words here and there."""
        hits = synth.random_hits(self.rng, 1500, 30, 12 * 65536)
        for hit in hits[::7]:
            hit.update(tot=int(self.rng.choice([0, 5, 60, 0x7FF])), ffall=9)
        heartbeats = [hb for hb in synth.regular_heartbeats(0, 12 * 65536) if hb[0] > 0]
        # gaps of 2 to 4 periods, one of them where there are no hits
        heartbeats = [hb for k, hb in enumerate(heartbeats) if k not in (3, 8, 9, 14, 15, 16)]
        hits = [h for h in hits if not 13 * 32769 < h["tick"] < 18 * 32769]
        words = synth.aeon_words(hits, heartbeats=heartbeats, stale_after_reset=2)
        words[self.rng.integers(0, words.size, 40)] = 0
        extra = self.rng.integers(0, 2**64, n_random, dtype=np.uint64)
        return np.insert(words, self.rng.integers(0, words.size, n_random), extra)

    def test_decode(self):
        path = self.dir / "run.tpx"
        drop = self.rng.random(tpx4.NPIX) < 0.1
        for n_random in (0, 300):
            synth.write_flat(path, self.messy_words(n_random))
            for kw in (
                {},
                {"recover_head": False, "drop": drop, "tot_range_ns": (3.125, 100.0)},
                {"drop_bad_uft": False, "drop_saturated_tot": False, "col_offset": 452,
                 "det_cols": 1352},
            ):
                with self.subTest(n_random=n_random, **{k: str(v)[:20] for k, v in kw.items()}):
                    index, _, stats = self.compare_files(path, **kw)
                    self.assertGreater(index.size, 500)
                    self.assertGreater(stats["half0"]["placed_across_gap"], 0)

    def test_decode_without_a_clock(self):
        """Hits before the first control word, no T0Sync, and a half without heartbeats."""
        hits = synth.random_hits(self.rng, 600, T0 + 100, T0 + 3 * 65536)
        heartbeats = synth.regular_heartbeats(T0 + 40_000, T0 + 3 * 65536)
        words = synth.half_stream(hits, 0, heartbeats) + synth.half_stream(hits, 1, [])
        path = self.dir / "run.tpx"
        synth.write_flat(path, words)
        for recover_head in (True, False):
            index, _, stats = self.compare_files(path, recover_head=recover_head)
            self.assertGreater(index.size, 0)
            self.assertGreater(stats["half1"]["no_heartbeat"], 0)

    def test_decode_nothing(self):
        path = self.dir / "run.tpx"
        for words in ([], [0, 0], [synth.control_word(0, synth.HEARTBEAT, 5)]):
            synth.write_flat(path, words)
            self.assertEqual(self.compare_files(path)[0].size, 0)

    def test_capture_with_any_number_of_words_in_use(self):
        n = 9
        frames = self.rng.integers(0, 256, (n, tpx4.UDP_FRAME), dtype=np.uint8)
        frames[:, 49:53] = np.frombuffer(tpx4.UDP_MAGIC, np.uint8)
        for f, used in enumerate((4928, 4960, 0, 8, 24, 4936, 5000, 65535, 4928)):
            frames[f, :2] = np.frombuffer(used.to_bytes(2, "big"), np.uint8)
        path = self.dir / "acq_TOP.bin"
        frames.tofile(path)
        first, *others = self.both(lambda: tpx4.read_words(path))
        # 0 and what does not fit stand for all 620 words
        self.assertEqual(first.size, 616 + 620 + 620 + 1 + 3 + 617 + 620 + 620 + 616)
        for words in others:
            np.testing.assert_array_equal(words, first)

    def test_binned(self):
        events = tpx4.Tpx4Events(
            self.rng.integers(0, 40, 3000).astype(np.uint32),
            self.rng.integers(-300, 200_000, 3000), (5, 8))
        for kw in ({}, {"t0_sub": 1000}):
            first, *others = self.both(lambda: events.binned(1e-6, **kw))
            for rows in others:
                for column, expected in zip(rows, first):
                    np.testing.assert_array_equal(column, expected)
                    self.assertEqual(column.dtype, expected.dtype)

    def test_numpy_is_used_without_numba(self):
        spec = importlib.util.spec_from_file_location("reader_without_numba", tpx4.__file__)
        reader = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"numba": None, spec.name: reader}):
            spec.loader.exec_module(reader)
        self.assertIs(reader.kernels, reader.KERNELS_NUMPY)
        hits = synth.random_hits(self.rng, 500, 30, 65536)
        path = self.dir / "run.tpx"
        synth.write_flat(path, synth.aeon_words(hits))
        events = reader.read_events(path, drop_pixels=None)
        self.assertEqual(events_as_set(events), expected_set(hits))


if __name__ == "__main__":
    unittest.main()
