#!/usr/bin/env python
"""Tests for TimepixAnalysisDataset on synthetic raw files (see timepix4_synth):
the sparse table it keeps, the dense batches for multitau/twotime, get_events()
for the event correlator, and the routing of raw files to it."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from boost_corr.xpcs_aps_8idi.dataset import timepix4_reader as tpx4
from boost_corr.xpcs_aps_8idi.dataset.rigaku_handler import RigakuDataset
from boost_corr.xpcs_aps_8idi.dataset.timepix4_handler import (
    TimepixAnalysisDataset,
    load_run_config,
)
from boost_corr.xpcs_aps_8idi.dataset.utils import create_dataset, is_tempus_raw
from boost_corr.xpcs_aps_8idi.exceptions import ConfigurationError, DatasetError
from boost_corr.xpcs_aps_8idi.xpcs_result import create_unique_file

try:
    from . import timepix4_synth as synth
except ImportError:  # run as a script
    import timepix4_synth as synth

T0 = 6_164_759_765
BIN_S = 1e-5  # 400 ticks
BIN_SUB = round(BIN_S * 1e9 / tpx4.UNIT_NS)


def reference_frames(hits, cols, col_offsets=(0,), chip_of=None):
    """(pixel, frame) of every hit on the canvas, binned from the earliest hit."""
    t = np.array([synth.expected_time(h) for h in hits])
    chip = np.zeros(len(hits), dtype=int) if chip_of is None else np.array(chip_of)
    pixel = np.array([h["y"] * cols + h["x"] for h in hits]) + np.array(col_offsets)[chip]
    frame = (t - t.min()) // BIN_SUB
    return pixel, frame


def dense_reference(pixel, frame, num_frames, num_pixels):
    keep = frame < num_frames
    x = np.zeros((num_frames, num_pixels), dtype=np.int64)
    np.add.at(x, (frame[keep], pixel[keep]), 1)
    return x


class HandlerCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.rng = np.random.default_rng(11)

    def tearDown(self):
        self._tmp.cleanup()

    def no_cuts(self):
        path = self.dir / "no_cuts.json"
        path.write_text(json.dumps({"tot_range_ns": None, "drop_pixels": []}))
        return str(path)

    def all_batches(self, ds):
        return np.concatenate([ds[n].cpu().numpy() for n in range(len(ds))])


class TestTempus(HandlerCase):
    def make(self, n=3000, span=3 * 65536, **kw):
        self.hits = synth.random_hits(self.rng, n, T0 + 100, T0 + span)
        top = synth.write_tempus(self.dir, "A001_s_a0001_r00001", self.hits, T0, T0 + span)
        kw.setdefault("run_config_path", self.no_cuts())
        return TimepixAnalysisDataset(str(top), bin_time_s=BIN_S, batch_size=64,
                                      device="cpu", **kw)

    def test_sparse_table_and_dense_batches(self):
        ds = self.make()
        self.assertEqual((ds.detector, ds.num_chips), ("tempus", 1))
        self.assertEqual(ds.det_size, (512, 448))
        self.assertEqual(ds.dataset_type, "Timepix4Dataset")
        pixel, frame = reference_frames(self.hits, 448)
        self.assertEqual(ds.frame_num_raw, frame.max())  # the last frame is left out
        self.assertEqual(ds.frame_num, frame.max())
        dense = self.all_batches(ds)
        self.assertEqual(dense.shape, (ds.frame_num, 512 * 448))
        np.testing.assert_array_equal(
            dense, dense_reference(pixel, frame, ds.frame_num, 512 * 448))

    def test_get_events(self):
        ds = self.make()
        pixel, time_bin, count, bin_width_ns = ds.get_events()
        self.assertAlmostEqual(bin_width_ns, BIN_S * 1e9)
        for arr in (pixel, time_bin, count):
            self.assertEqual(arr.dtype, np.int64)
        self.assertTrue(np.all(np.diff(time_bin) >= 0))
        ref_pixel, ref_frame = reference_frames(self.hits, 448)
        key, ref_count = np.unique(ref_frame * 512 * 448 + ref_pixel, return_counts=True)
        np.testing.assert_array_equal(time_bin * 512 * 448 + pixel, key)
        np.testing.assert_array_equal(count, ref_count)
        self.assertEqual(count.sum(), len(self.hits))

    def test_frame_range_stride_and_average(self):
        ds = self.make(begin_frame=7, end_frame=407, stride_frame=2, avg_frame=5)
        pixel, frame = reference_frames(self.hits, 448)
        full = dense_reference(pixel, frame, 407, 512 * 448)
        expected = full[7:407:2].reshape(-1, 5, 512 * 448).mean(axis=1)
        dense = self.all_batches(ds)
        self.assertEqual(dense.shape, (40, 512 * 448))
        np.testing.assert_allclose(dense, expected)

    def test_mask_crop(self):
        keep = np.sort(self.rng.choice(512 * 448, 5000, replace=False))
        ds = self.make(mask_crop=keep)
        pixel, frame = reference_frames(self.hits, 448)
        full = dense_reference(pixel, frame, ds.frame_num, 512 * 448)
        np.testing.assert_array_equal(self.all_batches(ds), full[:, keep])

    def test_match_det_size_pads_the_chip(self):
        ds = self.make()
        ds.match_det_size((512, 1024))
        self.assertEqual(ds.det_size, (512, 1024))
        pixel, frame = reference_frames(self.hits, 1024)
        np.testing.assert_array_equal(
            self.all_batches(ds), dense_reference(pixel, frame, ds.frame_num, 512 * 1024))
        ev_pixel, ev_frame, _, _ = ds.get_events()
        self.assertEqual(set(zip(ev_pixel.tolist(), ev_frame.tolist())),
                         set(zip(pixel.tolist(), frame.tolist())))

    def test_match_det_size_leaves_other_shapes_alone(self):
        ds = self.make(n=300, span=20_000)
        for shape in ((512, 448), (1024, 448), (512, 400), (516, 1556)):
            ds.match_det_size(shape)
            self.assertEqual(ds.det_size, (512, 448))

    def test_default_filters_are_the_tempus_ones(self):
        ds = self.make(n=300, span=20_000, run_config_path=None)
        self.assertEqual(ds.read_stats["tot_range_ns"], tpx4.TOT_RANGE_TEMPUS)
        self.assertEqual(ds.read_stats["dropped_pixels"], len(tpx4.DROP_TEMPUS))

    def test_too_short_for_two_frames(self):
        hits = [{"x": 1, "y": 1, "tick": T0 + 40_000 + k} for k in range(5)]
        top = synth.write_tempus(self.dir, "short", hits, T0, T0 + 65536)
        with self.assertRaises(DatasetError):
            TimepixAnalysisDataset(str(top), bin_time_s=1e-3, device="cpu",
                                   run_config_path=self.no_cuts())


class TestThreeChips(HandlerCase):
    def test_canvas_and_common_time_origin(self):
        per_chip = [synth.random_hits(self.rng, 700, 30, 2 * 65536) for _ in range(3)]
        for chip, hits in enumerate(per_chip):
            synth.write_flat(self.dir / f"B002_s_a0001_r00001.tpx.{chip:03d}",
                             synth.aeon_words(hits))
        ds = TimepixAnalysisDataset(str(self.dir / "B002_s_a0001_r00001.tpx.000"),
                                    bin_time_s=BIN_S, batch_size=128, device="cpu",
                                    run_config_path=self.no_cuts())
        self.assertEqual((ds.detector, ds.num_chips), ("aeon750k", 3))
        self.assertEqual(ds.det_size, (512, 1352))
        hits = [h for chip in per_chip for h in chip]
        chip_of = [c for c, chip in enumerate(per_chip) for _ in chip]
        # one time origin for the detector (its earliest hit), not one per chip
        pixel, frame = reference_frames(hits, 1352, (904, 452, 0), chip_of)
        dense = self.all_batches(ds)
        np.testing.assert_array_equal(
            dense, dense_reference(pixel, frame, ds.frame_num, 512 * 1352))
        ev_pixel, ev_frame, ev_count, _ = ds.get_events()
        self.assertEqual(ev_count.sum(), len(hits))
        self.assertEqual(set(zip(ev_pixel.tolist(), ev_frame.tolist())),
                         set(zip(pixel.tolist(), frame.tolist())))
        # nothing lands in the two 4-column gaps between the chips
        cols = ev_pixel % 1352
        self.assertFalse(np.any(((cols >= 448) & (cols < 452)) | ((cols >= 900) & (cols < 904))))


class TestRouting(HandlerCase):
    def test_tempus_bin_goes_to_the_timepix_handler(self):
        hits = synth.random_hits(self.rng, 2000, T0 + 100, T0 + 65536)
        top = synth.write_tempus(self.dir, "C003_s_a0001_r00001", hits, T0, T0 + 65536)
        self.assertTrue(is_tempus_raw(top))
        ds, use_loader = create_dataset(str(top), bin_time_s=BIN_S, device="cpu")
        self.assertIsInstance(ds, TimepixAnalysisDataset)
        self.assertFalse(use_loader)

    def test_rigaku_bin_still_goes_to_the_rigaku_handler(self):
        path = self.dir / "D004_s_a0001_f100_r00001.bin"
        frame = np.repeat(np.arange(100, dtype=np.uint64), 51)  # 5100 words: not n x 5014 bytes
        pixel = self.rng.integers(0, 512 * 1024, frame.size).astype(np.uint64)
        ((frame << np.uint64(40)) | (pixel << np.uint64(16)) | np.uint64(1)).tofile(path)
        self.assertFalse(is_tempus_raw(path))
        ds, _ = create_dataset(str(path), device="cpu")
        self.assertIsInstance(ds, RigakuDataset)
        self.assertNotIsInstance(ds, TimepixAnalysisDataset)

    def test_result_file_name(self):
        for raw, expected in (
            ("C003_s_a0001_r00001_TOP.bin", "C003_s_a0001_r00001_results.hdf"),
            ("C003_s_a0001_r00001_BOT.bin", "C003_s_a0001_r00001_results.hdf"),
            ("B002_s_a0001_r00001.tpx.001", "B002_s_a0001_r00001_results.hdf"),
            ("D004_s_a0001_f100_r00001.bin", "D004_s_a0001_f100_r00001_results.hdf"),
        ):
            out = create_unique_file(str(self.dir), f"/data/{raw}", overwrite=True)
            self.assertEqual(Path(out).name, expected)


class TestRunConfig(HandlerCase):
    def test_json(self):
        path = self.dir / "run.json"
        path.write_text(json.dumps({
            "tot_range_ns": [3.125, 100], "drop_pixels": [[222, 511]],
            "recover_head": False, "chip_layout": "ignored"}))
        with self.assertLogs("boost_corr", level="WARNING"):
            options = load_run_config(str(path))
        self.assertEqual(options, {"tot_range_ns": (3.125, 100.0),
                                   "drop_pixels": ((222, 511),), "recover_head": False})

    def test_no_file(self):
        self.assertEqual(load_run_config(None), {})
        with self.assertRaises(ConfigurationError):
            load_run_config(str(self.dir / "missing.json"))


if __name__ == "__main__":
    unittest.main()
