#!/usr/bin/env python
"""End-to-end tests of solve_correlation for Multitau, Twotime and Both.

The datasets crop the frames to the valid pixels in the detector order, the
same for all the correlators; twotime sorts each batch by q bin on its own.
The c2 maps are compared with a per-bin reference that reads the pixels of a
bin from the maps, so a pixel that ends up in the wrong bin shows.
"""
import glob
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import h5py
import hdf5plugin
import numpy as np

from boost_corr.correlator import TwotimeCorrelator
from boost_corr.xpcs_aps_8idi import exceptions as exc
from boost_corr.xpcs_aps_8idi import twotime_result
from boost_corr.xpcs_aps_8idi.correlation import common, solve_correlation
from boost_corr.xpcs_aps_8idi.xpcs_qpartitionmap import XpcsQPartitionMap

DET_SIZE = (32, 48)
FRAME_NUM = 96

SCATTERING = (
    "xpcs/spatial_mean/intensity_vs_time",
    "xpcs/temporal_mean/scattering_1d",
    "xpcs/temporal_mean/scattering_1d_segments",
    "xpcs/temporal_mean/scattering_2d",
)


def make_maps():
    """three rings of four sectors; valid pixels that are in no bin around
    them, and the corners are masked"""
    y, x = np.indices(DET_SIZE)
    r = np.hypot(y - DET_SIZE[0] / 2, x - DET_SIZE[1] / 2)
    phi = np.arctan2(y - DET_SIZE[0] / 2, x - DET_SIZE[1] / 2)
    dqmap = np.where((r >= 4) & (r < 16), r // 4, 0).astype(np.uint32)
    sector = np.clip(((phi + np.pi) / (2 * np.pi) * 4).astype(np.uint32), 0, 3)
    sqmap = np.where(dqmap > 0, (dqmap - 1) * 4 + sector + 1, 0).astype(np.uint32)
    mask = (r < 22).astype(np.uint32)
    return dqmap, sqmap, mask


def make_frames(dqmap, sqmap):
    """Every dq bin blinks with its own period: half of the pixels of each sq
    bin with the wave, the other half against it. The frame normalization of
    twotime leaves the blinking in, and c2 is far from 1 and different in
    every bin. The counts are exact in bfloat16.
    """
    rng = np.random.default_rng(11)
    t = np.arange(FRAME_NUM)
    frames = rng.poisson(3.0, (FRAME_NUM,) + DET_SIZE).astype(np.uint16)
    for dq in range(1, int(dqmap.max()) + 1):
        wave = np.where((t // (3 + 2 * dq)) % 2 == 0, 1, -1)
        for sq in np.unique(sqmap[dqmap == dq]):
            pixels = np.flatnonzero(sqmap.ravel() == sq)
            sign = np.where(np.arange(len(pixels)) % 2 == 0, 1, -1)
            value = 10 + 8 * wave[:, None] * sign[None, :]
            frames.reshape(FRAME_NUM, -1)[:, pixels] = value
    return frames


def reference_c2(frames, dqmap, sqmap, mask, dq):
    """c2 of a dq bin in float64: every frame is divided by its average over
    each sq bin, then c2 = <I(t1) I(t2)> / (<I(t1)> <I(t2)>) over the bin"""
    frames = frames.reshape(frames.shape[0], -1).astype(np.float64)
    valid = mask.ravel() > 0
    roi = valid & (dqmap.ravel() == dq)
    series = []
    for sq in np.unique(sqmap.ravel()[roi]):
        x = frames[:, valid & (sqmap.ravel() == sq)]
        series.append(x / x.mean(axis=1, keepdims=True))
    x = np.hstack(series)
    total = x.sum(axis=1)
    return x @ x.T * x.shape[1] / np.outer(total, total)


def diagonal_average(c2):
    n = c2.shape[0]
    lag = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    return np.bincount(lag.ravel(), weights=c2.ravel()) / np.bincount(lag.ravel())


def read_result(fname):
    data = {}

    def visit(name, obj):
        if not isinstance(obj, h5py.Dataset) or obj.dtype.kind not in "iuf":
            return
        if name.startswith("xpcs/qmap") or "/config/" in name:
            return
        if name.startswith("xpcs/"):
            data[name] = obj[()]

    with h5py.File(fname, "r") as f:
        f.visititems(visit)
    return data


class TestSolveCorrelation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp()
        cls.dqmap, cls.sqmap, cls.mask = make_maps()
        cls.frames = make_frames(cls.dqmap, cls.sqmap)
        cls.raw = os.path.join(cls.tmpdir, "raw.h5")
        with h5py.File(cls.raw, "w") as f:
            f.create_dataset("/entry/data/data", data=cls.frames,
                             chunks=(1,) + DET_SIZE, **hdf5plugin.Bitshuffle())
        cls.meta = os.path.join(cls.tmpdir, "raw_metadata.hdf")
        with h5py.File(cls.meta, "w") as f:
            f["/entry/schema_version"] = "nexus"
        cls.qmap = os.path.join(cls.tmpdir, "qmap.h5")
        with h5py.File(cls.qmap, "w") as f:
            f["/qmap/dynamic_roi_map"] = cls.dqmap
            f["/qmap/static_roi_map"] = cls.sqmap
            f["/qmap/mask"] = cls.mask
        cls.cache = {}
        cls.files = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir)

    def solve(self, analysis_type, **kwargs):
        """the datasets of the result files of a run, one dict per file"""
        key = (analysis_type,) + tuple(sorted(kwargs.items(), key=repr))
        if repr(key) not in self.cache:
            output = tempfile.mkdtemp(dir=self.tmpdir)
            solve_correlation(
                analysis_type=analysis_type, qmap=self.qmap, raw=[self.raw],
                meta_fname=self.meta, output=output, gpu_id=-1, num_loaders=2,
                **kwargs)
            files = sorted(glob.glob(os.path.join(output, "*.hdf")))
            self.cache[repr(key)] = [read_result(f) for f in files]
            self.files[repr(key)] = files
        return self.cache[repr(key)]

    def solve_files(self, analysis_type, **kwargs):
        """the result files of a run"""
        self.solve(analysis_type, **kwargs)
        key = (analysis_type,) + tuple(sorted(kwargs.items(), key=repr))
        return self.files[repr(key)]

    def check_twotime(self, res, bins, frames=None):
        frames = self.frames if frames is None else frames
        np.testing.assert_array_equal(res["xpcs/twotime/processed_bins"], bins)
        maps = sorted(k for k in res if "/correlation_map/" in k)
        self.assertEqual(len(maps), len(bins))
        g2 = res["xpcs/twotime/normalized_g2"]
        self.assertEqual(g2.shape, (frames.shape[0], len(bins)))
        for n, (key, dq) in enumerate(zip(maps, bins)):
            ref = reference_c2(frames, self.dqmap, self.sqmap, self.mask, dq)
            # the blinking is in: this is not a flat map
            self.assertGreater(ref.max() - ref.min(), 1.0)
            # float32 all the way; a bfloat16 product was off by up to 0.03
            np.testing.assert_allclose(res[key], np.triu(ref), atol=1e-4)
            np.testing.assert_allclose(g2[:, n], diagonal_average(ref), atol=1e-4)

    def check_scattering(self, res, cropped):
        frames = self.frames.reshape(FRAME_NUM, -1).astype(np.float64)
        valid = self.mask.ravel() > 0
        saxs_2d = frames.mean(axis=0) * valid
        np.testing.assert_allclose(
            res["xpcs/temporal_mean/scattering_2d"].ravel(), saxs_2d, rtol=1e-6)
        # the average of a frame is over the pixels the dataset hands out
        intt = frames[:, valid].mean(axis=1) if cropped else frames.mean(axis=1)
        index, value = res["xpcs/spatial_mean/intensity_vs_time"]
        np.testing.assert_array_equal(index, np.arange(FRAME_NUM))
        np.testing.assert_allclose(value, intt, rtol=1e-6)
        # 12 segments of 8 frames, which add up to the whole
        saxs_1d = res["xpcs/temporal_mean/scattering_1d"]
        segments = res["xpcs/temporal_mean/scattering_1d_segments"]
        self.assertEqual(segments.shape, (12, saxs_1d.shape[1]))
        np.testing.assert_allclose(segments.sum(axis=0), saxs_1d[0], rtol=1e-5)

    def test_twotime(self):
        # the frames are cropped to the valid pixels at 1.0, and not at 0.0
        for crop in (1.0, 0.0):
            with self.subTest(crop_ratio_threshold=crop):
                (res,) = self.solve("Twotime", crop_ratio_threshold=crop)
                self.check_twotime(res, [1, 2, 3])
                self.check_scattering(res, cropped=crop == 1.0)
                self.assertFalse(any("/multitau/" in k for k in res))

    def test_twotime_dq_selection(self):
        for crop in (1.0, 0.0):
            with self.subTest(crop_ratio_threshold=crop):
                (res,) = self.solve("Twotime", crop_ratio_threshold=crop,
                                    dq_selection=[3, 1])
                self.check_twotime(res, [1, 3])
                # the scattering does not depend on the selection
                self.check_scattering(res, cropped=crop == 1.0)

    def test_twotime_dqmap_smooth(self):
        (res,) = self.solve("Twotime", crop_ratio_threshold=1.0, smooth="dqmap")
        self.assertEqual(len([k for k in res if "/correlation_map/" in k]), 3)

    def test_multitau_and_twotime_have_the_same_scattering(self):
        for crop in (1.0, 0.0):
            with self.subTest(crop_ratio_threshold=crop):
                (multitau,) = self.solve("Multitau", crop_ratio_threshold=crop)
                (twotime,) = self.solve("Twotime", crop_ratio_threshold=crop)
                self.check_scattering(multitau, cropped=crop == 1.0)
                for key in SCATTERING:
                    np.testing.assert_allclose(multitau[key], twotime[key], rtol=1e-6)

    def check_both(self, both, multitau, twotime):
        self.assertEqual(set(both), set(multitau) | set(twotime))
        for key, value in both.items():
            ref = twotime[key] if "/twotime/" in key else multitau[key]
            np.testing.assert_allclose(value, ref, rtol=1e-6, err_msg=key)

    def test_both_is_multitau_and_twotime(self):
        for kwargs in (
            dict(crop_ratio_threshold=1.0),
            dict(crop_ratio_threshold=0.0),
            dict(crop_ratio_threshold=1.0, dq_selection=[2]),
            dict(crop_ratio_threshold=1.0, avg_frame=2, stride_frame=2),
        ):
            with self.subTest(**kwargs):
                (both,) = self.solve("Both", **kwargs)
                (multitau,) = self.solve("Multitau", **kwargs)
                (twotime,) = self.solve("Twotime", **kwargs)
                self.check_both(both, multitau, twotime)
                # the dq selection is for twotime; multitau has all the bins
                self.assertEqual(both["xpcs/multitau/normalized_g2"].shape[1], 3)
                # a bin that is not computed has g2 = 0
                self.assertTrue(np.all(both["xpcs/multitau/normalized_g2"][0] > 0))

    def test_both_with_segments(self):
        kwargs = dict(crop_ratio_threshold=1.0, num_segments=2)
        both = self.solve("Both", **kwargs)
        multitau = self.solve("Multitau", **kwargs)
        twotime = self.solve("Twotime", **kwargs)
        self.assertEqual(len(both), 2)
        half = FRAME_NUM // 2
        for n in range(2):
            self.check_both(both[n], multitau[n], twotime[n])
            self.check_twotime(both[n], [1, 2, 3],
                               frames=self.frames[n * half : (n + 1) * half])

    def check_stored(self, fname, full_fname, forms=None, begin=0):
        """the two-time results of a file against those of a run that stored
        every c2 in full; begin: the first frame of the run"""
        with h5py.File(fname, "r") as f, h5py.File(full_fname, "r") as full:
            self.assertEqual(twotime_result.schema_version(f), 2)
            self.assertEqual(twotime_result.schema_version(full), 1)
            self.assertEqual(twotime_result.bins_of(f), twotime_result.bins_of(full))
            stored = twotime_result.forms_of(f)
            if forms is not None:
                self.assertEqual(stored, forms)
            self.assertTrue(set(stored) <= {"c2", "raw_dense", "raw_sparse"})
            for key in ("normalized_g2", "normalized_g2_segments"):
                np.testing.assert_allclose(f[f"/xpcs/twotime/{key}"][()],
                                           full[f"/xpcs/twotime/{key}"][()], rtol=1e-4)
            for (number, dq), form in zip(twotime_result.bins_of(f), stored):
                ref = twotime_result.c2_of(full, number)
                np.testing.assert_allclose(twotime_result.c2_of(f, number), ref,
                                           rtol=1e-5, atol=1e-4)
                preview, edges = twotime_result.preview_of(f, number)
                if form == "c2":
                    self.assertIsNone(preview)
                    continue
                # the counts are of the pixels of the bin, off the detector
                pixels = twotime_result.pixels_of(f, number)
                self.assertTrue(np.all(self.dqmap.ravel()[pixels] == dq))
                self.assertTrue(np.all(self.mask.ravel()[pixels] > 0))
                counts = twotime_result.counts_of(f, number)
                frames = self.frames.reshape(self.frames.shape[0], -1)
                frames = frames[begin : begin + counts.shape[0]]
                np.testing.assert_array_equal(counts, frames[:, pixels])
                # the preview: c2 averaged over the blocks its edges bound
                self.assertEqual((edges[0], edges[-1]), (0, ref.shape[0]))
                for a in range(len(edges) - 1):
                    for b in range(a + 1, len(edges) - 1):
                        block = ref[edges[a]:edges[a + 1], edges[b]:edges[b + 1]]
                        self.assertAlmostEqual(preview[a, b], block.mean(), delta=2e-4)
                        self.assertEqual(preview[a, b], preview[b, a])
            return stored

    def test_auto_storage_of_a_long_run(self):
        # every bin in its smallest form; c2 back from all of them
        for kwargs in (dict(crop_ratio_threshold=1.0), dict(crop_ratio_threshold=0.0),
                       dict(crop_ratio_threshold=1.0, dq_selection=[3, 1])):
            with self.subTest(**kwargs):
                (full,) = self.solve_files("Twotime", **kwargs)
                (auto,) = self.solve_files("Twotime", c2_storage="auto", c2_full_frames=32,
                                           **kwargs)
                stored = self.check_stored(auto, full)
                # the bins of these frames are small against the frames squared
                self.assertNotIn("c2", stored)
                with h5py.File(auto, "r") as f:
                    config = f["/xpcs/twotime/config"]
                    self.assertEqual(config["c2_storage"][()].decode(), "auto")
                    self.assertEqual(config["c2_full_frames"][()], 32)
                    self.assertLessEqual(len(twotime_result.frame_edges_of(f)) - 1, 1024)

    def test_auto_storage_of_a_short_run(self):
        # 96 frames are fewer than 2048: c2 in full, as zstd
        (full,) = self.solve_files("Twotime", crop_ratio_threshold=1.0)
        (auto,) = self.solve_files("Twotime", crop_ratio_threshold=1.0, c2_storage="auto")
        self.check_stored(auto, full, forms=["c2"] * 3)
        with h5py.File(auto, "r") as f:
            self.assertNotIn("bins", f["/xpcs/twotime"])
            self.assertNotIn("preview", f["/xpcs/twotime"])

    def test_every_storage_from_the_files(self):
        # the storages that name a form, from the raw file to the result file
        kwargs = dict(crop_ratio_threshold=1.0)
        (full,) = self.solve_files("Twotime", **kwargs)
        for storage, form in (("sparse", "raw_sparse"), ("dense", "raw_dense")):
            with self.subTest(storage=storage):
                (fname,) = self.solve_files("Twotime", c2_storage=storage, **kwargs)
                self.check_stored(fname, full, forms=[form] * 3)
                with h5py.File(fname, "r") as f:
                    self.assertEqual(f["/xpcs/twotime/config/c2_storage"][()].decode(), storage)
        (fname,) = self.solve_files("Twotime", c2_storage="upper-triangle-bfloat16", **kwargs)
        with h5py.File(fname, "r") as f, h5py.File(full, "r") as exact:
            self.assertEqual(twotime_result.schema_version(f), 2)
            self.assertEqual(twotime_result.forms_of(f), ["c2"] * 3)
            for number, _ in twotime_result.bins_of(f):
                key = f"/xpcs/twotime/correlation_map/c2_{number}"
                self.assertEqual(f[key].attrs["significant_bits"], 8)
                np.testing.assert_allclose(f[key][()], exact[key][()], rtol=2.0**-8)
                self.assertFalse(np.array_equal(f[key][()], exact[key][()]))
            np.testing.assert_allclose(f["/xpcs/twotime/normalized_g2"][()],
                                       exact["/xpcs/twotime/normalized_g2"][()], rtol=1e-6)
        # the name before the storages were told apart
        with self.assertRaises(Exception) as caught:
            self.solve_files("Twotime", c2_storage="full", **kwargs)
        self.assertIn("storage must be one of", str(caught.exception.__cause__))

    def test_auto_storage_with_both_and_segments(self):
        kwargs = dict(crop_ratio_threshold=1.0, c2_storage="auto", c2_full_frames=32)
        (both,) = self.solve("Both", **kwargs)
        (multitau,) = self.solve("Multitau", **kwargs)
        (twotime,) = self.solve("Twotime", **kwargs)
        self.check_both(both, multitau, twotime)
        self.assertTrue(any(key.startswith("xpcs/twotime/bins/") for key in both))

        full = self.solve_files("Both", crop_ratio_threshold=1.0, num_segments=2)
        auto = self.solve_files("Both", num_segments=2, **kwargs)
        self.assertEqual(len(auto), 2)
        for n, (a, b) in enumerate(zip(auto, full)):
            self.check_stored(a, b, begin=n * FRAME_NUM // 2)

    def test_failure_while_the_results_are_computed(self):
        # c2 of a bin is computed when it is written. A failure there (out of
        # memory, a filter that cannot write) was swallowed by the result
        # file, and a file without two-time results was reported as saved
        for kwargs in (dict(), dict(c2_storage="auto", c2_full_frames=32)):
            with self.subTest(**kwargs):
                output = tempfile.mkdtemp(dir=self.tmpdir)
                method = "correlate_bin_streamed" if kwargs else "correlate_bin"
                with patch.object(TwotimeCorrelator, method,
                                  side_effect=RuntimeError("out of memory")):
                    with self.assertRaises(Exception) as caught:
                        solve_correlation(
                            analysis_type="Twotime", qmap=self.qmap, raw=[self.raw],
                            meta_fname=self.meta, output=output, gpu_id=-1,
                            num_loaders=2, crop_ratio_threshold=1.0, **kwargs)
                self.assertIn("out of memory", repr(caught.exception.__cause__))
                # it failed computing, not saving
                self.assertIsInstance(caught.exception, exc.PostProcessingError)
                # neither the result file nor its temporary file is left
                self.assertEqual(os.listdir(output), [])

    def test_failure_while_a_result_is_written(self):
        # the appends are: the config (when the file is opened), the
        # scattering, the three bins, the summary
        append = common.XpcsResult.append
        for failing in (1, 4):
            with self.subTest(failing_append=failing):
                output = tempfile.mkdtemp(dir=self.tmpdir)
                calls = []

                def fail(result_file, payload, failing=failing, calls=calls):
                    calls.append(payload)
                    if len(calls) == failing:
                        raise OSError("disk full")
                    return append(result_file, payload)

                with patch.object(common.XpcsResult, "append", fail):
                    with self.assertRaises(exc.ResultSavingError) as caught:
                        solve_correlation(
                            analysis_type="Twotime", qmap=self.qmap, raw=[self.raw],
                            meta_fname=self.meta, output=output, gpu_id=-1, num_loaders=2,
                            crop_ratio_threshold=1.0)
                self.assertIn("disk full", repr(caught.exception.__cause__))
                # nothing was computed after the write that failed
                self.assertEqual(len(calls), failing)
                self.assertEqual(os.listdir(output), [])

    def test_twotime_time_is_logged_where_it_is_spent(self):
        # c2 is computed while the bins are written: that time is the time of
        # the results, not of a "normalization" that took none
        output = tempfile.mkdtemp(dir=self.tmpdir)
        with self.assertLogs("boost_corr", "INFO") as cm:
            solve_correlation(
                analysis_type="Both", qmap=self.qmap, raw=[self.raw],
                meta_fname=self.meta, output=output, gpu_id=-1, num_loaders=2,
                crop_ratio_threshold=1.0, verbose=True)
        text = "\n".join(cm.output)
        self.assertRegex(text, r"multitau results: \d+\.\d+s")
        self.assertRegex(text, r"twotime results: \d+\.\d+s")
        self.assertNotIn("normalization:", text)

    def test_partial_g2_of_a_reused_correlator(self):
        # the correlator of a segment is reset and used for the next one;
        # nothing of the first segment may be left in the partial g2
        kwargs = dict(crop_ratio_threshold=1.0, num_partial_g2=4)
        half = FRAME_NUM // 2
        segments = self.solve("Multitau", num_segments=2, **kwargs)
        self.assertEqual(len(segments), 2)
        for n, res in enumerate(segments):
            (ref,) = self.solve("Multitau", begin_frame=n * half,
                                end_frame=(n + 1) * half, **kwargs)
            self.assertEqual(set(res), set(ref))
            partial = res["xpcs/multitau/normalized_g2_partial"]
            self.assertEqual(partial.shape[0], 4)
            for key in res:
                np.testing.assert_allclose(res[key], ref[key], rtol=1e-6,
                                           err_msg=f"segment {n}: {key}")

    def test_bad_dq_selection_fails_before_the_data_is_read(self):
        from boost_corr.xpcs_aps_8idi.exceptions import QMapError
        for analysis_type in ("Twotime", "Both"):
            with self.subTest(analysis_type=analysis_type):
                with patch.object(common, "create_dataset") as create_dataset:
                    with self.assertRaises(QMapError) as ctx:
                        solve_correlation(
                            analysis_type=analysis_type, qmap=self.qmap,
                            raw=[self.raw], meta_fname=self.meta, gpu_id=-1,
                            dq_selection=[99])
                self.assertFalse(create_dataset.called)
                self.assertIn("no valid pixel", str(ctx.exception.__cause__))

    def test_cache_size_is_what_the_cache_takes(self):
        # the size multitau makes room for in -t Both is told from the
        # dataset, before the first frames set the dtype of the cache
        from boost_corr.xpcs_aps_8idi.dataset import create_dataset
        qpm = XpcsQPartitionMap(self.qmap, crop_ratio_threshold=1.0)
        for kwargs in (dict(avg_frame=1), dict(avg_frame=2)):
            with self.subTest(**kwargs):
                dset, use_loader = create_dataset(
                    self.raw, device="cpu", mask_crop=qpm.mask_crop,
                    begin_frame=0, end_frame=-1, stride_frame=1, **kwargs)
                self.addCleanup(getattr(dset, "close", lambda: None))
                correlator = TwotimeCorrelator.from_config(qpm, dset, "cpu")
                self.assertIsNone(correlator.cache)
                correlator.process_dataset(dset, verbose=False,
                                           use_loader=use_loader, num_workers=2)
                cache = correlator.cache
                self.assertEqual(cache.shape[0], dset.frame_num)
                self.assertAlmostEqual(
                    TwotimeCorrelator.cache_size_gb(qpm, dset),
                    cache.numel() * cache.element_size() / 1024**3)

    def test_both_shares_the_memory_limit(self):
        # both correlators are on the device at once: the frame cache of
        # twotime comes out of the memory that multitau may use
        class Dset:
            frame_num = 4096
            det_size = DET_SIZE
            dtype = np.int32
            avg_frame = 1

        qpm = XpcsQPartitionMap(self.qmap, crop_ratio_threshold=1.0)
        cache_gb = TwotimeCorrelator.cache_size_gb(qpm, Dset, [1, 3])
        pixel_num = int(np.sum((self.mask > 0) & np.isin(self.dqmap, [1, 3])))
        self.assertAlmostEqual(cache_gb, 4096 * pixel_num * 2 / 1024**3)

        def analyses_of(analysis_type):
            with patch.object(common, "run_jobs") as run_jobs:
                solve_correlation(
                    analysis_type=analysis_type, qmap=self.qmap, raw=[self.raw],
                    meta_fname=self.meta, gpu_id=-1, crop_ratio_threshold=1.0,
                    dq_selection=[1, 3], max_memory=2.0)
            return run_jobs.call_args.args[1]

        multitau, twotime = analyses_of("Both")
        self.assertEqual((multitau["label"], twotime["label"]),
                         ("multitau", "twotime"))
        correlator = multitau["correlator_factory"](Dset)
        self.assertAlmostEqual(correlator.max_memory, 2.0 - cache_gb)
        self.assertIsNotNone(correlator.scattering)
        # the scattering comes from multitau alone
        self.assertIsNone(twotime["correlator_factory"](Dset).scattering)
        self.assertTrue(twotime["normalize_opts"]["skip_scattering"])

        (multitau,) = analyses_of("Multitau")
        self.assertEqual(multitau["correlator_factory"](Dset).max_memory, 2.0)
        (twotime,) = analyses_of("Twotime")
        self.assertIsNotNone(twotime["correlator_factory"](Dset).scattering)


if __name__ == "__main__":
    unittest.main()
