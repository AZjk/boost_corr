#!/usr/bin/env python
"""How the two-time results are stored: the schema version, c2 in full for a
short run, and for a long one every bin in the smallest of its triangle and
its photon counts, with a preview. Whatever the form, the reader gives the c2
back that the correlator formed."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from boost_corr.correlator import TwotimeCorrelator
from boost_corr.correlator import storage as storage_module
from boost_corr.correlator import twotime as twotime_module
from boost_corr.correlator.storage import (
    RowBlocks,
    Stored,
    integer_dtype,
    narrow_integers,
    stored_bytes,
)
from boost_corr.correlator.twotime import (
    add_diagonal_sums,
    add_power,
    diagonal_means,
    fft_size,
    frame_blocks,
    lag_sums,
    to_host,
)
from boost_corr.xpcs_aps_8idi import twotime_result as reader
from boost_corr.xpcs_aps_8idi.hdf_reader import put_results_in_hdf5

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
ZSTD_ID, BITSHUFFLE_ID = "32015", "32008"
BFLOAT16 = "upper-triangle-bfloat16"


def naive_diagonal_means(c2):
    return np.array([np.diagonal(c2, k).mean() for k in range(c2.shape[0])])


def make_qinfo(sizes, sq_per_dq=2):
    """dq bins of the sizes, one after the other, each split in sq bins"""
    qinfo = {"dq_idx": [], "dq_slc": [], "sq_idx": [], "sq_slc": []}
    start = 0
    for n, size in enumerate(sizes):
        qinfo["dq_idx"].append(n + 1)
        qinfo["dq_slc"].append(slice(start, start + size))
        cuts = np.linspace(start, start + size, sq_per_dq + 1).astype(int)
        for a, b in zip(cuts[:-1], cuts[1:]):
            qinfo["sq_idx"].append(len(qinfo["sq_idx"]) + 1)
            qinfo["sq_slc"].append(slice(int(a), int(b)))
        start += size
    return qinfo


class TestDiagonalSums(unittest.TestCase):
    def test_means_of_the_diagonals(self):
        rng = np.random.default_rng(0)
        for N in (1, 2, 7, 33):
            a = rng.random((N, N))
            c2 = torch.tensor(a + a.T)
            for rows in (1, 4, 1024):
                with self.subTest(N=N, rows=rows), patch.object(twotime_module, "DIAGONAL_ROWS", rows):
                    np.testing.assert_allclose(
                        diagonal_means(c2).numpy(), naive_diagonal_means(c2.numpy()), rtol=1e-6)

    def test_a_block_of_rows(self):
        # rows 3 to 5 of a 9 x 9 matrix, from the diagonal on
        c2 = torch.arange(81, dtype=torch.float64).reshape(9, 9)
        total = torch.zeros(9, dtype=torch.float64)
        add_diagonal_sums(total, c2[3:6, 3:])
        expected = [sum(float(c2[r, r + k]) for r in (3, 4, 5) if r + k < 9) for k in range(9)]
        np.testing.assert_array_equal(total.numpy(), expected)

    def test_frame_blocks(self):
        np.testing.assert_array_equal(frame_blocks(10, 1024), np.arange(11))
        edges = frame_blocks(2049, 1024)  # blocks of three frames
        self.assertEqual((edges[0], edges[1], edges[-1], len(edges) - 1), (0, 3, 2049, 683))
        edges = frame_blocks(100000, 1024)
        self.assertLessEqual(len(edges) - 1, 1024)
        self.assertEqual(set(np.diff(edges)[:-1]), {98})
        self.assertEqual(edges[-1], 100000)
        # the last block has what is left
        np.testing.assert_array_equal(frame_blocks(25, 8), [0, 4, 8, 12, 16, 20, 24, 25])


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_narrowest_integers(self):
        self.assertEqual(integer_dtype(255), np.uint8)
        self.assertEqual(integer_dtype(256), np.uint16)
        self.assertEqual(integer_dtype(70000), np.uint32)
        self.assertEqual(integer_dtype(100, -1), np.int8)
        self.assertEqual(narrow_integers(np.array([0, 3], dtype=np.int64)).dtype, np.uint8)
        self.assertEqual(narrow_integers(np.array([0, 300], dtype=np.int64)).dtype, np.uint16)
        self.assertEqual(narrow_integers(np.array([-2, 3], dtype=np.int64)).dtype, np.int8)
        self.assertEqual(narrow_integers(np.array([0.5])).dtype, np.float64)

    def test_stored_and_row_blocks(self):
        rng = np.random.default_rng(1)
        data = rng.poisson(0.2, (1000, 300)).astype(np.uint8)
        fname = os.path.join(self.tmpdir, "s.h5")
        with h5py.File(fname, "w") as f:
            for name in ("zstd", "zstd_shuffle"):
                Stored(data, name).write(f, name)
            Stored(data, "zstd", attrs={"significant_bits": 8}).write(f, "attrs")
            with self.assertRaisesRegex(ValueError, "unknown filter"):
                Stored(data, "bitshuffle").write(f, "bitshuffle")
            blocks = (data[a:a + 256] for a in range(0, 1000, 256))
            RowBlocks(data.shape, data.dtype, blocks, "zstd").write(f, "rows")
            Stored(np.zeros(0, dtype=np.uint8)).write(f, "empty")
            with self.assertRaisesRegex(ValueError, "rows were written"):
                RowBlocks(data.shape, data.dtype, iter([data[:10]]), "zstd").write(f, "short")
        with h5py.File(fname, "r") as f:
            for name in ("zstd", "zstd_shuffle", "rows"):
                np.testing.assert_array_equal(f[name][()], data)
                self.assertEqual(f[name].chunks, (256, 300))
                self.assertLess(f[name].id.get_storage_size(), data.nbytes / 2)
            self.assertIn(ZSTD_ID, f["zstd"]._filters)
            self.assertTrue(f["zstd_shuffle"].shuffle)
            self.assertEqual(dict(f["attrs"].attrs), {"significant_bits": 8})
            self.assertEqual(dict(f["zstd"].attrs), {})
            self.assertEqual(f["empty"].shape, (0,))
            size = f["zstd"].id.get_storage_size()
        # the size from memory is the size in the file
        self.assertEqual(stored_bytes({"a": (data, "zstd")}), size)


class TestChunksCompressedHere(unittest.TestCase):
    """the chunks are compressed outside of HDF5, several at a time: the
    file must be the one the filters of HDF5 write"""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        rng = np.random.default_rng(5)
        self.arrays = {
            # 1000 rows: three whole chunks and one of 232 rows
            "counts_u8": rng.poisson(0.3, (1000, 70)).astype(np.uint8),
            "counts_u16": rng.poisson(300, (1000, 70)).astype(np.uint16),
            "c2_f32": rng.normal(1, 0.1, (600, 600)).astype(np.float32),
            "one_chunk": rng.poisson(2, (100, 30)).astype(np.uint8),
            # one dimension, more than a chunk of 2**20 elements
            "indices": rng.integers(0, 4000, 2**20 + 5000).astype(np.uint16),
        }

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def write(self, name, without_library=False):
        fname = os.path.join(self.tmpdir, name)
        target = storage_module.zstd_library
        with h5py.File(fname, "w") as f, \
                patch.object(storage_module, "zstd_library", (lambda: None) if without_library else target):
            for key, data in self.arrays.items():
                for filter in ("zstd", "zstd_shuffle"):
                    Stored(data, filter).write(f, f"{key}/{filter}")
                blocks = (data[a:a + 512] for a in range(0, data.shape[0], 512))
                RowBlocks(data.shape, data.dtype, blocks, "zstd_shuffle").write(f, f"{key}/rows")
        return fname

    def test_the_library_is_there(self):
        # without it nothing below compares anything
        self.assertIsNotNone(storage_module.zstd_library())

    def test_same_bytes_as_the_filters_of_hdf5(self):
        here, hdf5 = self.write("here.h5"), self.write("hdf5.h5", without_library=True)
        with h5py.File(here, "r") as a, h5py.File(hdf5, "r") as b:
            for key, data in self.arrays.items():
                for name in ("zstd", "zstd_shuffle", "rows"):
                    x, y = a[f"{key}/{name}"], b[f"{key}/{name}"]
                    with self.subTest(key=key, name=name):
                        np.testing.assert_array_equal(x[()], data)
                        np.testing.assert_array_equal(y[()], data)
                        self.assertEqual((x.chunks, x.dtype, x._filters), (y.chunks, y.dtype, y._filters))
                        self.assertEqual(x.id.get_num_chunks(), y.id.get_num_chunks())
                        for n in range(x.id.get_num_chunks()):
                            offset = x.id.get_chunk_info(n).chunk_offset
                            mask_x, raw_x = x.id.read_direct_chunk(offset)
                            mask_y, raw_y = y.id.read_direct_chunk(offset)
                            self.assertEqual((mask_x, mask_y), (0, 0))
                            self.assertEqual(raw_x, raw_y)
                        # the size the choice of a form goes by is the size in the file
                        if name != "rows":
                            self.assertEqual(stored_bytes({"a": (data, name)}), x.id.get_storage_size())

    def test_sizes_without_the_library(self):
        for key, data in self.arrays.items():
            with patch.object(storage_module, "zstd_library", lambda: None):
                slow = stored_bytes({"a": (data, "zstd_shuffle")})
            self.assertEqual(stored_bytes({"a": (data, "zstd_shuffle")}), slow, key)

    def test_rows_that_are_not_whole_chunks(self):
        # blocks of 100 rows in chunks of 256: HDF5 writes them
        data = self.arrays["counts_u16"]
        fname = os.path.join(self.tmpdir, "ragged.h5")
        with h5py.File(fname, "w") as f:
            blocks = (data[a:a + 100] for a in range(0, 1000, 100))
            RowBlocks(data.shape, data.dtype, blocks, "zstd_shuffle").write(f, "rows")
        with h5py.File(fname, "r") as f:
            np.testing.assert_array_equal(f["rows"][()], data)

    def test_several_chunks_are_compressed_at_a_time(self):
        data = np.zeros((256 * 8, 4), dtype=np.uint8)
        seen = set()
        encode = storage_module.encode_chunk

        def slow(chunk, filter):
            import threading
            import time
            seen.add(threading.current_thread().name)
            time.sleep(0.05)
            return encode(chunk, filter)

        with patch.object(storage_module, "encode_chunk", slow):
            self.assertEqual(len(list(storage_module.encoded_chunks(data, "zstd"))), 8)
        if storage_module.COMPRESS_THREADS > 1:
            self.assertGreater(len(seen), 1)


class TestLagSums(unittest.TestCase):
    """the sums of the diagonals of c2 = x x^T from a transform of every
    pixel along time, against the sums themselves"""

    @staticmethod
    def direct(x):
        c2 = x @ x.T
        return np.array([np.trace(c2, offset=k) for k in range(x.shape[0])])

    def sums(self, x, device="cpu", pieces=1):
        N = x.shape[0]
        size = fft_size(2 * N - 1)
        power = torch.zeros(size // 2 + 1, dtype=torch.float64, device=device)
        for columns in np.array_split(np.arange(x.shape[1]), pieces):
            add_power(power, torch.tensor(x[:, columns].T.copy(), dtype=torch.float64, device=device), size)
        return lag_sums(power, size, N).cpu().numpy()

    def test_fft_size(self):
        self.assertEqual([fft_size(n) for n in (-1, 0, 1, 2, 11, 13, 17, 97, 1199, 19999)],
                         [1, 1, 1, 2, 12, 14, 18, 98, 1200, 20000])

    def test_every_lag_of_a_dense_series(self):
        rng = np.random.default_rng(3)
        for frames in (1, 2, 5, 96, 601):
            x = rng.poisson(3.0, (frames, 37)).astype(np.float64)
            for device in DEVICES:
                with self.subTest(frames=frames, device=device):
                    np.testing.assert_allclose(self.sums(x, device, pieces=3), self.direct(x),
                                               rtol=1e-11)

    def test_the_last_lags_next_to_a_large_lag_0(self):
        # few photons: lag 0 is the sum of the squares, 1e4 times the last
        # lag, which is a single product per pixel. In float32 the transform
        # would be off by percents there
        rng = np.random.default_rng(4)
        x = rng.poisson(0.05, (4000, 300)).astype(np.float64) * 20.0
        x[:, 0] = 1.0  # a pixel that is never zero: no lag is empty
        ref = self.direct(x)
        self.assertGreater(ref[0] / ref[-1], 1e4)
        for device in DEVICES:
            np.testing.assert_allclose(self.sums(x, device), ref, rtol=1e-9)

    def test_an_empty_lag_is_zero(self):
        # photons in the first and in the last frames only: no pair of
        # frames 100 to 899 apart has a product
        x = np.zeros((1000, 5))
        x[:100] = 2.0
        x[900:] = 3.0
        ref = self.direct(x)
        self.assertTrue(np.all(ref[100:800] == 0))
        for device in DEVICES:
            got = self.sums(x, device)
            np.testing.assert_array_equal(got[100:800], 0)
            np.testing.assert_allclose(got, ref, rtol=1e-11)

    def test_a_series_without_a_photon(self):
        np.testing.assert_array_equal(self.sums(np.zeros((50, 4))), 0)


class TestToHost(unittest.TestCase):
    def test_counts_are_narrowed_on_the_device(self):
        values = [0, 1, 255, 256, 32767, 32768, 65535]
        for device in DEVICES:
            for source in (torch.int32, torch.int64):
                tensor = torch.tensor(values, dtype=source, device=device)
                for dtype in (np.uint16, np.uint32, np.int32, np.int64):
                    with self.subTest(device=device, source=source, dtype=dtype):
                        out = to_host(tensor, dtype)
                        self.assertEqual(out.dtype, dtype)
                        np.testing.assert_array_equal(out, values)
            small = torch.tensor([0, 7, 255], dtype=torch.int32, device=device)
            np.testing.assert_array_equal(to_host(small, np.uint8), [0, 7, 255])
            self.assertEqual(to_host(small, np.uint8).dtype, np.uint8)
            signed = torch.tensor([-128, -1, 127], dtype=torch.int32, device=device)
            np.testing.assert_array_equal(to_host(signed, np.int8), [-128, -1, 127])
            np.testing.assert_array_equal(to_host(signed * 200, np.int16), [-25600, -200, 25400])


class TwotimeStorageCase(unittest.TestCase):
    """three bins of a different character: few bright pixels, many bright
    ones, and many with hardly a photon"""

    FRAME_NUM = 600
    SIZES = (40, 3000, 4000)
    RATES = (1.0, 20.0, 0.003)
    FORMS = ["raw_dense", "c2", "raw_sparse"]

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        rng = np.random.default_rng(2)
        self.counts = np.hstack([
            rng.poisson(rate, (self.FRAME_NUM, size)) for size, rate in zip(self.SIZES, self.RATES)
        ])
        self.counts[7] = 0  # a frame without a photon
        self.qinfo = make_qinfo(self.SIZES)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def correlate(self, counts=None, dtype=torch.uint8, smooth="sqmap", device="cpu", name="r.h5",
                  **kwargs):
        """run the correlator over the counts, write what it yields; returns
        the correlator and the file"""
        counts = self.counts if counts is None else counts
        frames = torch.as_tensor(counts).to(dtype)
        kwargs.setdefault("det_size", (1, counts.shape[1]))
        tt = TwotimeCorrelator(self.qinfo, counts.shape[0], device=device, **kwargs)
        for a in range(0, counts.shape[0], 64):
            tt.process(frames[a:a + 64].to(device))
        if smooth is not None:
            tt.post_process(smooth_method=smooth)
        fname = os.path.join(self.tmpdir, name)
        if os.path.exists(fname):
            os.remove(fname)
        # every bin goes to the file before the next one is computed
        tt.write_results(lambda payload: put_results_in_hdf5(fname, payload))
        return tt, fname

    def reference(self, smooth="sqmap", counts=None):
        """c2 of every bin with the loops of the reader's description, in
        float64"""
        counts = self.counts if counts is None else counts
        out = []
        for n, dq in enumerate(self.qinfo["dq_slc"]):
            X = counts[:, dq].astype(np.float64)
            blocks = {"sqmap": [s for s in self.qinfo["sq_slc"] if dq.start <= s.start and s.stop <= dq.stop],
                      "dqmap": [dq], None: []}[smooth]
            for s in blocks:
                a = slice(s.start - dq.start, s.stop - dq.start)
                avg = X[:, a].mean(axis=1, keepdims=True)
                avg[avg <= 0] = 1
                X[:, a] /= avg
            total = X.sum(axis=1, keepdims=True)
            total[total <= 0] = 1
            X *= np.sqrt(X.shape[1]) / total
            out.append(X @ X.T)
        return out


class TestForms(TwotimeStorageCase):
    def test_upper_triangle_is_version_1(self):
        _, fname = self.correlate()
        with h5py.File(fname, "r") as f:
            self.assertEqual(reader.schema_version(f), 1)
            self.assertEqual(f["/xpcs/twotime"].attrs["boost_corr_version"],
                             twotime_module.__version__)
            self.assertEqual(sorted(f["/xpcs/twotime"]),
                             ["correlation_map", "normalized_g2", "normalized_g2_segments",
                              "processed_bins"])
            self.assertEqual(f["/xpcs/twotime/correlation_map/c2_00001"].compression, "lzf")
            self.assertEqual(reader.forms_of(f), ["c2"] * 3)
            for (number, dq), ref in zip(reader.bins_of(f), self.reference()):
                np.testing.assert_allclose(reader.c2_of(f, number), ref, rtol=1e-5, atol=1e-4)

    def test_a_short_run_stores_c2_in_full(self):
        # up to full_frames frames: the triangle of every bin, no preview
        for full_frames in (self.FRAME_NUM, 2048):
            with self.subTest(full_frames=full_frames):
                _, fname = self.correlate(storage="auto", full_frames=full_frames)
                with h5py.File(fname, "r") as f:
                    group = f["/xpcs/twotime"]
                    self.assertEqual(reader.schema_version(f), 2)
                    self.assertEqual(reader.forms_of(f), ["c2"] * 3)
                    self.assertNotIn("bins", group)
                    self.assertNotIn("preview", group)
                    self.assertNotIn("preview_frame_edges", group)
                    self.assertTrue(np.all(np.isnan(group["candidate_bytes"][()])))
                    c2 = group["correlation_map/c2_00002"]
                    self.assertIn(ZSTD_ID, c2._filters)
                    self.assertTrue(c2.shuffle)
                    self.assertNotIn("significant_bits", c2.attrs)
                    self.assertEqual((c2.dtype, c2.chunks), (np.float32, (256, self.FRAME_NUM)))
                    for (number, _), ref in zip(reader.bins_of(f), self.reference()):
                        np.testing.assert_allclose(reader.c2_of(f, number), ref, rtol=1e-5, atol=1e-4)

    def test_a_long_run_stores_the_smallest_form(self):
        for device in DEVICES:
            with self.subTest(device=device):
                tt, fname = self.correlate(storage="auto", full_frames=64, preview_size=64,
                                           device=device)
                self.check_forms(tt, fname)

    def check_forms(self, tt, fname, smooth="sqmap", preview_size=64, estimate=0.25, c2_sized=None):
        N = self.FRAME_NUM
        with h5py.File(fname, "r") as f:
            group = f["/xpcs/twotime"]
            self.assertEqual(reader.schema_version(f), 2)
            self.assertEqual(reader.forms_of(f), self.FORMS)
            self.assertEqual([v.decode() for v in group["candidate_forms"][()]],
                             ["c2", "raw_dense", "raw_sparse"])

            # the choice is the smallest estimate, and the estimate is close
            sizes = group["candidate_bytes"][()]
            self.assertEqual(sizes.shape, (3, 3))
            self.assertFalse(np.any(np.isnan(sizes[:, 1:])))
            # c2 is sized only where the counts are not well below the
            # triangle: there it cannot be the smallest
            if c2_sized is None:
                c2_sized = sizes[:, 1:].min(axis=1) >= twotime_module.TRIANGLE_SHARE * 2 * N * (N + 1)
                self.assertEqual(list(c2_sized), [False, True, False])
            np.testing.assert_array_equal(~np.isnan(sizes[:, 0]), c2_sized)
            for row, form in zip(sizes, self.FORMS):
                best = ["c2", "raw_dense", "raw_sparse"][int(np.nanargmin(row))]
                self.assertEqual(best, form)
            # zstd alone: a reader needs no other filter
            for name in ("bins/00001/dense", "bins/00003/data", "correlation_map/c2_00002",
                         "preview/c2_00001"):
                self.assertEqual(list(group[name]._filters),
                                 [ZSTD_ID] if name.endswith("dense") else ["shuffle", ZSTD_ID], name)
            written = {
                "00001": group["bins/00001/dense"].id.get_storage_size(),
                "00002": group["correlation_map/c2_00002"].id.get_storage_size(),
                "00003": sum(group[f"bins/00003/{k}"].id.get_storage_size()
                             for k in ("indptr", "indices", "data")),
            }
            for n, number in enumerate(written):
                self.assertLess(abs(np.nanmin(sizes[n]) - written[number]) / written[number], estimate)

            # what was measured of the bins
            nonzero = [(self.counts[:, dq] > 0).mean() for dq in self.qinfo["dq_slc"]]
            np.testing.assert_allclose(group["nonzero_fraction"][()], nonzero, rtol=0.1)
            np.testing.assert_allclose(group["mean_count"][()], self.RATES, rtol=0.1)
            np.testing.assert_array_equal(
                group["max_count"][()], [self.counts[:, dq].max() for dq in self.qinfo["dq_slc"]])

            # the counts, in the narrowest integers
            dense = group["bins/00001/dense"]
            self.assertEqual((dense.dtype, dense.shape), (np.uint8, (N, 40)))
            np.testing.assert_array_equal(dense[()], self.counts[:, :40])
            self.assertEqual(group["bins/00003/data"].dtype, np.uint8)
            self.assertEqual(group["bins/00003/indices"].dtype, np.uint16)  # 4000 pixels
            self.assertEqual(group["bins/00003/indptr"].shape, (N + 1,))
            self.assertNotIn("correlation_map/c2_00001", group)
            self.assertNotIn("bins/00002", group)
            for number, dq in zip(("00001", "00003"), (self.qinfo["dq_slc"][0], self.qinfo["dq_slc"][2])):
                np.testing.assert_array_equal(reader.counts_of(f, number), self.counts[:, dq])
                np.testing.assert_array_equal(reader.counts_of(f, number, slice(100, 357)),
                                              self.counts[100:357, dq])
                np.testing.assert_array_equal(reader.pixels_of(f, number),
                                              np.arange(dq.start, dq.stop))
                self.assertEqual(group[f"bins/{number}/smooth_group"].dtype, np.uint8)
            self.assertIsNone(reader.counts_of(f, "00002"))

            # c2 back from every form, and g2 as from the full map
            for (number, _), ref in zip(reader.bins_of(f), self.reference(smooth)):
                np.testing.assert_allclose(reader.c2_of(f, number), ref, rtol=1e-5, atol=1e-4)
                np.testing.assert_allclose(reader.c2_of(f, number, slice(5, 9)), ref[5:9], rtol=1e-5, atol=1e-4)
                n = int(number) - 1
                np.testing.assert_allclose(group["normalized_g2"][:, n],
                                           naive_diagonal_means(ref), rtol=1e-4)
                part = N // 5
                for k in range(5):
                    sl = slice(k * part, (k + 1) * part)
                    np.testing.assert_allclose(group["normalized_g2_segments"][:, k, n],
                                               naive_diagonal_means(ref[sl, sl]), rtol=1e-4)

            # a preview for the bins that have no c2, with the edges of its blocks
            edges = reader.frame_edges_of(f)
            np.testing.assert_array_equal(edges, tt.preview_edges)
            self.assertEqual((edges[0], edges[-1]), (0, N))
            self.assertLessEqual(len(edges) - 1, preview_size)
            self.assertEqual(reader.preview_of(f, "00002"), (None, None))
            for number, ref in zip(("00001", "00003"), (self.reference(smooth)[0], self.reference(smooth)[2])):
                preview, _ = reader.preview_of(f, number)
                self.assertEqual((preview.dtype, preview.shape), (np.float32, (len(edges) - 1,) * 2))
                np.testing.assert_allclose(preview, self.block_average(ref, edges), atol=2e-4)

    @staticmethod
    def block_average(c2, edges):
        """c2 averaged over the blocks of frames, the t1 = t2 elements left out"""
        M = len(edges) - 1
        out = np.zeros((M, M))
        c2 = c2.copy()
        self_term = np.diagonal(c2).copy()
        for a in range(M):
            for b in range(M):
                block = c2[edges[a]:edges[a + 1], edges[b]:edges[b + 1]]
                if a != b:
                    out[a, b] = block.mean()
                elif block.size > 1:
                    size = block.shape[0]
                    out[a, b] = (block.sum() - self_term[edges[a]:edges[a + 1]].sum()) / (size * size - size)
        for a in range(M):
            if edges[a + 1] - edges[a] == 1:
                out[a, a] = out[a, a - 1 if a > 0 else 1]
        return out

    def test_sparse_and_dense_store_every_bin_by_its_counts(self):
        # whatever the bin is like and however short the run: no c2 in the
        # file, and c2 back from the counts
        for storage, form in (("sparse", "raw_sparse"), ("dense", "raw_dense")):
            for device in DEVICES:
                with self.subTest(storage=storage, device=device):
                    tt, fname = self.correlate(storage=storage, preview_size=64, device=device)
                    self.assertLess(self.FRAME_NUM, tt.full_frames)
                    with h5py.File(fname, "r") as f:
                        group = f["/xpcs/twotime"]
                        self.assertEqual(reader.schema_version(f), 2)
                        self.assertEqual(reader.forms_of(f), [form] * 3)
                        self.assertNotIn("correlation_map", group)
                        # nothing was sized: there was no choice to make
                        self.assertNotIn("candidate_bytes", group)
                        self.assertNotIn("nonzero_fraction", group)
                        edges = reader.frame_edges_of(f)
                        self.assertEqual(len(edges) - 1, 60)
                        for (number, _), dq, ref in zip(reader.bins_of(f), self.qinfo["dq_slc"],
                                                        self.reference()):
                            names = sorted(group[f"bins/{number}"])
                            self.assertEqual(names, {
                                "raw_sparse": ["data", "indices", "indptr", "pixel", "smooth_group"],
                                "raw_dense": ["dense", "pixel", "smooth_group"]}[form])
                            np.testing.assert_array_equal(reader.counts_of(f, number), self.counts[:, dq])
                            np.testing.assert_allclose(reader.c2_of(f, number), ref, rtol=1e-5, atol=1e-4)
                            n = int(number) - 1
                            np.testing.assert_allclose(group["normalized_g2"][:, n],
                                                       naive_diagonal_means(ref), rtol=1e-4)
                            preview, _ = reader.preview_of(f, number)
                            np.testing.assert_allclose(preview, self.block_average(ref, edges), atol=2e-4)

    def test_counts_wider_than_a_byte(self):
        # uint16 counts: the dense array and the data of the CSR are shuffled
        counts = self.counts.copy()
        counts[3, 5] = 300
        for storage, name in (("dense", "dense"), ("sparse", "data")):
            with self.subTest(storage=storage):
                _, fname = self.correlate(counts=counts, dtype=torch.int16, storage=storage)
                with h5py.File(fname, "r") as f:
                    stored = f[f"/xpcs/twotime/bins/00001/{name}"]
                    self.assertEqual(stored.dtype, np.uint16)
                    self.assertEqual(list(stored._filters), ["shuffle", ZSTD_ID])
                    # the other bins keep their bytes
                    self.assertEqual(f[f"/xpcs/twotime/bins/00002/{name}"].dtype, np.uint8)
                    np.testing.assert_array_equal(reader.counts_of(f, "00001"), counts[:, :40])

    def test_counts_storage_refuses_averaged_frames(self):
        counts = self.counts.reshape(-1, 2, self.counts.shape[1]).mean(axis=1)
        for storage in ("sparse", "dense"):
            with self.subTest(storage=storage):
                with self.assertRaisesRegex(ValueError, "averaged frames .* are not counts"):
                    self.correlate(counts=counts, dtype=torch.float32, storage=storage)

    def test_bfloat16_triangle(self):
        # c2 rounded to bfloat16 in a float32 dataset: the two low bytes of
        # every value are zero, which is what makes it small
        _, exact_fname = self.correlate(name="exact.h5")
        _, auto_fname = self.correlate(storage="auto", name="auto.h5")
        for device in DEVICES:
            with self.subTest(device=device):
                _, fname = self.correlate(storage=BFLOAT16, device=device)
                with h5py.File(fname, "r") as f, h5py.File(exact_fname, "r") as exact, \
                        h5py.File(auto_fname, "r") as auto:
                    group = f["/xpcs/twotime"]
                    self.assertEqual(reader.schema_version(f), 2)
                    self.assertEqual(reader.forms_of(f), ["c2"] * 3)
                    self.assertEqual(sorted(group), ["correlation_map", "normalized_g2",
                                                     "normalized_g2_segments", "processed_bins",
                                                     "stored_form"])
                    for number, _ in reader.bins_of(f):
                        key = f"correlation_map/c2_{number}"
                        stored = group[key]
                        self.assertEqual(stored.dtype, np.float32)
                        self.assertEqual(stored.attrs["significant_bits"], 8)
                        self.assertEqual(list(stored._filters), ["shuffle", ZSTD_ID])
                        values = stored[()]
                        self.assertFalse(np.any(values.view(np.uint32) & 0xFFFF))
                        self.assertFalse(np.any(np.tril(values, -1)))
                        ref = exact[f"/xpcs/twotime/{key}"][()]
                        # a frame without a photon has zeros, which stay zeros
                        np.testing.assert_array_equal(values == 0, ref == 0)
                        upper = ref > 0
                        # half a unit in the eighth bit, and not more
                        error = np.abs(values[upper] - ref[upper]) / ref[upper]
                        self.assertLessEqual(error.max(), 2.0**-8)
                        self.assertGreater(error.max(), 2.0**-11)
                        if device == "cpu":
                            rounded = torch.from_numpy(ref).to(torch.bfloat16).to(torch.float32)
                            np.testing.assert_array_equal(values, rounded.numpy())
                        # about half of the exact triangle with the same filter
                        # for a bin as noisy as these, less for a smoother one
                        self.assertLess(stored.id.get_storage_size(),
                                        0.6 * auto[f"/xpcs/twotime/{key}"].id.get_storage_size())
                        # the reader mirrors it like any triangle
                        np.testing.assert_array_equal(reader.c2_of(f, number),
                                                      reader.mirrored(values))
                    # g2 is of c2 before it was rounded
                    for key in ("normalized_g2", "normalized_g2_segments"):
                        np.testing.assert_allclose(group[key][()], exact[f"/xpcs/twotime/{key}"][()],
                                                   rtol=1e-6)

    def test_smoothing_modes_and_chunks(self):
        # the pixels and the rows in pieces, as for a bin too large for one
        for smooth in ("dqmap", None):
            with self.subTest(smooth=smooth), \
                    patch.object(twotime_module, "CHUNK_BYTES", 4 * self.FRAME_NUM * 700), \
                    patch.object(twotime_module, "DIAGONAL_ROWS", 100), \
                    patch.object(twotime_module, "RAW_BLOCK_BYTES", 1024), \
                    patch.object(twotime_module, "RAW_SAMPLE_ELEMENTS", 20000):
                tt, fname = self.correlate(storage="auto", full_frames=64, preview_size=70,
                                           smooth=smooth)
                # the samples are too small here for a size to go by
                self.check_forms(tt, fname, smooth, preview_size=70, estimate=1.0)
                with h5py.File(fname, "r") as f:
                    groups = f["/xpcs/twotime/bins/00001/smooth_group"][()]
                    self.assertEqual(sorted(set(groups)), {"dqmap": [1], None: [0]}[smooth])

    def test_fewer_rows_of_c2_are_sized_for_a_long_run(self):
        # a row of c2 has frames elements: the sample is cut down like the
        # counts are, and the choice and its estimate stay
        with patch.object(twotime_module, "TRIANGLE_SAMPLE_ELEMENTS", 40 * self.FRAME_NUM), \
                patch.object(twotime_module, "stored_bytes", wraps=twotime_module.stored_bytes) as sized:
            tt, fname = self.correlate(storage="auto", full_frames=64, preview_size=64)
        rows = [call.args[0]["c2"][0].shape[0] for call in sized.call_args_list if "c2" in call.args[0]]
        # of the one bin whose counts are not well below the triangle
        self.assertEqual(rows, [40] * 3)
        self.check_forms(tt, fname, estimate=0.25)

    def test_c2_left_unsized_is_not_the_smallest(self):
        # with c2 sized for every bin the choice is the same, and c2 of the
        # bins it is left out for is far from the smallest
        with patch.object(twotime_module, "TRIANGLE_SHARE", 0):
            tt, fname = self.correlate(storage="auto", full_frames=64, preview_size=64)
        self.check_forms(tt, fname, c2_sized=[True, True, True])
        with h5py.File(fname, "r") as f:
            sizes = f["/xpcs/twotime/candidate_bytes"][()]
        for n in (0, 2):
            self.assertGreater(sizes[n, 0], 4 * sizes[n, 1:].min())

    def test_c2_of_averaged_frames_is_always_sized(self):
        # there are no counts to go by
        counts = self.counts.reshape(-1, 2, self.counts.shape[1]).mean(axis=1)
        with patch.object(twotime_module, "TRIANGLE_SHARE", 1e9):
            _, fname = self.correlate(counts=counts, dtype=torch.float32, storage="auto", full_frames=64)
        with h5py.File(fname, "r") as f:
            self.assertFalse(np.any(np.isnan(f["/xpcs/twotime/candidate_bytes"][:, 0])))

    def test_the_last_block_of_a_preview(self):
        # 25 frames in blocks of 4: the last block is one frame, without a
        # pair of its own
        counts = self.counts[:25]
        tt, fname = self.correlate(counts=counts, storage="auto", full_frames=8, preview_size=8)
        ref = self.reference(counts=counts)
        with h5py.File(fname, "r") as f:
            edges = reader.frame_edges_of(f)
            np.testing.assert_array_equal(edges, [0, 4, 8, 12, 16, 20, 24, 25])
            for number in ("00001", "00003"):
                if reader.form_of(f, number) == "c2":
                    continue
                preview, _ = reader.preview_of(f, number)
                expected = self.block_average(ref[int(number) - 1], edges)
                np.testing.assert_allclose(preview, expected, atol=2e-4)
                self.assertEqual(preview[-1, -1], preview[-1, -2])

    def test_wider_frames(self):
        # counts that come as int32 are kept in uint16 and stored as integers
        tt, fname = self.correlate(dtype=torch.int32, storage="auto", full_frames=64, preview_size=64)
        self.assertEqual(tt.cache.dtype, torch.uint16)
        self.check_forms(tt, fname)

    def test_counts_of_wider_frames_are_stored_as_they_are(self):
        # int32 frames with counts beyond what bfloat16 holds (256) and beyond
        # int16 (32767) that uint16 holds; then one beyond uint16, and a
        # negative one (a bad pixel), each of which widens the cache after the
        # first batches
        counts = self.counts.copy()
        counts[3, 5] = 301
        counts[10, 3000] = 12345
        counts[20, 3001] = 40000
        for high, cache, stored in (
            (None, torch.uint16, np.uint16),
            (70001, torch.int32, np.uint32),
            (-1, torch.int32, np.int16),
        ):
            if high is not None:
                counts[400, 7] = high
            for storage in ("dense", "sparse"):
                with self.subTest(high=high, storage=storage):
                    tt, fname = self.correlate(counts=counts, dtype=torch.int32, storage=storage)
                    self.assertEqual(tt.cache.dtype, cache)
                    with h5py.File(fname, "r") as f:
                        name = "dense" if storage == "dense" else "data"
                        self.assertEqual(f[f"/xpcs/twotime/bins/00001/{name}"].dtype, stored)
                        for (number, _), dq in zip(reader.bins_of(f), self.qinfo["dq_slc"]):
                            np.testing.assert_array_equal(reader.counts_of(f, number), counts[:, dq])

    def test_averaged_frames_are_not_counts(self):
        # frames that are not integers have no raw form
        counts = self.counts.reshape(-1, 2, self.counts.shape[1]).mean(axis=1)
        tt, fname = self.correlate(counts=counts, dtype=torch.float32, storage="auto", full_frames=64)
        self.assertFalse(tt.frames_integer)
        with h5py.File(fname, "r") as f:
            self.assertEqual(reader.forms_of(f), ["c2"] * 3)
            self.assertNotIn("bins", f["/xpcs/twotime"])
            sizes = f["/xpcs/twotime/candidate_bytes"][()]
            self.assertFalse(np.any(np.isnan(sizes[:, 0])))
            self.assertTrue(np.all(np.isnan(sizes[:, 1:])))

    def test_too_many_frames_for_c2(self):
        # beyond GRAM_FRAMES c2 is not a form to choose from
        with patch.object(twotime_module, "GRAM_FRAMES", 100):
            _, fname = self.correlate(storage="auto", full_frames=64, preview_size=64)
        with h5py.File(fname, "r") as f:
            self.assertEqual(reader.forms_of(f), ["raw_dense", "raw_dense", "raw_sparse"])
            self.assertTrue(np.all(np.isnan(f["/xpcs/twotime/candidate_bytes"][:, 0])))
            for (number, _), ref in zip(reader.bins_of(f), self.reference()):
                np.testing.assert_allclose(reader.c2_of(f, number), ref, rtol=1e-5, atol=1e-4)

    def test_a_reset_correlator(self):
        tt, _ = self.correlate(storage="auto", full_frames=64, preview_size=64)
        tt.reset()
        self.assertEqual((tt.stored_form, tt.candidate_bytes, tt.bin_features), ([], [], []))

    def test_unknown_storage(self):
        with self.assertRaisesRegex(ValueError, "storage must be"):
            TwotimeCorrelator(self.qinfo, 16, det_size=(1, sum(self.SIZES)), storage="best")


class TestWriteResults(TwotimeStorageCase):
    """the loop over the bins: one bin is computed, handed over, then the next"""

    def run_correlator(self, **kwargs):
        frames = torch.as_tensor(self.counts).to(torch.uint8)
        tt = TwotimeCorrelator(self.qinfo, self.FRAME_NUM, det_size=(1, self.counts.shape[1]),
                               **kwargs)
        tt.process(frames)
        tt.post_process(smooth_method="sqmap")
        return tt

    def test_a_bin_is_written_before_the_next_is_computed(self):
        for storage in ("upper-triangle", "sparse", "auto"):
            with self.subTest(storage=storage):
                tt = self.run_correlator(storage=storage, full_frames=64, preview_size=64)
                events = []
                compute = tt.bin_results

                def bin_results(n, *args, compute=compute):
                    events.append(("compute", n))
                    return compute(n, *args)

                def write(payload):
                    events.append(("write", "c2_g2" if "c2_g2" in payload else "bin"))

                with patch.object(tt, "bin_results", bin_results):
                    tt.write_results(write)
                self.assertEqual([e[0] for e in events],
                                 ["compute", "write"] * 3 + ["write"])
                self.assertEqual([e[1] for e in events if e[0] == "compute"], [0, 1, 2])
                # the summary is last
                self.assertEqual(events[-1], ("write", "c2_g2"))

    def test_get_results_is_the_same_in_a_list(self):
        tt = self.run_correlator()
        written = []
        tt.write_results(written.append)
        scattering, results = tt.get_results()
        self.assertIsNotNone(scattering)
        self.assertEqual(len(results), 4)
        for a, b in zip(written, results):
            self.assertEqual(sorted(a), sorted(b))
        np.testing.assert_array_equal(written[0]["correlation_map/c2_00001"],
                                      results[0]["correlation_map/c2_00001"])
        np.testing.assert_array_equal(written[-1]["c2_g2"], results[-1]["c2_g2"])
        # called twice, and nothing of the first call is left in the second
        self.assertEqual(results[-1]["c2_g2"].shape, (self.FRAME_NUM, 3))
        self.assertEqual(len(tt.stored_form), 3)

    def test_progress_bar_when_verbose(self):
        tt = self.run_correlator()
        for verbose, bars in ((True, 1), (False, 1)):
            with self.subTest(verbose=verbose), \
                    patch.object(twotime_module, "tqdm", wraps=twotime_module.tqdm) as bar:
                tt.write_results(lambda payload: None, verbose=verbose)
                self.assertEqual(bar.call_count, bars)
                self.assertEqual(bar.call_args.kwargs["disable"], not verbose)
                self.assertEqual(len(bar.call_args.args[0]), 3)

    def test_scattering_goes_first_when_there_is_a_qmap(self):
        tt = self.run_correlator()

        class Qmap:
            def normalize_scattering(self, scattering):
                return {"saxs_2d": scattering["saxs_2d"]}

        for skip, first in ((False, "saxs_2d"), (True, "correlation_map/c2_00001")):
            with self.subTest(skip_scattering=skip):
                written = []
                tt.write_results(written.append, Qmap(), skip_scattering=skip)
                self.assertEqual(sorted(written[0])[0], first)
                self.assertEqual(len(written), 5 - skip)

    def test_g2_of_a_bin_stored_by_its_counts(self):
        # g2 and the g2 of the segments come from the transforms, a few
        # pixels at a time here, for a number of frames that is not five
        # segments; the last lags are as good as the first
        counts = self.counts[:598]
        ref = [np.array(c2) for c2 in self.reference(counts=counts)]
        frames = torch.as_tensor(counts).to(torch.uint8)
        for device in DEVICES:
            with self.subTest(device=device), \
                    patch.object(twotime_module, "FFT_BYTES", 16 * 1200 * 64), \
                    patch.object(twotime_module, "add_diagonal_sums",
                                 side_effect=AssertionError("a product of frames")) as product:
                tt = TwotimeCorrelator(self.qinfo, 598, det_size=(1, counts.shape[1]),
                                       storage="sparse", device=device)
                tt.process(frames.to(device))
                tt.post_process(smooth_method="sqmap")
                written = []
                tt.write_results(written.append)
                product.assert_not_called()
                g2, segments = written[-1]["c2_g2"], written[-1]["c2_g2_segments"]
                self.assertEqual((g2.shape, segments.shape), ((598, 3), (119, 5, 3)))
                for n, c2 in enumerate(ref):
                    np.testing.assert_allclose(g2[:, n], naive_diagonal_means(c2), rtol=2e-6)
                    for k in range(5):
                        sl = slice(k * 119, (k + 1) * 119)
                        np.testing.assert_allclose(segments[:, k, n],
                                                   naive_diagonal_means(c2[sl, sl]), rtol=2e-6)

    def test_fewer_frames_than_segments(self):
        for frames in (1, 3):
            counts = self.counts[:frames] + 1
            tt = TwotimeCorrelator(self.qinfo, frames, det_size=(1, counts.shape[1]), storage="dense")
            tt.process(torch.as_tensor(counts).to(torch.uint8))
            tt.post_process(smooth_method="sqmap")
            written = []
            tt.write_results(written.append)
            self.assertEqual(written[-1]["c2_g2"].shape, (frames, 3))
            self.assertEqual(written[-1]["c2_g2_segments"].shape, (0, 5, 3))
            for n, c2 in enumerate(self.reference(counts=counts)):
                np.testing.assert_allclose(written[-1]["c2_g2"][:, n], naive_diagonal_means(c2), rtol=2e-6)

    def test_summary_needs_every_bin(self):
        tt = self.run_correlator()
        tt.bin_results(0)
        with self.assertRaisesRegex(RuntimeError, "1 of 3 bins are computed"):
            tt.summary()

    def test_a_failure_of_the_writer_stops_the_loop(self):
        tt = self.run_correlator()
        written = []

        def write(payload):
            written.append(payload)
            raise OSError("disk full")

        with self.assertRaisesRegex(OSError, "disk full"):
            tt.write_results(write)
        self.assertEqual(len(written), 1)
        self.assertEqual(len(tt.g2full), 1)


class TestFiltersUnderPluginPath(unittest.TestCase):
    def test_the_filters_write_where_hdf5_loads_the_plugins_itself(self):
        # the launchers set HDF5_PLUGIN_PATH to the plugins of hdf5plugin.
        # hdf5plugin then registers nothing on import, and HDF5 loads the
        # filters from the path (a bitshuffle loaded so cannot write)
        import hdf5plugin

        code = (
            "import numpy as np\n"
            "from boost_corr.correlator.storage import ZSTD, ZSTD_SHUFFLE, stored_bytes\n"
            "a = np.arange(300 * 50, dtype=np.uint16).reshape(300, 50) % 7\n"
            "print([stored_bytes({'d': (a, f)}) for f in (ZSTD, ZSTD_SHUFFLE)])\n"
        )
        env = dict(os.environ, HDF5_PLUGIN_PATH=hdf5plugin.PLUGIN_PATH)
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        sizes = eval(run.stdout.strip().splitlines()[-1])
        self.assertTrue(all(0 < size < 300 * 50 * 2 for size in sizes), sizes)


class TestReader(TwotimeStorageCase):
    def test_a_file_of_a_newer_version(self):
        _, fname = self.correlate(storage="auto", full_frames=64, preview_size=64)
        with h5py.File(fname, "a") as f:
            f["/xpcs/twotime"].attrs["schema_version"] = 3
        with h5py.File(fname, "r") as f:
            for call in (reader.schema_version, reader.forms_of, lambda f: reader.c2_of(f, "00001")):
                with self.assertRaisesRegex(ValueError, "schema version 3"):
                    call(f)

    def test_a_file_without_the_version(self):
        # the files before the version was written
        _, fname = self.correlate()
        with h5py.File(fname, "a") as f:
            del f["/xpcs/twotime"].attrs["schema_version"]
        with h5py.File(fname, "r") as f:
            self.assertEqual(reader.schema_version(f), 1)
            self.assertEqual(reader.forms_of(f), ["c2"] * 3)
            self.assertEqual(reader.c2_of(f, "00001").shape, (self.FRAME_NUM,) * 2)
            self.assertIsNone(reader.frame_edges_of(f))


if __name__ == "__main__":
    unittest.main()
