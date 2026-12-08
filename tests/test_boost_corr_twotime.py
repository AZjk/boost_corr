#!/usr/bin/env python

"""Tests for twotime correlation."""


import unittest
from unittest.mock import patch
from boost_corr.correlator import TwotimeCorrelator
from boost_corr.correlator import twotime as twotime_module
import torch
import numpy as np


DEVICES = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])


def make_qinfo():
    qinfo = {}
    qinfo['dq_idx'] = np.arange(1, 5)    # 1, 2, 3, 4
    qinfo['dq_slc'] = [slice(x * 5 - 5, x * 5) for x in qinfo['dq_idx']]
    qinfo['sq_idx'] = np.arange(1, 21)   # 1, 2, ... ,20
    qinfo['sq_slc'] = [slice(x - 1, x) for x in qinfo['sq_idx']]
    return qinfo


def run_and_get_result(frame_num=512, device='cpu', smooth_method='sqmap'):
    det_size = (4, 5)
    qinfo = make_qinfo()

    num_elm = det_size[0] * det_size[1]
    tt = TwotimeCorrelator(qinfo=qinfo, det_size=det_size,
                           frame_num=frame_num, device=device)
    for _ in range(frame_num):
        x = torch.ones(det_size, device=device).reshape(-1, num_elm)
        tt.process(x)
    tt.post_process(smooth_method=smooth_method)
    # one dict per bin, then the summary
    result_saxs, result_twotime = tt.get_results()
    return result_saxs, result_twotime


class TestBoost_corr(unittest.TestCase):
    """Tests for `boost_corr` package."""

    def check_uniform_frames(self, device, smooth_method):
        frame_num = 1024
        saxs, twotime = run_and_get_result(frame_num=frame_num, device=device,
                                           smooth_method=smooth_method)

        saxs2d = saxs['saxs_2d']
        saxs2d_real = torch.ones_like(saxs2d)
        self.assertEqual(torch.allclose(saxs2d, saxs2d_real), True)

        # 16 segments of 64 frames, which add up to saxs_2d
        saxs2d_par = saxs['saxs_2d_par']
        self.assertEqual(tuple(saxs2d_par.shape), (16, 20))
        saxs2d_par_real = torch.full_like(saxs2d_par, 1 / 16)
        self.assertEqual(torch.allclose(saxs2d_par, saxs2d_par_real), True)

        intt = saxs['intensity_vs_time'][1]
        self.assertEqual(torch.allclose(intt, torch.ones_like(intt)), True)

        # one c2 map per dynamic q bin, then the g2 summary
        c2_keys = []
        for d in twotime[:-1]:
            for k, v in d.items():
                c2_keys.append(k)
                self.assertEqual(v.shape, (frame_num, frame_num))
                v_real = np.zeros_like(v)
                v_real[np.triu_indices(v_real.shape[0])] = 1
                self.assertEqual(np.allclose(v, v_real), True)
        self.assertEqual(
            c2_keys, [f'correlation_map/c2_{n:05d}' for n in range(1, 5)])

        summary = twotime[-1]
        self.assertEqual(np.all(summary['processed_bins'] == np.arange(1, 5)),
                         True)
        c2_g2 = summary['c2_g2']
        self.assertEqual(c2_g2.shape, (frame_num, 4))
        self.assertEqual(np.allclose(c2_g2, np.ones_like(c2_g2)), True)

    def test_000_cpu_sqmap(self):
        self.check_uniform_frames('cpu', 'sqmap')

    def test_001_cpu_dqmap(self):
        self.check_uniform_frames('cpu', 'dqmap')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is not available')
    def test_002_gpu(self):
        self.check_uniform_frames('cuda:0', 'sqmap')

    def test_003_describe(self):
        # run_jobs calls describe() on the correlator when verbose is set
        tt = TwotimeCorrelator(qinfo=make_qinfo(), det_size=(4, 5),
                               frame_num=16, device='cpu')
        with self.assertLogs('boost_corr.correlator.twotime', 'INFO') as cm:
            tt.describe()
        self.assertIn('twotime: 4 dynamic q bins', cm.output[0])

    def test_004_all_correlators_describe(self):
        from boost_corr.correlator import EventCorrelator, MultitauCorrelator
        for cls in (MultitauCorrelator, TwotimeCorrelator, EventCorrelator):
            self.assertTrue(callable(getattr(cls, 'describe', None)), cls)

    def test_005_frames_in_detector_order(self):
        # frame_idx sorts each batch into the layout of the q bins; the
        # result is the same as for frames that come in sorted
        frame_num, pixel_num = 64, 20
        rng = np.random.default_rng(0)
        frames = rng.poisson(3.0, (frame_num, pixel_num)).astype(np.float32)
        frames = torch.tensor(frames)
        # pixel n of the q-bin layout is at frame_idx[n] of a frame; the
        # last five pixels of a frame are in no q bin
        frame_idx = torch.tensor(rng.permutation(pixel_num + 5)[:pixel_num])
        det_frames = torch.zeros(frame_num, pixel_num + 5)
        det_frames[:, frame_idx] = frames

        def run(x, batch, **kwargs):
            tt = TwotimeCorrelator(qinfo=make_qinfo(), frame_num=frame_num,
                                   device='cpu', **kwargs)
            for n in range(0, frame_num, batch):
                tt.process(x[n:n + batch])
            tt.post_process(smooth_method='sqmap')
            saxs, gen = tt.get_results()
            return tt, saxs, list(gen)

        _, _, ref = run(frames, 8, det_size=(4, 5))
        tt, saxs, res = run(det_frames, 7, det_size=(5, 5), frame_idx=frame_idx)
        self.assertEqual(tuple(tt.cache.shape), (frame_num, pixel_num))
        for a, b in zip(ref, res):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        # the scattering is of the frames as they came in
        self.assertEqual(saxs['saxs_2d'].shape[0], pixel_num + 5)
        np.testing.assert_allclose(saxs['saxs_2d'].numpy(),
                                   det_frames.mean(dim=0).numpy(), rtol=1e-6)

    def test_006_frames_must_match_the_q_bins(self):
        with self.assertRaises(AssertionError):
            TwotimeCorrelator(qinfo=make_qinfo(), det_size=(5, 5), frame_num=16)
        with self.assertRaises(AssertionError):
            TwotimeCorrelator(qinfo=make_qinfo(), det_size=(5, 5), frame_num=16,
                              frame_idx=torch.arange(19))

    def test_007_no_scattering(self):
        tt = TwotimeCorrelator(qinfo=make_qinfo(), det_size=(4, 5),
                               frame_num=16, scattering=False)
        for _ in range(16):
            tt.process(torch.ones(1, 20))
        tt.post_process(smooth_method='sqmap')
        saxs, _ = tt.get_results()
        self.assertIsNone(saxs)


def reference_c2(frames, qinfo, n, smooth):
    """c2 of dq bin n in float64, with the per-bin loops"""
    x = np.array(frames, dtype=np.float64)
    if smooth is not None:
        for slc in qinfo['sq_slc' if smooth == 'sqmap' else 'dq_slc']:
            avg = x[:, slc].mean(axis=1, keepdims=True)
            avg[avg <= 0] = 1
            x[:, slc] /= avg
    x = x[:, qinfo['dq_slc'][n]]
    total = x.sum(axis=1)
    total[total <= 0] = 1
    return x @ x.T * x.shape[1] / np.outer(total, total)


class TestFrameCache(unittest.TestCase):
    """the frames are kept as they come in, and a bin is turned into
    float32 and smoothed when its c2 is computed"""

    FRAME_NUM = 48

    def setUp(self):
        rng = np.random.default_rng(1)
        # a few photons, with empty frames in a sq bin and a bright pixel
        self.counts = rng.poisson(0.4, (self.FRAME_NUM, 20))
        self.counts[5, 0:1] = 0
        self.counts[7, :] = 0
        self.counts[9, 3] = 200

    def run_twotime(self, frames, smooth='sqmap', batch=8, qinfo=None, **kwargs):
        qinfo = make_qinfo() if qinfo is None else qinfo
        kwargs.setdefault('det_size', (4, 5))
        tt = TwotimeCorrelator(qinfo=qinfo, frame_num=frames.shape[0], **kwargs)
        for n in range(0, frames.shape[0], batch):
            tt.process(frames[n:n + batch])
        if smooth is not None:
            tt.post_process(smooth_method=smooth)
        _, gen = tt.get_results()
        return tt, list(gen)

    def check(self, res, frames, smooth, qinfo=None, atol=2e-5):
        qinfo = make_qinfo() if qinfo is None else qinfo
        for n, item in enumerate(res[:-1]):
            (c2,) = item.values()
            ref = reference_c2(frames, qinfo, n, smooth)
            np.testing.assert_allclose(c2, np.triu(ref), atol=atol)

    def test_cache_dtype(self):
        # up to two bytes as they are; wider integers in uint16, as counts
        # are not negative, while they fit; wider floats in float32
        for frame_dtype, dtype in (
            (torch.uint8, torch.uint8),
            (torch.int16, torch.int16),
            (torch.bfloat16, torch.bfloat16),
            (torch.int32, torch.uint16),
            (torch.int64, torch.uint16),
            (torch.float32, torch.float32),
            (torch.float64, torch.float32),
        ):
            with self.subTest(frame_dtype=frame_dtype):
                frames = torch.tensor(self.counts).to(frame_dtype)
                tt, res = self.run_twotime(frames)
                self.assertEqual(tt.cache.dtype, dtype)
                # the counts are in the cache, also after c2 was computed
                np.testing.assert_array_equal(tt.cache.double().numpy(),
                                              self.counts)
                self.check(res, self.counts, 'sqmap')

    def test_given_dtype(self):
        frames = torch.tensor(self.counts, dtype=torch.int32)
        for dtype in (torch.int32, torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                tt = TwotimeCorrelator(qinfo=make_qinfo(), det_size=(4, 5),
                                       frame_num=self.FRAME_NUM, dtype=dtype)
                # allocated before the first frames
                self.assertEqual(tt.cache.dtype, dtype)
                tt, res = self.run_twotime(frames, dtype=dtype)
                self.assertEqual(tt.cache.dtype, dtype)
                # smoothing a float32 cache must not write to it
                np.testing.assert_array_equal(tt.cache.double().numpy(),
                                              self.counts)
                self.check(res, self.counts, 'sqmap')

    def test_smooth_methods(self):
        frames = torch.tensor(self.counts, dtype=torch.uint8)
        for smooth in ('sqmap', 'dqmap', None):
            for device in DEVICES:
                with self.subTest(smooth=smooth, device=device):
                    _, res = self.run_twotime(frames.to(device), smooth,
                                              device=device)
                    self.check(res, self.counts, smooth)
        with self.assertRaisesRegex(ValueError, 'smooth method'):
            self.run_twotime(frames, 'median')

    def test_chunks_of_a_bin(self):
        # a bin that does not fit in the scratch is taken a few pixels at a
        # time; the average of a frame is of the whole bin all the same
        frames = torch.tensor(self.counts, dtype=torch.uint8)
        for smooth in ('sqmap', 'dqmap', None):
            _, ref = self.run_twotime(frames, smooth)
            for columns in (1, 2, 3):
                with self.subTest(smooth=smooth, columns=columns):
                    chunk_bytes = 4 * self.FRAME_NUM * columns
                    with patch.object(twotime_module, 'CHUNK_BYTES', chunk_bytes):
                        _, res = self.run_twotime(frames, smooth)
                    self.check(res, self.counts, smooth)
                    for a, b in zip(ref, res):
                        for key in a:
                            if isinstance(a[key], dict):
                                self.assertEqual(a[key], b[key])
                            else:
                                np.testing.assert_allclose(a[key], b[key], atol=1e-5)

    def test_averaged_frames(self):
        # frames that are not integers are kept in float32, as they come;
        # they would lose some bits in bfloat16
        frames = self.counts.reshape(-1, 3, 20).mean(axis=1)
        frames = torch.tensor(frames, dtype=torch.float32)
        for smooth in ('sqmap', 'dqmap', None):
            with self.subTest(smooth=smooth):
                tt, res = self.run_twotime(frames, smooth)
                self.assertEqual(tt.cache.dtype, torch.float32)
                self.assertTrue(torch.equal(tt.cache, frames))
                self.check(res, frames.numpy(), smooth)
        _, res = self.run_twotime(frames, None, dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            self.check(res, frames.numpy(), None)

    def bright_counts(self):
        # hundreds to thousands of photons a pixel: beyond the 256 that
        # bfloat16 holds exactly, within int16
        rng = np.random.default_rng(3)
        rate = rng.uniform(300, 6000, (1, 20))
        return rng.poisson(rate, (self.FRAME_NUM, 20))

    def test_counts_above_256_are_kept_as_they_are(self):
        counts = self.bright_counts()
        self.assertGreater(counts.min(), 256)
        for frame_dtype in (torch.int16, torch.int32, torch.int64):
            for device in DEVICES:
                with self.subTest(frame_dtype=frame_dtype, device=device):
                    frames = torch.tensor(counts).to(frame_dtype)
                    # without smoothing c2 follows the counts themselves
                    tt, res = self.run_twotime(frames.to(device), None,
                                               device=device)
                    # int16 frames are in the two bytes as they are
                    self.assertEqual(
                        tt.cache.dtype,
                        torch.int16 if frame_dtype == torch.int16 else torch.uint16)
                    np.testing.assert_array_equal(tt.cache.cpu().numpy(), counts)
                    self.check(res, counts, None, atol=2e-6)
        # the same counts rounded to 8 bits are not within that
        frames = torch.tensor(counts, dtype=torch.int32)
        _, res = self.run_twotime(frames, None, dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            self.check(res, counts, None, atol=2e-6)

    def test_counts_up_to_65535_stay_in_two_bytes(self):
        # what int16 could not hold: the counts are not negative, and uint16
        # takes the same two bytes up to twice as much
        counts = self.bright_counts()
        counts[2, 11] = 40000
        counts[30, 3] = 65535
        for frame_dtype in (torch.int32, torch.int64):
            for device in DEVICES:
                with self.subTest(frame_dtype=frame_dtype, device=device):
                    frames = torch.tensor(counts).to(frame_dtype)
                    with self.assertLogs('boost_corr.correlator.twotime',
                                         'INFO') as cm:
                        tt, res = self.run_twotime(frames.to(device), None,
                                                   device=device)
                    self.assertEqual(tt.cache.dtype, torch.uint16)
                    self.assertEqual(
                        [line for line in cm.output if 'widened' in line], [])
                    np.testing.assert_array_equal(tt.cache.cpu().numpy(), counts)
                    self.check(res, counts, None, atol=2e-6)

    def test_cache_is_widened_for_a_count_that_does_not_fit(self):
        # a negative count (a bad pixel) or one beyond uint16 in the first
        # batch, in a later one: the frames before it are kept
        for frame, value in ((2, -1), (29, 70000), (47, -40000)):
            counts = self.bright_counts()
            counts[frame, 11] = value
            for frame_dtype in (torch.int32, torch.int64):
                for device in DEVICES:
                    with self.subTest(frame=frame, frame_dtype=frame_dtype,
                                      device=device):
                        frames = torch.tensor(counts).to(frame_dtype)
                        with self.assertLogs('boost_corr.correlator.twotime',
                                             'INFO') as cm:
                            tt, res = self.run_twotime(frames.to(device), None,
                                                       device=device)
                        self.assertEqual(tt.cache.dtype, frame_dtype)
                        np.testing.assert_array_equal(tt.cache.cpu().numpy(),
                                                      counts)
                        widened = [line for line in cm.output if 'widened' in line]
                        self.assertEqual(len(widened), 1)
                        self.assertIn(f'a count of {value} does not fit in uint16',
                                      widened[0])
                        # a count below zero is not a count: a bad pixel
                        self.assertEqual('bad pixel' in widened[0], value < 0)
                        if value > 0:
                            self.check(res, counts, None, atol=2e-6)

    def test_cache_is_widened_a_block_at_a_time(self):
        counts = self.bright_counts()
        counts[40, 0] = 70000
        frames = torch.tensor(counts, dtype=torch.int32)
        # three frames of uint16 at a time
        with patch.object(twotime_module, 'RAW_BLOCK_BYTES', 3 * 20 * 2):
            tt, _ = self.run_twotime(frames, None)
        self.assertEqual(tt.cache.dtype, torch.int32)
        np.testing.assert_array_equal(tt.cache.numpy(), counts)

    def test_a_given_dtype_is_not_widened(self):
        counts = self.bright_counts()
        frames = torch.tensor(counts, dtype=torch.int32)
        tt, _ = self.run_twotime(frames, None, dtype=torch.bfloat16)
        self.assertEqual(tt.cache.dtype, torch.bfloat16)

    def test_pixels_without_sq_bin(self):
        # the pixels of a dq bin that are in no sq bin are not smoothed
        qinfo = make_qinfo()
        qinfo['sq_idx'] = np.array([1, 2, 3])
        qinfo['sq_slc'] = [slice(0, 2), slice(3, 5), slice(12, 15)]
        frames = torch.tensor(self.counts, dtype=torch.uint8)
        tt, res = self.run_twotime(frames, qinfo=qinfo)
        self.assertEqual(tt.sq_in_dq, [[slice(0, 2), slice(3, 5)], [],
                                       [slice(12, 15)], []])
        self.check(res, self.counts, 'sqmap', qinfo=qinfo)

    def test_sq_bin_in_two_dq_bins(self):
        qinfo = make_qinfo()
        qinfo['sq_slc'][4] = slice(4, 6)  # dq 1 ends at 5
        with self.assertRaisesRegex(AssertionError, 'inside of one dq bin'):
            TwotimeCorrelator(qinfo=qinfo, det_size=(4, 5), frame_num=16)

    def test_next_dataset_with_another_dtype(self):
        # a correlator that is reset for the next file follows its frames
        tt = TwotimeCorrelator(qinfo=make_qinfo(), det_size=(4, 5),
                               frame_num=self.FRAME_NUM)
        self.assertIsNone(tt.cache)
        for frame_dtype, dtype in ((torch.uint8, torch.uint8),
                                   (torch.uint8, torch.uint8),
                                   (torch.int32, torch.uint16),
                                   (torch.int32, torch.uint16),
                                   (torch.float32, torch.float32)):
            before = tt.cache
            tt.reset()
            tt.process(torch.tensor(self.counts).to(frame_dtype))
            tt.post_process(smooth_method='sqmap')
            self.assertEqual(tt.cache.dtype, dtype)
            if before is not None and before.dtype == dtype:
                self.assertIs(tt.cache, before)
            _, gen = tt.get_results()
            self.check(list(gen), self.counts, 'sqmap')

    def test_a_widened_cache_stays_for_the_next_dataset(self):
        tt = TwotimeCorrelator(qinfo=make_qinfo(), det_size=(4, 5),
                               frame_num=self.FRAME_NUM)
        counts = self.bright_counts()
        counts[20, 4] = 70000
        tt.process(torch.tensor(counts, dtype=torch.int32))
        self.assertEqual(tt.cache.dtype, torch.int32)
        before = tt.cache
        # the next one has no such count
        tt.reset()
        tt.process(torch.tensor(self.counts, dtype=torch.int32))
        self.assertIs(tt.cache, before)
        np.testing.assert_array_equal(tt.cache.numpy(), self.counts)
        tt.post_process(smooth_method='sqmap')
        _, gen = tt.get_results()
        self.check(list(gen), self.counts, 'sqmap')
        # frames of another dtype get a cache of theirs
        tt.reset()
        tt.process(torch.tensor(self.counts, dtype=torch.uint8))
        self.assertEqual(tt.cache.dtype, torch.uint8)

    def test_cache_is_logged(self):
        tt = TwotimeCorrelator(qinfo=make_qinfo(), det_size=(4, 5),
                               frame_num=self.FRAME_NUM)
        with self.assertLogs('boost_corr.correlator.twotime', 'INFO') as cm:
            tt.describe()
            tt.process(torch.tensor(self.counts, dtype=torch.uint8))
            tt.describe()
        self.assertEqual(len(cm.output), 4)
        for line in (cm.output[1], cm.output[3]):
            self.assertIn('frame cache: 48 frames x 20 pixels, uint8', line)


if __name__ == '__main__':
    unittest.main()
