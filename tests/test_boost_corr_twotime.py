#!/usr/bin/env python

"""Tests for twotime correlation."""


import unittest
from boost_corr.correlator import TwotimeCorrelator
import torch
import numpy as np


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
    result_saxs, twotime_generator = tt.get_results()
    # the c2 maps are computed while the generator is consumed
    result_twotime = list(twotime_generator)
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


if __name__ == '__main__':
    unittest.main()
