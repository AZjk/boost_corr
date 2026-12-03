#!/usr/bin/env python

"""Tests for multitau correlation."""


import unittest
from boost_corr.correlator import MultitauCorrelator
from boost_corr.correlator.utils import gen_tau_bin
import torch
import numpy as np


DEVICES = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])


def run_and_get_result(det_size=(5, 7), frame_num=1024, device='cpu'):
    num_elm = det_size[0] * det_size[1]
    mc = MultitauCorrelator(det_size, frame_num, device=device,
                            max_count=4096)
    # use high max_count to make sure all levels are float32
    for _ in range(frame_num):
        x = torch.ones(det_size, device=device)
        mc.process(x.reshape(-1, num_elm))
    mc.post_process()
    return mc.get_results()


class TestBoost_corr(unittest.TestCase):
    """Tests for `boost_corr` package."""

    def check_uniform_frames(self, device):
        frame_num = 1024
        scattering, multitau = run_and_get_result(frame_num=frame_num,
                                                  device=device)
        intt = scattering['intensity_vs_time'][1]
        intt_real = torch.ones_like(intt)
        self.assertEqual(torch.allclose(intt, intt_real), True)

        saxs2d = scattering['saxs_2d']
        saxs2d_real = torch.ones_like(saxs2d)
        self.assertEqual(torch.allclose(saxs2d, saxs2d_real), True)

        tau = multitau['tau']
        tau_bin = gen_tau_bin(frame_num)
        self.assertEqual(np.all(tau == tau_bin[0]), True)

        # G2, IP and IF per tau and pixel; g2 = G2 / (IP * IF)
        G2 = multitau['G2']
        self.assertEqual(tuple(G2.shape), (tau_bin.shape[1], 3, 5 * 7))
        self.assertEqual(torch.allclose(G2, torch.ones_like(G2)), True)
        g2 = G2[:, 0] / (G2[:, 1] * G2[:, 2])
        self.assertEqual(torch.allclose(g2, torch.ones_like(g2)), True)

    def test_000_cpu(self):
        self.check_uniform_frames('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is not available')
    def test_001_gpu(self):
        self.check_uniform_frames('cuda:0')


class TestSums(unittest.TestCase):
    """the level buffers are bfloat16 where the counts fit; what is summed
    from them must not be rounded to bfloat16 as well"""

    FRAME_NUM = 2048
    PIXEL_NUM = 60

    def run_multitau(self, frames, device, **kwargs):
        mc = MultitauCorrelator((1, self.PIXEL_NUM), self.FRAME_NUM,
                                device=device, **kwargs)
        for n in range(0, self.FRAME_NUM, 8):
            mc.process(frames[n:n + 8].to(device))
        mc.post_process()
        return mc, mc.get_results()[1]['G2'].double().cpu().numpy()

    def compare(self, mean, device):
        """against the same algorithm with float64 buffers"""
        rng = np.random.default_rng(4)
        frames = rng.poisson(mean, (self.FRAME_NUM, self.PIXEL_NUM))
        frames = torch.tensor(frames, dtype=torch.uint8)
        _, ref = self.run_multitau(frames, device, max_count=2**30)
        mc, G2 = self.run_multitau(frames, device)
        dtypes = [x.dtype for x in mc.ct]
        self.assertIn(torch.bfloat16, dtypes)
        self.assertIn(torch.float32, dtypes)
        return mc, G2, ref, frames

    def test_sums_of_exact_counts_are_exact(self):
        # a pixel has about 500 photons in all: more than bfloat16 holds
        # exactly, while the counts and their products at every level do
        for device in DEVICES:
            with self.subTest(device=device):
                mc, G2, ref, frames = self.compare(0.25, device)
                self.assertGreater(frames.sum(dim=0).min().item(), 256)
                np.testing.assert_allclose(G2, ref, rtol=1e-6)

    def test_first_float32_level_gets_exact_pairs(self):
        # 16 frames of 10 photons are below 256 and two of those are above:
        # the sum of a pair goes to float32 without a stop at bfloat16
        for device in DEVICES:
            with self.subTest(device=device):
                mc, G2, ref, frames = self.compare(10.0, device)
                first = [x.dtype for x in mc.ct].index(torch.float32)
                self.assertEqual(mc.ct[first - 1].dtype, torch.bfloat16)
                sums = frames.reshape(-1, 2**(first - 1), self.PIXEL_NUM).sum(dim=1)
                self.assertLessEqual(sums.max().item(), 256)
                self.assertGreater(sums.reshape(-1, 2, self.PIXEL_NUM).sum(dim=1)
                                   .max().item(), 256)
                tids = [tid for level in mc.levels if level >= first
                        for _, tid, _ in mc.tau_in_level[level]]
                self.assertGreater(len(tids), 4)
                # G2 of the float32 levels; IP and IF also have the frames
                # that are left in the bfloat16 levels
                np.testing.assert_allclose(G2[tids, 0], ref[tids, 0], rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
