#!/usr/bin/env python
"""The scattering that multitau and twotime accumulate from the frames they
receive, and the loop that hands the frames of a dataset to them."""
import unittest

import numpy as np
import torch

from boost_corr.correlator import MultitauCorrelator, TwotimeCorrelator
from boost_corr.correlator.base import ScatteringAccumulator, process_frames

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
PIXEL_NUM = 35


def reference(frames):
    """saxs_2d, saxs_2d_par and the frame average, in float64"""
    frames = frames.astype(np.float64)
    frame_num = frames.shape[0]
    seg_len = 1
    while frame_num // seg_len > 16:
        seg_len *= 2
    seg_num = frame_num // seg_len
    par = frames[: seg_num * seg_len].reshape(seg_num, seg_len, -1).sum(axis=1)
    return frames.mean(axis=0), par / frame_num, frames.mean(axis=1)


def batches(frames, sizes):
    """split the frames into batches of the sizes, repeated"""
    pos, n = 0, 0
    while pos < len(frames):
        size = sizes[n % len(sizes)]
        yield frames[pos : pos + size]
        pos, n = pos + size, n + 1


class ListDataset:
    """the batches of a dataset, as the correlators index them"""

    def __init__(self, frames, batch_size):
        self.batches = list(batches(frames, [batch_size]))

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, idx):
        return self.batches[idx]


class TestScatteringAccumulator(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def check(self, res, frames, rtol=1e-6):
        saxs_2d, saxs_2d_par, intt = reference(frames)
        frame_num = frames.shape[0]
        self.assertEqual(res["saxs_2d"].dtype, torch.float32)
        np.testing.assert_allclose(res["saxs_2d"].cpu().numpy(), saxs_2d, rtol=rtol)
        self.assertEqual(tuple(res["saxs_2d_par"].shape), saxs_2d_par.shape)
        np.testing.assert_allclose(
            res["saxs_2d_par"].cpu().numpy(), saxs_2d_par, rtol=rtol
        )
        index, value = res["intensity_vs_time"].cpu().numpy()
        np.testing.assert_array_equal(index, np.arange(frame_num))
        np.testing.assert_allclose(value, intt, rtol=rtol)

    def test_frame_numbers_and_batch_sizes(self):
        # 1000 frames: 15 segments of 64, and 40 frames left for saxs_2d only
        for frame_num in (1, 5, 16, 17, 64, 100, 1000):
            frames = self.rng.poisson(2.0, (frame_num, PIXEL_NUM)).astype(np.uint8)
            for sizes in ([1], [8], [7, 1, 30], [frame_num]):
                for device in DEVICES:
                    with self.subTest(frame_num=frame_num, sizes=sizes, device=device):
                        acc = ScatteringAccumulator(frame_num, PIXEL_NUM, device)
                        for x in batches(torch.tensor(frames, device=device), sizes):
                            acc.process(x)
                        self.assertEqual(acc.ptr, frame_num)
                        self.check(acc.get_results(), frames)

    def test_segments(self):
        acc = ScatteringAccumulator(1000, PIXEL_NUM)
        self.assertEqual((acc.segment_len, acc.segment_num), (64, 15))
        acc = ScatteringAccumulator(1024, PIXEL_NUM)
        self.assertEqual((acc.segment_len, acc.segment_num), (64, 16))
        acc = ScatteringAccumulator(12, PIXEL_NUM)
        self.assertEqual((acc.segment_len, acc.segment_num), (1, 12))

    def test_segments_add_up_to_saxs_2d(self):
        frames = self.rng.poisson(2.0, (512, PIXEL_NUM)).astype(np.uint8)
        acc = ScatteringAccumulator(512, PIXEL_NUM)
        acc.process(torch.tensor(frames))
        res = acc.get_results()
        np.testing.assert_allclose(
            res["saxs_2d_par"].sum(dim=0).numpy(), res["saxs_2d"].numpy(), rtol=1e-6
        )

    def test_dtypes(self):
        # the sums are float32, whatever the dataset hands out; a bfloat16
        # sum would only keep 8 bits
        frames = self.rng.poisson(40.0, (200, PIXEL_NUM))
        for dtype in (torch.uint8, torch.int16, torch.int32, torch.float32,
                      torch.bfloat16):
            with self.subTest(dtype=dtype):
                acc = ScatteringAccumulator(200, PIXEL_NUM)
                for x in batches(torch.tensor(frames).to(dtype), [16]):
                    acc.process(x)
                self.check(acc.get_results(), frames)

    def test_averaged_frames(self):
        # avg_frame > 1 hands out float frames that are not integers
        frames = self.rng.poisson(2.0, (90, PIXEL_NUM)).reshape(30, 3, -1).mean(axis=1)
        acc = ScatteringAccumulator(30, PIXEL_NUM)
        for x in batches(torch.tensor(frames, dtype=torch.float32), [8]):
            acc.process(x)
        self.check(acc.get_results(), frames, rtol=1e-5)

    def test_reset(self):
        first = self.rng.poisson(2.0, (40, PIXEL_NUM)).astype(np.uint8)
        second = self.rng.poisson(5.0, (40, PIXEL_NUM)).astype(np.uint8)
        acc = ScatteringAccumulator(40, PIXEL_NUM)
        acc.process(torch.tensor(first))
        acc.reset()
        acc.process(torch.tensor(second))
        self.check(acc.get_results(), second)


class TestCorrelatorScattering(unittest.TestCase):
    """both correlators report the scattering of the frames they were given"""

    DET_SIZE = (5, 7)
    FRAME_NUM = 200

    def setUp(self):
        rng = np.random.default_rng(5)
        self.frames = rng.poisson(2.0, (self.FRAME_NUM, PIXEL_NUM)).astype(np.uint8)

    def qinfo(self):
        return {
            "dq_idx": np.array([1]),
            "dq_slc": [slice(0, PIXEL_NUM)],
            "sq_idx": np.array([1]),
            "sq_slc": [slice(0, PIXEL_NUM)],
        }

    def make(self, kind, device, **kwargs):
        if kind == "multitau":
            return MultitauCorrelator(self.DET_SIZE, self.FRAME_NUM, device=device,
                                      **kwargs)
        return TwotimeCorrelator(self.qinfo(), self.FRAME_NUM, self.DET_SIZE,
                                 device=device, **kwargs)

    def check(self, scattering, mask_crop=None):
        saxs_2d, saxs_2d_par, intt = reference(self.frames)
        np.testing.assert_allclose(scattering["saxs_2d"].cpu().numpy(), saxs_2d,
                                   rtol=1e-6)
        np.testing.assert_allclose(scattering["saxs_2d_par"].cpu().numpy(),
                                   saxs_2d_par, rtol=1e-6)
        np.testing.assert_allclose(
            scattering["intensity_vs_time"][1].cpu().numpy(), intt, rtol=1e-6)
        self.assertIs(scattering["mask_crop"], mask_crop)

    def test_same_scattering_from_both(self):
        for device in DEVICES:
            for kind in ("multitau", "twotime"):
                with self.subTest(device=device, kind=kind):
                    correlator = self.make(kind, device)
                    for x in batches(torch.tensor(self.frames, device=device), [8]):
                        correlator.process(x)
                    self.check(correlator.get_scattering())
                    # the same after a reset, as for the next file of a batch
                    correlator.reset()
                    for x in batches(torch.tensor(self.frames, device=device), [8]):
                        correlator.process(x)
                    self.check(correlator.get_scattering())

    def test_frames_on_another_device(self):
        # a dataset may hand out frames on the host for a correlator on GPU
        if not torch.cuda.is_available():
            self.skipTest("needs a CUDA device")
        for kind in ("multitau", "twotime"):
            with self.subTest(kind=kind):
                correlator = self.make(kind, "cuda:0")
                for x in batches(torch.tensor(self.frames), [8]):
                    correlator.process(x)
                self.check(correlator.get_scattering())

    def test_normalize_frame_leaves_the_scattering_alone(self):
        correlator = self.make("multitau", "cpu", normalize_frame=True)
        for x in batches(torch.tensor(self.frames), [8]):
            correlator.process(x)
        correlator.post_process()
        scattering, _ = correlator.get_results()
        self.check(scattering)

    def test_mask_crop_is_passed_on(self):
        mask_crop = torch.arange(PIXEL_NUM)
        det_size = (6, 7)  # the frames are cropped to 35 of the 42 pixels
        correlator = MultitauCorrelator(det_size, self.FRAME_NUM, mask_crop=mask_crop)
        self.assertEqual(correlator.pixel_num, PIXEL_NUM)
        for x in batches(torch.tensor(self.frames), [8]):
            correlator.process(x)
        self.check(correlator.get_scattering(), mask_crop)

    def test_one_pass_for_two_correlators(self):
        # what --type Both does: multitau has the scattering, twotime does
        # not repeat it, and both see every batch once and in order
        for device in DEVICES:
            with self.subTest(device=device):
                multitau = self.make("multitau", device)
                twotime = self.make("twotime", device, scattering=False)
                dset = ListDataset(torch.tensor(self.frames), 8)
                process_frames(dset, [multitau, twotime], device, verbose=False)
                self.check(multitau.get_scattering())
                self.assertIsNone(twotime.get_scattering())
                self.assertEqual(multitau.current_frame, self.FRAME_NUM)
                np.testing.assert_array_equal(
                    twotime.cache.float().cpu().numpy(), self.frames)

                # the same as each of them on its own
                alone = self.make("multitau", device)
                alone.process_dataset(dset, verbose=False)
                for correlator in (multitau, alone):
                    correlator.post_process()
                np.testing.assert_allclose(
                    multitau.get_results()[1]["G2"].cpu().numpy(),
                    alone.get_results()[1]["G2"].cpu().numpy(), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
