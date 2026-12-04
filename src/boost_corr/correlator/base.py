"""What the correlators that take the frames in batches have in common."""

import logging

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

logger = logging.getLogger(__name__)

# the most segments saxs_2d_par is split into
MAX_SEGMENTS = 16


class ScatteringAccumulator:
    """
    The scattering of the frames, summed as they come in: the average frame
    (saxs_2d), the consecutive segments it is the sum of (saxs_2d_par), and
    the average of each frame (intensity_vs_time).
    """

    def __init__(self, frame_num, pixel_num, device="cpu"):
        self.frame_num = frame_num
        # a segment has 2 ** n frames; the frames that are left after the
        # last full segment only count in saxs_2d
        self.segment_len = 1
        while frame_num // self.segment_len > MAX_SEGMENTS:
            self.segment_len *= 2
        self.segment_num = frame_num // self.segment_len

        opts = {"dtype": torch.float32, "device": device}
        self.saxs_2d = torch.zeros(pixel_num, **opts)
        self.saxs_2d_par = torch.zeros((self.segment_num, pixel_num), **opts)
        self.intt = torch.zeros(frame_num, **opts)
        self.ptr = 0

    def reset(self):
        self.saxs_2d.zero_()
        self.saxs_2d_par.zero_()
        self.intt.zero_()
        self.ptr = 0

    def process(self, x):
        """x has the shape (frames, pixels), in any dtype"""
        beg, end = self.ptr, self.ptr + x.shape[0]
        # sum as float32, whatever the frames are stored as
        self.intt[beg:end] = x.sum(dim=1, dtype=torch.float32) / x.shape[1]

        pos = beg
        while pos < end:
            seg = pos // self.segment_len
            stop = min(end, (seg + 1) * self.segment_len)
            part = x[pos - beg : stop - beg].sum(dim=0, dtype=torch.float32)
            self.saxs_2d += part
            if seg < self.segment_num:
                self.saxs_2d_par[seg] += part
            pos = stop
        self.ptr = end

    def get_results(self):
        tline = torch.arange(self.frame_num, device=self.intt.device)
        return {
            "saxs_2d": self.saxs_2d / self.frame_num,
            # normalized by all the frames, so the segments add up to saxs_2d
            "saxs_2d_par": self.saxs_2d_par / self.frame_num,
            "intensity_vs_time": torch.vstack([tline, self.intt]),
        }


def process_frames(ds, consumers, device, verbose=True, use_loader=False, num_workers=16):
    """
    read the dataset once and hand each batch of frames to every consumer,
    in the acquisition order
    """
    if not use_loader:
        xrange = trange if verbose else range
        for n in xrange(len(ds)):
            x = ds[n]
            for consumer in consumers:
                consumer.process(x)
        return

    # only pin memory if using GPU for computing
    pin_memory = device != "cpu"
    dl = DataLoader(
        ds,
        batch_size=None,
        pin_memory=pin_memory,
        num_workers=num_workers,
        prefetch_factor=4,
    )
    logger.info(f"using {num_workers} workers to load data")

    container = tqdm(dl, total=len(ds), desc="progress") if verbose else dl
    for x in container:
        x = x.to(device, non_blocking=True)
        for consumer in consumers:
            consumer.process(x)


class FrameCorrelator:
    """
    A correlator that takes the frames in batches of the shape (frames,
    pixels). The pixels are the valid ones in the detector order if mask_crop
    is given, and the whole detector otherwise; the datasets crop the frames
    the same way.
    """

    def __init__(self, det_size, frame_num, device="cpu", mask_crop=None, scattering=True):
        self.det_size = det_size
        self.frame_num = frame_num
        self.device = device

        self.mask_crop = mask_crop
        if self.mask_crop is not None:
            self.pixel_num = mask_crop.shape[0]
        else:
            self.pixel_num = det_size[0] * det_size[1]

        # off when another correlator accumulates the same frames
        self.scattering = None
        if scattering:
            self.scattering = ScatteringAccumulator(frame_num, self.pixel_num, device)

    def reset(self):
        if self.scattering is not None:
            self.scattering.reset()

    def accept(self, x):
        """the first thing to do with a new batch; returns it on the device"""
        x = x.to(self.device)
        if self.scattering is not None:
            self.scattering.process(x)
        return x

    def process_dataset(self, ds, verbose=True, use_loader=False, num_workers=16):
        process_frames(ds, [self], self.device, verbose, use_loader, num_workers)

    def write_results(self, write, qpm, verbose=False, **opts):
        """
        Compute the results and hand each to ``write``, a dict of what goes
        to the file. A correlator whose results do not fit in memory together
        computes them one at a time here (TwotimeCorrelator).
        """
        for payload in self.get_normalized_payloads(qpm, **opts):
            write(payload)

    def get_scattering(self):
        if self.scattering is None:
            return None
        output_scattering = self.scattering.get_results()
        output_scattering["mask_crop"] = self.mask_crop
        return output_scattering
