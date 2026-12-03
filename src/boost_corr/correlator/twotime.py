import logging

import numpy as np
import torch

from .base import FrameCorrelator

logger = logging.getLogger(__name__)

# the pixels of a bin are turned into float32 this many bytes at a time
CHUNK_BYTES = 2**30


def cache_dtype(frame_dtype):
    """
    The dtype the frames are kept in: their own if it takes up to two bytes,
    so that the photon counts stay as they are; bfloat16 for the wider ones,
    which is exact up to 256 and has 8 significant bits beyond.
    """
    if torch.empty(0, dtype=frame_dtype).element_size() <= 2:
        return frame_dtype
    return torch.bfloat16


def create_diagonal_index(N=512, device="cpu"):
    """
    create a matrix of indices for diagonal averaging
    :param N: size of the matrix
    :return: NxN matrix with indices for diagonal averaging
    Example:
    >>> create_diagonal_index(5)
    tensor([[0, 1, 2, 3, 4],
            [1, 0, 1, 2, 3],
            [2, 1, 0, 1, 2],
            [3, 2, 1, 0, 1],
            [4, 3, 2, 1, 0]])
    """
    indices = torch.arange(N, device=device)
    diag_mat = torch.abs(indices.unsqueeze(0) - indices.unsqueeze(1))
    return diag_mat


def compute_diagonal_average(index, weights):
    """
    compute the diagonal average of a matrix using precomputed indices and weights
    :param index:  matrix with indices for diagonal averaging
    :param weights: NxN matrix with weights for diagonal averaging
    """
    # index and weights must be both one d;
    tot = torch.bincount(index, weights=weights)
    pts = torch.bincount(index)
    return tot / pts


class TwotimeCorrelator(FrameCorrelator):
    """
    The frames are kept with the pixels grouped by q bin, so that the bins
    are the slices qinfo lists. frame_idx is the position of those pixels in
    the frames that come in; without it the frames must have that layout.

    The cache has the frames as they came in, in cache_dtype() of theirs
    unless dtype is given. A bin is turned into float32 and smoothed when its
    c2 is computed, a chunk of pixels at a time.
    """

    def __init__(
        self,
        qinfo,
        frame_num,
        det_size=(1024, 512),
        window=1024,
        mask_crop=None,
        device="cpu",
        method="normal",
        dtype=None,
        frame_idx=None,
        scattering=True,
    ) -> None:
        super().__init__(det_size, frame_num, device, mask_crop, scattering)

        self.dq_idx = qinfo["dq_idx"]
        self.dq_slc = qinfo["dq_slc"]
        self.sq_idx = qinfo["sq_idx"]
        self.sq_slc = qinfo["sq_slc"]
        # self.dq_sq_map = qinfo['dq_sq_map']

        self.method = method
        if dtype is None and method == "window":
            dtype = torch.bfloat16
        # None: by the dtype of the frames
        self.dtype = dtype
        self.sq_in_dq = self.group_sq_slices()

        valid_size = self.dq_slc[-1].stop
        if frame_idx is None:
            assert valid_size == self.pixel_num, (
                "the frames must have the pixels of the q bins, or pass frame_idx"
            )
        else:
            frame_idx = torch.as_tensor(frame_idx, device=device).long()
            assert valid_size == frame_idx.numel(), "frame_idx must match the q bins"
        self.frame_idx = frame_idx

        num_dq = len(self.dq_slc)
        if self.method == "normal":
            shape = (frame_num, valid_size)
        elif self.method == "window":
            shape = (window * 2, valid_size)
            self.c2 = torch.zeros((num_dq, frame_num - window + 1, window), device=device)
            self.c2_ptr = 0
            # self.cache_sum = torch.zeros((window * 2, num_q), device=device)

        self.cache_shape = shape
        self.cache = None
        self.cache_ptr = 0
        if self.dtype is not None:
            self.prepare_cache(self.dtype)

        self.window = window

        self.g2full = []
        self.g2partial = []
        # set by post_process; the frames are not smoothed without it
        self.smooth_method = None
        self.c2_idx = 1

    def group_sq_slices(self):
        """the sq slices inside of each dq slice, in the order of the pixels"""
        order = np.argsort([dq.start for dq in self.dq_slc])
        starts = np.array([self.dq_slc[n].start for n in order])
        groups = [[] for _ in self.dq_slc]
        for sq in sorted(self.sq_slc, key=lambda sq: sq.start):
            if sq.stop <= sq.start:
                continue
            pos = int(np.searchsorted(starts, sq.start, side="right")) - 1
            dq = self.dq_slc[order[pos]] if pos >= 0 else None
            if dq is not None and sq.stop <= dq.stop:
                groups[order[pos]].append(sq)
                continue
            # not in a dq bin at all, or in more than one
            after = pos + 1 < len(starts) and starts[pos + 1] < sq.stop
            inside = dq is not None and sq.start < dq.stop
            assert not (after or inside), "a sq bin must be inside of one dq bin"
        return groups

    def prepare_cache(self, frame_dtype):
        """allocate the cache for frames of this dtype, unless it is there"""
        dtype = self.dtype if self.dtype is not None else cache_dtype(frame_dtype)
        if self.cache is not None and self.cache.dtype == dtype:
            return
        self.cache = None  # the cache of another dataset goes first
        self.cache = torch.zeros(self.cache_shape, device=self.device, dtype=dtype)
        self.log_cache()

    def log_cache(self):
        dtype = str(self.cache.dtype).replace("torch.", "")
        logger.info(
            f"frame cache: {self.cache.shape[0]} frames x "
            f"{self.cache.shape[1]} pixels, {dtype}"
        )

    @classmethod
    def from_config(cls, qpm, dset, device, **kwargs):
        plan = qpm.get_sort_plan(kwargs.get("dq_selection"))
        return cls(
            qinfo=plan,
            frame_num=dset.frame_num,
            det_size=dset.det_size,
            method="normal",
            mask_crop=qpm.mask_crop,
            window=kwargs.get("window", 1024),
            device=device,
            frame_idx=plan["frame_idx"],
            scattering=kwargs.get("scattering", True),
        )

    @staticmethod
    def cache_size_gb(qpm, dset, dq_selection=None):
        """
        the memory the frame cache takes for this dataset, in GB; from the
        dtype the dataset says its frames have, before any is read
        """
        pixel_num = qpm.get_sort_plan(dq_selection)["frame_idx"].numel()
        # averaged frames are float32; see cache_dtype for the two bytes
        itemsize = 4 if dset.avg_frame > 1 else np.dtype(dset.dtype).itemsize
        return dset.frame_num * pixel_num * min(itemsize, 2) / 1024**3

    def describe(self):
        logger.info(
            f"twotime: {len(self.dq_slc)} dynamic q bins, method {self.method}"
        )
        # a new cache is logged when the first frames set its dtype
        if self.cache is not None:
            self.log_cache()

    def reset(self):
        super().reset()
        if self.cache is not None:
            self.cache.zero_()
        self.cache_ptr = 0
        if self.method == "window":
            self.c2.zero_()
            self.c2_ptr = 0
        self.g2full = []
        self.g2partial = []
        self.smooth_method = None
        self.c2_idx = 1

    def process(self, x):
        x = self.accept(x)
        if self.frame_idx is not None:
            # a batch at a time; the sorted copy of all the frames would
            # take as much memory as the cache
            x = x[:, self.frame_idx]
        if self.method == "normal":
            if self.cache_ptr == 0:
                self.prepare_cache(x.dtype)
            sz = x.shape[0]
            self.cache[self.cache_ptr : self.cache_ptr + sz] = x
            self.cache_ptr += sz
            # if self.cache_ptr == self.num_frames:
            #     self.calc_normal_twotime()
        elif self.method == "window":
            self.process_window(x)

    def smooth_blocks(self, n):
        """
        the slices that make up dq bin n, as (slice, smoothed): the pixels of
        a smoothed slice are divided by their average, frame by frame
        """
        dq = self.dq_slc[n]
        if self.smooth_method is None:
            return [(dq, False)]
        if self.smooth_method == "dqmap":
            return [(dq, True)]
        blocks, pos = [], dq.start
        for sq in self.sq_in_dq[n]:
            if sq.start > pos:
                blocks.append((slice(pos, sq.start), False))
            blocks.append((sq, True))
            pos = sq.stop
        if pos < dq.stop:
            blocks.append((slice(pos, dq.stop), False))
        return blocks

    def correlate_bin(self, n):
        """
        c2 of dq bin n, of the shape (frames, frames) in float32:
        c2(t1, t2) = <I(t1) I(t2)> / (<I(t1)> <I(t2)>) over the pixels of the
        bin, after the smoothing. The cache is not changed.
        """
        dq = self.dq_slc[n]
        frame_num = self.cache.shape[0]
        opts = {"dtype": torch.float32, "device": self.device}
        gram = torch.zeros((frame_num, frame_num), **opts)
        total = torch.zeros(frame_num, **opts)
        step = max(1, CHUNK_BYTES // (4 * frame_num))

        for block, smoothed in self.smooth_blocks(n):
            chunks = [
                slice(a, min(a + step, block.stop))
                for a in range(block.start, block.stop, step)
            ]
            avg = None
            if smoothed and len(chunks) > 1:
                # the average over all the chunks, before any is divided by it
                avg = torch.zeros((frame_num, 1), **opts)
                for chunk in chunks:
                    avg += self.cache[:, chunk].sum(
                        dim=1, keepdim=True, dtype=torch.float32
                    )
                avg /= block.stop - block.start

            for chunk in chunks:
                # a copy also if the cache is float32: it is divided in place
                x = self.cache[:, chunk].to(torch.float32, copy=True)
                if smoothed:
                    scale = x.mean(dim=1, keepdim=True) if avg is None else avg
                    # get rid of the zeros
                    scale[scale <= 0] = 1
                    x /= scale
                gram.addmm_(x, x.T)
                total += x.sum(dim=1)

        total[total <= 0] = 1
        norm = 1.0 / total
        gram *= norm[None, :]
        gram *= norm[:, None]
        gram *= dq.stop - dq.start
        return gram

    def process_window(self, x):
        if self.cache_ptr >= 2 * self.window:
            self.cache_ptr = self.window
            self.cache = torch.roll(self.cache, shifts=-self.window, dims=0)

        x0 = x[0]
        self.cache[self.cache_ptr] = x0
        self.cache_ptr += 1

        if self.cache_ptr >= self.window:
            sl = slice(self.cache_ptr - self.window, self.cache_ptr)
            wf = self.cache[sl]
            for idx, roi in enumerate(self.dq_slc):
                a = wf[:, roi]
                b = x0[roi]
                a_sum = torch.sum(a, dim=1)
                b_sum = torch.sum(b)
                corr = torch.matmul(a, b.T) * len(b) / b_sum / a_sum
                self.c2[idx, self.c2_ptr] = corr
            self.c2_ptr += 1

        if x.shape[0] <= 1:
            return
        else:
            self.process_window(x[1:])
            return

    def post_process(self, smooth_method=None, **kwargs):
        # the frames are smoothed when c2 is computed, see correlate_bin
        if smooth_method not in ("sqmap", "dqmap"):
            raise ValueError("smooth method not supported")
        self.smooth_method = smooth_method

    def get_results(self, **kwargs):
        return self.get_scattering(), self.get_twotime_generator(**kwargs)

    def get_normalized_payloads(self, qpm, skip_scattering=False, **kwargs):
        """Yield normalized payload dicts ready to write (lazy: c2 computed during iteration)."""
        raw_scattering, twotime_gen = self.get_results()
        if not skip_scattering and raw_scattering is not None:
            yield qpm.normalize_scattering(raw_scattering)
        yield from twotime_gen

    def get_twotime_generator(self, **kwargs):
        for c2 in self.calc_normal_twotime(**kwargs):
            yield {f"correlation_map/c2_{self.c2_idx:05d}": c2}
            self.c2_idx += 1

        self.g2full = torch.stack(self.g2full).swapaxes(0, 1)
        self.g2partial = torch.stack(self.g2partial).permute(2, 1, 0)
        results = {"c2_g2": self.g2full, "c2_g2_segments": self.g2partial, "processed_bins": self.dq_idx}

        for k, v in results.items():
            if isinstance(v, torch.Tensor):
                results[k] = v.cpu().numpy()
        yield results

    def calc_normal_twotime(self, num_partials=5):
        diag_mat = create_diagonal_index(self.frame_num, device=self.device)
        diag_mat_1d = diag_mat.reshape(-1)
        partial_len = self.frame_num // num_partials
        diag_mat_1d_par = diag_mat[0:partial_len, 0:partial_len].reshape(-1)

        # triu_idx = torch.tril_indices(self.num_frames, self.num_frames)
        for n, _ in enumerate(self.dq_idx):
            c2 = self.correlate_bin(n)

            g2full = compute_diagonal_average(diag_mat_1d, c2.reshape(-1))
            self.g2full.append(g2full.float())

            g2partial = []
            for idx in range(num_partials):
                sl = slice(idx * partial_len, (idx + 1) * partial_len)
                temp = compute_diagonal_average(diag_mat_1d_par, c2[sl, sl].reshape(-1))
                g2partial.append(temp)
            g2partial = torch.stack(g2partial)
            self.g2partial.append(g2partial.float())

            yield (torch.triu(c2)).cpu().numpy()


if __name__ == "__main__":
    pass
