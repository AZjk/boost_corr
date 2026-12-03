import logging

import torch

from .base import FrameCorrelator

logger = logging.getLogger(__name__)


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
        dtype=torch.bfloat16,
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
        self.dtype = dtype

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

        # self.cache = torch.zeros(shape, device=device, dtype=dtype)
        self.cache = torch.zeros(shape, device=device, dtype=torch.bfloat16)
        self.cache_ptr = 0

        self.window = window

        self.g2full = []
        self.g2partial = []
        # smooth data
        self.sdata = None
        self.c2_idx = 1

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
        """the memory the frame cache takes for this dataset, in GB"""
        pixel_num = qpm.get_sort_plan(dq_selection)["frame_idx"].numel()
        # 2 bytes per pixel for bfloat16
        return dset.frame_num * pixel_num * 2 / 1024**3

    def describe(self):
        logger.info(
            f"twotime: {len(self.dq_slc)} dynamic q bins, method {self.method}"
        )
        dtype = str(self.cache.dtype).replace("torch.", "")
        logger.info(
            f"frame cache: {self.cache.shape[0]} frames x "
            f"{self.cache.shape[1]} pixels, {dtype}"
        )

    def reset(self):
        super().reset()
        self.cache.zero_()
        self.cache_ptr = 0
        if self.method == "window":
            self.c2.zero_()
            self.c2_ptr = 0
        self.g2full = []
        self.g2partial = []
        self.sdata = None
        self.c2_idx = 1

    def process(self, x):
        x = self.accept(x)
        if self.frame_idx is not None:
            # a batch at a time; the sorted copy of all the frames would
            # take as much memory as the cache
            x = x[:, self.frame_idx]
        if self.method == "normal":
            sz = x.shape[0]
            self.cache[self.cache_ptr : self.cache_ptr + sz] = x
            self.cache_ptr += sz
            # if self.cache_ptr == self.num_frames:
            #     self.calc_normal_twotime()
        elif self.method == "window":
            self.process_window(x)

    def compute_smooth_data(self, mode="sqmap"):
        if mode == "sqmap":
            slc = self.sq_slc
        elif mode == "dqmap":
            slc = self.dq_slc
        else:
            raise ValueError("smooth method not supported")

        cache = self.cache.T
        for n in range(len(slc)):
            avg = cache[slc[n]].mean(dim=0)
            # get rid of the zeros
            avg[avg <= 0] = 1
            cache[slc[n]] /= avg

        self.cache = cache.T
        return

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
        # self.cache = self.cache.float()
        # smooth data
        self.compute_smooth_data(smooth_method)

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
            time_series = self.cache[:, self.dq_slc[n]]
            if self.sdata is not None:
                time_series = time_series / self.sdata[self.dq_slc[n]]

            norm_factor = torch.sum(time_series, dim=1)
            norm_factor[norm_factor <= 0] = 1
            norm_factor = 1.0 / norm_factor

            matmul_prod = torch.matmul(time_series, time_series.T)
            c2 = matmul_prod * norm_factor * norm_factor.reshape(-1, 1) * time_series.shape[1]
            c2 = c2.float()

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
