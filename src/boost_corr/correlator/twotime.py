"""Two-time correlation of the dynamic q bins, and what of it goes to the file.

c2 of a bin of n pixels, I(t, p) being its intensities after the smoothing::

    c2(t1, t2) = n * sum_p I(t1, p) I(t2, p) / (sum_p I(t1, p) * sum_p I(t2, p))

g2 of the bin is the mean of every diagonal of c2, and is always stored, from
c2 as it was computed. ``storage`` says how c2 itself is:

* "upper-triangle" (schema version 1, lzf): the upper triangle of c2 of every
  bin, float32. Its size grows with frames squared.
* "upper-triangle-bfloat16": the same triangle with its values rounded to
  bfloat16, 8 significant bits, in a float32 dataset: a quarter of the bytes
  or less on real runs. The one form that is not exact; the dataset has the
  attribute ``significant_bits``.
* "sparse": the photon counts of every bin as CSR by frame.
* "dense": the photon counts of every bin, (frames, pixels).
* "auto": the triangle for a run of up to ``full_frames`` frames. A longer
  run stores every bin in the one of the three exact forms (triangle, sparse,
  dense) that takes the fewest bytes, found by compressing a few samples of
  each.

All but the first are schema version 2, zstd, and say in ``stored_form`` how
every bin is stored: "c2", "raw_sparse" or "raw_dense". The counts are in the
narrowest integers that hold them, and c2 is formed again from them as it was
here (``boost_corr.xpcs_aps_8idi.twotime_result``). A bin stored by its
counts also gets a preview, c2 averaged over blocks of frames, at most
``preview_size`` blocks a side, with the frame edges of the blocks.
"""

import logging
import math

import numpy as np
import torch
from tqdm import tqdm

from .. import __version__
from .base import FrameCorrelator
from .storage import (
    CHUNK_ROWS,
    ZSTD_SHUFFLE,
    RowBlocks,
    Stored,
    filter_of,
    integer_dtype,
    narrow_integers,
    stored_bytes,
)

logger = logging.getLogger(__name__)

# the pixels of a bin are turned into float32 this many bytes at a time
CHUNK_BYTES = 2**30
# a run of up to this many frames always stores c2 in full
FULL_FRAMES = 2048
# the most blocks of frames a side of a preview has
PREVIEW_SIZE = 1024
# c2 in full is formed on the device: beyond this many frames (4 GB) it is
# not a form to choose from
GRAM_FRAMES = 32768
# rows of c2 whose diagonals are summed at a time
DIAGONAL_ROWS = 1024
# the pixels of a bin are transformed along time this many bytes of spectrum
# (complex128) at a time, for g2 of a bin whose c2 is not formed
FFT_BYTES = 2**29
# a sum of a diagonal below this share of the sum of the main one is the
# rounding of the transform, and is zero
FFT_ZERO = 1e-12
# the samples a form is sized from: this many, of CHUNK_ROWS frames each
SAMPLES = 3
# the counts of a sample: fewer frames of a bin of many pixels, since
# compressing more of them only costs time
RAW_SAMPLE_ELEMENTS = 2**20
# the same for the rows of c2 of a sample, which have frames elements each
TRIANGLE_SAMPLE_ELEMENTS = 2**20
# c2 is sized only for a bin whose counts take more than this share of the
# float32 triangle as it is in memory: the filter leaves 0.55 to 0.8 of the
# triangle of a bin with speckle, and less only of a bin of so few photons
# that its counts take far less still
TRIANGLE_SHARE = 0.5
# the counts go to the host this many bytes of int32 at a time
RAW_BLOCK_BYTES = 2**28

FORM_C2, FORM_RAW_DENSE, FORM_RAW_SPARSE = "c2", "raw_dense", "raw_sparse"
UPPER_TRIANGLE, UPPER_TRIANGLE_BFLOAT16 = "upper-triangle", "upper-triangle-bfloat16"
SPARSE, DENSE, AUTO = "sparse", "dense", "auto"
# the schema version of the two-time results of every storage
SCHEMA_VERSION = {UPPER_TRIANGLE: 1, UPPER_TRIANGLE_BFLOAT16: 2, SPARSE: 2, DENSE: 2, AUTO: 2}
# the form every bin has with a storage that names one
FORCED_FORM = {SPARSE: FORM_RAW_SPARSE, DENSE: FORM_RAW_DENSE}
# the forms "auto" chooses from, all exact: the columns of candidate_bytes
CANDIDATES = (FORM_C2, FORM_RAW_DENSE, FORM_RAW_SPARSE)
# the significant bits of bfloat16
BFLOAT16_BITS = 8


def to_host(tensor, dtype):
    """
    A tensor of integers as a host array of dtype. It is narrowed on the
    device, so that the bytes of dtype cross over and not those of int32 or
    int64; an unsigned dtype torch does not have takes the signed one of its
    size, whose bits are the same.
    """
    dtype = np.dtype(dtype)
    wire = {1: torch.uint8 if dtype.kind == "u" else torch.int8, 2: torch.int16,
            4: torch.int32, 8: torch.int64}[dtype.itemsize]
    out = tensor.to(wire).cpu().numpy()
    return out if out.dtype == dtype else out.view(dtype)


def cache_dtype(frame_dtype):
    """
    The dtype the cache starts in for frames of frame_dtype, which holds
    them as they are:

    * up to two bytes (uint8, int16): their own;
    * wider integers (int32 of the Eiger and Lambda files): uint16. A count
      is not negative, so the two bytes that bfloat16 took hold the counts
      up to 65535. A count above that, or below zero (a bad pixel), widens
      the cache to the dtype of the frames, see TwotimeCorrelator.fit_cache.
      torch has few operations for uint16: the cache is only sliced,
      converted and summed, and counts_block hands out int32;
    * wider floats (float32 of averaged frames): float32, in which c2 is
      computed.
    """
    if torch.empty(0, dtype=frame_dtype).element_size() <= 2:
        return frame_dtype
    if frame_dtype.is_floating_point:
        return torch.float32
    return torch.uint16


def cache_itemsize(dtype):
    """the bytes a value takes in the cache cache_dtype() starts with, for
    frames of the numpy dtype"""
    dtype = np.dtype(dtype)
    return min(dtype.itemsize, 4 if dtype.kind == "f" else 2)


def add_diagonal_sums(total, upper):
    """
    Add the sums of the diagonals of a block of rows of a symmetric matrix
    to total: upper[b, c] is the element (r0 + b, r0 + c), the rows from the
    diagonal on, and it is on the diagonal c - b. No lag index of the size of
    the matrix is needed.
    """
    R, W = upper.shape
    # every row followed by R zeros, then read from one element further on
    # for every row: the elements of a diagonal line up in a column
    padded = upper.new_zeros((R, W + R))
    padded[:, :W] = upper
    shifted = padded.view(-1).as_strided((R, W), (W + R + 1, 1))
    total[:W] += shifted.sum(dim=0)


def diagonal_means(c2):
    """the mean of every diagonal of a symmetric (N, N) matrix, as float32"""
    N = c2.shape[0]
    total = torch.zeros(N, dtype=torch.float64, device=c2.device)
    for r0 in range(0, N, DIAGONAL_ROWS):
        add_diagonal_sums(total, c2[r0 : r0 + DIAGONAL_ROWS, r0:])
    return (total / (N - torch.arange(N, device=c2.device))).float()


def fft_size(n):
    """the first size from n on without a prime factor above 7, which is
    fast to transform"""
    n = max(1, int(n))
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def add_power(power, x, size):
    """
    Add the power spectrum of the series of x, (pixels, ..., frames) float64
    with the time last, summed over the pixels, to power, (..., size // 2 +
    1); the series are padded with zeros to size. See lag_sums.
    """
    spectrum = torch.fft.rfft(x, n=size, dim=-1)
    # |F|^2 without another array: the real and the imaginary parts, squared
    power += torch.view_as_real(spectrum).square_().sum(dim=(0, -1))


def lag_sums(power, size, count):
    """
    sum_t sum_p x(t, p) x(t + lag, p) for the lags 0 to count - 1, from the
    power spectrum add_power has summed: the autocorrelation of every pixel
    along time is the inverse transform of its power spectrum, and the sum
    over the pixels can be taken before the inverse. With size >= 2 * frames
    - 1 no lag wraps around. This is the sum of the diagonal ``lag`` of
    c2 = x x^T, at frames * log(frames) per pixel and not frames squared.

    All the lags come from one transform, so each has the rounding of the
    largest, lag 0: in float64 that is 1e-15 of it, while in float32 it
    would be several percent of the last lags, which are sums of a few
    terms. A sum that is zero comes out as that rounding, and is set to zero.
    """
    sums = torch.fft.irfft(power, n=size, dim=-1)[..., :count]
    if count > 0:
        sums[sums.abs() < FFT_ZERO * sums[..., :1].abs()] = 0
    return sums


def frame_blocks(frame_num, size):
    """
    the edges of the blocks of frames a preview averages over: at most size
    blocks of the same length, but for the last, which has what is left
    """
    step = max(1, math.ceil(frame_num / size))
    return np.array(list(range(0, frame_num, step)) + [frame_num], dtype=np.int64)


class TwotimeCorrelator(FrameCorrelator):
    """
    The frames are kept with the pixels grouped by q bin, so that the bins
    are the slices qinfo lists. frame_idx is the position of those pixels in
    the frames that come in; without it the frames must have that layout.

    The cache has the frames as they came in, value for value: in
    cache_dtype() of theirs, widened when a count does not fit, unless dtype
    is given. A bin is turned into float32 and smoothed when its c2 is
    computed, a chunk of pixels at a time.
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
        storage=UPPER_TRIANGLE,
        full_frames=FULL_FRAMES,
        preview_size=PREVIEW_SIZE,
    ) -> None:
        super().__init__(det_size, frame_num, device, mask_crop, scattering)
        if storage not in SCHEMA_VERSION:
            raise ValueError(f"storage must be one of {list(SCHEMA_VERSION)}, got {storage!r}")
        # what of c2 goes to the file, see the module
        self.storage = storage
        self.full_frames = int(full_frames)
        self.preview_edges = frame_blocks(frame_num, int(preview_size))

        self.dq_idx = qinfo["dq_idx"]
        self.dq_slc = qinfo["dq_slc"]
        self.sq_idx = qinfo["sq_idx"]
        self.sq_slc = qinfo["sq_slc"]
        # self.dq_sq_map = qinfo['dq_sq_map']

        self.method = method
        if dtype is None and method == "window":
            # the products of the window are taken in the cache
            dtype = torch.float32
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
        # counts can be stored as integers; averaged frames cannot
        self.frames_integer = True
        self.clear_results()

    def clear_results(self):
        # set by post_process; the frames are not smoothed without it
        self.smooth_method = None
        self.clear_bins()

    def clear_bins(self):
        """what bin_results keeps of every bin, for summary()"""
        self.g2full = []
        self.g2partial = []
        self.stored_form = []
        # with storage "auto"
        self.candidate_bytes = []
        self.bin_features = []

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
        if self.dtype is not None:
            wanted = (self.dtype,)
        else:
            # a cache that was widened for the previous dataset stays so:
            # the next one is likely to have such counts too
            wanted = (cache_dtype(frame_dtype), frame_dtype)
        if self.cache is not None and self.cache.dtype in wanted:
            return
        self.cache = None  # the cache of another dataset goes first
        self.cache = torch.zeros(self.cache_shape, device=self.device, dtype=wanted[0])
        self.log_cache()

    def fit_cache(self, x):
        """
        Widen the cache to the dtype of the frames x if it cannot hold them
        as they are: integers wider than the cache with a value out of its
        range. The frames in the cache go to the host and come back a block
        at a time, so that the device does not have both caches at once.
        A dtype that was given is left alone.
        """
        cache = self.cache
        if self.dtype is not None or cache.dtype.is_floating_point or x.dtype.is_floating_point:
            return
        if x.element_size() <= cache.element_size() or x.numel() == 0:
            return
        low, high = torch.aminmax(x)
        limits = torch.iinfo(cache.dtype)
        if limits.min <= int(low) and int(high) <= limits.max:
            return

        narrow = str(cache.dtype).replace("torch.", "")
        value = int(high) if int(high) > limits.max else int(low)
        # the counts of a detector are not negative
        hint = ", a bad pixel" if value < 0 else ""
        logger.info(f"frame cache: widened, a count of {value} does not fit in {narrow}{hint}")
        # a copy on the host, or the cache itself if it is there
        filled = cache[: self.cache_ptr].cpu()
        del cache
        self.cache = None
        self.cache = torch.zeros(self.cache_shape, device=self.device, dtype=x.dtype)
        rows = max(1, RAW_BLOCK_BYTES // max(1, filled.element_size() * filled.shape[1]))
        for a in range(0, self.cache_ptr, rows):
            b = min(a + rows, self.cache_ptr)
            self.cache[a:b] = filled[a:b].to(self.device)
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
            storage=kwargs.get("c2_storage", UPPER_TRIANGLE),
            full_frames=kwargs.get("c2_full_frames", FULL_FRAMES),
        )

    @staticmethod
    def cache_size_gb(qpm, dset, dq_selection=None):
        """
        The memory the frame cache takes for this dataset, in GB; from the
        dtype the dataset says its frames have, before any is read. A cache
        of int32 frames that is widened for a count above 65535 or below zero
        takes twice this.
        """
        pixel_num = qpm.get_sort_plan(dq_selection)["frame_idx"].numel()
        # averaged frames are float32
        dtype = np.float32 if dset.avg_frame > 1 else dset.dtype
        return dset.frame_num * pixel_num * cache_itemsize(dtype) / 1024**3

    def describe(self):
        logger.info(
            f"twotime: {len(self.dq_slc)} dynamic q bins, method {self.method}, "
            f"storage {self.storage}"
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
        self.clear_results()

    def process(self, x):
        x = self.accept(x)
        if self.frame_idx is not None:
            # a batch at a time; the sorted copy of all the frames would
            # take as much memory as the cache
            x = x[:, self.frame_idx]
        if self.method == "normal":
            if self.cache_ptr == 0:
                self.prepare_cache(x.dtype)
                self.frames_integer = not x.dtype.is_floating_point
                if self.storage in FORCED_FORM and not self.frames_integer:
                    raise ValueError(
                        f"storage {self.storage!r} stores the photon counts, and averaged "
                        f"frames ({x.dtype}) are not counts: use {UPPER_TRIANGLE!r}, "
                        f"{UPPER_TRIANGLE_BFLOAT16!r} or {AUTO!r}"
                    )
            self.fit_cache(x)
            sz = x.shape[0]
            self.cache[self.cache_ptr : self.cache_ptr + sz] = x
            self.cache_ptr += sz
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

    def bin_chunks(self, n):
        """
        The pixels of dq bin n as float32 pieces of the shape (frames,
        pixels), smoothed: every piece is at most CHUNK_BYTES, and new, so the
        cache is not changed by what is done to it.
        """
        frame_num = self.cache.shape[0]
        opts = {"dtype": torch.float32, "device": self.device}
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
                yield x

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
        for x in self.bin_chunks(n):
            gram.addmm_(x, x.T)
            total += x.sum(dim=1)

        total[total <= 0] = 1
        norm = 1.0 / total
        gram *= norm[None, :]
        gram *= norm[:, None]
        gram *= dq.stop - dq.start
        return gram

    def bin_scale(self, n):
        """
        What every frame of the chunks of dq bin n is multiplied by so that
        c2 = X X^T: sqrt(pixels) over the sum of the frame.
        """
        total = torch.zeros(self.cache.shape[0], dtype=torch.float32, device=self.device)
        for x in self.bin_chunks(n):
            total += x.sum(dim=1)
        total[total <= 0] = 1
        dq = self.dq_slc[n]
        return math.sqrt(dq.stop - dq.start) / total

    def correlate_bin_streamed(self, n, scale, num_partials=5):
        """
        g2 of dq bin n, g2 of the segments and the preview, without c2. The
        sums of the diagonals of c2 are the autocorrelations of the pixels
        along time, summed over the pixels (lag_sums): a transform of every
        pixel, not a product of every pair of frames. The block averages of
        c2 are the product of the block averages of the frames.
        """
        N = self.frame_num
        dev = self.device
        partial_len = N // num_partials
        size = fft_size(2 * N - 1)
        part_size = fft_size(2 * partial_len - 1)
        power = torch.zeros(size // 2 + 1, dtype=torch.float64, device=dev)
        part_power = torch.zeros((num_partials, part_size // 2 + 1), dtype=torch.float64, device=dev)
        # the pixels transformed at a time
        columns = max(1, FFT_BYTES // (16 * (size // 2 + 1)))

        lengths = torch.as_tensor(np.diff(self.preview_edges), device=dev)
        M = lengths.numel()
        block_of_frame = torch.repeat_interleave(torch.arange(M, device=dev), lengths)
        preview = torch.zeros((M, M), dtype=torch.float32, device=dev)
        self_term = torch.zeros(N, dtype=torch.float64, device=dev)

        for x in self.bin_chunks(n):
            x *= scale[:, None]
            for c0 in range(0, x.shape[1], columns):
                # a series per row: the transform runs along the memory
                piece = x[:, c0 : c0 + columns].T.double().contiguous()
                add_power(power, piece, size)
                if partial_len:
                    # the segments of every pixel, transformed together
                    segments = piece[:, : num_partials * partial_len]
                    add_power(part_power, segments.reshape(-1, num_partials, partial_len), part_size)
                del piece
            means = torch.zeros((M, x.shape[1]), dtype=torch.float32, device=dev)
            means.index_add_(0, block_of_frame, x)
            means /= lengths[:, None]
            preview.addmm_(means, means.T)
            # c2(t, t) of every frame; x is not used after this
            self_term += x.square_().sum(dim=1)

        total = lag_sums(power, size, N)
        partial = lag_sums(part_power, part_size, partial_len)
        g2 = (total / (N - torch.arange(N, device=dev))).float()
        g2partial = (partial / (partial_len - torch.arange(partial_len, device=dev))).float()

        # a block on the diagonal without its t1 = t2 elements, which have
        # the shot noise on top of the correlation
        frames = lengths.double()
        block_self = torch.zeros(M, dtype=torch.float64, device=dev)
        block_self.index_add_(0, block_of_frame, self_term)
        pairs = frames * frames - frames
        diagonal = (preview.diagonal().double() * frames * frames - block_self) / pairs.clamp(min=1)
        preview.diagonal().copy_(diagonal)
        # a block of one frame has no pair: the value next to it
        for m in torch.nonzero(pairs == 0).reshape(-1).tolist():
            if M > 1:
                preview[m, m] = preview[m, m - 1 if m > 0 else 1]
        return g2, g2partial, preview

    # ------------------------------------------------------- the stored forms
    def sample_frames(self):
        """the frames a form is sized from: SAMPLES slices of CHUNK_ROWS,
        spread over the run"""
        N = self.frame_num
        rows = min(CHUNK_ROWS, N)
        starts = sorted({int(v) for v in np.linspace(0, N - rows, SAMPLES)})
        return [slice(a, a + rows) for a in starts]

    def counts_block(self, frames, n):
        """the counts of dq bin n in the frames, a slice, as integers on the
        device"""
        block = self.cache[frames, self.dq_slc[n]]
        # a float cache is one whose dtype was given; torch has no nonzero,
        # min or max for uint16, and a tensor cannot index it on the device
        if block.dtype.is_floating_point or block.dtype == torch.uint16:
            block = block.to(torch.int32)
        return block

    def triangle_bytes(self, n, scale, samples):
        """the bytes the upper triangle of c2 of dq bin n takes in the file,
        from the rows of the samples"""
        N = self.frame_num
        dev = self.device
        # fewer rows of a long run: a row has N elements. Spread from the
        # first row to the last, so that half of the sample is above the
        # diagonal, as half of c2 is
        count = max(1, min(CHUNK_ROWS, N, TRIANGLE_SAMPLE_ELEMENTS // N))
        starts = sorted({int(v) for v in np.linspace(0, N - count, len(samples))})
        samples = [slice(a, a + count) for a in starts]
        rows = [torch.zeros((sl.stop - sl.start, N), dtype=torch.float32, device=dev) for sl in samples]
        for x in self.bin_chunks(n):
            x *= scale[:, None]
            for block, sl in zip(rows, samples):
                block.addmm_(x[sl], x.T)
        columns = torch.arange(N, device=dev)
        size = 0
        for block, sl in zip(rows, samples):
            # the file has zeros below the diagonal
            block[columns[None, :] < torch.arange(sl.start, sl.stop, device=dev)[:, None]] = 0
            size += stored_bytes({"c2": (block.cpu().numpy(), ZSTD_SHUFFLE)})
        return size * N / sum(sl.stop - sl.start for sl in samples)

    def raw_bytes(self, n, samples, dtype):
        """the bytes the counts of dq bin n take in the file as a dense array
        and as CSR, from the frames of the samples; and the share of nonzero
        entries and the mean count of the samples"""
        npix = self.dq_slc[n].stop - self.dq_slc[n].start
        size = dict.fromkeys(CANDIDATES[1:], 0)
        nonzero = photons = sampled = 0
        rows = max(1, min(CHUNK_ROWS, RAW_SAMPLE_ELEMENTS // npix))
        for sl in samples:
            block = self.counts_block(slice(sl.start, min(sl.start + rows, sl.stop)), n)
            where = torch.nonzero(block)
            frame, column = where[:, 0].cpu().numpy(), where[:, 1].cpu().numpy()
            dense = to_host(block, dtype)
            size[FORM_RAW_DENSE] += stored_bytes({"dense": (dense, filter_of(dtype))})
            indptr = np.cumsum(np.bincount(frame, minlength=dense.shape[0]))
            size[FORM_RAW_SPARSE] += stored_bytes({
                "indptr": (narrow_integers(indptr), ZSTD_SHUFFLE),
                "indices": (column.astype(integer_dtype(npix)), ZSTD_SHUFFLE),
                "data": (dense[frame, column], ZSTD_SHUFFLE),
            })
            nonzero += frame.size
            photons += float(dense.sum(dtype=np.float64))
            sampled += dense.shape[0]
        scale = self.frame_num / sampled
        return {k: v * scale for k, v in size.items()}, nonzero / (sampled * npix), photons / (sampled * npix)

    def counts_dtype(self, n):
        """the narrowest integers that hold the counts of dq bin n, and the
        largest count"""
        npix = self.dq_slc[n].stop - self.dq_slc[n].start
        # a block of frames at a time, as int32 when the cache is uint16
        step = max(1, RAW_BLOCK_BYTES // (4 * npix))
        low = high = None
        for a in range(0, self.cache.shape[0], step):
            lo, hi = torch.aminmax(self.counts_block(slice(a, a + step), n))
            lo, hi = int(lo), int(hi)
            low = lo if low is None else min(low, lo)
            high = hi if high is None else max(high, hi)
        return integer_dtype(high, low), high

    def choose_form(self, n, scale):
        """
        The form dq bin n takes the fewest bytes in, of those that hold it
        exactly: (form, dtype of the counts). The sizes of the candidates and
        what was measured of the bin are kept for the file; the size of c2 is
        NaN where it was not measured.
        """
        N = self.frame_num
        samples = self.sample_frames()
        sizes = dict.fromkeys(CANDIDATES, np.nan)
        features = [np.nan, np.nan, np.nan]
        dtype = None
        counts = np.inf
        if self.frames_integer:
            dtype, high = self.counts_dtype(n)
            raw, nonzero, mean = self.raw_bytes(n, samples, dtype)
            sizes.update(raw)
            features = [nonzero, mean, high]
            counts = min(raw.values())
        # the rows of c2 take the most time to size: they are left out for a
        # bin whose counts are well below what the triangle can come to
        triangle = 2 * N * (N + 1)
        if N <= GRAM_FRAMES and counts >= TRIANGLE_SHARE * triangle:
            sizes[FORM_C2] = self.triangle_bytes(n, scale, samples)
        if all(np.isnan(v) for v in sizes.values()):
            # averaged frames of a run too long for the device: there is no
            # other form than c2
            logger.warning(f"c2 of {N} frames is formed on the device: the frames are not counts")
            sizes[FORM_C2] = np.inf
        best = min((k for k in CANDIDATES if not np.isnan(sizes[k])), key=sizes.get)
        self.candidate_bytes.append([sizes[k] for k in CANDIDATES])
        self.bin_features.append(features)
        return best, dtype

    def smooth_groups(self, n):
        """for every pixel of dq bin n, the pixels it is smoothed with: 0 for
        none, else the number of its group, from 1"""
        dq = self.dq_slc[n]
        groups = np.zeros(dq.stop - dq.start, dtype=np.int64)
        number = 0
        for block, smoothed in self.smooth_blocks(n):
            if smoothed:
                number += 1
                groups[block.start - dq.start : block.stop - dq.start] = number
        return groups

    def detector_pixels(self, n):
        """the detector pixel (row-major index) of every pixel of dq bin n"""
        dq = self.dq_slc[n]
        pixels = torch.arange(dq.start, dq.stop, device=self.device)
        if self.frame_idx is not None:
            pixels = self.frame_idx[pixels]
        if self.mask_crop is not None:
            pixels = torch.as_tensor(self.mask_crop, device=self.device)[pixels]
        return pixels.cpu().numpy()

    def raw_payload(self, n, number, form, dtype):
        """the counts of dq bin n as they go to the file under bins/<number>/:
        a dense array a block of frames at a time, or CSR by frame; with the
        smoothing group and the detector pixel of every column"""
        N = self.frame_num
        npix = self.dq_slc[n].stop - self.dq_slc[n].start
        prefix = f"bins/{number}/"
        # whole chunks of the file at a time
        step = max(1, RAW_BLOCK_BYTES // (4 * npix * CHUNK_ROWS)) * CHUNK_ROWS
        blocks = [slice(a, min(a + step, N)) for a in range(0, N, step)]
        parts = {}
        if form == FORM_RAW_DENSE:
            dense = (to_host(self.counts_block(sl, n), dtype) for sl in blocks)
            parts[prefix + "dense"] = RowBlocks((N, npix), dtype, dense, filter_of(dtype))
        else:
            indptr = np.zeros(N + 1, dtype=np.int64)
            indices, data = [], []
            for sl in blocks:
                block = self.counts_block(sl, n)
                # in the order of the frames, then of the pixels
                where = torch.nonzero(block)
                per_frame = torch.bincount(where[:, 0], minlength=block.shape[0])
                indptr[sl.start + 1 : sl.stop + 1] = per_frame.cpu().numpy()
                indices.append(to_host(where[:, 1], integer_dtype(npix)))
                data.append(to_host(block[where[:, 0], where[:, 1]], dtype))
            parts[prefix + "indptr"] = Stored(narrow_integers(np.cumsum(indptr)), ZSTD_SHUFFLE)
            parts[prefix + "indices"] = Stored(np.concatenate(indices), ZSTD_SHUFFLE)
            parts[prefix + "data"] = Stored(np.concatenate(data), ZSTD_SHUFFLE)
        parts[prefix + "smooth_group"] = Stored(narrow_integers(self.smooth_groups(n)), ZSTD_SHUFFLE)
        parts[prefix + "pixel"] = Stored(narrow_integers(self.detector_pixels(n)), ZSTD_SHUFFLE)
        return parts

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
        """
        The scattering, and what write_results hands out, in a list: every
        bin at once, which a long run has no memory for. Pass write_results a
        function that stores a bin instead.
        """
        results = []
        self.write_results(results.append, **kwargs)
        return self.get_scattering(), results

    def write_results(self, write, qpm=None, skip_scattering=False, verbose=False, num_partials=5):
        """
        Compute the results and hand each to ``write`` as soon as it is
        there, a dict of what goes to the file: the scattering normalized by
        qpm (when there is one), every dynamic q bin in turn, then g2 of the
        bins with how they are stored. One bin is in memory at a time.
        verbose: a progress bar over the bins.
        """
        scattering = self.get_scattering()
        if qpm is not None and not skip_scattering and scattering is not None:
            write(qpm.normalize_scattering(scattering))

        self.clear_bins()
        bins = range(len(self.dq_idx))
        for n in tqdm(bins, desc="twotime", disable=not verbose):
            write(self.bin_results(n, num_partials))
        write(self.summary())

    def bin_results(self, n, num_partials=5):
        """
        What goes to the file for dynamic q bin n, by its key: the upper
        triangle of c2 under correlation_map/c2_NNNNN, or the counts under
        bins/NNNNN/ with a preview under preview/c2_NNNNN. g2 of the bin and
        of the num_partials segments are kept for summary(). write_results
        calls it for every bin, in order.
        """
        N = self.frame_num
        partial_len = N // num_partials
        storage = self.storage
        number = f"{n + 1:05d}"

        form, dtype, scale = FORM_C2, None, None
        if storage == AUTO and N > self.full_frames:
            scale = self.bin_scale(n)
            form, dtype = self.choose_form(n, scale)
        elif storage == AUTO:
            self.candidate_bytes.append([np.nan] * len(CANDIDATES))
            self.bin_features.append([np.nan] * 3)
        elif storage in FORCED_FORM:
            form, dtype = FORCED_FORM[storage], self.counts_dtype(n)[0]
        self.stored_form.append(form)

        if form == FORM_C2:
            c2 = self.correlate_bin(n)
            # g2 from c2 as it was computed, whatever is stored of it
            g2full = diagonal_means(c2)
            g2partial = torch.stack([
                diagonal_means(c2[sl, sl])
                for sl in (slice(k * partial_len, (k + 1) * partial_len) for k in range(num_partials))
            ])
            # the file has zeros below the diagonal
            c2.triu_()
            attrs = None
            if storage == UPPER_TRIANGLE_BFLOAT16:
                c2 = c2.to(torch.bfloat16).to(torch.float32)
                attrs = {"significant_bits": BFLOAT16_BITS}
            triangle = c2.cpu().numpy()
            del c2
            if storage != UPPER_TRIANGLE:
                triangle = Stored(triangle, ZSTD_SHUFFLE, attrs)
            parts = {f"correlation_map/c2_{number}": triangle}
        else:
            scale = self.bin_scale(n) if scale is None else scale
            g2full, g2partial, preview = self.correlate_bin_streamed(n, scale, num_partials)
            parts = self.raw_payload(n, number, form, dtype)
            # the upper triangle, as c2 is stored
            parts[f"preview/c2_{number}"] = Stored(torch.triu(preview).cpu().numpy(), ZSTD_SHUFFLE)

        self.g2full.append(g2full)
        self.g2partial.append(g2partial)
        return parts

    def summary(self):
        """
        What goes to the file once every bin is done: g2 of the bins, the
        bins processed, the schema version and, from version 2, how every
        bin is stored.
        """
        if len(self.g2full) != len(self.dq_idx):
            raise RuntimeError(
                f"{len(self.g2full)} of {len(self.dq_idx)} bins are computed: "
                "bin_results comes first, for every bin"
            )
        results = {
            "c2_g2": torch.stack(self.g2full).swapaxes(0, 1).cpu().numpy(),
            "c2_g2_segments": torch.stack(self.g2partial).permute(2, 1, 0).cpu().numpy(),
            "processed_bins": self.dq_idx,
            "twotime_attrs": {
                "schema_version": SCHEMA_VERSION[self.storage],
                "boost_corr_version": __version__,
            },
        }
        if SCHEMA_VERSION[self.storage] >= 2:
            results["c2_stored_form"] = np.array(self.stored_form, dtype="S")
            if any(form != FORM_C2 for form in self.stored_form):
                results["c2_preview_frame_edges"] = self.preview_edges
        if self.storage == AUTO:
            results["c2_candidate_forms"] = np.array(CANDIDATES, dtype="S")
            results["c2_candidate_bytes"] = np.array(self.candidate_bytes, dtype=np.float64)
            features = np.array(self.bin_features, dtype=np.float64).reshape(-1, 3)
            results["c2_nonzero_fraction"] = features[:, 0]
            results["c2_mean_count"] = features[:, 1]
            results["c2_max_count"] = features[:, 2]
        return results

if __name__ == "__main__":
    pass
