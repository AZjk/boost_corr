import logging
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from .base import FrameCorrelator
from .utils import gen_tau_bin, is_power_two, sort_tau_bin

logger = logging.getLogger(__name__)


def compute_dtype(max_count, levels):
    # get the dtype that can hold the accumulation of photons without losing
    # precision
    dtype_list = [
        [1 / (2**7 - 1), torch.bfloat16, 2],  # bfloat16 has  bits
        [1 / (2**23 - 1), torch.float32, 4],  # float32 has 23 bits
        [1 / (2**52 - 1), torch.float64, 8],  # float64
    ]

    dtype_ret = []
    for level in levels:
        accu_count = max_count * (2**level)
        min_percent = 1.0 / accu_count
        for n in range(len(dtype_list)):
            if min_percent > dtype_list[n][0]:
                dtype_ret.append(dtype_list[n][1:])
                break

    return dtype_ret


def frame_sum(x):
    """
    The sum of x over its frames, in float32 (float64 for a float64 buffer).
    The sum of a bfloat16 buffer in its own dtype would be rounded to 8 bits,
    however exact the counts in it are.
    """
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    return torch.sum(x, dim=0, dtype=dtype)


def compute_queue(levels_num, queue_size, queue_level):
    x = np.arange(levels_num, dtype=np.int64)
    y = queue_size // (2 ** (x // queue_level))
    y[y < 8] = 8
    return y


class MultitauCorrelator(FrameCorrelator):
    def __init__(
        self,
        det_size,
        frame_num,
        device="cpu",
        queue_size: int = 64,
        queue_level: int = 4,
        auto_queue=True,
        mask_crop=None,
        max_memory=36.0,
        normalize_frame=False,
        max_count=7,
        num_partial_g2=0,
        qpm=None,
        scattering=True,
    ) -> None:
        super().__init__(det_size, frame_num, device, mask_crop, scattering)
        self.is_sparse = False
        self.max_memory = max_memory
        self.normalize_frame = normalize_frame

        assert isinstance(queue_size, int), "queue_size must be an integer"
        assert is_power_two(queue_size), "queue_size must be a power of 2"
        self.queue_size = queue_size

        tau_bin = gen_tau_bin(self.frame_num)
        self.tau_bin = tau_bin

        tau_max, levels, tau_in_level = sort_tau_bin(tau_bin, frame_num)
        self.levels_num = len(levels)
        self.tau_num = tau_bin.shape[1]
        levels_num = len(levels)

        self.tau_rev = tau_max
        self.dtype_list = compute_dtype(max_count, levels)

        self.ct = [None for n in range(levels_num)]
        self.tau_all = []
        self.tau_in_level = tau_in_level

        # over write queue_size and queue_level
        if auto_queue:
            queue_size, queue_level = self.auto_set_queue(queue_size)
        queue = compute_queue(self.levels_num, queue_size, queue_level)
        self.queue_info = (auto_queue, queue_size, queue_level)

        for n in range(levels_num):
            curr_tau_all = self.tau_rev + queue[n]
            self.ct[n] = torch.zeros(
                size=(curr_tau_all, self.pixel_num),
                dtype=self.dtype_list[n][0],
                device=self.device,
            )
            self.tau_all.append(curr_tau_all)
            # print(self.dtype_list[n])

        # account for the overflow photons
        self.ct_overflow = torch.zeros(size=(self.pixel_num,), device=self.device)

        # G2, IP and IF
        self.g2 = torch.zeros(
            size=(self.tau_num, 3, self.pixel_num),
            dtype=torch.float32,
            device=self.device,
        )
        # pointer to the data enty in each level
        self.pt = [self.tau_rev] * levels_num

        self.num_partial_g2 = num_partial_g2
        if self.num_partial_g2 > 0:
            assert qpm is not None, "qpm must be provided when compute_partial_g2 is True"
            self.act_length = np.zeros(self.tau_num)
            self.qpm = qpm
            self.act_g2 = torch.zeros_like(self.g2)

        # advanced flag
        self.ad = [False] * levels_num

        self.g2_partial = []

        self.levels = levels
        self.tau_in_level = tau_in_level
        self.current_frame = 0

    @classmethod
    def from_config(cls, qpm, dset, device, **kwargs):
        return cls(
            det_size=dset.det_size,
            frame_num=dset.frame_num,
            mask_crop=qpm.mask_crop,
            device=device,
            queue_size=kwargs.get("batch_size", 8),
            auto_queue=True,
            normalize_frame=kwargs.get("normalize_frame", False),
            qpm=qpm,
            num_partial_g2=kwargs.get("num_partial_g2", 0),
            max_memory=kwargs.get("max_memory", 36.0),
            scattering=kwargs.get("scattering", True),
        )

    def describe(self):
        logger.info(
            f"multitau: {self.tau_num} delays in {self.levels_num} levels, "
            f"frame normalization {'on' if self.normalize_frame else 'off'}"
        )
        auto, size, level = self.queue_info
        logger.info(
            f"queue: {size} frames, halved every {level} levels"
            f"{' (auto)' if auto else ''}, memory limit {self.max_memory:.2f} GB"
        )
        dlist = [str(x[0]).replace("torch.", "") for x in self.dtype_list]
        counts = [f"{dlist.count(x)} x {x}" for x in sorted(set(dlist))]
        logger.info(f"level buffers: {', '.join(counts)}")

    def reset(self):
        super().reset()
        for n in range(self.levels_num):
            self.ct[n].zero_()

        # account for the overflow photons
        self.ct_overflow = 0

        # G2, IP and IF
        self.g2.zero_()
        # pointers for each level
        self.pt = [self.tau_rev] * self.levels_num

        # advanced flag
        self.ad = [False] * self.levels_num
        self.current_frame = 0

        # the partial g2 of the previous dataset
        self.g2_partial = []
        if self.num_partial_g2 > 0:
            self.act_length[:] = 0
            self.act_g2.zero_()

    def auto_set_queue(self, min_queue_size, overhead=0.25):
        # the size of each frame in all levels;
        sz = np.zeros(self.levels_num)
        for n in range(self.levels_num):
            sz[n] = self.dtype_list[n][1] * self.pixel_num / (1024**3)
        # RAM reservation for the G2/IP/IF array
        g2_sz = 4 * self.pixel_num / (1024**3) * self.tau_num * 3

        max_memory = self.max_memory / (1 + overhead)
        max_memory -= np.sum(sz) * self.tau_rev + g2_sz

        # choose a starting level not equal to 1 so the flush of different
        # levels don't happen at the same time.
        queue_level = 3
        queue_size = min_queue_size

        def get_size(*args):
            return np.sum(compute_queue(*args) * sz)

        while get_size(self.levels_num, queue_size * 2, queue_level) <= max_memory:
            queue_size *= 2
            if queue_size > self.frame_num:
                break

        while get_size(self.levels_num, queue_size, queue_level + 1) <= max_memory:
            queue_level += 1
            if queue_level >= self.levels_num:
                break

        return queue_size, queue_level

    def process_numpy(self, *args):
        if not self.is_sparse:
            y = torch.from_numpy(args[0]).to(self.device)
            self.__process_dense__(y)
        else:
            index, frame, count, size = args
            index = torch.from_numpy(index).to(self.device)
            frame = torch.from_numpy(frame).to(self.device)
            count = torch.from_numpy(count).to(self.device)
            self.__process_sparse__(index, frame, count, size)

    def process(self, *args):
        if not self.is_sparse:
            self.__process_dense__(*args)
        else:
            self.__process_sparse__(*args)

    def __process_sparse__(self, index, frame, count, size):
        x = torch.zeros((size, self.pixel_num), count.dtype, device=self.device)
        x[frame.long(), index.long()] = count
        self.__process_dense__(x)

    def __process_dense__(self, x=None):
        # convert raw input (likely uint16) to float
        # prefer to pass an input with size of 1/N queue size
        # x = x.float()
        x = self.accept(x)
        if self.num_partial_g2 > 0:
            prev_seg = self.current_frame // (self.frame_num // self.num_partial_g2)
            self.current_frame += x.shape[0]
            next_seg = self.current_frame // (self.frame_num // self.num_partial_g2)
            flag_g2_part = next_seg > prev_seg

            if flag_g2_part:
                g2_part_2d = self.calculate_partial_g2()
                g2_part_dict = self.qpm.normalize_multitau(g2_part_2d, save_G2=False)
                g2_part_dict["num_frames"] = self.act_length[0]
                self.g2_partial.append(g2_part_dict)
        else:
            self.current_frame += x.shape[0]
            flag_g2_part = False

        last_flag = self.current_frame == self.frame_num

        for level in self.levels:
            if x is not None:
                pt0 = self.pt[level]
                self.ct[level][pt0 : pt0 + x.shape[0]] = x
                self.pt[level] += x.shape[0]

            if self.pt[level] != self.tau_all[level] and not last_flag:
                # most likely case
                return
            else:
                x = self.flush_level(level, last_flag)

                # accumulate the overflow photons; most likely to be zero due
                # to the tau/fold list setting; last level; must return
                if level == self.levels[-1] and x is not None:
                    self.ct_overflow += frame_sum(x)
                    return

                # if there are no left events and it's not the final batch
                if x is None and not last_flag:
                    return

    def flush_level(self, level, last_flag):
        beg = self.tau_rev
        end = self.pt[level]
        # when the channel has nothing;
        if end - beg <= 0:
            return None

        if level == 0 and self.normalize_frame:
            intt = torch.mean(self.ct[level][beg:end].float(), dim=1)
            self.ct[level][beg:end] /= intt.reshape(end - beg, 1)

        for tau, tid, _ in self.tau_in_level[level]:
            sl1 = slice(beg - tau, end - tau)
            sl2 = slice(beg, end)
            xy = frame_sum(self.ct[level][sl1] * self.ct[level][sl2])
            self.g2[tid, 0] += xy

            if self.num_partial_g2 > 0:
                if self.act_length[tid] == 0:
                    self.act_length[tid] = end - beg - tau
                else:
                    self.act_length[tid] += end - beg
                self.act_g2[tid, 0] += xy
                self.act_g2[tid, 1] += frame_sum(self.ct[level][sl1])

        # deal with IP; it may happen when the channel advances or it's the
        # last batch and needs flush;
        if not self.ad[level]:
            for tau, tid, _ in self.tau_in_level[level]:
                sl = slice(beg, beg + tau)
                self.g2[tid, 1] -= frame_sum(self.ct[level][sl])
            self.ad[level] = True

        # deal with IF; it only happends for the final batch
        if last_flag:
            for tau, tid, _ in self.tau_in_level[level]:
                sl = slice(end - tau, end)
                self.g2[tid, 2] -= frame_sum(self.ct[level][sl])

        # the number of elements should be an even number for all; but the
        # last call can be an odd number; advance the event; the left element
        # will be used to calcuate the sum
        avg_len = (end - beg) // 2 * 2
        self.pt[level] -= avg_len
        avg_sl = slice(beg, beg + avg_len)

        # the sum of two frames in the dtype of the level that takes it: the
        # first float32 level would get sums rounded to bfloat16 otherwise
        up = self.ct[min(level + 1, self.levels_num - 1)].dtype
        pair = self.ct[level][avg_sl].view(avg_len // 2, 2, self.pixel_num)
        x = torch.sum(pair, dim=1, dtype=up)

        # copy the ending to buffer
        tmp = self.ct[level][avg_len:end].clone().detach()
        self.ct[level][0 : end - avg_len] = tmp

        return x

    def get_partial_g2(self):
        if self.num_partial_g2 <= 0:
            return {"g2_partial": None}

        unique_g2s = []
        for g2_part_dict in self.g2_partial:
            if len(unique_g2s) > 0 and np.allclose(g2_part_dict["g2"], unique_g2s[-1]["g2"]):
                continue
            else:
                unique_g2s.append(g2_part_dict)
        g2 = np.stack([g2_part["g2"] for g2_part in unique_g2s], axis=0)
        g2[g2 == 0] = np.nan

        g2_err = np.stack([g2_part["g2_err"] for g2_part in unique_g2s], axis=0)
        labels = np.array([g2_part["num_frames"] for g2_part in unique_g2s])
        result = {
            "g2_partial": g2,
            "g2_partial_err": g2_err,
            "g2_partial_labels": labels,
        }
        return result

    def calculate_partial_g2(self):
        # rescale the average and add total flux to IP and IF
        if self.num_partial_g2 <= 0:
            raise ValueError("compute_partial_g2 must be True to get partial G2")

        g2_part = self.act_g2.clone().detach()
        for level in self.levels:
            for _, tid, _ in self.tau_in_level[level]:
                eff_length = self.act_length[tid]
                g2_part[tid, 0] /= eff_length * 2 ** (level * 2)
                g2_part[tid, 1] /= eff_length * 2**level
                g2_part[tid, 2] = g2_part[tid, 1]

        output_multitau = {
            "G2": g2_part.float(),
            "mask_crop": self.mask_crop,
            "tau": self.tau_bin[0, :],
        }
        return output_multitau

    def post_process(self):
        # rescale the average and add total flux to IP and IF
        tot = self.ct_overflow
        for level in np.flip(self.levels):
            sl = slice(self.tau_rev, self.pt[level])
            tot = tot + frame_sum(self.ct[level][sl])
            # normalization
            # G2 = (x / scl) * (y / scl) / eff_len  -> eff_len * scl ^ 2
            # IP = (x / scl)             / eff_len  -> eff_len * scl
            # IF = (y / scl)             / eff_len  -> eff_len * scl
            for _, tid, eff_length in self.tau_in_level[level]:
                self.g2[tid, 0] /= eff_length * 2 ** (level * 2)
                self.g2[tid, 1:3] += tot
                self.g2[tid, 1:3] /= eff_length * 2**level
        return

    def get_results(self):
        output_scattering = self.get_scattering()
        output_multitau = {
            "G2": self.g2.float(),
            "mask_crop": self.mask_crop,
            "tau": self.tau_bin[0, :],
        }
        return output_scattering, output_multitau

    def get_normalized_payloads(self, qpm, save_G2=False, skip_scattering=False, **kwargs):
        """Return a list of normalized payload dicts ready to write."""
        output_scattering, output_multitau = self.get_results()
        payloads = []
        if not skip_scattering and output_scattering is not None:
            payloads.append(qpm.normalize_scattering(output_scattering))
        payloads.append(qpm.normalize_multitau(output_multitau, save_G2=save_G2))
        payloads.append(self.get_partial_g2())
        return payloads


def read_data(det_size, fname="../xpcs_data_simulation/simulation_0010k_sparse_0.005.bin"):
    det_size_1d = det_size[0] * det_size[1]
    data = np.fromfile(fname, dtype=np.uint16)
    data = data.astype(np.int16)
    data = data.reshape(-1, det_size_1d)
    return data, data.shape[0]


def example(
    queue_size=512,
    fname="simulation_0010k_sparse_0.005.hdf",
    data_dir="../xpcs_data_simulation",
):
    path = os.path.join(data_dir, fname)
    # detector = XpcsDetector(path)
    # data, frame_num = read_data(det_size=(512, 512))
    # data = torch.tensor(data, device='cuda:0')
    batch_size = queue_size
    # det_size = (1024, 512)
    det_size = (1813, 1558)
    frame_num = 100000

    logger.info("frame_num = %d", frame_num)
    logger.info("queue_size = %d", queue_size)
    logger.info("det_size = %s", det_size)
    xb = MultitauCorrelator(det_size=det_size, frame_num=frame_num, queue_size=queue_size, device="cuda:1")
    xb.debug()
    stime = time.perf_counter()
    for n in tqdm(range(frame_num // batch_size + 1), colour="green"):
        sz = min(frame_num, (n + 1) * batch_size) - batch_size * n
        x = torch.ones((sz, det_size[0] * det_size[1]), device=xb.device, dtype=torch.bfloat16)
        xb.process(x)

    etime = time.perf_counter()
    logger.info("processing frequency is %.4f" % (frame_num / (etime - stime)))

    xb.post_process()
    return


def test_dtype():
    levels = list(np.arange(32))
    max_count = 1
    compute_dtype(max_count, levels)


if __name__ == "__main__":
    # for queue_size in 2 ** np.arange(3, 15):
    #     example(queue_size=queue_size)
    example(queue_size=512)
    # test_dtype()
