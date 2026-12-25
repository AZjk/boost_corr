"""Timepix4 raw data as an XpcsDataset: tempus (one chip, <name>_TOP.bin + <name>_BOT.bin)
and aeon750k (three chips, <name>.tpx.000/.001/.002).

The raw files are decoded by timepix4_reader, binned in time, and kept as one sparse
(pixel, frame, count) table on the assembled detector, sorted by frame.  The dense
path (multitau, twotime) cuts batches out of that table; the event correlator takes
the table as it is.
"""

import json
import logging
import os

import numpy as np
import torch

import boost_corr.xpcs_aps_8idi.exceptions as exc

from ...devices import is_gpu_device
from . import timepix4_reader as tpx4
from .xpcs_dataset import XpcsDataset, np_torch_map

logger = logging.getLogger(__name__)

# what a run configuration file may set; the values go to timepix4_reader.read_events
_RUN_CONFIG_KEYS = (
    "tot_range_ns",
    "drop_pixels",
    "drop_bad_uft",
    "drop_saturated_tot",
    "recover_head",
    "threads",
)


def load_run_config(path):
    """Reader options from a run configuration file (.json, or .yaml with PyYAML).

    Example::

        {"tot_range_ns": [3.125, 100], "drop_pixels": [[222, 511], [220, 0]]}

    tot_range_ns null turns the time-over-threshold cut off.  Keys that are not
    reader options are ignored with a warning.
    """
    if not path:
        return {}
    if not os.path.isfile(path):
        raise exc.ConfigurationError(f"run configuration file not found: {path}")
    with open(path, "r") as f:
        text = f.read()
    if str(path).lower().endswith(".json"):
        config = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as e:
            raise exc.ConfigurationError(
                f"reading {path} needs PyYAML; install it or give a .json file"
            ) from e
        config = yaml.safe_load(text)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise exc.ConfigurationError(f"{path}: expected a mapping of options")
    unknown = sorted(k for k in config if k not in _RUN_CONFIG_KEYS)
    if unknown:
        logger.warning(f"{path}: ignoring keys that are not reader options: {unknown}")
    options = {k: config[k] for k in _RUN_CONFIG_KEYS if k in config}
    if options.get("tot_range_ns") is not None:
        lo, hi = options["tot_range_ns"]
        options["tot_range_ns"] = (float(lo), float(hi))
    if options.get("drop_pixels") is not None:
        options["drop_pixels"] = tuple((int(x), int(y)) for x, y in options["drop_pixels"])
    return options


class TimepixAnalysisDataset(XpcsDataset):
    """
    Parameters
    ----------
    fname: string
        any raw file of the acquisition: <name>.tpx.00N, <name>.tpx,
        <name>_TOP.bin or <name>_BOT.bin
    bin_time_s: float
        width of a frame in seconds
    run_config_path: string, optional
        file with reader options, see load_run_config
    """

    def __init__(
        self,
        *args,
        dtype=np.uint8,
        total_frames=None,
        bin_time_s=1e-6,
        run_config_path=None,
        device="cpu",
        **kwargs,
    ):
        super(TimepixAnalysisDataset, self).__init__(
            *args, dtype=dtype, device=device, **kwargs
        )
        # base class's default (1 second) would otherwise silently win: this
        # subclass declares bin_time_s as its own explicit kwarg, so it never
        # reaches **kwargs and never reaches super().__init__() above.
        self.bin_time_s = bin_time_s
        self.dataset_type = "Timepix4Dataset"
        self.is_sparse = True

        options = load_run_config(run_config_path)
        members, _ = tpx4.find_members(self.fname)
        self.raw_size = sum(os.path.getsize(m.path) for m in members) / (1024**2)
        events = tpx4.read_events(self.fname, **options)
        self.detector = events.detector
        self.num_chips = events.num_chips
        self.chip_size = (tpx4.ROWS, tpx4.COLS)
        self.read_stats = events.stats
        self.update_det_size(events.shape)
        self._log_read(events, len(members))

        ifc = self.read_data(events, bin_time_s)
        del events
        self.ifc = self.to_device(ifc)

    def _log_read(self, events, num_files):
        totals = events.totals()
        hits = events.index.size
        span = 0.0
        if hits:
            span = (int(events.t_sub.max()) - int(events.t_sub.min())) * tpx4.UNIT_NS / 1e9
        logger.info(
            f"timepix4 {self.detector}: {num_files} files, {hits} hits over {span:.6f} s, "
            f"decoded in {events.timing['wall']:.2f} s"
        )
        cuts = {
            k: totals[k]
            for k in ("tot_cut", "pixel_cut", "saturated_tot", "bad_uftoa", "bad_column",
                      "before_clock_start", "no_heartbeat")
            if totals.get(k)
        }
        tot_range = events.stats.get("tot_range_ns")
        logger.info(
            f"timepix4 filters: ToT range {tot_range if tot_range else 'off'} ns, "
            f"{events.stats.get('dropped_pixels', 0)} pixels masked; hits left out: {cuts}"
        )
        if totals.get("no_heartbeat"):
            logger.warning(
                f"{totals['no_heartbeat']} hits are in a stream without any heartbeat "
                "and cannot be timed"
            )
        clock = {k: totals[k] for k in ("heartbeats_missing", "heartbeats_rejected",
                                        "placed_across_gap") if totals.get(k)}
        if clock:
            logger.info(f"timepix4 clock: {clock}")

    def read_data(self, events, bin_time_s):
        index, frame, count = events.binned(bin_time_s)
        if frame.size == 0 or int(frame[-1]) < 1:
            raise exc.DatasetError(
                f"{self.fname}: the hits span less than two frames of {bin_time_s} s"
            )
        # the last frame is dropped: it is cut short by the end of the exposure
        self.update_batch_info(int(frame[-1]))

        max_count = int(count.max())
        if max_count <= 255:
            self.dtype = np.uint8
        elif max_count <= 32767:
            self.dtype = np.int16
        else:
            self.dtype = np.int32
        frame_dtype = np.int32 if int(frame[-1]) < 2**31 else np.int64
        return (
            index.astype(np.int32, copy=False),
            frame.astype(frame_dtype),
            count.astype(self.dtype),
        )

    def to_device(self, ifc, max_fsize_gb_in_gpu=4.0):
        total_size = sum(arr.nbytes for arr in ifc) / 1024**3
        if total_size <= max_fsize_gb_in_gpu and is_gpu_device(self.device):
            logger.info("Preloading timepix rawdata to GPU memory")
            device = self.device
        else:
            device = "cpu"
            logger.info(f"Total data size {total_size:.2f} GB, offloading to CPU RAM")
        return tuple(torch.from_numpy(arr).to(device) for arr in ifc)

    def match_det_size(self, det_size):
        """Put a single chip on a wider canvas of the same height, to the left.

        The qmaps made for converted tempus files are 512 x 1024 (the chip padded
        in x to the Rigaku 500k shape); this lets the raw files use them as well.
        """
        det_size = tuple(int(v) for v in det_size)
        rows, cols = self.det_size
        if self.num_chips != 1 or det_size == (rows, cols):
            return
        if det_size[0] != rows or det_size[1] < cols:
            return  # not a padding of this chip; the caller's shape check reports it
        index = self.ifc[0]
        row = torch.div(index, cols, rounding_mode="floor")
        self.ifc = (row * det_size[1] + (index - row * cols),) + tuple(self.ifc[1:])
        logger.info(f"single chip {rows} x {cols} placed on the {det_size} canvas of the qmap")
        self.update_det_size(det_size)

    def __getbatch__(self, idx):
        # frame begin and end
        beg, end, size = self.get_raw_index(idx)
        index, frame, count = self.ifc
        device = index.device
        bounds = torch.searchsorted(
            frame, torch.tensor([beg, end], dtype=frame.dtype, device=device)
        )
        a, b = int(bounds[0]), int(bounds[1])
        # the sparse slice goes to the compute device, the dense batch is made there
        rows = frame[a:b].to(self.device).long() - beg
        cols = index[a:b].to(self.device).long()
        vals = count[a:b].to(self.device)
        if self.stride > 1:
            keep = rows % self.stride == 0
            rows = torch.div(rows[keep], self.stride, rounding_mode="floor")
            cols, vals = cols[keep], vals[keep]
        x = torch.zeros(
            size, self.pixel_num, dtype=np_torch_map[self.dtype], device=self.device
        )
        x[rows, cols] = vals
        # signal-spill correction is not applied here: it is superseded by the
        # event correlator's CCF direction mechanism when --signal-spill is set
        # (see EventCorrelator).
        if self.mask_crop is not None:
            x = x[:, self.mask_crop]
        return x

    def get_events(self):
        """Return (pixel, time_bin, count, bin_width_ns) for the event correlator:
        int64 numpy arrays over the full (uncropped) pixel space of the assembled
        detector, sorted by time_bin.

        The chips of a three-chip detector share one clock (every chip counter is
        restarted by the same T0Sync), so the time bins of all chips are on one axis.
        ACF pairs (same pixel) and CCF neighbour pairs (exactly +/-1 pixel offset, see
        _event_core.neighbour_pairs) cannot span two chips anyway: the gaps between
        chips are 4 columns wide and never carry events.
        """
        index, frame, count = self.ifc
        pixel = index.detach().cpu().numpy().astype(np.int64)
        time_bin = frame.detach().cpu().numpy().astype(np.int64)
        count = count.detach().cpu().numpy().astype(np.int64)
        return pixel, time_bin, count, self.bin_time_s * 1e9
