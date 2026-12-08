#!/usr/bin/env python

"""Tests for the IMM reader: the counts of a frame are uint16, 0 to 65535."""

import os
import shutil
import struct
import tempfile
import unittest

import numpy as np
import torch

from boost_corr.correlator import TwotimeCorrelator
from boost_corr.xpcs_aps_8idi.dataset.imm_handler import ImmDataset, read_imm_header

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])

# the header of a frame, as read_imm_header unpacks it, and the places of the
# fields a file needs
HEADER = (
    "ii32s16si16siiiiiiiiiiiiiddiiIiiI40sf40sf40sf40s"
    "f40sf40sf40sf40sf40sf40sfffiiifc295s84s12s"
)
COMPRESSION, ROWS, COLS, DLEN = 1, 14, 15, 23


def write_imm(fname, frames, sparse=False):
    """a .imm file of the uint16 frames (frame number, rows, columns): the
    pixels of a frame, or for a sparse file the pixels that are not zero as
    the indices (int32) followed by the counts (2 bytes)"""
    assert struct.calcsize(HEADER) == 1024
    with open(fname, "wb") as f:
        for frame in frames:
            fields = list(struct.unpack(HEADER, bytes(1024)))
            fields[COMPRESSION] = 6 if sparse else 0
            fields[ROWS], fields[COLS] = frame.shape
            flat = frame.reshape(-1)
            if sparse:
                index = np.flatnonzero(flat).astype(np.int32)
                fields[DLEN] = index.size
                payload = index.tobytes() + flat[index].astype(np.uint16).tobytes()
            else:
                fields[DLEN] = flat.size
                payload = flat.astype(np.uint16).tobytes()
            f.write(struct.pack(HEADER, *fields))
            f.write(payload)


def make_qinfo():
    """four dynamic bins of five pixels, a static bin for every pixel"""
    dq_idx = np.arange(1, 5)
    return {
        "dq_idx": dq_idx,
        "dq_slc": [slice(x * 5 - 5, x * 5) for x in dq_idx],
        "sq_idx": np.arange(1, 21),
        "sq_slc": [slice(x - 1, x) for x in np.arange(1, 21)],
    }


class TestImmCounts(unittest.TestCase):
    ROWS, COLS, FRAME_NUM = 4, 5, 20

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        self.frames = rng.poisson(3, (self.FRAME_NUM, self.ROWS, self.COLS)).astype(np.uint16)
        # what int16 cannot hold: all of uint16 is counts
        self.frames[1, 0, 0] = 32767
        self.frames[1, 0, 1] = 32768
        self.frames[4, 2, 3] = 40000
        self.frames[9, 3, 4] = 65535
        self.counts = self.frames.reshape(self.FRAME_NUM, -1).astype(np.int64)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def read(self, sparse, device):
        fname = os.path.join(self.tmpdir, "a.imm")
        write_imm(fname, self.frames, sparse)
        with open(fname, "rb") as f:
            header = read_imm_header(f)
        self.assertEqual((header["rows"], header["cols"]), (self.ROWS, self.COLS))
        self.assertEqual(header["compression"] == 6, sparse)
        ds = ImmDataset(fname, batch_size=8, device=device)
        return ds, torch.cat([ds[n].cpu() for n in range(len(ds))])

    def test_counts_beyond_int16_are_read_as_they_are(self):
        for sparse in (False, True):
            for device in DEVICES:
                with self.subTest(sparse=sparse, device=device):
                    _, x = self.read(sparse, device)
                    np.testing.assert_array_equal(x.numpy(), self.counts)

    def test_the_dtype_of_the_dataset_is_that_of_its_frames(self):
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                ds, x = self.read(sparse, "cpu")
                self.assertEqual(x.dtype, torch.int32)
                self.assertEqual(np.dtype(ds.dtype), np.int32)

    def test_twotime_keeps_the_counts_in_two_bytes(self):
        for sparse in (False, True):
            for device in DEVICES:
                with self.subTest(sparse=sparse, device=device):
                    ds, _ = self.read(sparse, device)
                    tt = TwotimeCorrelator(
                        qinfo=make_qinfo(), det_size=(self.ROWS, self.COLS), frame_num=self.FRAME_NUM, device=device
                    )
                    for n in range(len(ds)):
                        tt.process(ds[n])
                    self.assertEqual(tt.cache.dtype, torch.uint16)
                    np.testing.assert_array_equal(tt.cache.cpu().numpy(), self.counts)


if __name__ == "__main__":
    unittest.main()
