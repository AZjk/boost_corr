#!/usr/bin/env python
"""End-to-end tests of solve_correlation on a synthetic tempus acquisition (see
timepix4_synth): the bin width reaches the dataset for every analysis type, and the
result file has it as its frame time."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from boost_corr.xpcs_aps_8idi.correlation import common, solve_correlation
from boost_corr.xpcs_aps_8idi.dataset import timepix4_reader as tpx4
from boost_corr.xpcs_aps_8idi.exceptions import ConfigurationError

try:
    from . import timepix4_synth as synth
except ImportError:  # run as a script
    import timepix4_synth as synth

T0 = 6_164_759_765
SPAN = 3 * 65536  # ticks of 25 ns, 4.9 ms
BIN_S = 2e-5
META_FRAME_TIME = 5e-3  # what the metadata says; it is not the width of a bin
FRAME_TIME = "/entry/instrument/detector_1/frame_time"
C2_KEYS = ("xpcs/twotime/normalized_g2", "xpcs/twotime/normalized_g2_segments")


class TestTimepix4Solve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        rng = np.random.default_rng(5)
        # all the hits are in a patch of 8 x 8 pixels, which is the whole qmap
        cls.hits = synth.random_hits(rng, 6000, T0 + 100, T0 + SPAN)
        for hit in cls.hits:
            hit.update(x=100 + hit["x"] % 8, y=300 + hit["y"] % 8)
        cls.raw = str(synth.write_tempus(cls.dir, "A001_r00001", cls.hits, T0, T0 + SPAN))

        cls.meta = str(cls.dir / "A001_r00001_metadata.hdf")
        with h5py.File(cls.meta, "w") as f:
            f["/entry/schema_version"] = "nexus"
            f[FRAME_TIME] = META_FRAME_TIME
        roi = np.zeros((tpx4.ROWS, tpx4.COLS), dtype=np.uint32)
        roi[300:308, 100:108] = 1
        cls.qmap = str(cls.dir / "qmap.h5")
        with h5py.File(cls.qmap, "w") as f:
            for key in ("dynamic_roi_map", "static_roi_map", "mask"):
                f[f"/qmap/{key}"] = roi

        t = np.array([synth.expected_time(h) for h in cls.hits])
        frame = np.floor((t - t.min()) / (BIN_S * 1e9 / tpx4.UNIT_NS)).astype(int)
        cls.counts = np.bincount(frame)[:-1]  # the last frame is left out

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def solve(self, analysis_type, name, **kwargs):
        out = self.dir / name
        solve_correlation(analysis_type, qmap=self.qmap, raw=[self.raw], output=str(out),
                          meta_fname=self.meta, gpu_id=-1, bin_time_s=BIN_S, **kwargs)
        (fname,) = out.glob("*_results.hdf")
        return fname

    def test_bin_width_of_every_analysis_type(self):
        for analysis_type in ("Multitau", "Twotime", "Both"):
            with self.subTest(analysis_type=analysis_type):
                fname = self.solve(analysis_type, f"bins_{analysis_type}")
                with h5py.File(fname, "r") as f:
                    self.assertAlmostEqual(f[FRAME_TIME][()], BIN_S)
                    intensity = f["xpcs/spatial_mean/intensity_vs_time"][()][1]
                self.assertEqual(intensity.size, self.counts.size)
                np.testing.assert_allclose(intensity * 64, self.counts, rtol=1e-5)

    def test_twotime_is_the_same_alone_and_with_multitau(self):
        results = []
        for analysis_type in ("Twotime", "Both"):
            with h5py.File(self.solve(analysis_type, f"same_{analysis_type}"), "r") as f:
                results.append([f[key][()] for key in C2_KEYS])
        for key, alone, both in zip(C2_KEYS, *results):
            np.testing.assert_array_equal(alone, both, err_msg=key)

    def test_event_correlator_has_the_frames_of_multitau(self):
        images = []
        for name, kwargs in (("frames", {}), ("events", {"signal_spill": "h"})):
            with h5py.File(self.solve("Multitau", name, **kwargs), "r") as f:
                image = f["xpcs/temporal_mean/scattering_2d"][()].reshape(tpx4.ROWS, -1)
            images.append(image[300:308, 100:108])
        np.testing.assert_allclose(images[0].sum(), self.counts.mean(), rtol=1e-5)
        np.testing.assert_allclose(images[1], images[0], rtol=1e-5)

    def test_segments_are_refused_before_any_file_is_read(self):
        tpx = self.dir / "B002_r00001.tpx.001"
        tpx.touch()
        for raw in ([self.raw], [str(tpx)], [str(self.dir / "scan.h5"), self.raw]):
            for num_segments in (0, 2, 5):
                for analysis_type in ("Multitau", "Twotime", "Both"):
                    with self.subTest(raw=raw, num_segments=num_segments, type=analysis_type):
                        with patch.object(common, "create_dataset") as create_dataset:
                            with self.assertRaisesRegex(ConfigurationError, "num.segments"):
                                solve_correlation(
                                    analysis_type, qmap=self.qmap, raw=raw, gpu_id=-1,
                                    output=str(self.dir / "segments"), meta_fname=self.meta,
                                    bin_time_s=BIN_S, num_segments=num_segments)
                        create_dataset.assert_not_called()
        self.assertFalse((self.dir / "segments").exists())


if __name__ == "__main__":
    unittest.main()
