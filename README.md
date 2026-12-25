# boost-corr

A high-performance correlation (multi-tau/two-time) package for X-ray Photon Correlation Spectroscopy (XPCS) running on GPU and CPU.

[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](LICENSE)

## Features

- **High Performance**: GPU-accelerated correlation computation using PyTorch
- **Flexible**: Supports both multi-tau and two-time correlation analysis
- **Multiple Formats**: Handles IMM, Rigaku, HDF5, and Timepix4 data formats
- **Timepix4 Support**: Native support for Timepix4 detectors with configurable time binning
- **CPU Fallback**: Automatic fallback to CPU when GPU is unavailable
- **Command-line Interface**: Easy-to-use CLI for batch processing
- **Python API**: Programmatic access for custom workflows

## Installation

### Prerequisites

- Python 3.12 or higher
- PyTorch (with CUDA support for GPU acceleration)

### Step 1: Create Virtual Environment

Create a new virtual environment using conda (recommended):

```bash
# Create environment
conda create -n boost_corr python=3.12

# Activate environment
conda activate boost_corr
```

Alternatively, use venv:

```bash
python -m venv boost_corr_env
source boost_corr_env/bin/activate  # On Linux/Mac
# or
boost_corr_env\Scripts\activate  # On Windows
```

### Step 2: Install boost-corr

#### From PyPI (Stable)

```bash
pip install boost-corr
```

#### From Source (Development)

```bash
# Clone repository
git clone https://github.com/AdvancedPhotonSource/boost_corr.git
cd boost_corr
pip install -e .
```

### Using Docker or Podman

You can run boost-corr using Docker or Podman. Podman is generally a drop-in replacement for Docker.

#### Build the Image

```bash
docker build -t boost_corr .
# OR
podman build -t boost_corr .
```

#### Run the Container

You need to mount your data directory to the container. Run the following command (replace paths as needed):

```bash
docker run --rm -v /local/data/path:/data boost_corr -t Multitau \
  -r /data/sample.h5 \
  -q /data/qmap.h5 \
  -o /data/outputdir
```

**Podman Notes:**
1. **Command:** simply replace `docker` with `podman`.
2. **Permissions (SELinux):** If you are on an SELinux-enabled system (RHEL/CentOS/Fedora), you may need to append `:z` to the volume mount to allow the container to access the files:
   `-v /local/data/path:/data:z`
  
**GPU Support:**

*   **Docker:** Requires NVIDIA Container Toolkit.
    ```bash
    docker run --gpus all ...
    ```

*   **Podman:** Requires NVIDIA Container Toolkit (CDI).
    ```bash
    podman run --device nvidia.com/gpu=all --security-opt=label=disable ...
    ```

**Real-world Examples (Podman):**

Using CPU (mounting data to `/app` with SELinux relabeling):
```bash
podman run --rm --shm-size=64gb \
  -v /home/beams/MQICHU/Datasets/xpcs_edge_computing_datasets/eiger4m:/app:z \
  boost_corr \
  -r /app/D0131_US-Cup2_a0010_f005000_r00001/D0131_US-Cup2_a0010_f005000_r00001.h5 \
  -q /app/D0131_qmap_with_blemish.hdf \
  -o /app/cluster_results \
  -v
```

Note `--shm-size` is needed for large datasets. PyTorch’s DataLoader uses shared memory for multi-process data loading, and the default Docker limit (64MB) will cause your container to crash as soon as you start training

Using GPU (mounting data to `/app` with SELinux relabeling):
```bash
podman run --rm --shm-size=64gb --device nvidia.com/gpu=all \
  -v /home/beams/MQICHU/Datasets/xpcs_edge_computing_datasets/eiger4m:/app:z \
  boost_corr \
  -r /app/D0131_US-Cup2_a0010_f005000_r00001/D0131_US-Cup2_a0010_f005000_r00001.h5 \
  -q /app/D0131_qmap_with_blemish.hdf \
  -o /app/cluster_results \
  -v -i 0
```

## Usage

### Command-Line Interface

#### Multi-tau Correlation Example

Using GPU 0, with frame stride of 3 and averaging every 3 frames:

```bash
boost_corr -t Multitau -i 0 \
  -r /data/A005_Dragonite_25p_Quiescent_att0_Lq0_001_00001-20000.imm \
  -q /data/qmap/harden201912_qmap_Dragonite_Lq0_S270_D54.h5 \
  -o /output \
  -f 3 -a 3 \
  -v
```

#### Two-time Correlation Example

Using CPU with sqmap smoothing, averaging every 3 frames:

```bash
boost_corr -t Twotime -i -1 \
  -r /data/A056_Ludox15_att00_L2M_quiescent_001_001.h5 \
  -q /data/qmap/leheny202202_qmap_2M_Test_S360_D60_A009.h5 \
  -o /output \
  -s sqmap \
  -a 3 \
  -d "1-60" \
  -v
```

The two-time map of a bin has frames x frames elements. `--c2-storage` says
what is stored of it:

| `--c2-storage` | Stored for every bin | Exact |
|---|---|---|
| `upper-triangle` (default) | the upper triangle of the map, float32 | yes |
| `upper-triangle-bfloat16` | the triangle rounded to 8 significant bits (0.4% at most), a quarter of the size or less | no |
| `sparse` | the photon counts of the bin as CSR | yes |
| `dense` | the photon counts of the bin as an array | yes |
| `auto` | the triangle for a run of up to 2048 frames (`--c2-full-frames`); for a longer run the smallest of triangle, `sparse` and `dense`, chosen bin by bin by compressing a few samples | yes |

The two-time g2 is always computed from the exact map. A bin stored by its
counts also gets a preview, the map averaged over blocks of frames (at most
1024 a side) with the frame edges of the blocks. All but `upper-triangle` are
compressed with zstd and carry `schema_version` 2 on `/xpcs/twotime` (1, or no
attribute: float32 triangles only); `boost_corr.xpcs_aps_8idi.twotime_result`
describes the layout and reads every form back:

```python
import h5py
from boost_corr.xpcs_aps_8idi import twotime_result

with h5py.File('/output/sample_001_results.hdf', 'r') as f:
    for number, dq in twotime_result.bins_of(f):
        if twotime_result.form_of(f, number) == 'c2':
            c2 = twotime_result.c2_of(f, number)
        else:
            preview, frame_edges = twotime_result.preview_of(f, number)
```

#### Using Custom Metadata File

By default, boost-corr searches for metadata files (`*_metadata.hdf`) in the raw data directory. You can specify a custom metadata file:

```bash
boost_corr -t Multitau -i 0 \
  -r /data/sample_001.h5 \
  -q /data/qmap.h5 \
  -o /output \
  --meta-fname /data/custom_metadata.hdf \
  -v
```

#### Using Configuration File

```bash
boost_corr -c config.json
```

Example `config.json`:
```json
{
  "raw": "/data/sample_001.h5",
  "qmap": "/data/qmap.h5",
  "output": "/results",
  "type": "Multitau",
  "gpu_id": 0,
  "verbose": true
}
```

### Command-Line Options

```
usage: boost_corr [-h] -r RAW_FILENAME [-q QMAP_FILENAME] [-o OUTPUT_DIR]
                  [-s SMOOTH] [-i GPU_ID] [-nf {0,1}] [-b BEGIN_FRAME]
                  [-e END_FRAME] [-f STRIDE_FRAME] [-a AVG_FRAME] [-t TYPE]
                  [-d DQ_SELECTION] [-v] [-G] [-n] [-np NUM_PARTIAL_G2]
                  [--crop-ratio-threshold CROP_RATIO_THRESHOLD] [-p PREFIX]
                  [-u SUFFIX] [--bin-time-s BIN_TIME_S]
                  [--run-config-path RUN_CONFIG_PATH] [-w] [-c CONFIG_JSON]

Options:
  -h, --help            Show this help message and exit
  -r, --raw             Raw data file (imm/rigaku/hdf) [REQUIRED]
  -q, --qmap            Q-map file (h5/hdf)
  -o, --output          Output directory [default: cluster_results]
  -s, --smooth          Smoothing method for two-time correlation [default: sqmap]
  -i, --gpu-id          GPU selection: -1=CPU, -2=auto, >=0=specific GPU [default: -1]
  -nf, --normalize-frame  Frame normalization: 0=disable, 1=enable [default: 1]
  -b, --begin-frame     Starting frame index (0-based) [default: 0]
  -e, --end-frame       Ending frame index (-1=all frames) [default: -1]
  -f, --stride-frame    Frame stride for processing [default: 1]
  -a, --avg-frame       Number of frames to average [default: 1]
  -t, --type            Analysis type: Multitau, Twotime, or Both [default: Multitau]
  --signal-spill        Signal spillover / CCF direction: none, v, h, or vh [default: None].
                        Any value other than none also switches the correlation engine to the
                        event correlator (ACF + nearest-neighbour-pixel CCF computed from photon
                        arrival times) instead of Multitau/Twotime, and the value itself selects
                        the CCF neighbour direction. Incompatible with --type Twotime/Both, and
                        with frame segmentation/cropping (--num-segments, -b/--begin-frame,
                        -e/--end-frame, -a/--avg-frame, -f/--stride-frame), which the event path
                        does not apply.
  -d, --dq-selection    DQ selection (e.g., "1,2,5-7" or "all") [default: all]
  --c2-storage          What Twotime stores of c2 of every bin: upper-triangle,
                        upper-triangle-bfloat16 (rounded to 8 significant bits),
                        sparse or dense (its photon counts, with a preview), or
                        auto (the smallest exact form) [default: upper-triangle]
  --c2-full-frames      With --c2-storage auto, a run of up to this many frames
                        stores the upper triangle [default: 2048]
  -v, --verbose         Enable verbose output
  -G, --save-G2         Save G2, IP, and IF to file
  -n, --dry-run         Show arguments without executing
  -np, --num-partial-g2 Number of partial G2 to compute [default: 0]
  --crop-ratio-threshold Threshold for valid pixel ratio to trigger cropping [default: 0.5]
  -p, --prefix          Prefix for result filename
  -u, --suffix          Suffix for result filename
  --bin-time-s          Time bin size in seconds for Timepix4 data [default: 1e-6]
  --run-config-path     Path to the run configuration file for Timepix4 data
  --meta-fname          Path to the metadata file (if not provided, searches in raw data directory)
  -w, --overwrite       Overwrite existing result files
  -c, --config          Configuration JSON file path
  --max-memory          Max memory to use in GB [default: 36.0]
```

### Python API

#### Basic Multi-tau Correlation

```python
import torch
from boost_corr.correlator import MultitauCorrelator

# Check version
import boost_corr
print(f"boost-corr version: {boost_corr.__version__}")

# Setup
frame_num = 1024
det_size = (128, 128)
device = 'cuda:0'  # Use 'cpu' for CPU-only

# Create correlator
mc = MultitauCorrelator(frame_num=frame_num, det_size=det_size, device=device)

# Process frames
for n in range(frame_num):
    # Generate or load frame data
    frame = torch.rand(det_size, device=device).reshape(1, -1)
    mc.process(frame)

# Get results
mc.post_process()
scattering, multitau = mc.get_results()

# G2, IP and IF for every delay and pixel; g2 = G2 / (IP * IF)
G2 = multitau['G2']
g2 = G2[:, 0] / (G2[:, 1] * G2[:, 2])
print(f"Delays in frames: {multitau['tau']}")
print(f"Correlation shape: {g2.shape}")
```

#### Two-time Correlation

```python
import numpy as np
import torch
from boost_corr.correlator import TwotimeCorrelator
from boost_corr.xpcs_aps_8idi.xpcs_qpartitionmap import XpcsQPartitionMap

frame_num = 1024
device = 'cuda:0'  # Use 'cpu' for CPU-only

# The qmap has the q bins. The correlator takes the frames as the datasets
# hand them out: cropped to the valid pixels, in the detector order, if
# qpm.mask_crop is set, and the whole detector otherwise.
qpm = XpcsQPartitionMap('/data/qmap.h5', device=device)
plan = qpm.get_sort_plan()  # get_sort_plan([1, 2, 5]) for some dynamic q bins

# Create two-time correlator
tc = TwotimeCorrelator(
    qinfo=plan,
    frame_num=frame_num,
    det_size=qpm.det_size,
    mask_crop=qpm.mask_crop,
    frame_idx=plan['frame_idx'],  # sorts every batch by q bin
    device=device,
)

# Process frames, in batches of the shape (frames, pixels)
for n in range(frame_num):
    frame = torch.rand(qpm.det_size, device=device).reshape(1, -1)
    if qpm.mask_crop is not None:
        frame = frame[:, qpm.mask_crop]
    tc.process(frame)

# Get results: one c2 map per dynamic q bin, then the g2 of all the bins.
# write_results computes one bin at a time and hands it to the function it
# is given before it computes the next, so a long run needs the memory of
# one map only.
tc.post_process(smooth_method='sqmap')

def show(item):
    for key, value in item.items():
        print(key, np.shape(value))

tc.write_results(show, verbose=True)  # verbose: a progress bar over the bins
scattering = tc.get_scattering()

# for a short run: every map at once, in a list
scattering, c2_maps = tc.get_results()
```

#### Using with Real XPCS Data

```python
from boost_corr.xpcs_aps_8idi.correlation import solve_correlation

# The results are saved to /results/sample_001_results.hdf
solve_correlation(
    analysis_type='Multitau',  # 'Multitau', 'Twotime' or 'Both'
    raw=['/data/sample_001.h5'],  # A list of raw files
    qmap='/data/qmap.h5',
    output='/results',
    gpu_id=0,  # Use -1 for CPU-only
    begin_frame=0,
    end_frame=-1,
    stride_frame=1,
    avg_frame=1,
    meta_fname='/data/custom_metadata.hdf',  # Optional: specify custom metadata file
    verbose=True
)
```

## Timepix4 Detector Support

boost-corr reads the raw files of both Timepix4 detectors used at 8-ID-I directly
(`boost_corr.xpcs_aps_8idi.dataset.timepix4_reader`). It needs numba:
`pip install "boost-corr[timepix]"`.

| Detector | Chips | Raw files of one acquisition | Detector size |
|----------|-------|------------------------------|---------------|
| tempus   | 1     | `<name>_TOP.bin` + `<name>_BOT.bin` | 512 x 448, or 512 x 1024 when the qmap is that size (chip on the left) |
| aeon750k | 3     | `<name>.tpx.000`, `.001`, `.002` | 512 x 1352 (3 x 448 columns, 4-column gaps) |

Give any one file of the acquisition; the other files are found next to it, and the
`<name>_metadata.hdf` in the same folder is used as before. A `.bin` file is taken as
tempus raw data when it is a capture of the detector's network frames, otherwise as a
Rigaku file.

```bash
# three chips
boost_corr -t Multitau -i 0 -r /data/sample_r00001.tpx.000 -q /data/qmap.hdf \
  --bin-time-s 1e-6 -o /output -v

# one chip, raw files
boost_corr -t Multitau -i 0 -r /data/sample_r00001_TOP.bin -q /data/qmap.hdf \
  --bin-time-s 1e-6 -o /output -v

# event correlator (ACF + neighbour CCF) instead of multitau
boost_corr -i 0 -r /data/sample_r00001.tpx.000 -q /data/qmap.hdf \
  --bin-time-s 1e-6 --signal-spill h -o /output -v
```

`--bin-time-s` is the width of a frame (default 1 µs). The frames start at the first
hit of the acquisition, with one time axis for all chips; the last, partial frame is
left out.

### Reader options

Defaults: hits with a saturated time-over-threshold or an invalid fine-time code are
left out, as are the known bad pixels of each detector; tempus data also gets a
time-over-threshold cut of 3.125 to 100 ns. To change them, pass a JSON (or YAML) file
with `--run-config-path`:

```json
{
  "tot_range_ns": [3.125, 100],
  "drop_pixels": [[222, 511], [220, 0]],
  "drop_saturated_tot": true,
  "drop_bad_uft": true,
  "recover_head": true
}
```

`tot_range_ns: null` turns the time-over-threshold cut off; `drop_pixels` is a list of
`[x, y]` on the chip; `recover_head: false` leaves out the tempus hits written before
the first heartbeat of the capture. Other keys in the file are ignored with a warning.

## GPU Scheduling

For automatic GPU selection on multi-GPU systems:

```bash
boost_corr -i -2 -r data.h5 -q qmap.h5
```

This will automatically select an available GPU with sufficient memory.

## Performance Tips

1. **Use GPU**: GPU acceleration provides 10-100x speedup over CPU
2. **Batch Processing**: Use frame averaging (`-a`) to reduce memory usage
3. **Frame Stride**: Use stride (`-f`) to skip frames for faster processing
4. **Memory**: Monitor GPU memory usage for large datasets

## Supported Data Formats

- **HDF5**: Standard XPCS HDF5 format (`.h5`, `.hdf`, `.hdf5`)
- **IMM**: APS 8-ID-I IMM format (`.imm`)
- **Rigaku**: Rigaku detector format (`.bin`, `.bin.000`)
- **Timepix4**: raw files of the Timepix4 detectors: aeon750k (`.tpx.000`, `.tpx.001`, `.tpx.002`), single-chip `.tpx`, and tempus (`_TOP.bin` + `_BOT.bin`)
  - One- and three-chip detectors, read by the same code
  - Configurable time binning for photon-counting data
  - Automatic sparse-to-dense conversion with bfloat16 optimization

## Output Files

Results are saved in the specified output directory:

## Citation

If you use boost-corr in your research, please cite:

```bibtex
@software{boost_corr,
  author = {Chu, Miaoqi},
  title = {boost-corr: High-performance XPCS correlation analysis},
  url = {https://github.com/AdvancedPhotonSource/boost_corr},
  year = {2022}
}
```

## License

Copyright (c) 2026, UChicago Argonne, LLC. All rights reserved.

This software is distributed under a 3-clause BSD license. See [LICENSE](LICENSE) for details.

## Credits

This package was developed at Argonne National Laboratory for the Advanced Photon Source.

## Support

- **Issues**: [GitHub Issues](https://github.com/AdvancedPhotonSource/boost_corr/issues)
- **Documentation**: [Read the Docs](https://boost-corr.readthedocs.io) (coming soon)
- **Contact**: mqichu@anl.gov
