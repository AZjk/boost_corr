"""Reading the two-time results of a result file, whatever form a bin is in.

The group ``/xpcs/twotime`` has the attribute ``schema_version``; a file
without it is version 1.

Version 1
    ``correlation_map/c2_NNNNN``, (frames, frames) float32: the upper triangle
    of c2 of every processed bin (zeros below the diagonal), numbered from 1 in
    the order of ``processed_bins``. lzf, one chunk.

Version 2
    Compressed with zstd from hdf5plugin, in chunks of 256 rows. This module
    registers the filters of hdf5plugin when it is imported. Elsewhere
    ``import hdf5plugin`` before the file is opened, and where
    HDF5_PLUGIN_PATH names other plugins,
    ``hdf5plugin.register("zstd", force=True)``. Every processed bin is in
    the form ``stored_form`` names for it:

    ``c2``
        ``correlation_map/c2_NNNNN`` as in version 1. With the attribute
        ``significant_bits`` (8: ``--c2-storage upper-triangle-bfloat16``) its
        values were rounded to that many significant bits; without it they
        are as they were computed.
    ``raw_dense``
        ``bins/NNNNN/dense``, (frames, pixels): the photon counts of the bin,
        in the narrowest integers that hold them.
    ``raw_sparse``
        ``bins/NNNNN/indptr``, ``indices``, ``data``: the same counts as CSR
        by frame, ``scipy.sparse.csr_matrix((data, indices, indptr))``.

    With the counts come ``bins/NNNNN/smooth_group``, (pixels,): the pixels
    with the same number were divided by their average, frame by frame, before
    they were correlated (0: not smoothed); and ``bins/NNNNN/pixel``, the
    detector pixel (row-major index) of every column. c2 is formed from them
    as the correlator formed it (``c2_of``).

    A bin stored by its counts has a preview, ``preview/c2_NNNNN``: c2
    averaged over blocks of frames, at most 1024 blocks a side, its upper
    triangle (zeros below the diagonal) as for c2.
    ``preview_frame_edges`` has the first frame of every block and the number
    of frames at the end: block m is the frames edges[m] to edges[m + 1] - 1,
    so the centre of a pixel of the preview is at their middle. The blocks on
    the diagonal are averaged without their t1 = t2 elements; the diagonal
    needs no correction.

    ``candidate_bytes``, (bins, forms) in the order of ``candidate_forms``, has
    the estimated bytes the choice was made by (NaN: not estimated, as c2 of
    a bin whose counts take less than half of the float32 triangle), and
    ``nonzero_fraction``, ``mean_count``, ``max_count`` what was measured of
    the bin.

``normalized_g2`` and ``normalized_g2_segments`` are the same in both.

    with h5py.File(fname, "r") as f:
        for number, dq in bins_of(f):
            if form_of(f, number) == "c2":
                c2 = c2_of(f, number)
            else:
                preview, edges = preview_of(f, number)
"""

import numpy as np

from boost_corr.correlator.storage import own_filters

# the zstd and bitshuffle filters of hdf5plugin, whatever HDF5_PLUGIN_PATH names
own_filters()

TWOTIME = "/xpcs/twotime"
# the versions this module reads
KNOWN_VERSIONS = (1, 2)


def schema_version(f):
    """the schema version of the two-time results of an open file"""
    version = int(f[TWOTIME].attrs.get("schema_version", 1))
    if version not in KNOWN_VERSIONS:
        raise ValueError(
            f"{f.filename}: two-time schema version {version} is not one of "
            f"{KNOWN_VERSIONS}; a newer boost_corr wrote this file"
        )
    return version


def bins_of(f):
    """(number, dq) of every processed bin: the number of its datasets, from
    00001, and the dynamic q bin it is"""
    dq_idx = np.asarray(f[f"{TWOTIME}/processed_bins"][()]).reshape(-1)
    return [(f"{n + 1:05d}", int(dq)) for n, dq in enumerate(dq_idx)]


def forms_of(f):
    """the form of every processed bin, in the order of bins_of"""
    if schema_version(f) == 1 or f"{TWOTIME}/stored_form" not in f:
        return ["c2"] * len(bins_of(f))
    return [v.decode() for v in f[f"{TWOTIME}/stored_form"][()]]


def form_of(f, number):
    return forms_of(f)[int(number) - 1]


def counts_of(f, number, frames=None):
    """the photon counts of a bin stored by them, (frames, pixels); None for
    a bin that is stored as c2. frames: a slice of the frames to read"""
    group = f.get(f"{TWOTIME}/bins/{number}")
    if group is None:
        return None
    frames = slice(None) if frames is None else frames
    if "dense" in group:
        return group["dense"][frames]
    indptr = group["indptr"][()].astype(np.int64)
    pixels = group["smooth_group"].shape[0]
    first, last, _ = frames.indices(indptr.shape[0] - 1)
    lo, hi = int(indptr[first]), int(indptr[last])
    data = group["data"][lo:hi]
    counts = np.zeros((last - first, pixels), dtype=data.dtype)
    frame = np.repeat(np.arange(last - first), np.diff(indptr[first : last + 1]))
    counts[frame, group["indices"][lo:hi].astype(np.int64)] = data
    return counts


def pixels_of(f, number):
    """the detector pixel (row-major index) of every column of counts_of"""
    path = f"{TWOTIME}/bins/{number}/pixel"
    return f[path][()].astype(np.int64) if path in f else None


def normalize(counts, smooth_group):
    """
    The intensities X of a bin, (frames, pixels) float64, with c2 = X X^T, as
    the correlator forms them: the pixels of a smoothing group divided by
    their average, frame by frame (a frame without signal left alone), then
    every frame scaled by sqrt(pixels) over its sum.
    """
    X = np.asarray(counts, dtype=np.float64)
    groups = np.asarray(smooth_group)
    for group in np.unique(groups[groups > 0]):
        columns = groups == group
        average = X[:, columns].mean(axis=1, keepdims=True)
        average[average <= 0] = 1
        X[:, columns] /= average
    total = X.sum(axis=1, keepdims=True)
    total[total <= 0] = 1
    X *= np.sqrt(X.shape[1]) / total
    return X


def series_of(f, number):
    """X of a bin stored by its counts, with c2 = X X^T; None otherwise"""
    counts = counts_of(f, number)
    if counts is None:
        return None
    return normalize(counts, f[f"{TWOTIME}/bins/{number}/smooth_group"][()])


def mirrored(upper):
    """the symmetric matrix of an upper triangle with zeros below it"""
    full = upper + upper.T
    full[np.diag_indices_from(full)] = np.diagonal(upper)
    return full


def c2_of(f, number, rows=None):
    """
    c2 of a bin, (frames, frames) float32 and symmetric, from its triangle or
    from its counts; or the rows of it a slice names, (rows, frames). c2 from
    the counts takes frames squared: the preview is there for a long run.
    """
    schema_version(f)
    path = f"{TWOTIME}/correlation_map/c2_{number}"
    if path in f:
        full = mirrored(f[path][()])
        return full if rows is None else full[rows]
    X = series_of(f, number)
    if X is None:
        raise KeyError(f"bin {number} has neither c2 nor counts in {f.filename}")
    left = X if rows is None else X[rows]
    return (left @ X.T).astype(np.float32)


def frame_edges_of(f):
    """the frame edges of the blocks of the previews, or None"""
    path = f"{TWOTIME}/preview_frame_edges"
    return f[path][()] if path in f else None


def preview_of(f, number):
    """(preview, frame edges) of a bin stored by its counts: c2 averaged
    over the blocks of frames the edges bound, symmetric; (None, None)
    otherwise"""
    path = f"{TWOTIME}/preview/c2_{number}"
    if path not in f:
        return None, None
    return mirrored(f[path][()]), frame_edges_of(f)
