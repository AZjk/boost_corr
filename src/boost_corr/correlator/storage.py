"""How an array of the results is stored in the HDF5 file: its filter and
chunks, the narrowest integers that hold it, and the bytes it will take.

The filter is zstd from hdf5plugin, alone or after the byte shuffle of HDF5;
a reader needs that plugin too: ``own_filters()``, or ``import hdf5plugin``
before the file is opened where HDF5_PLUGIN_PATH is not set.
"""

from functools import lru_cache

import h5py
import numpy as np

# rows of a chunk in the file: this many rows are read without the rest
CHUNK_ROWS = 256
# elements of a chunk of a one-dimensional array
CHUNK_ELEMENTS = 2**20

ZSTD = "zstd"
ZSTD_SHUFFLE = "zstd_shuffle"


@lru_cache(maxsize=None)
def own_filters():
    """
    hdf5plugin, with its zstd and bitshuffle filters registered in this
    process, whatever HDF5_PLUGIN_PATH names. Where that path has the filters
    already, importing hdf5plugin registers nothing and HDF5 loads them from
    the path when they are used, and a filter loaded so is not always the
    one of hdf5plugin: a bitshuffle filter from the path of hdf5plugin itself
    (the launchers set it) reads but cannot create a dataset, and one from
    another set of plugins (the MATLAB ones of a beamline account) may be too
    old to read a file. Nothing is written with bitshuffle here; it is
    registered for the files that were, and for the raw data.
    """
    import hdf5plugin

    if not hdf5plugin.register(("bshuf", "zstd"), force=True):
        raise RuntimeError("the zstd and bitshuffle filters of hdf5plugin could not be registered")
    return hdf5plugin


def filter_kwargs(name):
    """the h5py arguments of a filter: zstd at level 3, alone or after the
    byte shuffle (values wider than a byte)"""
    hdf5plugin = own_filters()

    if name == ZSTD:
        return dict(hdf5plugin.Zstd(clevel=3))
    if name == ZSTD_SHUFFLE:
        return dict(shuffle=True, **hdf5plugin.Zstd(clevel=3))
    raise ValueError(f"unknown filter {name!r}")


def filter_of(dtype):
    """the filter of an array of this dtype: the byte shuffle first, but for
    single bytes, which it leaves as they are"""
    return ZSTD if np.dtype(dtype).itemsize == 1 else ZSTD_SHUFFLE


def chunks_of(shape):
    if len(shape) == 1:
        return (min(CHUNK_ELEMENTS, shape[0]),)
    return (min(CHUNK_ROWS, shape[0]),) + tuple(shape[1:])


class Stored:
    """an array of the results, the filter it is stored with and the
    attributes of its dataset"""

    def __init__(self, data, filter=ZSTD, attrs=None):
        self.data = np.ascontiguousarray(data)
        self.filter = filter
        self.attrs = attrs or {}

    def write(self, group, path):
        data = self.data
        if data.size == 0:
            dset = group.create_dataset(path, data=data)
        else:
            dset = group.create_dataset(
                path, data=data, chunks=chunks_of(data.shape), **filter_kwargs(self.filter)
            )
        dset.attrs.update(self.attrs)
        return dset


class RowBlocks:
    """
    A (rows, ...) array of the results that comes a block of rows at a time,
    so that neither the device nor the host holds all of it: ``blocks`` yields
    the rows in order.
    """

    def __init__(self, shape, dtype, blocks, filter=ZSTD):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.blocks = blocks
        self.filter = filter

    def write(self, group, path):
        dset = group.create_dataset(
            path, shape=self.shape, dtype=self.dtype, chunks=chunks_of(self.shape),
            **filter_kwargs(self.filter)
        )
        row = 0
        for block in self.blocks:
            dset[row : row + block.shape[0]] = block
            row += block.shape[0]
        if row != self.shape[0]:
            raise ValueError(f"{path}: {row} rows were written, {self.shape[0]} expected")
        return dset


def integer_dtype(high, low=0):
    """the narrowest integer dtype that holds the values from low to high"""
    ladder = (np.uint8, np.uint16, np.uint32, np.uint64)
    if low < 0:
        ladder = (np.int8, np.int16, np.int32, np.int64)
    for dtype in ladder:
        info = np.iinfo(dtype)
        if info.min <= low and high <= info.max:
            return np.dtype(dtype)
    raise OverflowError(f"no integer dtype holds {low} to {high}")


def narrow_integers(array):
    """an integer array in the narrowest dtype that holds its values"""
    array = np.asarray(array)
    if array.dtype.kind not in "iu" or array.size == 0:
        return array
    return array.astype(integer_dtype(int(array.max()), int(array.min())))


def stored_bytes(arrays):
    """
    The bytes the arrays take in the file: {name: (array, filter)} written to
    an HDF5 file in memory with the chunks and the filter of the real one.
    """
    total = 0
    with h5py.File(f"stored-bytes-{id(arrays)}", "w", driver="core", backing_store=False) as f:
        for name, (array, filter) in arrays.items():
            dset = Stored(array, filter).write(f, name)
            total += dset.id.get_storage_size()
    return total
