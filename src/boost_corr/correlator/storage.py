"""How an array of the results is stored in the HDF5 file: its filter and
chunks, the narrowest integers that hold it, and the bytes it will take.

The filter is zstd from hdf5plugin, alone or after the byte shuffle of HDF5;
a reader needs that plugin too: ``own_filters()``, or ``import hdf5plugin``
before the file is opened where HDF5_PLUGIN_PATH is not set.

HDF5 runs its filters in one thread, and zstd of the photon counts of a long
run was most of the time the results took. The chunks are compressed here
instead, several at a time, with the zstd library hdf5plugin bundles (called
through ctypes, which releases the GIL), and written as they are
(``write_direct_chunk``). The bytes are those the filters would have written,
and a reader sees no difference.
"""

import ctypes
import glob
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import h5py
import numpy as np

logger = logging.getLogger(__name__)

# rows of a chunk in the file: this many rows are read without the rest
CHUNK_ROWS = 256
# elements of a chunk of a one-dimensional array
CHUNK_ELEMENTS = 2**20

ZSTD = "zstd"
ZSTD_SHUFFLE = "zstd_shuffle"
ZSTD_LEVEL = 3
# the chunks compressed at a time
COMPRESS_THREADS = min(16, os.cpu_count() or 1)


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
        return dict(hdf5plugin.Zstd(clevel=ZSTD_LEVEL))
    if name == ZSTD_SHUFFLE:
        return dict(shuffle=True, **hdf5plugin.Zstd(clevel=ZSTD_LEVEL))
    raise ValueError(f"unknown filter {name!r}")


@lru_cache(maxsize=None)
def zstd_library():
    """the zstd library bundled in hdf5plugin, the one its filter calls; or
    None, and HDF5 runs the filters itself"""
    try:
        path = glob.glob(os.path.join(own_filters().PLUGIN_PATH, "libh5zstd.*"))[0]
        lib = ctypes.CDLL(path)
        # size_t ZSTD_compress(void* dst, size_t capacity, const void* src, size_t size, int level)
        lib.ZSTD_compress.restype = ctypes.c_size_t
        lib.ZSTD_compress.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        ]
        lib.ZSTD_compressBound.restype = ctypes.c_size_t
        lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        return lib
    except (AttributeError, IndexError, OSError) as e:
        logger.info(f"zstd library is not usable, HDF5 compresses the chunks itself: {e}")
        return None


@lru_cache(maxsize=None)
def compress_pool():
    return ThreadPoolExecutor(COMPRESS_THREADS, thread_name_prefix="zstd")


def encode_chunk(chunk, filter):
    """the bytes of a whole chunk as the filters of the dataset store it:
    the byte shuffle of HDF5 (byte 0 of every value, then byte 1, ...) for
    ZSTD_SHUFFLE, then one zstd frame"""
    lib = zstd_library()
    chunk = np.ascontiguousarray(chunk)
    itemsize = chunk.dtype.itemsize
    if filter == ZSTD_SHUFFLE and itemsize > 1:
        chunk = np.ascontiguousarray(chunk.reshape(-1).view(np.uint8).reshape(-1, itemsize).T)
    elif filter not in (ZSTD, ZSTD_SHUFFLE):
        raise ValueError(f"unknown filter {filter!r}")
    out = np.empty(lib.ZSTD_compressBound(chunk.nbytes), dtype=np.uint8)
    size = lib.ZSTD_compress(out.ctypes.data, out.size, chunk.ctypes.data, chunk.nbytes, ZSTD_LEVEL)
    if lib.ZSTD_isError(size):
        raise RuntimeError(f"zstd failed to compress a chunk of {chunk.nbytes} bytes")
    return out[:size].tobytes()


def whole_chunks(data, chunks):
    """the chunks of an array along its first axis; the last one filled up
    with zeros, as HDF5 stores every chunk whole"""
    rows = chunks[0]
    for start in range(0, data.shape[0], rows):
        chunk = data[start : start + rows]
        if chunk.shape[0] < rows:
            whole = np.zeros((rows,) + data.shape[1:], dtype=data.dtype)
            whole[: chunk.shape[0]] = chunk
            chunk = whole
        yield chunk


def encoded_chunks(data, filter, chunks=None):
    """the stored bytes of every chunk of an array, in order; several chunks
    are compressed at a time. chunks: the chunk shape of the dataset the
    rows go to, when they are not all of it."""
    chunks = list(whole_chunks(data, chunks_of(data.shape) if chunks is None else chunks))
    if len(chunks) == 1:
        return [encode_chunk(chunks[0], filter)]
    return compress_pool().map(lambda chunk: encode_chunk(chunk, filter), chunks)


def write_rows(dset, row, data, filter):
    """Write the rows of a dataset from ``row`` on. Whole chunks are
    compressed here and written as they are; without the zstd library, or for
    rows that do not begin and end with a chunk, HDF5 does it."""
    rows = dset.chunks[0]
    end = row + data.shape[0]
    aligned = row % rows == 0 and (end % rows == 0 or end == dset.shape[0])
    if zstd_library() is None or not aligned:
        dset[row:end] = data
        return
    tail = (0,) * (dset.ndim - 1)
    for n, encoded in enumerate(encoded_chunks(data, filter, dset.chunks)):
        dset.id.write_direct_chunk((row + n * rows,) + tail, encoded)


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
                path, shape=data.shape, dtype=data.dtype, chunks=chunks_of(data.shape),
                **filter_kwargs(self.filter)
            )
            write_rows(dset, 0, data, self.filter)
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
            write_rows(dset, row, block, self.filter)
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
    The bytes the arrays take in the file: {name: (array, filter)}, with the
    chunks and the filter of the file.
    """
    if zstd_library() is not None:
        return sum(
            len(encoded)
            for array, filter in arrays.values()
            if np.size(array)
            for encoded in encoded_chunks(np.ascontiguousarray(array), filter)
        )
    # written to an HDF5 file in memory
    total = 0
    with h5py.File(f"stored-bytes-{id(arrays)}", "w", driver="core", backing_store=False) as f:
        for name, (array, filter) in arrays.items():
            dset = Stored(array, filter).write(f, name)
            total += dset.id.get_storage_size()
    return total
