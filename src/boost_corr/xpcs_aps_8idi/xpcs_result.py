import glob
import logging
import os
import shutil
import traceback
import h5py

import boost_corr.xpcs_aps_8idi.exceptions as exc
from .append_metadata_qmap import append_metadata_qmap
from .hdf_reader import put_results_in_hdf5

logger = logging.getLogger(__name__)


def is_metadata(fname: str):
    if not os.path.isfile(fname):
        return False, None

    with h5py.File(fname, "r") as f:
        if "/entry/schema_version" in f:
            return True, "nexus"

    return False, None


def get_metadata(meta_dir: str):
    meta_fnames = glob.glob(meta_dir + "/*_metadata.hdf")
    if len(meta_fnames) >= 1:
        for f in meta_fnames:
            is_meta, meta_type = is_metadata(f)
            if is_meta:
                return f, meta_type
    raise exc.MetadataError(f"no metadata file found in [{meta_dir}]")


def check_metadata(raw_fname: str, meta_fname: str = None):
    """Raise MetadataError early if metadata cannot be resolved for raw_fname."""
    if meta_fname is not None:
        if not os.path.isfile(meta_fname):
            raise exc.MetadataError(f"metadata file not found: {meta_fname}")
        is_meta, _ = is_metadata(meta_fname)
        if not is_meta:
            raise exc.MetadataError(f"not a valid metadata file: {meta_fname}")
    else:
        meta_dir = os.path.dirname(os.path.abspath(raw_fname))
        get_metadata(meta_dir)  # raises MetadataError if not found


def create_unique_file(
    output_dir: str,
    raw_fname: str,
    overwrite: bool = False,
    prefix: str = None,
    suffix: str = None,
) -> str:
    """
    Create a unique filename for an HDF file, avoiding overwriting existing files.

    This function generates a unique filename based on the input parameters. It ensures
    the file has an .hdf extension, incorporates the analysis type if specified, and
    avoids overwriting existing files by appending a number to the filename if necessary.

    Args:
        output_dir (str): The directory where the file will be created.
        raw_fname (str): The base filename to use.
        analysis_type (Optional[str], optional): The type of analysis, if 'Twotime' is
            specified, '_Twotime' will be added to the filename. Defaults to None.
        overwrite (bool, optional): If True, allows overwriting existing files.
            Defaults to False.

    Returns:
        str: A unique filename (including path) that can be used to create a new file
             without overwriting existing files, unless overwrite is True.

    Examples:
        >>> create_unique_file('/output', 'data.txt')
        '/output/data.hdf'
        >>> create_unique_file('/output', 'data.hdf', analysis_type='Twotime')
        '/output/data_Twotime.hdf'
        >>> create_unique_file('/output', 'data.hdf', overwrite=False)
        '/output/data_01.hdf'  # if 'data.hdf' already exists
    """
    # Create the base filename
    base_fname = os.path.basename(raw_fname)

    # Ensure the filename has the .hdf extension
    name, _ = os.path.splitext(base_fname)
    # further strip .tpx or .hdf or .bin if present in rigaku/timepix datasets
    if name.endswith(".tpx") or name.endswith(".hdf") or name.endswith(".bin"):
        name = name[:-4]
    # a raw tempus acquisition is <name>_TOP.bin + <name>_BOT.bin; the result is
    # of both, whichever of the two was given
    if base_fname.endswith(("_TOP.bin", "_BOT.bin")):
        name = name[:-4]
    name = name.rstrip("_metadata")

    if prefix:
        name = f"{prefix.rstrip('_')}_{name}"
    if suffix:
        name = f"{name}_{suffix.lstrip('_')}"

    base_fname = name + "_results.hdf"

    # Create the full path
    fname = os.path.join(output_dir, base_fname)

    # If overwrite is True, return the filename as is
    if overwrite or not os.path.isfile(fname):
        return fname

    # If the file exists and overwrite is False, create a unique filename
    name, ext = os.path.splitext(fname)
    counter: int = 1
    while True:
        new_fname = f"{name}_{counter}{ext}"
        if not os.path.isfile(new_fname):
            return new_fname
        counter += 1


class XpcsResult:
    def __init__(
        self,
        raw_fname=None,
        qmap_fname=None,
        output_dir=None,
        meta_fname=None,
        overwrite=False,
        multitau_config=None,
        twotime_config=None,
        event_config=None,
        prefix=None,
        suffix=None,
    ) -> None:
        # dirname(FILES_IN_CURRENT_FOLDER) gives empty string
        if meta_fname is None:
            meta_dir = os.path.dirname(os.path.abspath(raw_fname))
            meta_fname, meta_ftype = get_metadata(meta_dir)
            source = "found next to the raw file"
        else:
            assert os.path.isfile(meta_fname), f"metadata file {meta_fname} does not exist"
            is_meta, meta_ftype = is_metadata(meta_fname)
            if not is_meta:
                raise TypeError(f"metadata file {meta_fname} is not a valid metadata file")
            source = "given by the user"

        logger.info(f"metadata: {meta_fname} ({meta_ftype}, {source})")

        self.meta_fname = meta_fname
        self.raw_fname = raw_fname
        self.qmap_fname = qmap_fname
        self.output_dir = output_dir
        self.overwrite = overwrite
        self.fname = None
        self.G2_fname = None
        self.fname_temp = None
        self.G2_fname_temp = None
        self.success = True
        self.prefix = prefix
        self.suffix = suffix
        self.analysis_config = {
            "rawdata_path": os.path.abspath(raw_fname),
            "multitau_config": multitau_config or {},
            "twotime_config": twotime_config or {},
            "event_config": event_config or {},
        }

    def __enter__(self):
        """
        Perform setup when entering the context manager.
        """
        self.fname = create_unique_file(
            self.output_dir,
            self.raw_fname,
            overwrite=self.overwrite,
            prefix=self.prefix,
            suffix=self.suffix,
        )
        self.G2_fname = os.path.splitext(self.fname)[0] + "_G2.hdf"
        self.fname_temp = self.fname + ".temp"
        self.G2_fname_temp = self.G2_fname + ".temp"

        if not os.path.isdir(self.output_dir):
            os.makedirs(self.output_dir)
        try:
            append_metadata_qmap(self.fname_temp, self.meta_fname, self.qmap_fname)
            self.append(self.analysis_config)
        except Exception:
            # __exit__ is not called when __enter__ fails
            self.success = False
            self.remove_temporary_files()
            raise
        return self

    def append(self, result_dict):
        """
        Save the provided result_dict to the temporary files.
        """
        try:
            if "G2" in result_dict:
                self.append_and_link_G2(result_dict["G2"])
                del result_dict["G2"]
            put_results_in_hdf5(self.fname_temp, result_dict)
        except Exception:
            traceback.print_exc()
            self.success = False
            raise
        else:
            self.success = True and self.success

    def correct_t0_for_timepix4(self, t0):
        """
        Correct the t0 value in the multitau configuration for Timepix4 data.
        """
        logger.info(f"Correcting t0 for Timepix4 data. {t0=} s")
        with h5py.File(self.fname_temp, "r+") as f:
            if "/entry/instrument/detector_1/frame_time" in f:
                del f["/entry/instrument/detector_1/frame_time"]
            f["/entry/instrument/detector_1/frame_time"] = t0

    def append_and_link_G2(self, G2_dict):
        """
        append the provided result_dict to the temporary files.
        """
        try:
            put_results_in_hdf5(self.G2_fname_temp, {"G2IPIF": G2_dict}, mode="raw")
            # Create a link for the main file
            with h5py.File(self.fname_temp, "r+") as f:
                relative_path = os.path.basename(self.G2_fname)
                f["/xpcs/multitau/unnormalized_g2"] = h5py.ExternalLink(
                    relative_path, "/G2IPIF"
                )
        except Exception:
            traceback.print_exc()
            self.success = False
            raise
        else:
            self.success = True and self.success

    def remove_temporary_files(self):
        for temp_file in [self.fname_temp, self.G2_fname_temp]:
            if os.path.exists(temp_file):
                os.remove(temp_file)
                logger.info(f"temporary file removed: {temp_file}")

    def __exit__(self, exc_type, exc_value, traceback_obj):
        """
        Exit the context manager, finalizing the temporary files. A file whose
        results did not all arrive is not kept: an exception raised while the
        results were computed (they are computed as they are appended) is as
        much a failure as one raised by append, and is passed on.
        """
        if exc_type is not None:
            self.success = False

        if self.success:
            try:
                if os.path.isfile(self.fname_temp):
                    shutil.move(self.fname_temp, self.fname)
                if os.path.isfile(self.G2_fname_temp):
                    shutil.move(self.G2_fname_temp, self.G2_fname)
            except Exception:
                traceback.print_exc()
                logger.error("failed to rename the result files")
                self.success = False
                raise

        # try to clean up regardless of success
        self.remove_temporary_files()

        if self.success:
            logger.info(f"result saved: {self.fname}")
        else:
            logger.error(f"result not saved: {self.fname}")
        # never suppress the exception of the with block
        return False


if __name__ == "__main__":
    pass
