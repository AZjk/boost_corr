"""Correlation solver and helpers for APS 8-ID-I XPCS data."""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

import torch

import boost_corr.xpcs_aps_8idi.exceptions as exc
from boost_corr import __version__ as boost_corr_version
from boost_corr import log_timer

from ...correlator.base import process_frames
from ...correlator.event import EventCorrelator
from ...correlator.multitau import MultitauCorrelator
from ...correlator.twotime import TwotimeCorrelator
from ...devices import get_device
from ..dataset import create_dataset
from ..dataset.utils import is_timepix4_raw
from ..xpcs_qpartitionmap import XpcsQPartitionMap
from ..xpcs_result import XpcsResult, check_metadata

logger = logging.getLogger(__name__)


# Keys surfaced in exception notes when a single job fails inside a batch.
# Callers add analysis-specific keys via attach_debug_note(extra_keys=...).
_BASE_DEBUG_KEYS = frozenset(
    {
        "raw",
        "qmap",
        "output",
        "meta_fname",
        "gpu_id",
        "begin_frame",
        "end_frame",
        "avg_frame",
        "stride_frame",
    }
)


def create_qpm(qmap, device, crop_ratio_threshold):
    try:
        return XpcsQPartitionMap(
            qmap,
            device=device,
            crop_ratio_threshold=crop_ratio_threshold,
        )
    except Exception as e:
        raise exc.QMapError from e


def empty_gpu_cache(device: str):
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device.startswith("xpu"):
        torch.xpu.empty_cache()


def load_raw_list(raw):
    """Return raw as a flat list of file paths.

    If the input is a single .txt file, read paths from it (one per non-empty line).
    """
    if len(raw) == 1 and raw[0].endswith(".txt"):
        logger.info(f"raw input is a text file, loading raw file list from {raw[0]}")
        with open(raw[0], "r") as f:
            raw = [line.strip() for line in f if line.strip()]
    return raw


def attach_debug_note(e, analysis_kwargs, raw_fname, extra_keys=()):
    """Attach an analysis_kwargs note to e for batch-failure diagnostics."""
    keys = _BASE_DEBUG_KEYS | set(extra_keys)
    debug_info = {k: analysis_kwargs[k] for k in keys if k in analysis_kwargs}
    debug_info["raw"] = raw_fname
    e.add_note(f"analysis_kwargs: {debug_info}")


def prepare_correlator(existing, dset):
    """Reset and return existing correlator if shapes match dset; else return None.

    When None is returned the caller must rebind its reference (dropping the old object)
    and call empty_gpu_cache before allocating a new correlator, so the old VRAM is
    fully released before the new allocation begins.
    """
    if existing is None:
        return None
    if existing.frame_num != dset.frame_num or existing.det_size != dset.det_size:
        logger.info("freeing existing correlator to reclaim VRAM")
        return None
    logger.info("reusing existing correlator; resetting state")
    existing.reset()
    return existing


def prepare_correlators(existing, dset):
    """prepare_correlator for the correlators of a job: all are reused, or none."""
    if existing is None:
        return None
    if any(prepare_correlator(correlator, dset) is None for correlator in existing):
        return None
    return existing


def run_correlation(
    correlators, dset, verbose, use_loader, num_loaders, post_kwargs=None
):
    """Run process_dataset + post_process with timing/error wrapping.

    The frames are read once, whatever the number of correlators; post_kwargs
    has the post_process kwargs of each.
    """
    if post_kwargs is None:
        post_kwargs = [{}] * len(correlators)
    t_start = time.perf_counter()
    try:
        if len(correlators) == 1:
            correlators[0].process_dataset(
                dset, verbose=verbose, use_loader=use_loader, num_workers=num_loaders
            )
        else:
            process_frames(
                dset, correlators, correlators[0].device, verbose, use_loader, num_loaders
            )
        for correlator, kwargs in zip(correlators, post_kwargs):
            correlator.post_process(**kwargs)
    except Exception as e:
        raise exc.ProcessingError from e
    t_diff = time.perf_counter() - t_start
    logger.info(
        f"correlation: {dset.frame_num} frames in {t_diff:.3f}s, "
        f"{dset.frame_num / t_diff:.0f} frames/s"
    )


def write_results(correlator, qpm, write, label, verbose=False, **opts):
    """
    Let a correlator compute its results and hand each to ``write`` as it
    comes; twotime computes c2 of a bin and writes it before the next one.
    """
    t_start = time.perf_counter()
    try:
        correlator.write_results(write, qpm, verbose=verbose, **opts)
    except exc.ResultSavingError:
        raise
    except Exception as e:
        raise exc.PostProcessingError from e
    logger.info(f"{label} results: {time.perf_counter() - t_start:.3f}s")


def save_result(result_kwargs, produce, label, post_save=None, t_start=None):
    """
    Open the result file and call ``produce(write)``, which computes the
    results and writes each with ``write``. post_save runs after the last
    one, before the file is closed. A failure leaves no file.
    """
    try:
        with XpcsResult(**result_kwargs) as result_file:

            def write(payload):
                try:
                    result_file.append(payload)
                except Exception as e:
                    raise exc.ResultSavingError from e

            produce(write)
            if post_save is not None:
                post_save(result_file)
        elapsed = (
            f" in {time.perf_counter() - t_start:.3f}s" if t_start is not None else ""
        )
        logger.info(f"{label} analysis finished{elapsed}")
        return result_file.fname
    except (exc.PostProcessingError, exc.ResultSavingError):
        raise
    except Exception as e:
        raise exc.ResultSavingError from e


def run_jobs(
    jobs,
    analyses,
    *,
    qpm,
    device,
    result_kwargs_extras,
    save_results,
    meta_fname,
    num_loaders,
    verbose,
):
    """Run the per-job correlation loop used by solve_correlation.

    analyses: what to compute from each job, as _build_analysis returns it.
    With several of them, the frames of a job are read once for all the
    correlators, and the results go to the same file.
    """
    single_job = len(jobs) == 1
    n_jobs = len(jobs)
    label = "+".join(a["label"] for a in analyses)
    correlators = None
    failed_jobs = []

    for job_idx, (raw_fname, dset_kwargs, _suffix) in enumerate(jobs, start=1):
        t_job_start = time.perf_counter()
        log_timer.reset()
        dset = None
        try:
            check_metadata(raw_fname, meta_fname)
            dset, use_loader = create_dataset(raw_fname, **dset_kwargs)
            # a dataset that can be laid out on more than one canvas (a single
            # Timepix4 chip on a padded 512 x 1024 qmap) takes the one of the qmap
            if hasattr(dset, "match_det_size"):
                dset.match_det_size(qpm.det_size)
            if tuple(dset.det_size) != tuple(qpm.det_size):
                raise exc.QMapError(
                    f"qmap shape {tuple(qpm.det_size)} does not match the "
                    f"detector shape {tuple(dset.det_size)}"
                )
            correlators = prepare_correlators(correlators, dset)
            if correlators is None:
                empty_gpu_cache(device)
                try:
                    correlators = [a["correlator_factory"](dset) for a in analyses]
                except Exception as e:
                    raise exc.CorrelatorError from e

            if verbose:
                dset.describe()
                for correlator in correlators:
                    correlator.describe()

            run_correlation(
                correlators,
                dset,
                verbose,
                use_loader,
                num_loaders,
                post_kwargs=[a["correlation_post_kwargs"] for a in analyses],
            )

            def produce(write, correlators=correlators):
                for correlator, a in zip(correlators, analyses):
                    write_results(
                        correlator, qpm, write, a["label"], verbose, **a["normalize_opts"]
                    )

            result_kwargs = {
                "raw_fname": raw_fname,
                "meta_fname": meta_fname,
                "suffix": _suffix,
                **{a["config_key"]: a["analysis_kwargs"] for a in analyses},
                **result_kwargs_extras,
            }

            if not save_results and single_job:
                # every result in memory at once
                payloads = []
                produce(payloads.append)
                correlators = None  # release VRAM before finally flushes cache
                return result_kwargs, payloads

            def post_save(result_file):
                for a in analyses:
                    if a["save_post_save"] is not None:
                        a["save_post_save"](result_file, dset)

            fname = save_result(
                result_kwargs,
                produce,
                label=label,
                post_save=post_save,
                t_start=t_job_start,
            )
            elapsed = time.perf_counter() - t_job_start
            log_job_status(job_idx, n_jobs, elapsed, f"saved: {fname}")
        except Exception as e:
            extra_keys = set().union(*(a["debug_extra_keys"] for a in analyses))
            attach_debug_note(
                e, analyses[0]["analysis_kwargs"], raw_fname, extra_keys=extra_keys
            )
            if single_job:
                raise
            elapsed = time.perf_counter() - t_job_start
            log_job_status(job_idx, n_jobs, elapsed, f"FAILED: {raw_fname}")
            logger.error(f"job failed for {raw_fname}: {e}", exc_info=True)
            failed_jobs.append(raw_fname)
            correlators = None  # reset: state may be corrupted after a failed job
        finally:
            dset = None
            empty_gpu_cache(device)

    if failed_jobs:
        logger.warning(f"{len(failed_jobs)} job(s) failed: {failed_jobs}")


def log_job_status(job_idx, n_jobs, elapsed, status):
    """Print a timestamped per-job status line for batch runs."""
    ts = datetime.now().strftime("%m-%d %H:%M:%S")
    print(f"[{ts}] [{job_idx}/{n_jobs}] ({elapsed:.1f}s) {status}")


def build_segment_jobs(raw_file, num_segments, begin_frame, suffix, common_dset_kwargs):
    """Return list of (raw_fname, dset_kwargs, suffix) for all segments of one file."""
    assert common_dset_kwargs["stride_frame"] == 1, (
        "multiple segments process only supports stride frame = 1"
    )
    assert common_dset_kwargs["avg_frame"] == 1, (
        "multiple segments process only supports avg frame = 1"
    )
    dset, _ = create_dataset(raw_file, **common_dset_kwargs)
    total_frame_num = dset.frame_num

    # create_dataset may have allocated VRAM for the full dataset, so release before
    # any further work
    dset = None
    empty_gpu_cache(common_dset_kwargs["device"])

    assert total_frame_num % num_segments == 0, (
        "total frame number must be divisible by num_segments"
    )
    segment_frame_num = total_frame_num // num_segments
    assert segment_frame_num >= 1, "segment frame number must be >= 1"

    jobs = []
    suffix_width = len(str(num_segments - 1))
    for n in range(num_segments):
        entry = common_dset_kwargs.copy()
        entry["begin_frame"] = begin_frame + n * segment_frame_num
        entry["end_frame"] = begin_frame + (n + 1) * segment_frame_num
        _suffix = f"segment_{n:0{suffix_width}d}"
        if suffix is not None:
            _suffix = f"{suffix}_{_suffix}"
        jobs.append((raw_file, entry, _suffix))
    return jobs


def build_jobs(raw, num_segments, begin_frame, suffix, common_dset_kwargs, label=""):
    """Build the full job list. Splits each raw file into segments if num_segments > 1.

    Raises ConfigurationError for segments of Timepix4 data: the number of frames
    follows from the first and the last hit, so it does not divide into equal segments.
    """
    if num_segments != 1:
        timepix4 = [f for f in raw if is_timepix4_raw(f)]
        if timepix4:
            raise exc.ConfigurationError(
                f"--num-segments must be 1 for Timepix4 data, got {num_segments} "
                f"for {timepix4[0]}"
                + (f" and {len(timepix4) - 1} more" if len(timepix4) > 1 else "")
                + ". Use --begin-frame and --end-frame for a part of a run."
            )
    if num_segments > 1:
        logger.info(
            f"{label}multi-segment process, num_segments: {num_segments}, num_rawfiles: {len(raw)}"
        )
        jobs = []
        for raw_file in raw:
            jobs.extend(
                build_segment_jobs(
                    raw_file, num_segments, begin_frame, suffix, common_dset_kwargs
                )
            )
        return jobs
    if len(raw) == 1:
        return [(raw[0], common_dset_kwargs, suffix)]
    logger.info(
        f"{label}single segment process for multiple files, num_rawfiles: {len(raw)}"
    )
    return [(raw_fname, common_dset_kwargs.copy(), suffix) for raw_fname in raw]


_CORRELATOR_CLASSES = {
    "Multitau": MultitauCorrelator,
    "Twotime": TwotimeCorrelator,
    "Event": EventCorrelator,
}

_VALID_TYPES = ("Multitau", "Twotime", "Both", "Event")


def _build_analysis(
    analysis_type,
    *,
    qpm,
    device,
    batch_size,
    normalize_frame,
    num_partial_g2,
    max_memory,
    save_G2,
    bin_time_s,
    smooth,
    dq_selection,
    c2_storage,
    c2_full_frames,
    analysis_kwargs,
    scattering=True,
    reserved_memory=None,
):
    """Build the correlator factory and the run_jobs options of an analysis type.

    scattering: False if another analysis of the same job has the scattering.
    reserved_memory: callable(dset) -> GB that the other correlators of the
    job take out of max_memory.
    """
    label = analysis_type.lower()
    CorrelatorClass = _CORRELATOR_CLASSES[analysis_type]
    factory_kwargs = {
        "batch_size": batch_size,
        "normalize_frame": normalize_frame,
        "num_partial_g2": num_partial_g2,
        "max_memory": max_memory,
        "dq_selection": dq_selection,
        "scattering": scattering,
        "c2_storage": c2_storage,
        "c2_full_frames": c2_full_frames,
    }

    def _factory(dset):
        kwargs = dict(factory_kwargs)
        if reserved_memory is not None:
            kwargs["max_memory"] = max_memory - reserved_memory(dset)
        return CorrelatorClass.from_config(qpm, dset, device, **kwargs)

    analysis = {
        "label": label,
        "config_key": f"{label}_config",
        "analysis_kwargs": {**analysis_kwargs, "analysis_type": analysis_type},
        "correlator_factory": _factory,
        "correlation_post_kwargs": {},
        "normalize_opts": {"skip_scattering": not scattering},
        "save_post_save": None,
        "debug_extra_keys": ("num_segments",),
    }

    def _save_bin_width(rf, dset):
        # a frame of Timepix4 data is a time bin; the frame_time of the metadata
        # has nothing to do with its width
        if dset.dataset_type == "Timepix4Dataset":
            rf.correct_t0_for_timepix4(bin_time_s)

    if analysis_type == "Multitau":
        analysis["normalize_opts"]["save_G2"] = save_G2
        analysis["save_post_save"] = _save_bin_width
        analysis["debug_extra_keys"] = ("normalize_frame", "num_segments")
    elif analysis_type == "Twotime":
        analysis["correlation_post_kwargs"] = {"smooth_method": smooth}
        analysis["save_post_save"] = _save_bin_width
    elif analysis_type == "Event":

        def _post_save(rf, dset):
            # EventCorrelator's delay_list/tau is already physically-scaled
            # to nanoseconds (see event.py's post_process: lag = bin_index *
            # bin_width_ns), not a raw frame count -- unlike multitau, whose
            # tau is a frame count multiplied by frame_time downstream
            # (pyXpcsViewer: t_el = tau * frame_time * stride_frame *
            # avg_frame). Reusing correct_t0_for_timepix4's generic
            # frame_time-overwrite mechanism (despite its Timepix4-specific
            # name) to set frame_time=1e-9 s makes that same downstream
            # arithmetic correct for any event-mode source dataset: tau (a
            # plain number of nanoseconds) times 1e-9 s/ns times
            # stride_frame=avg_frame=1 (see the multitau_config alias in
            # EventCorrelator.get_normalized_payloads) yields seconds.
            rf.correct_t0_for_timepix4(1e-9)

        analysis["save_post_save"] = _post_save

    return analysis


def solve_correlation(
    analysis_type: str = "Multitau",
    qmap: Union[str, Path] = None,
    raw: list = None,
    output: str = "cluster_results",
    batch_size: int = 8,
    gpu_id: int = 0,
    verbose: bool = False,
    crop_ratio_threshold: float = 0.5,
    num_loaders: int = 16,
    begin_frame: int = 0,
    end_frame: int = -1,
    avg_frame: int = 1,
    stride_frame: int = 1,
    overwrite: bool = False,
    save_results: bool = True,
    prefix: Optional[str] = None,
    suffix: Optional[str] = None,
    num_segments: int = 1,
    meta_fname: Optional[str] = None,
    signal_spill: Optional[str] = None,
    # multitau-specific
    normalize_frame: bool = False,
    save_G2: bool = False,
    num_partial_g2: int = 0,
    bin_time_s: float = 1e-6,
    max_memory: float = 36.0,
    # twotime-specific
    dq_selection: Optional[Union[str, Path]] = None,
    smooth: str = "sqmap",
    c2_storage: str = "upper-triangle",
    c2_full_frames: int = 2048,
    **kwargs: Any,
) -> None:
    use_event = signal_spill not in (None, "none")
    if use_event and analysis_type in ("Twotime", "Both"):
        raise exc.ConfigurationError(
            f"--signal-spill={signal_spill!r} requires the event correlator, "
            f"which does not support two-time analysis (--type={analysis_type!r})."
        )
    if use_event:
        analysis_type = "Event"
        # EventCorrelator consumes dset.get_events(), which always returns the
        # whole file: none of the frame segmentation/cropping knobs are applied
        # anywhere on this path. Silently ignoring them produced e.g.
        # --num-segments 2 -> two byte-identical full-file outputs, so reject
        # them up front instead.
        _non_default = []
        if num_segments != 1:
            _non_default.append(f"num_segments={num_segments!r}")
        if begin_frame != 0:
            _non_default.append(f"begin_frame={begin_frame!r}")
        if end_frame != -1:
            _non_default.append(f"end_frame={end_frame!r}")
        if avg_frame != 1:
            _non_default.append(f"avg_frame={avg_frame!r}")
        if stride_frame != 1:
            _non_default.append(f"stride_frame={stride_frame!r}")
        if _non_default:
            raise exc.ConfigurationError(
                "The event correlator (--signal-spill != none) does not support "
                f"frame segmentation/cropping, but got: {', '.join(_non_default)}. "
                "Event-mode datasets always use the entire file; remove these flags "
                "or use --signal-spill none for multitau/twotime."
            )
        # analysis_kwargs below is built from locals() and is written verbatim
        # to /xpcs/event/config; drop the scratch list so it does not leak in.
        del _non_default

    if analysis_type not in _VALID_TYPES:
        raise ValueError(
            f"Unknown analysis_type {analysis_type!r}. Expected one of {_VALID_TYPES}"
        )

    log_timer.reset()  # exclude import time from T+ display
    log_level = logging.INFO if verbose else logging.ERROR
    logger.setLevel(log_level)

    analysis_kwargs = {
        k: v for k, v in locals().items() if k not in ("save_results", "kwargs")
    }
    analysis_kwargs["boost_corr_version"] = boost_corr_version

    device = get_device(gpu_id)

    qpm = create_qpm(qmap, device, crop_ratio_threshold)

    if verbose:
        qpm.describe()
        logger.info(f"device: {device}")

    # "Both" computes multitau and twotime from the same pass over the frames
    types = ("Multitau", "Twotime") if analysis_type == "Both" else (analysis_type,)
    if "Twotime" in types:
        # a qmap or a selection that twotime cannot use fails here, before
        # any data is read
        try:
            qpm.get_sort_plan(dq_selection)
        except Exception as e:
            raise exc.QMapError from e

    shared = dict(
        qpm=qpm,
        device=device,
        batch_size=batch_size,
        normalize_frame=normalize_frame,
        num_partial_g2=num_partial_g2,
        max_memory=max_memory,
        save_G2=save_G2,
        bin_time_s=bin_time_s,
        smooth=smooth,
        dq_selection=dq_selection,
        c2_storage=c2_storage,
        c2_full_frames=c2_full_frames,
        analysis_kwargs=analysis_kwargs,
    )
    if analysis_type == "Both":
        # both correlators are on the device at the same time: the frame
        # cache of twotime comes out of the memory multitau may use, and
        # multitau has the scattering for the two
        def twotime_memory(dset):
            return TwotimeCorrelator.cache_size_gb(qpm, dset, dq_selection)

        analyses = [
            _build_analysis("Multitau", reserved_memory=twotime_memory, **shared),
            _build_analysis("Twotime", scattering=False, **shared),
        ]
    else:
        analyses = [_build_analysis(analysis_type, **shared)]

    common_dset_kwargs = {
        "device": device,
        "mask_crop": qpm.mask_crop,
        "avg_frame": avg_frame,
        "begin_frame": begin_frame,
        "end_frame": end_frame,
        "stride_frame": stride_frame,
        "signal_spill": signal_spill,
        "bin_time_s": bin_time_s,
    }

    raw_files = load_raw_list(raw)
    jobs = build_jobs(
        raw_files,
        num_segments,
        begin_frame,
        suffix,
        common_dset_kwargs,
        label=f"{analysis_type.lower()} ",
    )
    run_jobs(
        jobs,
        analyses,
        qpm=qpm,
        device=device,
        result_kwargs_extras={
            "qmap_fname": qmap,
            "output_dir": output,
            "overwrite": overwrite,
            "prefix": prefix,
        },
        save_results=save_results,
        meta_fname=meta_fname,
        num_loaders=num_loaders,
        verbose=verbose,
    )
