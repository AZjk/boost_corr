"""Reader for the raw data of the two Timepix4 detectors used at 8-ID.

    tempus   (one chip)   : <name>_TOP.bin + <name>_BOT.bin, UDP-framed, one chip half per file
    aeon750k (three chips): <name>.tpx.000/.001/.002, plain uint64 words, both halves in one file

Both write the same 64-bit Timepix4 words, so only the first step (file -> words)
depends on the detector.  Word decoding, 48-bit time reconstruction, fine time,
pixel geometry and time binning are shared.

Word layout (bit 63 = chip half, bits 55-62 = header)::

    header <= 0xDF  pixel hit, header = end-of-column index (0..223)
        51-54 super-pixel group   49-50 super pixel   46-48 pixel
        30-45 ToA, Gray coded, 25 ns ticks            26-29 / 22-25 ufToA start / stop
        17-21 fToA rise           12-16 fToA fall     1-11 ToT      0 pile-up
    header >= 0xE0  control word, low 48 bits = clock in 25 ns ticks
        0xE0 heartbeat   0xE1 shutter rise   0xE2 shutter fall   0xE3 T0Sync (clock restart)

Time is kept as int64 in units of 25/128 ns (0.1953125 ns, the ufToA step), which
represents every fine-time term exactly.

48-bit time reconstruction
--------------------------
A hit carries only the low 16 bits of the 25 ns counter (one rollover = 65536 ticks
= 1.6384 ms).  Heartbeats carry the full counter and come every 32769 ticks in most
acquisitions (every 8193 in some); no period is assumed.  Each hit is placed at the
time that matches its 16 bits and is closest to the "stream time" at its position:

  * between two heartbeats at most 49152 ticks apart: the midpoint of the two.  For
    the usual 32769 that places any hit from 16384 ticks before the earlier heartbeat
    to 16384 ticks after the later one correctly;
  * between two heartbeats further apart (heartbeats lost): linear interpolation in
    hit count between the two;
  * a T0Sync is a heartbeat at time 0.  Where only one half of a chip has it, that of the
    other got lost, and its hits are timed from 0 as well.

Every hit is placed on its own, so one corrupt timestamp cannot disturb its neighbours.

The loops over the words and the hits are compiled by numba.  Where numba cannot be
imported, numpy versions of them are used: the same result, about 3 times slower.
"""

from __future__ import annotations

import bisect
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from numba import njit
except ImportError:  # not installed, or it does not support this numpy
    njit = None

logger = logging.getLogger(__name__)


def _compiled(func):
    """Compile a loop with numba.  Without numba it is left as it is, for the tests: it
    gives the same result, but takes minutes for a real file."""
    return func if njit is None else njit(nogil=True, cache=True)(func)


COLS, ROWS = 448, 512  # one chip
NPIX = COLS * ROWS
SUB = 128  # time units per 25 ns clock tick
UNIT_NS = 25.0 / SUB
ROLL = 65536  # ticks per ToA rollover
# Two heartbeats up to this far apart time the hits between them by their midpoint,
# which then tolerates hits up to 8192 ticks outside the interval; further apart, the
# stream time is interpolated.
MIDPOINT_MAX_GAP = 3 * ROLL // 4
TOT_SATURATED = 0x7FF

UDP_HDR, UDP_PAYLOAD = 54, 4960
UDP_FRAME = UDP_HDR + UDP_PAYLOAD
UDP_WORDS = UDP_PAYLOAD // 8
UDP_MAGIC = bytes.fromhex("12345678")  # bytes 49..52 of every frame header

HDR_HEARTBEAT, HDR_SHUTTER_RISE, HDR_SHUTTER_FALL, HDR_T0SYNC = 0xE0, 0xE1, 0xE2, 0xE3

# per-half counters filled by the decode kernel
(S_HIT, S_KEPT, S_BEFORE_START, S_UNTIMED, S_IN_GAP, S_BAD_EOC, S_BAD_UFT, S_SAT_TOT,
 S_TOT_CUT, S_PIX_CUT, S_NCOL) = range(11)
STAT_NAMES = ["hits", "kept", "before_clock_start", "no_heartbeat", "placed_across_gap",
              "bad_column", "bad_uftoa", "saturated_tot", "tot_cut", "pixel_cut"]


def _gray_lut():
    g = np.arange(65536, dtype=np.uint32)
    b, s = g.copy(), g >> 1
    while s.any():
        b ^= s
        s >>= 1
    return b.astype(np.int64)


def _uft_lut():
    lut = np.full(16, -128, dtype=np.int64)  # -128: not a thermometer code
    for step, code in enumerate((0x0F, 0x0E, 0x0C, 0x08, 0x00, 0x01, 0x03, 0x07)):
        lut[code] = step
    return lut


GRAY = _gray_lut()
UFT = _uft_lut()


# ----------------------------------------------------------------- file -> words
def is_udp_capture(path) -> bool:
    """True for a tempus capture: 5014-byte frames with the frame magic in the header.

    A Rigaku .bin has no header, so this also tells the two kinds of .bin apart.
    """
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(UDP_HDR)
    except OSError:
        return False
    return (len(head) == UDP_HDR and head[49:53] == UDP_MAGIC
            and size % UDP_FRAME == 0)


def sniff_container(path) -> str:
    """'udp' for a tempus capture, 'flat' for a plain uint64 word stream."""
    if is_udp_capture(path):
        return "udp"
    if os.path.getsize(path) % 8 == 0:
        return "flat"
    raise ValueError(f"{path}: neither a UDP capture nor a uint64 word stream")


@_compiled
def _unframe_udp(raw, out):
    """Strip the frame headers, undo the swap of each 16-byte word pair, drop the padding.

    Header bytes 0-1 give the payload bytes in use (4928 = 616 words in every file
    seen); the rest of the 620-word payload is padding, usually zero but not always.
    """
    n = raw.size // UDP_FRAME
    k = 0
    for i in range(n):
        f = i * UDP_FRAME
        used = ((int(raw[f]) << 8) | int(raw[f + 1])) // 8
        if used <= 0 or used > UDP_WORDS:
            used = UDP_WORDS
        p = f + UDP_HDR
        for j in range(0, used, 2):
            a = np.uint64(0)
            b = np.uint64(0)
            q = p + 8 * j
            for m in range(8):
                a |= np.uint64(raw[q + m]) << np.uint64(8 * m)
                b |= np.uint64(raw[q + 8 + m]) << np.uint64(8 * m)
            out[k] = b
            k += 1
            if j + 1 < used:
                out[k] = a
                k += 1
    return k


def read_words(path, container=None) -> np.ndarray:
    """The file as a uint64 word array in stream order."""
    container = container or sniff_container(path)
    if container == "flat":
        return np.fromfile(path, dtype="<u8")
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty(raw.size // UDP_FRAME * UDP_WORDS, dtype=np.uint64)
    k = kernels.unframe_udp(raw, out)
    return out[:k]


# ----------------------------------------------------------------- clock anchors
@_compiled
def _count(words):
    n_hit = 0
    n_ctrl = 0
    for i in range(words.size):
        w = words[i]
        if w == 0:
            continue
        if ((w >> np.uint64(55)) & np.uint64(0xFF)) <= 0xDF:
            n_hit += 1
        else:
            n_ctrl += 1
    return n_hit, n_ctrl


@_compiled
def _controls(words, n_ctrl):
    """Every control word: (half, header, 48-bit payload, hits of that half before it)."""
    out = np.empty((n_ctrl, 4), dtype=np.int64)
    c = np.zeros(2, dtype=np.int64)
    k = 0
    for i in range(words.size):
        w = words[i]
        if w == 0:
            continue
        h = int(w >> np.uint64(63))
        hdr = int((w >> np.uint64(55)) & np.uint64(0xFF))
        if hdr <= 0xDF:
            c[h] += 1
        else:
            out[k, 0] = h
            out[k, 1] = hdr
            out[k, 2] = int(w & np.uint64(0xFFFFFFFFFFFF))
            out[k, 3] = c[h]
            k += 1
    return out


def _longest_increasing(values):
    """Indices of a longest strictly increasing subsequence of `values`.

    Of two values that are swapped, the larger one, written first, is kept: a heartbeat
    can be written late, but not before its time.  (The search runs from the end and
    keeps the largest candidates, which gives that choice.)
    """
    n = len(values)
    tails, tails_i, nxt = [], [], [-1] * n
    for i in range(n - 1, -1, -1):
        v = -values[i]
        k = bisect.bisect_left(tails, v)
        if k == len(tails):
            tails.append(v)
            tails_i.append(i)
        else:
            tails[k] = v
            tails_i[k] = i
        nxt[i] = tails_i[k - 1] if k else -1
    out, i = [], tails_i[-1] if tails_i else -1
    while i >= 0:
        out.append(i)
        i = nxt[i]
    return np.array(out, dtype=np.int64)


def _anchors(ctrl):
    """Per half: the clock anchors (hit count, ticks) that time the hits, plus bookkeeping."""
    per_half, info = [], []
    restarted = (ctrl[:, 1] == HDR_T0SYNC).any()
    for h in range(2):
        c = ctrl[ctrl[:, 0] == h]
        d = {"heartbeats": 0}
        cnt, tk = [], []
        t0 = np.flatnonzero(c[:, 1] == HDR_T0SYNC)
        has_t0 = t0.size > 0
        for name, code in (("shutter_rise", HDR_SHUTTER_RISE),
                           ("shutter_fall", HDR_SHUTTER_FALL)):
            if (c[:, 1] == code).any():
                d[name] = int((c[:, 1] == code).sum())
        if has_t0:  # the counter restarts at T0Sync; what is before it is on the old epoch
            d["t0sync"] = int(t0.size)
            cnt.append(int(c[t0[-1], 3]))
            tk.append(0)
            after = np.arange(c.shape[0]) > t0[-1]
            fall = c[(c[:, 1] == HDR_SHUTTER_FALL) & after]
            if fall.shape[0]:
                d["shutter_fall_ticks"] = int(fall[-1, 2])
            c = c[t0[-1] + 1:]
        hb = c[c[:, 1] == HDR_HEARTBEAT]
        d["heartbeats"] = int(hb.shape[0])
        # Keep the longest strictly increasing run of heartbeat values.  That drops the
        # heartbeats written out of order and the stale ones from before the counter
        # restart, wherever they are, without any threshold.
        keep = _longest_increasing(hb[:, 2].tolist())
        if keep.size < hb.shape[0]:
            d["heartbeats_rejected"] = int(hb.shape[0] - keep.size)
        if restarted and not has_t0 and keep.size:
            # The other half has a T0Sync, so that of this half got lost; the restart was
            # for both.  It came after the last heartbeat with the old clock.
            d["t0sync_missing"] = 1
            has_t0 = True
            cnt.append(int(hb[keep[0] - 1, 3]) if keep[0] > 0 else 0)
            tk.append(0)
        cnt += hb[keep, 3].tolist()
        tk += hb[keep, 2].tolist()
        steps = np.diff(np.array(tk[1:] if has_t0 else tk, dtype=np.int64))
        if steps.size:
            period = int(np.median(steps))
            d["heartbeat_period"] = period
            long_steps = steps[steps > period * 3 // 2]
            missing = int(((long_steps + period // 2) // period - 1).sum())
            if missing:
                d["heartbeats_missing"] = missing
        per_half.append((np.array(cnt, dtype=np.int64), np.array(tk, dtype=np.int64), has_t0))
        info.append(d)
    nmax = max(1, max(a[0].size for a in per_half))
    a_cnt = np.zeros((2, nmax), dtype=np.int64)
    a_tk = np.zeros((2, nmax), dtype=np.int64)
    a_n = np.zeros(2, dtype=np.int64)
    has_t0 = np.zeros(2, dtype=np.bool_)
    for h, (cnt, tk, t0) in enumerate(per_half):
        a_cnt[h, :cnt.size] = cnt
        a_tk[h, :tk.size] = tk
        a_n[h] = cnt.size
        has_t0[h] = t0
    return a_cnt, a_tk, a_n, has_t0, info


# ----------------------------------------------------------------- decode kernel
@_compiled
def _decode(words, a_cnt, a_tk, a_n, skip_head, gray, uft, drop, tot_lo, tot_hi,
            drop_bad_uft, drop_sat_tot, col_offset, det_cols, stats, out_idx, out_t):
    n = 0
    c = np.zeros(2, dtype=np.int64)  # hits seen so far, per half
    j = np.zeros(2, dtype=np.int64)  # current anchor, per half
    regular = MIDPOINT_MAX_GAP
    for i in range(words.size):
        w = words[i]
        if w == 0:
            continue
        hdr = int((w >> np.uint64(55)) & np.uint64(0xFF))
        if hdr >= 0xE0:
            continue
        h = int(w >> np.uint64(63))
        k = c[h]
        c[h] = k + 1
        stats[h, S_HIT] += 1
        na = a_n[h]
        if na == 0:
            stats[h, S_UNTIMED] += 1
            continue
        if k < a_cnt[h, 0]:
            if skip_head[h]:
                stats[h, S_BEFORE_START] += 1
                continue
            # written before the first heartbeat, so less than a period older than it
            now = a_tk[h, 0] - ROLL // 4
        else:
            jj = j[h]
            while jj + 1 < na and a_cnt[h, jj + 1] <= k:
                jj += 1
            j[h] = jj
            if jj + 1 == na:
                now = a_tk[h, jj] + ROLL // 4
            else:
                gap = a_tk[h, jj + 1] - a_tk[h, jj]
                if gap <= regular:
                    now = a_tk[h, jj] + gap // 2
                else:
                    span = a_cnt[h, jj + 1] - a_cnt[h, jj]
                    now = a_tk[h, jj] + (gap * (2 * (k - a_cnt[h, jj]) + 1)) // (2 * span)
                    stats[h, S_IN_GAP] += 1
        toa = gray[int((w >> np.uint64(30)) & np.uint64(0xFFFF))]
        # the time in [now - 32768, now + 32768) that has these 16 bits
        t = toa + (((now - ROLL // 2 - toa + ROLL - 1) >> 16) << 16)

        if hdr > 223:
            stats[h, S_BAD_EOC] += 1
            continue
        tot_raw = int((w >> np.uint64(1)) & np.uint64(0x7FF))
        if tot_raw == TOT_SATURATED:
            stats[h, S_SAT_TOT] += 1
            if drop_sat_tot:
                continue
        spg = int((w >> np.uint64(51)) & np.uint64(0x0F))
        sp = int((w >> np.uint64(49)) & np.uint64(0x03))
        pix = int((w >> np.uint64(46)) & np.uint64(0x07))
        us = uft[int((w >> np.uint64(26)) & np.uint64(0x0F))]
        ue = uft[int((w >> np.uint64(22)) & np.uint64(0x0F))]
        frise = int((w >> np.uint64(17)) & np.uint64(0x1F))
        if us < 0 or ue < 0:
            stats[h, S_BAD_UFT] += 1
            if drop_bad_uft:
                continue
            us = 0
            ue = 0
        if tot_hi > 0:
            ffall = int((w >> np.uint64(12)) & np.uint64(0x1F))
            tot = (tot_raw << 4) + frise - ffall  # units of 1.5625 ns
            if tot < tot_lo or tot > tot_hi:
                stats[h, S_TOT_CUT] += 1
                continue
        a = (spg << 4) | (sp << 2) | (pix & 3)
        x = 2 * hdr + (pix >> 2)
        if h == 1:
            x = 447 - x
            y = a
        else:
            y = 511 - a
        if drop[y * COLS + x]:
            stats[h, S_PIX_CUT] += 1
            continue
        out_idx[n] = y * det_cols + x + col_offset
        out_t[n] = (t << 7) - (frise << 3) + us - ue + ((spg - 15) << 2)
        n += 1
        stats[h, S_KEPT] += 1
    return n


# ----------------------------------------------------------------- binning kernels
@_compiled
def _keys(t_sub, index, t0, bin_sub, npix, frames_per_bucket, nb, keys, hist):
    """key = frame * npix + pixel for a slice of hits, and how many fall in each bucket."""
    for i in range(t_sub.size):
        d = t_sub[i] - t0
        if d < 0:
            keys[i] = np.uint64(0xFFFFFFFFFFFFFFFF)
            hist[nb] += 1
        else:
            f = np.int64(d / bin_sub)
            keys[i] = np.uint64(f) * npix + np.uint64(index[i])
            hist[f // frames_per_bucket] += 1


@_compiled
def _scatter(keys, npix, frames_per_bucket, nb, pos, out):
    """Move a slice of keys to its buckets; `pos` is this slice's write position in each."""
    for i in range(keys.size):
        k = keys[i]
        if k == np.uint64(0xFFFFFFFFFFFFFFFF):
            b = nb
        else:
            b = np.int64(k // npix) // frames_per_bucket
        out[pos[b]] = k
        pos[b] += 1


@_compiled
def _run_lengths(keys, npix, out_idx, out_frame, out_count):
    """Collapse a sorted key array (frame * npix + pixel) into (pixel, frame, count)."""
    n = 0
    i = 0
    m = keys.size
    while i < m:
        k = keys[i]
        j = i + 1
        while j < m and keys[j] == k:
            j += 1
        f = k // npix
        out_idx[n] = k - f * npix
        out_frame[n] = f
        out_count[n] = j - i
        n += 1
        i = j
    return n


# ----------------------------------------------------------- the kernels in numpy
# One for each compiled loop above, with the same arguments and the same result.  They
# work on this many words or hits at a time, so that the temporaries stay in the cache.
_CHUNK = 1 << 15


def _chunks(size):
    return (slice(lo, min(lo + _CHUNK, size)) for lo in range(0, size, _CHUNK))


def _header(words):
    return ((words >> np.uint64(55)) & np.uint64(0xFF)).astype(np.uint8)


def _unframe_udp_np(raw, out):
    n = raw.size // UDP_FRAME
    frames = raw[:n * UDP_FRAME].reshape(n, UDP_FRAME)
    used = ((frames[:, 0].astype(np.int64) << 8) | frames[:, 1]) // 8
    used[(used <= 0) | (used > UDP_WORDS)] = UDP_WORDS
    step = max(1, _CHUNK // UDP_WORDS)
    k = 0
    for i in range(0, n, step):
        words = np.ascontiguousarray(frames[i:i + step, UDP_HDR:]).view("<u8")
        words = words.reshape(-1, UDP_WORDS // 2, 2)[:, :, ::-1].reshape(-1, UDP_WORDS)
        words = words[np.arange(UDP_WORDS) < used[i:i + step, None]]
        out[k:k + words.size] = words
        k += words.size
    return k


def _count_np(words):
    n_hit = 0
    n_ctrl = 0
    for sl in _chunks(words.size):
        ctrl = int(np.count_nonzero(_header(words[sl]) > 0xDF))
        n_ctrl += ctrl
        n_hit += int(np.count_nonzero(words[sl])) - ctrl
    return n_hit, n_ctrl


def _controls_np(words, n_ctrl):
    out = np.empty((n_ctrl, 4), dtype=np.int64)
    c = np.zeros(2, dtype=np.int64)
    k = 0
    for sl in _chunks(words.size):
        w = words[sl]
        hdr = _header(w)
        half = (w >> np.uint64(63)).astype(np.intp)
        hit = (w != 0) & (hdr <= 0xDF)
        seen = np.stack([np.cumsum(hit & (half == h)) for h in range(2)]) + c[:, None]
        at = np.flatnonzero(hdr > 0xDF)
        rows = out[k:k + at.size]
        rows[:, 0] = half[at]
        rows[:, 1] = hdr[at]
        rows[:, 2] = w[at] & np.uint64(0xFFFFFFFFFFFF)
        rows[:, 3] = seen[half[at], at]
        c = seen[:, -1]
        k += at.size
    return out


def _stream_time_np(k0, k1, cnt, tk):
    """The stream time at the hits k0 to k1 - 1 of a half with the anchors (cnt, tk), and
    how many of these hits are in a gap."""
    now = np.empty(k1 - k0, dtype=np.int64)
    start = min(max(int(cnt[0]), k0), k1)
    # written before the first heartbeat, so less than a period older than it
    now[:start - k0] = tk[0] - ROLL // 4
    in_gap = 0
    if start < k1:
        first, last = np.searchsorted(cnt, (start, k1 - 1), side="right") - 1
        # the hits edges[i] to edges[i + 1] - 1 follow the anchor first + i
        edges = np.concatenate(([start], cnt[first + 1:last + 1], [k1]))
        t = tk[first:last + 2]
        gap = np.diff(t)
        mid = t[:last + 1 - first] + ROLL // 4  # right for the last anchor of all
        mid[:gap.size] = t[:-1] + gap // 2
        now[start - k0:] = np.repeat(mid, np.diff(edges))
        for i in np.flatnonzero(gap > MIDPOINT_MAX_GAP):
            j = first + i
            k = np.arange(edges[i], edges[i + 1])
            now[k - k0] = tk[j] + (gap[i] * (2 * (k - cnt[j]) + 1)) // (
                2 * (cnt[j + 1] - cnt[j]))
            in_gap += k.size
    return now, in_gap


def _tally(stats, which, half, mask):
    """Count the hits in `mask` in the counter `which` of their half."""
    stats[:, which] += np.bincount(half[mask], minlength=2)


def _decode_np(words, a_cnt, a_tk, a_n, skip_head, gray, uft, drop, tot_lo, tot_hi,
               drop_bad_uft, drop_sat_tot, col_offset, det_cols, stats, out_idx, out_t):
    n = 0
    c = [0, 0]  # hits seen so far, per half
    for sl in _chunks(words.size):
        w = words[sl]
        w = w[(w != 0) & (_header(w) <= 0xDF)].view(np.int64)
        half = (w < 0).astype(np.intp)  # bit 63
        now = np.zeros(w.size, dtype=np.int64)
        keep = np.ones(w.size, dtype=np.bool_)
        for h in range(2):
            at = np.flatnonzero(half == h)
            k0, k1 = c[h], c[h] + at.size
            c[h] = k1
            stats[h, S_HIT] += at.size
            if at.size == 0:
                continue
            cnt = a_cnt[h, :a_n[h]]
            if cnt.size == 0:
                stats[h, S_UNTIMED] += at.size
                keep[at] = False
                continue
            now[at], in_gap = _stream_time_np(k0, k1, cnt, a_tk[h, :a_n[h]])
            stats[h, S_IN_GAP] += in_gap
            if skip_head[h] and k0 < cnt[0]:
                head = at[:cnt[0] - k0]
                stats[h, S_BEFORE_START] += head.size
                keep[head] = False

        toa = gray[(w >> 30) & 0xFFFF]
        t = toa + (((now - ROLL // 2 - toa + ROLL - 1) >> 16) << 16)
        tot_raw = (w >> 1) & 0x7FF
        cut = keep & (tot_raw == TOT_SATURATED)
        _tally(stats, S_SAT_TOT, half, cut)
        if drop_sat_tot:
            keep &= ~cut
        us = uft[(w >> 26) & 0x0F]
        ue = uft[(w >> 22) & 0x0F]
        frise = (w >> 17) & 0x1F
        bad = (us < 0) | (ue < 0)
        cut = keep & bad
        _tally(stats, S_BAD_UFT, half, cut)
        if drop_bad_uft:
            keep &= ~cut
        else:
            us[bad] = 0
            ue[bad] = 0
        if tot_hi > 0:
            tot = (tot_raw << 4) + frise - ((w >> 12) & 0x1F)  # units of 1.5625 ns
            cut = keep & ((tot < tot_lo) | (tot > tot_hi))
            _tally(stats, S_TOT_CUT, half, cut)
            keep &= ~cut
        spg = (w >> 51) & 0x0F
        pix = (w >> 46) & 0x07
        a = (spg << 4) | (((w >> 49) & 0x03) << 2) | (pix & 3)
        x = 2 * ((w >> 55) & 0xFF) + (pix >> 2)
        x = np.where(half, 447 - x, x)
        y = np.where(half, a, 511 - a)
        cut = keep & drop[y * COLS + x]
        _tally(stats, S_PIX_CUT, half, cut)
        keep &= ~cut
        _tally(stats, S_KEPT, half, keep)
        end = n + int(np.count_nonzero(keep))
        out_idx[n:end] = (y * det_cols + x + col_offset)[keep]
        out_t[n:end] = ((t << 7) - (frise << 3) + us - ue + ((spg - 15) << 2))[keep]
        n = end
    return n


def _keys_np(t_sub, index, t0, bin_sub, npix, frames_per_bucket, nb, keys, hist):
    for sl in _chunks(t_sub.size):
        d = t_sub[sl] - t0
        f = (d / bin_sub).astype(np.int64)
        k = f.astype(np.uint64) * npix + index[sl]
        bucket = f // frames_per_bucket
        early = d < 0
        k[early] = np.uint64(0xFFFFFFFFFFFFFFFF)
        bucket[early] = nb
        keys[sl] = k
        hist += np.bincount(bucket, minlength=nb + 1)


def _scatter_np(keys, npix, frames_per_bucket, nb, pos, out):
    for sl in _chunks(keys.size):
        k = keys[sl]
        bucket = ((k // npix) // np.uint64(frames_per_bucket)).astype(np.int64)
        bucket[k == np.uint64(0xFFFFFFFFFFFFFFFF)] = nb
        sizes = np.bincount(bucket, minlength=nb + 1)
        there = np.flatnonzero(sizes)
        if there.size > 1:
            k = k[np.argsort(bucket.astype(np.uint16), kind="stable")]  # a radix sort
        lo = 0
        for b in there:
            hi = lo + sizes[b]
            out[pos[b]:pos[b] + sizes[b]] = k[lo:hi]
            pos[b] += sizes[b]
            lo = hi


def _run_lengths_np(keys, npix, out_idx, out_frame, out_count):
    if keys.size == 0:
        return 0
    first = np.concatenate(([0], np.flatnonzero(keys[1:] != keys[:-1]) + 1))
    n = first.size
    k = keys[first]
    f = k // npix
    out_idx[:n] = k - f * npix
    out_frame[:n] = f
    out_count[:n] = np.diff(first, append=keys.size)
    return n


KERNELS_LOOPS = SimpleNamespace(
    unframe_udp=_unframe_udp, count=_count, controls=_controls, decode=_decode,
    keys=_keys, scatter=_scatter, run_lengths=_run_lengths)
KERNELS_NUMPY = SimpleNamespace(
    unframe_udp=_unframe_udp_np, count=_count_np, controls=_controls_np, decode=_decode_np,
    keys=_keys_np, scatter=_scatter_np, run_lengths=_run_lengths_np)
kernels = KERNELS_NUMPY if njit is None else KERNELS_LOOPS


# ----------------------------------------------------------------- acquisitions
@dataclass
class Tpx4Member:
    path: Path
    chip: int  # index into the detector layout
    container: str


@dataclass
class Tpx4Layout:
    name: str
    shape: tuple  # (rows, cols) of the assembled detector
    col_offsets: tuple  # first column of each chip
    num_chips: int


LAYOUT_TEMPUS = Tpx4Layout("tempus", (ROWS, COLS), (0,), 1)
LAYOUT_AEON_SINGLE = Tpx4Layout("aeon single chip", (ROWS, COLS), (0,), 1)
LAYOUT_AEON_TRIPLE = Tpx4Layout("aeon750k", (ROWS, 3 * COLS + 2 * 4), (904, 452, 0), 3)

# Pixels as (x, y) on the chip.  DROP_AEON is the digital pixel of each half.
# DROP_TEMPUS and TOT_RANGE_TEMPUS are the defaults of the timepix-aps converter.
DROP_AEON = ((222, 511), (220, 0))
DROP_TEMPUS = ((0, 511), (222, 511), (121, 153), (251, 212), (129, 212))
TOT_RANGE_TEMPUS = (3.125, 100.0)


def find_members(path) -> tuple[list[Tpx4Member], Tpx4Layout]:
    """Every file of the acquisition that `path` (any member file, or its folder) is part of."""
    path = Path(path)
    if path.is_dir():
        cands = (sorted(path.glob("*.tpx.000")) + sorted(path.glob("*.tpx"))
                 + sorted(path.glob("*_TOP.bin")))
        if not cands:
            raise FileNotFoundError(f"no Timepix4 raw file in {path}")
        path = cands[0]
    name = path.name
    if re.search(r"\.tpx\.\d{3}$", name):
        files = [path.with_name(name[:-3] + f"{i:03d}") for i in range(3)]
        layout = LAYOUT_AEON_TRIPLE
        members = [Tpx4Member(f, i, "flat") for i, f in enumerate(files)]
    elif name.endswith(".tpx"):
        layout, members = LAYOUT_AEON_SINGLE, [Tpx4Member(path, 0, "flat")]
    elif name.endswith(("_TOP.bin", "_BOT.bin")):
        stem = name[:-8]
        files = [path.with_name(stem + s) for s in ("_TOP.bin", "_BOT.bin")]
        layout, members = LAYOUT_TEMPUS, [Tpx4Member(f, 0, "udp") for f in files]
    else:  # one file that holds a whole chip
        container = sniff_container(path)
        layout = LAYOUT_TEMPUS if container == "udp" else LAYOUT_AEON_SINGLE
        members = [Tpx4Member(path, 0, container)]
    missing = [str(m.path) for m in members if not m.path.exists()]
    if missing:
        raise FileNotFoundError(f"missing member files: {missing}")
    return members, layout


def decode_file(path, container=None, *, drop=None, tot_range_ns=None, drop_bad_uft=True,
                drop_saturated_tot=True, recover_head=True, col_offset=0, det_cols=COLS):
    """Decode one raw file.  Returns (pixel index, time in UNIT_NS, stats, seconds spent)."""
    t0 = time.perf_counter()
    words = read_words(path, container)
    t1 = time.perf_counter()
    n_hit, n_ctrl = kernels.count(words)
    ctrl = kernels.controls(words, n_ctrl)
    a_cnt, a_tk, a_n, has_t0, info = _anchors(ctrl)
    skip_head = has_t0 | (not recover_head)
    if drop is None:
        drop = np.zeros(NPIX, dtype=np.bool_)
    if tot_range_ns is None:
        tot_lo, tot_hi = 0, 0
    else:
        tot_lo = int(np.ceil(tot_range_ns[0] / 1.5625))
        tot_hi = int(np.floor(tot_range_ns[1] / 1.5625))
    st = np.zeros((2, S_NCOL), dtype=np.int64)
    idx = np.empty(n_hit, dtype=np.uint32)
    tt = np.empty(n_hit, dtype=np.int64)
    n = kernels.decode(words, a_cnt, a_tk, a_n, skip_head, GRAY, UFT, drop, tot_lo, tot_hi,
                       drop_bad_uft, drop_saturated_tot, col_offset, det_cols, st, idx, tt)
    t2 = time.perf_counter()
    stats = {}
    for h in range(2):
        d = {k: int(v) for k, v in zip(STAT_NAMES, st[h]) if v}
        if d or info[h]["heartbeats"]:
            d.update(info[h])
            stats[f"half{h}"] = d
    timing = {"read": t1 - t0, "decode": t2 - t1, "words": int(words.size)}
    return idx[:n], tt[:n], stats, timing


@dataclass
class Tpx4Events:
    """The hits of one acquisition: flat pixel index on the assembled detector, and time."""

    index: np.ndarray  # uint32
    t_sub: np.ndarray  # int64, units of UNIT_NS, one clock for all member files
    shape: tuple  # (rows, cols) the pixel index refers to
    detector: str = ""
    num_chips: int = 1
    stats: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)

    @property
    def t_ns(self):
        return self.t_sub * UNIT_NS

    def totals(self) -> dict:
        """The per-half counters of all member files added up."""
        out = {}
        for st in self.stats.get("files", {}).values():
            for d in st.values():
                for k, v in d.items():
                    if k not in ("shutter_fall_ticks", "heartbeat_period"):
                        out[k] = out.get(k, 0) + v
        return out

    def binned(self, bin_time_s: float, t0_sub: int | None = None, threads: int = 16):
        """(pixel, frame, count), sorted by frame then pixel.

        frame = floor((t - t0) / bin).  t0 defaults to the earliest hit; hits before an
        explicit t0 are left out.  The sort is split into time buckets that run in threads.
        """
        npix = np.uint64(self.shape[0] * self.shape[1])
        n = self.t_sub.size
        if n == 0:
            return (np.empty(0, np.uint32), np.empty(0, np.int64), np.empty(0, np.uint32))
        t0 = int(self.t_sub.min()) if t0_sub is None else int(t0_sub)
        bin_sub = bin_time_s * 1e9 / UNIT_NS
        nframes = max(1, int((int(self.t_sub.max()) - t0) / bin_sub) + 1)
        nb = int(max(1, min(512, n // 1_000_000, nframes)))
        frames_per_bucket = -(-nframes // nb)
        nt = int(max(1, min(threads, n // 2_000_000)))
        edges = np.linspace(0, n, nt + 1).astype(np.int64)
        tmp = np.empty(n, dtype=np.uint64)
        hist = np.zeros((nt, nb + 1), dtype=np.int64)

        def make_keys(i):
            sl = slice(edges[i], edges[i + 1])
            kernels.keys(self.t_sub[sl], self.index[sl], t0, bin_sub, npix,
                         frames_per_bucket, nb, tmp[sl], hist[i])

        with ThreadPoolExecutor(max_workers=nt) as pool:
            list(pool.map(make_keys, range(nt)))
            start = np.zeros(nb + 2, dtype=np.int64)
            start[1:] = np.cumsum(hist.sum(0))
            # slice i writes after the slices before it, inside each bucket
            pos = start[:-1][None, :] + np.cumsum(hist, axis=0) - hist
            keys = np.empty(n, dtype=np.uint64)

            def scatter(i):
                kernels.scatter(tmp[edges[i]:edges[i + 1]], npix, frames_per_bucket, nb,
                                pos[i].copy(), keys)

            list(pool.map(scatter, range(nt)))
            tmp = None  # free it before the output arrays are made
            idx = np.empty(n, dtype=np.uint32)
            frm = np.empty(n, dtype=np.int64)
            cnt = np.empty(n, dtype=np.uint32)

            def collapse(b):
                lo, hi = start[b], start[b + 1]
                keys[lo:hi].sort()
                return kernels.run_lengths(keys[lo:hi], npix, idx[lo:hi], frm[lo:hi],
                                           cnt[lo:hi])

            used = list(pool.map(collapse, range(nb)))
        dst = 0
        for b, m in enumerate(used):  # close the holes where hits shared a pixel and frame
            lo = start[b]
            if lo != dst and m:
                idx[dst:dst + m] = idx[lo:lo + m]
                frm[dst:dst + m] = frm[lo:lo + m]
                cnt[dst:dst + m] = cnt[lo:lo + m]
            dst += m
        return idx[:dst], frm[:dst], cnt[:dst]


def read_events(path, *, drop_pixels="auto", tot_range_ns="auto", drop_bad_uft=True,
                drop_saturated_tot=True, recover_head=True, canvas_cols=None,
                threads=None) -> Tpx4Events:
    """Decode every hit of an acquisition of either detector.

    path          any member file of the acquisition, or its folder
    drop_pixels   (x, y) chip pixels to leave out.  "auto": DROP_TEMPUS for tempus files,
                  DROP_AEON for .tpx files; None or () keeps all
    tot_range_ns  keep the hits with a time over threshold in this range.  "auto":
                  TOT_RANGE_TEMPUS for tempus files, no cut for .tpx files; None for no cut
    drop_bad_uft  leave out the hits with an invalid ufToA code
    drop_saturated_tot  leave out the hits with ToT at its maximum (their time is noise)
    recover_head  time the hits written before the first heartbeat of a stream whose
                  clock is not restarted (tempus)
    canvas_cols   row width of the pixel index of a single chip, e.g. 1024 for a
                  512 x 1024 qmap; default is the chip width
    """
    members, layout = find_members(path)
    tempus = layout.name == LAYOUT_TEMPUS.name
    if canvas_cols is not None and layout.num_chips == 1:
        if canvas_cols < COLS:
            raise ValueError(f"canvas_cols {canvas_cols} is narrower than the chip ({COLS})")
        layout = Tpx4Layout(layout.name, (ROWS, int(canvas_cols)), layout.col_offsets, 1)
    if isinstance(drop_pixels, str):
        drop_pixels = DROP_TEMPUS if tempus else DROP_AEON
    if isinstance(tot_range_ns, str):
        tot_range_ns = TOT_RANGE_TEMPUS if tempus else None
    drop = np.zeros(NPIX, dtype=np.bool_)
    for x, y in drop_pixels or ():
        drop[y * COLS + x] = True

    def work(m):
        return decode_file(m.path, m.container, drop=drop, tot_range_ns=tot_range_ns,
                           drop_bad_uft=drop_bad_uft, drop_saturated_tot=drop_saturated_tot,
                           recover_head=recover_head, col_offset=layout.col_offsets[m.chip],
                           det_cols=layout.shape[1])

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads or len(members)) as pool:
        results = list(pool.map(work, members))
    files = {m.path.name: r[2] for m, r in zip(members, results)}
    timing = {"read": sum(r[3]["read"] for r in results),
              "decode": sum(r[3]["decode"] for r in results)}
    if len(results) > 1:
        index = np.concatenate([r[0] for r in results])
        t_sub = np.concatenate([r[1] for r in results])
    else:
        index, t_sub = results[0][0], results[0][1]
    del results
    # A T0Sync anywhere means every counter of the acquisition was restarted at t = 0, so
    # nothing real is earlier than that (fine time reaches at most 2 ticks below the
    # coarse tick).  This catches stray pre-shutter hits in a half whose own T0Sync
    # packet is missing.
    restarted = any(d.get("t0sync") for st in files.values() for d in st.values())
    stats = {"clock_origin": "T0Sync" if restarted else "chip counter", "files": files,
             "tot_range_ns": tot_range_ns, "dropped_pixels": len(drop_pixels or ())}
    if restarted and t_sub.size and int(t_sub.min()) < -2 * SUB:
        keep = t_sub >= -2 * SUB
        stats["before_clock_start_by_time"] = int(t_sub.size - keep.sum())
        index, t_sub = index[keep], t_sub[keep]
    timing["wall"] = time.perf_counter() - t0
    return Tpx4Events(index, t_sub, layout.shape, layout.name, layout.num_chips, stats, timing)
