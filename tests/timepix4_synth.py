"""Synthetic Timepix4 raw files for the tests: the inverse of timepix4_reader's decoding.

A hit is a dict with x, y (chip pixel), tick (48-bit coarse time in 25 ns ticks) and,
optionally, frise, us, ue (fine time steps), ffall and tot.
"""

import numpy as np

UFT_CODES = (0x0F, 0x0E, 0x0C, 0x08, 0x00, 0x01, 0x03, 0x07)
HB_PERIOD = 32769
HEARTBEAT, SHUTTER_RISE, SHUTTER_FALL, T0SYNC = 0xE0, 0xE1, 0xE2, 0xE3
OLD_EPOCH = 16_711_572_110  # a counter value from before the restart, as in real files


def half_of(y):
    """Chip half that reads out row y: bit 63 of the word."""
    return 1 if y < 256 else 0


def hit_word(x, y, tick, frise=0, us=0, ue=0, ffall=0, tot=1):
    top = half_of(y)
    a = y if top else 511 - y
    xr = 447 - x if top else x
    eoc, pix_hi = divmod(xr, 2)
    spg, rem = divmod(a, 16)
    sp, pix_lo = divmod(rem, 4)
    toa = tick & 0xFFFF
    gray = toa ^ (toa >> 1)
    return (
        (top << 63) | (eoc << 55) | (spg << 51) | (sp << 49)
        | (((pix_hi << 2) | pix_lo) << 46) | (gray << 30)
        | (UFT_CODES[us] << 26) | (UFT_CODES[ue] << 22)
        | (frise << 17) | (ffall << 12) | (tot << 1)
    )


def control_word(top, header, ticks):
    return (top << 63) | (header << 55) | (ticks & 0xFFFFFFFFFFFF)


def expected_time(hit):
    """Time of a hit in the reader's unit (25/128 ns)."""
    y = hit["y"]
    spg = (y if y < 256 else 511 - y) // 16
    return (
        (hit["tick"] << 7) - (hit.get("frise", 0) << 3)
        + hit.get("us", 0) - hit.get("ue", 0) + ((spg - 15) << 2)
    )


def random_hits(rng, n, t_first, t_last, fine=True):
    """n hits uniform in time and over the chip, sorted by time."""
    ticks = np.sort(rng.integers(t_first, t_last, n))
    hits = []
    for tick in ticks.tolist():
        hit = {"x": int(rng.integers(0, 448)), "y": int(rng.integers(0, 512)), "tick": tick}
        if fine:
            hit.update(frise=int(rng.integers(0, 32)), us=int(rng.integers(0, 8)),
                       ue=int(rng.integers(0, 8)))
        hits.append(hit)
    return hits


def half_stream(hits, top, heartbeats):
    """The words of one chip half: its hits and heartbeats in time order.

    heartbeats: (ticks, position_ticks) pairs; a heartbeat is written after the hits
    older than position_ticks.  The two differ for a heartbeat written out of order.
    """
    items = [(h["tick"], 0, hit_word(**h)) for h in hits if half_of(h["y"]) == top]
    items += [(pos, 1, control_word(top, HEARTBEAT, ticks)) for ticks, pos in heartbeats]
    items.sort(key=lambda it: (it[0], it[1]))
    return [w for _, _, w in items]


def regular_heartbeats(t_first, t_last, phase=19692):
    """Heartbeats every HB_PERIOD ticks that cover [t_first, t_last]."""
    first = t_first - (t_first - phase) % HB_PERIOD
    return [(t, t) for t in range(first, t_last + 2 * HB_PERIOD, HB_PERIOD)]


def aeon_words(hits, heartbeats=None, t_last=None, stale_after_reset=0):
    """A .tpx word stream: old-epoch heartbeats, ShutterRise + T0Sync, the data from
    t = 0 with both halves interleaved, ShutterFall, trailing heartbeats."""
    if t_last is None:
        t_last = max(h["tick"] for h in hits) + 1
    if heartbeats is None:
        heartbeats = regular_heartbeats(0, t_last)
        heartbeats = [hb for hb in heartbeats if hb[0] > 0]
    words = []
    for k in range(6):
        for top in (0, 1):
            words.append(control_word(top, HEARTBEAT, OLD_EPOCH + k * HB_PERIOD))
    for top in (0, 1):
        words.append(control_word(top, SHUTTER_RISE, 0))
        words.append(control_word(top, T0SYNC, 0))
        for k in range(stale_after_reset):  # the counter restart shows up a little late
            words.append(control_word(top, HEARTBEAT, OLD_EPOCH + (6 + k) * HB_PERIOD))
    streams = [half_stream(hits, top, heartbeats) for top in (0, 1)]
    for i in range(max(len(s) for s in streams)):  # interleave the two halves
        for s in streams:
            if i < len(s):
                words.append(s[i])
    for top in (0, 1):
        words.append(control_word(top, SHUTTER_FALL, t_last))
    return np.array(words, dtype=np.uint64)


def write_flat(path, words):
    np.asarray(words, dtype="<u8").tofile(path)


def write_udp(path, words, link=0, padding=0x0123456789ABCDEF):
    """A tempus capture: 54-byte header + 620 words per frame, 616 of them in use,
    the two words of every 16 bytes swapped, the 4 padding words filled with junk."""
    words = [int(w) for w in words]
    used = 616
    while len(words) % used:
        words.append(0)  # an empty word inside the valid area; the reader skips those
    out = bytearray()
    for f in range(len(words) // used):
        header = bytearray(54)
        header[0:2] = (used * 8).to_bytes(2, "big")
        header[49:53] = bytes.fromhex("12345678")
        header[53] = link + f % 2
        payload = np.array(words[f * used:(f + 1) * used] + [padding] * 4, dtype="<u8")
        payload = payload.reshape(-1, 2)[:, ::-1]
        out += header + payload.tobytes()
    with open(path, "wb") as fh:
        fh.write(out)


def write_tempus(folder, name, hits, t_first, t_last, heartbeats=None):
    """<name>_TOP.bin (half 0) and <name>_BOT.bin (half 1); returns the TOP path."""
    if heartbeats is None:
        heartbeats = regular_heartbeats(t_first, t_last, phase=17660)
    for top, tag, link in ((0, "TOP", 0), (1, "BOT", 2)):
        write_udp(folder / f"{name}_{tag}.bin", half_stream(hits, top, heartbeats), link)
    return folder / f"{name}_TOP.bin"
