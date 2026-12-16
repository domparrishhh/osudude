"""Write osu!standard .osr files (used to export generated gameplay for offline viewing/research).

Generated replays are marked unmistakably: player name starts with 'osudude:' and the online score
id is 0. They are for offline research only and are never submitted anywhere."""
from __future__ import annotations

import hashlib
import lzma
import struct
from datetime import datetime, timezone

import numpy as np


def _uleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | 0x80 if n else b)
        if not n:
            return bytes(out)


def _str(s: str) -> bytes:
    if not s:
        return b"\x00"
    b = s.encode("utf-8")
    return b"\x0b" + _uleb(len(b)) + b


def write_osr(*, beatmap_md5: str, player: str, t: np.ndarray, x: np.ndarray, y: np.ndarray,
              keys: np.ndarray, mods: int = 0, counts=(0, 0, 0, 0), max_combo: int = 0,
              game_version: int = 20261118, seed: int = 0, score: int | None = None,
              perfect: bool = False, life_bar: str = "") -> bytes:
    """t: absolute map times (ms); x, y in osu!pixels (already un-flipped for HR); keys bitfield."""
    frames = ["0|256|-500|0", "-1|256|-500|0"]
    prev = -1
    ti = np.round(t).astype(np.int64)
    for tt, xx, yy, kk in zip(ti, x, y, keys):
        frames.append(f"{int(tt - prev)}|{float(xx):.4f}|{float(yy):.4f}|{int(kk)}")
        prev = tt
    frames.append(f"-12345|0|0|{seed}")
    comp = lzma.compress(",".join(frames).encode("ascii") + b",", format=lzma.FORMAT_ALONE)
    n300, n100, n50, nmiss = counts
    rh = hashlib.md5(f"{player}{beatmap_md5}{seed}{len(frames)}".encode()).hexdigest()
    ticks = int((datetime.now(timezone.utc) - datetime(1, 1, 1, tzinfo=timezone.utc)).total_seconds() * 10_000_000)
    if score is None:
        score = 300 * n300 + 100 * n100 + 50 * n50
    out = bytes([0]) + struct.pack("<i", game_version) + _str(beatmap_md5) + _str(player) + _str(rh)
    out += struct.pack("<6H", n300, n100, n50, 0, 0, nmiss)
    out += struct.pack("<i", min(score, 2**31 - 1)) + struct.pack("<H", min(max_combo, 65535)) + bytes([int(perfect)])
    out += struct.pack("<i", mods) + _str(life_bar) + struct.pack("<q", ticks)
    out += struct.pack("<i", len(comp)) + comp + struct.pack("<q", 0)
    return out
