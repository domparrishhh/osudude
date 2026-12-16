"""Strict .osr (osu! replay) parser.

Format reference: https://osu.ppy.sh/wiki/en/Client/File_formats/osr_(file_format)
We parse everything ourselves so we can detect corruption precisely instead of trusting a
third-party library's leniency.
"""
from __future__ import annotations

import hashlib
import lzma
import struct
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np


class ReplayParseError(ValueError):
    pass


# key bits in replay frames
M1, M2, K1, K2, SMOKE = 1, 2, 4, 8, 16


@dataclass
class Replay:
    mode: int
    game_version: int
    beatmap_md5: str
    player: str
    replay_hash: str
    n300: int
    n100: int
    n50: int
    ngeki: int
    nkatu: int
    nmiss: int
    score: int
    max_combo: int
    perfect: bool
    mods: int
    life_bar: str
    timestamp: datetime
    online_score_id: int
    rng_seed: int | None
    # frames: absolute time (ms, map time), x, y (osu!pixels), keys bitfield
    t: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False)
    keys: np.ndarray = field(repr=False)
    frames_sha1: str = ""
    lazer_extra: bytes | None = field(default=None, repr=False)
    dropped_frames: int = 0

    @property
    def n_frames(self) -> int:
        return int(len(self.t))

    @property
    def duration_ms(self) -> int:
        return int(self.t[-1] - self.t[0]) if len(self.t) else 0

    @property
    def accuracy(self) -> float:
        total = self.n300 + self.n100 + self.n50 + self.nmiss
        if total == 0:
            return 0.0
        return (300 * self.n300 + 100 * self.n100 + 50 * self.n50) / (300 * total)

    @property
    def total_judged(self) -> int:
        return self.n300 + self.n100 + self.n50 + self.nmiss


class _Reader:
    __slots__ = ("b", "i")

    def __init__(self, b: bytes):
        self.b = b
        self.i = 0

    def _take(self, n: int) -> bytes:
        if self.i + n > len(self.b):
            raise ReplayParseError(f"truncated at byte {self.i} (wanted {n})")
        out = self.b[self.i:self.i + n]
        self.i += n
        return out

    def byte(self) -> int:
        return self._take(1)[0]

    def short(self) -> int:
        return struct.unpack("<H", self._take(2))[0]

    def int(self) -> int:
        return struct.unpack("<i", self._take(4))[0]

    def long(self) -> int:
        return struct.unpack("<q", self._take(8))[0]

    def uleb(self) -> int:
        result = shift = 0
        while True:
            b = self.byte()
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7
            if shift > 63:
                raise ReplayParseError("bad ULEB128")

    def string(self) -> str:
        flag = self.byte()
        if flag == 0x00:
            return ""
        if flag != 0x0B:
            raise ReplayParseError(f"bad string flag 0x{flag:02x} at byte {self.i - 1}")
        n = self.uleb()
        if n > 1_000_000:
            raise ReplayParseError("unreasonable string length")
        return self._take(n).decode("utf-8", errors="replace")


_EPOCH = datetime(1, 1, 1, tzinfo=timezone.utc)


def read_mode(data: bytes) -> int:
    """Cheap game-mode probe (first byte) used to reject non-standard replays early."""
    if not data:
        raise ReplayParseError("empty file")
    return data[0]


def parse_replay(data: bytes, *, frames: bool = True) -> Replay:
    r = _Reader(data)
    mode = r.byte()
    if mode > 3:
        raise ReplayParseError(f"invalid game mode {mode}")
    version = r.int()
    if version < 0:
        raise ReplayParseError(f"implausible game version {version}")
    beatmap_md5 = r.string()
    player = r.string()
    replay_hash = r.string()
    n300, n100, n50, ngeki, nkatu, nmiss = (r.short() for _ in range(6))
    score = r.int()
    max_combo = r.short()
    perfect = bool(r.byte())
    mods = r.int()
    life = r.string()
    ticks = r.long()
    try:
        ts = _EPOCH + timedelta(microseconds=ticks / 10)
    except OverflowError:
        ts = _EPOCH
    clen = r.int()
    if clen < 0 or r.i + clen > len(data):
        raise ReplayParseError(f"compressed frame block length {clen} exceeds file")
    comp = r._take(clen)
    # Online score id: 8 bytes in modern replays, 4 in very old ones.
    remaining = len(data) - r.i
    if remaining >= 8:
        online_id = r.long()
    elif remaining >= 4:
        online_id = r.int()
    else:
        online_id = 0
    lazer_extra = None
    if version >= 30000001 and len(data) - r.i > 0:
        lazer_extra = data[r.i:]  # lazer appends extra score info; kept opaque

    if len(beatmap_md5) != 32 or any(c not in "0123456789abcdef" for c in beatmap_md5.lower()):
        raise ReplayParseError(f"invalid beatmap md5 {beatmap_md5!r}")

    rep = Replay(
        mode=mode, game_version=version, beatmap_md5=beatmap_md5.lower(), player=player,
        replay_hash=replay_hash, n300=n300, n100=n100, n50=n50, ngeki=ngeki, nkatu=nkatu,
        nmiss=nmiss, score=score, max_combo=max_combo, perfect=perfect, mods=mods,
        life_bar=life, timestamp=ts, online_score_id=online_id, rng_seed=None,
        t=np.zeros(0), x=np.zeros(0), y=np.zeros(0), keys=np.zeros(0, dtype=np.int32),
        lazer_extra=lazer_extra,
    )
    if not frames:
        return rep
    if clen == 0:
        raise ReplayParseError("replay has no frame data")
    try:
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_AUTO)
        raw = dec.decompress(comp, max_length=64 << 20)  # guard against decompression bombs
        if not dec.eof and dec.needs_input is False:
            raise ReplayParseError("frame data larger than 64 MB")
    except lzma.LZMAError as e:
        raise ReplayParseError(f"LZMA frame data corrupt: {e}") from e
    rep.frames_sha1 = hashlib.sha1(raw).hexdigest()
    _decode_frames(rep, raw.decode("ascii", errors="strict"))
    return rep


def _decode_frames(rep: Replay, text: str) -> None:
    parts = [p for p in text.split(",") if p]
    ts, xs, ys, ks = [], [], [], []
    t_abs = 0
    seed = None
    for idx, p in enumerate(parts):
        f = p.split("|")
        if len(f) != 4:
            raise ReplayParseError(f"bad frame {p!r}")
        try:
            dt = int(f[0])
            x = float(f[1])
            y = float(f[2])
            k = int(float(f[3]))
        except ValueError as e:
            raise ReplayParseError(f"bad frame {p!r}") from e
        if dt == -12345:
            seed = k
            continue
        # The first frames of stable replays are placeholders (x=256,y=-500) and a skip frame.
        if idx < 2 and x == 256 and y == -500:
            t_abs += dt
            continue
        t_abs += dt
        ts.append(t_abs)
        xs.append(x)
        ys.append(y)
        ks.append(k)
    if len(ts) < 2:
        raise ReplayParseError("replay contains fewer than 2 frames")
    t = np.asarray(ts, dtype=np.float64)
    # A few replays contain frames whose time goes backwards (seen: -1..-41 ms). Interpolation and
    # searchsorted need non-decreasing time, so such frames are dropped (raw data/hash untouched).
    keep = t >= np.maximum.accumulate(t)
    rep.t = t[keep]
    rep.x = np.asarray(xs, dtype=np.float32)[keep]
    rep.y = np.asarray(ys, dtype=np.float32)[keep]
    rep.keys = np.asarray(ks, dtype=np.int32)[keep]
    rep.dropped_frames = int((~keep).sum())
    rep.rng_seed = seed


def sanity_problems(rep: Replay) -> list[str]:
    """Checks that flag replays unfit for training even though they parsed."""
    probs = []
    if rep.n_frames < 50:
        probs.append("too_few_frames")
    if not np.all(np.isfinite(rep.x)) or not np.all(np.isfinite(rep.y)):
        probs.append("non_finite_cursor")
    # Time going backwards by a lot indicates garbage (small negatives happen at song start).
    if len(rep.t) > 1 and np.min(np.diff(rep.t)) < -1000:
        probs.append("time_reversal")
    if np.mean((np.abs(rep.x) > 2000) | (np.abs(rep.y) > 2000)) > 0.2:
        probs.append("cursor_out_of_range")
    return probs
