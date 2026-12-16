"""Turn (beatmap, mods) into per-timestep context features, and replays into targets.

Time grid: one step every STEP_MS of *map time* (replays are stored in map time; DT/HT only change
playback speed, which the model sees through mod flags).

Context features at step t depend only on the beatmap and mods, never on the replay, so the same
function feeds training (with a real replay) and generation (without one).

Layout (CTX_DIM = 88):
  7 object slots x 10: [dt_start, x, y, is_circle, is_slider, is_spinner, dt_end, end_x, end_y, valid]
     slot 0 = most recent finished object, slots 1..6 = current/upcoming objects
     Missing slots (before the first / after the last object) are NOT zeros: zeros read as "an
     object at the screen centre, right now" -- spinner-like -- and the model circled on final
     sliders and drifted off the last note (v3). Past slots now read "long ago" (dt = -2 s) at the
     first object's position, future slots "far away" (dt = +3 s) at the last object's end.
  slider ball: [active, ball_x, ball_y, ball_x(+48ms), ball_y(+48ms)]
  global: [radius/64, preempt/1000, w300/100, w50/100, HR, DT, HT, HD, FL, EZ]
  timing (v4): [time to the next object's start, time since the previous object's end] on a log
     scale reaching 30 s (dt_start above is clipped at 3 s, so in a long break the model could not
     tell how long was left -- it returned late, ~400 ms before the first note), and
     [time left until the map's last object ends] (0..4 s, so the end of the map is visible)
  The timing block is the LAST three columns; the encoder appends them after its other inputs, so
  checkpoints from v3 load with zero weights on them. (They still see the new padding and slider-ball
  defaults, so a v3 model does not play exactly as before on v4 features.)
  Slider ball: when no slider is active its columns point at the next object (they were (0, 0),
  "the screen centre", on every non-slider step).
Positions are normalised as ((x-256)/256, (y-192)/256) so both axes share a scale. Everything is in
*recorded-replay space*: for HR the beatmap is flipped (y' = 384 - y, stack offset added after the
flip, as the game does) and the recorded cursor is used as-is, because .osr cursor data is already
in that space.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..formats.osr import Replay
from ..formats.osu import (Beatmap, apply_mods_to_difficulty, circle_radius, hit_windows, preempt_ms,
                           restack_for_mods, stack_offset)

FEATURE_VERSION = 4
STEP_MS = 16.0
N_NEXT = 6
SLOT_F = 10
N_SLOTS = N_NEXT + 1
SLIDER_F = 5
GLOBAL_F = 10
TIMING_F = 3
CTX_MAIN = N_SLOTS * SLOT_F + SLIDER_F + GLOBAL_F      # the v3 layout (85)
CTX_DIM = CTX_MAIN + TIMING_F
LOG_HORIZON_MS = 30000.0
LEAD_IN_MS = 1000.0
TAIL_MS = 400.0
SLOT_X = [s * SLOT_F + 1 for s in range(N_SLOTS)]  # column of x for each slot (y = x+1)

MOD_HR, MOD_DT, MOD_HT, MOD_HD, MOD_FL, MOD_EZ = 16, 64, 256, 8, 1024, 2


def norm_xy(x, y):
    return (np.asarray(x, dtype=np.float64) - 256.0) / 256.0, (np.asarray(y, dtype=np.float64) - 192.0) / 256.0


def denorm_xy(nx, ny):
    return np.asarray(nx) * 256.0 + 256.0, np.asarray(ny) * 256.0 + 192.0


@dataclass
class MapArrays:
    start: np.ndarray
    end: np.ndarray
    x: np.ndarray
    y: np.ndarray
    ex: np.ndarray
    ey: np.ndarray
    kind: np.ndarray       # 0 circle, 1 slider, 2 spinner
    suffix_min_end: np.ndarray
    radius: float
    preempt: float
    w300: float
    w50: float


def map_arrays(bm: Beatmap, mods: int) -> MapArrays:
    restack_for_mods(bm, mods)
    cs, ar, od, _hp = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)
    hr = bool(mods & MOD_HR)
    n = len(bm.objects)
    a = {k: np.zeros(n) for k in ("start", "end", "x", "y", "ex", "ey")}
    kind = np.zeros(n, dtype=np.int64)
    for i, o in enumerate(bm.objects):
        off = stack_offset(cs, o.stack_height)
        ex, ey = o.end_position
        y, ey = (384 - o.y, 384 - ey) if hr else (o.y, ey)
        x, y, ex, ey = o.x + off, y + off, ex + off, ey + off
        a["start"][i], a["end"][i] = o.time, o.end_time
        a["x"][i], a["y"][i], a["ex"][i], a["ey"][i] = x, y, ex, ey
        kind[i] = 0 if o.is_circle else 1 if o.is_slider else 2
    sme = np.minimum.accumulate(a["end"][::-1])[::-1] if n else np.zeros(0)
    w300, _w100, w50 = hit_windows(od)
    return MapArrays(kind=kind, suffix_min_end=sme, radius=circle_radius(cs), preempt=preempt_ms(ar),
                     w300=w300, w50=w50, **a)


def time_grid(bm: Beatmap, t_end: float | None = None) -> np.ndarray:
    t0 = bm.start_time - LEAD_IN_MS
    t1 = (bm.end_time + TAIL_MS) if t_end is None else t_end
    n = max(int((t1 - t0) // STEP_MS) + 1, 2)
    return t0 + np.arange(n) * STEP_MS


def _slider_ball(bm: Beatmap, mods: int, t: np.ndarray) -> np.ndarray:
    """(T,5): active, ball xy now, ball xy 48 ms later (normalised)."""
    out = np.zeros((len(t), SLIDER_F), dtype=np.float32)
    hr = bool(mods & MOD_HR)
    cs = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)[0]
    for o in bm.objects:
        if not o.is_slider or o.path is None or o.span_duration <= 0:
            continue
        i0 = int(np.searchsorted(t, o.time, side="left"))
        i1 = int(np.searchsorted(t, o.end_time, side="right"))
        if i1 <= i0:
            continue
        off = stack_offset(cs, o.stack_height)
        path = o.path
        seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1] if cum[-1] > 0 else 1.0
        for col, shift in ((1, 0.0), (3, 48.0)):
            tt = np.minimum(t[i0:i1] + shift, o.end_time)
            p = np.clip((tt - o.time) / o.span_duration, 0, o.repeats)
            span = np.minimum(np.floor(p), o.repeats - 1)
            frac = p - span
            frac = np.where(span % 2 == 1, 1 - frac, frac)
            d = frac * total
            bx = np.interp(d, cum, path[:, 0]) + off
            by = np.interp(d, cum, path[:, 1])
            by = (384 - by if hr else by) + off
            nx, ny = norm_xy(bx, by)
            out[i0:i1, col] = nx
            out[i0:i1, col + 1] = ny
        out[i0:i1, 0] = 1.0
    return out


def context_features(bm: Beatmap, mods: int, t: np.ndarray) -> np.ndarray:
    m = map_arrays(bm, mods)
    T = len(t)
    n = len(m.start)
    ctx = np.zeros((T, CTX_DIM), dtype=np.float32)
    # first object that hasn't finished more than 100 ms ago
    i0 = np.searchsorted(m.suffix_min_end, t - 100.0, side="left")
    idx = np.concatenate([(i0 - 1)[:, None], i0[:, None] + np.arange(N_NEXT)[None, :]], axis=1)  # (T,7)
    valid = (idx >= 0) & (idx < n)
    ci = np.clip(idx, 0, max(n - 1, 0))
    if n:
        sx, sy = norm_xy(m.x[ci], m.y[ci])
        ex, ey = norm_xy(m.ex[ci], m.ey[ci])
        dts = np.clip((m.start[ci] - t[:, None]) / 1000.0, -2, 3)
        dte = np.clip((m.end[ci] - t[:, None]) / 1000.0, -2, 3)
        k = m.kind[ci]
        before, after = idx < 0, idx >= n
        # missing slots: "long ago" at the first object / "far in the future" at the last object's end
        lx, ly = norm_xy(m.ex[n - 1], m.ey[n - 1])
        fx, fy = norm_xy(m.x[0], m.y[0])
        sx = np.where(after, lx, np.where(before, fx, sx))
        sy = np.where(after, ly, np.where(before, fy, sy))
        ex = np.where(after, lx, np.where(before, fx, ex))
        ey = np.where(after, ly, np.where(before, fy, ey))
        dts = np.where(after, 3.0, np.where(before, -2.0, dts))
        dte = np.where(after, 3.0, np.where(before, -2.0, dte))
        v = valid.astype(np.float32)
        slot = np.stack([dts, sx, sy, (k == 0) * v, (k == 1) * v, (k == 2) * v, dte, ex, ey, v], axis=-1)
        ctx[:, : N_SLOTS * SLOT_F] = slot.reshape(T, -1)
    ball = _slider_ball(bm, mods, t)
    # no active slider: the ball columns used to be (0, 0) = "the screen centre" on every other step
    # (also after the last object); point them at the next object instead
    idle = ball[:, 0] == 0
    nx_col = SLOT_F + 1
    ball[idle, 1] = ball[idle, 3] = ctx[idle, nx_col]
    ball[idle, 2] = ball[idle, 4] = ctx[idle, nx_col + 1]
    ctx[:, N_SLOTS * SLOT_F: N_SLOTS * SLOT_F + SLIDER_F] = ball
    g = N_SLOTS * SLOT_F + SLIDER_F
    ctx[:, g:CTX_MAIN] = [m.radius / 64, m.preempt / 1000, m.w300 / 100, m.w50 / 100,
                          bool(mods & MOD_HR), bool(mods & MOD_DT), bool(mods & MOD_HT), bool(mods & MOD_HD),
                          bool(mods & MOD_FL), bool(mods & MOD_EZ)]
    if n:
        ctx[:, CTX_MAIN:] = timing_features(m, t)
    return ctx


def _logt(ms):
    return np.clip(np.log1p(np.maximum(ms, 0.0) / 250.0) / math.log1p(LOG_HORIZON_MS / 250.0), 0.0, 1.0)


def timing_features(m: MapArrays, t: np.ndarray) -> np.ndarray:
    """(T,3): log time to the next object's start, log time since the previous object's end (both
    reaching 30 s), and time left until the last object ends (0..4 s, scaled to 0..1)."""
    n = len(m.start)
    nxt = np.searchsorted(m.start, t, side="left")              # first object starting at/after t
    to_next = np.where(nxt < n, m.start[np.minimum(nxt, n - 1)] - t, LOG_HORIZON_MS)
    # previous object end: the latest end among objects that started before t
    prev_end = np.maximum.accumulate(m.end)
    pi = nxt - 1
    since = np.where(pi >= 0, t - prev_end[np.maximum(pi, 0)], LOG_HORIZON_MS)
    left = np.clip((m.end.max() - t) / 4000.0, 0.0, 1.0)
    return np.stack([_logt(to_next), _logt(since), left], axis=1).astype(np.float32)


HALF_MS = STEP_MS / 2


def replay_targets(rep: Replay, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cursor (T,2) normalised and keys (T,4) uint8 on the grid.

    Keys are resolved at half-steps (8 ms): columns [A_left, A_right, B_left, B_right] where
    A = (t-8, t] and B = (t, t+8]; left = M1/K1, right = M2/K2. A key counts as held in a half if
    any frame inside it was held (short taps are never lost), or, with no frame inside, if the last
    earlier frame was held. Generated frames are placed at the half centres (t-4, t+4), so press
    times are unbiased with error in [-4, 4) ms.
    The cursor is used as recorded (already in HR space for HR plays)."""
    y = rep.y.astype(np.float64)
    # replay frames sometimes repeat timestamps; np.interp needs increasing x
    rt = rep.t + np.arange(len(rep.t)) * 1e-6
    cx = np.interp(t, rt, rep.x.astype(np.float64))
    cy = np.interp(t, rt, y)
    nx, ny = norm_xy(cx, cy)
    k = rep.keys.astype(np.int64)
    keys = np.zeros((len(t), 4), dtype=np.uint8)
    for half, (a, b_) in enumerate(((-HALF_MS, 0.0), (0.0, HALF_MS))):
        lo_i = np.searchsorted(rep.t, t + a, side="right")
        hi_i = np.searchsorted(rep.t, t + b_, side="right")
        for bit, col in ((1, 0), (2, 1)):
            held = (k & bit) != 0
            c = np.concatenate([[0], np.cumsum(held)])
            any_in = (c[hi_i] - c[lo_i]) > 0
            carry = held[np.clip(lo_i - 1, 0, len(held) - 1)] & (hi_i == lo_i)
            keys[:, half * 2 + col] = (any_in | carry).astype(np.uint8)
    return np.stack([nx, ny], axis=1).astype(np.float32), keys


def cache_key(file_md5: str) -> str:
    return f"v{FEATURE_VERSION}_{file_md5}"


def build_example(rep: Replay, bm: Beatmap) -> dict:
    t_end = min(float(rep.t[-1]), bm.end_time + TAIL_MS)
    t = time_grid(bm, t_end)
    t = t[t >= rep.t[0]]
    if len(t) < 64:
        raise ValueError("replay covers too little of the map")
    ctx = context_features(bm, rep.mods, t)
    cur, keys = replay_targets(rep, t)
    return {"t": t.astype(np.float64), "ctx": ctx.astype(np.float16), "cur": cur, "keys": keys}


def save_example(path: Path, ex: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **ex, **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})
    tmp.replace(path)


def load_example(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
