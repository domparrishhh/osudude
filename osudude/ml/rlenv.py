"""The game as a batched training environment: many maps played in lock-step, judged as they go.

A `MapPool` holds maps as flat arrays (model features, objects, slider and spinner timelines).
`BatchJudge` judges B plays at once with the rules of analysis/judge.py and analysis/hp.py (note
lock, hit windows, slider tracking, spinners, combo, health) and pays a reward the moment something
is judged. Those two modules stay the reference: tests/test_rl.py and scripts/check_rlenv.py compare
them play by play, and every evaluation and promotion uses the reference, never this one.

Torch-free, so maps can be prepared in worker processes.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..analysis import hp as HP
from ..analysis.judge import EARLY_MISS_MS, NOTE_LOCK_LOOKBACK, tail_check_time
from ..formats.osu import (apply_mods_to_difficulty, difficulty_range, hit_windows, parse_beatmap,
                           stack_offset)
from . import spinners
from .fingers import rate_of, tap_paces
from .features import LEAD_IN_MS, STEP_MS, TAIL_MS, context_features, map_arrays

HALF = STEP_MS / 2
Q = STEP_MS / 4
LANES = 2               # sliders that can be active at once; maps needing more are not practised

# What each judgement is worth. See docs/rewards.md for the reasoning and worked examples.
#
# Accuracy part: a note is worth what it is worth in accuracy (300 = 1, 100 = 1/3, 50 = 1/6).
# On top of that, anything that breaks the combo costs
#     brk  +  combo_w * n / (n + combo_half)         n = combo lost
# and every change of the health bar is paid as the change of  -health_w * (1 - health)^2 :
# next to nothing when the bar is full, a lot when the play is about to fail. Failing costs `fail`.
REWARD = {
    "r300": 1.0, "r100": 1 / 3, "r50": 1 / 6,
    "clean": 0.1,            # extra for a perfectly timed 300, falling to 0 at the edge of its window
    "brk": 0.3, "combo_w": 0.8, "combo_half": 50.0,
    "health_w": 1.5, "fail": 3.0,
    # sliders are worth 1 like any note: half for the head, half shared by ticks, repeats and the end.
    # The first part missed also costs `drop` (the 300 becomes a 100) -- once, however long the slider.
    "head": 0.5, "body": 0.5, "drop": 0.25,
    # spinners (the user's curve, 2026-12-14), real-time counterclockwise RPM, see spinners.py: 300 is the
    # baseline and pays nothing; slower costs, more the slower; 310 is good; full pay from spin_full (330)
    # to 390. Faster than players normally spin is no better: spin_over above that the pay is gone, spin_wild
    # above it costs. spin_rate a second, at most spin_cap per spinner either way. A clear at 300+ on average
    # adds `clear`, an average in SPIN_GOAL_RPM adds `goal`.
    "spin_rate": 1.5, "spin_cap": 1.5, "spin_floor": 200.0, "spin_base": 300.0, "spin_good": 310.0, "good_pay": 0.3,
    "spin_full": 330.0, "spin_over": 40.0, "spin_wild": 90.0, "spin_catch": 50.0, "clear": 0.4, "goal": 0.6, "wrong_way": 0.5,
    # what the spinner's own 300 is worth, like any note's: owed evenly over the spinner, paid back turn by
    # turn until it is cleared. A cleared spinner nets 0 here, an untouched one -spin_fill
    "spin_fill": 0.0,
    # circles under this radius (px) cost up to spin_small of the full pay, the more the smaller. Nothing else
    # cares how wide they are, and r069 had shrunk them to 10 px: top-1000 players' median is 45, and only 1% of
    # their spinners are under 13. A cost of its own: as a factor on the speed pay (the first r073) it took away
    # most of the reason to be fast
    "spin_radius": 30.0, "spin_small": 0.5,
}
SPIN_GOAL_RPM = (320.0, 400.0)   # the upper end moves up with the band where a spinner needs it
SLIDER_DRAINS = 3            # at most this many missed parts of one slider drain health in training. In the
                             # game every missed tick does, but then one 63-tick slider would outweigh
                             # everything around it; evaluation uses the real rule
SPIN_GRACE_MS = 250.0        # real time from a spinner's start in which being slow costs nothing (spin-up)
SPIN_SMOOTH_MS = 80.0        # speed is a running average over about this long, not one 8 ms twitch
REFAIL_S = 5.0               # after a fail the bar is refilled; no second fail within this time
N_STATE = 4                  # what the critic is told besides the policy's memory (BatchJudge.state)


def spin_pay(rpm, rw=REWARD, fast=spinners.FAST_RPM):
    return spinners.pay(rpm, rw, fast)


# Mods a training map may be practised with (rl.py, mod_practice) and how often: what the user plays live comes first.
# 15 Dec 2026: 72% of training maps and 76% of the promotion gate were NoMod, HDHRDT 3.9% and 1%
PRACTICE_MODS = ((88, 0.35), (72, 0.25), (24, 0.2), (64, 0.1), (16, 0.1))
PRACTICE_STARS = 7.5          # ... if the map is no harder than this with them (90% of top players' passes are)






def map_timeline(bm, mods: int, seg: int = 1, features: bool = True, strict: bool = True) -> dict | None:
    """Everything BatchJudge needs to know about a map. strict: None if more sliders overlap than it can
    follow; otherwise those beyond LANES are left out (good enough for what the model sees while playing)."""
    objs = bm.objects
    cs, _ar, od, hp_set = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)
    t0 = bm.start_time - LEAD_IN_MS
    n = max(int((bm.end_time + TAIL_MS - t0) // STEP_MS) + 1, 2)
    T = int(math.ceil(n / seg) * seg)             # whole segments: maps only ever change between them
    t = t0 + np.arange(T) * STEP_MS
    ctx = context_features(bm, mods, t).astype(np.float16) if features else np.zeros((T, 0), np.float16)
    m = map_arrays(bm, mods)                      # also restacks for the mods
    w = [math.floor(v) - 0.5 for v in hit_windows(od)]
    hr = bool(mods & 16)
    rate = 1.5 if mods & (64 | 512) else 0.75 if mods & 256 else 1.0
    H = 2 * T
    th0 = t0 - Q                                  # judged instants: t-4 and t+4 of every step
    th = th0 + HALF * np.arange(H)
    A = {"ball": np.zeros((H, LANES, 2), np.float32), "slider": np.zeros((H, LANES), np.int32),
         "mid": np.zeros((H, LANES), np.uint8), "rep": np.zeros((H, LANES), np.uint8),
         "tail": np.zeros((H, LANES), np.uint8), "share": np.zeros((H, LANES), np.float32),
         "spin": np.zeros(H, np.int16), "spin_w": np.zeros(H, np.float32), "spin_s": np.zeros(H, np.float32),
         "spin_need": np.zeros(H, np.float32), "spin_req": np.full(H, -1, np.int16), "spin_ms": np.zeros(H, np.float32), "drain": np.ones(T, np.float32),
         "pace": tap_paces(bm, mods, t)}
    free = [-np.inf] * LANES
    first_i = max(int((objs[0].time - th0) // HALF), 0)
    A["drain"][: first_i // 2] = 0
    for s, e in HP.break_spans(bm):
        A["drain"][max(int(math.ceil((s - t0) / STEP_MS)), 0): max(int((e - t0) // STEP_MS), 0)] = 0
    A["drain"][max(int((objs[-1].end_time - t0) // STEP_MS), 0):] = 0
    click = [i for i, o in enumerate(objs) if not o.is_spinner]
    order = {i: k for k, i in enumerate(click)}
    for i, o in enumerate(objs):
        a = min(max(int(math.ceil((o.time - th0) / HALF)), 0), H)
        b = min(int((o.end_time - th0) // HALF) + 1, H)
        if o.is_spinner:
            if b <= a:
                continue
            real_s = (o.end_time - o.time) / 1000.0 / rate
            A["spin"][a:b] = i % 30000 + 1
            A["spin_w"][a:b] = 1.0 / (b - a)
            A["spin_s"][a:b] = real_s
            A["spin_req"][b - 1] = min(int((o.end_time - o.time) / 1000.0 * difficulty_range(od, 3, 5, 7.5)), 32000)
            A["spin_ms"][b - 1] = o.end_time - o.time
            A["spin_need"][a:b] = max(A["spin_req"][b - 1] + 1, 0) if A["spin_req"][b - 1] > 0 else 0      # half turns for a 300
        elif o.is_slider:
            lane = next((k for k in range(LANES) if free[k] < o.time), None)
            if lane is None:
                if strict:
                    return None
                continue
            free[lane] = o.end_time
            off = stack_offset(cs, o.stack_height)
            checks = [(x, "mid") for x in o.tick_times]
            checks += [(o.time + k * o.span_duration, "rep") for k in range(1, o.repeats)]
            checks.append((tail_check_time(o), "tail"))
            if b > a:
                p = np.asarray([o.position_at(float(x)) for x in th[a:b]], dtype=np.float64)
                A["ball"][a:b, lane, 0] = p[:, 0] + off
                A["ball"][a:b, lane, 1] = (384 - p[:, 1] if hr else p[:, 1]) + off
            A["slider"][a:max(b, a), lane] = order[i] + 1
            for ct, kind in checks:
                k = min(max(int((ct - th0) // HALF), 0), H - 1)
                A[kind][k, lane] = min(int(A[kind][k, lane]) + 1, 255)
                A["share"][k, lane] = 1.0 / len(checks)
                A["slider"][k, lane] = order[i] + 1          # sliders shorter than a frame still get judged
    # Note lock: the time before which clicking note i does nothing (judge.analyze), and whether note
    # i + 1 overlaps note i, so it can be clicked while note i is still waiting
    lock = np.full(len(click) + 1, -np.inf)
    over = np.zeros(len(click) + 1, bool)
    fin = lambda o: tail_check_time(o) if o.is_slider else o.end_time if o.is_spinner else -np.inf  # noqa: E731
    for k, i in enumerate(click):
        for j in range(max(i - NOTE_LOCK_LOOKBACK, 0), i):
            if objs[j].end_time + 3 < objs[i].time:
                lock[k] = max(lock[k], fin(objs[j]))
        if i and objs[i - 1].stack_height > 0:
            lock[k] = max(lock[k], fin(objs[i - 1]))
        if k + 1 < len(click):
            over[k] = objs[i].end_time + 3 >= objs[click[k + 1]].time
    drop, normal, combo_end = HP.calibrate(bm, mods)
    last = [i + 1 == len(objs) or objs[i + 1].new_combo for i in click] + [False]
    return {**A, "ctx": ctx, "T": T, "th0": th0,
            "ct": np.append(m.start[click], np.inf), "cx": np.append(m.x[click], 0.0), "cy": np.append(m.y[click], 0.0),
            "cs": np.append([objs[i].is_slider for i in click], False).astype(bool),
            "lock": lock, "over": over, "last": np.asarray(last, bool),
            "par": np.asarray([w[0], w[1], w[2], m.radius, rate, drop * STEP_MS, normal, combo_end,
                               HP.miss_cost(hp_set), HP.element_miss_cost(hp_set)], np.float64)}


FLAT = ("ctx", "ball", "slider", "mid", "rep", "tail", "share", "spin", "spin_w", "spin_s", "spin_req", "spin_ms", "spin_need", "drain", "pace")
CLICK = ("ct", "cx", "cy", "cs", "lock", "over", "last")


class MapPool:
    """Maps concatenated into flat arrays; a row of the batch is an offset into them."""

    def __init__(self, maps: list[dict], keys: list[tuple[str, int]]):
        self.keys = keys
        self.T = np.asarray([m["T"] for m in maps], np.int64)
        self.base = np.concatenate([[0], np.cumsum(self.T)[:-1]]).astype(np.int64)
        nc = np.asarray([len(m["ct"]) for m in maps], np.int64)
        self.cbase = np.concatenate([[0], np.cumsum(nc)[:-1]]).astype(np.int64)
        for k in FLAT + CLICK:
            setattr(self, k, np.concatenate([m.pop(k) for m in maps]))
        self.th0 = np.asarray([m["th0"] for m in maps])
        self.par = np.stack([m["par"] for m in maps])

    def __len__(self):
        return len(self.T)



class BatchJudge:
    """Judging state of B plays. `judge` takes one segment (L steps) of every row."""

    COUNTS = ("n300", "n100", "n50", "miss", "elem_hit", "head_miss", "tick_miss", "tail_miss",
              "spinners", "spin_clear", "spin_rpm", "spin_good", "spin_goal", "spin_cw", "fails", "max_combo", "slips")

    def __init__(self, pool: MapPool, B: int, reward: dict | None = None, slips=None, rng=None):
        """slips (B,): chance that a press which would have hit a note does not count, as if the aim had
        been just off. Training only: it is how recovering from a miss gets practised (see rl.py)."""
        self.pool, self.B = pool, B
        self.slips = slips if slips is not None and np.any(slips) else None
        self.rng = rng or np.random.default_rng(0)
        self.rw = {**REWARD, **(reward or {})}
        z = lambda dt=np.float64, *s: np.zeros((B, *s), dt)  # noqa: E731
        self.map, self.pos, self.ptr = z(np.int64), z(np.int64), z(np.int64)
        self.taken = z(bool)                        # the note after `ptr` was already hit (overlaps)
        self.k_prev, self.k_b = z(np.int64), z(np.int64)     # keys at the last instant / of the last half step
        self.track = z(np.int64, LANES)             # slider followed in each lane (0 = none)
        self.dropped = z(np.int64, LANES)           # slider whose first missed part was already charged
        self.head_ok = z(np.int64, LANES)           # the last two sliders whose head was hit
        self.lost = z(np.float64, LANES)            # parts of the current slider missed so far
        self.lane = z(np.int64, LANES)              # the slider `lost` counts for
        self.ang, self.rot = z(), z()
        self.rpm, self.spun = z(), z()              # smoothed spinner speed; instants spent in this spinner
        self.combo, self.hp, self.worst = z(), z() + 1.0, z(np.int64) + 300
        self.safe = z()                             # steps until another fail can count
        self.since_miss = z() + 1e3                 # steps since the last miss
        self.xy = z(np.float64, 2)                  # cursor at the previous step (osu!px)
        self.first = z(bool) | True
        self._i = self._L = 0                       # step within the segment being judged, its length
        self.counts = {k: z() for k in self.COUNTS}

    def reset(self, rows, maps, pos):
        """Start `rows` on `maps` at step `pos` (0 = the beginning)."""
        p = self.pool
        self.map[rows], self.pos[rows] = maps, pos
        for r, m, s in zip(rows, maps, pos):
            c0 = p.cbase[m]
            c1 = p.cbase[m + 1] if m + 1 < len(p) else len(p.ct)
            self.ptr[r] = c0 + np.searchsorted(p.ct[c0:c1], p.th0[m] + s * STEP_MS, side="left") if s else c0
        for a in (self.k_prev, self.k_b, self.track, self.dropped, self.head_ok, self.lost, self.lane, self.rpm, self.spun, self.ang, self.rot, self.combo,
                  self.safe, self.taken):
            a[rows] = 0
        self.hp[rows], self.worst[rows] = 1.0, 300
        self.since_miss[rows] = 1e3
        self.xy[rows] = (256.0, 192.0)
        self.first[rows] = True
        for v in self.counts.values():
            v[rows] = 0

    def done(self):
        return self.pos >= self.pool.T[self.map]

    def state(self):
        """(B, N_STATE) for the critic: health, combo, drain per second, cost of a miss."""
        par = self.pool.par[self.map]
        return np.stack([self.hp, self.combo / (self.combo + 50.0), par[:, 5] * (1000 / STEP_MS), par[:, 8]], 1).astype(np.float32)

    def seen(self):
        """(B, SEEN_DIM) what a player notices about their own play, for the policy: when the first note
        not yet hit or missed is due (negative = overdue), how long it stays locked, and whether a note was
        just missed. Without it the model cannot know that a missed note still blocks the next one: 19% of
        r060's misses on hard maps were presses right on a note that was locked by the miss before it."""
        p = self.pool
        now = p.th0[self.map] + Q + (self.pos + self._i) * STEP_MS
        due, lock = p.ct[self.ptr] - now, p.lock[self.ptr] - now
        return np.stack([np.clip(due / 200.0, -1.0, 2.0), np.clip(lock / 200.0, 0.0, 1.0), np.exp(-self.since_miss / 30.0)],
                        1).astype(np.float32)

    def index(self, L: int):
        """Flat step indices (B, L) of the coming segment."""
        return (self.pool.base[self.map] + self.pos)[:, None] + np.arange(L)

    # ---------------------------------------------------------------- what a judgement does ----
    def _health(self, j, d):
        """Change the health of rows j by d (a fail refills the bar) and pay for it."""
        h = self.hp[j]
        n = np.minimum(h + d, 1.0)
        dead = n <= 0
        if dead.any():
            real = dead & (self.safe[j] <= 0)
            k = j[real]
            self.r[k] -= self.rw["fail"]
            self.counts["fails"][k] += 1
            self.safe[k] = REFAIL_S * 1000 / STEP_MS * self.par[k, 4]
            n = np.where(real, 1.0, np.maximum(n, 0.01))
            self.r[j] += np.where(real, 0.0, self.rw["health_w"] * ((1 - h) ** 2 - (1 - n) ** 2))
        else:
            self.r[j] += self.rw["health_w"] * ((1 - h) ** 2 - (1 - n) ** 2)
        self.hp[j] = n

    def _hit(self, j, n=1):
        self.combo[j] += n
        self.counts["max_combo"][j] = np.maximum(self.counts["max_combo"][j], self.combo[j])

    def _break(self, j):
        c = self.combo[j]
        self.r[j] -= self.rw["brk"] + self.rw["combo_w"] * c / (c + self.rw["combo_half"])
        self.combo[j] = 0

    def _note_end(self, j, o, res):
        """Health for a finished note `o` with result res, and for the end of its colour combo."""
        g = self.par[j, 6] * np.where(res == 300, HP.GAIN[300], np.where(res == 100, HP.GAIN[100], HP.GAIN[50]))
        g = np.where(res == 0, -self.par[j, 8], g)
        worst = np.minimum(self.worst[j], res)
        last = self.pool.last[o]
        g += np.where(last & (res > 0), self.par[j, 7] * np.where(worst == 300, HP.GEKI, np.where(worst == 100, HP.KATU, HP.MU)), 0.0)
        self.worst[j] = np.where(last, 300, worst)
        self._health(j, g)

    def _advance(self, j):
        self.ptr[j] += 1 + self.taken[j]
        self.taken[j] = False

    def _miss(self, j, o):
        """Notes `o` of rows j were not hit (window over, or clicked far too early)."""
        sl = self.pool.cs[o]
        self.since_miss[j] = 0
        self._break(j)
        self.counts["miss"][j] += ~sl
        self.counts["head_miss"][j] += sl
        c, s = j[~sl], j[sl]
        if len(c):
            self._note_end(c, o[~sl], np.zeros(len(c), np.int64))
        if len(s):
            sid = o[sl] - self.pool.cbase[self.map[s]] + 1
            # a tick can be missed before the late head is given up on: one break per slider
            self.r[s] += np.where((self.dropped[s] == sid[:, None]).any(1), self.rw["brk"], 0.0)
            self._drop(s, sid)
            self._health(s, -self.par[s, 9])

    def _drop(self, j, sid):
        """Charge the lost 300 of slider `sid` unless an earlier miss in it already did."""
        new = ~(self.dropped[j] == sid[:, None]).any(1)
        k = j[new]
        self.r[k] -= self.rw["drop"]
        self.dropped[k, 1] = self.dropped[k, 0]
        self.dropped[k, 0] = sid[new]

    # ---------------------------------------------------------------- one segment --------------
    def judge(self, x, y, ka, kb):
        """x, y (L, B) cursor in osu!px; ka, kb (L, B) key state 0..3 in each half of the step.
        Returns rewards (L, B) and the state before every step (L, B, N_STATE) for the critic, and
        advances the plays by L steps."""
        L, B = x.shape
        out, state = np.zeros((L, B), np.float32), np.zeros((L, B, N_STATE), np.float32)
        self.begin(L)
        for i in range(L):
            state[i] = self.state()
            out[i] = self.step(x[i], y[i], ka[i], kb[i])
        self.end()
        return out, state

    def begin(self, L: int):
        """Look up the next L steps of every play's map. Then call step() L times, and end()."""
        p = self.pool
        par = self.par = p.par[self.map]
        base = p.base[self.map] + self.pos
        self._tm0 = p.th0[self.map] + (self.pos * 2 - 1) * HALF
        h = self._h = np.clip(2 * base[:, None] + np.arange(-1, 2 * L), 0, len(p.spin) - 1)
        self._G = {k: getattr(p, k)[h] for k in ("slider", "mid", "rep", "tail", "spin", "spin_req")}
        over = 2 * self.pos[:, None] + np.arange(-1, 2 * L) >= 2 * p.T[self.map][:, None]
        if over.any():                  # past the end of its map (a shorter one in the batch): nothing there
            for k, v in self._G.items():
                v[over] = -1 if k == "spin_req" else 0
        self._any_sl = self._G["slider"].any(2).any(0)
        self._any_sp = (self._G["spin"] > 0).any(0)
        self._drains = p.drain[np.minimum(base[:, None] + np.arange(L), len(p.drain) - 1)] * ~over[:, 1::2]
        self._L, self._i = L, 0

    def end(self):
        self.pos = self.pos + self._i
        self._i = 0

    def step(self, cx, cy, ka, kb):
        """Judge one step: the second half of the previous one (its frame needs this step's cursor), then
        the first half of this one. Returns the reward (B,)."""
        i, par, p = self._i, self.par, self.pool
        w300, w100, w50, rad, rate, drain = par[:, 0], par[:, 1], par[:, 2], par[:, 3], par[:, 4], par[:, 5]
        px, py = self.xy[:, 0], self.xy[:, 1]
        self.r = np.zeros(self.B)
        dr = np.nonzero(self._drains[:, i])[0]
        if len(dr):
            self._health(dr, -drain[dr])
        self.safe -= 1
        self.since_miss += 1
        for half in (0, 1):
            if half == 0:
                hx, hy, k = px + 0.25 * (cx - px), py + 0.25 * (cy - py), self.k_b
                frame = ~self.first
            else:
                hx, hy, k = cx + 0.25 * (px - cx), cy + 0.25 * (py - cy), ka
                # like a saved replay, the first half of a step has a frame only if a key changes
                # there (play.Generated.frames): slider tracking sees exactly those frames
                frame = (ka != self.k_b) | self.first
            col = 2 * i + half
            tm = self._tm0 + col * HALF
            while True:                                   # notes whose window has passed
                j = np.nonzero(tm > p.ct[self.ptr] + w50)[0]
                if not len(j):
                    break
                self._miss(j, self.ptr[j])
                self._advance(j)
            pressed = k & ~self.k_prev & 3
            npress = (pressed & 1) + (pressed >> 1)
            for n in (1, 2):
                j = np.nonzero(npress >= n)[0]
                if not len(j):
                    break
                self._press(j, tm[j], hx[j], hy[j], w300, w100, w50, rad)
            held = k > 0
            if self._any_sl[col]:
                self._sliders(self._G, self._h, col, frame, held, hx, hy, rad)
            a = np.arctan2(hy - 192.0, hx - 256.0)
            if self._any_sp[col]:
                self._spinners(self._G, self._h, col, a, held, rate, np.hypot(hx - 256.0, hy - 192.0))
            self.ang = a
            self.k_prev = k
        self.k_b = kb
        self.first = np.zeros(self.B, bool)
        self.xy = np.stack([cx, cy], 1)
        self._i = i + 1
        return self.r

    def _press(self, j, tm, x, y, w300, w100, w50, rad):
        p, rw, C = self.pool, self.rw, self.counts
        o = self.ptr[j]
        near = lambda q: (p.ct[q] - tm <= EARLY_MISS_MS) & (np.hypot(x - p.cx[q], y - p.cy[q]) <= rad[j])  # noqa: E731
        on = near(o)
        nxt = np.zeros(len(j), bool)
        ov = p.over[o] & ~on & ~self.taken[j]
        if ov.any():
            nxt = ov & near(np.minimum(o + 1, len(p.ct) - 1))
        o = o + nxt
        ok = (on | nxt) & (tm >= p.lock[o])
        j, o, nxt, d = j[ok], o[ok], nxt[ok], tm[ok] - p.ct[o[ok]]
        if not len(j):
            return
        if self.slips is not None:
            slip = (d >= -w50[j]) & (self.rng.random(len(j)) < self.slips[j])
            C["slips"][j] += slip
            j, o, nxt, d = j[~slip], o[~slip], nxt[~slip], d[~slip]
        early = d < -w50[j]
        if early.any():
            self._miss(j[early], o[early])
        g, go, ad = j[~early], o[~early], np.abs(d[~early])
        if len(g):
            sl = p.cs[go]
            g300, g100 = ad <= w300[g], ad <= w100[g]
            res = np.where(g300, 300, np.where(g100, 100, 50))
            clean = rw["clean"] * np.maximum(1 - ad / w300[g], 0.0)
            self.r[g] += np.where(sl, rw["head"] + 0.5 * clean,
                                  np.where(g300, rw["r300"] + clean, np.where(g100, rw["r100"], rw["r50"])))
            self._hit(g)
            C["n300"][g] += ~sl & g300
            C["n100"][g] += ~sl & ~g300 & g100
            C["n50"][g] += ~sl & ~g100
            C["elem_hit"][g] += sl
            c = ~sl
            if c.any():
                self._note_end(g[c], go[c], res[c])
            if sl.any():
                s = g[sl]
                self.head_ok[s, 1] = self.head_ok[s, 0]
                self.head_ok[s, 0] = go[sl] - p.cbase[self.map[s]] + 1
                self._health(s, par_gain(self.par, s, HP.REPEAT))
        self._advance(j[~nxt])
        self.taken[j[nxt]] = True

    def _sliders(self, G, hidx, col, frame, held, hx, hy, rad):
        p, rw, C = self.pool, self.rw, self.counts
        for lane in range(LANES):
            sid = G["slider"][:, col, lane]
            if not (sid.any() or self.track[:, lane].any()):
                continue
            ball = p.ball[hidx[:, col], lane]
            dist = np.hypot(hx - ball[:, 0], hy - ball[:, 1])
            same = (sid == self.track[:, lane]) & (sid > 0)
            on = held & (sid > 0) & (dist <= np.where(same, 2.4 * rad, rad))
            self.track[:, lane] = np.where(frame, np.where(on, sid, 0), np.where(same, sid, 0))
            for kind in ("mid", "rep", "tail"):
                j = np.nonzero(G[kind][:, col, lane])[0]
                if not len(j):
                    continue
                n, s = G[kind][j, col, lane].astype(np.float64), sid[j]
                ok = self.track[j, lane] == s
                hit, bad = j[ok], j[~ok]
                if len(hit):
                    self.r[hit] += n[ok] * p.share[hidx[hit, col], lane] * rw["body"]
                    self._hit(hit, n[ok])
                    C["elem_hit"][hit] += n[ok]
                    self._health(hit, n[ok] * par_gain(self.par, hit, HP.TICK if kind == "mid" else HP.REPEAT))
                if len(bad):
                    C["tail_miss" if kind == "tail" else "tick_miss"][bad] += n[~ok]
                    if kind != "tail":
                        # losing the same slider again and again is one break: after the first, only
                        # what little combo was rebuilt is at stake (_break's flat part is charged once)
                        again = (self.dropped[bad] == s[~ok][:, None]).any(1)
                        self.r[bad] += np.where(again, rw["brk"], 0.0)
                        self._break(bad)
                    self._drop(bad, s[~ok])
                    before = np.where(self.lane[bad, lane] == s[~ok], self.lost[bad, lane], 0.0)
                    self.lane[bad, lane], self.lost[bad, lane] = s[~ok], before + n[~ok]
                    self._health(bad, -np.clip(SLIDER_DRAINS - before, 0, n[~ok]) * self.par[bad, 9])
                if kind == "tail":                # the slider is over: its 300/100/50 counts for health
                    lost = (self.dropped[j] == s[:, None]).any(1)
                    head = (self.head_ok[j] == s[:, None]).any(1)
                    res = np.where(~lost, 300, np.where(head | ok, 100, 0))
                    self._note_end(j, p.cbase[self.map[j]] + s - 1, res)

    def _spinners(self, G, hidx, col, a, held, rate, radius):
        p, rw, C = self.pool, self.rw, self.counts
        sp = G["spin"][:, col] > 0
        j = np.nonzero(sp)[0]
        if not len(j):
            return
        start = p.spin[np.maximum(hidx[j, col] - 1, 0)] != p.spin[hidx[j, col]]
        da = (a[j] - self.ang[j] + np.pi) % (2 * np.pi) - np.pi
        # counterclockwise on screen = falling angle (y points down, and HR flips the map, not the
        # cursor); capped like stable's disc at 477 RPM of map time
        turn = np.where(start, 0.0, np.clip(-da * held[j], -0.05 * HALF, 0.05 * HALF)) / (2 * np.pi)
        before = np.where(start, 0.0, self.rot[j])
        self.rot[j] = after = before + turn
        now = turn * (60000.0 / HALF) * rate[j]
        self.spun[j] = n = np.where(start, 0.0, self.spun[j]) + 1
        # plain average at first, then a running one
        self.rpm[j] = rpm = np.where(start, 0.0, self.rpm[j]) + (now - np.where(start, 0.0, self.rpm[j])) / np.minimum(n, SPIN_SMOOTH_MS / HALF)
        at = hidx[j, col]
        fast = spinners.fast_rpm(p.spin_need[at], p.spin_s[at])
        # a slow start may be made up for: until the average is back in the band, its top is higher
        avg = after / np.maximum(n * HALF / 60000.0, 1e-9) * rate[j]
        band, fast = fast, fast + np.where(avg < rw["spin_full"], rw["spin_catch"], 0.0)
        pay = spin_pay(rpm, rw, fast)
        pay = np.where(n * HALF / rate[j] < SPIN_GRACE_MS, np.maximum(pay, 0.0), pay)
        if rw["spin_radius"]:
            pay = pay - rw["spin_small"] * np.clip(1.0 - radius[j] / rw["spin_radius"], 0.0, 1.0)
        self.r[j] += np.minimum(rw["spin_rate"] * p.spin_s[at], rw["spin_cap"]) * p.spin_w[at] * pay
        if rw["spin_fill"]:
            need = p.spin_need[at]
            part = lambda turns: np.clip(2 * turns / np.maximum(need, 1), 0.0, 1.0)  # noqa: E731
            self.r[j] += np.where(need > 0, rw["spin_fill"] * (part(after) - part(before) - p.spin_w[at]), 0.0)
        half = np.floor(np.abs(after) * 2) - np.floor(np.abs(before) * 2)
        up = half > 0
        if up.any():
            self._health(j[up], half[up] * par_gain(self.par, j[up], HP.SPIN))
        req = G["spin_req"][j, col]
        e = req >= 0
        if e.any():
            j, req, turns, fast = j[e], req[e], after[e], band[e]
            ms = p.spin_ms[hidx[j, col]]
            half = np.floor(np.abs(turns) * 2 + 1e-9)
            res = np.where((req <= 0) | (half > req), 300, np.where(half > req - 2, 100, np.where((half >= req * 0.25) & (half > 0), 50, 0)))
            long_ = ms >= 500
            avg = turns / np.maximum(ms / 60000.0, 1e-9) * rate[j]
            ccw = turns > 0
            goal = ccw & (avg >= SPIN_GOAL_RPM[0]) & (avg <= SPIN_GOAL_RPM[1] + fast - spinners.FAST_RPM)
            clear = (res == 300) & (avg >= rw["spin_base"])
            self.r[j] += np.where(ccw | ~long_, np.where(clear, rw["clear"], 0.0) + np.where(goal, rw["goal"], 0.0),
                                  -rw["wrong_way"])
            C["spinners"][j] += long_
            C["spin_clear"][j] += long_ & (res == 300)
            C["spin_goal"][j] += long_ & goal
            C["spin_good"][j] += long_ & (avg >= rw["spin_good"])
            C["spin_rpm"][j] += long_ * avg
            C["spin_cw"][j] += long_ & (turns < 0)
            bad = res == 0
            if bad.any():
                self._break(j[bad])
                self._health(j[bad], -self.par[j[bad], 8])
            if (~bad).any():
                g = j[~bad]
                self._hit(g)
                # spinners start and end a colour combo of their own
                self._health(g, self.par[g, 6] * HP.GAIN[300] + self.par[g, 7] * HP.GEKI * (res[~bad] == 300))


def par_gain(par, j, g):
    return par[j, 6] * g
