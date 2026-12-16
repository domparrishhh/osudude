"""Hit timing like a person's: errors that drift, not a fresh coin toss on every note.

The user (16 Dec 2026): "whether osudude's movement and timing feel natural in motion, even when the averages look close
to top players". Settle 5's UR (68) was already near the players' (78), so the structure of the timing was measured
instead, on the look study's 99 maps against the top players on the same maps (scratch timing.py, drift.py; paired per
map, against the spread between two players on the same map):

  - people's errors drift. Two hits less than 150 ms apart are correlated 0.61 (their errors minus the play's mean);
    0.44 at 150-300 ms, 0.21 at 300-600, 0.06 at 600-1200, nothing beyond. A person runs a little early for a few notes,
    then a little late. r083 (settle 5): 0.19, 0.08, 0.04 - nearly a new random error on every note. Lag-1 correlation
    0.19 against the players' 0.57 is 3.4 times the spread between two players. Other players share little of a
    player's drift on the same map (smoothed series correlated 0.11), so it is the person, not the map.
  - so the bot's rhythm was MORE ragged than people's although its UR was tighter: in streams the SD of (press gap -
    note gap) was 8.3 ms against 7.1. Independent errors make every interval differ.
  - every press sat on the model's 8 ms half-step grid (generated frames at t-4 / t+4: play.Generated.frames). The
    press gaps in a stream came from a handful of values (distinct gaps 0.09 of presses against the players' 0.31).

Three changes, applied to the finished replay frames (the same code offline and live):
  1. drift: a slow, smooth offset added to the time of everything (cursor and keys together, so aim and every hit
     position stay the model's; only when it happens moves): Gaussian-smoothed noise with correlation
     exp(-lag^2 / (4 DRIFT_L_MS^2)), fitted to the players' covariance minus the bot's own (26, 22, 12, 2 ms^2 in the
     lag bins above: length ~350 ms). Its size follows the map's 300 window, as people's does: their drift is 24 ms^2
     on maps with a 300 window under 20 real ms, 36 at 20-26, 63 at 26-32, SD ~0.25 of the window every time
     (scratch drift2.py), so SD = DRIFT_PER_W * window.
  2. a press on a note moves a share SHRINK of the way toward the note's time. The bot's own per-note error is the
     white part; people have less of it (their variance is mostly the drift). Without this the drift would add to an
     already ragged rhythm. People's white part per window bin 18/23/31 ms^2 against the bot's 28/38/48: (1-0.25)^2.
  3. de-quantising: the press lands anywhere within its half-step (uniform +-HALF_MS map ms), not at its centre. The
     model learned keys at half-step resolution from people who press at any millisecond (features.replay_targets:
     a press anywhere in (t-8, t] became that half); this puts them back.
And MEAN_MS: r083 pressed ~1.9 ms early on NoMod and DT (on time on HR; players on time everywhere).
A press moves at most MAX_SHIFT_MS map ms (2 and 3), never so far that the cursor is out of the circle there when it
was in at the model's time. A tap's release moves with its press; a hold over a slider or spinner keeps its release
(the slider end is the model's). Presses on no note (spinners, extras) only drift. Two key changes are either one
frame or SEP_MS apart (the live engine's limit, see there).

Checked on r083's raw paths for the 99 maps with settle 5 (scratch fxtiming.py; bot - players, paired per map, against
the player-player spread): UR -9.6 -> -1.6 (spread 10.7), mean -1.9 -> -0.1 ms (2.1), lag-1 correlation -0.38 ->
-0.01 (0.11), slow drift -0.13 -> -0.03 (0.06), stream gap SD +1.2 -> -0.2 ms (1.5), presses on the grid 100% -> as
people; correlation by lag 0.55/0.42/0.22/0.02 (people 0.61/0.44/0.21/0.06). Cursor measures unchanged (survey.py).
Cost: accuracy -0.09% +- 0.03 (300s 99.04 -> 98.90%), misses per play 1.40 -> 1.38 - the price of a person's UR.
"""
from __future__ import annotations

import math

import numpy as np

VERSION = "timing 1"

DRIFT_PER_W = 0.25       # drift SD in real ms per real ms of the 300 window (people: 0.24-0.26 at every window)
DRIFT_L_MS = 250.0       # real ms: SD of the Gaussian smoothing of white noise (correlation length ~ sqrt(2) * this)
DRIFT_GRID_MS = 8.0      # real ms between drift samples
MEAN_MS = 1.5            # real ms added to every time: r083 pressed ~1.9 ms early on NoMod/DT (players: on time)
SHRINK = 0.25
HALF_MS = 4.0            # map ms: half of a half-step (features.HALF_MS / 2)
MAX_SHIFT_MS = 8.0       # map ms, steps 2 and 3
GUARD = 0.9              # of the radius: where the cursor must still be at a moved press
SEP_MS = 5.0             # real ms: two key changes are simultaneous (one frame) or at least this far apart. The live
                         # engine refuses two in one ~1 ms tick ("Missed an input deadline"); on the old half-step grid
                         # they were >= 8 map ms apart
K1, K2 = 5, 10           # key bitfields (M1|K1, M2|K2) as in the replay frames


class Timing:
    """Streaming: feed() input frames (map ms, x, y, keys) in time order, get final frames back as they become final;
    flush() at the end. apply() does a whole play. Offline (generate_batch) and live (live/policy) both run this, and
    what it decides depends only on frames up to a fixed horizon ahead, so both give the same frames."""

    def __init__(self, bm, mods: int, seed: int, version=VERSION):
        from .features import LEAD_IN_MS, TAIL_MS, map_arrays
        from .fingers import rate_of
        self.on = bool(version)
        if version and version != VERSION:
            raise ValueError(f"unknown timing version {version!r}")
        m = map_arrays(bm, mods)
        self.rate = rate = rate_of(mods)
        hit = m.kind != 2
        self.HT, self.HX, self.HY = m.start[hit], m.x[hit], m.y[hit]
        body = (m.kind != 0) & (m.end > m.start)
        self.BS, self.BE = m.start[body], m.end[body]
        self.R, self.w50 = float(m.radius), float(m.w50)
        self.sep = SEP_MS * rate
        # processing a transition at t needs input frames to t + MAX_SHIFT_MS + one 16 ms step; output is final once
        # no unprocessed transition can land before it (a transition lands at most MAX_SHIFT_MS early, and half a
        # separation more when it joins the other key's change)
        self.proc_lag = MAX_SHIFT_MS + self.sep + 17.0
        self.emit_lag = self.proc_lag + MAX_SHIFT_MS + self.sep / 2 + 1.0
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x71D1])
        self.U = rng.uniform(-HALF_MS, HALF_MS, len(self.HT))
        # drift on a real-time grid covering the play with margin
        lo = float(bm.start_time - LEAD_IN_MS - 3000.0)
        hi = float(bm.end_time + TAIL_MS + 3000.0)
        gstep = DRIFT_GRID_MS * rate
        n = int((hi - lo) // gstep) + 2
        sd = DRIFT_L_MS / DRIFT_GRID_MS
        K = int(math.ceil(4 * sd))
        w = np.exp(-0.5 * (np.arange(-K, K + 1) / sd) ** 2)
        w /= math.sqrt(float((w ** 2).sum()))
        z = rng.standard_normal(n + 2 * K)
        d = np.convolve(z, w, "valid")[:n]
        self.Dt = lo + np.arange(n) * gstep
        self.drift_sd = DRIFT_PER_W * float(m.w300) / rate     # real ms
        self.Dv = (self.drift_sd * d + MEAN_MS) * rate        # map ms
        # streaming state
        self.inp: list = []          # input frames still needed
        self.last_in = -math.inf
        self.prev_k = 0
        self.ptr = 0
        self.pending: list = []      # (orig t, key, down) waiting for look-ahead
        self.trans = {K1: [], K2: []}            # (new t, down) per key, in order
        self.press = {K1: None, K2: None}        # (orig t, new t) of the current hold
        self.last_any = (-math.inf, 0)           # (new t, key) of the last placed transition
        self.last_key = {K1: -math.inf, K2: -math.inf}
        self.same = None                         # (orig t, shift) of the last press, for presses on the same frame
        self.extra: list = []                    # pre-warp times of moved transitions still to emit
        self.emitted = -math.inf

    # ---- helpers
    def drift(self, t: float) -> float:
        return float(np.interp(t, self.Dt, self.Dv))

    def _cursor(self, t: float):
        F = self.inp
        lo, hi = 0, len(F) - 1
        if t <= F[0][0]:
            return F[0][1], F[0][2]
        if t >= F[hi][0]:
            return F[hi][1], F[hi][2]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if F[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        a, b = F[lo], F[hi]
        f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
        return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])

    def _state(self, key: int, t: float) -> bool:
        down = False
        for tt, dn in reversed(self.trans[key]):
            if tt <= t:
                down = dn
                break
        return down

    # ---- transitions
    def _place(self, t: float, key: int, tau: float) -> float:
        """The time a transition at t wanted at tau gets: never within sep of the same key's last change; with the
        other key's last change either the same instant or sep apart; in order; at most MAX_SHIFT_MS + sep late."""
        sep = self.sep
        tau = max(tau, self.last_key[key] + sep)
        la, lk = self.last_any
        if tau < la + sep:
            if lk != key and tau <= la + sep / 2 and la >= self.last_key[key] + sep:
                tau = la                                   # together with the other key's change
            else:
                tau = la + sep
        tau = min(tau, t + MAX_SHIFT_MS + sep)
        tau = max(tau, la, self.emitted + 1e-3)          # never before output already given (emit_lag keeps it so)
        self.last_any = (tau, key)
        self.last_key[key] = tau
        return tau

    def _press(self, t: float, key: int):
        if self.same is not None and self.same[0] == t:
            s = self.same[1]
        else:
            s = 0.0
            HT = self.HT
            while self.ptr < len(HT) and HT[self.ptr] + self.w50 < t:
                self.ptr += 1
            cx, cy = self._cursor(t)
            i = self.ptr
            while i < len(HT) and HT[i] - self.w50 <= t and i < self.ptr + 2:
                if math.hypot(cx - self.HX[i], cy - self.HY[i]) <= self.R:
                    break
                i += 1
            else:
                i = -1
            if 0 <= i < len(HT) and HT[i] - self.w50 <= t:
                self.ptr = i + 1
                e = t - HT[i]
                s = (HT[i] + (1.0 - SHRINK) * e + self.U[i]) - t
                s = min(max(s, -MAX_SHIFT_MS), MAX_SHIFT_MS)
                for f in (1.0, 0.5, 0.0):
                    px, py = self._cursor(t + f * s)
                    if f == 0.0 or math.hypot(px - self.HX[i], py - self.HY[i]) <= GUARD * self.R:
                        s *= f
                        break
            self.same = (t, s)
        tau = self._place(t, key, t + s)
        self.press[key] = (t, tau)
        self._add(key, t, tau, True)

    def _release(self, t: float, key: int):
        p = self.press[key]
        s = 0.0
        if p is not None:
            t0, new0 = p
            if not np.any((self.BS < t) & (self.BE > t0)):     # a tap: the release moves with its press
                s = new0 - t0
        tau = self._place(t, key, t + s)
        self.press[key] = None
        self._add(key, t, tau, False)

    def _add(self, key, t, new, down):
        self.trans[key].append((new, down))
        if new != t:
            self.extra.append(new)
            self.extra.sort()

    # ---- streaming
    def feed(self, frame):
        """frame = (map ms, x, y, keys). Returns the final frames (time, x, y, keys) that are ready."""
        if not self.on:
            return [frame]
        t, x, y, k = frame
        self.inp.append((float(t), float(x), float(y), int(k)))
        self.last_in = float(t)
        for key in (K1, K2):
            a, b = bool(self.prev_k & key), bool(k & key)
            if a != b:
                self.pending.append((float(t), key, b))
        self.prev_k = int(k)
        return self._run(self.last_in - self.proc_lag, self.last_in - self.emit_lag)

    def flush(self):
        if not self.on:
            return []
        return self._run(math.inf, math.inf)

    def _run(self, proc_upto: float, emit_upto: float):
        while self.pending and self.pending[0][0] <= proc_upto:
            t, key, down = self.pending.pop(0)
            (self._press if down else self._release)(t, key)
        out = []
        times = [f[0] for f in self.inp if self.emitted < f[0] <= emit_upto]
        times += [e for e in self.extra if self.emitted < e <= emit_upto]
        self.extra = [e for e in self.extra if e > emit_upto]
        for tt in sorted(set(times)):
            x, y = self._cursor(tt)
            k = (K1 if self._state(K1, tt) else 0) | (K2 if self._state(K2, tt) else 0)
            out.append((tt + self.drift(tt), float(np.float32(x)), float(np.float32(y)), k))
        if times:
            self.emitted = max(self.emitted, max(times))
        # forget what can no longer matter
        keep_from = min(self.emitted, proc_upto) - 64.0
        while len(self.inp) > 2 and self.inp[1][0] < keep_from:
            self.inp.pop(0)
        for key in (K1, K2):
            tr = self.trans[key]
            while len(tr) > 1 and tr[1][0] < keep_from:
                tr.pop(0)
        return out

    def apply(self, t, x, y, k):
        """A whole play: arrays in, arrays out."""
        out = []
        for f in zip(np.asarray(t, float).tolist(), np.asarray(x, float).tolist(), np.asarray(y, float).tolist(),
                     np.asarray(k, int).tolist()):
            out += self.feed(f)
        out += self.flush()
        if not out:
            return t, x, y, k
        a = np.array(out, dtype=np.float64)
        return a[:, 0], a[:, 1].astype(np.float32), a[:, 2].astype(np.float32), a[:, 3].astype(np.int32)
