"""Which finger presses: the model chooses, but may not single tap faster than good players do.

osu! does not care which of the two keys hits a note, so nothing in the score stops a model from using one
finger for everything. After five rounds of reinforcement learning r062 tapped 16 notes in a row at 78 ms
with one finger (Monsters, DT; the user: "no human is able to single tap at that speed").

The first version of this rule (14 Dec 2026, r065-r073) made every note closer than 135 ms to the last one switch
fingers. That was wrong the other way round: K1-K2-K1-K2 through everything, across separate bursts, and the model,
seeing itself alternate, kept doing so in slower parts too (190-290 ms: 56 -> 27% same finger; players 51%).

What people do (1,445 training-split plays by 340 players ranked in the top 1000; real time, DT counts as 1.5x;
scripts/tapping.py):

  * They decide once per burst of evenly spaced notes: at most paces 1-9% of bursts of 3+ notes mix the two.
  * Each play has a pace above which bursts are alternated; that one number explains 96% of them. How long the burst
    is hardly matters. Bursts played with one finger, relative to the share at 120-130 ms where everyone who single
    taps still does: 95 ms 2%, 102 ms 27%, 107 ms 50%, 112 ms 45%, 117 ms 76%.
  * The first note of the next burst is a fresh start: 42-58% use the finger of the note before, even 100-135 ms
    after it (13% at 90-100).
  * Less than 50 ms after a slider ends, 3-11% use the same finger again; from there on it is open.

The model has learned this from them: it, too, mixes 1-4% of bursts, and left alone its choices are theirs from 100 ms
up. So only what people cannot do is changed: a burst faster than the play's own single-tap speed (SPEED_MS, drawn
once per play) is alternated, from whichever finger it started with, and the two cases above where one finger would
have no time. The model still decides when to press; only the finger changes. The same rule runs in training (rl.py),
evaluation, replays and live play (generate.PolicyBatch).

15 Dec 2026, evening. The user, playtesting r083 live on osu!memories DT: "single tapping really fast, like at inhuman
speeds ... we should be alternating on those jumps". In that replay 81% of in-burst notes 110-120 ms apart were single
tapped; top players (2,091 plays, tapping.pkl): 35% pooled, and the median play single taps 1.5% of its notes at
100-130 ms (two plays in three alternate nearly all of them). Reinforcement learning had moved the model's own choice to
one finger wherever the rule let it, and the rule's speeds (108 +- 8 ms, 101-130) let it at 101 ms and up in most plays.
So a play's speed is now drawn from what players do (SPEED_Q), and the model's own choice decides only above it.

16 Dec 2026. The first SPEED_Q matched the share of players' NOTES single tapped at each pace (110-130 ms 35%), and so
let a quarter of plays single tap jumps at 110 ms: the user, live on Today is Gonna be a Great Day HDHRDT (jumps 111 ms
apart, real): "250 BPM, like 300 BPM jumps and single taps it with ease"; 48% of them single tapped, a run of 8 at
110 ms. That share is the third of players who single tap everything; per PLAY (2,091 plays, 15+ notes in a bin) the
median play single taps 0% at 95-110 ms, 3% at 110-120, 12% at 120-130, then 96% at 130-140. The AI is meant to look
like a typical top player, not a single-tap specialist, so its speed is now drawn around that switch: never under
120 ms, half the plays from 133 ms, nearly all by 180."""
from __future__ import annotations

import numpy as np

SPEED_MS = (108.0, 8.0, 101.0, 130.0)     # until 15 Dec 2026 (evening): mean, sd, least, most
# fastest pace a play single taps at (real ms a note), as quantiles: (share of plays, ms)
SPEED_Q = ((0.0, 120.0), (0.1, 125.0), (0.3, 130.0), (0.5, 133.0), (0.7, 140.0), (0.85, 155.0), (0.95, 180.0), (1.0, 220.0))
SPEED_Q_1 = ((0.0, 92.0), (0.04, 95.0), (0.15, 105.0), (0.35, 115.0), (0.5, 128.0), (0.7, 137.0), (0.78, 157.0),
             (0.84, 185.0), (1.0, 220.0))     # 15 Dec 2026, evening: players' notes, not plays (see above)
START_MS = 100.0             # a burst's first note this close to the note before: the other finger
SLIDER_REST_MS = 50.0        # ... and a note this close to the end of a slider
TAP_FLOOR_MS = 80.0          # one finger's presses are never closer than this, wherever they happen
FREE = 1e9


def rate_of(mods: int) -> float:
    return 1.5 if mods & (64 | 512) else 0.75 if mods & 256 else 1.0


def draw_speeds(rng, n: int) -> np.ndarray:
    """The single-tap speed of n plays (real ms a note)."""
    q, ms = zip(*SPEED_Q)
    return np.interp(rng.uniform(0.0, 1.0, n), q, ms).astype(np.float32)


def bursts(bm, rate: float):
    """Notes (spinners out) and how they group: (objects, real start, real end, gap to the note before, burst id).
    A burst is a run of notes at one steady pace: triples, streams and stretches of slow singles are each one."""
    o = [x for x in bm.objects if not x.is_spinner]
    t = np.array([x.time for x in o], float) / rate
    e = np.array([x.end_time for x in o], float) / rate
    g = np.diff(t, prepend=t[0] - 1e4) if len(t) else t
    burst = np.zeros(len(t), int)
    b = 0
    for k in range(1, len(t)):
        if k > 1 and burst[k - 1] == burst[k - 2]:                   # the burst already has a pace
            new = g[k] > 1.25 * g[k - 1] + 12
            if not new and g[k] < g[k - 1] / 1.25 - 12:              # speeds up: the note before starts the new burst
                b += 1
                burst[k - 1] = b
        else:                                                        # second note of a burst: close, or on its own
            new = g[k] > 450 or (k + 1 < len(t) and g[k + 1] < g[k] / 1.25 - 12)
        b += new
        burst[k] = b
    return o, t, e, g, burst


def tap_paces(bm, mods: int, t) -> np.ndarray:
    """For every step time t (map ms), the pace that decides for the note nearest to it: the other finger must press
    it in plays whose single-tap speed is slower (Fingers.speed). 0 = always, FREE = never."""
    rate = rate_of(mods)
    o, s, e, g, burst = bursts(bm, rate)
    if len(o) < 2:
        return np.full(len(t), FREE, np.float32)
    pace = np.full(len(o), FREE)
    cut = np.flatnonzero(np.r_[True, burst[1:] != burst[:-1], True])
    for a, b in zip(cut, cut[1:]):
        if b - a > 1:
            pace[a + 1:b] = np.median(g[a + 1:b])
        if a and g[a] < START_MS:
            pace[a] = 0.0
    sl = np.array([x.is_slider for x in o])
    pace[1:][sl[:-1] & (s[1:] - e[:-1] < SLIDER_REST_MS)] = 0.0
    m = s * rate
    return pace[np.searchsorted((m[1:] + m[:-1]) / 2, t, side="right")].astype(np.float32)


class Fingers:
    """Follows the last finger of B plays and swaps a press to the other one where the rule asks for it."""

    def __init__(self, rates, device, speeds):
        import torch
        self.torch = torch
        self.half = torch.as_tensor(np.asarray(rates, np.float32)).to(device).reciprocal() * 8.0     # real ms per half step
        self.speed = torch.as_tensor(np.asarray(speeds, np.float32)).to(device)                    # single-tap speed, real ms a note
        B = len(self.half)
        self.last = torch.zeros(B, dtype=torch.long, device=device)             # bit of the finger that pressed last (0 = none)
        self.ago = torch.full((B,), 1e6, device=device)                         # real ms since then

    def reset(self, rows, rates, speeds):
        self.speed[rows] = self.torch.as_tensor(np.asarray(speeds, np.float32)).to(self.half.device)
        self.half[rows] = 8.0 / self.torch.as_tensor(np.asarray(rates, np.float32)).to(self.half.device)
        self.last[rows], self.ago[rows] = 0, 1e6

    def step(self, cls, held, pace):
        """cls (B,) sampled key class (first half | second half << 2), held (B,) keys down before it (0..3),
        pace (B,) tap_paces at this step. Returns the class to play."""
        torch = self.torch
        alt = pace < self.speed
        a, b = cls & 3, cls >> 2
        swap = lambda k: ((k & 1) << 1) | (k >> 1)  # noqa: E731
        for half in (0, 1):
            now, before = (a, held) if half == 0 else (b, a)
            self.ago = self.ago + self.half
            new = now & ~before
            one = (new == 1) | (new == 2)
            other_free = ((before | now) & (3 - new)) == 0
            must = one & (new == self.last) & other_free & (alt | (self.ago < TAP_FLOOR_MS))
            if half == 0:
                a, b = torch.where(must, swap(a), a), torch.where(must, swap(b), b)
                now = a
            else:
                b = torch.where(must, swap(b), b)
                now = b
            new = now & ~before
            pressed = new > 0
            # both at once: remember the one that was not last, so the next press is free either way
            self.last = torch.where(pressed, torch.where(new == 3, 3 - self.last.clamp(1, 2), new), self.last)
            self.ago = torch.where(pressed, torch.zeros_like(self.ago), self.ago)
        return a | (b << 2)
