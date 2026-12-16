"""Settling on the note: people stop on a note for a moment when they have the time; the model glides through it.

The user (15 Dec 2026, evening): on NoMod "it looks like you just took the DT version and slowed it down ... the cursor
just moves super slow, and it doesn't look like a person played that in real time", where DT looks normal. Measured on
the look study's maps (scripts/look.py; scratch settle.py), moves from one circle to the next by real gap and spacing:
top players slow into a note, linger on it after the hit, then go fast; r083 passes through and leaves at once. NoMod,
140-180 ms, 4-8 radii (10,000 player moves): time within half a radius after the hit 15 ms (r083 2), speed at the note
0.25 of the move's mean (0.42), near-still frames 12% (0%), peak over mean speed 1.78 (1.62). r048, which learned from
people's replays only, glides through too: no round of training ever taught it. At the gaps fast DT maps are made of
(100-140 ms) people flow through as well, and there the model already matched them, which is why DT looked right.

So the played cursor eases into where the model's own cursor is at the note's time, stays near it a moment after, and
lets go, catching up with the model on the way to the next note. The anchor is the model's own position at the note,
not the circle: where the hit lands, and so what is judged, is the model's (a press a few ms off the note's time sees
a point between the two). How much of each depends on the real time to the notes around it: nothing on streams and
fast patterns (gaps under LO_MS), fully from HI_MS. Calibrated by applying it to r083's played paths against the
players on the same maps (scratch settleproto.py; distance over 12 bins of gap, spacing and mods 1.01 -> 0.47):
NoMod 140-180 ms, 4-8 radii: after the hit 18 ms, speed at the note 0.22, near-still 11%, peak over mean 1.88.

Needs the path a little ahead of the step it settles (the anchor is the model at the note's time): offline it runs on
the finished path (generate_batch), live it runs LOOKAHEAD steps behind the model (live/policy.StreamingPolicy), with
the same arithmetic (settle_steps).

Settle 2 (the same night). The user, playtesting settle 1 live (Lexus cyanixs [Another], NoMod): "kind of fixed ... it
still looks slowed down a little bit". The moves between circles matched the measures above, but over whole plays on
the look study's 18 NoMod maps (no HR; scratch nmspeed.py), against the players on the same maps, r083's fast moves were
still slower (90th/99th percentile of speed 0.91/0.94 with settle 1), its acceleration softer (0.79) and it was nearly
still a third as often. The speed through a move (scratch profile2.py, 20 slices of the gap) showed why: players wait,
go hard in the middle and brake late (peak at 0.45-0.5 of the gap, the same for NoMod and DT at the same real gap);
r083 rushes off early and floats into the note over the whole second half (peak at 0.3-0.4). Re-timing every move to
players' AVERAGE profile matched the average but blurred each move (fast moves 0.81, acceleration 0.66): theirs is an
average of sharp moves at varied moments. So each move (one hit object's end to the next one's start, 85-700 ms real)
is re-timed along the model's own path to one minimum-jerk movement, centred and as wide as a draw from the players'
(MOVE), and the model's own timing keeps a little weight. Positions at both notes are the model's; only when along its
own path the cursor is changes. On the same maps (scratch retime2.py): fast moves 0.94/0.97, acceleration 0.97, nearly
still 0.89 of the players'; a move's centre 0.46 (sd 0.08; players 0.45, 0.08), peak over mean 1.85 at 145-185 ms (1.81)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

VERSION = "settle 6"          # "settle 1": eases into the note (15 Dec 2026, evening); "settle 2": each move re-timed
                              # (15 Dec, night); "settle 3": and off sliders from their tail check, stacks held, streams
                              # uneven; settle 4: each move timed like a real player's move (16 Dec, see SHAPES);
                              # settle 5: sliders followed, exits and long gaps timed like players' (16 Dec, see SLIDER);
                              # settle 6: quick back-and-forth jumps turn deep in the note, nearly stopping (see TURN)
# settle 2: a move's burst: centre (share of the gap; mean, sd, range), width (share of the gap at RAMP_MS[1] and from
# LONG_MS; log spread; most), the model's own timing's weight left, and the gaps it applies to (real ms: from, fully, up to)
MOVE = {"centre": (0.47, 0.11, 0.3, 0.7), "width": (0.92, 0.80, 0.20, 1.4), "keep": 0.05}
RAMP_MS, LONG_MS, MAX_GAP_MS = (85.0, 130.0), 330.0, 700.0
# Never off a note sooner, or onto one later, than the model's own cursor within this long (real ms) of it: an early
# burst left the note before late presses and a late one arrived after early ones (r083 on the look maps: misses +0.03%,
# accuracy -0.024% +- 0.008 against settle 1, nearly all circles pressed 2-20 ms off the note's time)
GUARD_MS = 50.0
# Settle 3 (16 Dec 2026, past midnight). The user: streams should look like people's, "make sure the numbers match up
# like the top players". Splitting the time between objects under 85 ms apart on the 18 NoMod maps (scratch
# shortgap.py; settle 2 against players on the same maps): real streams already matched (speed 1.01 / 0.95 at the 50th /
# 90th percentile); coming off a slider into a quick next note was 0.81 / 0.80 (the model drifts off the slider early and
# floats in; players stay on it and flick), and on stacked notes the cursor moved at 1.9 times their speed (it drifts
# towards what comes next while still tapping the stack; they hold still, then flick). And inside streams the speed was
# a little too even (cv of the frame speed 0.28-0.32 against 0.31-0.43) and the cursor too exactly on each note (sd of
# where it is at a note's time 0.17-0.23 notes against 0.20-0.25). So:
#   * a move off a slider starts at the slider's tail check (judge.tail_check_time), not its end
#   * on a run of stacked circles the cursor stays STACK_HOLD of the way to where the model was at the run's first
#     note, and lets go over the move after it (up to STACK_RELEASE_MS)
#   * inside streams (circles under STREAM_GAP_MS apart, where settle 2 does not act) the path is played a smoothly
#     varying time ahead or behind (LURCH: sd and time scale, real ms), never backwards
STACK_HOLD, STACK_RELEASE_MS, STACK_GAP_MS = 0.65, 150.0, 130.0
STREAM_GAP_MS = 125.0
LURCH = (6.0, 55.0)   # 9 ms faded at the notes overshot (speed cv 0.36-0.45 against players 0.31-0.35)
# Settle 4 (16 Dec 2026). The user, live with settle 2 on Imperial Circus Dead Decadence [Kyouaku] NoMod: the jumps "look
# very robotic ... for each of the jumps it weirdly slows down and comes to a complete perfect stop ... like a computer
# ... I think something's up with the numbers". Against the two top players' replays of the same map (#47, #420): the
# averages matched (near-still frames 12% for all three, the slow spell at a note 50 ms against 50 and 33), but the speed
# over time showed it: every move of the AI was the same smooth symmetric hill of the minimum-jerk formula, down to a
# flat floor near zero for 3-4 frames at each note; theirs are lopsided and different every time, and dip in a sharp V
# at the note (scratch icdd_speed.png). Matching averages of a formula hid that every move looked alike. So a move is now
# timed with a real one: how far along their own path a top player's cursor was through a move of nearly the same real
# gap, drawn from 30,000 such moves (analysis/move_shapes.npz, scripts/move_shapes.py), a different one each time.
SHAPES_FILE = Path(__file__).resolve().parents[1] / "analysis" / "move_shapes.npz"
SHAPE_NEAR = 150              # drawn from this many moves either side of the gap, in the moves sorted by gap
_SHAPES = None


def shapes():
    """(gaps, shapes, {off a slider: indices of those moves, by gap}). Every move draws from all moves: drawing moves
    off a slider from moves off a slider made them slower (speed 0.81 / 0.87 of players' against 0.89 / 0.89), since the
    library times them from the slider's end and settle 3+ from its tail check."""
    global _SHAPES
    if _SHAPES is None:
        z = np.load(SHAPES_FILE)
        sl = z["off_slider"].astype(bool)
        _SHAPES = (z["gap"].astype(np.float64), z["shape"].astype(np.float64), {True: np.flatnonzero(sl), False: np.flatnonzero(~sl)})
    return _SHAPES
# Settle 5 (16 Dec 2026, day). The user: "fix any cursor movement issues like robotic cursor movement ... I know it's
# more than what you just described". A survey of the look study's 99 maps (r083 with settle 4 against the top players
# on the same maps; scratch survey.py, survey2.py, offslider.py) found three things settle 4 left as the model made them:
#   * sliders: the model follows the ball looser and later than people, at every ball speed: 0.60 radii from the ball
#     against 0.46 (0.3-0.6 px/ms), trailing it by 29 ms against 15, and 0.75 / 0.60, 23 / 16 ms at 0.6-1 px/ms. So on
#     a slider's body the played cursor is pulled to SLIDER["k"] of the model's distance from the ball and played
#     SLIDER["lead_ms"] further along it, eased in after the head and let go from the tail check
#   * off a slider into a quick note the move was slower than people's (speed 0.89 / 0.89): they are as far off the
#     slider end as the model when it ends (1.7 radii), but go in one sharp flick; the library's exits were timed from the
#     slider's end and settle's from its tail check. Now exits are timed with players' exits timed from the tail check
#     (kind 1 of SHAPES2), from SLIDE_RAMP_MS
#   * long gaps (700-2500 ms real, short of a rest): people drift about half way, hover, and flick in at the end, still a
#     radius off the note 100 ms before it (speed in the last 300 ms 350-430 px/s); the model glides in early and waits on
#     the note (0.3 radii, 130-170 px/s). Now they are timed with players' long moves (kind 2): the model's path smoothed
#     (SMOOTH_MS) is re-timed and its own small movements are kept in real time, so a hover still lives
SHAPES2_FILE = Path(__file__).resolve().parents[1] / "analysis" / "move_shapes2.npz"   # scripts/move_shapes.py, from
_SHAPES2 = None                                                                         # players on TRAINING maps
SMOOTH_MS = 30.0              # gaussian sd (real ms) of the smoothing of a long move's path (as scripts/move_shapes.py)
LONG_GAP_MS = 2500.0          # rest.py takes over from here
SLIDE_RAMP_MS = (30.0, 45.0)  # moves off a slider (from its tail check) are re-timed from / fully from
SLIDER = {"k": 0.85, "lead_ms": 8.0, "in_ms": 50.0, "rel_ms": 20.0, "guard_ms": 25.0}
# ... and an exit starts from the slider: at the tail check top players are 3% of the way from the slider's end to the
# next note (median; IQR -17% to +22%), the model 10%, and its way from there 0.91 of the straight line against their
# 1.03, so with their timing its flick was still slower (0.89 / 0.92; scratch offslider2.py). So before the tail check
# the cursor is held back EXIT["back"] of the way (eased in over EXIT["hold_ms"]), and the exit, re-timed with a
# player's, starts from there: one flick over the whole way, not a catch-up and a glide. Held back by the same share, not
# to the same point: capped at players' median, every exit left from the same spot (IQR -0.08 to +0.06); the model's
# quartiles -0.08 / +0.10 / +0.26 less 0.07 are near players' -0.17 / +0.03 / +0.22
EXIT = {"back": 0.10, "hold_ms": 60.0, "guard_ms": 50.0, "keep": 0.0}
# ... and on DT the whole cursor shook 1.46-1.64 times as much as players' on the same maps (look.shake per second of
# play; NoMod 0.97-0.99, HR 0.94-1.05), in streams 1.38-1.44 px against 1.00-1.04. Not the hand's noise as such
# (a third less tremor, slip or lurch took 0.1 px off): the model corrects where its cursor went at every step, and DT
# has half as many steps again a second. So on DT the played path is smoothed (gaussian, DT_SMOOTH[0] real ms), the
# smoothing fading to nothing at each note over DT_SMOOTH[1] of the half-way to the next (as NOTE_FREE), so where a press
# lands is still the model's (unfaded, misses +0.024% +- 0.013 at 8 ms). Faded at 8 ms: shake 0.94-1.13 of players',
# streams 1.10-1.16 px, accuracy -0.003% +- 0.003 (scratch fastexp.py, shakeall.py)
DT_SMOOTH = (8.0, 0.5)
# Settle 6 (16 Dec 2026, afternoon). The user: "whether osudude's movement and timing feel natural in motion ... back-
# and-forth turns ... still differed a bit". Back-and-forth jumps (circle, circle, circle; 120-400 ms real each, 2.5
# radii and more, the second move turning back) on the look study's maps, by real gap, against the players on the same
# maps (scratch turnbins.py, paired per map; settle 5 with timing 1): at 180-400 ms the turn matched; at 120-180 ms (42
# maps) the cursor turned back 0.14 radii short of how deep players go into the note (players reach -0.06 radii of
# the centre along the way in, r083 -0.20; spread between two players 0.11) and never quite stopped (slowest 0.18 of
# the move's mean speed, players 0.12, spread 0.06): a U with some width where people go in and straight back out.
# So at such a note the cursor goes A radii further along the turn's outer bisector at the note's time, easing in and
# out over wfrac of each gap (smoothstep), and the sideways part of its motion there (across that bisector, measured
# from where the model is at the note's time, so where it hits is kept) is squeezed by `squeeze`. Calibrated on r083's
# raw paths (scratch fxtiming.py / turnfx.py): at 120-180 ms depth -0.14 -> -0.06, slowest speed +0.06 -> +0.01; all
# back-and-forth: corner_min_v +0.052 -> +0.030 (spread 0.048), over_after -0.121 -> -0.066 (0.108); landing spread
# kept (land_side -0.005, land_r -0.010); misses per play 1.38 -> 1.30, accuracy +0.013% +- 0.005. Up to 220 ms it
# pushed 180-260 ms turns too deep (+0.08), so it stops at hi_ms.
TURN = {"A": 0.10, "squeeze": 0.7, "lo_ms": 100.0, "hi_ms": 180.0, "wfrac": 0.5, "cos": -0.3, "dmin": 2.0}


def shapes2():
    """(gaps, shapes, kinds, {kind: indices sorted by gap}) of the settle 5 library."""
    global _SHAPES2
    if _SHAPES2 is None:
        z = np.load(SHAPES2_FILE)
        G, K = z["gap"].astype(np.float64), z["kind"].astype(np.int64)
        by = {}
        for kd in np.unique(K):
            ix = np.flatnonzero(K == kd)
            by[int(kd)] = ix[np.argsort(G[ix], kind="stable")]
        _SHAPES2 = (G, z["shape"].astype(np.float64), K, by)
    return _SHAPES2


NOTE_FREE = 0.6               # ... fading to nothing at a note over this share of the half-way to the next
# how long it eases in, stays and lets go: shares of the real gap before / after (capped at CAP_MS); full from HI_MS
# gaps, nothing under LO_MS; and how much of the way to the anchor it goes at most
EASE_IN, STAY, LET_GO, CAP_MS = 0.2, 0.1, 0.3, 350.0
LO_MS, HI_MS = 85.0, 140.0
PULL = 0.6
STEP_MS = 16.0


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def windows(bm, mods: int) -> np.ndarray:
    """(n, 4): for every circle that settles, its time, and how long it eases in, stays and lets go (map ms)."""
    from .fingers import rate_of
    rate = rate_of(mods)
    O = bm.objects
    out = []
    for j, o in enumerate(O):
        if not o.is_circle:
            continue
        gin = (o.time - O[j - 1].end_time) / rate if j else 1e9
        gout = (O[j + 1].time - o.time) / rate if j + 1 < len(O) else 1e9
        s_in = float(_smooth((gin - LO_MS) / (HI_MS - LO_MS)))
        s_out = float(_smooth((gout - LO_MS) / (HI_MS - LO_MS)))
        if s_in <= 0 and s_out <= 0:
            continue
        out.append((o.time, EASE_IN * min(gin, CAP_MS) * s_in * rate, STAY * min(gout, CAP_MS) * s_out * rate,
                    LET_GO * min(gout, CAP_MS) * s_out * rate))
    return np.asarray(out, np.float64).reshape(-1, 4)


def lookahead(win: np.ndarray) -> int:
    """Steps of the model's path a settled step needs beyond itself."""
    return int(math.ceil((win[:, 1].max() if len(win) else 0.0) / STEP_MS)) + 2


def settle_steps(idx, t, x, y, win):
    """Settled (x, y) at the steps idx (sorted) of a path (t map ms, x, y osu! px). Reads x, y only up to
    idx[-1] + lookahead(win)."""
    idx = np.asarray(idx)
    T = t[idx]
    X, Y = x[idx].astype(np.float64), y[idx].astype(np.float64)
    if not len(win) or not len(idx):
        return X, Y
    W, AX, AY = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx))
    reach = float((win[:, 2] + win[:, 3]).max())
    first = np.searchsorted(win[:, 0], T[0] - reach, "left")
    last = np.searchsorted(win[:, 0], T[-1] + float(win[:, 1].max()), "right")
    for tj, a, h, r in win[first:last]:
        lo, hi = np.searchsorted(T, tj - a, "left"), np.searchsorted(T, tj + h + r, "right")
        if lo >= hi:
            continue
        s = T[lo:hi] - tj
        w = np.where(s < 0, _smooth((s + a) / max(a, 1e-6)) if a > 0 else 0.0,
                     np.where(s <= h, 1.0, 1 - _smooth((s - h) / max(r, 1e-6))))
        m = w > W[lo:hi]
        if m.any():
            sl = np.arange(lo, hi)[m]
            W[sl] = w[m]
            AX[sl] = np.interp(tj, t, x)
            AY[sl] = np.interp(tj, t, y)
    W *= PULL
    return X + W * (AX - X), Y + W * (AY - Y)


def settle_path(t, x, y, win):
    """The whole path settled (offline)."""
    return settle_steps(np.arange(len(t)), np.asarray(t, np.float64), np.asarray(x, np.float64), np.asarray(y, np.float64), win)


# ---- settle 2: re-timing each move ------------------------------------------------------------------------------
def _mj(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def moves(bm, mods: int, seed: int, v3: bool = True, real=False) -> np.ndarray:
    """(n, 6): every move that is re-timed: start and end (map ms), its burst's centre and width (shares of the gap),
    the weight of the re-timing and GUARD_MS in map ms. Drawn per play seed and move. real: True (settle 4) or 2
    (settle 5): a real move instead, (start, end, library index, -1 / -3 normal / -4 off a slider / -2 long, weight,
    guard)."""
    from ..analysis.judge import tail_check_time
    from .fingers import rate_of
    rate = rate_of(mods)
    O, M = bm.objects, MOVE
    out = []
    if real == 2:
        from .features import map_arrays
        A = map_arrays(bm, mods)             # recorded-replay space (HR flipped, stacks offset), as the path is
    for i in range(1, len(O)):
        p, o = O[i - 1], O[i]
        if p.is_spinner or o.is_spinner:
            continue
        t0 = float(tail_check_time(p)) if (p.is_slider and v3) else float(p.end_time)
        t1 = float(o.time)
        gap = (t1 - t0) / rate
        if real == 2:                            # settle 5
            kind = 2 if gap > MAX_GAP_MS else 1 if p.is_slider else 0
            r0, r1 = SLIDE_RAMP_MS if kind == 1 else RAMP_MS
            s = (1 - (EXIT["keep"] if kind == 1 else M["keep"])) * float(np.clip((gap - r0) / (r1 - r0), 0, 1))
            if s <= 0 or gap > LONG_GAP_MS:
                continue
            G, _, _, by = shapes2()
            ids = by[kind]
            p_ = int(np.searchsorted(G[ids], gap))
            lo, hi = max(p_ - SHAPE_NEAR, 0), min(p_ + SHAPE_NEAR, len(ids))
            k = int(ids[int(np.random.default_rng([abs(int(seed)), i, 13]).integers(lo, hi))])
            ends = (A.ex[i - 1], A.ey[i - 1], A.x[i], A.y[i]) if kind == 1 else (0.0, 0.0, 0.0, 0.0)
            out.append((t0, t1, float(k), {0: -3.0, 1: -4.0, 2: -2.0}[kind], s, (EXIT["guard_ms"] if kind == 1 else GUARD_MS) * rate) + ends)
            continue
        s = (1 - M["keep"]) * float(np.clip((gap - RAMP_MS[0]) / (RAMP_MS[1] - RAMP_MS[0]), 0, 1))
        if s <= 0 or gap > MAX_GAP_MS:
            continue
        z = np.random.default_rng([abs(int(seed)), i, 11]).normal(size=2)
        w0, w1, wsd, wmax = M["width"]
        d = min((w0 + (w1 - w0) * float(np.clip((gap - RAMP_MS[1]) / (LONG_MS - RAMP_MS[1]), 0, 1))) * math.exp(wsd * z[0]), wmax)
        c0, csd, clo, chi = M["centre"]
        if real:                                 # settle 4: a real move's shape (its index, and -1 to say so)
            G, _, kinds = shapes()
            ids = np.arange(len(G))
            p_ = int(np.searchsorted(G[ids], gap))
            lo, hi = max(p_ - SHAPE_NEAR, 0), min(p_ + SHAPE_NEAR, len(ids))
            k = int(ids[int(np.random.default_rng([abs(int(seed)), i, 13]).integers(lo, hi))])
            out.append((t0, t1, float(k), -1.0, s, GUARD_MS * rate))
            continue
        out.append((t0, t1, float(np.clip(c0 + csd * z[1], clo, chi)), d, s, GUARD_MS * rate))
    return np.asarray(out, np.float64).reshape(-1, 10 if real == 2 else 6)


def exit_excess(px, py, row):
    """How far (px) an exit holds back along the way from the slider's end to the next note (EXIT["back"] of it), and
    the way's unit vector; 0 when the row is no exit. (px, py: where the cursor is; unused since the hold is a share.)"""
    if len(row) < 10 or row[3] != -4.0:
        return 0.0, 0.0, 0.0
    ex, ey, nx, ny = row[6:10]
    L = math.hypot(nx - ex, ny - ey)
    if L < 1.0:
        return 0.0, 0.0, 0.0
    ux, uy = (nx - ex) / L, (ny - ey) / L
    return EXIT["back"] * L, ux, uy


def lookahead2(mv: np.ndarray) -> int:
    """Steps of the model's path a re-timed step needs beyond itself: to the end of its move, and one more (and the
    smoothing's reach, for long moves)."""
    n = int(math.ceil((float((mv[:, 1] - mv[:, 0]).max()) if len(mv) else 0.0) / STEP_MS)) + 2
    if len(mv) and (mv[:, 3] == -2).any():
        n += _reach(float((mv[:, 5] / GUARD_MS).max())) + 1
    return n


def _reach(rate: float) -> int:
    """Steps either side the smoothing of a long move reads."""
    return int(math.ceil(3 * SMOOTH_MS * rate / STEP_MS))


def _smoothed(t, x, y, lo, hi, rate):
    """The path smoothed (gaussian, SMOOTH_MS real) over steps lo..hi-1 and at their ends: (t, sx, sy) of steps
    lo-1-reach .. hi+reach (clipped to the path), read from x, y there only."""
    K = _reach(rate)
    a, b = max(lo - 1 - K, 0), min(hi + K, len(t) - 1)
    sd = SMOOTH_MS * rate / STEP_MS
    w = np.exp(-0.5 * (np.arange(-K, K + 1) / sd) ** 2)
    w /= w.sum()
    sx = np.convolve(np.pad(np.asarray(x[a:b + 1], np.float64), K, mode="edge"), w, "valid")
    sy = np.convolve(np.pad(np.asarray(y[a:b + 1], np.float64), K, mode="edge"), w, "valid")
    return t[a:b + 1], sx, sy, a


def retime_move(t, x, y, mv_row):
    """(indices, x, y) of the steps strictly inside one move, re-timed. Reads x, y up to the first step at or after its
    end."""
    t0, t1, c, d, s, guard = mv_row[:6]
    lo, hi = np.searchsorted(t, t0, "right"), np.searchsorted(t, t1, "left")
    if hi - lo < 2:
        return None
    w = np.arange(lo, hi)
    px = np.r_[np.interp(t0, t, x), x[w], np.interp(t1, t, x)]
    py = np.r_[np.interp(t0, t, y), y[w], np.interp(t1, t, y)]
    held = 0
    if d == -4.0:                                # settle 5, an exit: from where the cursor was held on the slider
        e, ux, uy = exit_excess(px[0], py[0], mv_row)
        if e * s > 0.5:
            px, py, held = np.r_[px[0] - s * e * ux, px], np.r_[py[0] - s * e * uy, py], 1
    seg = np.hypot(np.diff(px), np.diff(py))
    L = seg.sum()
    if L < 5.0:
        return None
    arc = np.r_[0.0, np.cumsum(seg)] / L
    phi = (t[w] - t0) / (t1 - t0)
    if held:                                     # the model's own progress, from the held point
        a0 = arc[1]
        true_own = arc[2:-1]
        own0 = (true_own - a0) / max(1 - a0, 1e-9)
        C = shapes2()[1][int(c)]
        target = np.interp(phi, np.linspace(0.0, 1.0, len(C)), C)
        want = (1 - s) * own0 + s * target
        want = np.where(t1 - t[w] < guard, np.maximum(want, true_own), want)     # not onto the note after the model
        return w, np.interp(want, arc, px), np.interp(want, arc, py)
    if d == -2:                                  # settle 5, a long move: the smoothed path re-timed, the rest kept
        return _retime_long(t, x, y, mv_row, lo, hi, w, phi)
    if d < 0:                                    # settle 4 / 5: a real player's move
        C = (shapes2() if d in (-3.0, -4.0) else shapes())[1][int(c)]
        target = np.interp(phi, np.linspace(0.0, 1.0, len(C)), C)
    else:
        u0, u1 = _mj((0.0 - (c - d / 2)) / d), _mj((1.0 - (c - d / 2)) / d)
        target = (_mj((phi - (c - d / 2)) / d) - u0) / max(u1 - u0, 1e-9)
    want = (1 - s) * arc[1:-1] + s * target
    own = arc[1:-1]
    if d != -4.0:                                # (off a slider's tail check nothing is pressed: free to go at once;
        want = np.where(t[w] - t0 < guard, np.minimum(want, own), want)  # held, exits were 0.89 / 0.92 of players')
                                                 # not off the note before the model is
    want = np.where(t1 - t[w] < guard, np.maximum(want, own), want)     # not onto it after the model is
    return w, np.interp(want, arc, px), np.interp(want, arc, py)


def _retime_long(t, x, y, mv_row, lo, hi, w, phi):
    t0, t1, c, d, s, guard = mv_row[:6]
    rate = guard / GUARD_MS
    ts, sx, sy, a = _smoothed(t, x, y, lo, hi, rate)
    qx = np.r_[np.interp(t0, ts, sx), sx[w - a], np.interp(t1, ts, sx)]
    qy = np.r_[np.interp(t0, ts, sy), sy[w - a], np.interp(t1, ts, sy)]
    seg = np.hypot(np.diff(qx), np.diff(qy))
    L = seg.sum()
    if L < 5.0:
        return None
    arc = np.r_[0.0, np.cumsum(seg)] / L
    C = shapes2()[1][int(c)]
    target = np.interp(phi, np.linspace(0.0, 1.0, len(C)), C)
    own = arc[1:-1]
    want = (1 - s) * own + s * target
    want = np.where(t[w] - t0 < guard, np.minimum(want, own), want)
    want = np.where(t1 - t[w] < guard, np.maximum(want, own), want)
    fx, fy = np.asarray(x[w], np.float64) - sx[w - a], np.asarray(y[w], np.float64) - sy[w - a]    # its own small moves
    return w, np.interp(want, arc, qx) + fx, np.interp(want, arc, qy) + fy


def retime_path(t, x, y, mv):
    """The whole path re-timed (offline)."""
    t, X, Y = np.asarray(t, np.float64), np.asarray(x, np.float64).copy(), np.asarray(y, np.float64).copy()
    x0, y0 = X.copy(), Y.copy()
    for row in mv:
        r = retime_move(t, x0, y0, row)
        if r is not None:
            X[r[0]], Y[r[0]] = r[1], r[2]
    return X, Y


def retime_step(i, t, x, y, mv):
    """Step i re-timed (live): the same arithmetic as retime_path, from the path known up to lookahead2 steps on."""
    k = np.searchsorted(mv[:, 0], t[i], "left") - 1 if len(mv) else -1
    if k >= 0 and mv[k, 0] < t[i] < mv[k, 1]:
        r = retime_move(t, x, y, mv[k])
        if r is not None:
            j = np.searchsorted(r[0], i)
            if j < len(r[0]) and r[0][j] == i:
                return float(r[1][j]), float(r[2][j])
    return float(x[i]), float(y[i])


# ---- settle 3: stacks held, streams uneven ---------------------------------------------------------------------
def stack_runs(bm, mods: int) -> np.ndarray:
    """(n, 3): runs of stacked circles: first note's time, last note's time, when letting go ends (map ms)."""
    from ..formats.osu import apply_mods_to_difficulty, circle_radius
    from .fingers import rate_of
    rate = rate_of(mods)
    R = circle_radius(apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)[0])
    O, out, i = bm.objects, [], 0
    while i < len(O) - 1:
        j = i
        while (j + 1 < len(O) and O[j].is_circle and O[j + 1].is_circle and (O[j + 1].time - O[j].time) / rate < STACK_GAP_MS
               and math.hypot(O[j + 1].x - O[i].x, O[j + 1].y - O[i].y) < 0.5 * R):    # near the run's FIRST note: a
            # tightly spaced stream is not a stack (comparing neighbours held whole streams on their first note: 1.5
            # misses a stream)
            j += 1
        if j > i:
            b = float(O[j].time)
            end = min(float(O[j + 1].time) if j + 1 < len(O) else b + STACK_RELEASE_MS * rate, b + STACK_RELEASE_MS * rate)
            out.append((float(O[i].time), b, end))
        i = j + 1
    return np.asarray(out, np.float64).reshape(-1, 3)


def stack_offsets(idx, t, x, y, runs):
    """Offsets (x, y) at the steps idx (any order) from the stack holds; reads x, y only up to each step."""
    idx = np.atleast_1d(np.asarray(idx))
    ox, oy = np.zeros(len(idx)), np.zeros(len(idx))
    if not len(runs):
        return ox, oy
    T = t[idx]
    k = np.searchsorted(runs[:, 0], T, "left") - 1
    for n, (kk, tt) in enumerate(zip(k, T)):
        if kk < 0:
            continue
        a, b, end = runs[kk]
        if a < tt <= b:
            ax, ay = np.interp(a, t, x), np.interp(a, t, y)
            ox[n], oy[n] = STACK_HOLD * (ax - x[idx[n]]), STACK_HOLD * (ay - y[idx[n]])
        elif b < tt < end:
            ax, ay = np.interp(a, t, x), np.interp(a, t, y)
            u = min(max((tt - b) / max(end - b, 1e-6), 0.0), 1.0)
            f = 1 - u * u * (3 - 2 * u)
            ox[n], oy[n] = STACK_HOLD * (ax - np.interp(b, t, x)) * f, STACK_HOLD * (ay - np.interp(b, t, y)) * f
    return ox, oy


def lurch_times(bm, mods: int, seed: int, t) -> np.ndarray:
    """When along the path each step is played (map ms): the step's own time, a smoothly varying bit ahead or behind
    inside streams, never backwards."""
    from .fingers import rate_of
    rate = rate_of(mods)
    t = np.asarray(t, np.float64)
    O = bm.objects
    w = np.zeros(len(t))
    for i in range(1, len(O)):
        p, o = O[i - 1], O[i]
        if not (p.is_circle and o.is_circle):
            continue
        gap = (o.time - p.time) / rate
        if gap > STREAM_GAP_MS:
            continue
        s = 1.0 - float(np.clip((gap - RAMP_MS[0]) / (RAMP_MS[1] - RAMP_MS[0]), 0, 1))     # where settle 2 does not act
        m = (t >= p.time) & (t <= o.time)
        w[m] = np.maximum(w[m], s)
    if not w.any():
        return t
    k = max(int(60.0 * rate / STEP_MS), 1)                    # eases in and out over ~60 ms
    ker = np.hanning(2 * k + 1)
    w = np.convolve(w, ker / ker.sum(), "same")
    # ... and is nothing at the notes themselves: shifted there, the cursor was off the note when the model pressed it
    # (misses in streams 0.0-0.1 -> 0.2-0.5 a stream); players' presses move with their cursor, the model's do not
    T = np.array([o.time for o in O if not o.is_spinner], np.float64)
    if len(T) > 1:
        j = np.clip(np.searchsorted(T, t), 1, len(T) - 1)
        prev, nxt = T[j - 1], T[j]
        near = np.minimum(np.abs(t - prev), np.abs(nxt - t)) / np.maximum((nxt - prev) / 2, 1e-6)
        w = w * np.clip(near / NOTE_FREE, 0, 1) ** 2
    sig, tau = LURCH
    a = math.exp(-(STEP_MS / rate) / tau)
    z = np.random.default_rng([abs(int(seed)), 12]).normal(size=len(t))
    u = v = 0.0
    d = np.zeros(len(t))
    for i in range(len(t)):                                  # smoothed twice: the speed changes in waves
        u = a * u + math.sqrt(1 - a * a) * z[i]
        v = a * v + math.sqrt(1 - a * a) * u
        d[i] = v
    d *= sig / max(float(np.std(d)), 1e-9) * rate
    return np.maximum.accumulate(t + w * d)


# ---- settle 5: sliders followed ------------------------------------------------------------------------------
def slider_follow(bm, mods: int, t, mv=None) -> np.ndarray:
    """(10, len(t)): per step, how much the slider pull applies (0..1), the ball (x, y, recorded-replay space) and how
    far the ball goes in SLIDER["lead_ms"] before it (dx, dy); and how much an exit holds back (0..1) with the slider's
    end and the next note (x, y, x, y) (EXIT; from the exits among the moves mv)."""
    from ..analysis.judge import tail_check_time
    from ..formats.osu import apply_mods_to_difficulty, stack_offset
    from .fingers import rate_of
    rate = rate_of(mods)
    cs = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)[0]
    hr = bool(mods & 16)
    t = np.asarray(t, np.float64)
    out = np.zeros((10, len(t)))
    O, P = bm.objects, SLIDER
    for i, o in enumerate(O):
        if not o.is_slider:
            continue
        off = stack_offset(cs, o.stack_height)
        te, tc = float(o.end_time), float(tail_check_time(o))
        tn = float(O[i + 1].time) if i + 1 < len(O) else te + 1e4
        rel_end = min(tc + P["rel_ms"] * rate, tn - P["guard_ms"] * rate)
        hold_end = min(tc, rel_end - 0.3 * P["rel_ms"] * rate)
        lo, hi = np.searchsorted(t, o.time, "right"), np.searchsorted(t, rel_end, "left")
        if hi <= lo:
            continue
        T = t[lo:hi]
        w = _smooth((T - o.time) / (P["in_ms"] * rate)) * np.where(T <= hold_end, 1.0, 1 - _smooth((T - hold_end) / max(rel_end - hold_end, 1e-6)))

        def ball(q):
            bx, by = o.position_at(min(max(q, o.time), te))
            return bx + off, (384 - by if hr else by) + off
        B = np.array([ball(q) for q in T]).reshape(-1, 2)
        Bp = np.array([ball(q - P["lead_ms"] * rate) for q in T]).reshape(-1, 2)
        m = w > out[0, lo:hi]
        out[0, lo:hi] = np.where(m, w, out[0, lo:hi])
        out[1, lo:hi] = np.where(m, B[:, 0], out[1, lo:hi])
        out[2, lo:hi] = np.where(m, B[:, 1], out[2, lo:hi])
        out[3, lo:hi] = np.where(m, B[:, 0] - Bp[:, 0], out[3, lo:hi])
        out[4, lo:hi] = np.where(m, B[:, 1] - Bp[:, 1], out[4, lo:hi])
    for row in (mv if mv is not None and mv.shape[1] >= 10 else ()):
        if row[3] != -4.0:
            continue
        tc, sw = row[0], row[4]
        a = tc - EXIT["hold_ms"] * rate
        lo, hi = np.searchsorted(t, a, "right"), np.searchsorted(t, tc, "right")      # up to and with the tail check
        if hi <= lo:
            continue
        out[5, lo:hi] = sw * _smooth((t[lo:hi] - a) / (EXIT["hold_ms"] * rate))
        out[6:10, lo:hi] = np.asarray(row[6:10], np.float64)[:, None]
    return out


def follow_offsets(idx, x, y, sf):
    """Offsets (x, y) at the steps idx from the slider pull: reads x, y at those steps only."""
    idx = np.atleast_1d(np.asarray(idx))
    W, BX, BY, DX, DY, W2, EX, EY, NX, NY = sf[:, idx]
    k = SLIDER["k"]
    X, Y = np.asarray(x, np.float64)[idx], np.asarray(y, np.float64)[idx]
    ox, oy = W * ((k - 1) * (X - BX) + DX), W * ((k - 1) * (Y - BY) + DY)
    if (W2 > 0).any():                           # an exit held back (EXIT): as exit_excess
        L = np.hypot(NX - EX, NY - EY)
        ok = (W2 > 0) & (L >= 1.0)
        Ls = np.where(ok, L, 1.0)
        ux, uy = (NX - EX) / Ls, (NY - EY) / Ls
        e = np.where(ok, EXIT["back"] * L, 0.0)
        ox, oy = ox - W2 * e * ux, oy - W2 * e * uy
    return ox, oy


def dt_smoothing(bm, mods: int, t):
    """(weights, per-step share) of the DT smoothing (DT_SMOOTH), or None when the play is not faster than NoMod."""
    from .fingers import rate_of
    rate = rate_of(mods)
    if rate <= 1.0:
        return None
    t = np.asarray(t, np.float64)
    sd = DT_SMOOTH[0] * rate / STEP_MS                       # in steps
    K = max(int(math.ceil(3 * sd)), 1)
    w = np.exp(-0.5 * (np.arange(-K, K + 1) / sd) ** 2)
    w /= w.sum()
    T = np.array([o.time for o in bm.objects if not o.is_spinner], np.float64)
    f = np.ones(len(t))
    if len(T) > 1:
        j = np.clip(np.searchsorted(T, t), 1, len(T) - 1)
        prev, nxt = T[j - 1], T[j]
        near = np.minimum(np.abs(t - prev), np.abs(nxt - t)) / np.maximum((nxt - prev) / 2, 1e-6)
        f = np.clip(near / DT_SMOOTH[1], 0, 1) ** 2
    for o in bm.objects:                                     # not in spinners: spinners.py shapes those (smoothed, a
        if o.is_spinner:                                     # guarded spin could turn clockwise for a moment)
            f[(t >= o.time) & (t <= o.end_time)] = 0.0
    return w, f


def turn_rows(bm, mods: int) -> np.ndarray:
    """Quick back-and-forth notes (TURN): rows (note time, from, to, W1, W2, bisector x, y, note x, y, A * R), map ms and
    model space, by note time."""
    from .features import map_arrays
    from .fingers import rate_of
    m = map_arrays(bm, mods)
    rate, R = rate_of(mods), float(m.radius)
    rows = []
    for i in range(1, len(m.kind) - 1):
        if not (m.kind[i - 1] == 0 and m.kind[i] == 0 and m.kind[i + 1] == 0):
            continue
        g1 = (m.start[i] - m.start[i - 1]) / rate
        g2 = (m.start[i + 1] - m.start[i]) / rate
        if not (TURN["lo_ms"] <= g1 <= TURN["hi_ms"] and TURN["lo_ms"] <= g2 <= TURN["hi_ms"]):
            continue
        p0 = np.array([m.x[i - 1], m.y[i - 1]])
        p1 = np.array([m.x[i], m.y[i]])
        p2 = np.array([m.x[i + 1], m.y[i + 1]])
        d1, d2 = float(np.linalg.norm(p1 - p0)), float(np.linalg.norm(p2 - p1))
        if d1 < TURN["dmin"] * R or d2 < TURN["dmin"] * R:
            continue
        u, u2 = (p1 - p0) / d1, (p2 - p1) / d2
        if float(u @ u2) > TURN["cos"]:
            continue
        b = u - u2
        b = b / float(np.linalg.norm(b))
        w1, w2 = TURN["wfrac"] * g1 * rate, TURN["wfrac"] * g2 * rate
        ti = float(m.start[i])
        rows.append((ti, ti - w1, ti + w2, w1, w2, float(b[0]), float(b[1]), float(p1[0]), float(p1[1]), TURN["A"] * R))
    return np.array(rows, np.float64).reshape(-1, 10)


def turn_offset(j, t, x, y, rows) -> tuple[float, float]:
    """Offset (x, y) of step j for TURN, from the model's own path. Scalar arithmetic only (path() runs this per step
    as step() does), so offline and live agree to the bit."""
    tj = float(t[j])
    ox = oy = 0.0
    k = int(np.searchsorted(rows[:, 1], tj, "right"))      # rows starting before tj (rows are in time order)
    for r in range(max(k - 4, 0), k):
        ti, lo, hi, w1, w2, bx, by, px, py, a = (float(v) for v in rows[r])
        if not (lo < tj < hi):
            continue
        s = tj - ti
        w = 1.0 + s / w1 if s < 0 else 1.0 - s / w2
        w = min(max(w, 0.0), 1.0)
        c = w * w * (3.0 - 2.0 * w)
        lat = (float(x[j]) - px) * -by + (float(y[j]) - py) * bx
        q = int(np.searchsorted(t, ti, "right"))
        q0, q1 = max(q - 1, 0), min(q, len(t) - 1)
        l0 = (float(x[q0]) - px) * -by + (float(y[q0]) - py) * bx
        l1 = (float(x[q1]) - px) * -by + (float(y[q1]) - py) * bx
        f = (ti - float(t[q0])) / (float(t[q1]) - float(t[q0])) if q1 > q0 else 0.0
        side = TURN["squeeze"] * c * (lat - (l0 + f * (l1 - l0)))
        ox = ox + (a * c * bx + side * by)
        oy = oy + (a * c * by - side * bx)
    return ox, oy


def turn_reach(rows) -> int:
    """Steps ahead a step needs the model's path for TURN (to where it is at the note's time)."""
    return int(math.ceil(float(rows[:, 3].max()) / STEP_MS)) + 3 if len(rows) else 0


# ---- one door for generate_batch and live play --------------------------------------------------------------------
class Settler:
    """Settling for one play under a version ("settle 1", "settle 2", "settle 3"; anything else: none). `path` settles
    a whole path (offline), `step` one step given the path known `ahead` steps further (live); the two agree exactly."""

    def __init__(self, bm, mods: int, seed: int, version=VERSION, t=None):
        self.v = version if version in ("settle 1", "settle 2", "settle 3", "settle 4", "settle 5", "settle 6") else None
        real = {"settle 4": True, "settle 5": 2, "settle 6": 2}.get(self.v, False)
        turns = self.v == "settle 6"
        if real:
            self.v = "settle 3"                  # the same layers, with real moves' shapes (and settle 5's sliders)
        self.data, self.ahead, self.runs, self.tt, self.sf, self.post = None, 0, None, None, None, None
        self.turns = None
        if self.v == "settle 1":
            self.data = windows(bm, mods)
            self.ahead = lookahead(self.data)
        elif self.v in ("settle 2", "settle 3"):
            self.data = moves(bm, mods, seed, self.v == "settle 3", real)
            self.ahead = lookahead2(self.data)
            if self.v == "settle 3":
                if t is None:
                    from .features import time_grid
                    t = time_grid(bm)
                self.runs = stack_runs(bm, mods)
                if real == 2:
                    self.sf = slider_follow(bm, mods, t, self.data)
                if turns:
                    self.turns = turn_rows(bm, mods)
                    if not len(self.turns):
                        self.turns = None
                    else:
                        self.ahead = max(self.ahead, turn_reach(self.turns))
                self.tt = lurch_times(bm, mods, seed, t)
                lead = float((self.tt - np.asarray(t, np.float64)).max()) if len(t) else 0.0
                self.ahead += int(math.ceil(max(lead, 0.0) / STEP_MS)) + 2
                if real == 2:
                    self.post = dt_smoothing(bm, mods, t)
                    if self.post is not None:
                        self.ahead += len(self.post[0]) // 2
        self.cache, self.fcache = {}, {}
        self._turn_done = set()

    def path(self, t, x, y):
        if self.v == "settle 1":
            return settle_path(t, x, y, self.data)
        if self.v == "settle 2":
            return retime_path(t, x, y, self.data)
        if self.v == "settle 3":
            t = np.asarray(t, np.float64)
            X, Y = retime_path(t, x, y, self.data)
            ox, oy = stack_offsets(np.arange(len(t)), t, np.asarray(x, np.float64), np.asarray(y, np.float64), self.runs)
            X, Y = X + ox, Y + oy
            if self.sf is not None:
                fx, fy = follow_offsets(np.arange(len(t)), x, y, self.sf)
                X, Y = X + fx, Y + fy
            if self.turns is not None:                   # TURN: only the steps near a quick back-and-forth note
                X, Y = X.copy(), Y.copy()
                for r in self.turns:
                    for j in np.flatnonzero((t > r[1]) & (t < r[2])):
                        if j not in self._turn_done:
                            self._turn_done.add(j)
                            a, b = turn_offset(j, t, x, y, self.turns)
                            X[j], Y[j] = X[j] + a, Y[j] + b
                self._turn_done = set()
            X, Y = np.interp(self.tt, t, X), np.interp(self.tt, t, Y)
            if self.post is not None:                    # DT: smoothed, not at the notes (DT_SMOOTH)
                w, f = self.post
                K, n = len(w) // 2, len(t)
                ax, ay = np.zeros(n), np.zeros(n)
                for k in range(-K, K + 1):                   # in the order step() adds them: the same bits
                    ix = np.clip(np.arange(n) + k, 0, n - 1)
                    ax = ax + w[k + K] * X[ix]
                    ay = ay + w[k + K] * Y[ix]
                X, Y = X + f * (ax - X), Y + f * (ay - Y)
            return X, Y
        return np.asarray(x, np.float64), np.asarray(y, np.float64)

    def _settled(self, j, t, x, y):
        """Step j re-timed and held (settle 3, before the streams' timing)."""
        if j not in self.cache:
            a, b = retime_step(j, t, x, y, self.data)
            ox, oy = stack_offsets([j], t, x, y, self.runs)
            a, b = a + ox[0], b + oy[0]                  # in path()'s order
            if self.sf is not None:
                fx, fy = follow_offsets([j], x, y, self.sf)
                a, b = a + fx[0], b + fy[0]
            if self.turns is not None:
                ta, tb = turn_offset(j, t, x, y, self.turns)
                a, b = a + ta, b + tb
            self.cache[j] = (a, b)
        return self.cache[j]

    def step(self, i, t, x, y):
        if self.v == "settle 1":
            a, b = settle_steps([i], t, x, y, self.data)
            return float(a[0]), float(b[0])
        if self.v == "settle 2":
            return retime_step(i, t, x, y, self.data)
        if self.v == "settle 3" and self.post is not None:
            w, f = self.post
            K, n = len(w) // 2, len(t)
            for old in [k for k in self.fcache if k < i - K - 2]:
                del self.fcache[old]
            ax = ay = 0.0
            for k in range(-K, K + 1):
                j = min(max(i + k, 0), n - 1)
                if j not in self.fcache:
                    self.fcache[j] = self._step3(j, t, x, y)
                ax = ax + w[k + K] * self.fcache[j][0]
                ay = ay + w[k + K] * self.fcache[j][1]
            a, b = self.fcache[i]
            return float(a + f[i] * (ax - a)), float(b + f[i] * (ay - b))
        if self.v == "settle 3":
            return self._step3(i, t, x, y)
        return float(x[i]), float(y[i])

    def _step3(self, i, t, x, y):
        """Step i of settle 3 (and 4, 5), before the DT smoothing."""
        q = self.tt[i]
        j = int(np.searchsorted(t, q, "right"))          # q lies in [t[j-1], t[j]) (or at the end)
        j0, j1 = max(j - 1, 0), min(j, len(t) - 1)
        for old in [k for k in self.cache if k < j0 - 2]:
            del self.cache[old]
        a0, b0 = self._settled(j0, t, x, y)
        if j1 == j0:
            return a0, b0
        a1, b1 = self._settled(j1, t, x, y)
        return float(np.interp(q, [t[j0], t[j1]], [a0, a1])), float(np.interp(q, [t[j0], t[j1]], [b0, b1]))
