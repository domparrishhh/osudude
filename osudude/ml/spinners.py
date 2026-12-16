"""How fast the AI spins: like a good player, not as fast as the game allows.

The user (14 Dec 2026): a good spin is about 320-340 RPM, a fast one 350-390, and racing to the 477 the game
caps at looks unrealistic. Top-1000 players on 1,317 spinners (250 players, real time, once it is going): 10% under
316, a quarter under 348, half under 385, a quarter over 425, 5% over 490. So the target is 330-390.

Two parts. The reward (rlenv.py, `pay`) is full in that band, falls to nothing at 430 and turns into a cost above, so
the model learns the pace. The limit (`Limiter`, in generate.PolicyBatch: evaluation, replays and live play) holds
every spinner to a top pace of its own, drawn from 340-390 with the play's seed: people don't spin at one fixed speed,
and models from before the new reward averaged 418.

The circles get a size the same way. The model turns at about 10 px from the centre, which costs it nothing in the
game's eyes; the same players turn at 45 px (median; 10% under 22, 10% over 89, 1,136 spinners). Each play has a size of its own
(spread 0.44 in log) and each spinner varies around it (0.32). Only the distance from the centre changes, never the angle,
so what the spinner scores is untouched.

A short spinner with DT and a high OD can need more than 390 to clear. There the band reaches up to what a 300 needs
plus room for the slow start, which is much on a short spinner and little on a long one.

Style 2 (15 Dec 2026). The user, watching r079 live: "the same tight, roughly 10-pixel ring at 400-plus RPM" every time,
where a person's last spinner after the hardest part "might be big and loose, almost like they're celebrating". Partly a
live bug (one fixed seed gave every live play the same 22 px circles), partly this module: each spinner's pace was drawn
on its own from 340-390, with nothing of the play's own style or of the moment. 2,180 spinners of 319 top-1000 players
(data/spin_context.pkl):
  * every play has a style: between plays, pace varies by 49 RPM and size by 0.45 (log); within one, 34 RPM and 0.27
  * the last spinner of a map is 37 RPM faster and 0.26 (log, +30%) bigger than the same play's earlier ones
  * what came just before hardly matters within a play (0.03 log size per note a second)
  * real-time median, not the last spinner: 359 RPM without DT (10-90%: 297-419), 387 with DT (324-458)
So the pace and size are the play's, varied per spinner, and the last one is bigger and faster. People's circles are
also less regular than the model's: their centre sits 6 px off the spinner's (median; 90%: 15), the model's 2.5, and
their size breathes (sd of log size across 200 ms: 0.145, the model's 0.084). Each spinner gets an off-centre point
(OFFSET_PX) and a slow breathing of its size (BREATHE). The limit also lifts a
model that spins slower than its pace by up to LIFT (the hand going faster, the way the circles make it go wider): the
pace a spinner is played at is the person's, the model decides when and which way.

Style 3 (15 Dec 2026, afternoon). The user, playtesting r083 live: the spinner is "this weird engineered circle thing ...
spinning in a kind of impossible way". Measured on r083's exports against 1,293 spinners of top-1000 players (60 Hz,
real time, scratch spinshape.py):
  * players spin ovals, not circles: short axis / long axis 0.77 (median; 10-90%: 0.61-0.90), r083 0.96
  * each player leans the oval their own way: across players any angle (a slight lean towards 117 degrees, screen, y
    down), within a play it stays put (spread ~15 degrees), across one player's plays ~25
  * each turn retraces the last: r083's size jumped from frame to frame with the model's own tiny circles (WOBBLE: its
    radius over its own average, 0.5-1.9x), drawing a spirograph rosette; frame-to-frame |d log r| 0.20, players 0.14,
    while its slow size change was smaller than theirs (0.27 / 0.34) and its turns more even (cv of the turning per frame
    0.19, players 0.35)
So the played spinner is now an oval of the play's own shape and lean, at the play's own size, breathing slowly; the
model's turns still set when, which way and (up to the pace) how fast, but not the shape. The pace varies within a turn
like a hand's (OVAL["uneven"]), around the same average. Calibrated on r083 against top-1000 players on the same 30 maps
(scratch spincal.py; style 2 / style 3 / players, medians): short/long axis 0.97 / 0.76 / 0.79, unevenness 0.15 / 0.30 /
0.31, frame-to-frame size jumps 0.20 / 0.12 / 0.15, turn-to-turn size 0.10 / 0.16 / 0.15, slow size change 0.29 / 0.30 /
0.31. OVAL["aspect"] is 0.81 to measure 0.77: the breathing and wobble make the measured oval a little flatter.
Pictures: docs/spinners-style3.png (rows: r083 style 2, style 3, players)."""
from __future__ import annotations

import numpy as np

from ..analysis.judge import spinner_judgement
from ..formats.osu import apply_mods_to_difficulty
from .fingers import rate_of

FAST_RPM = 390.0             # real time; the top of the band the training reward pays in full (rlenv.py)
# a play's pace: mean (real RPM; DT: +dt), spread between plays and between one play's spinners, the last spinner's
# extra, and the range (style 2, see the top)
PACE = {"mean": 360.0, "dt": 25.0, "play": 45.0, "spinner": 30.0, "last": 37.0, "range": (290.0, 470.0)}
LIFT = 1.2                   # the most the hand speeds up a model that spins slower than the pace
EXIT_MS = 50.0               # coming out of a spinner, the played cursor gets back to the model's in about this long
# ... starting this long (real ms) before the spinner ends: flying back only after it, the next note came too soon
# (r079: 2.4% misses on the first note after a spinner, against 1.0% with no limit at all)
EXIT_LEAD_MS = 120.0
# Room over what a 300 needs on average: a little, plus the time it takes to get going. A flat 1.25 left r069 short on
# spinners of 1.0-1.5 s that need ~330 (82% cleared, players 91%, unlimited 90%); a flat 1.4 let every DT spinner go 420
NEED_MARGIN, SPIN_UP_S = 1.1, 0.25
TOP_RPM = 470.0              # ... but no faster than people go: on DT spinners under 0.8 s (real), top-1000 players spin
                             # 380 RPM (median), 443 (90%), 465 (97%), and take the 100. At 500, r079 spun Witch Doctor's
                             # short HDHRDT spinners at 490-540 (15 Dec 2026)
SMOOTH_MS = 250.0            # the limit holds for a running average this long, so single steps still vary ...
CIRCLE_PX, CIRCLE_PLAY, CIRCLE_SPINNER = 45.0, 0.45, 0.27    # median radius; log spread between plays, within a play
CIRCLE_LAST = 0.26           # the last spinner of a map, in log: +30%
CIRCLE_RANGE = (18.0, 130.0)
OFFSET_PX = (6.0, 0.6)       # where a spinner's circles are centred: px off the spinner's centre (median, log spread)
CENTRE_ROOM = 0.35            # ... but at most this share of the circles' size off
BREATHE = (0.12, 0.5, 250.0)  # slow change of the circles' size: sd of log size (median, log spread between spinners), ms
WOBBLE = (0.5, 1.9)          # how far one turn may be under or over the spinner's own size
GLIDE_MS = 100.0             # how fast the cursor gets from where it was to that circle
LIMIT = "pace and ovals 3"    # what plays are recorded with (style 3, 15 Dec 2026 afternoon)
STYLE2 = "pace and circles 2"  # style 2 (15 Dec 2026, 04:00 to the afternoon); "pace and circles" = style 1 (14 Dec,
                              # 18:30 to 15 Dec); True = the pace alone (14 Dec 2026, 16:30-18:30)
BURST = 1.25                 # ... up to this many times the limit
# style 3's ovals (see the top): short/long axis (median, log spread between plays and between one play's spinners,
# range); lean (degrees, screen, y down: the AI's own habit, spread between plays and spinners); how unevenly a turn goes:
# the cursor runs ahead of and behind an evenly turning point, randomly (sd in radians, its log spread between plays, how
# long it lasts in real ms) and with a push twice a turn (radians, log spread between plays), never by more than
# AHEAD (the share of the even step a frame may go faster or slower), so the average pace is the even one
OVAL = {"aspect": 0.81, "aspect_play": 0.11, "aspect_spinner": 0.11, "range": (0.45, 0.97),
        "tilt": 117.0, "tilt_play": 20.0, "tilt_spinner": 15.0,
        "uneven": 0.2, "uneven_play": 0.4, "uneven_ms": 150.0, "wave": 0.07, "wave_play": 0.4}
AHEAD = (0.4, 1.8)
# style 3's breathing (as BREATHE) and quick wobble of the size (sd of log size, real ms). Calibrated on r083 against
# top-1000 players on the same 30 maps: with (0.12, 0.5, 250) and no wobble the turns retraced too exactly (turn-to-turn
# sd of log size 0.075, players 0.15; slow change 0.26 / 0.31; quick 0.12 / 0.18)
BREATHE3 = (0.22, 0.4, 300.0)
# A spinner always gets spun. The user, live on osu!memories DT (15 Dec 2026, evening): the second spinner "completely
# ignored", the third "took a second for the model to realize". In the replay the model sat still at the centre with no
# key down, then slid out and back along one line for 900 ms (no turn, so nothing to follow), and pressed 332 ms in;
# offline the same spinner stalled like that in 1 play in 16, with or without the break rest. Players start turning
# 40-115 ms in and hold a key throughout. So the played turn is never under FLOOR of the pace once a human spin-up has
# passed (from START_MS over SPIN_UP_MS, real), and generate holds a key while it spins if the model holds none.
FLOOR, START_MS, SPIN_UP_MS = 0.9, 40.0, 300.0
KEY_MS = 30.0                # ... the key: from this long (real) into the spinner
WOBBLE3 = (0.17, 35.0)


def style_of(style) -> int:
    """1 (True, "pace and circles"), 2 (STYLE2) or 3 (LIMIT)."""
    return 3 if style == LIMIT else 2 if style == STYLE2 else 1


def pay(rpm, rw, fast=FAST_RPM):
    """Share of the full spinner pay at this real-time, counterclockwise speed. fast = top of the band here."""
    rpm = np.asarray(rpm, float)
    up = np.interp(rpm, (rw["spin_floor"], rw["spin_base"], rw["spin_good"], rw["spin_full"]), (-1.0, 0.0, rw["good_pay"], 1.0))
    over = np.interp(rpm - fast, (0.0, rw["spin_over"], rw["spin_wild"]), (0.0, 1.0, 2.0))
    return up - over


def fast_rpm(need_half_turns, real_s):
    """Top of the band for a spinner that needs this many half turns in real_s seconds."""
    need = NEED_MARGIN * np.asarray(need_half_turns, float) * 30.0 / np.maximum(np.asarray(real_s, float) - SPIN_UP_S, 0.1)
    return np.clip(need, FAST_RPM, TOP_RPM)


def last_spinners(bm) -> set:
    """Indices of the spinners with no note after them: a map's last spinner(s)."""
    out = set()
    for i in range(len(bm.objects) - 1, -1, -1):
        if not bm.objects[i].is_spinner:
            break
        out.add(i)
    return out


def own_paces(bm, mods: int, seed: int, style=LIMIT) -> dict:
    """Each spinner's own pace (real RPM) in a play with this seed: {object index: rpm}."""
    rng = lambda *k: np.random.default_rng([abs(int(seed)), *k])  # noqa: E731
    if style_of(style) == 1:
        return {i: rng(i).uniform(340.0, 390.0) for i, o in enumerate(bm.objects) if o.is_spinner}
    P, last = PACE, last_spinners(bm)
    play = P["mean"] + (P["dt"] if rate_of(mods) > 1 else 0.0) + P["play"] * rng(3).normal()
    return {i: float(np.clip(play + P["spinner"] * rng(i).normal() + (P["last"] if i in last else 0.0), *P["range"]))
            for i, o in enumerate(bm.objects) if o.is_spinner}


def spin_limits(bm, mods: int, t, seed: int, style=LIMIT) -> np.ndarray:
    """For every step time t (map ms): the pace of the spinner going on, 0 outside spinners."""
    out, rate = np.zeros(len(t), np.float32), rate_of(mods)
    od = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)[2]
    own = own_paces(bm, mods, seed, style)
    for i, o in enumerate(bm.objects):
        if not o.is_spinner or o.end_time <= o.time:
            continue
        req = spinner_judgement(0.0, o.end_time - o.time, od)[0]
        fast = float(fast_rpm(req + 1 if req > 0 else 0, (o.end_time - o.time) / 1000.0 / rate))
        out[(t >= o.time) & (t <= o.end_time)] = own[i] if fast <= FAST_RPM else max(fast, own[i])
    return out


def spin_left(bm, mods: int, t) -> np.ndarray:
    """For every step time t (map ms): real ms until the spinner going on ends, 0 outside spinners."""
    out, rate = np.zeros(len(t), np.float32), rate_of(mods)
    t = np.asarray(t, float)
    for o in bm.objects:
        if o.is_spinner and o.end_time > o.time:
            m = (t >= o.time) & (t <= o.end_time)
            out[m] = (o.end_time - t[m]) / rate
    return out


def spin_shapes(bm, t, seed: int, style=LIMIT) -> np.ndarray:
    """For every step time: (centre x, centre y, breathing) of the circles in the spinner going on (px, px, sd of log
    size), zeros outside spinners; style 3 adds its oval's short/long axis, lean (radians), random unevenness (radians),
    push twice a turn (radians) and where in the turn that push is (radians). Style 2+."""
    v3 = style_of(style) == 3
    out = np.zeros((len(t), 8 if v3 else 3), np.float32)
    play = np.random.default_rng([abs(int(seed)), 5]).normal(size=4)
    O = OVAL
    for i, o in enumerate(bm.objects):
        if o.is_spinner and o.end_time > o.time:
            g = np.random.default_rng([abs(int(seed)), i, 4])
            r, a = OFFSET_PX[0] * np.exp(OFFSET_PX[1] * g.normal()), g.uniform(0, 2 * np.pi)
            b = BREATHE3 if v3 else BREATHE
            row = [r * np.cos(a), r * np.sin(a), b[0] * np.exp(b[1] * g.normal())]
            if v3:
                h = np.random.default_rng([abs(int(seed)), i, 6]).normal(size=3)
                asp = np.clip(O["aspect"] * np.exp(O["aspect_play"] * play[0] + O["aspect_spinner"] * h[0]), *O["range"])
                tilt = np.radians(O["tilt"] + O["tilt_play"] * play[1] + O["tilt_spinner"] * h[1])
                row += [asp, tilt, O["uneven"] * np.exp(O["uneven_play"] * play[2]), O["wave"] * np.exp(O["wave_play"] * play[3]),
                        np.random.default_rng([abs(int(seed)), i, 7]).uniform(0, 2 * np.pi)]
            out[(t >= o.time) & (t <= o.end_time)] = row
    return out


def spin_radii(bm, t, seed: int, style=LIMIT) -> np.ndarray:
    """For every step time: the radius (px) of the circles in the spinner going on, 0 outside spinners."""
    out = np.zeros(len(t), np.float32)
    v1 = style_of(style) == 1
    play = np.random.default_rng([abs(int(seed)), 2]).normal() * (0.44 if v1 else CIRCLE_PLAY)
    last = set() if v1 else last_spinners(bm)
    for i, o in enumerate(bm.objects):
        if o.is_spinner and o.end_time > o.time:
            own = np.random.default_rng([abs(int(seed)), i, 2]).normal() * (0.32 if v1 else CIRCLE_SPINNER)
            own += CIRCLE_LAST if i in last else 0.0
            out[(t >= o.time) & (t <= o.end_time)] = np.clip(CIRCLE_PX * np.exp(play + own), *((18.0, 110.0) if v1 else CIRCLE_RANGE))
    return out


class Limiter:
    """The cursor as it is played. Inside a spinner it follows the model's own turns at no more than the pace, on
    circles of a person's size; everywhere else it is the model's cursor.

    The model must not see the difference while it spins: shown its own cursor being held back, r069 slowed down
    further and further (spinners cleared 100% -> 74%). At the end of the spinner it carries on from where the
    played cursor is."""

    def __init__(self, cur, prev, rates, step_ms: float, lift: float = 1.0, exit_ms: float | None = None):
        import torch
        self.torch = torch
        # exit_ms: after a spinner the model goes on from its own cursor, as in training, and the played one comes back
        # to it in about this long (real ms); None = the model goes on from the played cursor (until 15 Dec 2026)
        self.exit_ms = exit_ms
        self.off = torch.zeros_like(cur)
        self.lift = float(lift)                                                                      # LIFT, or 1 = never faster
        self.mavg = torch.zeros(len(cur), device=cur.device)                                        # the model's own RPM
        self.ms = step_ms / torch.as_tensor(np.asarray(rates, np.float32), device=cur.device)      # real ms per step
        self.avg = torch.zeros(len(cur), device=cur.device)                                         # running RPM
        self.r_avg = torch.zeros_like(self.avg)                                                      # the model's own radius
        self.size = torch.zeros_like(self.avg)                                                       # the played one
        self.at, self.before, self.on = cur.clone(), prev.clone(), torch.zeros(len(cur), dtype=torch.bool, device=cur.device)
        self.centre = torch.zeros_like(cur)                                                          # the circles' centre
        self.theta = torch.zeros_like(self.avg)                                                      # angle about it
        self.breath = torch.zeros_like(self.avg)                                                     # log size, slowly
        self.t_on = torch.zeros_like(self.avg)                                                       # real ms into the spinner
        self.uneven = torch.zeros_like(self.avg)                                                     # style 3: ahead of the even turn
        self.ph = torch.zeros_like(self.avg)                                                         # ... the phase played
        self.quick = torch.zeros_like(self.avg)                                                      # ... quick wobble of the size

    def _phase(self, d, asp, tilt):
        """Style 3: (size, phase) of the point d (B, 2) from the oval's centre on an oval of this shape and lean."""
        torch = self.torch
        cs, sn = tilt.cos(), tilt.sin()
        qx, qy = cs * d[:, 0] + sn * d[:, 1], (-sn * d[:, 0] + cs * d[:, 1]) / asp
        return torch.sqrt(qx * qx + qy * qy), torch.atan2(qy, qx)

    def _oval(self, size, phase, asp, tilt):
        torch = self.torch
        X, Y = size * phase.cos(), size * asp * phase.sin()
        cs, sn = tilt.cos(), tilt.sin()
        return torch.stack([cs * X - sn * Y, sn * X + cs * Y], -1)

    def hand_back(self, cur, prev, limit):
        """Before a step: (cur, prev) for the model to go on from."""
        if self.exit_ms is not None:
            return cur, prev
        over = (self.on & (limit <= 0))[:, None]
        return self.torch.where(over, self.at, cur), self.torch.where(over, self.before, prev)

    def step(self, cur, new, limit, radius=None, shape=None, z=None, left=None):
        """The model went from cur to new ((B, 2), around the spinner's centre); limit (B,) RPM, 0 outside spinners;
        radius (B,) of the circles in the same units as cur, None = the model's own; shape (B, 3): the circles' centre
        (same units) and breathing (spin_shapes), with z (B,) standard normals for the breathing; None = neither."""
        torch = self.torch
        was, self.on = self.on, limit > 0
        on = self.on
        ang = lambda p: torch.atan2(p[:, 1], p[:, 0])  # noqa: E731
        turn = torch.remainder(ang(cur) - ang(new) + torch.pi, 2 * torch.pi) - torch.pi      # counterclockwise on screen > 0
        rpm = turn / (2 * torch.pi) * 60000.0 / self.ms
        w = (self.ms / SMOOTH_MS).clamp(max=1.0)
        if self.lift > 1.0:                      # style 2: the running pace starts at the limit, not at 0, which let the
            self.avg = torch.where(on & ~was, limit, self.avg)       # first 250 ms of every spinner go 1.25x the limit
        if self.lift > 1.0:                      # a slow model is sped up towards the pace, never past it (room below)
            self.mavg = torch.where(on, self.mavg + (rpm - self.mavg) * w, torch.zeros_like(self.mavg))
            up = (limit / self.mavg.clamp_min(1.0)).clamp(1.0, self.lift)
            rpm = torch.where(on & (rpm > 0), rpm * up, rpm)
        room = torch.minimum((limit - self.avg) / w + self.avg, BURST * limit).clamp_min(0.0)
        rpm = torch.minimum(rpm, room)
        first = on & ~was
        self.t_on = torch.where(on, torch.where(first, torch.zeros_like(self.t_on), self.t_on + self.ms), torch.zeros_like(self.t_on))
        if self.lift > 1.0:                      # style 2+: never left unspun (FLOOR)
            up = ((self.t_on - START_MS) / SPIN_UP_MS).clamp(0.0, 1.0)
            rpm = torch.where(on, torch.maximum(rpm, FLOOR * limit * up), rpm)
        oval = shape is not None and shape.shape[1] >= 6           # style 3
        zb = z
        if oval:
            asp, tilt = shape[:, 3].clamp(0.3, 1.0), shape[:, 4]
            if z is not None and z.dim() == 2:
                zb, zu = z[:, 0], z[:, 1]
                zq = z[:, 2] if z.shape[1] > 2 else torch.zeros_like(rpm)
            else:
                zu = zq = torch.zeros_like(rpm)
            s0, p0 = self._phase(self.at, asp, tilt)                # the first step: the oval through the cursor
            self.theta = torch.where(first, p0, self.theta)        # theta: the even phase on the oval
            self.ph = torch.where(first, p0, self.ph)
            self.uneven = torch.where(first, torch.zeros_like(self.uneven), self.uneven)
            a0 = self.theta
        elif shape is not None:                  # angles go round the circles' own centre, which glides there
            self.theta = torch.where(first, ang(self.at), self.theta)
            a0 = self.theta
        else:
            a0 = ang(self.at)
        a, r = a0 - rpm * self.ms / 60000.0 * 2 * torch.pi, new.norm(dim=1)
        if oval:                                 # a turn goes faster and slower around the even one, a bounded way off it
            even = a - a0                                           # < 0: counterclockwise
            rho_u = torch.exp(-self.ms / OVAL["uneven_ms"])
            self.uneven = rho_u * self.uneven + torch.sqrt(1 - rho_u * rho_u) * shape[:, 5] * zu
            wave = shape[:, 6] * torch.sin(2 * a + shape[:, 7])
            d = a + self.uneven + wave - self.ph
            d = torch.where(even < 0, torch.maximum(torch.minimum(d, AHEAD[0] * even), AHEAD[1] * even), even)
            self.ph = self.ph + d
            self.uneven = self.ph - a - wave                        # what the bounds let through
            a_play = self.ph
        if radius is not None:
            w_r = (self.ms / GLIDE_MS).clamp(max=1.0)
            self.r_avg = torch.where(first, r, self.r_avg + (r - self.r_avg) * w_r)
            self.size = torch.where(first, s0 if oval else self.at.norm(dim=1), self.size)
            self.size = self.size + (radius - self.size) * w_r
            # style 3: the play's own size and nothing of the model's (its tiny circles' wobble drew rosettes)
            r = self.size if oval else self.size * (r / self.r_avg.clamp_min(1e-4)).clamp(*WOBBLE)
        c = torch.zeros_like(new)
        if shape is not None:
            w_r = (self.ms / GLIDE_MS).clamp(max=1.0)
            self.centre = torch.where(first[:, None], torch.zeros_like(new), self.centre)
            # never so far off that the circles stop going round the spinner's centre (then the game counts nothing)
            goal = shape[:, :2]
            far = goal.norm(dim=1, keepdim=True)
            room = CENTRE_ROOM * (self.size if radius is not None else r)[:, None]
            if oval:                             # ... its short axis
                room = room * asp[:, None]
            goal = goal * (room / far.clamp_min(1e-6)).clamp(max=1.0)
            self.centre = self.centre + (goal - self.centre) * w_r[:, None]
            rho = torch.exp(-self.ms / (BREATHE3 if oval else BREATHE)[2])
            self.breath = torch.where(first, torch.zeros_like(self.breath),
                                      rho * self.breath + torch.sqrt(1 - rho * rho) * shape[:, 2] * zb)
            r = r * torch.exp(self.breath)
            if oval:
                rho_q = torch.exp(-self.ms / WOBBLE3[1])
                self.quick = torch.where(first, torch.zeros_like(self.quick),
                                         rho_q * self.quick + torch.sqrt(1 - rho_q * rho_q) * WOBBLE3[0] * zq)
                r = r * torch.exp(self.quick)
            c = self.centre
            self.theta = a
        self.avg = torch.where(on, self.avg + (rpm - self.avg) * w, torch.zeros_like(self.avg))
        self.before = self.at
        p = c + (self._oval(r, a_play, asp, tilt) if oval else torch.stack([a.cos() * r, a.sin() * r], -1))
        if shape is not None:                    # the centre's glide must not turn it clockwise round the spinner's centre
            back = (torch.remainder(ang(self.at) - ang(p) + torch.pi, 2 * torch.pi) - torch.pi).clamp(max=0.0)
            cs, sn = back.cos(), back.sin()
            fix = (on & (back < 0) & (rpm >= 0))[:, None]                # only what the centre did, never the model's turn
            p = torch.where(fix, torch.stack([cs * p[:, 0] - sn * p[:, 1], sn * p[:, 0] + cs * p[:, 1]], -1), p)
            if oval:
                ph = self._phase(p - c, asp, tilt)[1]
                self.theta = torch.where(fix[:, 0], self.theta + (ph - self.ph), self.theta)
                self.ph = torch.where(fix[:, 0], ph, self.ph)
            else:
                self.theta = torch.where(fix[:, 0], ang(p - c), self.theta)
        if self.exit_ms is not None and left is not None:     # its last EXIT_LEAD_MS: on the way back to the model's
            u = (1 - left / EXIT_LEAD_MS).clamp(0.0, 1.0)
            u = (u * u * (3 - 2 * u))[:, None]
            p = torch.where(on[:, None] & (left > 0)[:, None], p + (new - p) * u, p)
        if self.exit_ms is not None:             # out of the spinner: the played cursor flies back to the model's
            k = torch.exp(-self.ms / self.exit_ms)[:, None]
            self.off = torch.where(on[:, None], p - new, self.off * k)
            self.at = new + self.off
        else:
            self.at = torch.where(on[:, None], p, new)
        return self.at
