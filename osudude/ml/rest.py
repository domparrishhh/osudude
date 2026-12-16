"""The hand rests in breaks.

Between the obvious patterns, the clearest difference from people (15 Dec 2026, scripts/look.py, 99 held-out maps): in a
break of 2 s or more top players' cursors travel 191 px/s (median; 90%: 747) and spread 23 px, resting near where they
were. r079's travel 624 px/s and spread 87 px; r048, which learned from people only and was never reinforced, already
travels 428 px/s and is off the playfield 62% of the time, r069 975 px/s. Nothing in a break is ever judged, so nothing
ever taught a model to keep still there, and the user watching it sees the cursor fly round the screen and off it.

So in a long gap between notes the played cursor settles where the hand was (kept on the playfield), drifts a little
(DRIFT_PX, slowly) and shakes like a resting hand, and hands back to the model's own cursor well before the next note
(LEAD_MS), the way players start moving to it about a second before. While resting the model is not shown any of this
and goes on from its own cursor, as in training; when the rest ends it takes over from where the hand rests, still
(`handoff`), so its approach to the first note starts there. Handing back to wherever the model had wandered made the
cursor sweep across the screen (1,000-1,600 px/s in some breaks). Evaluation, replays
and live play (generate.PolicyBatch); training needs nothing, since the model's own cursor is what it sees there too.

Rest 2 (15 Dec 2026, evening). The user, playtesting osu!memories DT live: in breaks "a whole bunch of micro shakes, not
like an actual person shaking", and K1 held down through a whole break where people "just tap the keys ... like a stim".
Measured in that replay against 189 breaks of 4 s+ by top-3000 players (look.pkl): the cursor turned back on itself 11-14
times a second (players: 0.75, median; 25-75%: 0.25-2.05) and was never still (players: 20% of frames); rest 1's drift
and tremor were both fresh noise every frame. And K1 stayed down 11.3 s, where players' longest hold in a break is 0.3 s
(median; 90%: 2.1 s); 80% of their breaks have presses, 2.4 a second (median).
So the resting hand now moves the way theirs does: smooth loops round where it settled (an oscillator driven by noise:
ORBIT), as lively as a draw from their breaks (travel 191 px/s median, spread 1.07 in log, LIVELY), shown through a
small dead zone (DEAD_PX) so it sits still between movements. And the fingers fidget (FIDGET): bursts of mostly
alternating taps, of their rate, replacing the model's keys while the hand rests (the model is not shown them)."""
from __future__ import annotations

import math

import numpy as np

GAP_MS = 2500.0          # a gap at least this long (real ms, between one object's end and the next's start) is a rest
SETTLE_MS = 400.0        # rest starts this long after the object before
LEAD_MS = 1200.0         # ... and ends this long before the next one
RAMP_MS = (250.0, 350.0)  # easing into the rest and back out to the model
DRIFT_PX, DRIFT_MS = 15.0, 1500.0   # slow wandering of the resting hand: sd per axis (px), time constant
TREMOR_PX = 1.0
FIELD = (16.0, 496.0, 16.0, 368.0)  # where a resting cursor is kept (osu! px)
VERSION = "rest 2"           # "rest 1": 15 Dec 2026, 04:00 to the evening (rough drift and tremor, the model's keys)
# rest 2: the hand's loops (rad/s of the spring, s of the velocity's memory), how lively a break is (travel px/s:
# median, log spread, range) and the dead zone (px). Simulated at the median (scratch restsim.py): spread 26 px,
# 0.3 turns back a second, still ~12% of frames, 3.3 px per moving frame (players 23-27 px, 0.75, 20%, 2.7)
ORBIT = (6.0, 0.2)
SPEED_PER_UNIT = 1.29        # mean speed of that oscillator per unit of noise
LIVELY = (220.0, 1.07, 25.0, 900.0)
DEAD_PX = 2.0
# fidgeting: share of breaks with any, presses a second (median, log spread), taps a burst (1..n), between taps in a
# burst (ms: median, log spread), how long a tap is held (ms: median, log spread), share of long holds and their median,
# and how often the next tap in a burst is the other finger
FIDGET = {"active": 0.8, "rate": (2.4, 0.7), "burst": 6, "gap": (150.0, 0.3), "hold": (150.0, 0.5),
          "long": (0.15, 700.0), "switch": 0.85}


def rest_weights(bm, mods: int, t) -> np.ndarray:
    """For every step time t (map ms): how much of the played cursor is the resting hand (0..1)."""
    from .fingers import rate_of
    rate = rate_of(mods)
    t = np.asarray(t, float)
    w = np.zeros(len(t), np.float32)
    O = bm.objects
    if not O:
        return w
    gaps = [(t[0] - 1e9, O[0].time)] + [(O[i - 1].end_time, O[i].time) for i in range(1, len(O))]
    for a, b in gaps:
        if (b - a) / rate < GAP_MS:
            continue
        s, e = max(a, t[0]) + SETTLE_MS * rate, b - LEAD_MS * rate
        if e - s < (RAMP_MS[0] + RAMP_MS[1]) * rate:
            continue
        up = np.clip((t - s) / (RAMP_MS[0] * rate), 0, 1)
        down = np.clip((e - t) / (RAMP_MS[1] * rate), 0, 1)
        m = (t >= s) & (t <= e)
        w[m] = np.maximum(w[m], (np.minimum(up, down) ** 2 * (3 - 2 * np.minimum(up, down)))[m])   # smoothstep
    return w


class Rest:
    """Where the played cursor goes while the hand rests: (B, 2) in model units (px / 256 around the centre)."""

    def __init__(self, rates, device, version=VERSION):
        import torch
        self.torch = torch
        self.v2 = version != "rest 1"
        ms = 16.0 / torch.as_tensor(np.asarray(list(rates), np.float32), device=device)       # real ms per step
        self.ms = ms
        n0 = len(ms)
        self.x = torch.zeros(n0, 2, device=device)          # rest 2: the hand's offset (px) ...
        self.v = torch.zeros(n0, 2, device=device)          # ... its velocity (px/s, in units of the noise)
        self.shown = torch.zeros(n0, 2, device=device)      # ... what is shown (px), through the dead zone
        self.sigma = torch.zeros(n0, device=device)         # ... how lively this break is
        self.fid_on = torch.zeros(n0, dtype=torch.bool, device=device)
        self.fid_rate = torch.zeros(n0, device=device)
        self.wait = torch.zeros(n0, device=device)          # ms to the next tap
        self.hold = torch.zeros(n0, device=device)          # ms the key down stays down
        self.finger = torch.zeros(n0, dtype=torch.long, device=device)
        self.left = torch.zeros(n0, device=device)          # taps left in this burst
        self.keys = torch.zeros(n0, 2, device=device)
        self.full = torch.zeros(n0, dtype=torch.bool, device=device)
        self.rho_d = torch.exp(-ms / DRIFT_MS)[:, None]
        self.rho_t = (0.3 ** (ms / (1000.0 / 60.0)))[:, None]
        n = len(ms)
        self.anchor = torch.zeros(n, 2, device=device)
        self.drift = torch.zeros(n, 2, device=device)
        self.tremor = torch.zeros(n, 2, device=device)
        self.was = torch.zeros(n, dtype=torch.bool, device=device)
        self.w = torch.zeros(n, device=device)
        self.handoff = torch.zeros(n, dtype=torch.bool, device=device)   # rows whose rest ends this step
        self.handed = torch.zeros(n, dtype=torch.bool, device=device)    # ... already, in this rest
        lo = torch.tensor([(FIELD[0] - 256) / 256, (FIELD[2] - 192) / 256], device=device)
        hi = torch.tensor([(FIELD[1] - 256) / 256, (FIELD[3] - 192) / 256], device=device)
        self.lo, self.hi = lo, hi

    def step(self, played, w, z, u=None):
        """played (B, 2): the cursor as it would be played; w (B,): rest weight; z (B, 4) standard normals; u (B, 8)
        uniforms for the fingers (rest 2)."""
        torch = self.torch
        if self.v2:
            return self._step2(played, w, z, u)
        on = w > 0
        first = on & ~self.was
        self.was = on
        self.handed = self.handed & ~first & on
        self.handoff = on & ~self.handed & (self.w >= 0.5) & (w < self.w)    # on the way out: the model takes over here
        self.handed = self.handed | self.handoff
        self.w = torch.where(on, w, torch.zeros_like(w))
        w = torch.where(self.handoff, torch.ones_like(w), w)
        self.anchor = torch.where(first[:, None], torch.maximum(torch.minimum(played, self.hi), self.lo), self.anchor)
        self.drift = torch.where(first[:, None], torch.zeros_like(self.drift),
                                 self.rho_d * self.drift + torch.sqrt(1 - self.rho_d ** 2) * (DRIFT_PX / 256) * z[:, :2])
        self.tremor = self.rho_t * self.tremor + torch.sqrt(1 - self.rho_t ** 2) * (TREMOR_PX / 256) * z[:, 2:]
        rest = torch.maximum(torch.minimum(self.anchor + self.drift, self.hi), self.lo) + self.tremor
        return played + w[:, None] * (rest - played)

    def _step2(self, played, w, z, u):
        torch = self.torch
        on = w > 0
        first = on & ~self.was
        self.was = on
        self.handed = self.handed & ~first & on
        self.handoff = on & ~self.handed & (self.w >= 0.5) & (w < self.w)
        self.handed = self.handed | self.handoff
        self.w = torch.where(on, w, torch.zeros_like(w))
        w = torch.where(self.handoff, torch.ones_like(w), w)
        self.anchor = torch.where(first[:, None], torch.maximum(torch.minimum(played, self.hi), self.lo), self.anchor)
        # how lively this break is: a draw from players' breaks
        lively = (LIVELY[0] * torch.exp(LIVELY[1] * z[:, 0])).clamp(LIVELY[2], LIVELY[3]) / SPEED_PER_UNIT
        self.sigma = torch.where(first, lively, self.sigma)
        zero = torch.zeros_like(self.x)
        self.x = torch.where(first[:, None], zero, self.x)
        self.v = torch.where(first[:, None], zero, self.v)
        self.shown = torch.where(first[:, None], zero, self.shown)
        dt = (self.ms / 1000.0)[:, None]
        om, tau = ORBIT
        self.v = self.v + (-self.v / tau - om * om * self.x) * dt + torch.sqrt(2 * dt / tau) * z[:, 2:]
        self.x = self.x + self.v * dt
        goal = self.x * self.sigma[:, None]
        far = (goal - self.shown).norm(dim=1, keepdim=True) > DEAD_PX
        self.shown = torch.where(far, goal, self.shown)
        rest = torch.maximum(torch.minimum(self.anchor + self.shown / 256, self.hi), self.lo)
        self.full = on & (w >= 0.999) & ~self.handed           # resting fully: the fingers are the fidget's
        if u is not None:
            self._fidget(first, self.full, u)
        return played + w[:, None] * (rest - played)

    def _fidget(self, first, full, u):
        """The fingers while the hand rests: self.keys (B, 2), meant only where `full`."""
        torch, F = self.torch, FIDGET
        ln = lambda med, sd, q: med * torch.exp(sd * math.sqrt(2.0) * torch.erfinv((2 * q - 1).clamp(-0.999, 0.999)))  # noqa: E731
        self.fid_on = torch.where(first, u[:, 0] < F["active"], self.fid_on)
        self.fid_rate = torch.where(first, ln(F["rate"][0], F["rate"][1], u[:, 1]), self.fid_rate)
        mean_burst = (F["burst"] + 1) / 2.0
        # pauses between bursts make up what the bursts' own taps leave of the rate
        cycle = (mean_burst / self.fid_rate.clamp_min(0.1) - mean_burst * (F["hold"][0] + F["gap"][0]) / 1000.0).clamp_min(0.15)
        pause = lambda q: -torch.log(q.clamp_min(1e-6)) * cycle * 1000.0  # noqa: E731
        self.wait = torch.where(first, pause(u[:, 2]) * 0.5, self.wait)
        self.left = torch.where(first, torch.zeros_like(self.left), self.left)
        self.keys = torch.where(first[:, None], torch.zeros_like(self.keys), self.keys)
        ms = self.ms
        down = self.keys.sum(1) > 0
        self.hold = self.hold - ms
        up = down & (self.hold <= 0)
        self.keys = torch.where(up[:, None], torch.zeros_like(self.keys), self.keys)
        self.wait = self.wait - torch.where(down & ~up, torch.zeros_like(ms), ms)
        go = full & self.fid_on & (self.keys.sum(1) == 0) & (self.wait <= 0)
        new_burst = go & (self.left <= 0)
        self.left = torch.where(new_burst, torch.ceil(u[:, 3] * F["burst"]).clamp_min(1.0), self.left)
        other = (u[:, 4] < F["switch"]) & ~new_burst | new_burst & (u[:, 4] < 0.5)
        self.finger = torch.where(go & other, 1 - self.finger, self.finger)
        long = u[:, 5] < F["long"][0]
        hold = torch.where(long, ln(F["long"][1], 0.5, u[:, 6]), ln(F["hold"][0], F["hold"][1], u[:, 6])).clamp(40.0, 2500.0)
        self.hold = torch.where(go, hold, self.hold)
        self.keys = torch.where(go[:, None], torch.nn.functional.one_hot(self.finger, 2).float(), self.keys)
        self.left = torch.where(go, self.left - 1, self.left)
        nxt = torch.where(self.left > 0, ln(F["gap"][0], F["gap"][1], u[:, 7]), pause(u[:, 7]))
        self.wait = torch.where(go, nxt, self.wait)
        # nothing held once the hand stops resting
        self.keys = torch.where(full[:, None], self.keys, torch.zeros_like(self.keys))
