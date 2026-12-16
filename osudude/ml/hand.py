"""A hand: what happens to a movement between deciding on it and the cursor getting there.

The user (14 Dec 2026): top players look smooth and controlled, until a map asks for something genuinely hard; then
control slips a little, and after the last circle of a fast jump run the cursor takes a moment to settle, a little
shaky. The models showed none of it. On 95 held-out jump maps (scripts/pressure.py), players' aim on jumps spreads
0.23 radii on easy ones and 0.31 on the fastest, r069's 0.21 and 0.22; players' cursors shake 1.4-3.0 px, r069's
0.6-2.0, r048's (learned from people only) 0.9-2.1. Reinforcement learning makes aim exact wherever it pays, and
nothing it can choose is noise it has to live with.

So the hand adds the noise people cannot choose away, in two parts:
  tremor   small and fast, the same at any speed (TREMOR_PX, quickly forgotten: TREMOR_RHO per 1/60 s)
  slip     slow drift that grows with how fast the cursor has been going (`slip` px per px/ms of recent speed, slowly
           forgotten: `slip_rho`), which is why fast jumps land less exactly and need correcting once there. Players'
           spread stops growing at about 3 px/ms (0.31 radii from 3,000 to 7,000 px/s), so the speed it follows does too
           (`speed_cap`): uncapped, r069 passed PADORU HDHRDT 3 times in 10 instead of 10, Monsters DT at 94.7% for 99.2%
It moves the cursor, and the model sees where the cursor went and corrects like it learned from people: that is the
settling after a fast run. Not inside spinners (spinners.py looks after those). The model's own choice, which it learns
from, is left as it was. One stream of numbers of its own per play, so a play is still reproduced by its seed.
Hand 2 (15 Dec 2026). The user, watching r079 live: 300 BPM DT streams "flowed almost perfectly the whole way through",
where one hand tapping that fast while the other aims, plus the nerves of a hard run, make a person's aim "a little
jumpier", and not neatly with BPM; jump runs show "a lot of the smooth version and very little of that range". On 99
held-out maps (scripts/look.py) r079's streams stray from the notes as players' do, but its speed through them hardly
varies: sd/mean of the frame steps 0.24 at 280-320 BPM, players 0.32, and in the worst 10% of streams 0.32 against 0.54.
People lurch along the notes, a little behind and catching up, more when pushed; r079 glides. Moving them off the line
(random surges) made them stray twice as far as players; moving them along their own path did not.
So hand 2 adds:
  effort   taps a second (smoothed) past a comfortable rate (`tap0`, `tapw`), times nerves: a slow random state per play
           and per stretch (`nerves_sd`, `nerves_ms`, `play_sd`), so the same pattern is sometimes calm, sometimes not
  warp     the cursor runs ahead of or behind its own path, within `warp_ms` x effort (real ms) from end to end, varying
           smoothly but quickly (`warp_tau`): the lurch, along the path, never off it, and no later on average (r079
           already trails the notes: -0.28 of a note at 280-320 BPM, players -0.09). The load is smoothed (`load_ms`):
           unsmoothed, every press jolted the cursor
With r079, which had practised with hand 1 only, on 16 DT maps: 300s 98.85% -> 98.75%, misses 0.26% -> 0.40% (with the
nerves at first twice as strong on the slip: 97.9% and 0.86%, so they were tamed). Calibrated offline on r079's own paths (99 maps): speed variation in streams 0.33/0.25/0.31/0.27 below 200, 200-240,
240-280 and 280-320 BPM (players 0.38/0.28/0.35/0.32, r079 0.33/0.22/0.26/0.24), straying and shake as before. Its
worst 10% at 280-320 stay calmer than people's (0.36 against 0.54).
  slip     hand 1's slip, scaled by the nerves too (`slip_nerves`): the same jump run sometimes lands clean and sometimes
           has to be caught
"""
from __future__ import annotations



import torch

FRAME_MS = 1000.0 / 60.0
HAND = {"tremor_px": 1.0, "tremor_rho": 0.3, "slip": 4.0, "slip_rho": 0.9, "speed_ms": 60.0, "speed_cap": 3.0}
EFFORT = {"warp_ms": 35.0, "warp_tau": 40.0, "load_ms": 150.0, "tap0": 9.0, "tapw": 8.0, "load_max": 1.5, "tap_ms": 400.0,
          "nerves_sd": 0.3, "nerves_ms": 3000.0, "play_sd": 0.2, "slip_nerves": 0.5}
HAND2 = {**HAND, **EFFORT}
VERSION = "hand 2"            # what plays are recorded with (hand 1 until 15 Dec 2026)
VERSIONS = {"hand 1": HAND, "hand 2": HAND2}


class Hand:
    def __init__(self, rates, device, params: dict | None = None):
        self.p = {**HAND, **(params or {})}
        n = len(list(rates))
        self.ms, self.rho_t, self.rho_s, self.w = (torch.zeros(n, device=device) for _ in range(4))
        self.tremor = torch.zeros(n, 2, device=device)
        self.slip = torch.zeros(n, 2, device=device)
        self.speed = torch.zeros(n, device=device)             # px per real ms, recent
        self.effort = "warp_ms" in self.p
        if self.effort:
            self.taps, self.nerves, self.base, self.ou, self.ou2, self.load = (torch.zeros(n, device=device) for _ in range(6))
            self.vel = torch.zeros(n, 2, device=device)        # px per real ms, recent, of the cursor the model meant
            self.warp = torch.zeros(n, 2, device=device)
            self.delay = torch.zeros(n, device=device)         # real ms behind, now
        self.reset(torch.arange(n, device=device), rates)

    def reset(self, rows, rates):
        """Rows start a new play at these speeds (DT = 1.5)."""
        p, ms = self.p, 16.0 / torch.as_tensor(list(rates), dtype=torch.float32, device=self.ms.device)
        self.ms[rows] = ms                                     # real ms per model step
        self.rho_t[rows] = p["tremor_rho"] ** (ms / FRAME_MS)
        self.rho_s[rows] = p["slip_rho"] ** (ms / FRAME_MS)
        self.w[rows] = (ms / p["speed_ms"]).clamp(max=1.0)
        self.tremor[rows] = 0
        self.slip[rows] = 0
        self.speed[rows] = 0
        if self.effort:
            for a in (self.taps, self.nerves, self.ou, self.ou2, self.delay, self.load):
                a[rows] = 0
            self.vel[rows] = 0
            self.warp[rows] = 0
            self.base[rows] = torch.nan                        # drawn at the first step, from that step's numbers

    def step(self, move_px, z, on, press=None):
        """move_px (B, 2): the model's step in px; z (B, 4), or (B, 7) for hand 2, standard normals; on (B,) bool, False
        in spinners; press (B,): keys newly pressed this step (hand 2). Returns (B, 2): how much further (px) the hand
        takes the cursor than the model meant this step."""
        p = self.p
        v = (move_px.norm(dim=1) / self.ms).clamp(max=p["speed_cap"])
        self.speed = self.speed + (v - self.speed) * self.w
        old = self.tremor + self.slip
        rt, rs = self.rho_t[:, None], self.rho_s[:, None]
        tremor = rt * self.tremor + torch.sqrt(1 - rt * rt) * p["tremor_px"] * z[:, :2]
        amp = p["slip"] * self.speed
        if self.effort:
            old = old + self.warp
            ms = self.ms
            self.base = torch.where(torch.isnan(self.base), p["play_sd"] * z[:, 6], self.base)
            rn = torch.exp(-ms / p["nerves_ms"])
            self.nerves = rn * self.nerves + torch.sqrt(1 - rn * rn) * p["nerves_sd"] * z[:, 4]
            mood = torch.exp(self.base + self.nerves)
            amp = amp * mood ** p["slip_nerves"]
            if press is not None:
                at = 1 - torch.exp(-ms / p["tap_ms"])
                self.taps = self.taps + (press * 1000.0 / ms - self.taps) * at
            load = ((self.taps - p["tap0"]) / p["tapw"]).clamp(0.0, p["load_max"])
            self.load = self.load + (load - self.load) * (1 - torch.exp(-ms / p["load_ms"]))
            ro = torch.exp(-ms / p["warp_tau"])
            self.ou = ro * self.ou + torch.sqrt(1 - ro * ro) * z[:, 5]
            self.ou2 = ro * self.ou2 + (1 - ro) * 1.7 * self.ou
            self.delay = p["warp_ms"] * self.load * mood * torch.tanh(self.ou2) / 2
            wv = (ms / 30.0).clamp(max=1.0)[:, None]
            self.vel = self.vel + (move_px / ms[:, None] - self.vel) * wv
            warp = -self.delay[:, None] * self.vel
        slip = rs * self.slip + torch.sqrt(1 - rs * rs) * amp[:, None] * z[:, 2:4]
        on = on[:, None]
        self.tremor = torch.where(on, tremor, self.tremor)
        self.slip = torch.where(on, slip, self.slip)
        new = self.tremor + self.slip
        if self.effort:
            self.warp = torch.where(on, warp, torch.zeros_like(warp))
            new = new + self.warp
        return torch.where(on, new - old, torch.zeros_like(old))


def params_of(hand) -> dict | None:
    """generate's `hand` option: True = the default hand, a version name, a dict = another one, False/None = none."""
    if hand is True:
        return dict(VERSIONS[VERSION])
    if isinstance(hand, str):
        return dict(VERSIONS[hand])
    return dict(hand) if isinstance(hand, dict) else None
