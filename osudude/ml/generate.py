"""Autoregressive gameplay generation for a beatmap the model may never have seen.

The model sees only the beatmap (+ mods + player id) and its own previous outputs. No recorded
cursor data is ever used during generation."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..formats.osr import Replay
from ..formats.osr_write import write_osr
from ..formats.osu import Beatmap
from .features import SLOT_F, STEP_MS, context_features, denorm_xy, time_grid
from .fingers import FREE, Fingers, draw_speeds, rate_of, tap_paces
from .models import DELTA_SCALE, mdn_sample
from .players import ME
from .play import Generated, to_replay  # noqa: F401  (torch-free; re-exported)
from .hand import VERSION as HAND_VERSION, Hand, params_of
from .rest import VERSION as REST_VERSION, Rest, rest_weights
from .settle import VERSION as SETTLE_VERSION, Settler
from .timing import VERSION as TIMING_VERSION, Timing
from .spinners import EXIT_MS, KEY_MS as SPIN_KEY_MS, LIFT, LIMIT, Limiter, spin_left, spin_limits, spin_radii, spin_shapes, style_of


def _decode_keys(cls: torch.Tensor, n_classes: int):
    """class -> (half A bits, half B bits) as (B,2) float tensors of [left, right]."""
    if n_classes == 4:            # legacy models: one state for the whole step
        a = b = cls
    else:
        a, b = cls & 3, cls >> 2
    to_lr = lambda c: torch.stack([(c & 1), (c >> 1) & 1], -1).float()  # noqa: E731
    return to_lr(a), to_lr(b)


@torch.no_grad()
def generate(model, bm: Beatmap, mods: int = 0, player: int = ME, temperature: float = 1.0,
             key_temperature: float = 1.0, seed: int = 0, device="cuda", noise_corr: float = 0.0) -> Generated:
    return generate_batch(model, [(bm, mods, player)], temperature, key_temperature, seed, device,
                          noise_corr=noise_corr)[0]


_M32 = 0xFFFFFFFF


def row_uniforms(row_seed: torch.Tensor, step: int, n: int) -> torch.Tensor:
    """(B, n) uniforms in (0, 1) that depend only on (row seed, step, k): a counter-based hash, so a
    play is reproduced by its seed alone, whatever else shares its batch and however rows are
    sorted. All products stay below 2**63 (32-bit values times 31-bit constants)."""
    k = torch.arange(n, device=row_seed.device, dtype=torch.int64)
    x = (row_seed[:, None] * 0x2545F491 + (step * 0x3C6EF35F) + k[None, :] * 0x1B873593) & _M32
    for c in (0x7FEB352D, 0x2C1B3C6D, 0x297A2D39):
        x = x ^ (x >> 16)
        x = (x * c) & _M32
    x = x ^ (x >> 15)
    return (x.double() + 0.5) / 4294967296.0


def _key_change_mask(device) -> torch.Tensor:
    """(4, 16): 1 where joint key class c (A half + 4 * B half, each left + 2 * right) changes a key
    relative to the previous state p (left + 2 * right) -- the steps dataset._key_weight upweights."""
    m = torch.zeros(4, 16)
    for pv in range(4):
        for c in range(16):
            a, b = c & 3, c >> 2
            m[pv, c] = float(a != pv or b != a)
    return m.to(device)


def _box_muller(u: torch.Tensor) -> torch.Tensor:
    """(B, 2) standard normals from (B, 2) uniforms in (0, 1)."""
    r = torch.sqrt(-2.0 * torch.log(u[:, 0]))
    a = 2.0 * math.pi * u[:, 1]
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1).float()


def _inverse_cdf(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Category index per row drawn with the given uniforms (same distribution as multinomial)."""
    cdf = probs.cumsum(-1)
    return (cdf < (u * cdf[:, -1])[:, None]).sum(-1).clamp(max=probs.shape[-1] - 1)


_START_BANKS: dict = {}




def play_seed(seed: int, index: int) -> int:
    """The per-play seed generate_batch uses for job `index` of a call with `seed` (32 bits)."""
    return (int(seed) * 1000003 + int(index) * 7919 + 12345) & _M32


SPIN_TRIES = 16
# Where nothing is at stake (in a gap, the next note more than 350 ms away, real time) the play temperature rises to the
# training one (0.8); near notes it is the play temperature (0.45). r079 on 99 held-out maps, against players: moves off
# sliders with 400-700 ms to go headed 21 degrees off the straight line (16 without, players 34) and carried the slider's
# motion 0.10 (0.03, players 0.40); after streams it paused at a note 13% of the time (3%, players 16%); landings and
# jumps the same (15 Dec 2026)
SLACK = (0.8, 150.0, 350.0)


def slack_weights(bm, mods: int, t, near_ms: float, far_ms: float) -> np.ndarray:
    """For every step time t (map ms): 0 near a note and inside objects, rising to 1 in a gap once the next note is more
    than far_ms (real) away and the last ended 60+ ms ago (smoothstep)."""
    rate = rate_of(mods)
    t = np.asarray(t, float)
    O = [o for o in bm.objects]
    if not O:
        return np.zeros(len(t), np.float32)
    starts = np.array([o.time for o in O], float)
    ends = np.maximum.accumulate(np.array([o.end_time for o in O], float))
    j = np.searchsorted(starts, t, side="right")                  # next object: O[j]
    nxt = np.where(j < len(O), starts[np.minimum(j, len(O) - 1)], np.inf)
    prev_end = np.where(j > 0, ends[np.maximum(j - 1, 0)], -np.inf)
    sm = lambda u: np.clip(u, 0, 1) ** 2 * (3 - 2 * np.clip(u, 0, 1))  # noqa: E731
    w = sm(((nxt - t) / rate - near_ms) / max(far_ms - near_ms, 1.0)) * sm(((t - prev_end) / rate) / 60.0)
    return np.where(t < prev_end, 0.0, w).astype(np.float32)
FINGER_RULE = "bursts"       # which fingers.py rule a recorded play used
# At the very centre of a spinner every direction is as good as any other, and the model's most likely step is
# a small one: r069, calm enough (temperature 0.45), sat there for up to half the spinner in 6 of 150 (none at
# 0.6). Training explores at 0.8 and gets loose again, so a cursor that hardly moves there samples like that too.
# (Spinning at 300+ RPM moves 5 px a step or more, even on the small circles the model likes)
CENTRE_PX, CENTRE_STEP_PX, CENTRE_TEMPERATURE = 12.0, 3.0, 0.8


def stuck(cur: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """Near a spinner's centre and hardly moving."""
    return (cur.norm(dim=1) < CENTRE_PX / 256) & ((cur - prev).norm(dim=1) < CENTRE_STEP_PX / 256)


def clockwise(cur: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """> 0 where moving by delta (model units) from cur turns clockwise on screen around the
    spinner's centre, which is the origin of model space. y points down; HR flips the map, not the
    cursor, so this holds for every mod."""
    return cur[:, 0] * delta[:, 1] - cur[:, 1] * delta[:, 0]


def wrong_turn(cur: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Steps a spinner may not contain: clockwise ones, and ones that cut past the centre (more than
    ~115 degrees in one step). On a path through the centre, "which way round" hangs on a fraction of a
    pixel, and a replay read half a turn backwards there. Within ~5 px of the centre any way out is fine."""
    new = cur + delta / DELTA_SCALE
    cos = (cur * new).sum(1) / (cur.norm(dim=1) * new.norm(dim=1)).clamp_min(1e-9)
    return (clockwise(cur, delta) > 0) | ((cos < -0.42) & (cur.norm(dim=1) > 0.02))


def _timelines(jobs):
    """(map pool, number of plays) for BatchJudge, one timeline per distinct map and mods."""
    from .rlenv import MapPool, map_timeline
    maps, of, rows = [], {}, []
    for job in jobs:
        key = (job[0].md5, int(job[1]))
        if key not in of:
            of[key] = len(maps)
            maps.append(map_timeline(job[0], int(job[1]), features=False, strict=False))
        rows.append(of[key])
    pool = MapPool(maps, list(of))
    pool.rows = np.asarray(rows, np.int64)
    return pool, len(jobs)


class PolicyBatch:
    """Autoregressive state and sampling shared by batch generation and live play.

    spin_guard: inside a spinner the cursor only turns counterclockwise on screen (the user's rule).
    It is the model's own movement: a sample that would turn clockwise is drawn again from the same
    distribution (up to SPIN_TRIES times), as is one that cuts past the centre; if none will do, the
    cursor only moves towards or away from the centre for that step. The model is also trained to spin this way, without the
    guard (rlenv.py), so the guard rarely acts."""

    def __init__(self, model, jobs, seeds, states, device, temperature=1.0,
                 key_temperature=1.0, noise_corr=0.0, key_change_weight=None, spin_guard=True, finger_rule=True,
                 leave_centre=True, spin_limit=LIMIT, hand=HAND_VERSION, mix_temperature=None, rest=REST_VERSION,
                 slack=SLACK):
        self.spin_guard, self.leave_centre = spin_guard, leave_centre
        grids = [time_grid(job[0]) for job in jobs] if all(job[0] is not None for job in jobs) else None
        self.rest = None
        if rest and all(job[0] is not None for job in jobs):     # the hand rests in breaks (rest.py)
            ts = grids
            rw = np.zeros((max(map(len, ts)), len(jobs)), np.float32)
            for b, (job, t) in enumerate(zip(jobs, ts)):
                rw[:len(t), b] = rest_weights(job[0], int(job[1]), t)
            self.rest_w = torch.from_numpy(rw).to(device, torch.float16)      # half: a table per row and step
            self.rest = Rest([rate_of(int(job[1])) for job in jobs], device, rest)
        self.mix_temperature = mix_temperature
        hp = params_of(hand)                             # people's motor noise (hand.py)
        self.hand = Hand([rate_of(int(job[1])) for job in jobs], device, hp) if hp else None
        self.fingers = None
        if finger_rule:                                  # no superhuman single tapping (fingers.py)
            ts = grids
            paces = np.full((max(map(len, ts)), len(jobs)), FREE, np.float32)
            for b, (job, t) in enumerate(zip(jobs, ts)):
                paces[:len(t), b] = tap_paces(job[0], int(job[1]), t)
            self.paces = torch.from_numpy(paces).to(device)
            self.fingers = Fingers([rate_of(int(job[1])) for job in jobs], device,
                                   [draw_speeds(np.random.default_rng([abs(int(sd)), 1]), 1)[0] for sd in seeds])
        self.limiter = spin_limit
        if spin_limit:                                   # no racing to the game's cap (spinners.py)
            ts = grids
            pace = np.zeros((max(map(len, ts)), len(jobs)), np.float32)
            for b, (job, t, sd) in enumerate(zip(jobs, ts, seeds)):
                pace[:len(t), b] = spin_limits(job[0], int(job[1]), t, sd, spin_limit)
            self.pace = torch.from_numpy(pace).to(device, torch.float16)
            left = np.zeros_like(pace)
            for b, (job, t) in enumerate(zip(jobs, ts)):
                left[:len(t), b] = spin_left(job[0], int(job[1]), t)
            self.left = torch.from_numpy(left).to(device, torch.float16)
            self.circles = None
            if isinstance(spin_limit, str):              # "pace and circles" (style 1) or LIMIT
                circles = np.zeros_like(pace)
                for b, (job, t, sd) in enumerate(zip(jobs, ts, seeds)):
                    circles[:len(t), b] = spin_radii(job[0], t, sd, spin_limit) / 256
                self.circles = torch.from_numpy(circles).to(device, torch.float16)
            self.shapes = None
            if style_of(spin_limit) >= 2:
                k = 8 if style_of(spin_limit) == 3 else 3
                shapes = np.zeros(pace.shape + (k,), np.float32)
                scale = np.array([256, 256] + [1] * (k - 2), np.float32)
                for b, (job, t, sd) in enumerate(zip(jobs, ts, seeds)):
                    shapes[:len(t), b] = spin_shapes(job[0], t, sd, spin_limit) / scale
                self.shapes = torch.from_numpy(shapes).to(device, torch.float16)
        from .models import skill_cond

        self.model = model.eval()
        self.temperature = temperature
        self.slack = None
        if slack and grids is not None and slack[0] > temperature:   # (temperature, near ms, far ms): looser where nothing is at stake
            ts = grids
            sw = np.zeros((max(map(len, ts)), len(jobs)), np.float32)
            for b, (job, t) in enumerate(zip(jobs, ts)):
                sw[:len(t), b] = slack_weights(job[0], int(job[1]), t, slack[1], slack[2])
            self.slack = (float(slack[0]), torch.from_numpy(sw).to(device, torch.float16))
        self.key_temperature = max(key_temperature, 1e-3)
        self.noise_corr = float(noise_corr)
        self.noise_scale = (1 - self.noise_corr ** 2) ** .5
        self.mask = (_key_change_mask(device) * math.log(key_change_weight)
                     if key_change_weight not in (None, 1.0) else None)
        self.cur = torch.zeros(len(jobs), 2, device=device)
        self.prev = self.cur.clone()
        self.keys_prev = self.cur.clone()
        self.last_key = torch.zeros(len(jobs), dtype=torch.long, device=device)
        for b, st in enumerate(states):
            if st is not None:
                self.prev[b] = torch.tensor(st[0:2], device=device)
                self.cur[b] = torch.tensor(st[2:4], device=device)
                self.keys_prev[b] = torch.tensor(st[4:6], device=device)
        if self.limiter:
            self.limiter = Limiter(self.cur, self.prev, [rate_of(int(job[1])) for job in jobs], STEP_MS,
                                   lift=LIFT if style_of(spin_limit) >= 2 else 1.0,
                                   exit_ms=EXIT_MS if style_of(spin_limit) >= 2 else None)
        self.players = torch.tensor([job[2] for job in jobs], device=device)
        self.cond = torch.tensor([skill_cond(*(job[3] if len(job) > 3 and job[3] else (None, None)))
                                  for job in jobs], device=device, dtype=torch.float32)
        self.seeds = torch.tensor(seeds, device=device, dtype=torch.int64)
        self.eps = _box_muller(row_uniforms(self.seeds, -1, 2))
        self.state = None
        self.i = 0
        # models that learned to use what they see of their own play get it from the training judge,
        # exactly as in training (rl.Learner.rollout)
        self.judge = None
        sees = getattr(getattr(model, "enc", None), "seen", None)
        if sees is not None and bool(sees.weight.any()):
            from .rlenv import BatchJudge
            self.judge = BatchJudge(*_timelines(jobs))
            self.judge.reset(np.arange(len(jobs)), self.judge.pool.rows, np.zeros(len(jobs), np.int64))

    def _seen(self):
        if self.judge is None:
            return None
        if self.judge._i >= self.judge._L:
            self.judge.end()
            self.judge.begin(256)
        return torch.from_numpy(self.judge.seen()).to(self.cur.device)[:, None]

    def step(self, context):
        if self.limiter:
            pace = self.pace[min(self.i, len(self.pace) - 1)].float()
            size = None if self.circles is None else self.circles[min(self.i, len(self.circles) - 1)].float()
            self.cur, self.prev = self.limiter.hand_back(self.cur, self.prev, pace)
        seen = self._seen()
        more = {} if seen is None else {"seen": seen}
        ((lp, mu, ls, rho), h), self.state = self.model(
            context.float(), self.cur[:, None], (self.cur - self.prev)[:, None],
            self.keys_prev[:, None], self.players, self.state, cond=self.cond, **more)
        u = row_uniforms(self.seeds, self.i, 4)
        self.eps = (self.noise_corr * self.eps + self.noise_scale * _box_muller(u[:, :2]))
        temp = self.temperature
        if self.slack is not None:
            w = self.slack[1][min(self.i, len(self.slack[1]) - 1)].float()
            temp = self.temperature + (self.slack[0] - self.temperature) * w
        delta = mdn_sample(lp[:, 0], mu[:, 0], ls[:, 0], rho[:, 0], temp,
                           noise=self.eps, u_comp=u[:, 2].float(), mix_temperature=self.mix_temperature)
        c = context[:, 0]
        spinning = (c[:, SLOT_F + 5] > 0) & (c[:, SLOT_F] <= 0) & (c[:, SLOT_F + 6] >= 0)
        if self.leave_centre and self.temperature < CENTRE_TEMPERATURE:
            loose = mdn_sample(lp[:, 0], mu[:, 0], ls[:, 0], rho[:, 0], CENTRE_TEMPERATURE, noise=self.eps, u_comp=u[:, 2].float())
            delta = torch.where((spinning & stuck(self.cur, self.prev))[:, None], loose, delta)
        if self.spin_guard:
            bad = torch.nonzero(spinning & wrong_turn(self.cur, delta))[:, 0]
            if len(bad):
                delta = delta.clone()
                delta[bad] = self._counterclockwise(bad, lp[bad, 0], mu[bad, 0], ls[bad, 0], rho[bad, 0])
        logits = self.model.keys(h, delta[:, None])[:, 0].float()
        if self.mask is not None and logits.shape[-1] == 16:
            logits = logits - self.mask[(self.keys_prev[:, 0] + 2 * self.keys_prev[:, 1]).long()]
        cls = _inverse_cdf(torch.softmax(logits / self.key_temperature, -1), u[:, 3].float())
        if self.fingers is not None and logits.shape[-1] == 16:
            cls = self.fingers.step(cls, (self.keys_prev[:, 0] + 2 * self.keys_prev[:, 1]).long(),
                                    self.paces[min(self.i, len(self.paces) - 1)])
        ka, kb = _decode_keys(cls, logits.shape[-1])
        press = ((ka > self.keys_prev).sum(1) + (kb > ka).sum(1)).float()       # keys newly down this step
        self.keys_prev = kb
        self.last_key = torch.where(kb[:, 1] > kb[:, 0], 1, torch.where(kb[:, 0] > 0, 0, self.last_key))
        if self.limiter and self.limiter.lift > 1.0:      # a spinner is held down (spinners.FLOOR), by the finger used
            hold = (pace > 0) & (self.limiter.t_on >= SPIN_KEY_MS)     # last; played only, the model is not shown it
            if bool(hold.any()):
                k = torch.nn.functional.one_hot(self.last_key, 2).to(ka.dtype)
                ka = torch.where((hold & (ka.sum(1) == 0))[:, None], k, ka)
                kb = torch.where((hold & (kb.sum(1) == 0))[:, None], k, kb)
        self.prev = self.cur
        move = delta / DELTA_SCALE
        if self.hand is not None:
            z = _box_muller(row_uniforms(self.seeds ^ 0x6A09E667, self.i, 4).view(-1, 2, 2).flatten(0, 1)).view(-1, 4)
            if self.hand.effort:
                z = torch.cat([z, _box_muller(row_uniforms(self.seeds ^ 0x1F83D9AB, self.i, 4).view(-1, 2, 2).flatten(0, 1)).view(-1, 4)], 1)
            move = move + self.hand.step(move * 256, z, ~spinning, press) / 256
        self.cur = (self.cur + move).clamp(-1.6, 1.6)
        if self.limiter:
            shape = zs = None
            if self.shapes is not None:
                shape = self.shapes[min(self.i, len(self.shapes) - 1)].float()
                if self.shapes.shape[-1] >= 6:       # style 3: breathing, unevenness, quick wobble (and one spare)
                    zs = _box_muller(row_uniforms(self.seeds ^ 0x3C6EF372, self.i, 4).view(-1, 2, 2).flatten(0, 1)).view(-1, 4)
                else:
                    zs = _box_muller(row_uniforms(self.seeds ^ 0x3C6EF372, self.i, 2))[:, 0]
            played = self.limiter.step(self.prev, self.cur, pace, size, shape, zs, self.left[min(self.i, len(self.left) - 1)].float())
        else:
            played = self.cur
        if self.rest is not None:
            w = self.rest_w[min(self.i, len(self.rest_w) - 1)].float()
            if bool((w > 0).any()) or bool(self.rest.was.any()):
                z = _box_muller(row_uniforms(self.seeds ^ 0x510E527F, self.i, 4).view(-1, 2, 2).flatten(0, 1)).view(-1, 4)
                uf = row_uniforms(self.seeds ^ 0x1B873593, self.i, 8).float() if self.rest.v2 else None
                played = self.rest.step(played, w, z, uf)
                if self.rest.v2:                         # resting fully, the fingers fidget (rest.py); the model is not shown it
                    f = self.rest.full[:, None]
                    ka = torch.where(f, self.rest.keys.to(ka.dtype), ka)
                    kb = torch.where(f, self.rest.keys.to(kb.dtype), kb)
                h = self.rest.handoff[:, None]
                if bool(h.any()):                        # the model goes on from where the hand rested, still
                    self.cur = torch.where(h, played, self.cur)
                    self.prev = torch.where(h, played, self.prev)
        self.i += 1
        if self.judge is not None:
            a = torch.cat([played, ka, kb], 1).cpu().numpy().astype(np.float64)
            self.judge.step(a[:, 0] * 256 + 256, a[:, 1] * 256 + 192, (a[:, 2] + 2 * a[:, 3]).astype(np.int64),
                            (a[:, 4] + 2 * a[:, 5]).astype(np.int64))
        return played, ka, kb


    def _counterclockwise(self, rows, lp, mu, ls, rho):
        n, K = len(rows), SPIN_TRIES
        u = row_uniforms(self.seeds[rows], self.i, 4 + 3 * K)[:, 4:].reshape(n * K, 3)
        rep = lambda a: a.repeat_interleave(K, 0)  # noqa: E731
        cur = self.cur[rows]
        draw = lambda T, M=None: mdn_sample(rep(lp), rep(mu), rep(ls), rep(rho), T, noise=_box_muller(u[:, :2]),  # noqa: E731
                                            u_comp=u[:, 2].float(), mix_temperature=M).view(n, K, 2)
        d = draw(self.temperature, self.mix_temperature)
        if self.leave_centre and self.temperature < CENTRE_TEMPERATURE:
            d = torch.where(stuck(cur, self.prev[rows])[:, None, None], draw(CENTRE_TEMPERATURE), d)
        wrong = torch.stack([wrong_turn(cur, d[:, k]) for k in range(K)], 1)
        pick = (~wrong).float().argmax(1)                      # the first try that turns the right way
        out = d[torch.arange(n, device=d.device), pick]
        r = cur.norm(dim=1, keepdim=True)
        radial = cur / r.clamp_min(1e-6)
        along = torch.maximum((out * radial).sum(1, keepdim=True), -0.5 * r * DELTA_SCALE)     # never past the centre
        return torch.where(wrong.all(1)[:, None], along * radial, out)


@torch.inference_mode()
def generate_batch(model, jobs: list[tuple], temperature: float = 1.0,
                   key_temperature: float = 1.0, seed: int = 0, device="cuda", chunk: int = 48,
                   noise_corr: float = 0.0, progress=None, seeds: list[int] | None = None,
                   start_bank: np.ndarray | None = None, start_states: list | None = None,
                   key_change_weight: float | None = None, spin_guard: bool = True,
                   finger_rule: bool = True, leave_centre: bool = True, spin_limit: str | bool = LIMIT,
                   hand=HAND_VERSION, mix_temperature=None, rest=REST_VERSION, slack=SLACK,
                   settle=SETTLE_VERSION, timing=TIMING_VERSION) -> list[Generated]:
    """Generate many plays in lock-step on the GPU, one row per job (beatmap, mods, player[, skill]),
    where skill = (target accuracy, target miss rate) for the skill dial or None (dial off).

    Each row only ever sees its own beatmap; shorter maps are padded and their extra steps dropped.
    Per-step cost barely grows with batch size, so evaluation is ~batch-size times faster.
    Randomness is per play: job i uses play_seed(seed, i), or seeds[i] when given, and its random
    numbers depend only on that seed and the step (row_uniforms), so any single play can be
    regenerated from its recorded seed, checkpoint, temperature, map and mods.
    start_bank: real starting states (start_bank()); each play starts from the one its seed picks.
    start_states: explicit (cursor x0, y0, x1, y1, key left, key right) per job (regenerate).
    Without either, plays start at the screen centre, still, keys up (the old convention).
    key_change_weight: the factor presses/releases were weighted by in the key loss (the model's
    attribute of that name when None). Weighting an outcome w-fold in cross-entropy multiplies its
    learned odds by w; sampling divides them back (log-odds - log w), or presses come early: r046,
    trained with w = 4 and sampled uncorrected, pressed ~20 ms early everywhere (-5.6 points).
    noise_corr: AR(1) correlation of the Gaussian sampling noise between steps. 0 = independent per
    step (shaky); higher values make the random part of the movement vary smoothly, like a hand,
    while each step's marginal distribution stays the model's."""
    kcw = float(getattr(model, "key_change_weight", 1.0) if key_change_weight is None else key_change_weight)
    order = sorted(range(len(jobs)), key=lambda i: len(time_grid(jobs[i][0])))
    jobs_sorted = [jobs[i] for i in order]
    pseeds = list(seeds) if seeds is not None else [play_seed(seed, i) for i in range(len(jobs))]
    pseeds_sorted = [pseeds[i] for i in order]
    if start_states is not None:
        states = [list(map(float, st)) if st is not None else None for st in start_states]
    elif start_bank is not None and len(start_bank):
        states = [list(map(float, start_bank[int(sd) % len(start_bank)])) for sd in pseeds]
    else:
        states = [None] * len(jobs)
    states_sorted = [states[i] for i in order]
    out_sorted: list[Generated] = []
    for c0 in range(0, len(jobs_sorted), chunk):
        part = jobs_sorted[c0:c0 + chunk]
        ts = [time_grid(job[0]) for job in part]
        T = max(len(t) for t in ts)
        B = len(part)
        ctx = None
        for b, (job, t) in enumerate(zip(part, ts)):
            bm, mods = job[0], job[1]
            f = torch.from_numpy(context_features(bm, mods, t)).to(device, torch.float16)
            if ctx is None:
                ctx = torch.zeros(B, T, f.shape[1], dtype=torch.float16, device=device)
            ctx[b, :len(t)] = f
        policy = PolicyBatch(model, part, pseeds_sorted[c0:c0 + B], states_sorted[c0:c0 + B],
                             device, temperature, key_temperature, noise_corr, kcw, spin_guard, finger_rule, leave_centre, spin_limit, hand,
                             mix_temperature, rest, slack)
        out_cur = torch.zeros(T, B, 2, device=device)
        out_a = torch.zeros(T, B, 2, device=device)
        out_b = torch.zeros(T, B, 2, device=device)
        for i in range(T):
            out_cur[i], out_a[i], out_b[i] = policy.step(ctx[:, i:i + 1])
        oc, oa, ob = (a.cpu().numpy() for a in (out_cur, out_a, out_b))
        bits = lambda k: (k[..., 0] * 5 + k[..., 1] * 10).astype(np.int32)  # noqa: E731
        rows = [[job[0].md5, int(job[1]), int(job[2]), int(sd), st]
                for job, sd, st in zip(part, pseeds_sorted[c0:c0 + B], states_sorted[c0:c0 + B])]
        for b, (job, t) in enumerate(zip(part, ts)):
            mods = job[1]
            n = len(t)
            x, y = denorm_xy(oc[:n, b, 0], oc[:n, b, 1])
            if settle and job[0] is not None:        # moves timed like a person's (settle.py)
                x, y = Settler(job[0], int(mods), rows[b][3], settle).path(t, x, y)
            gen = Generated(t=t, x=x.astype(np.float32), y=y.astype(np.float32),
                                        keys_a=bits(oa[:n, b]), keys_b=bits(ob[:n, b]), mods=mods,
                                        batch={"seed": rows[b][3], "row": b, "rows": rows,
                                               "temperature": temperature, "key_temperature": key_temperature,
                                               "noise_corr": noise_corr, "key_change_weight": kcw, "spin_guard": spin_guard,
                                               "finger_rule": FINGER_RULE if finger_rule else False, "leave_centre": leave_centre, "spin_limit": spin_limit, "hand": hand, "mix_temperature": mix_temperature, "rest": rest, "slack": slack, "settle": settle, "timing": timing,
                                               "skill": [job[3] if len(job) > 3 else None for job in part]})
            if timing and job[0] is not None:        # hit timing that drifts like a person's (timing.py)
                gen.fr = Timing(job[0], int(mods), rows[b][3], timing).apply(*gen.step_frames())
            out_sorted.append(gen)
        if progress is not None:      # progress(done, total): plays generated so far
            progress(len(out_sorted), len(jobs_sorted))
    out: list[Generated] = [None] * len(jobs)  # type: ignore[list-item]
    for pos, i in enumerate(order):
        out[i] = out_sorted[pos]
    return out


def regenerate(ctx, model, batch: dict, device="cuda") -> Generated:
    """The exact play described by `batch` (Generated.batch / a saved provenance["batch"]):
    rebuilds its GPU batch (same maps, mods, players, seeds, order and size) and returns its row.
    Needs the same checkpoint and feature version."""
    from ..formats.osu import parse_beatmap
    if batch.get("finger_rule") is True:
        raise ValueError("recorded with the first finger rule (14 Dec 2026, until 16:30), which is gone: play the saved replay")
    rows = batch["rows"]
    skill = batch.get("skill") or [None] * len(rows)
    jobs = [(parse_beatmap(ctx.beatmaps.get(r[0])), r[1], r[2], sk) for r, sk in zip(rows, skill)]
    gens = generate_batch(model, jobs, temperature=batch["temperature"], key_temperature=batch["key_temperature"],
                          device=device, chunk=len(rows), noise_corr=batch["noise_corr"],
                          key_change_weight=batch.get("key_change_weight", 1.0), spin_guard=batch.get("spin_guard", False),
                          finger_rule=bool(batch.get("finger_rule", False)), leave_centre=batch.get("leave_centre", False), spin_limit=batch.get("spin_limit", False),
                          hand=batch.get("hand", False), mix_temperature=batch.get("mix_temperature"), rest=batch.get("rest", False), slack=batch.get("slack"),
                          settle=batch.get("settle", False), timing=batch.get("timing", False), seeds=[r[3] for r in rows], start_states=[r[4] if len(r) > 4 else None for r in rows])
    return gens[batch["row"]]


def to_osr(gen: Generated, bm: Beatmap, player: str, counts=(0, 0, 0, 0), seed: int = 0,
           stats: dict | None = None, life_bar: str = "") -> bytes:
    """Write a watchable .osr. Pass the re-judge `stats` to fill counts, max combo and score."""
    t, x, y, k = gen.frames()
    combo, score, perfect = 0, None, False
    if stats is not None:
        c = stats["reconstructed"]
        counts = (c["n300"], c["n100"], c["n50"], c["nmiss"])
        combo, score = stats.get("max_combo", 0), stats.get("score_v1")
        # osu!'s full-combo flag: every slider element too (judge.full_combo), not just no misses
        perfect = bool(stats.get("perfect")) and stats.get("completion", 0) >= 1.0
    return write_osr(beatmap_md5=bm.md5, player=player, t=t, x=x, y=y, keys=k, mods=gen.mods,
                     counts=counts, seed=seed, max_combo=combo, score=score, perfect=perfect, life_bar=life_bar)


def finalize_play(gen: Generated, bm_bytes: bytes, player: str, seed: int = 0):
    """Re-judge a generated play, simulate the health bar, and cut it where it would have failed.

    Returns (osr bytes, stats, hp_result). A failed play keeps only what happened before the fail,
    like a real failed replay; plays with No Fail never fail."""
    from ..analysis.hp import life_bar_string, simulate
    from ..analysis.judge import analyze
    from ..formats.osu import parse_beatmap
    bm = parse_beatmap(bm_bytes)
    res, stats = analyze(to_replay(gen, bm), bm)
    hp = simulate(bm, res, gen.mods)
    if hp["failed"]:
        gen = gen.truncated(hp["fail_time"])
        bm = parse_beatmap(bm_bytes)
        _res, stats = analyze(to_replay(gen, bm), bm)
    stats["failed"] = hp["failed"]
    stats["fail_time"] = hp["fail_time"]
    return to_osr(gen, bm, player, seed=seed, stats=stats, life_bar=life_bar_string(hp["graph"])), stats, hp
