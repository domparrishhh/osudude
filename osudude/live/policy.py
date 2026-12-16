"""Stream the champion policy with the same frame spacing as replay export."""
from __future__ import annotations

import torch

from ..ml.features import STEP_MS, context_features, time_grid, denorm_xy
from ..ml.generate import PolicyBatch
from ..ml.hand import VERSION as HAND_VERSION
from ..ml.play import quarter_toward
from ..ml.settle import Settler
from ..ml.timing import Timing

import numpy as np


class StreamingPolicy:
    def __init__(self, model, bm, mods, player, temperature, seed, device, *, hand=HAND_VERSION):
        self.t = time_grid(bm)
        self.context = torch.from_numpy(context_features(bm, mods, self.t)).to(device, torch.float16)
        self.policy = PolicyBatch(model, [(bm, mods, player)], [seed], [None], device, temperature,
                                  key_change_weight=float(getattr(model, 'key_change_weight', 1.0)), hand=hand)
        # settling on notes (ml/settle.py) needs the model's path a few steps ahead: the model runs that far in front
        self.settler = Settler(bm, mods, seed)
        self.ahead = self.settler.ahead
        # hit timing (ml/timing.py) runs on the frames, a few frames behind them (action_frames)
        self.timing = Timing(bm, mods, seed)
        n = len(self.t)
        self.tt = np.asarray(self.t, np.float64)
        self.xs, self.ys = np.zeros(n), np.zeros(n)
        self.keys = [None] * n
        self.made = 0
        self.out = 0

    @property
    def steps(self):
        return self.policy.i

    @torch.inference_mode()
    def _model_step(self):
        i = self.policy.i
        xy = torch.cat(self.policy.step(self.context[None, i:i+1]), dim=1)[0].cpu().numpy()
        x, y = denorm_xy(xy[0], xy[1])
        self.xs[i], self.ys[i] = float(x), float(y)
        self.keys[i] = (int(xy[2]*5 + xy[3]*10), int(xy[4]*5 + xy[5]*10))
        self.made = i + 1

    def step(self):
        i = self.out
        if i >= len(self.t):
            raise StopIteration
        while self.made < min(i + self.ahead + 1, len(self.t)):
            self._model_step()
        x, y = self.settler.step(i, self.tt, self.xs, self.ys)
        self.out = i + 1
        a, b = self.keys[i]
        return float(self.t[i]), float(np.float32(x)), float(np.float32(y)), a, b     # as offline (float32 paths)


def action_frames(policy):
    """The frames to play: step_frames moved by the timing layer, exactly as offline (play.Generated.frames)."""
    timing = getattr(policy, 'timing', None)
    if timing is None:                     # a policy without the layer: its frames as they are
        yield from step_frames(policy)
        return
    for frame in step_frames(policy):
        yield from timing.feed(frame)
    yield from timing.flush()


def step_frames(policy):
    """Replay frame centres and key transitions, with one model step of look-ahead."""
    previous = current = policy.step()
    q = STEP_MS / 4
    while True:
        try:
            following = policy.step()
        except StopIteration:
            following = None
        t, x, y, a, b = current
        if previous is current or a != previous[4]:
            yield (t-q, float(quarter_toward(x, previous[1])), float(quarter_toward(y, previous[2])), a)
        if following is None:
            yield (t+q, float(x), float(y), b)
            return
        yield (t+q, float(quarter_toward(x, following[1])), float(quarter_toward(y, following[2])), b)
        previous, current = current, following
