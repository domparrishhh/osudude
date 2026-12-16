"""Model registry. Every model maps per-step inputs -> (cursor-delta distribution, key logits) and
exposes the same interface, so architectures can be swapped without touching training/eval.

Inputs per step t (built by the dataset / generator):
  ctx      (B,T,CTX_DIM)  beatmap context at t
  prev_cur (B,T,2)        cursor at t-1 (normalised)
  prev_vel (B,T,2)        cursor(t-1) - cursor(t-2)
  prev_keys(B,T,2)        keys at t-1
  player   (B,)           player id
Outputs:
  mdn params for delta = cursor(t) - cursor(t-1) (in units of DELTA_SCALE^-1), key logits (B,T,2)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import CTX_DIM, CTX_MAIN, N_SLOTS, SLOT_X
from .players import CAPACITY

DELTA_SCALE = 16.0
SEEN_DIM = 3                # what a player sees of their own play (rlenv.BatchJudge.seen)
COND_DIM = 3                # skill dial: (accuracy, miss rate, present flag)


def skill_cond(accuracy: float | None, miss_rate: float | None):
    """Encode a target outcome for the skill dial; None -> 'no target' (the model's default)."""
    if accuracy is None:
        return [0.0, 0.0, 0.0]
    return [(float(accuracy) - 0.85) * 5.0, float(miss_rate or 0.0) * 10.0, 1.0]          # 1.0 model unit = 16 osu!px
LOG_SIG_MIN = math.log(0.004)  # ~0.06 px: lets the model represent a cursor at rest (was 0.32 px)
LOG_SIG_MAX = math.log(40.0)
REGISTRY: dict[str, type] = {}


def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        cls.arch = name
        return cls
    return deco


class StepEncoder(nn.Module):
    """Shared per-step feature encoder: context + cursor-relative object positions + player."""

    def __init__(self, d_model: int, player_dim: int = 32):
        super().__init__()
        self.player = nn.Embedding(CAPACITY, player_dim)
        rel = N_SLOTS * 3  # dx, dy, dist to each slot's start position
        in_dim = CTX_DIM + rel + 2 + 2 + 2 + 2 + player_dim
        self.net = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.GELU())
        # skill dial: the play's outcome (accuracy, miss rate, present-flag). Zero-initialised and
        # added on top, so older checkpoints load unchanged and behave exactly as before.
        self.cond = nn.Linear(COND_DIM, d_model)
        nn.init.zeros_(self.cond.weight)
        nn.init.zeros_(self.cond.bias)

        # what it sees of its own play: the note still to be hit, locks, a recent miss. Also starts at zero
        self.seen = nn.Linear(SEEN_DIM, d_model, bias=False)
        nn.init.zeros_(self.seen.weight)

    def forward(self, ctx, prev_cur, prev_vel, prev_keys, player, cond=None, seen=None):
        B, T, _ = ctx.shape
        xs = torch.stack([ctx[..., i] for i in SLOT_X], dim=-1)
        ys = torch.stack([ctx[..., i + 1] for i in SLOT_X], dim=-1)
        dx = xs - prev_cur[..., :1]
        dy = ys - prev_cur[..., 1:2]
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        ball_rel = ctx[..., N_SLOTS * 10 + 1: N_SLOTS * 10 + 3] - prev_cur
        p = self.player(player)[:, None, :].expand(B, T, -1)
        # the v4 timing block goes last, so v3 checkpoints map onto the same input columns
        h = torch.cat([ctx[..., :CTX_MAIN], dx, dy, dist, prev_cur, prev_vel * DELTA_SCALE, prev_keys, ball_rel, p,
                       ctx[..., CTX_MAIN:]], dim=-1)
        out = self.net(h)
        if cond is not None:
            out = out + self.cond(cond.to(out.dtype))[:, None, :]
        if seen is not None:
            out = out + self.seen(seen.to(out.dtype))
        return out


class MDNHead(nn.Module):
    """Bivariate Gaussian mixture over the cursor delta. Runs in fp32 even under autocast: fp16
    resolution (~0.008 units at |mu|~10) is coarser than the smallest allowed sigma."""

    def __init__(self, d_model: int, n_mix: int):
        super().__init__()
        self.n_mix = n_mix
        self.out = nn.Linear(d_model, n_mix * 6)

    def forward(self, h):
        with torch.autocast(device_type=h.device.type, enabled=False):
            o = self.out(h.float())
        K = self.n_mix
        logit_pi = o[..., :K]
        mu = o[..., K:3 * K].unflatten(-1, (K, 2))
        log_sig = o[..., 3 * K:5 * K].unflatten(-1, (K, 2)).clamp(LOG_SIG_MIN, LOG_SIG_MAX)
        rho = torch.tanh(o[..., 5 * K:6 * K]) * 0.95
        return logit_pi, mu, log_sig, rho


N_KEY_CLASSES = 16  # (A + 4*B): key state in the first and second 8 ms of the step; each 0..3 = none/L/R/both


class KeyHead(nn.Module):
    """Joint key state (none/left/right/both) conditioned on the hidden state *and* this step's
    cursor delta, so presses are coupled to where the cursor actually goes. In training the true
    delta is fed (teacher forcing); in generation the sampled delta."""

    def __init__(self, d_model: int, n_classes: int = N_KEY_CLASSES):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(2, 32), nn.GELU())
        self.out = nn.Sequential(nn.Linear(d_model + 32, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, n_classes))

    def forward(self, h, delta_scaled):
        d = self.delta(delta_scaled.clamp(-20, 20).to(h.dtype))
        return self.out(torch.cat([h, d], dim=-1))


def mdn_nll(logit_pi, mu, log_sig, rho, target):
    """Negative log-likelihood of target (…,2) under a bivariate Gaussian mixture (float32)."""
    logit_pi, mu, log_sig, rho, target = (x.float() for x in (logit_pi, mu, log_sig, rho, target))
    t = target.unsqueeze(-2)
    z = (t - mu) / log_sig.exp()
    zx, zy = z[..., 0], z[..., 1]
    one_m_r2 = 1 - rho * rho
    expo = -(zx * zx - 2 * rho * zx * zy + zy * zy) / (2 * one_m_r2)
    log_norm = -math.log(2 * math.pi) - log_sig.sum(-1) - 0.5 * torch.log(one_m_r2)
    log_p = torch.logsumexp(F.log_softmax(logit_pi, -1) + log_norm + expo, dim=-1)
    return -log_p


def mdn_sample(logit_pi, mu, log_sig, rho, temperature: float = 1.0, generator=None, noise=None, u_comp=None,
               mix_temperature: float | None = None):
    """Sample (B,2) from mixture params of shape (B,K,…). `noise` (B,2) standard-normal values can
    be supplied (e.g. temporally correlated noise); otherwise fresh iid noise is drawn. `u_comp`
    (B,) uniforms pick the mixture component (per-play reproducible sampling). mix_temperature: the
    temperature of the choice of component alone (None = `temperature`); `temperature` then only
    narrows each component."""
    mt = temperature if mix_temperature is None else mix_temperature
    if torch.is_tensor(mt):                                      # one per row
        probs = F.softmax(logit_pi.float() / mt.clamp_min(1e-3)[:, None], -1)
    else:
        probs = F.softmax(logit_pi.float() / max(mt, 1e-3), -1)
    if u_comp is not None:
        cdf = probs.cumsum(-1)
        k = (cdf < (u_comp * cdf[:, -1])[:, None]).sum(-1).clamp(max=probs.shape[-1] - 1)
    else:
        k = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    b = torch.arange(len(k), device=k.device)
    tq = temperature.clamp_min(0.0).sqrt()[:, None] if torch.is_tensor(temperature) else math.sqrt(temperature)
    m, s, r = mu[b, k].float(), log_sig[b, k].float().exp() * tq, rho[b, k].float()
    if noise is None:
        e1 = torch.randn(len(k), device=k.device, generator=generator)
        e2 = torch.randn(len(k), device=k.device, generator=generator)
    else:
        e1, e2 = noise[:, 0], noise[:, 1]
    x = m[:, 0] + s[:, 0] * e1
    y = m[:, 1] + s[:, 1] * (r * e1 + torch.sqrt(1 - r * r) * e2)
    return torch.stack([x, y], -1)


@register("gru_mdn")
class GruMdn(nn.Module):
    def __init__(self, d_model: int = 384, layers: int = 3, n_mix: int = 8, dropout: float = 0.1,
                 key_classes: int = N_KEY_CLASSES):
        super().__init__()
        self.hparams = dict(d_model=d_model, layers=layers, n_mix=n_mix, dropout=dropout, key_classes=key_classes)
        self.enc = StepEncoder(d_model)
        self.rnn = nn.GRU(d_model, d_model, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = MDNHead(d_model, n_mix)
        self.keys = KeyHead(d_model, key_classes)

    def forward(self, ctx, prev_cur, prev_vel, prev_keys, player, state=None, cond=None, seen=None):
        """Returns ((logit_pi, mu, log_sig, rho), hidden), state. Key logits: self.keys(hidden, delta)."""
        h = self.enc(ctx, prev_cur, prev_vel, prev_keys, player, cond, seen)
        y, state = self.rnn(h, state)
        return (self.head(y), y), state


@register("tcn_mdn")
class CausalConvMdn(nn.Module):
    """Alternative backbone (dilated causal convolutions) for architecture comparisons."""

    def __init__(self, d_model: int = 256, layers: int = 8, n_mix: int = 8, dropout: float = 0.1, kernel: int = 3):
        super().__init__()
        self.hparams = dict(d_model=d_model, layers=layers, n_mix=n_mix, dropout=dropout, kernel=kernel)
        self.enc = StepEncoder(d_model)
        self.convs = nn.ModuleList()
        self.kernel = kernel
        for i in range(layers):
            self.convs.append(nn.Conv1d(d_model, d_model, kernel, dilation=2 ** i))
        self.drop = nn.Dropout(dropout)
        self.head = MDNHead(d_model, n_mix)
        self.keys = KeyHead(d_model)
        self.receptive = sum((kernel - 1) * 2 ** i for i in range(layers)) + 1

    def forward(self, ctx, prev_cur, prev_vel, prev_keys, player, state=None, cond=None):
        h = self.enc(ctx, prev_cur, prev_vel, prev_keys, player, cond).transpose(1, 2)
        if state is not None:  # state = previous inputs window for streaming generation
            h = torch.cat([state, h], dim=2)
        new_state = h[:, :, -self.receptive:]
        x = h
        for i, conv in enumerate(self.convs):
            pad = (self.kernel - 1) * 2 ** i
            x = x + self.drop(F.gelu(conv(F.pad(x, (pad, 0)))))
        if state is not None:
            x = x[:, :, state.shape[2]:]
        y = x.transpose(1, 2)
        return (self.head(y), y), new_state


def build_model(arch: str, **hp) -> nn.Module:
    return REGISTRY[arch](**hp)
