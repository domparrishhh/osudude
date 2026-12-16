from __future__ import annotations

import json
from pathlib import Path

import torch

from ..app import Ctx
from .models import build_model

def champion(ctx: Ctx):
    return ctx.db.q1("SELECT * FROM models WHERE version=?", (ctx.playback_model,))


def load_model(ctx: Ctx, version: str, device="cuda"):
    row = ctx.db.q1("SELECT * FROM models WHERE version=?", (version,))
    ck = torch.load(Path(row["path"]) / "model.pt", map_location=device, weights_only=True)
    hp = json.loads(row["hparams"])
    kw = ck["model"].get("keys.out.2.weight")
    if kw is not None:  # older models predicted 4 key classes (16 ms keys) instead of 16
        hp["key_classes"] = int(kw.shape[0])
    m = build_model(row["arch"], **hp).to(device)
    # presses/releases weighted w-fold in the key loss: sampling divides their odds back (generate)
    m.key_change_weight = float(json.loads(row["data_json"] or "{}").get("key_change_weight", 1.0))
    missing = load_compatible(m, ck["model"])
    # models saved before the skill dial existed lack its (zero-initialised) projection -- fine
    unexpected = [k for k in missing if not k.startswith(("enc.cond.", "enc.seen."))]
    if unexpected:
        raise RuntimeError(f"{version}: checkpoint is missing {unexpected}")
    return m


def load_compatible(model, state: dict) -> list[str]:
    """Load every tensor whose name and shape match; return the names that had to be skipped
    (e.g. the key head after moving from 4 to 16 key classes)."""
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    # an input layer that gained columns at the end (feature v4 timing block): keep the learned
    # columns, new ones start at zero -- the model plays exactly as before until it learns them
    for k, v in state.items():
        if (k in own and k not in ok and v.dim() == 2 and own[k].dim() == 2 and own[k].shape[0] == v.shape[0]
                and own[k].shape[1] > v.shape[1]):
            w = torch.zeros_like(own[k])
            w[:, : v.shape[1]] = v
            ok[k] = w
    model.load_state_dict(ok, strict=False)
    return sorted(set(own) - set(ok))

