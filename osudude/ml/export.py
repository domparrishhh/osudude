"""Export AI-generated plays as .osr files you can watch in your own osu! client (offline playback).

The files are ordinary replay files for maps in your local Songs folder: open one (double-click or
drag into osu!) to watch it. They are marked unmistakably (player "osudude AI (<version>)", online
score id 0), are never uploaded anywhere, and nothing here sends input to the game.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

from ..app import Ctx
from ..db import utcnow
from ..formats.mods import mods_to_str, str_to_mods
from ..formats.osu import NotStandardError, parse_beatmap, peek_mode
from ..ingest import ingest_beatmap

_safe = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def library(ctx: Ctx) -> dict[str, Path]:
    """md5 -> .osu path for every osu!standard map in the stable Songs folder (hashed fresh, so it
    always reflects exactly what the game has)."""
    out: dict[str, Path] = {}
    songs = ctx.cfg.stable_dir / "Songs"
    if not songs.is_dir():
        return out
    for root, _d, files in os.walk(songs):
        for f in files:
            if f.lower().endswith(".osu"):
                p = Path(root) / f
                try:
                    data = p.read_bytes()
                except OSError:
                    continue
                if peek_mode(data[:4096].decode("utf-8", errors="ignore")) == 0:
                    out[hashlib.md5(data).hexdigest()] = p
    return out


def search(ctx: Ctx, query: str = "", limit: int = 30) -> list[dict]:
    lib = library(ctx)
    words = [w for w in query.lower().split() if w]
    rows = []
    for md5, p in lib.items():
        r = ctx.db.q1("SELECT artist, title, version, creator, stars, bpm, length_ms FROM beatmaps WHERE md5=?", (md5,))
        if r is None:  # in the game's library but not catalogued yet: catalogue it now
            ingest_beatmap(ctx, p.read_bytes(), "stable_songs")
            r = ctx.db.q1("SELECT artist, title, version, creator, stars, bpm, length_ms FROM beatmaps WHERE md5=?", (md5,))
            if r is None:
                continue
        hay = f"{r['artist']} {r['title']} {r['version']} {r['creator']}".lower()
        if all(w in hay for w in words):
            rows.append({"md5": md5, **dict(r)})
    rows.sort(key=lambda x: (x["artist"] or "", x["title"] or "", x["stars"] or 0))
    return rows[:limit]


def resolve(ctx: Ctx, spec: str) -> str:
    """Beatmap from an MD5, an .osu path, or search words (must match exactly one local map,
    otherwise the candidates are listed in the error)."""
    s = spec.strip().strip('"')
    if re.fullmatch(r"[0-9a-fA-F]{32}", s):
        return s.lower()
    p = Path(s)
    if p.suffix.lower() == ".osu" and p.exists():
        md5, outcome = ingest_beatmap(ctx, p.read_bytes(), "stable_songs")
        if md5 is None:
            raise ValueError(f"{p.name}: {outcome} (only osu!standard maps are supported)")
        return md5
    hits = search(ctx, s, limit=50)
    if len(hits) == 1:
        return hits[0]["md5"]
    if not hits:
        raise ValueError(f"no osu!standard map in your Songs folder matches {spec!r}")
    listing = "\n".join(f"  {h['md5']}  {h['artist']} - {h['title']} [{h['version']}] ({(h['stars'] or 0):.2f}*)"
                        for h in hits[:20])
    raise ValueError(f"{len(hits)} maps match {spec!r}; be more specific or pass an MD5:\n{listing}")


def export_plays(ctx: Ctx, md5: str, mods: int | str = 0, count: int = 1, out_dir: Path | None = None,
                 temperature: float | None = None, seed: int | None = None, device: str | None = None,
                 skill: float | None = None, as_me: bool = False, version: str | None = None) -> list[Path]:
    """Plays by a model under its own identity and its chosen sampling temperature: the champion,
    or any other trained version (retired or rejected ones too) when `version` is given.
    as_me: play as the user instead. skill: target accuracy for the (experimental) skill dial."""
    import torch
    from ..analysis.judge import analyze
    from .provenance import provenance
    from .generate import finalize_play, generate_batch, play_seed
    from .players import ME, identity_of, temperature_of
    from .model_io import champion, load_model

    if isinstance(mods, str):
        mods = str_to_mods(mods)
    if version:
        ch = ctx.db.q1("SELECT * FROM models WHERE version=?", (version,))
        if ch is None or not (Path(ch["path"]) / "model.pt").exists():
            raise ValueError(f"model {version} has no saved weights (it never finished training)")
    else:
        ch = champion(ctx)
    if ch is None:
        raise RuntimeError("no trained model yet")
    data = ctx.beatmaps.get(md5)
    if data is None:
        raise ValueError(f"beatmap {md5} is not stored; pass its .osu path instead")
    try:
        bm = parse_beatmap(data)
    except NotStandardError as e:
        raise ValueError(str(e)) from e
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ctx, ch["version"], device)
    short = ch["version"].split("-")[0]
    seed = int(datetime.now().timestamp()) if seed is None else seed
    target = (float(skill), 0.0) if skill else None
    player = ME if as_me else identity_of(ch)
    if temperature is None:   # the temperature chosen for the champion by evaluation
        temperature = 1.0 if as_me else temperature_of(ch)
    seeds = [play_seed(seed, i) for i in range(count)]
    gens = generate_batch(model, [(parse_beatmap(data), mods, player, target) for _ in range(count)],
                          temperature=temperature, device=device, seeds=seeds)
    out_dir = Path(out_dir) if out_dir else ctx.cfg.data_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    stamp = datetime.now().strftime("%Y-%m-%d %H%M%S")
    for i, gen in enumerate(gens):
        osr, stats, hp = finalize_play(gen, data, f"osudude AI ({short})", seed=seeds[i])
        stats["provenance"] = provenance(ch["version"], temperature, md5, mods, seeds[i], player, gen.batch)
        name = f"osudude AI ({short}) - {bm.artist} - {bm.title} [{bm.version}] {mods_to_str(mods)}"
        if as_me:
            name += " as you"
        if skill:
            name += f" skill {skill * 100:.0f}%"
        name += f" {stamp}"
        if hp["failed"]:
            name += " (failed)"
        if count > 1:
            name += f" #{i + 1}"
        p = out_dir / (_safe.sub("_", name)[:200] + ".osr")
        p.write_bytes(osr)
        ctx.db.ex("INSERT INTO generated(model_version, beatmap_md5, mods, split, seed, path, analysis_json, created_at) "
                  "VALUES (?,?,?,?,?,?,?,?)", (ch["version"], md5, mods, "export", seeds[i], str(p),
                                               json.dumps(stats), utcnow()))
        paths.append(p)
    return paths
