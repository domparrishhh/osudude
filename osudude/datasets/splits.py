"""Deterministic train/val/test assignment by *beatmap group*.

A group is the beatmapset (or, if unknown, normalised artist+title), so every difficulty of a song
lands in the same split. The same function is used for personal and external data, so a song held
out for testing is never seen in pre-training either.
"""
from __future__ import annotations

import hashlib
import json
import re

_norm_re = re.compile(r"[^a-z0-9]+")


def split_group(beatmapset_id: int | None, artist: str, title: str) -> str:
    """Group = the song (normalised artist + title). Different mapsets of the same song share
    rhythm and structure, so they must land in the same split; the set id is only a fallback."""
    if not (artist or title).strip() and beatmapset_id:
        return f"set:{beatmapset_id}"
    key = _norm_re.sub(" ", f"{artist} - {title}".lower()).strip()
    return f"song:{key}"


def assign_split(group: str, ratios: dict, seed: str) -> str:
    h = hashlib.sha256(f"{seed}|{group}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    acc = 0.0
    for name in ("train", "val", "test"):
        acc += float(ratios.get(name, 0))
        if u < acc:
            return name
    return "train"


def manifest_hash(rows) -> str:
    """Stable hash of a dataset's membership (ids + file hashes + split)."""
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(list(r), default=str).encode())
    return h.hexdigest()
