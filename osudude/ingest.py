from __future__ import annotations

import hashlib
import json
import logging
from .analysis.beatmap_features import pattern_features, star_rating
from .app import Ctx
from .datasets.splits import split_group
from .db import utcnow
from .formats.osu import BeatmapParseError, NotStandardError, parse_beatmap
log = logging.getLogger(__name__)

def ingest_beatmap(ctx: Ctx, data: bytes, source: str, *, expected_md5: str | None = None,
                   full: bool = True, extra: dict | None = None) -> tuple[str | None, str]:
    """Validate + store one .osu file. Returns (md5 or None, outcome).

    outcome: 'added' | 'known' | 'not_std' | 'invalid' | 'md5_mismatch'
    """
    md5 = hashlib.md5(data).hexdigest()
    if expected_md5 and md5 != expected_md5.lower():
        return None, "md5_mismatch"
    if ctx.db.q1("SELECT 1 FROM beatmaps WHERE md5=?", (md5,)) and ctx.beatmaps.has(md5):
        return md5, "known"
    try:
        bm = parse_beatmap(data, build_paths=full, apply_stacking=full)
    except NotStandardError:
        return None, "not_std"
    except (BeatmapParseError, ValueError, IndexError, ZeroDivisionError, OverflowError, MemoryError,
            RecursionError) as e:
        log.debug("invalid beatmap from %s: %s", source, e)
        return None, "invalid"
    sr = star_rating(data) or {}
    if not sr and full:
        # rosu-pp refused it (e.g. it thinks it's broken); keep but without stars
        pass
    feats = None
    if full:
        try:
            feats = pattern_features(bm)
        except Exception as e:  # features are best-effort; never block storage
            log.debug("feature extraction failed for %s: %s", md5, e)
    extra = extra or {}
    bset = bm.beatmapset_id or extra.get("beatmapset_id")
    bid = bm.beatmap_id or extra.get("beatmap_id")
    group = split_group(bset, bm.artist, bm.title)
    bpm, bmin, bmax = bm.bpm_stats()
    drain = feats["drain_ms"] if feats else None
    ctx.beatmaps.put(data)
    ctx.db.ex(
        """INSERT INTO beatmaps(md5, beatmap_id, beatmapset_id, artist, title, version, creator,
               format_version, hp, cs, od, ar, n_circles, n_sliders, n_spinners, length_ms, drain_ms,
               bpm, bpm_min, bpm_max, stars, aim, speed, features_json, split_group, source,
               size_bytes, added_at, abnormal)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(md5) DO UPDATE SET
               features_json=COALESCE(excluded.features_json, beatmaps.features_json),
               abnormal=excluded.abnormal,
               beatmap_id=COALESCE(beatmaps.beatmap_id, excluded.beatmap_id),
               beatmapset_id=COALESCE(beatmaps.beatmapset_id, excluded.beatmapset_id)""",
        (md5, bid, bset, bm.artist, bm.title, bm.version, bm.creator, bm.format_version,
         bm.hp, bm.cs, bm.od, bm.ar, bm.n_circles, bm.n_sliders, bm.n_spinners,
         bm.end_time - bm.start_time, drain, bpm, bmin, bmax, sr.get("stars"), sr.get("aim"),
         sr.get("speed"), json.dumps(feats) if feats else None, group, source, len(data), utcnow(),
         int(bm.abnormal)))
    return md5, "added"

