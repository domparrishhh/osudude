"""Beatmap characterisation: difficulty (rosu-pp), BPM, length, and pattern statistics
(streams, bursts, jumps, slider complexity) used to categorise data and stratify evaluation."""
from __future__ import annotations

import math

import numpy as np

from ..formats.osu import Beatmap, circle_radius, stack_offset

try:
    import rosu_pp_py as rosu
except ImportError:  # pragma: no cover
    rosu = None


def star_rating(data: bytes, mods: int = 0) -> dict | None:
    if rosu is None:
        return None
    try:
        m = rosu.Beatmap(bytes=data)
        if m.mode != rosu.GameMode.Osu or m.is_convert:
            return None
        a = rosu.Difficulty(mods=mods).calculate(m)
        return {"stars": a.stars, "aim": a.aim, "speed": a.speed, "max_combo": a.max_combo}
    except Exception:
        return None


def stacked_positions(bm: Beatmap) -> np.ndarray:
    """(N,4): start x,y and end x,y of every object, with stack offsets applied."""
    out = np.zeros((len(bm.objects), 4))
    for i, o in enumerate(bm.objects):
        off = stack_offset(bm.cs, o.stack_height)
        ex, ey = o.end_position
        out[i] = (o.x + off, o.y + off, ex + off, ey + off)
    return out


def _beat_len_at(bm: Beatmap, t: float) -> float:
    bl = None
    for tp in bm.timing_points:
        if tp.time > t + 1e-6:
            break
        if tp.uninherited:
            bl = tp.beat_length
    if bl is None:
        bl = next(tp.beat_length for tp in bm.timing_points if tp.uninherited)
    return bl


SPACED_STREAM_RADII = 1.5     # mean spacing (in circle radii) from which a stream counts as spaced


def stream_runs(beat_frac: np.ndarray, max_frac: float = 0.26) -> list[tuple[int, int]]:
    """Runs of consecutive transitions at <= max_frac beat, as (first transition, end transition)
    index pairs over the transition array (a run of k transitions spans k+1 objects)."""
    runs, start = [], None
    for i, q in enumerate(np.asarray(beat_frac) <= max_frac):
        if q and start is None:
            start = i
        elif not q and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(beat_frac)))
    return runs


def pattern_features(bm: Beatmap) -> dict:
    objs = bm.objects
    radius = circle_radius(bm.cs)
    pos = stacked_positions(bm)
    play = [i for i, o in enumerate(objs) if not o.is_spinner]
    dts, dists, beat_frac = [], [], []
    for a, b in zip(play, play[1:]):
        dt = objs[b].time - objs[a].end_time
        d = math.hypot(pos[b, 0] - pos[a, 2], pos[b, 1] - pos[a, 3])
        bl = _beat_len_at(bm, objs[b].time)
        dts.append(dt)
        dists.append(d)
        beat_frac.append((objs[b].time - objs[a].time) / bl if bl > 0 else 99)
    dts = np.asarray(dts)
    dists = np.asarray(dists)
    beat_frac = np.asarray(beat_frac)

    # Streams/bursts: runs of objects at <= 1/4 beat, found by RHYTHM first; spacing is measured
    # separately. Requiring spacing < 3 radii hid exactly the hardest streams: a five-note 1/4 run
    # with wide spacing counted as zero stream notes.
    runs = stream_runs(beat_frac)
    run_spacing = [float(np.mean(dists[a:b])) for a, b in runs]
    lens = [b - a + 1 for a, b in runs]
    stream_notes = int(sum(n for n in lens if n >= 5))
    burst_notes = int(sum(n for n in lens if 3 <= n < 5))
    longest_stream = int(max(lens, default=0))
    spaced = SPACED_STREAM_RADII * radius
    spaced_stream_notes = int(sum(n for n, sp in zip(lens, run_spacing) if n >= 5 and sp >= spaced))
    stream_sp = [sp for n, sp in zip(lens, run_spacing) if n >= 5]

    # Jumps: large spacing at <= 1/2 beat.
    is_jump = (beat_frac <= 0.51) & (beat_frac > 0.26) & (dists >= 2.5 * radius)
    jump_d = dists[is_jump]
    jump_v = jump_d / np.maximum(dts[is_jump], 1)

    sliders = [o for o in objs if o.is_slider]
    n_obj = max(len(objs), 1)
    drain_ms = (bm.end_time - bm.start_time) - sum(max(e - s, 0) for s, e in bm.breaks)
    feats = {
        "n_objects": len(objs),
        "density_per_s": len(objs) / max(drain_ms / 1000, 1e-3),
        "stream_notes": stream_notes,
        "burst_notes": burst_notes,
        "longest_stream": longest_stream,
        "stream_fraction": stream_notes / n_obj,
        "spaced_stream_notes": spaced_stream_notes,
        "stream_spacing_mean": float(np.mean(stream_sp)) if stream_sp else 0.0,
        "jump_count": int(is_jump.sum()),
        "jump_fraction": float(is_jump.sum()) / n_obj,
        "jump_distance_mean": float(jump_d.mean()) if len(jump_d) else 0.0,
        "jump_velocity_p90": float(np.percentile(jump_v, 90)) if len(jump_v) else 0.0,
        "spacing_mean": float(dists.mean()) if len(dists) else 0.0,
        "spacing_p90": float(np.percentile(dists, 90)) if len(dists) else 0.0,
        "slider_fraction": len(sliders) / n_obj,
        "slider_velocity_mean": float(np.mean([s.velocity for s in sliders])) if sliders else 0.0,
        "slider_velocity_max": float(np.max([s.velocity for s in sliders])) if sliders else 0.0,
        "slider_repeat_fraction": (sum(s.repeats > 1 for s in sliders) / len(sliders)) if sliders else 0.0,
        "slider_complex_fraction": (sum(len(s.control_points) > 3 or s.curve_type == "C" for s in sliders)
                                    / len(sliders)) if sliders else 0.0,
        "drain_ms": drain_ms,
        "radius": radius,
    }
    feats["tags"] = pattern_tags(feats)
    return feats


def pattern_tags(f: dict) -> list[str]:
    tags = []
    if f["stream_fraction"] > 0.15 or f["longest_stream"] >= 16:
        tags.append("streams")
    if f.get("spaced_stream_notes", 0) / max(f["n_objects"], 1) > 0.05:
        tags.append("spaced_streams")
    if f["burst_notes"] / max(f["n_objects"], 1) > 0.08:
        tags.append("bursts")
    if f["jump_fraction"] > 0.25:
        tags.append("jumps")
    if f["slider_complex_fraction"] > 0.25 or f["slider_velocity_max"] > 3.5:
        tags.append("tech_sliders")
    if f["density_per_s"] > 6:
        tags.append("dense")
    return tags


def length_bucket(ms: float) -> str:
    s = ms / 1000
    if s < 90:
        return "short"
    if s < 180:
        return "medium"
    if s < 300:
        return "long"
    return "marathon"


def star_bucket(stars: float | None) -> str:
    if stars is None:
        return "unknown"
    lo = int(stars)
    return f"{lo}-{lo + 1}*" if lo < 9 else "9*+"


def bpm_bucket(bpm: float) -> str:
    if bpm <= 0:
        return "unknown"
    lo = int(bpm // 20 * 20)
    return f"{lo}-{lo + 19}"
