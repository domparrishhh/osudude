"""Replay x beatmap reconstruction.

Re-judges a replay against the exact beatmap version it was played on, producing per-object results
(hit offset, aim error, slider-element tracking, misses) and the behavioural statistics used for
dataset categorisation and, later, for statistical evaluation of generated gameplay.

This is an approximation of osu!stable's judgement rules (simplified note-lock, slider tracking and
spinner rules). Its accuracy is measured, not assumed: `agreement` compares reconstructed 300/100/
50/miss counts with the counts stored in the replay header by the game itself.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..formats.osr import Replay
from ..formats.osu import (Beatmap, apply_mods_to_difficulty, circle_radius, difficulty_range,
                           hit_windows, restack_for_mods, stack_offset)

EARLY_MISS_MS = 400.0     # presses earlier than this before an object are ignored
SLIDER_TAIL_LENIENCY = 36.0
NOTE_LOCK_LOOKBACK = 8    # earlier objects that can still lock a note


def tail_check_time(o) -> float:
    """When a slider's end is judged: 36 ms before it ends (halfway through very short ones)."""
    return max(o.end_time - SLIDER_TAIL_LENIENCY, (o.time + o.end_time) / 2)


# bump when judging changes so stored analyses get re-judged (scripts/reanalyze.py)
# 2: osu! stable spinner rules (half spins, strictly more than required, net rotation)
# 3: cursor smoothness (jerk, roughness, reversal) measured outside spinners
# 4: break-return distances and the final object's result
# 5: stable combo (a missed slider end does not break combo), per-element slider results, full-combo
#    flag, no fake header for generated plays
# 6: stable note lock (a slider locks the next note until its tail check), stable ScoreV1
JUDGE_VERSION = 6


@dataclass
class ObjResult:
    idx: int
    kind: str           # circle | slider | spinner
    time: float
    reached: bool
    result: int         # 300 | 100 | 50 | 0 (miss) | -1 (not reached)
    offset: float | None = None      # press time - object time (ms)
    aim_err: float | None = None     # distance cursor->centre at press (osu!px)
    aim_dx: float | None = None
    aim_dy: float | None = None
    miss_reason: str | None = None
    slider_elems: tuple[int, int] | None = None   # (hit, total)
    spins: float | None = None
    spin_req: int | None = None      # half spins osu! stable requires for a 300 (strictly more than this)
    # sliders: each judged element in time order as (kind, hit): h=head, t=tick, r=repeat, e=end
    slider_detail: tuple | None = None
    spin_ccw_rpm: float | None = None   # spinners: net on-screen RPM (map time), counterclockwise > 0


def _press_events(rep: Replay):
    k = rep.keys.astype(np.int64)
    prev = np.concatenate([[0], k[:-1]])
    pressed = (k & ~prev) & 3          # M1/K1 -> bit 1, M2/K2 -> bit 2
    idx = np.nonzero(pressed)[0]
    events = []
    for i in idx:
        bits = int(pressed[i])
        for b in (1, 2):
            if bits & b:
                kb = 4 if b == 1 else 8
                which = ("K1" if k[i] & kb else "M1") if b == 1 else ("K2" if k[i] & kb else "M2")
                # release time
                j = i + 1
                while j < len(k) and k[j] & b:
                    j += 1
                rel = rep.t[j] if j < len(k) else rep.t[-1]
                events.append((float(rep.t[i]), float(rep.x[i]), float(rep.y[i]), which, float(rel - rep.t[i])))
    events.sort(key=lambda e: e[0])
    return events


def analyze(rep: Replay, bm: Beatmap) -> tuple[list[ObjResult], dict]:
    restack_for_mods(bm, rep.mods)
    cs, ar, od, hp = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, rep.mods)
    radius = circle_radius(cs)
    # stable floors the windows and compares integer offsets (lazer legacy: floor(w) - 0.5)
    w300, w100, w50 = (math.floor(w) - 0.5 for w in hit_windows(od))
    hr = bool(rep.mods & 16)
    t = rep.t
    cx = rep.x.astype(np.float64)
    cy = (384.0 - rep.y.astype(np.float64)) if hr else rep.y.astype(np.float64)
    held = (rep.keys & 3) != 0
    last_t = float(t[-1])

    def cur(at: float) -> tuple[float, float]:
        return float(np.interp(at, t, cx)), float(np.interp(at, t, cy))

    def key_held(at: float) -> bool:
        i = int(np.searchsorted(t, at, side="right")) - 1
        return bool(held[i]) if 0 <= i < len(held) else False

    presses = _press_events(rep)
    if hr:
        presses = [(pt, px, 384.0 - py, w, d) for (pt, px, py, w, d) in presses]
    objs = bm.objects
    results: list[ObjResult] = []
    pos = []
    # The cursor is mirrored into map space for HR (cy = 384 - y). In real HR space the stack offset
    # is applied after flipping (y' = 384 - y + off), which in map space is y - off.
    ysign = -1.0 if hr else 1.0
    for o in objs:
        off = stack_offset(cs, o.stack_height)
        pos.append((o.x + off, o.y + ysign * off))

    # ---- circles & slider heads: which object each press hits, with stable's note lock ---------
    head_hit: dict[int, ObjResult] = {}
    clickable = [i for i, o in enumerate(objs) if not o.is_spinner]
    ptr = 0
    aim_off_presses: dict[int, int] = {}

    def finished(j: int, at: float) -> bool:
        """Has stable finished with object j by `at`? A slider only at its tail check."""
        oj = objs[j]
        if oj.is_circle:
            return j in head_hit or at > oj.time + w50
        return at >= (tail_check_time(oj) if oj.is_slider else oj.end_time)

    for pt, px, py, _w, _d in presses:
        while ptr < len(clickable) and (clickable[ptr] in head_hit or pt > objs[clickable[ptr]].time + w50):
            ptr += 1  # window passed without a valid hit -> miss decided later
        if ptr >= len(clickable):
            break
        oi = None       # the earliest object under the cursor that can still be clicked
        for q in range(ptr, len(clickable)):
            i = clickable[q]
            if objs[i].time - pt > EARLY_MISS_MS:
                break
            if i in head_hit or pt > objs[i].time + w50:
                continue
            d = math.hypot(px - pos[i][0], py - pos[i][1])
            if d <= radius:
                oi = i
                break
            if q == ptr:
                aim_off_presses[i] = aim_off_presses.get(i, 0) + 1
        if oi is None:
            continue
        # Note lock: while an earlier object is unfinished the click does nothing ("shake"), unless
        # the two overlap in time. A slider locks the next note until its tail check, not until its head is
        # hit (checked on 4,000 real replays: best of 5 rules tried). Ignoring that turned the second key of a double tap into an early miss on the next note.
        if any(not finished(j, pt) and objs[j].end_time + 3 < objs[oi].time for j in range(max(oi - NOTE_LOCK_LOOKBACK, 0), oi)):
            continue
        if oi > 0 and objs[oi - 1].stack_height > 0 and not finished(oi - 1, pt):
            continue
        o = objs[oi]
        ox, oy = pos[oi]
        delta = pt - o.time
        if delta < -w50:
            res = 0  # too early: counts as a miss in stable
        else:
            ad = abs(delta)
            res = 300 if ad <= w300 else 100 if ad <= w100 else 50
        head_hit[oi] = ObjResult(oi, "circle" if o.is_circle else "slider", o.time, True, res, delta, d,
                                 px - ox, py - oy, None if res else "too_early")

    for i, o in enumerate(objs):
        reached = o.time <= last_t
        kind = "circle" if o.is_circle else "slider" if o.is_slider else "spinner"
        if not reached:
            results.append(ObjResult(i, kind, o.time, False, -1))
            continue
        if o.is_circle:
            r = head_hit.get(i) or ObjResult(i, kind, o.time, True, 0,
                                             miss_reason="aim" if aim_off_presses.get(i) else "no_press")
            results.append(r)
        elif o.is_slider:
            h = head_hit.get(i)
            hit_elems = 1 if (h and h.result > 0) else 0
            total = 1
            off = stack_offset(cs, o.stack_height)
            follow_r = radius * 2.4
            checks = [(tt_, "t") for tt_ in o.tick_times]
            checks += [(o.time + k * o.span_duration, "r") for k in range(1, o.repeats)]
            checks.sort()
            checks.append((tail_check_time(o), "e"))
            tracking = _slider_tracking(o, off, t, cx, cy, held, radius, follow_r, ysign)
            detail = [("h", bool(hit_elems))]
            for ct, ek in checks:
                total += 1
                ok = ct <= last_t and tracking(ct)
                hit_elems += int(ok)
                detail.append((ek, bool(ok)))
            frac = hit_elems / total
            res = 300 if hit_elems == total else 100 if frac >= 0.5 else 50 if hit_elems > 0 else 0
            hh = h if (h and h.result > 0) else None  # a too-early head must not enter timing/aim stats
            r = ObjResult(i, kind, o.time, True, res, hh.offset if hh else None, hh.aim_err if hh else None,
                          hh.aim_dx if hh else None, hh.aim_dy if hh else None,
                          None if res else ("aim" if aim_off_presses.get(i) else "no_press"),
                          (hit_elems, total), slider_detail=tuple(detail))
            results.append(r)
        else:
            spins = _spinner_rotations(t, cx, cy, held, o.time, o.end_time)
            req, res = spinner_judgement(spins, o.end_time - o.time, od)
            ccw = spinner_ccw_rpm(t, cx, cy, held, o.time, o.end_time)
            if ccw is not None and hr:
                ccw = -ccw          # cy is mirrored for HR: undo, so + means counterclockwise on screen
            results.append(ObjResult(i, kind, o.time, True, res, spins=spins, spin_req=req,
                                     miss_reason=None if res else "spin", spin_ccw_rpm=ccw))

    stats = summarize(rep, bm, results, presses, cx, cy, radius, (w300, w100, w50))
    rpms = [spinner_ccw_rpm(t, cx, cy, held, o.time, o.end_time) for o, r in zip(objs, results)
            if o.is_spinner and r.reached and o.end_time - o.time >= 500]
    rpms = [v for v in rpms if v is not None]
    # cy is in map space (HR mirrored), which flips handedness; undo it so CCW means CCW on screen
    if hr:
        rpms = [-v for v in rpms]
    ab = [abs(v) for v in rpms]
    stats["judge_version"] = JUDGE_VERSION
    # break returns: how far the cursor still is from the first object after a long gap (>= 4 s),
    # 1 s and 0.5 s before it -- the user saw the AI drift off and come back late
    br1, br5 = [], []
    for i in range(1, len(objs)):
        if objs[i].time - objs[i - 1].end_time >= 4000 and results[i].reached and objs[i].time - 1000 >= t[0]:
            ox, oy = pos[i]
            for lk, acc in ((1000.0, br1), (500.0, br5)):
                qx, qy = cur(objs[i].time - lk)
                acc.append(math.hypot(qx - ox, qy - oy))
    stats["breaks"] = {"n": len(br5), "dist_1000": float(np.median(br1)) if br1 else None,
                       "dist_500": float(np.median(br5)) if br5 else None}
    # the final object (the AI used to drift off it, or circle on a final slider)
    if objs and results[-1].reached:
        lo, lr_ = objs[-1], results[-1]
        qx, qy = cur(lo.time)
        stats["last_object"] = {"result": lr_.result, "dist": math.hypot(qx - pos[-1][0], qy - pos[-1][1]),
                                "slider_elems": list(lr_.slider_elems) if lr_.slider_elems else None}
    stats["spinners"] = {"n": len(rpms), "ccw_rpm_median": float(np.median(rpms)) if rpms else None,
                         "ccw_rpm_min": float(np.min(rpms)) if rpms else None,
                         # speed in either direction (top players spin both ways)
                         "rpm_median": float(np.median(ab)) if ab else None,
                         "rpm_min": float(np.min(ab)) if ab else None}
    return results, stats


def _slider_tracking(o, off, t, cx, cy, held, radius, follow_r, ysign=1.0):
    """Return f(time)->bool: is the slider ball being tracked at that time?

    Stable-like: tracking starts when a key is held with the cursor inside the ball (1x radius)
    and continues while a key stays held and the cursor stays inside the follow circle (2.4x).
    """
    i0 = max(int(np.searchsorted(t, o.time, side="left")) - 1, 0)
    i1 = min(int(np.searchsorted(t, o.end_time, side="right")) + 1, len(t))
    times, states = [], []
    tracking = False
    for i in range(i0, i1):
        ti = float(t[i])
        bx, by = o.position_at(ti)
        d = math.hypot(cx[i] - (bx + off), cy[i] - (by + ysign * off))
        if not held[i]:
            tracking = False
        elif tracking:
            tracking = d <= follow_r
        else:
            tracking = d <= radius and ti >= o.time - 1e-6
        times.append(ti)
        states.append(tracking)
    times_a = np.asarray(times)

    def at(ct: float) -> bool:
        k = int(np.searchsorted(times_a, ct, side="right")) - 1
        return bool(states[k]) if 0 <= k < len(states) else False

    return at


def spinner_ccw_rpm(t, x, y, held, start, end) -> float | None:
    """Net counterclockwise RPM (map time) while a key is held; clockwise spinning is negative."""
    m = (t >= start) & (t <= end)
    if m.sum() < 3 or end <= start:
        return None
    ang = np.unwrap(np.arctan2(y[m] - 192.0, x[m] - 256.0))
    d = np.diff(ang) * held[m][1:]
    return float(-d.sum() / (2 * math.pi) / ((end - start) / 60000.0))


def spinner_judgement(spins: float, length_ms: float, od: float) -> tuple[int, int]:
    """osu! stable's spinner rules (SpinnerOsu, as quoted in ppy/osu#24661), in HALF spins:
    rotationRequirement = (int)(length_s * DifficultyRange(OD, 3, 5, 7.5)); a 300 needs strictly
    more half spins than that, a 100 more than requirement - 2, a 50 at least a quarter of it.
    `od` must already include HR/EZ. Returns (requirement in half spins, 300/100/50/0).

    The previous rule (full spins, >= requirement, lazer's floor) was more lenient: short DT/HR
    spinners the AI spun at ~170 RPM scored 300 here and 50 in osu!. Checked against 2,498 real
    replays' in-game counts: the stable rule agrees better (L1 12146 vs 12298)."""
    req = int(length_ms / 1000.0 * difficulty_range(od, 3, 5, 7.5))
    half = int(spins * 2 + 1e-9)
    if req <= 0 or half > req:
        return req, 300
    if half > req - 2:
        return req, 100
    if half >= req * 0.25 and half > 0:
        return req, 50
    return req, 0


def _spinner_rotations(t, x, y, held, start, end) -> float:
    """Full spins counted while a key is held: NET rotation (spinning back cancels progress, as the
    stable disc's velocity does), each frame capped at 0.05 rad/ms (~477 RPM, stable's cap)."""
    m = (t >= start) & (t <= end)
    if m.sum() < 2:
        return 0.0
    ang = np.unwrap(np.arctan2(y[m] - 192.0, x[m] - 256.0))
    d = np.diff(ang) * held[m][1:]
    dt = np.maximum(np.diff(t[m]), 1e-3)
    cap = dt * 0.05
    d = np.clip(d, -cap, cap)
    return float(min(abs(d.sum()), np.abs(d).sum()) / (2 * math.pi))


def path_smoothness(X, Y, keep=None) -> tuple[float | None, float | None, float | None]:
    """(jerk_p50, roughness, reversal) of a uniformly stepped path, using only steps where `keep`
    is true for every sample involved (spinners are left out: a fast spin is a tight circle, which
    reads as maximal "roughness" although it is exactly what the player should do there).

    jerk_p50     median |second difference| of position, px per step^2
    roughness    sum |second difference| / sum |first difference| (shake relative to movement)
    reversal     share of consecutive moving steps (both > 1 px) whose direction flips by > 90 deg
    """
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if len(X) < 8:
        return None, None, None
    keep = np.ones(len(X), bool) if keep is None else np.asarray(keep, bool)
    v = np.stack([np.diff(X), np.diff(Y)], 1)
    a = np.diff(v, axis=0)
    vn = np.hypot(v[:, 0], v[:, 1])
    an = np.hypot(a[:, 0], a[:, 1])
    kv = keep[:-1] & keep[1:]
    ka = kv[:-1] & kv[1:]
    if ka.sum() < 4:
        return None, None, None
    moving = (vn[1:] > 1.0) & (vn[:-1] > 1.0) & ka
    cos = (v[1:] * v[:-1]).sum(1) / np.maximum(vn[1:] * vn[:-1], 1e-9)
    return (float(np.median(an[ka])), float(an[ka].sum() / max(vn[kv].sum(), 1e-9)),
            float((cos[moving] < 0).mean()) if moving.any() else None)


def spinner_mask(t, spinners, before: float = 100.0, after: float = 400.0) -> np.ndarray:
    """True where t is outside every spinner, with margins: players start circling just before a
    spinner and spin down for a few hundred ms after it ends, which is spinning, not shake."""
    keep = np.ones(len(t), bool)
    for s0, s1 in spinners:
        keep &= ~((t >= s0 - before) & (t <= s1 + after))
    return keep


def _smoothness(tt, xx, yy, step: float = 16.0, spinners=()) -> dict:
    """Cursor smoothness on a uniform 16 ms resample (independent of the recording frame rate),
    outside spinners. See path_smoothness."""
    if len(tt) < 8:
        return {"jerk_p50": None, "roughness": None, "reversal": None}
    g = np.arange(tt[0], tt[-1], step)
    X, Y = np.interp(g, tt, xx), np.interp(g, tt, yy)
    j, r, v = path_smoothness(X, Y, spinner_mask(g, spinners))
    return {"jerk_p50": j, "roughness": r, "reversal": v}


def _q(a, p):
    return float(np.percentile(a, p)) if len(a) else None


MOD_SCORE_MULT = {2: 0.5, 1: 0.5, 256: 0.3, 8: 1.06, 16: 1.06, 64: 1.12, 1024: 1.12, 4096: 0.9}


def combo_and_score(bm, results, mods: int) -> tuple[int, int]:
    """osu!stable max combo and approximate ScoreV1 from re-judged results (used for .osr headers
    of generated plays; the game recomputes everything itself when the replay is watched).

    Combo as in stable: each slider element hit adds 1; a missed head, tick or repeat breaks the
    combo, a missed slider END does not (it only withholds its +1).

    Score: every 300/100/50 earns value + max(combo before it - 1, 0) * (value // 25) * multiplier,
    where the multiplier is the map's 1-5 "difficulty stars" (unmodded settings, break time excluded)
    times the mods'; slider elements earn 30 (ticks 10), spinners 100 a spin and 1100 once cleared."""
    objs = bm.objects
    n = lambda v: int(math.floor(v + 0.5))  # noqa: E731
    drain_s = (n(objs[-1].time) - n(objs[0].time) - sum(n(e) - n(b) for b, e in bm.breaks)) // 1000 if objs else 0
    density = min(max(len(objs) / drain_s * 8, 0.0), 16.0) if drain_s > 0 else 16.0
    mult = float(round((bm.hp + bm.cs + bm.od + density) / 38 * 5))
    for bit, m in MOD_SCORE_MULT.items():
        if mods & bit:
            mult *= m
    combo = max_combo = score = 0
    for r in results:
        if not r.reached:
            break
        if r.kind == "slider" and r.slider_detail:
            for kind, ok in r.slider_detail:
                if ok:
                    score += 10 if kind == "t" else 30
                    combo += 1
                    max_combo = max(max_combo, combo)
                elif kind != "e":
                    combo = 0
        if r.kind == "spinner" and r.spins is not None and r.spin_req is not None:
            score += spinner_bonus(r.spins, r.spin_req)
        if r.result == 0:
            combo = 0
            continue
        score += r.result + int(max(combo - 1, 0) * (r.result // 25) * mult)
        if r.kind != "slider":
            combo += 1
            max_combo = max(max_combo, combo)
    return max_combo, int(score)


def spinner_bonus(spins: float, req: int) -> int:
    """Stable's points while spinning: 100 per full spin, and 1100 per full spin once 3 half spins
    past the requirement."""
    pts = 0
    for h in range(1, int(spins * 2 + 1e-9) + 1):
        if h > req + 3 and (h - (req + 3)) % 2 == 0:
            pts += 1100
        elif h > 1 and h % 2 == 0:
            pts += 100
    return pts


def full_combo(results) -> bool:
    """osu!'s "perfect" flag: every object reached, no miss, every slider element hit (a dropped
    slider end keeps the combo going but withholds its +1, so it is not a full combo)."""
    return bool(results) and all(r.reached and r.result > 0 and
                                 (not r.slider_detail or all(ok for _k, ok in r.slider_detail))
                                 for r in results)


def summarize(rep, bm, results, presses, cx, cy, radius, windows) -> dict:
    reached = [r for r in results if r.reached]
    counts = {k: sum(1 for r in reached if r.result == v) for k, v in (("n300", 300), ("n100", 100), ("n50", 50), ("nmiss", 0))}
    # generated plays are wrapped with zero header counts: they have no game-recorded header
    has_header = (rep.n300 + rep.n100 + rep.n50 + rep.nmiss) > 0
    header = {"n300": rep.n300, "n100": rep.n100, "n50": rep.n50, "nmiss": rep.nmiss} if has_header else None
    tot = max(len(reached), 1)
    l1 = sum(abs(counts[k] - header[k]) for k in counts) if has_header else None
    acc_rec = ((300 * counts["n300"] + 100 * counts["n100"] + 50 * counts["n50"]) / (300 * tot)) if reached else 0.0
    offsets = np.asarray([r.offset for r in reached if r.offset is not None and r.result > 0])
    aim = np.asarray([r.aim_err for r in reached if r.aim_err is not None and r.result > 0])

    # kinematics over the active gameplay window
    t = rep.t
    first = bm.start_time - 500
    last_obj = max((r.time for r in reached), default=first)
    m = (t >= first) & (t <= last_obj + 500)
    tt, xx, yy = t[m], cx[m], cy[m]
    dt = np.diff(tt)
    ok = dt > 0
    speed = np.hypot(np.diff(xx), np.diff(yy))[ok] / dt[ok] if len(tt) > 2 else np.zeros(0)
    acc = np.abs(np.diff(speed)) / dt[ok][1:] if len(speed) > 2 else np.zeros(0)
    smooth = _smoothness(tt, xx, yy, spinners=[(o.time, o.end_time) for o in bm.objects if o.is_spinner])

    # tapping
    p_in = [p for p in presses if first <= p[0] <= last_obj + 500]
    keys = [p[3] for p in p_in]
    holds = np.asarray([p[4] for p in p_in])
    intervals = np.diff([p[0] for p in p_in]) if len(p_in) > 1 else np.zeros(0)
    alternation = (sum(1 for a, b in zip(keys, keys[1:]) if a != b) / max(len(keys) - 1, 1)) if keys else None
    key_use = {k: keys.count(k) for k in ("K1", "K2", "M1", "M2") if keys.count(k)}

    miss_reasons: dict[str, int] = {}
    for r in reached:
        if r.result == 0:
            miss_reasons[r.miss_reason or "?"] = miss_reasons.get(r.miss_reason or "?", 0) + 1

    n_obj = len(results)
    max_combo, score_v1 = combo_and_score(bm, results, rep.mods)
    return {
        "judge_version": 1,
        "objects_total": n_obj,
        "objects_reached": len(reached),
        "completion": len(reached) / n_obj if n_obj else 0.0,
        "reconstructed": counts,
        "header": header,
        "agreement": {"l1": l1, "l1_frac": l1 / tot if has_header else None,
                      "miss_diff": counts["nmiss"] - header["nmiss"] if has_header else None,
                      "acc_reconstructed": acc_rec, "acc_header": rep.accuracy if has_header else None,
                      "max_combo_header": rep.max_combo if has_header else None},
        "timing": {"mean": float(offsets.mean()) if len(offsets) else None,
                   "std": float(offsets.std()) if len(offsets) else None,
                   "ur": float(offsets.std() * 10) if len(offsets) else None,
                   "early_frac": float((offsets < 0).mean()) if len(offsets) else None,
                   "p05": _q(offsets, 5), "p95": _q(offsets, 95), "n": int(len(offsets))},
        "aim": {"err_mean": float(aim.mean()) if len(aim) else None, "err_p90": _q(aim, 90),
                "err_norm_mean": float(aim.mean() / radius) if len(aim) else None, "radius": radius},
        "cursor": {"speed_mean": float(speed.mean()) if len(speed) else None, "speed_p50": _q(speed, 50),
                   "speed_p95": _q(speed, 95), "speed_max": float(speed.max()) if len(speed) else None,
                   "accel_p95": _q(acc, 95), "frame_dt_median": _q(dt[ok], 50) if ok.any() else None,
                   **smooth},
        "tapping": {"presses": len(p_in), "hold_mean": float(holds.mean()) if len(holds) else None,
                    "hold_std": float(holds.std()) if len(holds) else None,
                    "interval_p10": _q(intervals, 10), "interval_p50": _q(intervals, 50),
                    "alternation": alternation, "key_use": key_use},
        "misses": miss_reasons,
        "max_combo": max_combo,
        "score_v1": score_v1,
        "perfect": full_combo(results),
        "hit_windows": list(windows),
    }
