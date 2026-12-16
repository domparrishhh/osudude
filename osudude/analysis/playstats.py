"""Per-play statistics of a judged replay (real or generated): per-note results by pattern, stream
recovery, map start, break keys, spinners, map performance (passes, clean hits, misses, slider
breaks, combo, miss streaks, hard sections, score) and how human the cursor and keys look against
the human population (snaps, press vs. cursor, stray presses, mechanical tapping, smoothness).

Used by scripts/diag_skill.py and the performance comparison (ml/perf.py)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

KEY_L, KEY_R = 1 | 4, 2 | 8          # left key (M1/K1) and right key (M2/K2) bits
CATS = ("stream_tight", "stream_spaced", "burst", "jump", "slider_exit", "other")


def _classify(bm, objs, radius):
    """Incoming-transition category per clickable object index (map start / after-break first notes
    are tagged separately)."""
    from osudude.analysis.beatmap_features import SPACED_STREAM_RADII, stream_runs, _beat_len_at
    play = [i for i, o in enumerate(objs) if not o.is_spinner]
    bf, dist = [], []
    for a, b in zip(play, play[1:]):
        bl = _beat_len_at(bm, objs[b].time)
        bf.append((objs[b].time - objs[a].time) / bl if bl > 0 else 99)
        ex, ey = objs[a].end_position
        dist.append(math.hypot(objs[b].x - ex, objs[b].y - ey))
    bf, dist = np.asarray(bf), np.asarray(dist)
    cat = {}
    run_of = {}
    for ri, (s, e) in enumerate(stream_runs(bf)):
        n = e - s + 1
        sp = float(np.mean(dist[s:e]))
        kind = ("stream_spaced" if sp >= SPACED_STREAM_RADII * radius else "stream_tight") if n >= 5 else "burst"
        for k in range(s, e + 1):          # objects play[s] .. play[e]
            cat[play[k]] = kind
            run_of[play[k]] = (ri, k - s, n, kind)
    for k, (a, b) in enumerate(zip(play, play[1:])):
        if b in cat:
            continue
        if objs[a].is_slider:
            cat[b] = "slider_exit"
        elif bf[k] <= 0.51 and dist[k] >= 2.5 * radius:
            cat[b] = "jump"
        else:
            cat[b] = "other"
    if play:
        cat.setdefault(play[0], "other")
    return cat, run_of


def analyse(rep, bm) -> dict:
    """Per-play measurements."""
    from osudude.analysis.judge import analyze, spinner_ccw_rpm
    from osudude.formats.osu import apply_mods_to_difficulty, circle_radius, stack_offset
    res, st = analyze(rep, bm)
    cs, ar, od, hp = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, rep.mods)
    radius = circle_radius(cs)
    hr = bool(rep.mods & 16)
    rate = 1.5 if rep.mods & (64 | 512) else 0.75 if rep.mods & 256 else 1.0
    t = rep.t
    x = rep.x.astype(np.float64)
    y = (384.0 - rep.y.astype(np.float64)) if hr else rep.y.astype(np.float64)   # map space (judge's)
    k = rep.keys.astype(np.int64) & 15
    objs = bm.objects
    ys = -1.0 if hr else 1.0
    pos = [(o.x + stack_offset(cs, o.stack_height), o.y + ys * stack_offset(cs, o.stack_height)) for o in objs]
    w50 = 200 - 10 * od
    cat, run_of = _classify(bm, objs, radius)
    first_play = next((i for i, o in enumerate(objs) if not o.is_spinner), None)
    notes = []
    for i, (o, r) in enumerate(zip(objs, res)):
        if o.is_spinner or not r.reached:
            continue
        ox, oy = pos[i]
        prev_t = objs[i - 1].end_time if i else o.time - 1000
        # arrival: first entry into the circle in the 1 s before the note (after the previous object)
        m = (t >= max(prev_t, o.time - 1000)) & (t <= o.time + w50)
        d = np.hypot(x[m] - ox, y[m] - oy)
        tm = t[m]
        inside = d <= radius
        arrive = float(o.time - tm[np.argmax(inside)]) if inside.any() else None
        # left the circle again after arriving and before the press/obj time (overshoot/correction)
        press_t = o.time + r.offset if r.offset is not None else o.time
        overshoot = None
        if inside.any():
            j0 = int(np.argmax(inside))
            seg = inside[j0:][tm[j0:] <= press_t]
            overshoot = bool((~seg).any())
        # key state through the hit window: a hold covering the whole window = no fresh press possible
        mw = (t >= o.time - w50) & (t <= o.time + w50)
        held_through = bool(mw.any() and (k[mw] != 0).all())
        aim_r = r.aim_err / radius if r.aim_err is not None else None
        is_first = i == first_play
        gap = o.time - objs[i - 1].end_time if i else 1e9
        notes.append({
            "i": i, "cat": cat.get(i, "other"), "res": r.result, "reason": r.miss_reason,
            "off": r.offset if (r.offset is not None and r.result > 0) else None, "aim_r": aim_r,
            "margin": (1.0 - aim_r) if aim_r is not None else None, "arrive": arrive,
            "overshoot": overshoot, "held_through": held_through,
            "start": "first" if is_first else ("early" if first_play is not None and 0 < sum(
                1 for jj in range(first_play, i) if not objs[jj].is_spinner) < 5 else None),
            "after_break": gap >= 4000 and not is_first,
            # the first note after a spinner (15 Dec 2026: r079 88-89% 300s there, top players 97%)
            "after_spinner": bool(i and objs[i - 1].is_spinner),
            "first_dist_centre": math.hypot(ox - 256, oy - 192) if is_first else None,
            "run": run_of.get(i),
            "dt_prev": float(o.time - objs[i - 1].time) if i else None,
        })
    # stream recovery: per stream (>= 5 notes), notes from the first miss until two hits in a row
    streams = defaultdict(list)
    for n in notes:
        if n["run"] and n["run"][3] in ("stream_tight", "stream_spaced"):
            streams[n["run"][0]].append(n)
    rec = []
    for _ri, ns in streams.items():
        ns.sort(key=lambda n: n["run"][1])
        res_ = [n["res"] for n in ns]
        if 0 not in res_:
            rec.append({"kind": ns[0]["run"][3], "len": len(ns), "error": False})
            continue
        f = res_.index(0)
        after = res_[f + 1:]
        recover = next((j + 1 for j in range(len(after) - 1) if after[j] > 0 and after[j + 1] > 0), None)
        run_miss, best = 0, 0
        for v in res_:
            run_miss = run_miss + 1 if v == 0 else 0
            best = max(best, run_miss)
        rec.append({"kind": ns[0]["run"][3], "len": len(ns), "error": True, "first_err_pos": f,
                    "recover_notes": recover, "max_consec_miss": best, "misses": res_.count(0)})
    # break keys: per long gap, the longest uninterrupted hold of each key and the fresh press
    brk = []
    for i in range(1, len(objs)):
        if objs[i].time - objs[i - 1].end_time < 4000 or not res[i].reached:
            continue
        a, b = objs[i - 1].end_time + 300, objs[i].time - 400
        mb = (t >= a) & (t <= b)
        out = {"len": objs[i].time - objs[i - 1].end_time, "first_res": res[i].result}
        for name, bit in (("L", KEY_L), ("R", KEY_R)):
            h = (k[mb] & bit) != 0
            longest, run_, tt = 0.0, None, t[mb]
            for j in range(len(h)):
                if h[j] and run_ is None:
                    run_ = tt[j]
                if (not h[j] or j == len(h) - 1) and run_ is not None:
                    longest = max(longest, float(tt[j] - run_))
                    run_ = None
            out[f"hold_{name}_max"] = longest
            out[f"held_{name}_share"] = float(h.mean()) if len(h) else 0.0
            j4 = min(int(np.searchsorted(t, objs[i].time - 400)), len(t) - 1)
            out[f"down_{name}_at_-400"] = bool(k[j4] & bit)
        mw = (t >= objs[i].time - w50) & (t <= objs[i].time + w50)
        prev = np.concatenate([[0], k[:-1]])
        out["fresh_press"] = bool(((k & ~prev)[mw] != 0).any())
        brk.append(out)
    # spinners: signed on-screen RPM (CCW > 0), real time
    spins = []
    for o, r in zip(objs, res):
        if not o.is_spinner or not r.reached:
            continue
        held = k != 0
        rpm = spinner_ccw_rpm(t, x, y, held, o.time, o.end_time)
        if rpm is None:
            continue
        if hr:
            rpm = -rpm               # map space mirrors handedness: undo, so + = CCW on screen
        # startup: time until the first 250 ms window at >= 300 real-time RPM
        start_ms = None
        for s0 in np.arange(o.time, o.end_time - 250, 50):
            v = spinner_ccw_rpm(t, x, y, held, s0, s0 + 250)
            if v is not None and abs(v) * rate >= 300:
                start_ms = float(s0 - o.time) / rate        # real time, like len_ms and rpm
                break
        sm = (t >= o.time + 300) & (t <= o.end_time - 50)          # once it is going
        spins.append({"radius": float(np.median(np.hypot(x[sm] - 256, y[sm] - 192))) if sm.sum() >= 8 else None,
                      "rpm_real": rpm * rate, "len_ms": (o.end_time - o.time) / rate, "res": r.result,
                      "startup_ms": start_ms})
    # long holds during active play (outside breaks >= 4 s and spinners): a key down for > 1 s while
    # the other key keeps tapping (the user binds K1 to "I"; K1 = left bit 1|4, K2 = right bit 2|8)
    quiet = np.zeros(len(t), bool)
    for i in range(1, len(objs)):
        if objs[i].time - objs[i - 1].end_time >= 4000:
            quiet |= (t > objs[i - 1].end_time) & (t < objs[i].time)
    for o in objs:
        if o.is_spinner:
            quiet |= (t >= o.time - 100) & (t <= o.end_time + 400)
    play_ms = float(np.sum(np.diff(t)[~quiet[1:]])) if len(t) > 1 else 0.0
    prev = np.concatenate([[0], k[:-1]])
    long_holds = {}
    for name, bit, other in (("K1", KEY_L, KEY_R), ("K2", KEY_R, KEY_L)):
        down = (k & bit) != 0
        other_press = ((k & ~prev) & other) != 0
        n_long, j = 0, 0
        while j < len(t):
            if down[j] and not quiet[j]:
                j0 = j
                while j < len(t) and down[j]:
                    j += 1
                if t[min(j, len(t) - 1)] - t[j0] > 1000 and other_press[j0:j].sum() >= 2:
                    n_long += 1
            else:
                j += 1
        long_holds[name] = n_long
    perf = performance(bm, res, st, rep.mods)
    feel = feel_stats(t, x, y, k, objs, res, pos, radius, quiet)
    if feel:
        feel["fast_repeat"] = fast_repeat(t, k, 1.5 if rep.mods & (64 | 512) else 0.75 if rep.mods & 256 else 1.0)
    return {"notes": notes, "streams": rec, "breaks": brk, "spinners": spins, "mods": int(rep.mods),
            "long_holds": long_holds, "play_ms": play_ms,
            "acc": st["agreement"]["acc_reconstructed"], "perf": perf, "feel": feel}


NF = 1


def map_max_combo(objs) -> int:
    """Maximum combo of a map: 1 per circle and spinner, 1 per slider element (head, ticks, repeats,
    end) -- the same elements the judge checks."""
    n = 0
    for o in objs:
        n += (2 + len(o.tick_times) + max(o.repeats - 1, 0)) if o.is_slider else 1
    return n


def performance(bm, res, st, mods: int) -> dict:
    """How well the map was played, measured separately so one number cannot hide another:
    passed (health bar; None with No Fail: those plays never fail), clean hits (300 share), misses
    and slider breaks per object, max combo as a share of the map's, the longest run of misses and
    the number of miss clusters (>= 3 misses within 3 s), the hardest sections' results, score."""
    from .hp import simulate
    reached = [r for r in res if r.reached]
    n = max(len(reached), 1)
    hp = simulate(bm, res, mods)
    # slider breaks: sliders that broke the combo -- a missed head, tick or repeat. A missed head used
    # to be left out as "a miss already", but a slider recovered after it scores a 100, not a miss,
    # so those combo breaks showed up nowhere
    breaks = sum(1 for r in reached if r.slider_detail and any(not ok for kd, ok in r.slider_detail if kd != "e"))
    heads = sum(1 for r in reached if r.slider_detail and not r.slider_detail[0][1])
    end_drops = sum(1 for r in reached if r.slider_detail and not r.slider_detail[-1][1])
    sliders = max(sum(1 for r in reached if r.kind == "slider"), 1)
    streak = best = 0
    for r in reached:
        streak = streak + 1 if r.result == 0 else 0
        best = max(best, streak)
    mt = np.asarray([r.time for r in reached if r.result == 0])
    clusters, i = 0, 0
    while i < len(mt):
        j = int(np.searchsorted(mt, mt[i] + 3000))
        if j - i >= 3:
            clusters += 1
            i = j
        else:
            i += 1
    objs = bm.objects
    hard_idx = hard_objects(bm)
    hard = [res[i] for i in sorted(hard_idx) if res[i].reached]
    return {**_perf_dict(bm, res, st, mods, hp, objs, reached, n, breaks, end_drops, sliders, best, clusters, hard),
            "slider_head_miss": heads / sliders}


def hard_objects(bm) -> set:
    """Indices of objects in a map's hardest sections: 4 s windows (every 2 s) in the top 20% by
    objects per second times (mean spacing + 20 px)."""
    objs = bm.objects
    ot = np.asarray([o.time for o in objs])
    hard_idx = set()
    if len(objs) > 8:
        starts = np.arange(ot[0], ot[-1], 2000.0)
        scores = []
        for s0 in starts:
            ii = np.nonzero((ot >= s0) & (ot < s0 + 4000))[0]
            if len(ii) < 4:
                scores.append(0.0)
                continue
            sp = np.mean([math.hypot(objs[b].x - objs[a].end_position[0], objs[b].y - objs[a].end_position[1])
                          for a, b in zip(ii[:-1], ii[1:])])
            scores.append(len(ii) / 4.0 * (sp + 20.0))
        scores = np.asarray(scores)
        if (scores > 0).any():
            cut = np.quantile(scores[scores > 0], 0.8)
            for s0, sc in zip(starts, scores):
                if sc >= cut and sc > 0:
                    hard_idx.update(np.nonzero((ot >= s0) & (ot < s0 + 4000))[0].tolist())
    return hard_idx


def _perf_dict(bm, res, st, mods, hp, objs, reached, n, breaks, end_drops, sliders, best, clusters, hard):
    return {"passed": None if mods & NF else (not hp["failed"]),
            "fail_frac": (sum(1 for o in objs if o.time <= hp["fail_time"]) / len(objs)) if hp["failed"] else None,
            "n": len(reached), "c300": sum(r.result == 300 for r in reached) / n,
            "miss": sum(r.result == 0 for r in reached) / n,
            "slider_breaks": breaks / sliders, "slider_end_drops": end_drops / sliders,
            "combo_frac": st["max_combo"] / max(map_max_combo(objs), 1),
            "miss_streak": best, "miss_clusters": clusters,
            "hard_n": len(hard), "hard_miss": (sum(r.result == 0 for r in hard) / len(hard)) if hard else None,
            "hard_300": (sum(r.result == 300 for r in hard) / len(hard)) if hard else None,
            "score": st.get("score_v1"), "acc": st["agreement"]["acc_reconstructed"]}


def feel_stats(t, x, y, k, objs, res, pos, radius, quiet) -> dict:
    """How human the cursor and keys look, as numbers that can be compared with the human population
    (not with one player): a fast, precise play is fine; snapping and mechanical tapping are not.
      snap_rate      share of 16 ms steps where the cursor jumps > 4x faster than both neighbouring
                     steps and > 40 px (a teleport, not a fast flick: flicks accelerate and brake)
      press_speed    cursor speed at the press over its peak speed in the 150 ms before it (median;
                     people brake into the circle, a script presses at full speed)
      stray_presses  presses per minute of play not near any object (> 3 radii or > 300 ms away)
      hold_cv        spread of tap lengths under 1 s ((p75 - p25) / median; ~0 = mechanical)
      ur             unstable rate of hits (very low = mechanical)
      roughness, reversal   cursor shake and direction flips (16 ms resample, outside spinners)
      arrive_p50     ms the cursor is inside the circle before the note (approach)
      depart_p50     ms after the note until the cursor leaves the circle (exit)
      rough_worst    roughness of the roughest 5% of 3 s windows of active play (short stretches where
                     the cursor jitters or sweeps in straight lines with sharp corners hide in the
                     play-level average; seen on a map above r042/r045's level)
      off_field      share of active play with the cursor outside the playfield (+20 px margin)
      lost_rate      share of notes where, halfway through the approach (<= 100 ms before), the
                     cursor is > 3 radii off the route from the previous object (a lost
                     cursor: seen in r042/r045 on a map above their level, where the snap check
                     and smoothness stayed quiet)"""
    from .judge import path_smoothness
    if len(t) < 16:
        return {}
    g = np.arange(t[0], t[-1], 16.0)
    X, Y = np.interp(g, t, x), np.interp(g, t, y)
    act = np.interp(g, t, (~quiet).astype(float)) > 0.5
    v = np.hypot(np.diff(X), np.diff(Y))
    snaps = 0
    if len(v) > 2:
        mid = v[1:-1]
        snaps = int(((mid > 40) & (mid > 4 * v[:-2]) & (mid > 4 * v[2:]) & act[1:-2]).sum())
    keep = act.copy()
    _j, rough, rev = path_smoothness(X, Y, keep)
    press_sp, arrive, depart, offs = [], [], [], []
    for i, (o, r) in enumerate(zip(objs, res)):
        if o.is_spinner or not r.reached or r.result <= 0 or r.offset is None:
            continue
        offs.append(r.offset)
        pt = o.time + r.offset
        gi = int(np.searchsorted(g, pt))
        if 10 <= gi < len(v):
            peak = float(v[gi - 10:gi].max())
            if peak > 2:
                press_sp.append(float(v[gi - 1]) / peak)
        ox, oy = pos[i]
        m = (g >= o.time - 600) & (g <= o.time + 400)
        d = np.hypot(X[m] - ox, Y[m] - oy) <= radius
        gm = g[m]
        if d.any():
            arrive.append(float(o.time - gm[np.argmax(d)]))
            after = (gm > o.time) & ~d
            if after.any() and r.kind == "circle":
                depart.append(float(gm[np.argmax(after)] - o.time))
    prev = np.concatenate([[0], k[:-1]])
    rise = np.nonzero(((k & ~prev) & 15) != 0)[0]
    stray = 0
    ot = np.asarray([o.time for o in objs])
    for j in rise:
        if quiet[j]:
            continue
        near = np.nonzero(np.abs(ot - t[j]) <= 300)[0]
        if not any(math.hypot(x[j] - pos[i][0], y[j] - pos[i][1]) <= 3 * radius for i in near):
            stray += 1
    holds = []
    for j in rise:
        nb = k[j] & ~prev[j]          # the key(s) that went down here (another may already be held)
        jj = j + 1
        while jj < len(k) and k[jj] & nb:
            jj += 1
        holds.append(float(t[min(jj, len(t) - 1)] - t[j]))
    play_min = max(act.sum() * 16.0 / 60000.0, 1e-6)
    wr = []
    for w0 in range(0, len(g) - 188, 94):          # 3 s windows every 1.5 s
        if act[w0:w0 + 188].mean() > 0.8:
            _jj, rw, _vv = path_smoothness(X[w0:w0 + 188], Y[w0:w0 + 188], keep[w0:w0 + 188])
            if rw is not None:
                wr.append(rw)
    off = ((X < -20) | (X > 532) | (Y < -20) | (Y > 404)) & act
    lost, n_lost = 0, 0
    for i, (o, r) in enumerate(zip(objs, res)):
        if o.is_spinner or not r.reached or i == 0 or objs[i - 1].is_spinner:
            continue
        # halfway through the approach (at most 100 ms before the note): distance from the route
        # between the previous object's end and this note
        gap = o.time - objs[i - 1].end_time
        if gap <= 0 or gap > 1500:
            continue
        gi = int(np.searchsorted(g, o.time - min(100.0, gap / 2)))
        if not 0 <= gi < len(g):
            continue
        # previous object's end, with the same stack offset (and HR sign) as pos
        ax_ = objs[i - 1].end_position[0] + (pos[i - 1][0] - objs[i - 1].x)
        ay_ = objs[i - 1].end_position[1] + (pos[i - 1][1] - objs[i - 1].y)
        bx_, by_ = pos[i]
        vx, vy = bx_ - ax_, by_ - ay_
        L2 = vx * vx + vy * vy
        u = 0.0 if L2 < 1e-9 else min(max(((X[gi] - ax_) * vx + (Y[gi] - ay_) * vy) / L2, 0.0), 1.0)
        n_lost += 1
        lost += math.hypot(X[gi] - (ax_ + u * vx), Y[gi] - (ay_ + u * vy)) > 3 * radius
    hl = np.asarray(holds)
    return {"snap_rate": snaps / max(int(act.sum()), 1),
            "press_speed": float(np.median(press_sp)) if press_sp else None,
            "stray_presses": stray / play_min,
            # tapping spread over ordinary taps (< 1 s): (p75 - p25) / median; ~0 = mechanical
            "hold_cv": (float((np.percentile(hl[hl < 1000], 75) - np.percentile(hl[hl < 1000], 25))
                              / max(np.median(hl[hl < 1000]), 1e-6)) if (hl < 1000).sum() > 5 else None),
            "ur": float(np.std(offs) * 10) if len(offs) > 5 else None,
            "roughness": rough, "reversal": rev,
            "arrive_p50": float(np.median(arrive)) if arrive else None,
            "depart_p50": float(np.median(depart)) if depart else None,
            "off_field": float(off.sum() / max(int(act.sum()), 1)),
            "rough_worst": float(np.percentile(wr, 95)) if len(wr) >= 5 else None,
            "lost_rate": lost / max(n_lost, 1) if n_lost else None}


FEEL_KEYS = ("snap_rate", "press_speed", "stray_presses", "hold_cv", "ur", "roughness", "reversal",
             "arrive_p50", "depart_p50", "off_field", "lost_rate", "rough_worst", "fast_repeat")


def fast_repeat(t, k, rate: float, under: float = 100.0) -> float | None:
    """Share of presses less than `under` ms (real time) after the one before that reuse the same finger.
    Top-1000 players: 3% (6% under 110 ms); they alternate. r062 reached 98% on one DT map."""
    k = np.asarray(k, int)
    down = np.stack([(k & 5) > 0, (k & 10) > 0], 1)
    i, f = np.nonzero(down & ~np.vstack([[False, False], down[:-1]]))
    if len(i) < 2:
        return None
    gap = np.diff(np.asarray(t, float)[i]) / rate
    fast = (gap < under) & (gap > 0)
    return float((f[1:] == f[:-1])[fast].mean()) if fast.sum() >= 10 else None


