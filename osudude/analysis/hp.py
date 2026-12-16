"""osu!stable's health bar, used to decide whether a generated play would have failed.

The rules are the game's own: osu! picks each map's drain by simulating a perfect play and lowering
the drain (and raising the gains) until health stays above thresholds set by the map's HP value.
`calibrate` repeats that search, `simulate` then plays the judged results through it. Nothing is
fitted; scripts/validate_judge.py measures it against the health graphs and outcomes osu! wrote into
real replays.

Amounts are fractions of the full bar (the game uses 0..200).
"""
from __future__ import annotations

from functools import lru_cache

from ..formats.osu import Beatmap, apply_mods_to_difficulty, difficulty_range, preempt_ms

NF, RELAX, AUTOPILOT = 1, 128, 8192

GAIN = {300: 6 / 200, 100: 2.2 / 200, 50: 0.4 / 200}
TICK, REPEAT, SPIN, SPIN_BONUS = 3 / 200, 4 / 200, 1.7 / 200, 2 / 200   # REPEAT: also slider heads and ends
GEKI, KATU, MU = 14 / 200, 10 / 200, 6 / 200      # end of a colour combo: all 300s / no 50 or miss / otherwise


def miss_cost(hp_set: float) -> float:
    return difficulty_range(hp_set, 6, 25, 40) / 200


def element_miss_cost(hp_set: float) -> float:
    """A missed slider head, tick, repeat or end."""
    return difficulty_range(hp_set, 4, 15, 28) / 200


def _breaks(bm: Beatmap):
    return sorted((s, e) for s, e in bm.breaks if e > s)


def _calibration_input(bm: Beatmap, mods: int):
    _cs, ar, _od, hp = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)
    objs = bm.objects
    br = _breaks(bm)
    rows, last, bi = [], objs[0].time - preempt_ms(ar), 0
    for i, o in enumerate(objs):
        gap = o.time - last
        while bi < len(br) and br[bi][1] <= o.time:
            if br[bi][0] >= last:       # no drain from the last object's end to the end of the break
                gap -= (br[bi][1] - br[bi][0]) if bm.format_version < 8 else (br[bi][1] - last)
            bi += 1
        inner = 0.0
        if o.is_slider:
            inner = len(o.tick_times) * TICK + (o.repeats + 1) * REPEAT
        elif o.is_spinner:
            inner = int((o.end_time - o.time) / 1000 * 5) * SPIN
        rows.append((max(gap, 0.0), o.end_time - o.time, inner, i + 1 == len(objs) or objs[i + 1].new_combo))
        last = o.end_time
    return hp, tuple(rows)


@lru_cache(maxsize=256)
def _search(hp_set: float, rows: tuple) -> tuple[float, float, float]:
    low_ever = difficulty_range(hp_set, 195, 160, 60) / 200
    low_combo = difficulty_range(hp_set, 198, 170, 80) / 200
    low_end = difficulty_range(hp_set, 198, 180, 80) / 200
    recover = difficulty_range(hp_set, 8, 4, 0) / 200
    drop, normal, combo_end = 0.05 / 200, 1.0, 1.0
    for _ in range(2000):
        hp = over = 1.0
        low_combos, ok = 0, True
        for gap, length, inner, last in rows:
            hp = max(hp - drop * gap, 0.0)
            over -= drop * gap
            if hp <= low_ever:
                drop, ok = drop * 0.96, False
                break
            d = drop * length
            kill = max(0.0, d - hp)
            hp = max(hp - d, 0.0)
            over -= d
            g = normal * inner
            hp, over = min(hp + g, 1.0), over + g
            if kill > 0 and hp - kill <= low_ever:
                drop, ok = drop * 0.96, False
                break
            g = normal * GAIN[300] + (combo_end * GEKI if last else 0.0)
            hp, over = min(hp + g, 1.0), over + g
            if last and hp < low_combo:
                low_combos += 1
                if low_combos > 2:
                    combo_end *= 1.07
                    normal *= 1.03
                    ok = False
                    break
        if ok and hp < low_end:
            ok = False
            drop *= 0.94
            combo_end *= 1.01
            normal *= 1.01
        if ok and (over - 1.0) / len(rows) < recover:
            ok = False
            drop *= 0.96
            combo_end *= 1.02
            normal *= 1.01
        if ok:
            break
    return drop, normal, combo_end


def calibrate(bm: Beatmap, mods: int) -> tuple[float, float, float]:
    """(drain per ms, multiplier of ordinary gains, multiplier of combo-end gains) for a map."""
    return _search(*_calibration_input(bm, mods))


def parse_life_bar(s: str) -> list[tuple[float, float]]:
    out = []
    for part in (s or "").split(","):
        if "|" in part:
            a, b = part.split("|", 1)
            try:
                out.append((float(a), float(b)))
            except ValueError:
                pass
    return out


def break_spans(bm: Beatmap) -> list[tuple[float, float]]:
    """Stretches without drain: from the last note before a break (older formats: from the break's
    start) until the first note after it -- not just until the break ends, as real health graphs show."""
    objs, out = bm.objects, []
    for s, e in _breaks(bm):
        prev = max((o.end_time for o in objs if o.end_time <= s + 1), default=s)
        nxt = min((o.time for o in objs if o.time >= e - 1), default=e)
        out.append((prev if bm.format_version >= 8 else s, max(nxt, e)))
    return out


def health_events(bm: Beatmap, results, mods: int) -> list[tuple[float, float]]:
    """(time, change in health) of every judgement, in time order."""
    hp_set = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)[3]
    _drop, normal, combo_end = calibrate(bm, mods)
    miss, emiss = miss_cost(hp_set), element_miss_cost(hp_set)
    ev, worst = [], 300
    objs = bm.objects
    for i, (o, r) in enumerate(zip(objs, results)):
        if not r.reached:
            break
        if o.is_slider and r.slider_detail:
            mids = sorted([(t, TICK) for t in o.tick_times]
                          + [(o.time + k * o.span_duration, REPEAT) for k in range(1, o.repeats)])
            at = [(o.time, REPEAT)] + mids + [(o.end_time, REPEAT)]
            for (t, g), (_k, hit) in zip(at, r.slider_detail):
                ev.append((t, normal * g if hit else -emiss))
        elif o.is_spinner and r.spins:
            half = int(r.spins * 2 + 1e-9)             # paid per half spin, a little more once cleared
            for k in range(2, half + 1):
                bonus = r.spin_req is not None and k > r.spin_req + 3 and (k - r.spin_req - 3) % 2 == 0
                ev.append((o.time + (o.end_time - o.time) * k / half, normal * (SPIN_BONUS if bonus else SPIN)))
        d = normal * GAIN[r.result] if r.result > 0 else -miss
        worst = min(worst, r.result)
        if i + 1 == len(objs) or objs[i + 1].new_combo:
            if r.result > 0:
                d += combo_end * (GEKI if worst == 300 else KATU if worst == 100 else MU)
            worst = 300
        ev.append((o.time if o.is_circle else o.end_time, d))
    ev.sort(key=lambda e: e[0])
    return ev


def simulate(bm: Beatmap, results, mods: int) -> dict:
    """results: judge.ObjResult list for bm.objects. Returns failed, fail_time, graph[(t, hp)]."""
    drain = calibrate(bm, mods)[0]
    objs = bm.objects
    quiet = break_spans(bm)

    def drain_time(t0: float, t1: float) -> float:
        span = max(t1 - t0, 0.0)
        for s, e in quiet:
            span -= max(min(t1, e) - max(t0, s), 0.0)
        return max(span, 0.0)

    hp, t_prev = 1.0, objs[0].time          # nothing drains before the first note either
    graph = [(t_prev, hp)]
    can_fail = not (mods & (NF | RELAX | AUTOPILOT))
    for t, d in health_events(bm, results, mods):
        loss = drain * drain_time(t_prev, t)
        if hp - loss <= 0 and can_fail:
            fail_t = t_prev + hp / max(loss, 1e-12) * (t - t_prev)      # the bar empties between notes
            graph.append((fail_t, 0.0))
            return {"failed": True, "fail_time": fail_t, "graph": graph}
        hp = min(max(hp - loss, 0.0) + d, 1.0)
        if hp <= 0:
            if can_fail:
                graph.append((t, 0.0))
                return {"failed": True, "fail_time": t, "graph": graph}
            hp = 0.0
        graph.append((t, hp))
        t_prev = t
    return {"failed": False, "fail_time": None, "graph": graph}


def hp_at(graph, t: float) -> float:
    """Step-interpolate a simulated graph at time t."""
    last = graph[0][1]
    for gt, gh in graph:
        if gt > t:
            break
        last = gh
    return last


def life_bar_string(graph, step_ms: float = 2000.0) -> str:
    """osu!-style life graph: 'time|hp' every ~2 s plus the final point."""
    if not graph:
        return ""
    t0, t1 = graph[0][0], graph[-1][0]
    pts, t = [], t0
    while t < t1:
        pts.append((t, hp_at(graph, t)))
        t += step_ms
    pts.append(graph[-1])
    return ",".join(f"{int(tt)}|{round(hh, 2):g}" for tt, hh in pts) + ","
