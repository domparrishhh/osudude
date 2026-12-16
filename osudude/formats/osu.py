"""osu!standard .osu beatmap parser with slider path evaluation and stable-style stacking.

Only game mode 0 is accepted. Converted beatmaps cannot exist as .osu files of mode 0 (converts
are generated client-side from mode-0 maps for other rulesets), so rejecting Mode != 0 filters
out every other ruleset.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np


class BeatmapParseError(ValueError):
    pass


class NotStandardError(BeatmapParseError):
    pass


CIRCLE, SLIDER, SPINNER = 1, 2, 8
# Guards against pathological ("Aspire"-style) maps with absurd slider values.
MAX_CURVE_STEPS = 4000
MAX_TICKS_PER_SLIDER = 5000
MAX_CONTROL_POINTS = 2000
PLAYFIELD_W, PLAYFIELD_H = 512, 384


@dataclass
class TimingPoint:
    time: float
    beat_length: float
    meter: int
    uninherited: bool


@dataclass
class HitObject:
    kind: int            # CIRCLE / SLIDER / SPINNER
    x: float
    y: float
    time: float
    end_time: float
    new_combo: bool
    # slider-only
    curve_type: str = ""
    control_points: list[tuple[float, float]] = field(default_factory=list)
    repeats: int = 1           # number of spans ("slides")
    pixel_length: float = 0.0
    path: np.ndarray | None = field(default=None, repr=False)  # (N,2) sampled path, length-normalized
    span_duration: float = 0.0
    tick_times: list[float] = field(default_factory=list)
    beat_length: float = 0.0
    velocity: float = 0.0      # osu!px per ms
    stack_height: int = 0

    @property
    def is_circle(self):
        return self.kind == CIRCLE

    @property
    def is_slider(self):
        return self.kind == SLIDER

    @property
    def is_spinner(self):
        return self.kind == SPINNER

    def position_at(self, t: float) -> tuple[float, float]:
        """Unstacked ball position for sliders at map time t (clamped)."""
        if not self.is_slider or self.path is None or self.span_duration <= 0:
            return self.x, self.y
        p = (t - self.time) / self.span_duration
        p = min(max(p, 0.0), float(self.repeats))
        span = int(p) if p < self.repeats else self.repeats - 1
        frac = p - span
        if span % 2 == 1:
            frac = 1.0 - frac
        return _path_at(self.path, frac)

    @property
    def end_position(self) -> tuple[float, float]:
        if not self.is_slider:
            return self.x, self.y
        return self.position_at(self.end_time)


@dataclass
class Beatmap:
    md5: str
    format_version: int
    mode: int
    title: str = ""
    artist: str = ""
    creator: str = ""
    version: str = ""
    beatmap_id: int | None = None
    beatmapset_id: int | None = None
    hp: float = 5.0
    cs: float = 5.0
    od: float = 5.0
    ar: float = 5.0
    slider_multiplier: float = 1.4
    slider_tick_rate: float = 1.0
    stack_leniency: float = 0.7
    timing_points: list[TimingPoint] = field(default_factory=list, repr=False)
    objects: list[HitObject] = field(default_factory=list, repr=False)
    breaks: list[tuple[float, float]] = field(default_factory=list, repr=False)
    abnormal: bool = False   # pathological values detected; excluded from training by default

    @property
    def n_circles(self):
        return sum(o.is_circle for o in self.objects)

    @property
    def n_sliders(self):
        return sum(o.is_slider for o in self.objects)

    @property
    def n_spinners(self):
        return sum(o.is_spinner for o in self.objects)

    @property
    def start_time(self) -> float:
        return self.objects[0].time if self.objects else 0.0

    @property
    def end_time(self) -> float:
        return max((o.end_time for o in self.objects), default=0.0)

    def bpm_stats(self) -> tuple[float, float, float]:
        """(main, min, max) BPM; main is the BPM held for the longest time."""
        unin = [tp for tp in self.timing_points if tp.uninherited and tp.beat_length > 0]
        if not unin:
            return 0.0, 0.0, 0.0
        end = self.end_time
        durations: dict[float, float] = {}
        for i, tp in enumerate(unin):
            nxt = unin[i + 1].time if i + 1 < len(unin) else max(end, tp.time)
            d = max(nxt - tp.time, 0.0)
            if i == 0:
                d += max(tp.time - self.start_time, 0)
            durations[tp.beat_length] = durations.get(tp.beat_length, 0.0) + d
        main_bl = max(durations, key=durations.get)
        bpms = [60000 / tp.beat_length for tp in unin]
        return 60000 / main_bl, min(bpms), max(bpms)


# ---------------------------------------------------------------------------------------------
# Difficulty helpers (stable formulas)

def difficulty_range(d: float, lo: float, mid: float, hi: float) -> float:
    if d > 5:
        return mid + (hi - mid) * (d - 5) / 5
    if d < 5:
        return mid - (mid - lo) * (5 - d) / 5
    return mid


def preempt_ms(ar: float) -> float:
    return difficulty_range(ar, 1800, 1200, 450)


def circle_radius(cs: float) -> float:
    return 54.4 - 4.48 * cs


def hit_windows(od: float) -> tuple[float, float, float]:
    """(300, 100, 50) half-windows in ms."""
    return 80 - 6 * od, 140 - 8 * od, 200 - 10 * od


def apply_mods_to_difficulty(cs, ar, od, hp, mods: int):
    if mods & 16:  # HR
        cs = min(cs * 1.3, 10)
        ar = min(ar * 1.4, 10)
        od = min(od * 1.4, 10)
        hp = min(hp * 1.4, 10)
    if mods & 2:  # EZ
        cs, ar, od, hp = cs * 0.5, ar * 0.5, od * 0.5, hp * 0.5
    return cs, ar, od, hp


# ---------------------------------------------------------------------------------------------
# Curves

def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _bezier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    n = len(points)
    if n == 1:
        return list(points)
    if n == 2:
        return list(points)
    poly_len = sum(_dist(points[i], points[i + 1]) for i in range(n - 1))
    steps = min(max(int(poly_len / 2.5), 8), MAX_CURVE_STEPS)
    pts = np.asarray(points, dtype=np.float64)
    out = []
    for s in range(steps + 1):
        t = s / steps
        p = pts.copy()
        for k in range(1, n):
            p[: n - k] = (1 - t) * p[: n - k] + t * p[1 : n - k + 1]
        out.append((p[0, 0], p[0, 1]))
    return out


def _catmull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    n = len(points)
    for i in range(n - 1):
        v1 = points[i - 1] if i > 0 else points[i]
        v2 = points[i]
        v3 = points[i + 1]
        v4 = points[i + 2] if i + 2 < n else (2 * v3[0] - v2[0], 2 * v3[1] - v2[1])
        for s in range(50):
            t = s / 50
            t2, t3 = t * t, t * t * t
            x = 0.5 * (2 * v2[0] + (-v1[0] + v3[0]) * t + (2 * v1[0] - 5 * v2[0] + 4 * v3[0] - v4[0]) * t2
                       + (-v1[0] + 3 * v2[0] - 3 * v3[0] + v4[0]) * t3)
            y = 0.5 * (2 * v2[1] + (-v1[1] + v3[1]) * t + (2 * v1[1] - 5 * v2[1] + 4 * v3[1] - v4[1]) * t2
                       + (-v1[1] + 3 * v2[1] - 3 * v3[1] + v4[1]) * t3)
            out.append((x, y))
    out.append(points[-1])
    return out


def _perfect(points) -> list[tuple[float, float]] | None:
    a, b, c = points
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-6:
        return None  # collinear
    a2, b2, c2 = a[0] ** 2 + a[1] ** 2, b[0] ** 2 + b[1] ** 2, c[0] ** 2 + c[1] ** 2
    cx = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d
    cy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d
    r = math.hypot(a[0] - cx, a[1] - cy)
    t0 = math.atan2(a[1] - cy, a[0] - cx)
    t2 = math.atan2(c[1] - cy, c[0] - cx)
    t1 = math.atan2(b[1] - cy, b[0] - cx)
    # choose direction so that b lies on the arc
    def norm(t):
        while t < t0:
            t += 2 * math.pi
        while t >= t0 + 2 * math.pi:
            t -= 2 * math.pi
        return t
    t1n, t2n = norm(t1), norm(t2)
    if t1n > t2n:
        t2n -= 2 * math.pi
    span = t2n - t0
    steps = min(max(int(abs(span) * r / 2.5), 8), MAX_CURVE_STEPS)
    return [(cx + r * math.cos(t0 + span * s / steps), cy + r * math.sin(t0 + span * s / steps))
            for s in range(steps + 1)]


def build_slider_path(curve_type: str, pts: list[tuple[float, float]], pixel_length: float) -> np.ndarray:
    """Return an (N,2) polyline exactly `pixel_length` long (or the natural length if 0)."""
    raw: list[tuple[float, float]]
    if len(pts) < 2:
        raw = [pts[0], pts[0]]
    elif curve_type == "L":
        raw = list(pts)
    elif curve_type == "P" and len(pts) == 3:
        raw = _perfect(pts) or _bezier_segments(pts)
    elif curve_type == "C":
        raw = _catmull(pts)
    else:
        raw = _bezier_segments(pts)
    arr = np.asarray(raw, dtype=np.float64)
    seg = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    target = pixel_length if pixel_length > 0 else total
    if total <= 1e-9:
        return np.asarray([arr[0], arr[0]])
    if target <= total:
        k = int(np.searchsorted(cum, target))
        k = max(k, 1)
        frac = (target - cum[k - 1]) / max(seg[k - 1], 1e-9)
        end = arr[k - 1] + (arr[k] - arr[k - 1]) * frac
        return np.vstack([arr[:k], end])
    # extend the last segment linearly (stable behaviour)
    d = arr[-1] - arr[-2]
    n = np.hypot(*d)
    if n < 1e-9:
        return arr
    end = arr[-1] + d / n * (target - total)
    return np.vstack([arr, end])


def _bezier_segments(pts):
    out = []
    seg = [pts[0]]
    for p in pts[1:]:
        if p == seg[-1]:  # red anchor: segment boundary
            if len(seg) > 1:
                out.extend(_bezier(seg))
            seg = [p]
        else:
            seg.append(p)
    if len(seg) > 1:
        out.extend(_bezier(seg))
    return out or [pts[0], pts[-1]]


def _path_at(path: np.ndarray, frac: float) -> tuple[float, float]:
    seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    target = frac * cum[-1]
    k = int(np.searchsorted(cum, target))
    if k <= 0:
        return float(path[0, 0]), float(path[0, 1])
    if k >= len(path):
        return float(path[-1, 0]), float(path[-1, 1])
    f = (target - cum[k - 1]) / max(seg[k - 1], 1e-9)
    p = path[k - 1] + (path[k] - path[k - 1]) * f
    return float(p[0]), float(p[1])


# ---------------------------------------------------------------------------------------------
# Parsing

def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def peek_mode(text: str) -> int:
    """Read `Mode:` from [General] without a full parse (default 0)."""
    in_general = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            if in_general:
                break
            in_general = s == "[General]"
            continue
        if in_general and s.startswith("Mode"):
            try:
                return int(s.split(":", 1)[1])
            except ValueError:
                return -1
    return 0


def parse_beatmap(data: bytes, *, build_paths: bool = True, apply_stacking: bool = True) -> Beatmap:
    md5 = md5_bytes(data)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    lines = text.splitlines()
    if not lines or "osu file format" not in lines[0][:64]:
        raise BeatmapParseError("missing 'osu file format' header")
    try:
        fmt = int(lines[0].strip().lstrip("﻿").split("v")[-1])
    except ValueError:
        fmt = 14
    bm = Beatmap(md5=md5, format_version=fmt, mode=0)
    section = None
    ar_set = False
    raw_tp, raw_obj = [], []
    for line in lines[1:]:
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1]
            continue
        if section in ("General", "Metadata", "Difficulty"):
            if ":" not in s:
                continue
            k, v = (p.strip() for p in s.split(":", 1))
            try:
                if k == "Mode":
                    bm.mode = int(v)
                elif k == "StackLeniency":
                    bm.stack_leniency = float(v)
                elif k == "Title":
                    bm.title = v
                elif k == "Artist":
                    bm.artist = v
                elif k == "Creator":
                    bm.creator = v
                elif k == "Version":
                    bm.version = v
                elif k == "BeatmapID":
                    bm.beatmap_id = int(v) if int(v) > 0 else None
                elif k == "BeatmapSetID":
                    bm.beatmapset_id = int(v) if int(v) > 0 else None
                elif k == "HPDrainRate":
                    bm.hp = float(v)
                elif k == "CircleSize":
                    bm.cs = float(v)
                elif k == "OverallDifficulty":
                    bm.od = float(v)
                elif k == "ApproachRate":
                    bm.ar = float(v)
                    ar_set = True
                elif k == "SliderMultiplier":
                    bm.slider_multiplier = float(v)
                elif k == "SliderTickRate":
                    bm.slider_tick_rate = float(v)
            except ValueError:
                continue
        elif section == "Events":
            parts = s.split(",")
            if parts[0] in ("2", "Break") and len(parts) >= 3:
                try:
                    bm.breaks.append((float(parts[1]), float(parts[2])))
                except ValueError:
                    pass
        elif section == "TimingPoints":
            raw_tp.append(s)
        elif section == "HitObjects":
            raw_obj.append(s)
    if bm.mode != 0:
        raise NotStandardError(f"beatmap mode {bm.mode} is not osu!standard")
    if not ar_set:
        bm.ar = bm.od
    for s in raw_tp:
        p = s.split(",")
        if len(p) < 2:
            continue
        try:
            t = float(p[0])
            bl = float(p[1])
        except ValueError:
            continue
        if math.isnan(bl):
            continue
        meter = int(p[2]) if len(p) > 2 and p[2].strip().lstrip("-").isdigit() else 4
        unin = (p[6].strip() == "1") if len(p) > 6 else bl > 0
        if unin:  # lazer/stable clamp; absurd values mark the map as pathological
            cl = min(max(bl, 6.0), 60000.0)
            if cl != bl:
                bm.abnormal = True
            bl = cl
        bm.timing_points.append(TimingPoint(t, bl, meter, unin))
    bm.timing_points.sort(key=lambda tp: (tp.time, not tp.uninherited))
    if not any(tp.uninherited for tp in bm.timing_points):
        raise BeatmapParseError("no uninherited timing point")
    _parse_objects(bm, raw_obj, build_paths)
    if not bm.objects:
        raise BeatmapParseError("no hit objects")
    if apply_stacking and build_paths:
        apply_stacking_stable(bm)
    return bm


def _timing_at(bm: Beatmap, t: float) -> tuple[float, float]:
    """(beat_length, slider velocity multiplier) in effect at time t."""
    beat_len, sv = None, 1.0
    for tp in bm.timing_points:
        if tp.time > t + 1e-6:
            break
        if tp.uninherited:
            beat_len = tp.beat_length
            sv = 1.0
        elif tp.beat_length < 0:
            sv = min(max(-100.0 / tp.beat_length, 0.1), 10.0)
    if beat_len is None:
        beat_len = next(tp.beat_length for tp in bm.timing_points if tp.uninherited)
    return beat_len, sv


def _parse_objects(bm: Beatmap, raw: list[str], build_paths: bool) -> None:
    for s in raw:
        p = s.split(",")
        if len(p) < 4:
            continue
        try:
            x, y, t, typ = float(p[0]), float(p[1]), float(p[2]), int(p[3])
        except ValueError:
            continue
        nc = bool(typ & 4)
        if typ & CIRCLE:
            bm.objects.append(HitObject(CIRCLE, x, y, t, t, nc))
        elif typ & SPINNER:
            try:
                end = float(p[5])
            except (IndexError, ValueError):
                end = t
            bm.objects.append(HitObject(SPINNER, 256.0, 192.0, t, max(end, t), True))
        elif typ & SLIDER:
            try:
                curve = p[5].split("|")
                ctype = curve[0].strip().upper() or "B"
                cps = [(x, y)]
                for c in curve[1:]:
                    a, b = c.split(":")
                    cps.append((float(a), float(b)))
                slides = max(int(p[6]), 1)
                length = float(p[7]) if len(p) > 7 else 0.0
            except (IndexError, ValueError):
                continue
            if len(cps) > MAX_CONTROL_POINTS or not all(map(math.isfinite, (length, x, y))):
                bm.abnormal = True
                cps = cps[:MAX_CONTROL_POINTS]
            beat_len, sv = _timing_at(bm, t)
            px_per_beat = bm.slider_multiplier * 100.0 * sv
            path = build_slider_path(ctype, cps, length) if build_paths else None
            if length <= 0 and path is not None:
                length = float(np.sum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))))
            span = length / px_per_beat * beat_len if px_per_beat > 0 else 0.0
            ho = HitObject(SLIDER, x, y, t, t + span * slides, nc, curve_type=ctype,
                           control_points=cps, repeats=slides, pixel_length=length, path=path,
                           span_duration=span, beat_length=beat_len,
                           velocity=(px_per_beat / beat_len) if beat_len > 0 else 0.0)
            # ticks (stable: spacing in px = px_per_beat / tick_rate)
            # format < 8: tick spacing doesn't scale with slider velocity (lazer TickDistanceMultiplier)
            tick_base = px_per_beat if bm.format_version >= 8 else bm.slider_multiplier * 100.0
            tick_px = tick_base / bm.slider_tick_rate if bm.slider_tick_rate > 0 else 0
            n_est = slides * (length / tick_px) if tick_px > 0 else 0
            if n_est > MAX_TICKS_PER_SLIDER or not math.isfinite(n_est):
                bm.abnormal = True
            elif tick_px > 0 and length > 0 and ho.velocity > 0:
                min_gap = ho.velocity * 10.0  # no tick within 10 ms of the slider end
                for sidx in range(slides):
                    d = tick_px
                    while d < length - min_gap:
                        frac = d / length
                        prog = sidx + (frac if sidx % 2 == 0 else 1 - frac)
                        ho.tick_times.append(t + prog * span)
                        d += tick_px
                ho.tick_times.sort()
            bm.objects.append(ho)
    bm.objects.sort(key=lambda o: o.time)


def apply_stacking_stable(bm: Beatmap, stack_distance: float = 3.0, ar: float | None = None) -> None:
    """Assign stack heights like osu!stable (beatmap version >= 6 algorithm). Stable stacks after
    mods are applied, so pass the mod-adjusted AR for HR/EZ plays."""
    objs = bm.objects
    threshold = preempt_ms(bm.ar if ar is None else ar) * bm.stack_leniency
    for o in objs:
        o.stack_height = 0
    for i in range(len(objs) - 1, 0, -1):
        oi = objs[i]
        if oi.stack_height != 0 or oi.is_spinner:
            continue
        n = i
        if oi.is_circle:
            while n > 0:
                n -= 1
                on = objs[n]
                if on.is_spinner:
                    continue
                if oi.time - on.end_time > threshold:
                    break
                if on.is_slider and _dist(on.end_position, (oi.x, oi.y)) < stack_distance:
                    offset = oi.stack_height - on.stack_height + 1
                    for j in range(n + 1, i + 1):
                        if _dist(on.end_position, (objs[j].x, objs[j].y)) < stack_distance:
                            objs[j].stack_height -= offset
                    break
                if _dist((on.x, on.y), (oi.x, oi.y)) < stack_distance:
                    on.stack_height = oi.stack_height + 1
                    oi = on
        elif oi.is_slider:
            while n > 0:
                n -= 1
                on = objs[n]
                if on.is_spinner:
                    continue
                if oi.time - on.time > threshold:
                    break
                if _dist(on.end_position, (oi.x, oi.y)) < stack_distance:
                    on.stack_height = oi.stack_height + 1
                    oi = on


def restack_for_mods(bm: Beatmap, mods: int) -> None:
    """Recompute stack heights with the mod-adjusted AR (only HR/EZ change it). Idempotent."""
    if mods & (16 | 2):
        ar = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, mods)[1]
        apply_stacking_stable(bm, ar=ar)
        bm._stack_mods = mods & (16 | 2)
    elif getattr(bm, "_stack_mods", 0):
        apply_stacking_stable(bm)
        bm._stack_mods = 0


def stack_offset(bm_cs: float, stack_height: int) -> float:
    return -stack_height * circle_radius(bm_cs) / 10.0
