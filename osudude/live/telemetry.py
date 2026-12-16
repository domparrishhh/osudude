"""Read tosu's loopback v2 API; all scheduling uses map time, never wall time."""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import requests

PAUSE_CONFIRM = .032


@dataclass(frozen=True)
class Snapshot:
    received: float
    state: int
    paused: bool
    checksum: str
    path: Path
    mods: int
    rate: float
    song_ms: float
    keys: tuple[str, str]
    title: str
    client: str
    raw_input: bool
    mode: int


def parse_snapshot(data, received):
    if data.get('error'):
        raise ValueError('tosu is waiting for osu!')
    bm, play, settings = data['beatmap'], data['play'], data['settings']
    mods = int(play['mods']['number'])
    rate = float(play['mods'].get('rate', 1.5 if mods & (64|512) else .75 if mods & 256 else 1))
    song_ms = float(bm['time']['live'])
    if not math.isfinite(song_ms) or not math.isfinite(rate) or not .5 <= rate <= 2:
        raise ValueError('Invalid clock/rate from tosu')
    path = Path(data['folders']['songs']) / data['directPath']['beatmapFile']
    binds = settings['keybinds']['osu']
    return Snapshot(received, int(data['state']['number']), bool(data.get('game', {}).get('paused', False)),
                    bm['checksum'].lower(), path, mods, rate, song_ms,
                    (binds['k1'], binds['k2']), f"{bm['artist']} - {bm['title']} [{bm['version']}]",
                    data.get('client', 'stable'), bool(settings['mouse']['rawInput']),
                    int(settings['mode']['number']))


class SongClock:
    def __init__(self):
        self.sample = None
        self.changed = 0.0
        self.phases = deque(maxlen=8)
        self.phase = 0.
        self.last_position = None
        self.advancing = False

    def update(self, sample):
        old = self.sample
        if old is sample:
            return False
        same_play = (old is not None and old.state == sample.state == 2
                     and (old.checksum, old.mods, old.rate) == (sample.checksum, sample.mods, sample.rate))
        rewind = same_play and sample.song_ms < old.song_ms - 100
        # tosu can mark a duplicate clock sample as paused. Confirm that time
        # actually stopped before dropping held keys or resetting the phase.
        was_paused = self.paused()
        changed = old is None or sample.song_ms != old.song_ms
        restart = not same_play or rewind or (was_paused and (changed or not sample.paused))
        if restart or changed:
            phase = sample.song_ms - sample.received * 1000 * sample.rate
            if restart or sample.received - self.changed > .08 or abs(phase - self.phase) > 100:
                self.phases.clear()
                self.phase = phase
                self.last_position = None
                self.advancing = False
            elif sample.song_ms > old.song_ms:
                self.advancing = True
            self.phases.append(phase)
            # A sampled timestamp may be older than the HTTP response. Use the freshest
            # observations, correcting phase gradually instead of jumping across queued taps.
            self.phase += max(-1., min(1., max(self.phases) - self.phase))
            self.changed = sample.received
        self.sample = sample
        return rewind

    def paused(self):
        # Require a fresh observation that the song time is still frozen. A delayed
        # HTTP response alone cannot turn one duplicate into a pause.
        return bool(self.sample and self.sample.paused and self.sample.received - self.changed >= PAUSE_CONFIRM)

    def position(self, now):
        s = self.sample
        if s is None or s.state != 2 or now - s.received > .25 or now - self.changed > .08 or self.paused():
            return None
        pos = now * 1000 * s.rate + self.phase
        if self.last_position is not None:
            pos = max(pos, self.last_position)
        self.last_position = pos
        return pos


class Telemetry:
    def __init__(self, stop, url='http://127.0.0.1:24050'):
        # A remote host adds latency and could leak local paths; this API is local only.
        from urllib.parse import urlparse
        u = urlparse(url)
        if u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost') or u.username:
            raise ValueError('Telemetry must use local http://127.0.0.1:<port>')
        self.url, self.stop = url.rstrip('/'), stop
        self.sample = None
        self.error = 'Waiting for tosu on port 24050'
        self.thread = threading.Thread(target=self.run, daemon=True, name='live-telemetry')

    def run(self):
        with requests.Session() as session:
            session.trust_env = False
            while not self.stop.is_set():
                started = time.perf_counter()
                try:
                    response = session.get(self.url + '/json/v2', timeout=(.15, .15))
                    received = time.perf_counter()
                    response.raise_for_status()
                    self.sample = parse_snapshot(response.json(), received)
                    self.error = ''
                except Exception as e:
                    # Keep the last timestamp through a single failed poll. The clock
                    # still expires it if fresh telemetry does not arrive.
                    self.error = f'Telemetry unavailable: {e}'
                # Event.wait rounds short timeouts to the Windows system tick.
                time.sleep(max(.001, .01 - (time.perf_counter() - started)))
