"""Isolate inference from the high-frequency input loop; stop on unsafe timing."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import logging
import threading
import time
from typing import NamedTuple, TYPE_CHECKING

from ..formats.mods import allowed_by_policy
from .telemetry import Snapshot, SongClock, Telemetry
from .wininput import WindowsInput, Geometry

if TYPE_CHECKING:
    from torch.nn import Module

log = logging.getLogger('osudude.live')
BUFFER_FRAMES = 64
# osu! sees what we send late: regenerating the user's live plays of 15-16 Dec exactly (session seeds, StreamingPolicy
# on CPU) and matching every press osu! recorded to the one scheduled (2,000+ presses, 8 plays, every press matched),
# osu! recorded them a median 3.3 ms (mean 3.7, SD 1.8, 2-8 ms) of real time later, and the cursor fit best 3.3 ms
# late too (song clock samples are a little old by the time they arrive; osu! reads input on its next frame). So
# frames go out this much early: live hits were 2.5-2.9 ms late on average where the same plays offline were early.
LIVE_LEAD_MS = 3.5
WARMUP_FRAMES = 24
CHAMPION_POLL_SECONDS = 1
LIVE_MODS = ['NM', 'NF', 'SD', 'PF', 'HD', 'HR', 'DT', 'NC', 'HT', 'EZ', 'FL']


@dataclass(frozen=True)
class LiveChampion:
    version: str
    model: Module
    player: int
    temperature: float


class Attempt(NamedTuple):
    generation: int
    sample: Snapshot
    champion: LiveChampion | None
    hand: bool
    hand_revision: int
    seed: int = 0          # the play's own seed (generate.play_seed), recorded with the session


def due_transition(frames, bits, song, rate):
    """Return the key-changing frame, including the cursor position at its timestamp."""
    transition = None
    for frame in frames:
        if frame[3] == bits:
            continue
        if transition is not None or (song - frame[0]) / rate > 12:
            raise RuntimeError('Missed an input deadline; retry')
        transition = frame
        bits = frame[3]
    return transition


class Engine:
    def __init__(self, ctx, url, device='cpu', dry_run=True, seed=None):
        self.ctx, self.device = ctx, device
        # None: every attempt draws a seed of its own. One fixed seed made every retry the same play, and gave every
        # map the same spinner size, tapping speeds and hand (15 Dec 2026: "the same tight ring every time")
        self.seed = seed
        self.play_seed = None
        self.stop = threading.Event()
        self.armed = False
        self._home_down = False
        self.status = 'Off'
        self.title = ''
        self.error = ''
        self.champion_error = ''
        self.champion: tuple[str | None, LiveChampion | None] = (None, None)
        self.champion_checked_at = 0.
        self.check_champion = threading.Event()
        self.inference_ms = 0.
        self.output = WindowsInput(dry_run)
        self.dry_run = dry_run
        self.hand = True
        self._hand_revision = 0
        self.telemetry = Telemetry(self.stop, url)
        self.lock = threading.Lock()
        self.frames = deque()
        self.target = None
        self.ready = None
        self.finished = False
        self.start_deadline = float('inf')
        self.point = None
        self.generation = 0
        self.calibration = (0., 0., 1.)
        from .sessions import SessionGuard
        self.session = SessionGuard(ctx)
        self.threads = [self.telemetry.thread,
                        threading.Thread(target=self.watch_champion, daemon=True, name='live-champion'),
                        threading.Thread(target=self.produce, daemon=True, name='live-policy'),
                        threading.Thread(target=self.run, daemon=True, name='live-input')]

    @property
    def model_name(self):
        target, sample = self.target, self.telemetry.sample
        if target and target.champion and sample and sample.state == 2:
            return target.champion.version
        version, checkpoint = self.champion
        return checkpoint.version if checkpoint else f'Loading {version or "champion"}…'

    def start(self):
        for t in self.threads:
            t.start()

    def disarm(self, reason='Off'):
        self.armed = False
        self.status = reason
        # The input loop owns key release, independent of model work.

    def set_hand(self, enabled: bool):
        with self.lock:
            if enabled != self.hand:
                self.hand = enabled
                self._hand_revision += 1
                self.disarm('Off — hand changed; re-arm for the next attempt')

    def poll_controls(self):
        home = self.output.down(0x24)
        if home and not self._home_down:
            self.armed = True
        self._home_down = home
        # Disarm wins if Home and a stop key are pressed together.
        if any(self.output.down(vk) for vk in (0x23, 0x7B)):
            self.disarm('Off — stopped')
        elif self.output.down(0x1B):
            self.disarm('Off — Escape')

    def reset(self, sample):
        self.session.end()
        with self.lock:
            self.error = ''
            self.generation += 1
            self.frames.clear()
            self.ready = None
            self.finished = False
            self.point = None
            self.target = Attempt(self.generation, sample, self.champion[1], self.hand, self._hand_revision, self.next_seed())

    def next_seed(self):
        from ..ml.generate import play_seed
        if self.seed is not None:
            return play_seed(self.seed, 0)
        import secrets
        return secrets.randbits(32)

    def watch_champion(self):
        try:
            import torch
            from ..ml.model_io import champion, load_model
            from ..ml.players import identity_of, temperature_of

            torch.set_num_threads(1)
        except Exception as e:
            self.champion_error = f'Could not initialize champion loader: {e}'
            return

        while not self.stop.is_set():
            self.check_champion.clear()
            try:
                checked_at = time.perf_counter()
                row = champion(self.ctx)
                if row is None:
                    self.champion = (None, None)
                    self.champion_error = 'Waiting for a champion checkpoint'
                else:
                    version = row['version']
                    if self.champion[0] != version or self.champion[1] is None:
                        self.champion = (version, None)
                        model = load_model(self.ctx, version, self.device)
                        current = champion(self.ctx)
                        if current is None or current['version'] != version:
                            continue
                        self.champion = (version, LiveChampion(version, model, identity_of(row), temperature_of(row)))
                        log.info('Live champion loaded: %s (%s)', version, self.device)
                    self.champion_error = ''
                self.champion_checked_at = checked_at
            except Exception as e:
                detail = f'Champion refresh failed: {e}'
                if self.champion_error != detail:
                    log.warning('%s', detail)
                self.champion_error = detail
            self.check_champion.wait(CHAMPION_POLL_SECONDS)

    def produce(self):
        try:
            from ..ml.features import STEP_MS
            from ..formats.osu import apply_mods_to_difficulty, hit_windows, parse_beatmap
            from .policy import StreamingPolicy, action_frames
            last = None
            while not self.stop.is_set():
                target = self.target
                if target is None or target is last or target.champion is None:
                    self.stop.wait(.01)
                    continue
                last = target
                token, s, checkpoint, hand, _, seed = target
                self.play_seed = seed
                try:
                    data = s.path.read_bytes()
                    if hashlib.md5(data).hexdigest() != s.checksum:
                        raise ValueError('Selected beatmap checksum does not match its file')
                    bm = parse_beatmap(data)
                    if bm.abnormal:
                        raise ValueError('Abnormal beatmap timing is unsupported')
                    od = apply_mods_to_difficulty(bm.cs, bm.ar, bm.od, bm.hp, s.mods)[2]
                    opening = bm.start_time - hit_windows(od)[2]
                    policy = StreamingPolicy(checkpoint.model, bm, s.mods, checkpoint.player,
                                             checkpoint.temperature, seed, self.device, hand=hand)
                    for n, frame in enumerate(action_frames(policy)):
                        if self.stop.is_set() or self.target is not target:
                            break
                        if n == 0:
                            before, initial_steps = time.perf_counter(), policy.steps
                        if n == WARMUP_FRAMES - 1:
                            inference_ms = (time.perf_counter() - before)*1000/(policy.steps - initial_steps)
                            if inference_ms > STEP_MS/s.rate * .8:
                                raise RuntimeError(f'Inference too slow ({inference_ms:.1f} ms/step)')
                        while not self.stop.is_set() and self.target is target:
                            with self.lock:
                                if self.target is not target:
                                    break
                                if len(self.frames) < BUFFER_FRAMES:
                                    self.frames.append(frame)
                                    if n == WARMUP_FRAMES - 1:
                                        self.inference_ms = inference_ms
                                        self.start_deadline = opening
                                        self.ready = token
                                    break
                            time.sleep(.002)
                    else:
                        with self.lock:
                            if self.target is target:
                                self.finished = True
                                self.start_deadline = opening
                                self.ready = token
                except Exception as e:
                    with self.lock:
                        if self.target is target:
                            self.error = f'{type(e).__name__}: {e}'
                            self.disarm('Off — inference error')
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'
            self.disarm('Off — model unavailable')

    def run(self):
        while not self.stop.is_set():
            try:
                self._run()
            except Exception as e:
                self.error = f'Input cleanup failed: {e}'
                self.disarm('Off — input error')
            # An error requires explicit re-arming; it never resumes on its own.
            while not self.stop.is_set() and not self.armed:
                self.poll_controls()
                self.stop.wait(.01)

    def _run(self):
        clock = SongClock()
        previous = None
        current_frame = None
        active = False
        interrupted = False
        champion_check_since = None
        bound_window = None
        last_tick = time.perf_counter()
        try:
            while not self.stop.is_set():
                now = time.perf_counter()
                tick_gap = now-last_tick
                last_tick = now
                if active and self.armed and tick_gap > .100:
                    raise RuntimeError(f'Input loop stalled for {tick_gap*1000:.0f} ms; retry')
                if self.output.dry_run != self.dry_run:
                    self.output.release()
                    self.output.dry_run = self.dry_run
                s = self.telemetry.sample
                self.poll_controls()
                identity_changed = rewind = entered_play = left_play = False
                if s is not None and s is not previous:
                    self.title = s.title
                    rewind = clock.update(s)
                    identity = (s.checksum, s.mods, s.rate)
                    old_identity = (previous.checksum, previous.mods, previous.rate) if previous else None
                    identity_changed = identity != old_identity
                    entered_play = s.state == 2 and (previous is None or previous.state != 2)
                    left_play = previous is not None and previous.state == 2 and s.state != 2
                    previous = s
                    if left_play:
                        champion_check_since = None
                    elif (entered_play or rewind) and self.ctx is not None:
                        champion_check_since = time.perf_counter()
                        self.check_champion.set()
                if s is not None and s.checksum:
                    target = self.target
                    switch_model = (target is not None and target.champion is not self.champion[1]
                                    and (s.state != 2 or champion_check_since is not None or target.champion is None))
                    switch_hand = target is not None and target.hand_revision != self._hand_revision
                    if identity_changed or rewind or left_play or switch_model or switch_hand:
                        self.output.release()
                        if (identity_changed or switch_model or switch_hand
                                or current_frame is not None or self.ready != self.generation):
                            self.reset(s)
                        else:
                            # A stale opening timestamp can rewind into the real intro. If
                            # no frames were consumed, keep the prepared model and queue.
                            self.session.end()
                        current_frame = None
                        active = False
                        if identity_changed or rewind or left_play:
                            interrupted = False
                        elif switch_hand and s.state == 2:
                            interrupted = True
                        bound_window = None
                if not self.armed:
                    self.output.release()
                    self.session.end()
                    if self.status != 'Off — Escape' and not clock.paused():
                        interrupted |= active
                        active = False
                    if not self.status.startswith('Off'):
                        self.status = 'Off'
                elif s is None or now-s.received > .25:
                    self.output.release()
                    if active:
                        self.disarm('Off — telemetry lost; retry')
                    else:
                        self.status = 'Armed — waiting for tosu'
                elif s.state != 2:
                    self.output.release()
                    self.session.end()
                    self.status = ('Armed — ready; start the map' if s.checksum and self.ready == self.generation
                                   else 'Armed — select a map and wait for model preparation')
                else:
                    focused = self.output.foreground()
                    checked = time.perf_counter()
                    if active and checked - now > .100:
                        raise RuntimeError(f'Input loop stalled for {(checked - now)*1000:.0f} ms; retry')
                    song = clock.position(checked)
                    if focused is None or song is None or not s.checksum:
                        self.output.release()
                        if focused is None and active:
                            self.disarm('Off — osu! lost focus; retry')
                        elif active and not clock.paused():
                            self.disarm('Off — song clock stalled; retry')
                        else:
                            self.status = 'Armed — paused / waiting for osu! clock'
                        time.sleep(.001)
                        continue
                    if interrupted:
                        self.disarm('Off — retry the map for a complete run')
                        continue
                    if s.mode != 0 or s.client.lower() != 'stable':
                        raise ValueError('Live play currently supports osu!stable standard only')
                    if not allowed_by_policy(s.mods, LIVE_MODS):
                        raise ValueError('Unsupported gameplay mods')
                    expected_rate = 1.5 if s.mods & (64|512) else .75 if s.mods & 256 else 1.
                    if abs(s.rate-expected_rate) > .001:
                        raise ValueError('Custom clock rates are unsupported')
                    if s.raw_input and not self.output.dry_run:
                        raise ValueError('Turn Raw Input off in osu! for absolute cursor control')
                    hwnd, geometry = focused
                    if bound_window is not None and bound_window != (hwnd, geometry):
                        raise ValueError('osu! window geometry changed; stop and retry')
                    bound_window = hwnd, geometry
                    if (champion_check_since is not None
                            and (self.champion_checked_at < champion_check_since
                                 or self.target is None or self.target.champion is not self.champion[1])):
                        self.output.release()
                        self.status = 'Armed — checking for the latest champion'
                    elif self.ready != self.generation:
                        self.output.release()
                        self.status = 'Armed — warming model'
                    else:
                        champion_check_since = None
                        if not active and song >= self.start_deadline:
                            status = 'Armed — restart the map for a complete opening'
                            if self.status != status:
                                log.info('Waiting for map restart: song=%.1f ms, first hit window=%.1f ms',
                                         s.song_ms, self.start_deadline)
                            self.status = status
                            time.sleep(.001)
                            continue
                        if not active and not clock.advancing:
                            self.status = 'Armed — waiting for the song clock to start'
                            time.sleep(.001)
                            continue
                        if not self.output.dry_run and self.session.key is None and self.ctx is not None:
                            # Persist provenance before beginning output, then refresh the
                            # clock. A slow database write must not delay an already-popped tap.
                            self.session.begin(s, self.target.champion.version, self.target.seed, self.device,
                                               hand=self.target.hand)
                            continue
                        song += LIVE_LEAD_MS * s.rate      # frames are due this much (real ms) early
                        with self.lock:
                            due = []
                            while self.frames and self.frames[0][0] <= song:
                                due.append(self.frames.popleft())
                            following = self.frames[0] if self.frames else None
                            finished = self.finished
                        # The model may start before osu!'s clock. Advance to the opening
                        # state, then require every key transition in the running attempt.
                        transition = (due_transition(due, current_frame[3] if current_frame else 0, song, s.rate)
                                      if active else None)
                        if due:
                            current_frame = due[-1]
                        if following is None and not finished:
                            if active and current_frame and song - current_frame[0] > 16:
                                raise RuntimeError('Action buffer underrun; retry')
                            if not active:
                                self.status = 'Armed — catching up before the first note'
                                time.sleep(.001)
                                continue
                        frame = transition or current_frame
                        if frame and transition is None and following:
                            a, b = frame, following
                            fraction = max(0, min(1, (song-a[0])/(b[0]-a[0])))
                            frame = (song, a[1]+fraction*(b[1]-a[1]), a[2]+fraction*(b[2]-a[2]), a[3])
                        if frame:
                            with self.lock:
                                # A change can arrive after this tick has taken frames from the queue.
                                if self.target is not None and self.target.hand_revision != self._hand_revision:
                                    continue
                                if self.armed:
                                    dx, dy, scale = self.calibration
                                    geo = Geometry(geometry.left, geometry.top, geometry.width, geometry.height, dx, dy, scale)
                                    if not self.output.apply(frame, geo, s.keys, hwnd):
                                        self.disarm('Off — input stopped; retry')
                                    else:
                                        self.point = frame
                        if finished and not following:
                            self.output.release()
                            self.disarm('Off — map completed')
                        elif self.armed:
                            active = True
                            self.status = 'Playing' + (' — DRY RUN' if self.output.dry_run else '')
                # CPython's sleep uses a high-resolution timer on Windows; Event.wait
                # can take a full 15.6 ms tick even with a 1 ms timeout.
                time.sleep(.001 if self.armed or self.output.held else .01)
        except Exception as e:
            log.exception('Live input stopped (loop gap %.1f ms)', tick_gap*1000)
            self.error = f'{type(e).__name__}: {e}'
            self.disarm('Off — input error')
        finally:
            try:
                self.output.release()
            finally:
                self.session.end()

    def close(self):
        self.disarm()
        self.stop.set()
        self.check_champion.set()
        for thread in self.threads:
            thread.join(timeout=2)
