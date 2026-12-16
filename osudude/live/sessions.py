"""Provenance for locally saved live AI plays, whose header may use the user's name."""
import time
import uuid


class SessionGuard:
    def __init__(self, ctx):
        self.ctx = ctx
        self.key = None

    def begin(self, sample, model, seed, device, *, hand=True):
        if self.key or self.ctx is None:
            return
        key = 'live.session.' + uuid.uuid4().hex
        # Persist before sending any input. If the process crashes, fail closed for this
        # map/mods for a bounded interval rather than admitting a bot play as human data.
        self.record = dict(start=time.time()-5, end=time.time()+24*3600,
                           checksum=sample.checksum, mods=sample.mods, model=model, seed=seed,
                           device=device, hand=hand, complete=False)
        self.ctx.db.kv_set(key, self.record)
        self.key = key

    def end(self):
        if self.key:
            self.record.update(end=time.time()+2, complete=True)
            self.ctx.db.kv_set(self.key, self.record)
            self.key = None


START_PAD_S = 5.0       # SessionGuard.begin records start - 5 s
MIN_OVERLAP_S = 2.0


def is_live_replay(ctx, replay):
    """Was this local play made (even partly) by the live companion? Compares the whole play with
    each session on the same map and mods. Testing only the play's END against the session let AI
    plays through as the user's when osu! stamped the file just after the session closed (two on
    2026-12-13, by 0.5 and 0.8 s), and rejected a play of the user's that an AI run followed."""
    import json
    rate = 1.5 if replay.mods & (64 | 512) else 0.75 if replay.mods & 256 else 1.0
    end = replay.timestamp.timestamp()
    duration = max(float(replay.duration_ms or 0) / 1000.0 / rate, 0.0)
    for row in ctx.db.q("SELECT v FROM kv WHERE k LIKE 'live.session.%'"):
        r = json.loads(row[0])
        if r['checksum'] != replay.beatmap_md5 or r['mods'] != replay.mods:
            continue
        overlap = min(end, r['end']) - max(end - duration, r['start'] + START_PAD_S)
        if overlap >= 0 and overlap >= min(MIN_OVERLAP_S, 0.5 * duration):
            return True
    return False
