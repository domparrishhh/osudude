

def provenance(version: str, temperature: float, md5: str, mods: int, play_seed_: int, player: int,
               batch: dict | None = None) -> dict:
    """What regenerates a saved play exactly: generate.regenerate(ctx, model, batch) with the same
    checkpoint and feature version (batch = Generated.batch: the play's seed and its GPU batch)."""
    from ..analysis.judge import JUDGE_VERSION
    from .features import FEATURE_VERSION
    return {"checkpoint": version, "temperature": temperature, "beatmap_md5": md5, "mods": int(mods),
            "play_seed": int(play_seed_), "player": int(player), "feature_version": FEATURE_VERSION,
            "judge_version": JUDGE_VERSION, "batch": batch}

