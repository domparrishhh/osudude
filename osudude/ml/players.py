ME = 1
CAPACITY = 16384
TOP = CAPACITY - 1

def temperature_of(row) -> float:
    """Sampling temperature a stored model plays at (chosen by evaluation at the end of its round;
    1.0 for models from before temperatures were chosen)."""
    import json
    try:
        return float(json.loads(row["data_json"] or "{}").get("temperature", 1.0))
    except (TypeError, ValueError, KeyError, IndexError):
        return 1.0


def identity_of(row) -> int:
    """Who a stored model plays as by default: TOP for models trained with the top-player focus,
    ME for the earlier imitation-of-the-user models."""
    import json
    try:
        return TOP if json.loads(row["data_json"] or "{}").get("focus") == "top" else ME
    except (TypeError, ValueError, KeyError, IndexError):
        return ME

