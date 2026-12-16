"""osu! legacy mod bitflags (osu!standard-relevant subset plus the rest for decoding)."""
from __future__ import annotations

MODS = [
    ("NF", 1), ("EZ", 2), ("TD", 4), ("HD", 8), ("HR", 16), ("SD", 32), ("DT", 64),
    ("RX", 128), ("HT", 256), ("NC", 512), ("FL", 1024), ("AT", 2048), ("SO", 4096),
    ("AP", 8192), ("PF", 16384), ("4K", 32768), ("5K", 65536), ("6K", 131072),
    ("7K", 262144), ("8K", 524288), ("FI", 1048576), ("RD", 2097152), ("CN", 4194304),
    ("TP", 8388608), ("9K", 16777216), ("CO", 33554432), ("1K", 67108864),
    ("3K", 134217728), ("2K", 268435456), ("V2", 536870912), ("MR", 1073741824),
]
BIT = dict(MODS)

# Mods that do not change what the player has to do mechanically.
NEUTRAL = BIT["NF"] | BIT["SD"] | BIT["PF"] | BIT["TD"]
# Mods that make the replay not a human-controlled play, or are invalid for osu!standard.
INVALID_STD = (BIT["RX"] | BIT["AT"] | BIT["AP"] | BIT["CN"] | BIT["SO"] | BIT["TP"]
               | BIT["4K"] | BIT["5K"] | BIT["6K"] | BIT["7K"] | BIT["8K"] | BIT["9K"]
               | BIT["1K"] | BIT["2K"] | BIT["3K"] | BIT["FI"] | BIT["RD"] | BIT["CO"] | BIT["MR"])


def mods_to_str(bits: int) -> str:
    if bits == 0:
        return "NM"
    names = [n for n, b in MODS if bits & b]
    if "NC" in names and "DT" in names:
        names.remove("DT")
    if "PF" in names and "SD" in names:
        names.remove("SD")
    return "".join(names)


def str_to_mods(s: str) -> int:
    s = s.upper().replace(",", "").replace(" ", "")
    if s in ("", "NM", "NOMOD"):
        return 0
    bits = 0
    for i in range(0, len(s), 2):
        tok = s[i:i + 2]
        if tok not in BIT:
            raise ValueError(f"unknown mod {tok!r} in {s!r}")
        bits |= BIT[tok]
    if bits & BIT["NC"]:
        bits |= BIT["DT"]
    if bits & BIT["PF"]:
        bits |= BIT["SD"]
    return bits


def gameplay_mods(bits: int) -> int:
    """Strip mods that don't affect mechanics."""
    return bits & ~NEUTRAL


def allowed_by_policy(bits: int, allowed: list[str]) -> bool:
    """True if every gameplay-relevant mod in `bits` is in the allowed list."""
    if bits & INVALID_STD:
        return False
    allowed_bits = 0
    for a in allowed:
        allowed_bits |= str_to_mods(a)
    return (bits & ~allowed_bits) == 0
