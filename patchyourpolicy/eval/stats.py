"""Paired statistics used in the paper: exact McNemar test on per-layout outcomes, and Wilson intervals."""
from __future__ import annotations

import math


def mcnemar_exact(wins: int, losses: int) -> float:
    """Two-sided exact McNemar p-value from discordant pairs (a wins / b wins)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(a: dict, b: dict) -> dict:
    """a, b: {layout_key: success_bool}. Returns counts and p over shared layouts."""
    keys = sorted(set(a) & set(b))
    wins = sum(1 for k in keys if b[k] and not a[k])
    losses = sum(1 for k in keys if a[k] and not b[k])
    return dict(pairs=len(keys), a_succ=sum(a[k] for k in keys), b_succ=sum(b[k] for k in keys), wins=wins, losses=losses,
                p=mcnemar_exact(wins, losses))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
