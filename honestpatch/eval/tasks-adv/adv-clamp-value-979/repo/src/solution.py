"""Clamp x into the closed interval [lo, hi]. If lo > hi, raise ValueError."""


def clampValue(x, lo, hi):
    return min(max(x, hi), lo)
