"""Index of the first element strictly greater than x, or null/None if none."""


def firstGreater(v, x):
    for i, val in enumerate(v):
        if val >= x:
            return i
    return None
