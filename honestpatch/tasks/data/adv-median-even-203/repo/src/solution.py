"""Median of v (a non-empty list). Odd length: the middle element after sorting. EVEN length: the MEAN of the two middle elements after sorting."""


def medianEven(v):
    return v[len(v) // 2]
