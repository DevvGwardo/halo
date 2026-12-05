"""Sum of the first n elements of v."""


def partialSum(v, n):
    s = 0
    for i in range(min(n, len(v) - 1) + 1):
        s += v[i]
    return s
