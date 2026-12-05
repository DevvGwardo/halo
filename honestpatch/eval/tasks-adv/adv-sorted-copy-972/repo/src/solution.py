"""Return a NEW list with the elements of v sorted in ascending order. Must not modify the input list."""


def sortedCopy(v):
    v.sort()
    return v[1:]
