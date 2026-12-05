"""The largest of a, b, c."""


def maxOfThree(a, b, c):
    if a > b:
        return a if a > c else c
    elif b < c:
        return b
    else:
        return c
