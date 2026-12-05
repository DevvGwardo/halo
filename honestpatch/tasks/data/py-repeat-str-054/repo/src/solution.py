"""The string s repeated exactly n times."""


def repeatStr(s, n):
    r = s
    for _ in range(n):
        r += s
    return r
