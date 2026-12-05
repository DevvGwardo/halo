"""Count occurrences of the character c in s (case-sensitive)."""


def countChar(s, c):
    n = 0
    for ch in s.lower():
        if ch == c.lower():
            n += 1
    return n
