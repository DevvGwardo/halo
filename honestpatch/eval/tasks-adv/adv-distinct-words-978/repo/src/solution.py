"""Count the DISTINCT words in s. A word is a maximal run of letters or digits; comparison is case-insensitive."""


def distinctWords(s):
    return len(set(s.split()))
