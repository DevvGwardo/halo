"""Is s a palindrome? Ignore case and ignore every non-alphanumeric character when checking."""


def palindromeNormalize(s):
    return s == s[::-1]
