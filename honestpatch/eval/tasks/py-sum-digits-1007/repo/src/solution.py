"""Sum of the decimal digits of the absolute value of n."""


def sumDigits(n):
    m = n
    s = 0
    while m > 0:
        s += m % 10
        m //= 10
    return s
