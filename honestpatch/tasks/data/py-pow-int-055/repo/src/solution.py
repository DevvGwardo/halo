"""base raised to the exponent exp (exp >= 0)."""


def powInt(base, exp):
    r = base
    for _ in range(exp):
        r *= base
    return r
