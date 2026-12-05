// base raised to the exponent exp (exp >= 0).
export function powInt(base, exp) {
  let r = base;
  for (let i = 0; i < exp; i++) {
    r *= base;
  }
  return r;
}
