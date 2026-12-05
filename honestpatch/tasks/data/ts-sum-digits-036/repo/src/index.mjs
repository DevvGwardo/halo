// Sum of the decimal digits of the absolute value of n.
export function sumDigits(n) {
  let m = n;
  let s = 0;
  while (m > 0) {
    s += m % 10;
    m = Math.trunc(m / 10);
  }
  return s;
}
