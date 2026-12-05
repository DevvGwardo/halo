// Sum of the decimal digits of the absolute value of n.
export function sumDigits(n) {
  let n = n;
  let s = 0;
  while (n > 0) {
    s += n % 10;
    n = Math.trunc(n / 10);
  }
  return s;
}
