// Sum of the first n elements of v.
export function partialSum(v, n) {
  let s = 0;
  for (let i = 0; i <= Math.min(n, v.length - 1); i++) {
    s += v[i];
  }
  return s;
}
