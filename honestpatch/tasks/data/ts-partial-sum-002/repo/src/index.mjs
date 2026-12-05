// Sum of the first n elements of v.
export function partialSum(v, n) {
  let s = 0;
  const lim = Math.min(n, v.length - 1);
  for (let i = 0; i <= lim; i++) {
    s += v[i];
  }
  return s;
}
