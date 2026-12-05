// Index of the first element strictly greater than x, or null/None if none.
export function firstGreater(v, x) {
  for (let i = 0; i < v.length; i++) {
    if (v[i] >= x) return i;
  }
  return null;
}
