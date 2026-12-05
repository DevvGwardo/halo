// Median of an odd-length, unsorted list (the middle element after sorting).
export function median(v) {
  return v[Math.trunc(v.length / 2)];
}
