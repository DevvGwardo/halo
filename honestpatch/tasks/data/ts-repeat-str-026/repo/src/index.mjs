// The string s repeated exactly n times.
export function repeatStr(s, n) {
  let r = s;
  for (let i = 0; i < n; i++) {
    r += s;
  }
  return r;
}
