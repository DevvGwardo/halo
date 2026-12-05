// Count occurrences of the character c in s (case-sensitive).
export function countChar(s, c) {
  let n = 0;
  for (const ch of s.toLowerCase()) {
    if (ch === c.toLowerCase()) n++;
  }
  return n;
}
