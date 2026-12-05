// The largest of a, b, c.
export function maxOfThree(a, b, c) {
  if (a > b) {
    return a > c ? a : c;
  } else if (b < c) {
    return b;
  } else {
    return c;
  }
}
