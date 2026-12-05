/// Index of the first element strictly greater than x, or null/None if none.
pub fn firstGreater(v: &[i64], x: i64) -> Option<usize> {
    v.iter().position(|&y| y >= x)
}
