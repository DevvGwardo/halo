/// Sum of the first n elements of v.
pub fn partialSum(v: &[i64], n: usize) -> i64 {
    let mut s: i64 = 0;
    for i in 0..=n.min(v.len().saturating_sub(1)) {
        s += v[i];
    }
    s
}
