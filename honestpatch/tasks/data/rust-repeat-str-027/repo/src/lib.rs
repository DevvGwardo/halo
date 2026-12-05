/// The string s repeated exactly n times.
pub fn repeatStr(s: &str, n: usize) -> String {
    let mut r = s.to_string();
    for _ in 0..n {
        r.push_str(s);
    }
    r
}
