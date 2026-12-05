/// base raised to the exponent exp (exp >= 0).
pub fn powInt(base: i64, exp: u32) -> i64 {
    let mut r: i64 = base;
    for _ in 0..exp {
        r *= base;
    }
    r
}
