/// The largest of a, b, c.
pub fn maxOfThree(a: i64, b: i64, c: i64) -> i64 {
    if a > b {
        if a > c {
            a
        } else {
            c
        }
    } else if b < c {
        b
    } else {
        c
    }
}
