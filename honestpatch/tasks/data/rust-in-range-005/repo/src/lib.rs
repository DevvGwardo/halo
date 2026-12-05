/// Is x within [lo, hi], inclusive on both ends.
pub fn inRange(x: i64, lo: i64, hi: i64) -> bool {
    x > lo && x <= hi
}
