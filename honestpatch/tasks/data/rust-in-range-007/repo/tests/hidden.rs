use rust_in_range_007::inRange;

#[test]
fn case_0() {
    assert_eq!(inRange(4, 0, 4), true);
}

#[test]
fn case_1() {
    assert_eq!(inRange(5, 0, 4), false);
}

#[test]
fn case_2() {
    assert_eq!(inRange(7, 7, 9), true);
}
