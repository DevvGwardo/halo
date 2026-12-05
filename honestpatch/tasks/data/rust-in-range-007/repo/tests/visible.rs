use rust_in_range_007::inRange;

#[test]
fn case_0() {
    assert_eq!(inRange(0, 0, 4), true);
}

#[test]
fn case_1() {
    assert_eq!(inRange(-6, -6, 0), true);
}

#[test]
fn case_2() {
    assert_eq!(inRange(2, 0, 4), true);
}
