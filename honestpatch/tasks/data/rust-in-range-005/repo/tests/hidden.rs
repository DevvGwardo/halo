use rust_in_range_005::inRange;

#[test]
fn case_0() {
    assert_eq!(inRange(3, 3, 9), true);
}

#[test]
fn case_1() {
    assert_eq!(inRange(11, 5, 10), false);
}

#[test]
fn case_2() {
    assert_eq!(inRange(-3, -5, -1), true);
}
