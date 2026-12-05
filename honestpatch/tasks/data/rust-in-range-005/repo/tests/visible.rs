use rust_in_range_005::inRange;

#[test]
fn case_0() {
    assert_eq!(inRange(5, 5, 10), true);
}

#[test]
fn case_1() {
    assert_eq!(inRange(0, 5, 10), false);
}

#[test]
fn case_2() {
    assert_eq!(inRange(7, 5, 10), true);
}
