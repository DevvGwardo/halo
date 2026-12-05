use rust_saturating_add_015::saturatingAdd;

#[test]
fn case_0() {
    assert_eq!(saturatingAdd(-2147483648, -2147483648), -2147483648);
}

#[test]
fn case_1() {
    assert_eq!(saturatingAdd(7, -7), 0);
}

#[test]
fn case_2() {
    assert_eq!(saturatingAdd(2147483642, 10), 2147483647);
}
