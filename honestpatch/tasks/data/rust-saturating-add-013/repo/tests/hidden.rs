use rust_saturating_add_013::saturatingAdd;

#[test]
fn case_0() {
    assert_eq!(saturatingAdd(-2147483648, -2), -2147483648);
}

#[test]
fn case_1() {
    assert_eq!(saturatingAdd(0, 0), 0);
}

#[test]
fn case_2() {
    assert_eq!(saturatingAdd(-5, 3), -2);
}
