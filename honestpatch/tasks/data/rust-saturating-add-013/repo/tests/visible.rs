use rust_saturating_add_013::saturatingAdd;

#[test]
fn case_0() {
    assert_eq!(saturatingAdd(5, 7), 12);
}

#[test]
fn case_1() {
    assert_eq!(saturatingAdd(2147483647, 1), 2147483647);
}

#[test]
fn case_2() {
    assert_eq!(saturatingAdd(3, -4), -1);
}
