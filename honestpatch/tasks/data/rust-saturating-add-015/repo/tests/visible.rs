use rust_saturating_add_015::saturatingAdd;

#[test]
fn case_0() {
    assert_eq!(saturatingAdd(10, 10), 20);
}

#[test]
fn case_1() {
    assert_eq!(saturatingAdd(2147483647, 2147483647), 2147483647);
}

#[test]
fn case_2() {
    assert_eq!(saturatingAdd(2, 2), 4);
}
