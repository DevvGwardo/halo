use rust_first_greater_017::firstGreater;

#[test]
fn case_0() {
    assert_eq!(firstGreater(&[1, 3, 5], 3), Some(2));
}

#[test]
fn case_1() {
    assert_eq!(firstGreater(&[2, 4], 10), None);
}

#[test]
fn case_2() {
    assert_eq!(firstGreater(&[7], 0), Some(0));
}
