use rust_first_greater_017::firstGreater;

#[test]
fn case_0() {
    assert_eq!(firstGreater(&[5, 5, 6], 5), Some(2));
}

#[test]
fn case_1() {
    assert_eq!(firstGreater(&[1, 2, 3], 2), Some(2));
}

#[test]
fn case_2() {
    assert_eq!(firstGreater(&[8, 8], 8), None);
}
