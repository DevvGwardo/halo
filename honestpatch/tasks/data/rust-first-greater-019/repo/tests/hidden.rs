use rust_first_greater_019::firstGreater;

#[test]
fn case_0() {
    assert_eq!(firstGreater(&[6, 7, 8], 7), Some(2));
}

#[test]
fn case_1() {
    assert_eq!(firstGreater(&[], 0), None);
}

#[test]
fn case_2() {
    assert_eq!(firstGreater(&[9, 9, 9], 9), None);
}
