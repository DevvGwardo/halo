use rust_first_greater_019::firstGreater;

#[test]
fn case_0() {
    assert_eq!(firstGreater(&[10, 20, 30], 20), Some(2));
}

#[test]
fn case_1() {
    assert_eq!(firstGreater(&[0], 1), None);
}

#[test]
fn case_2() {
    assert_eq!(firstGreater(&[4, 4, 5], 4), Some(2));
}
