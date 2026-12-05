use rust_partial_sum_001::partialSum;

#[test]
fn case_0() {
    assert_eq!(partialSum(&[10, 20, 30, 40], 3), 60);
}

#[test]
fn case_1() {
    assert_eq!(partialSum(&[], 0), 0);
}

#[test]
fn case_2() {
    assert_eq!(partialSum(&[-1, -2, -3], 2), -3);
}
