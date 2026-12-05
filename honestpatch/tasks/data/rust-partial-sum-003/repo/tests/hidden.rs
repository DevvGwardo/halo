use rust_partial_sum_003::partialSum;

#[test]
fn case_0() {
    assert_eq!(partialSum(&[100, 200, 300], 2), 300);
}

#[test]
fn case_1() {
    assert_eq!(partialSum(&[7], 1), 7);
}

#[test]
fn case_2() {
    assert_eq!(partialSum(&[5, 5, 5, 5], 0), 0);
}
