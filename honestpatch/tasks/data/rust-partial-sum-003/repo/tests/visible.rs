use rust_partial_sum_003::partialSum;

#[test]
fn case_0() {
    assert_eq!(partialSum(&[9, 8, 7], 1), 9);
}

#[test]
fn case_1() {
    assert_eq!(partialSum(&[4, 4], 0), 0);
}

#[test]
fn case_2() {
    assert_eq!(partialSum(&[1, 2], 2), 3);
}
