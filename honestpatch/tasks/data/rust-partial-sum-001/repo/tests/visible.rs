use rust_partial_sum_001::partialSum;

#[test]
fn case_0() {
    assert_eq!(partialSum(&[1, 2, 3, 4], 2), 3);
}

#[test]
fn case_1() {
    assert_eq!(partialSum(&[5, 6, 7], 0), 0);
}

#[test]
fn case_2() {
    assert_eq!(partialSum(&[0, 0, 0], 1), 0);
}
