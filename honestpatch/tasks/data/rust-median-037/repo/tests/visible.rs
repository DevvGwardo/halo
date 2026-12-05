use rust_median_037::median;

#[test]
fn case_0() {
    assert_eq!(median(&[3, 1, 2]), 2);
}

#[test]
fn case_1() {
    assert_eq!(median(&[5, 9, 7]), 7);
}

#[test]
fn case_2() {
    assert_eq!(median(&[0, 0, 2]), 0);
}
