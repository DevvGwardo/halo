use rust_median_039::median;

#[test]
fn case_0() {
    assert_eq!(median(&[4, 2, 6]), 4);
}

#[test]
fn case_1() {
    assert_eq!(median(&[1, 2, 3]), 2);
}

#[test]
fn case_2() {
    assert_eq!(median(&[10, 12, 11]), 11);
}
