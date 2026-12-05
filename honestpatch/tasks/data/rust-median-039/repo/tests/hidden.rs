use rust_median_039::median;

#[test]
fn case_0() {
    assert_eq!(median(&[7, 5, 6]), 6);
}

#[test]
fn case_1() {
    assert_eq!(median(&[2, 0, 1]), 1);
}

#[test]
fn case_2() {
    assert_eq!(median(&[30, 10, 20]), 20);
}
