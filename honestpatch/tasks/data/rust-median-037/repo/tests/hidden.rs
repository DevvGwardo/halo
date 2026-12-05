use rust_median_037::median;

#[test]
fn case_0() {
    assert_eq!(median(&[1, 3, 2]), 2);
}

#[test]
fn case_1() {
    assert_eq!(median(&[9, 0, 5]), 5);
}

#[test]
fn case_2() {
    assert_eq!(median(&[8, 6, 7]), 7);
}
