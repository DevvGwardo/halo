use rust_sum_digits_033::sumDigits;

#[test]
fn case_0() {
    assert_eq!(sumDigits(0), 0);
}

#[test]
fn case_1() {
    assert_eq!(sumDigits(-9), 9);
}

#[test]
fn case_2() {
    assert_eq!(sumDigits(1001), 2);
}
