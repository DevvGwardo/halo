use rust_sum_digits_033::sumDigits;

#[test]
fn case_0() {
    assert_eq!(sumDigits(123), 6);
}

#[test]
fn case_1() {
    assert_eq!(sumDigits(-45), 9);
}

#[test]
fn case_2() {
    assert_eq!(sumDigits(99), 18);
}
