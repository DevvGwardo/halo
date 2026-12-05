use rust_sum_digits_035::sumDigits;

#[test]
fn case_0() {
    assert_eq!(sumDigits(-10), 1);
}

#[test]
fn case_1() {
    assert_eq!(sumDigits(8), 8);
}

#[test]
fn case_2() {
    assert_eq!(sumDigits(20002), 4);
}
