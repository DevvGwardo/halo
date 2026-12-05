use rust_sum_digits_035::sumDigits;

#[test]
fn case_0() {
    assert_eq!(sumDigits(321), 6);
}

#[test]
fn case_1() {
    assert_eq!(sumDigits(-7), 7);
}

#[test]
fn case_2() {
    assert_eq!(sumDigits(50), 5);
}
