use rust_pow_int_031::powInt;

#[test]
fn case_0() {
    assert_eq!(powInt(4, 2), 16);
}

#[test]
fn case_1() {
    assert_eq!(powInt(7, 0), 1);
}

#[test]
fn case_2() {
    assert_eq!(powInt(2, 5), 32);
}
