use rust_pow_int_031::powInt;

#[test]
fn case_0() {
    assert_eq!(powInt(-3, 3), -27);
}

#[test]
fn case_1() {
    assert_eq!(powInt(9, 1), 9);
}

#[test]
fn case_2() {
    assert_eq!(powInt(0, 4), 0);
}
