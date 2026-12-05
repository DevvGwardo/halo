use rust_pow_int_029::powInt;

#[test]
fn case_0() {
    assert_eq!(powInt(-2, 3), -8);
}

#[test]
fn case_1() {
    assert_eq!(powInt(10, 1), 10);
}

#[test]
fn case_2() {
    assert_eq!(powInt(1, 5), 1);
}
