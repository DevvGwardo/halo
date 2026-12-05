use rust_pow_int_029::powInt;

#[test]
fn case_0() {
    assert_eq!(powInt(2, 3), 8);
}

#[test]
fn case_1() {
    assert_eq!(powInt(5, 0), 1);
}

#[test]
fn case_2() {
    assert_eq!(powInt(3, 2), 9);
}
