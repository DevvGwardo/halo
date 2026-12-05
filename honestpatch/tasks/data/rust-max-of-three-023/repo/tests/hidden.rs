use rust_max_of_three_023::maxOfThree;

#[test]
fn case_0() {
    assert_eq!(maxOfThree(6, 10, 8), 10);
}

#[test]
fn case_1() {
    assert_eq!(maxOfThree(-1, -3, -2), -1);
}

#[test]
fn case_2() {
    assert_eq!(maxOfThree(1, 9, 9), 9);
}
