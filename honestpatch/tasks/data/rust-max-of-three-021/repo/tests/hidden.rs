use rust_max_of_three_021::maxOfThree;

#[test]
fn case_0() {
    assert_eq!(maxOfThree(3, 3, 7), 7);
}

#[test]
fn case_1() {
    assert_eq!(maxOfThree(0, -1, -2), 0);
}

#[test]
fn case_2() {
    assert_eq!(maxOfThree(-5, -2, -9), -2);
}
