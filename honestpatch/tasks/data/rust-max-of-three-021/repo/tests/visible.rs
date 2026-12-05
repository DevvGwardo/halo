use rust_max_of_three_021::maxOfThree;

#[test]
fn case_0() {
    assert_eq!(maxOfThree(1, 5, 3), 5);
}

#[test]
fn case_1() {
    assert_eq!(maxOfThree(9, 2, 4), 9);
}

#[test]
fn case_2() {
    assert_eq!(maxOfThree(0, 0, 1), 1);
}
