use rust_max_of_three_023::maxOfThree;

#[test]
fn case_0() {
    assert_eq!(maxOfThree(2, 2, 2), 2);
}

#[test]
fn case_1() {
    assert_eq!(maxOfThree(7, 8, 1), 8);
}

#[test]
fn case_2() {
    assert_eq!(maxOfThree(4, 4, 5), 5);
}
