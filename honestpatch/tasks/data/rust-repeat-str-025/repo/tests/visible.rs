use rust_repeat_str_025::repeatStr;

#[test]
fn case_0() {
    assert_eq!(repeatStr("ab", 2), "abab".to_string());
}

#[test]
fn case_1() {
    assert_eq!(repeatStr("x", 0), "".to_string());
}

#[test]
fn case_2() {
    assert_eq!(repeatStr("hi", 1), "hi".to_string());
}
