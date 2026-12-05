use rust_repeat_str_025::repeatStr;

#[test]
fn case_0() {
    assert_eq!(repeatStr("z", 3), "zzz".to_string());
}

#[test]
fn case_1() {
    assert_eq!(repeatStr("", 5), "".to_string());
}

#[test]
fn case_2() {
    assert_eq!(repeatStr("q", 1), "q".to_string());
}
