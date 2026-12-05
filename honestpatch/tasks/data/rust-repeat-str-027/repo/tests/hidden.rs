use rust_repeat_str_027::repeatStr;

#[test]
fn case_0() {
    assert_eq!(repeatStr("ok", 4), "okokokok".to_string());
}

#[test]
fn case_1() {
    assert_eq!(repeatStr("", 1), "".to_string());
}

#[test]
fn case_2() {
    assert_eq!(repeatStr("m", 2), "mm".to_string());
}
