use rust_repeat_str_027::repeatStr;

#[test]
fn case_0() {
    assert_eq!(repeatStr("na", 2), "nana".to_string());
}

#[test]
fn case_1() {
    assert_eq!(repeatStr("!", 0), "".to_string());
}

#[test]
fn case_2() {
    assert_eq!(repeatStr("go", 3), "gogogo".to_string());
}
