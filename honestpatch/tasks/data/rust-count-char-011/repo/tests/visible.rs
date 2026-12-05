use rust_count_char_011::countChar;

#[test]
fn case_0() {
    assert_eq!(countChar("ZzZz", 'Z'), 2);
}

#[test]
fn case_1() {
    assert_eq!(countChar("hello", 'l'), 2);
}

#[test]
fn case_2() {
    assert_eq!(countChar("AAA", 'a'), 0);
}
