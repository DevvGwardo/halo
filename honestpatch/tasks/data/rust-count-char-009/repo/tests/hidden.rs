use rust_count_char_009::countChar;

#[test]
fn case_0() {
    assert_eq!(countChar("aAaA", 'A'), 2);
}

#[test]
fn case_1() {
    assert_eq!(countChar("Mississippi", 's'), 4);
}

#[test]
fn case_2() {
    assert_eq!(countChar("", 'x'), 0);
}
