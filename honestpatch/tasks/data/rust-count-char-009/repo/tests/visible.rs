use rust_count_char_009::countChar;

#[test]
fn case_0() {
    assert_eq!(countChar("AbabA", 'a'), 1);
}

#[test]
fn case_1() {
    assert_eq!(countChar("banana", 'n'), 2);
}

#[test]
fn case_2() {
    assert_eq!(countChar("Gemma", 'm'), 2);
}
