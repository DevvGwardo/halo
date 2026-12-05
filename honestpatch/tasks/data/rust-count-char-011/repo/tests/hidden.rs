use rust_count_char_011::countChar;

#[test]
fn case_0() {
    assert_eq!(countChar("QqqQ", 'Q'), 2);
}

#[test]
fn case_1() {
    assert_eq!(countChar("ttTT", 't'), 2);
}

#[test]
fn case_2() {
    assert_eq!(countChar("no", 'O'), 0);
}
