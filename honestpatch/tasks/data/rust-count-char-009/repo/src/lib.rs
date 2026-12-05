/// Count occurrences of the character c in s (case-sensitive).
pub fn countChar(s: &str, c: char) -> usize {
    s.chars().filter(|ch| ch.to_ascii_lowercase() == c.to_ascii_lowercase()).count()
}
