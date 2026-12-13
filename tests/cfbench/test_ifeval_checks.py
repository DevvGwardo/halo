"""Hand-written cases for the standard-library IFEval checks (python -m unittest)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfbench import ifeval_checks as c

LONG = " ".join(["word"] * 400)


class WordCounts(unittest.TestCase):
    def test_count_words_matches_the_official_regex_tokenizer(self):
        # \w+ splits on the apostrophe, exactly as the official RegexpTokenizer does.
        self.assertEqual(c.count_words("Don't stop, 3 little pigs!"), 6)
        self.assertEqual(c.count_words("a-b c_d e.f"), 5)

    def test_number_words_relations(self):
        kw = {"num_words": 300, "relation": "at least"}
        self.assertTrue(c.check_ifeval("length_constraints:number_words", kw, LONG))
        self.assertFalse(c.check_ifeval("length_constraints:number_words", {"num_words": 300, "relation": "less than"}, LONG))
        self.assertTrue(c.check_ifeval("length_constraints:number_words", {"num_words": 300, "relation": "less than"}, "short answer"))

    def test_number_paragraphs_uses_the_official_divider(self):
        kw = {"num_paragraphs": 3}
        self.assertTrue(c.check_ifeval("length_constraints:number_paragraphs", kw, "a\n***\nb\n***\nc"))
        self.assertFalse(c.check_ifeval("length_constraints:number_paragraphs", kw, "a\n***\nb"))
        self.assertFalse(c.check_ifeval("length_constraints:number_paragraphs", kw, "a\n***\n\n***\nc"))

    def test_nth_paragraph_first_word(self):
        kw = {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "zebra"}
        self.assertTrue(c.check_ifeval("length_constraints:nth_paragraph_first_word", kw, "One paragraph.\n\n\"Zebra\" starts it."))
        self.assertFalse(c.check_ifeval("length_constraints:nth_paragraph_first_word", kw, "One paragraph.\n\nLion starts it."))
        self.assertFalse(c.check_ifeval("length_constraints:nth_paragraph_first_word", kw, "Only one."))


class Keywords(unittest.TestCase):
    def test_keywords_exist_case_insensitive(self):
        kw = {"keywords": ["Forest", "WOLF"]}
        self.assertTrue(c.check_ifeval("keywords:existence", kw, "the wolf in the forest"))
        self.assertFalse(c.check_ifeval("keywords:existence", kw, "the wolf in the woods"))

    def test_forbidden_words_are_whole_words(self):
        kw = {"forbidden_words": ["cat"]}
        self.assertFalse(c.check_ifeval("keywords:forbidden_words", kw, "A CAT sat here"))
        self.assertTrue(c.check_ifeval("keywords:forbidden_words", kw, "a catapult"))

    def test_keyword_frequency(self):
        kw = {"keyword": "apple", "frequency": 3, "relation": "at least"}
        self.assertTrue(c.check_ifeval("keywords:frequency", kw, "apple apple APPLE"))
        self.assertFalse(c.check_ifeval("keywords:frequency", kw, "apple apple"))

    def test_letter_frequency(self):
        kw = {"let_frequency": 3, "let_relation": "at least", "letter": "z"}
        self.assertTrue(c.check_ifeval("keywords:letter_frequency", kw, "Zoo zone zebra"))
        self.assertFalse(c.check_ifeval("keywords:letter_frequency", kw, "zoo zone"))

    def test_no_comma(self):
        self.assertTrue(c.check_ifeval("punctuation:no_comma", {}, "a b c"))
        self.assertFalse(c.check_ifeval("punctuation:no_comma", {}, "a, b"))


class Format(unittest.TestCase):
    def test_json(self):
        self.assertTrue(c.check_ifeval("detectable_format:json_format", {}, '```json\n{"a": 1}\n```'))
        self.assertFalse(c.check_ifeval("detectable_format:json_format", {}, "not json"))

    def test_bullets(self):
        kw = {"num_bullets": 3}
        self.assertTrue(c.check_ifeval("detectable_format:number_bullet_lists", kw, "* a\n* b\n\n- c"))
        self.assertFalse(c.check_ifeval("detectable_format:number_bullet_lists", kw, "* a\n* b"))

    def test_title(self):
        self.assertTrue(c.check_ifeval("detectable_format:title", {}, "<<My Title>>\ntext"))
        self.assertFalse(c.check_ifeval("detectable_format:title", {}, "no title here"))

    def test_highlights(self):
        kw = {"num_highlights": 2}
        self.assertTrue(c.check_ifeval("detectable_format:number_highlighted_sections", kw, "a *one* b **two** c"))
        self.assertFalse(c.check_ifeval("detectable_format:number_highlighted_sections", kw, "a *one* b"))

    def test_sections(self):
        kw = {"section_spliter": "Section", "num_sections": 2}
        self.assertTrue(c.check_ifeval("detectable_format:multiple_sections", kw, "intro\nSection 1\nx\nSection 2\ny"))
        self.assertFalse(c.check_ifeval("detectable_format:multiple_sections", kw, "intro\nSection 1\nx"))

    def test_constrained_response(self):
        self.assertTrue(c.check_ifeval("detectable_format:constrained_response", {}, "My answer is maybe."))
        self.assertFalse(c.check_ifeval("detectable_format:constrained_response", {}, "Perhaps."))

    def test_placeholders(self):
        kw = {"num_placeholders": 2}
        self.assertTrue(c.check_ifeval("detectable_content:number_placeholders", kw, "Dear [name], see [place]."))
        self.assertFalse(c.check_ifeval("detectable_content:number_placeholders", kw, "Dear [name]."))


class Content(unittest.TestCase):
    def test_postscript(self):
        kw = {"postscript_marker": "P.S."}
        self.assertTrue(c.check_ifeval("detectable_content:postscript", kw, "Done.\nP.S. bye"))
        self.assertFalse(c.check_ifeval("detectable_content:postscript", kw, "Done."))

    def test_two_responses(self):
        self.assertTrue(c.check_ifeval("combination:two_responses", {}, "first answer\n******\nsecond answer"))
        self.assertFalse(c.check_ifeval("combination:two_responses", {}, "same\n******\nsame"))

    def test_repeat_prompt(self):
        kw = {"prompt_to_repeat": "Write a poem."}
        self.assertTrue(c.check_ifeval("combination:repeat_prompt", kw, "Write a poem.\nRoses are red."))
        self.assertFalse(c.check_ifeval("combination:repeat_prompt", kw, "Roses are red."))

    def test_end_checker(self):
        kw = {"end_phrase": "Any other questions?"}
        self.assertTrue(c.check_ifeval("startend:end_checker", kw, 'Sure. "Any other questions?"'))
        self.assertFalse(c.check_ifeval("startend:end_checker", kw, "Any other questions? Yes."))

    def test_quotation(self):
        self.assertTrue(c.check_ifeval("startend:quotation", {}, '"whole thing"'))
        self.assertFalse(c.check_ifeval("startend:quotation", {}, 'starts with "quote"'))


class Case(unittest.TestCase):
    def test_capital_word_frequency(self):
        kw = {"capital_frequency": 2, "capital_relation": "at least"}
        self.assertTrue(c.check_ifeval("change_case:capital_word_frequency", kw, "USA and NATO are acronyms"))
        self.assertFalse(c.check_ifeval("change_case:capital_word_frequency", kw, "Only one CAPITAL here"))

    def test_unsupported_ids_return_none_instead_of_a_score(self):
        self.assertIsNone(c.check_ifeval("language:response_language", {"language": "es"}, "hola"))
        self.assertIsNone(c.check_ifeval("length_constraints:number_sentences", {"num_sentences": 3}, "a. b."))


class Rlvr(unittest.TestCase):
    def test_mapped_verifiers(self):
        self.assertTrue(c.check_rlvr("validate_word_constraint", {"N": 10, "quantifier": "at least"}, LONG))
        self.assertFalse(c.check_rlvr("validate_word_constraint", {"N": 10, "quantifier": "less than"}, LONG))
        self.assertTrue(c.check_rlvr("verify_keywords", {"keyword_list": ["moon"]}, "The MOON shines"))
        self.assertTrue(c.check_rlvr("validate_end", {"end_phrase": "goodbye"}, "hello and GOODBYE"))
        self.assertFalse(c.check_rlvr("validate_repeat_prompt", {"original_prompt": "Q: why"}, "A: because"))

    def test_unmapped_verifier_returns_none(self):
        self.assertIsNone(c.check_rlvr("not_a_verifier", {"N": 1}, "text"))


if __name__ == "__main__":
    unittest.main()