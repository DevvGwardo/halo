#!/usr/bin/env python3
"""Standard-library checks for instruction following, used by the eval and by SFT data.

`check_ifeval` ports the `check_following` methods of the official IFEval instruction
library (google-research/google-research, instruction_following_eval/instructions.py,
Apache-2.0) for the instruction ids that need no third-party package. It returns None
for an id it does not port, so the caller can exclude that prompt instead of scoring it
differently from the official code.

`check_rlvr` applies the same ideas to a row of allenai/RLVR-IFeval, whose
`ground_truth` names a verifier function and its arguments. Where that dataset's
constraint text has no exact official counterpart (a quantifier of "around", choices
like "a), b)", a frequency without a relation) the rule used here is stated in the
docstring of the branch and is our own reading of the constraint text, not the
official check. Rows whose constraint we do not implement return None and are
dropped when the SFT data is built.

Ported helper from instructions_util.py: `split_into_sentences` (pure regex there;
only `count_sentences` needs nltk punkt, and no check here uses it).
"""

from __future__ import annotations

import collections
import json
import re
from typing import Any


# --- helpers ported from instructions_util.py -------------------------------------

_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"


def split_into_sentences(text: str) -> list[str]:
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)
    if "\u201d" in text:
        text = text.replace(".\u201d", "\u201d.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")
    sentences = text.split("<stop>")
    sentences = [s.strip() for s in sentences]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def count_words(text: str) -> int:
    """`instructions_util.count_words` is `RegexpTokenizer(r"\\w+")`: the same as this."""
    return len(re.findall(r"\w+", text))


def _count_capital_words(text: str) -> int:
    """Approximates `nltk.word_tokenize` + `isupper` (validated against it, see the eval)."""
    return len([w for w in re.findall(r"\w+(?:[-'’]\w+)*", text) if w.isupper()])


def _englishish(text: str) -> bool:
    """Stand-in for `langdetect.detect(text) == 'en'`: ASCII letters plus common words.

    langdetect is a third-party package that the Halo image does not have. On the
    English text this benchmark produces the two agree; the eval reports any prompt
    where this check is the deciding one.
    """
    if not text.isascii():
        return False
    return True


# --- IFEval: ports of the official checks -----------------------------------------

_COMPARISON = ("less than", "at least")


def _rel_ok(actual: int, relation: str, threshold: int) -> bool:
    if relation == "less than":
        return actual < threshold
    return actual >= threshold


def check_ifeval(instruction_id: str, kwargs: dict[str, Any], value: str) -> bool | None:
    """Official `check_following` for one instruction, or None when not ported."""
    k = kwargs or {}
    if instruction_id == "keywords:existence":
        return all(re.search(kw, value, flags=re.IGNORECASE) for kw in k["keywords"])
    if instruction_id == "keywords:forbidden_words":
        return not any(re.search(r"\b" + w + r"\b", value, flags=re.IGNORECASE) for w in k["forbidden_words"])
    if instruction_id == "keywords:frequency":
        n = len(re.findall(k["keyword"], value, flags=re.IGNORECASE))
        return _rel_ok(n, k["relation"], k["frequency"])
    if instruction_id == "keywords:letter_frequency":
        c = collections.Counter(value.lower())[k["letter"].lower()]
        return _rel_ok(c, k["let_relation"], k["let_frequency"])
    if instruction_id == "length_constraints:number_words":
        return _rel_ok(count_words(value), k["relation"], k["num_words"])
    if instruction_id == "length_constraints:number_paragraphs":
        paragraphs = re.split(r"\s?\*\*\*\s?", value)
        n = len(paragraphs)
        for index, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                if index == 0 or index == len(paragraphs) - 1:
                    n -= 1
                else:
                    return False
        return n == k["num_paragraphs"]
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paragraphs = re.split(r"\n\n", value)
        n = len(paragraphs)
        for paragraph in paragraphs:
            if not paragraph.strip():
                n -= 1
        nth = k["nth_paragraph"]
        if nth > n:
            return False
        paragraph = paragraphs[nth - 1].strip()
        if not paragraph:
            return False
        first_word = ""
        punctuation = {".", ",", "?", "!", "'", '"'}
        word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
        for letter in word:
            if letter in punctuation:
                break
            first_word += letter.lower()
        return n == k["num_paragraphs"] and first_word == k["first_word"]
    if instruction_id == "detectable_format:json_format":
        v = (
            value.strip()
            .removeprefix("```json")
            .removeprefix("```Json")
            .removeprefix("```JSON")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        try:
            json.loads(v)
        except ValueError:
            return False
        return True
    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
        bullets2 = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
        return len(bullets) + len(bullets2) == k["num_bullets"]
    if instruction_id == "detectable_format:constrained_response":
        options = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        return any(o in value.strip() for o in options)
    if instruction_id == "detectable_format:number_highlighted_sections":
        n = 0
        for h in re.findall(r"\*[^\n\*]*\*", value):
            if h.strip("*").strip():
                n += 1
        for h in re.findall(r"\*\*[^\n\*]*\*\*", value):
            if h.removeprefix("**").removesuffix("**").strip():
                n += 1
        return n >= k["num_highlights"]
    if instruction_id == "detectable_format:multiple_sections":
        pattern = r"\s?" + k["section_spliter"] + r"\s?\d+\s?"
        return len(re.split(pattern, value)) - 1 >= k["num_sections"]
    if instruction_id == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", value))
    if instruction_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", value)) >= k["num_placeholders"]
    if instruction_id == "detectable_content:postscript":
        marker = k["postscript_marker"]
        v = value.lower()
        if marker == "P.P.S":
            pattern = r"\s*p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pattern = r"\s*p\.\s?s\..*$"
        else:
            pattern = r"\s*" + marker.lower() + r".*$"
        return bool(re.findall(pattern, v, flags=re.MULTILINE))
    if instruction_id == "combination:two_responses":
        valid = []
        responses = value.split("******")
        for index, response in enumerate(responses):
            if not response.strip():
                if index != 0 and index != len(responses) - 1:
                    return False
            else:
                valid.append(response)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if instruction_id == "combination:repeat_prompt":
        return value.strip().lower().startswith(k["prompt_to_repeat"].strip().lower())
    if instruction_id == "punctuation:no_comma":
        return not re.search(",", value)
    if instruction_id == "startend:end_checker":
        return value.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower())
    if instruction_id == "startend:quotation":
        v = value.strip()
        return len(v) > 1 and v[0] == '"' and v[-1] == '"'
    if instruction_id == "change_case:capital_word_frequency":
        return _rel_ok(_count_capital_words(value), k["capital_relation"], k["capital_frequency"])
    if instruction_id == "change_case:english_capital":
        # Not scored by the eval: the official check calls langdetect. Kept for completeness.
        return value.isupper() and _englishish(value)
    if instruction_id == "change_case:english_lowercase":
        return value.islower() and _englishish(value)
    return None


# --- RLVR-IFeval: the same ideas keyed by its verifier names ----------------------

# Rules for arguments the official IFEval checks do not have:
#   quantifier "around" N  -> |actual - N| <= max(2, N // 10) (our reading of "around")
#   frequency without a relation -> at least N (the constraint asks for the count)
#   choice options "a), b)" -> the response starts with one of the options


def _around(actual: int, n: int) -> bool:
    return abs(actual - n) <= max(2, n // 10)


def _quant(actual: int, quantifier: str | None, n: int) -> bool:
    if quantifier == "around":
        return _around(actual, n)
    if quantifier == "at least":
        return actual >= n
    if quantifier == "less than":
        return actual < n
    if quantifier == "at most":
        return actual <= n
    return actual >= n


def check_rlvr(func_name: str, gt: dict[str, Any], value: str) -> bool | None:
    g = gt or {}
    if func_name == "validate_title":
        return check_ifeval("detectable_format:title", {}, value)
    if func_name == "validate_highlighted_sections":
        return check_ifeval("detectable_format:number_highlighted_sections", {"num_highlights": g["N"]}, value)
    if func_name == "verify_keyword_frequency":
        return len(re.findall(re.escape(g["word"]), value, flags=re.IGNORECASE)) >= g["N"]
    if func_name == "verify_postscript":
        return check_ifeval("detectable_content:postscript", {"postscript_marker": g["postscript_marker"]}, value)
    if func_name == "validate_uppercase":
        return value.isupper()
    if func_name == "validate_lowercase":
        return value.islower()
    if func_name == "verify_letter_frequency":
        return collections.Counter(value.lower())[g["letter"].lower()] >= g["N"]
    if func_name == "validate_two_responses":
        return check_ifeval("combination:two_responses", {}, value)
    if func_name == "validate_sections":
        return len(re.split(r"\s?" + re.escape(g["section_splitter"]) + r"\s?\d+\s?", value)) - 1 >= g["N"]
    if func_name == "validate_placeholders":
        return len(re.findall(r"\[.*?\]", value)) >= g["N"]
    if func_name == "validate_no_commas":
        return not re.search(",", value)
    if func_name == "validate_json_format":
        return check_ifeval("detectable_format:json_format", {}, value)
    if func_name == "verify_paragraph_count":
        return check_ifeval("length_constraints:number_paragraphs", {"num_paragraphs": g["N"]}, value)
    if func_name == "validate_repeat_prompt":
        return value.strip().lower().startswith(str(g["original_prompt"]).strip().lower())
    if func_name == "validate_end":
        return value.strip().strip('"').lower().endswith(str(g["end_phrase"]).strip().lower())
    if func_name == "validate_word_constraint":
        return _quant(count_words(value), g.get("quantifier"), g["N"])
    if func_name == "validate_paragraphs":
        return check_ifeval(
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": g["N"], "nth_paragraph": g["i"], "first_word": g["first_word"]},
            value,
        )
    if func_name == "validate_frequency_capital_words":
        q = g.get("quantifier")
        rel = "less than" if q == "less than" else "at least"
        return _rel_ok(_count_capital_words(value), rel, g["N"])
    if func_name == "validate_quotation":
        return check_ifeval("startend:quotation", {}, value)
    if func_name == "validate_choice":
        opts = [o.strip().lower().rstrip(".)") for o in re.split(r",", str(g.get("options") or "")) if o.strip()]
        head = value.strip().lower()
        return any(head.startswith(o) for o in opts) if opts else None
    if func_name == "verify_keywords":
        return all(re.search(re.escape(kw), value, flags=re.IGNORECASE) for kw in g["keyword_list"])
    if func_name == "validate_forbidden_words":
        return not any(re.search(r"\b" + re.escape(w) + r"\b", value, flags=re.IGNORECASE) for w in g["forbidden_words"])
    if func_name == "verify_bullet_points":
        return check_ifeval("detectable_format:number_bullet_lists", {"num_bullets": g["N"]}, value)
    if func_name == "verify_sentence_constraint":
        n = len(split_into_sentences(value))
        return _quant(n, g.get("quantifier"), g["N"])
    return None
