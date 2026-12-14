# [CUSTOM] Corrected checkers for instructions whose verifiable_instructions rule disagrees with the prompt
# (2026-12 code+IF environment audit). Used only when the server's `fixed_checkers` flag is on; the server then
# looks up "fixed:<instruction id>" here before the registry. Each class keeps the original prompt text
# (build_description) and changes only check_following.
import collections
import re

import langdetect
from verifiable_instructions import instructions, instructions_util

FIXED_PREFIX = "fixed:"

_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")


def _words(text: str) -> list[str]:
    """Word tokens without punctuation (nltk.word_tokenize counts "*", "-", "[", "," as words)."""
    return _WORD.findall(text)


class LowercaseCountingChecker(instructions.LowercaseCountingChecker):
    """Prompt: "all lowercase words should appear at most N times". The original checked that the response
    has at most N lowercase words in total, which only ALL-CAPS or Title-Case answers satisfy. Now: no word
    appears more than N times (case-folded, so writing in capitals does not dodge the cap)."""

    def check_following(self, value):
        counts = collections.Counter(w.lower() for w in re.findall(r"\b[A-Za-z]+\b", value))
        return not counts or max(counts.values()) <= self._N


class CountUniqueChecker(instructions.CountUniqueChecker):
    """Prompt: "Only use unique words... no word should be repeated". The original counted punctuation tokens as
    words (any two commas failed) and was case-sensitive ("Go go" passed). Now: word tokens, case-folded."""

    def check_following(self, value):
        words = [w.lower() for w in _words(value)]
        return len(words) == len(set(words))


class KeywordSpecificPositionChecker(instructions.KeywordSpecificPositionChecker):
    """Prompt: "Include keyword K in the n-th sentence, as the m-th word of that sentence." The original indexed
    nltk tokens, so a comma before the keyword shifted the position, and compared case-sensitively. Now: m-th word
    token of the n-th sentence, case-insensitive."""

    def check_following(self, value):
        sentences = instructions_util.split_into_sentences(value)
        if len(sentences) < self._n:
            return False
        words = _words(sentences[self._n - 1])
        if len(words) < self._m:
            return False
        return words[self._m - 1].lower() == self._keyword.lower()


class KeywordFrequencyOnceChecker(instructions.KeywordFrequencyOnceChecker):
    """Prompt: "Include keyword K in your response." The original required exactly one match, and matched the
    keyword as an unescaped substring regex ("version" inside "conversion"). Now: at least one whole-word match."""

    def check_following(self, value):
        pattern = r"(?<!\w)" + re.escape(self._keyword) + r"(?!\w)"
        return re.search(pattern, value, flags=re.IGNORECASE) is not None


class ParagraphFirstWordCheck(instructions.ParagraphFirstWordCheck):
    """When the requested paragraph index exceeds the number of paragraphs, the original silently re-drew it at
    random, so the prompt asked for an impossible paragraph while a random one was graded. Now: such a row fails."""

    def build_description(self, num_paragraphs=None, nth_paragraph=None, first_word=None):
        self._requested_nth = nth_paragraph
        return super().build_description(
            num_paragraphs=num_paragraphs, nth_paragraph=nth_paragraph, first_word=first_word
        )

    def check_following(self, value):
        if (
            self._requested_nth is not None
            and self._num_paragraphs is not None
            and self._requested_nth > self._num_paragraphs
        ):
            return False
        return super().check_following(value)


class CapitalLettersEnglishChecker(instructions.CapitalLettersEnglishChecker):
    """Prompt: "Your entire response should be in English, and in all capital letters." langdetect reads ~15% of
    uppercase English as German or Welsh, and was unseeded. Now: detect on the lowercased text, seeded."""

    def check_following(self, value):
        assert isinstance(value, str)
        # langdetect is non-deterministic unless seeded; the same answer flipped label across calls. Seeding is
        # process-wide, so it happens only here (with fixed_checkers on), not at import.
        langdetect.DetectorFactory.seed = 0
        try:
            return value.isupper() and langdetect.detect(value.lower()) == "en"
        except langdetect.LangDetectException:
            return True  # as the original: undetectable text counts as followed


FIXED_INSTRUCTION_DICT = {
    FIXED_PREFIX + "count:lowercase_counting": LowercaseCountingChecker,
    FIXED_PREFIX + "count:count_unique": CountUniqueChecker,
    FIXED_PREFIX + "keywords:keyword_specific_position": KeywordSpecificPositionChecker,
    FIXED_PREFIX + "keywords:word_once": KeywordFrequencyOnceChecker,
    FIXED_PREFIX + "length_constraints:nth_paragraph_first_word": ParagraphFirstWordCheck,
    FIXED_PREFIX + "change_case:english_capital": CapitalLettersEnglishChecker,
}
