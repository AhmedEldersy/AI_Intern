import re

_LETTERS = {"a": "A", "b": "B", "c": "C", "d": "D", "أ": "A", "ا": "A", "ب": "B", "ج": "C", "د": "D"}
_PREFIX = re.compile(r"^\s*(?:answer|ans|option|choice|الاجابة|الإجابة|الخيار|اختيار)\s*[:\-=]?\s*", re.IGNORECASE)
_CHOICE = re.compile(r"^\(?\s*([A-Da-dأابجد])\s*[\).:\-]?(?:\s|$)")
_OPTION_PREFIX = re.compile(r"^\s*\(?[A-Da-d]\s*[\).:\-]\s+")

TRUE_WORDS = {"true", "t", "yes", "y", "correct", "صح", "صحيح", "صحيحة", "نعم", "right"}
FALSE_WORDS = {"false", "f", "no", "n", "incorrect", "wrong", "خطأ", "خطا", "غلط", "خاطئ", "خاطئة", "لا"}


def strip_option_prefix(option: str) -> str:
    return _OPTION_PREFIX.sub("", option).strip()


def normalize_choice(answer: str, options: list[str] | None = None) -> str | None:
    text = _PREFIX.sub("", answer.strip())
    match = _CHOICE.match(text)
    if match:
        return _LETTERS.get(match.group(1).lower(), _LETTERS.get(match.group(1)))
    if options:
        folded = text.casefold().strip(" .")
        for index, option in enumerate(options):
            if folded and folded == strip_option_prefix(option).casefold().strip(" ."):
                return "ABCD"[index]
    return None


def normalize_bool(answer: str) -> str | None:
    text = re.sub(r"[\s\.\!\؟\?\)\(]+", " ", answer.strip().lower()).strip()
    first = text.split(" ")[0] if text else ""
    if text in TRUE_WORDS or first in TRUE_WORDS:
        return "True"
    if text in FALSE_WORDS or first in FALSE_WORDS:
        return "False"
    return None


_MARKER = re.compile(r"(?:(?<=\s)|^)(?:q|س)?\s*(\d{1,2})\s*[\).:=\-–—](?!\d)\s*", re.IGNORECASE | re.MULTILINE)
_TRAILING = re.compile(r"[\s,;؛،]+$")


def parse_numbered_answers(text: str, question_count: int) -> dict[int, str]:
    answers: dict[int, str] = {}
    markers = []
    last = 0
    for match in _MARKER.finditer(text):
        number = int(match.group(1))
        if 1 <= number <= question_count and number > last:
            markers.append((number, match.start(), match.end()))
            last = number
    for position, (number, _, end) in enumerate(markers):
        stop = markers[position + 1][1] if position + 1 < len(markers) else len(text)
        value = _TRAILING.sub("", text[end:stop]).strip()
        if value:
            answers[number] = value
    if not answers and question_count == 1 and text.strip():
        answers[1] = text.strip()
    return answers
