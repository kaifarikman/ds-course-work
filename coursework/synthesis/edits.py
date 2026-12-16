"""Осторожные словарные правки SMS: сокращения и полные формы, которые в SMS значат одно и то же."""

import re

# эти формы в SMS значат одно и то же; в примере правится только один фрагмент
# отдельные числа, маркеры контактов, команды заглавными и коды в кавычках не правятся
FORMS = [
    ("please", "pls"),
    ("thanks", "thx"),
    ("message", "msg"),
    ("tomorrow", "tmrw"),
    ("okay", "ok"),
    ("tonight", "tonite"),
    ("do not", "don't"),
    ("cannot", "can't"),
    ("will not", "won't"),
    ("are not", "aren't"),
    ("did not", "didn't"),
    ("does not", "doesn't"),
    ("we are", "we're"),
    ("you are", "you're"),
    ("they are", "they're"),
    ("we have", "we've"),
    ("you have", "you've"),
    ("I am", "I'm"),
    ("I will", "I'll"),
    ("it is", "it's"),
]
# «it's» может значить и «it has»: сокращаем только «it is», где смысл однозначен
EDITS = {a.lower(): b for a, b in FORMS}
EDITS.update({b.lower(): a for a, b in FORMS if b != "it's"})
PATTERN = re.compile(
    r"(?<![\w'-])(?:" + "|".join(re.escape(s) for s in sorted(EDITS, key=len, reverse=True)) + r")(?![\w'-])", re.I
)
PROTECTED = re.compile(r"<[^>]*>|&\w+;|(?:https?://|www\.)\S+|\S+@\S+|[\"“][^\"”]*[\"”]|(?<!\w)'[^'\n]+'(?!\w)", re.I)


def candidates(text):
    protected = [m.span() for m in PROTECTED.finditer(text)]
    for m in PATTERN.finditer(text):
        word = m.group()
        if word.isupper() or any(a < m.end() and b > m.start() for a, b in protected):
            continue
        # сокращаем вспомогательное have только там, где следующее причастие однозначно
        if word.lower() in {"we have", "you have"} and not re.match(
            r"\s+(?:been|won|done|received|seen|finished)\b", text[m.end() :], re.I
        ):
            continue
        replacement = EDITS[word.lower()]
        if word[0].isupper():
            replacement = replacement[0].upper() + replacement[1:]
        yield text[: m.start()] + replacement + text[m.end() :], word, replacement
