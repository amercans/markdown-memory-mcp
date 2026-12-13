"""Text normalisation shared by BM25 and the hook's skip rules.

Folding is deliberately crude. The same pipeline runs on documents and queries, so a
consistent fold matters more than linguistic correctness.
"""

from __future__ import annotations

import re
import unicodedata

STEM_LENGTH = 5

# str.lower() maps "I" to "i" but leaves the Turkish capital dotted I (U+0130) as "i" plus a
# combining dot, and the dotless small i (U+0131) as it is. Mapping all three to a plain "i"
# makes "ISTANBUL", the dotted-capital spelling and "istanbul" the same token.
_I_FOLD = str.maketrans({"\u0130": "i", "I": "i", "\u0131": "i"})
_WORD = re.compile(r"\w+")


def fold(text: str) -> str:
    """NFC-normalise, map the dotted and dotless I variants to "i", lowercase."""
    return unicodedata.normalize("NFC", text).translate(_I_FOLD).lower()


def words(text: str) -> list[str]:
    """Folded word tokens of any length, with underscores treated as separators."""
    return _WORD.findall(fold(text).replace("_", " "))


def stem(token: str) -> str:
    """Prefix stem. Works acceptably for agglutinative languages such as Turkish."""
    return token[:STEM_LENGTH]


def tokenize(text: str) -> list[str]:
    """Stemmed tokens of length >= 2, in order and with repeats."""
    return [stem(w) for w in words(text) if len(w) >= 2]


# Note file names are usually written without Turkish letters ("isler" for "işler"), so name
# matching compares ASCII-folded stems on both sides.
_ASCII = str.maketrans(
    {"ş": "s", "ç": "c", "ğ": "g", "ö": "o", "ü": "u", "â": "a", "î": "i", "û": "u"}
)

# Words that say what kind of note it is rather than what it is about, and names of files
# that every vault has.
GENERIC_NAME_WORDS = frozenset(
    [
        "proje",
        "project",
        "notes",
        "note",
        "notlar",
        "referans",
        "reference",
        "ref",
        "feedback",
        "plan",
        "index",
        "memory",
        "log",
        "schema",
        "readme",
    ]
)

# Function words that do not make two paragraphs about the same thing.
STOP_WORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "how",
        "are",
        "was",
        "were",
        "have",
        "has",
        "not",
        "but",
        "you",
        "your",
        "can",
        "ve",
        "ile",
        "icin",
        "gibi",
        "daha",
        "olan",
        "ama",
        "veya",
        "cok",
        "bir",
        "bu",
        "su",
    ]
)


def ascii_fold(word: str) -> str:
    """``fold`` plus Turkish letters mapped to ASCII, for comparing with hand-typed lists."""
    return fold(word).translate(_ASCII)


def ascii_words(text: str) -> set[str]:
    """ASCII-folded words of ``text`` (length >= 2)."""
    return {w.translate(_ASCII) for w in words(text) if len(w) >= 2}


def name_words(file_stem: str) -> set[str]:
    """Topic words of a note's file name: no generic words, numbers, dates or hashes."""
    return {
        w
        for w in ascii_words(file_stem.replace("-", " "))
        if w not in GENERIC_NAME_WORDS and not any(c.isdigit() for c in w)
    }


def covers(topic: str, query_words: set[str], single: bool) -> bool:
    """Whether the query names ``topic``: the same word, or for a name of several words
    also an inflected form ("uygulamasi" for "uygulama"). A one-word name must match
    exactly, so that "temizle" does not pick ``temizdeniz.md``."""
    if topic in query_words:
        return True
    return not single and len(topic) >= 4 and any(q.startswith(topic) for q in query_words)


def content_stems(text: str) -> set[str]:
    """Stems of the words that carry meaning: no stop words, at least three letters."""
    return {stem(w) for w in words(text) if len(w) >= 3 and ascii_fold(w) not in STOP_WORDS}
