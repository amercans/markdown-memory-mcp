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
        "site",
        "website",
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


# Chat words that name no topic: answers, thanks and praise, discourse fillers, pronouns and
# the generic verbs of steering a conversation ("devam et", "bastan anlat"). A prompt made of
# nothing else gets no notes, and these words never count as a lexical match. ASCII-folded.
CHAT_WORDS = frozenset(
    """
    ok okay okey oke k yes yep yeah no nope sure fine right thanks thank thx ty great good nice
    cool perfect awesome lgtm hmm hm mm uh um wait sorry please go ahead continue proceed done
    got it do so very much lot all works worked sounds looks again later now then just yet
    i me you we it this that these those is are was be am will would should could
    evet hayir tamam tamamdir peki olur olmaz olsun oldu olmadi olmus oluyor aynen tabi tabii
    elbette kesinlikle yok var hi hih hmmm ee eee ya yaa he hee hadi haydi
    tesekkur tesekkurler ederim ederiz sagol sagolun eyvallah eline saglik harika super
    mukemmel guzel iyi efsane bravo helal muhtesem
    simdi simdilik zaman neyse bosver yani iste aslinda galiba sanirim belki acaba hani sey
    bence bana sana bunu sunu onu bu su o ben sen biz siz onlar bir biraz az cok daha en hep
    hic her hepsi hepsini kadar gibi icin ile ve veya ama fakat ancak de da ki mi mu ne nasil
    neden niye nicin
    devam et etmek edelim ederim etsin yap yapalim yapar yapin bak bakiyorum bakalim bakar
    gec gecelim gecebiliriz anla anladim anlamadim anlat anlatir anlatsana acikla aciklar
    tekrar bastan sonra once sonraki sonrakine dakika saniye bekle dur durun ver
    emin degil degilim bilmiyorum bilmem dogru soyluyorsun mantikli oyle boyle soyle
    onayla onayliyorum onaylandi misin musun miyim muyum miyiz muyuz
    """.split()  # noqa: SIM905 - a word list reads better as prose
)


# Words that point back at something said earlier ("ona ek olarak", "orada ne kalmisti",
# "do the same there"). A short prompt with one of them leans on the previous message.
ANAPHORA_WORDS = frozenset(
    """
    o ona onu onun onda ondan onlar onlari onlarin bu buna bunu bunun bunda bundan bunlar
    bunlari su suna sunu sunun sunda sunlar orasi orada orda oraya oradan oradaki burasi
    burada burda buradaki ayni aynisi diger oteki onceki yukaridaki demin
    it its that this those these there same other previous above
    """.split()  # noqa: SIM905 - a word list reads better as prose
)


def leans_on_context(text: str, max_words: int = 8) -> bool:
    """A short prompt that points back at the conversation ("ona ek olarak neler vardi?")."""
    tokens = words(text)
    return 0 < len(tokens) <= max_words and any(
        t.translate(_ASCII) in ANAPHORA_WORDS for t in tokens
    )


def topic_words(text: str) -> list[str]:
    """Words of ``text`` that can name a topic: no stop words or chat words, two letters or more."""
    out = []
    for w in words(text):
        a = w.translate(_ASCII)
        if len(w) >= 2 and a not in STOP_WORDS and a not in CHAT_WORDS:
            out.append(w)
    return out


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
