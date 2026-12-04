"""Sorani text normalisation.

The network works with 33 characters. Internally the letter heh is ھ (U+06BE), because ه and ھ look the same
in handwriting and were merged for training. For display, see to_standard().
"""
import re
import unicodedata

# Arabic diacritics (harakat, tanwin, shadda, sukun, superscript alef). Central Kurdish spelling does not use them,
# and the network cannot output them.
_DIACRITICS = re.compile("[ً-ْٰ]")
_ZERO_WIDTH = ("‌", "‍", "‎", "‏")


def normalize(s):
    """Internal form used for the training labels, word lists and error rates.

    NFC; Arabic yeh and kaf to their Kurdish forms; tatweel, zero-width marks, diacritics and spaces removed;
    heh (ه, U+0647) written as ھ (U+06BE).
    """
    s = unicodedata.normalize("NFC", str(s))
    s = s.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("ـ", "")
    for z in _ZERO_WIDTH:
        s = s.replace(z, "")
    s = _DIACRITICS.sub("", s)
    s = s.replace("ه", "ھ")
    return "".join(ch for ch in s if not ch.isspace())


def to_standard(s):
    """Internal form -> standard Sorani spelling for display.

    Word-final ھ is shown as the vowel ە (the rule of version 2 of the Sorani-HWord labels); every other ھ is
    written as ه (U+0647). Words from a word list keep the spelling of the list instead (see Lexicon.display).
    """
    if s.endswith("ھ"):
        s = s[:-1] + "ە"
    return s.replace("ھ", "ه")
