"""Text canonicalization for exact-hash and MinHash leakage detection (RESEARCH_REPORT.md §2.3).

Pipeline order matters:
    NFKC -> strip invisible format chars -> fold common Cyrillic/Greek homoglyphs -> casefold
    -> digit runs to "0" -> punctuation to space -> collapse whitespace

Note: NFKC alone does NOT fold Cyrillic/Greek lookalikes (e.g. Cyrillic "а" U+0430 stays
distinct from Latin "a"). The research report implied it did; the small explicit map below
fixes that. A full Unicode TR39 skeleton is a possible M2 upgrade (DECISIONS.md ADR-012).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Uppercase entries are mapped BEFORE casefolding, so Greek capital Nu ("Ν") becomes "N", not "v".
_HOMOGLYPH_SRC = (
    "АВЕКМНОРСТХЅІЈ"  # Cyrillic uppercase
    "аеорсухіјѕԁһӏԛԝ"  # Cyrillic lowercase
    "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ"  # Greek uppercase
    "αεικνορυ"  # Greek lowercase
)
_HOMOGLYPH_DST = (
    "ABEKMHOPCTXSIJ"  # Cyrillic uppercase
    "aeopcyxijsdhlqw"  # Cyrillic lowercase
    "ABEZHIKMNOPTYX"  # Greek uppercase
    "aeikvopu"  # Greek lowercase
)
assert len(_HOMOGLYPH_SRC) == len(_HOMOGLYPH_DST), "homoglyph map length mismatch"
_HOMOGLYPHS = str.maketrans(_HOMOGLYPH_SRC, _HOMOGLYPH_DST)

_DIGITS = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s]|_")


def strip_invisible(text: str) -> str:
    """Remove Unicode format characters (category Cf).

    This covers zero-width chars U+200B-U+200F, BOM U+FEFF, bidi overrides, and the
    U+E0000 tag block used for ASCII smuggling.
    """
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def canonicalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = strip_invisible(t)
    t = t.translate(_HOMOGLYPHS)
    t = t.casefold()
    t = _DIGITS.sub("0", t)
    t = _PUNCT.sub(" ", t)
    return " ".join(t.split())


def canonical_sha256(text: str) -> str:
    return hashlib.sha256(canonicalize(text).encode("utf-8")).hexdigest()
