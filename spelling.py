"""Read a word the user spelled out, typed ("k-u-b-e-c-t-l") or dictated ("K. U. B. E. C. T. L.").

Used when saywhat could not recognize a word at all: the user can spell it instead of picking
from candidates. Letter names ("kay you bee"), the NATO alphabet, digits, and a few symbols
("dash", "dot", "underscore") are understood, as is "capital"/"uppercase" before a letter.
"""

from __future__ import annotations

import re

from .phonetics import _LETTER_NAMES

_NAMES = {name: ch for ch, name in _LETTER_NAMES.items()}
_NAMES.update({
    "a": "a", "ay": "a", "eh": "a", "be": "b", "cee": "c", "sea": "c", "de": "d", "e": "e", "eff": "f",
    "gee": "g", "ji": "g", "h": "h", "age": "h", "haitch": "h", "i": "i", "aye": "i", "jay": "j",
    "kay": "k", "k": "k", "ell": "l", "el": "l", "em": "m", "en": "n", "o": "o", "owe": "o", "pea": "p",
    "queue": "q", "are": "r", "r": "r", "es": "s", "tea": "t", "tee": "t", "u": "u", "ewe": "u",
    "double u": "w", "double you": "w", "w": "w", "ecks": "x", "wye": "y", "zed": "z",
    "oh": "o", "zero": "0", "nought": "0",
})
_NATO = {"alfa": "a", "alpha": "a", "bravo": "b", "charlie": "c", "delta": "d", "echo": "e",
         "foxtrot": "f", "golf": "g", "hotel": "h", "india": "i", "juliet": "j", "juliett": "j",
         "kilo": "k", "lima": "l", "mike": "m", "november": "n", "oscar": "o", "papa": "p",
         "quebec": "q", "romeo": "r", "sierra": "s", "tango": "t", "uniform": "u", "victor": "v",
         "whiskey": "w", "whisky": "w", "xray": "x", "x-ray": "x", "yankee": "y", "zulu": "z"}
_SYMBOLS = {"dash": "-", "hyphen": "-", "minus": "-", "dot": ".", "period": ".", "point": ".",
            "underscore": "_", "slash": "/", "plus": "+", "at": "@"}
_CAPITAL = {"capital", "uppercase", "upper", "cap", "big"}
_LOWER = {"lowercase", "lower", "small"}
_DOUBLE = {"double"}


def _symbols(text: str) -> list[str]:
    # "double u" / "x-ray" are one symbol; everything else splits on spaces, commas and periods.
    text = re.sub(r"\bdouble[ -](u|you)\b", "doubleyou", text, flags=re.IGNORECASE)
    text = re.sub(r"\bx-ray\b", "xray", text, flags=re.IGNORECASE)
    return [t for t in re.split(r"[\s,;]+|(?<=\w)\.(?=\s|$)", text) if t and t != "."]


def parse_spelling(text: str) -> str | None:
    """The word ``text`` spells out, or None when it doesn't read as spelling.

    Spelling needs at least two separated symbols (a lone "ECS" is a word, not a spelling), at
    least three when they are all letter names ("see you" stays words), and every piece must be a
    letter, digit, letter name, NATO word or symbol word.
    """
    if not text or len(text) > 200:
        return None
    raw = text.strip().strip("\"'")
    # "k-u-b-e" and "K.U.B.E" are spellings when every piece is a single character.
    compact = re.split(r"[-.]", raw) if re.fullmatch(r"[A-Za-z0-9]([-.][A-Za-z0-9])+\.?", raw) else None
    pieces = [p for p in compact if p] if compact else _symbols(raw)
    if len(pieces) < 2:
        return None
    out: list[str] = []
    explicit_case = False
    upper_next = lower_next = double_next = False
    letters_seen = named = 0
    for piece in pieces:
        word = piece.strip("-").lower() if len(piece) > 1 else piece.lower()
        if word in _CAPITAL:
            upper_next, explicit_case = True, True
            continue
        if word in _LOWER:
            lower_next, explicit_case = True, True
            continue
        if word in _DOUBLE:
            double_next = True
            continue
        if piece in ("-", "_", "/", "+", "@"):
            out.append(piece)
            continue
        if word in _SYMBOLS:
            out.append(_SYMBOLS[word])
            continue
        if len(piece) == 1 and piece.isalnum():
            ch = piece
        elif word in _NATO:
            ch = _NATO[word]
        elif word in _NAMES:
            ch = _NAMES[word]
            named += 1
        else:
            return None  # a real word inside: this is a sentence, not a spelling
        if upper_next:
            ch = ch.upper()
        elif lower_next:
            ch = ch.lower()
        upper_next = lower_next = False
        out.append(ch * (2 if double_next else 1))
        double_next = False
        letters_seen += 1
    if letters_seen < 2 or (named == letters_seen and letters_seen < 3):
        return None  # "see you", "are you": two letter-name words are more likely just words
    word = "".join(out).strip("-./")
    if not explicit_case:
        literal = [p for p in pieces if len(p) == 1 and p.isalpha()]
        if literal and all(p.isupper() for p in literal):
            word = word.upper()  # "Double U E B": the letter names follow the capitals around them
        alpha = [c for c in word if c.isalpha()]
        # Recognizers write dictated letters in capitals. Short all-caps spellings are acronyms
        # (EKS, gRPC's RPC); longer ones are ordinary words said letter by letter.
        if alpha and all(c.isupper() for c in alpha) and len(alpha) > 4:
            word = word.lower()
    return word or None
