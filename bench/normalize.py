"""Italian text normalization for WER/CER.

Rules (applied in this order, identical for reference and hypothesis):
  1. Unicode NFKC; lowercase.
  2. Apostrophes: ’ ‘ ` ´ ʼ ′ -> '. "e'" / "E'" used as "è" -> "è".
  3. Accents: acute folded to grave (é->è, á->à, í->ì, ó->ò, ú->ù), since Whisper and humans mix
     "perché"/"perchè". Accented and unaccented words stay distinct ("e" != "è", "si" != "sì").
  4. Numbers: always WORDS. Digit strings are spelled with num2words (lang it): "2026" -> "duemilaventisei",
     "3,5"/"3.5" -> "tre virgola cinque", "10%" -> "dieci per cento", "1°" -> "primo". Thousand separators
     ("1.000") are removed first. Time "10:30" -> "dieci trenta".
  5. Elision: the apostrophe becomes a space ("l'azienda" -> "l azienda", "po'" -> "po").
  6. Punctuation and symbols -> space (hyphens included: "e-mail" -> "e mail").
  7. Fillers removed: ehm, ehmm, uhm, umh, mhm, mmh, mmm, mh, hmm, uh, um.
  8. Whitespace collapsed.
"""
import re
import unicodedata

from num2words import num2words

APOS = dict.fromkeys(map(ord, "’‘`´ʼ′"), "'")
ACCENT_FOLD = str.maketrans({"é": "è", "á": "à", "í": "ì", "ó": "ò", "ú": "ù"})
FILLERS = {"ehm", "ehmm", "uhm", "umh", "mhm", "mmh", "mmm", "mh", "hmm", "uh", "um"}
ORDINALS = {1: "primo", 2: "secondo", 3: "terzo", 4: "quarto", 5: "quinto", 6: "sesto", 7: "settimo",
            8: "ottavo", 9: "nono", 10: "decimo"}


def _num(s: str) -> str:
    return num2words(int(s), lang="it")


def _numbers(t: str) -> str:
    t = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", t)                      # 1.000 -> 1000 (also 1.000.000)
    t = re.sub(r"(\d+):(\d{2})\b", lambda m: f"{_num(m[1])} {_num(m[2])}", t)
    t = re.sub(r"(\d+)[,.](\d+)", lambda m: f"{_num(m[1])} virgola {' '.join(_num(c) for c in m[2]) if m[2].startswith('0') else _num(m[2])}", t)
    t = re.sub(r"(\d+)\s*%", lambda m: f"{_num(m[1])} per cento", t)
    t = re.sub(r"(\d+)\s*[°ºª]", lambda m: ORDINALS.get(int(m[1]), num2words(int(m[1]), lang="it", to="ordinal")), t)
    t = re.sub(r"\d+", lambda m: f" {_num(m[0])} ", t)
    return t


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower().translate(APOS)
    t = re.sub(r"\be'(?=\W|$)", "è", t)
    t = t.translate(ACCENT_FOLD)
    t = _numbers(t)
    t = t.replace("'", " ")
    t = re.sub(r"[^\w\s]|_", " ", t)
    words = [w for w in t.split() if w not in FILLERS]
    return " ".join(words)


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        print(normalize(line))
