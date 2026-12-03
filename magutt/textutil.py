"""Text normalisation and WER helpers (self-contained; for scoring with the arena's own normaliser use
$ARENA/bench/normalize.py)."""
import re
import unicodedata


def norm_words(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s.lower())
    s = s.replace("’", "'")
    s = re.sub(r"[^\w'\s]", " ", s)
    s = s.replace("'", "' ")
    return s.split()


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer_counts(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    return edit_distance(ref, hyp), len(ref)


def max_repeat(words: list[str], max_n: int = 4) -> int:
    """Longest run of a repeated n-gram (n <= max_n), in repetitions: detects ASR loops."""
    best = 1
    for n in range(1, max_n + 1):
        i = 0
        while i + 2 * n <= len(words):
            r = 1
            while words[i + r * n:i + (r + 1) * n] == words[i:i + n]:
                r += 1
            best = max(best, r)
            i += max(1, (r - 1) * n) if r > 1 else 1
    return best
