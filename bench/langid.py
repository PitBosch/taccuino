"""Tiny language-ID heuristic for Italian hypotheses: counts function words.

A hypothesis is flagged "not Italian" when it has >= MIN_WORDS words and either
  * it has more function words of another language (English, Spanish, French, German, Portuguese) than Italian
    ones, or
  * it has >= MIN_WORDS_RATIO words and fewer than MIN_IT_RATIO of them are Italian function words (gibberish,
    a list of foreign terms).
Note: the test set contains some genuinely English speech (turbo: 1 of 191 test and 6 of 122 calib segments flagged, all real English speech), so the
leaderboard shows the count next to the baseline's: more than the baseline = translation or wrong-language output.
Words shared between languages (e.g. "a", "e", "la", "de") are counted only for Italian when they are Italian.
It is a heuristic: short clips (< MIN_WORDS words) are never flagged; Italian full of English jargon can still
pass because Italian function words dominate real Italian speech.
"""
import re

MIN_WORDS = 5
MIN_IT_RATIO = 0.12
MIN_WORDS_RATIO = 8      # the ratio rule only applies from this length (short slang/fillers have no function words)

IT = set("""il lo la i gli le un uno una di del della dei degli delle dello a al alla ai agli alle allo da dal dalla
dai dagli dalle in nel nella nei negli nelle con su sul sulla sui per tra fra e ed o ma se che chi cui non ci si
mi ti vi ne è sono era siamo siete hanno ho hai ha abbiamo avete questo questa questi queste quello quella quelli
anche come più però perché quindi allora poi già ancora molto tutto tutti cosa sì no qui lì dove quando anche
noi voi lui lei loro io tu mio tuo suo nostro vostro essere fare stato fatto c l un po dell nell all sull""".split())
OTHER = {
    "en": set("""the of and to is are was were be been this that these those with for on at by from it its they
they're we you he she i'm don't not have has had will would can could should what which who there their our
your about into than then just very also""".split()),
    "es": set("""el los las del y es son está están pero muy también porque este esta estos estas como más
para con por una lo""".split()),
    "fr": set("""le les des du et est sont avec pour dans pas mais très aussi parce ce cette ces nous vous ils
elles une je""".split()),
    "de": set("""der die das und ist sind nicht mit für auf ein eine ich wir sie auch aber sehr dass von zu""".split()),
    "pt": set("""o os as do da dos das e é são não com para em um uma mas muito também porque isso""".split()),
}


def words(text: str) -> list[str]:
    return re.findall(r"[a-zàèéìíòóùú']+", text.lower().replace("’", "'"))


def is_italian(text: str) -> bool:
    w = [x.strip("'") for x in words(text)]
    w = [x for x in w if x]
    if len(w) < MIN_WORDS:
        return True
    it = sum(x in IT for x in w)
    other = max(sum(x in s and x not in IT for x in w) for s in OTHER.values())
    return not (other > it or (len(w) >= MIN_WORDS_RATIO and it / len(w) < MIN_IT_RATIO))
