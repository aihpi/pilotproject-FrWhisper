"""WER rules of the FrWhisper paper, and the limit on repeated token sequences in decoding.

The same code as scripts/wer_table.py and scripts/retranscribe.py of the paper repository
(aihpi/paper_jlar_2026_FrWhisper); change both places together.

Comparison rules, so that models with different writing conventions are compared fairly:
    - Parenthesised annotation tokens of the gold standard ("(rir)", "(pau)", "(pron=j' te)") are ignored.
    - "XXX" (unintelligible word) and a truncated word ("fê()") of the gold standard are free: whatever
      the model writes for them, or nothing, is no error, and they are not counted as gold-standard words.
    - Apostrophes and hyphens are word boundaries ("c'est" and "c' est" are both "c est").
    - Numbers in digits are spelled out in French ("68" becomes "soixante huit").
    - Lower case; every other punctuation mark is removed.

The pooled WER is the sum of word errors divided by the sum of gold-standard words.
"""

import re

FREE = "freegoldword"  # stands for XXX or a truncated word of the gold standard

UNITS = "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize".split()
TENS = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}


def french_number(n: int) -> str:
    """Cardinal number in French words, separated by spaces (0 to 999 999)."""
    if n < 17:
        return UNITS[n]
    if n < 20:
        return "dix " + UNITS[n - 10]
    if n < 70:
        ten, unit = n // 10 * 10, n % 10
        return TENS[ten] + (
            "" if unit == 0 else " et un" if unit == 1 else " " + UNITS[unit]
        )
    if n < 80:
        return "soixante " + ("et onze" if n == 71 else french_number(n - 60))
    if n < 100:
        return "quatre vingts" if n == 80 else "quatre vingt " + french_number(n - 80)
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head = "cent" if hundreds == 1 else UNITS[hundreds] + " cent"
        return head + (
            " " + french_number(rest) if rest else "s" if hundreds > 1 else ""
        )
    thousands, rest = divmod(n, 1000)
    # no plural s before "mille": "quatre vingt mille", "deux cent mille"
    head = (
        "mille"
        if thousands == 1
        else re.sub(r"(cent|vingt)s$", r"\1", french_number(thousands)) + " mille"
    )
    return head + (" " + french_number(rest) if rest else "")


def _cardinal(digits: str) -> str:
    return french_number(int(digits)) if len(digits) <= 6 else digits


def _ordinal(digits: str) -> str:
    word = re.sub(r"(cent|vingt)s$", r"\1", _cardinal(digits))
    word = re.sub(r"cinq$", "cinqu", re.sub(r"neuf$", "neuv", re.sub(r"e$", "", word)))
    return word + "ième"


def _hours(m: re.Match[str]) -> str:
    hours = "une heure" if int(m[1]) == 1 else _cardinal(m[1]) + " heures"
    return hours + (" " + _cardinal(m[2]) if m[2] and int(m[2]) else "")


def spell_numbers(text: str) -> str:
    """Replace numbers in digits by French words: 25, 1 500, 14h30, 50 %, 1er, 3e, 2,5."""
    text = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", text)  # 10 000
    text = re.sub(r"\b(\d{1,2}) ?h ?(\d{2})?(?![\wÀ-ÿ])", _hours, text)
    text = re.sub(r"(\d+) ?%", lambda m: _cardinal(m[1]) + " pour cent", text)
    text = re.sub(
        r"\b1(er|ère|re)\b", lambda m: "premier" if m[1] == "er" else "première", text
    )
    text = re.sub(r"\b(\d+)(?:e|ème|eme)\b", lambda m: _ordinal(m[1]), text)
    text = re.sub(
        r"(\d+),(\d+)", lambda m: f"{_cardinal(m[1])} virgule {_cardinal(m[2])}", text
    )
    # a number that touches a letter ("CM2", "TF1") stays as it is
    return re.sub(
        r"(?<![A-Za-zÀ-ÿ\d])\d+(?![A-Za-zÀ-ÿ\d])", lambda m: _cardinal(m[0]), text
    )


def comparison_words(text: str, gold: bool = False) -> list[str]:
    """Words of a transcript by the comparison rules of the module docstring.

    For a gold-standard transcript (gold=True) the annotation tokens are removed, and XXX and truncated
    words are returned as FREE.
    """
    if gold:
        text = re.sub(r"[\wÀ-ÿ]+\(\)", f" {FREE} ", text)  # truncated word: "fê()"
        text = re.sub(r"\([^)]*\)", " ", text)  # annotation tokens, also a lone "()"
        text = re.sub(r"\bX{2,}\b", f" {FREE} ", text)
    text = spell_numbers(text).lower().replace("œ", "oe").replace("æ", "ae")
    return re.sub(r"[^\w\s]|_", " ", text).split()


def word_errors(gold: list[str], hyp: list[str]) -> int:
    """Word-level edit distance in which a FREE gold word matches one word, or none, at no cost."""
    previous = list(range(len(hyp) + 1))
    for g in gold:
        free = g == FREE
        current = [previous[0] + (not free)]
        for j, h in enumerate(hyp, 1):
            current.append(
                min(
                    previous[j] + (not free),  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (not free and g != h),  # match or substitution
                )
            )
        previous = current
    return previous[-1]


def pooled_wer(golds, hyps):
    """Pooled WER in percent over pairs of gold-standard and model transcripts (nan without gold words)."""
    errors = words = 0
    for gold, hyp in zip(golds, hyps, strict=True):
        g = comparison_words(gold, gold=True)
        errors += word_errors(g, comparison_words(hyp))
        words += sum(w != FREE for w in g)
    return 100 * errors / words if words else float("nan")


def limit_repeats(input_ids, scores, limit: int, max_period: int = 12):
    """Forbid the token that would start copy `limit` + 1 of a token n-gram repeated `limit` times in a row.

    Works on the token ids generated so far (one row per segment) and the scores of the next token;
    n-grams of 1 to `max_period` tokens are checked. Returns the changed scores.
    """
    n = input_ids.shape[1]
    for period in range(1, max_period + 1):
        need = (
            limit * period + period - 1
        )  # `limit` copies and all but the last token of the next one
        if n < need:
            break
        tail = input_ids[:, -need:]
        rows = (tail[:, period:] == tail[:, :-period]).all(dim=1).nonzero().flatten()
        scores[rows, tail[rows, -period]] = float("-inf")
    return scores
