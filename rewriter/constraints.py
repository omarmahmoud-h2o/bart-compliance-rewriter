"""Decoding constraints and the loop guard used at generation time."""
import re
from collections import Counter

import torch
from transformers import LogitsProcessor, StoppingCriteria

# Advice phrasings the rewriter may never generate (from the judge's category briefs and failure
# analysis). Each phrase is also banned with a leading space, capitalised and in Title Case.
BANNED_PHRASES = [
    # recommendation / personal fit / suitability / loaded language / directive / urgency
    "recommend", "recommended", "is an option", "are an option", "a way to", "provides a way",
    "for your", "such as yours", "like yours", "good fit", "great fit", "excellent fit",
    "ideal", "ideally", "perfect", "perfectly", "tailored", "designed for", "designed to",
    "suitable", "comfortably", "allows you to", "helps you", "you should", "limited time",
    "limited-time", "act now", "don't miss",
    # audience targeting and benefit framing
    "available for", "available to", "flexible", "the business", "your business",
    "for a business", "businesses like", "a business like",
    # workarounds of the bans above and evaluative words
    "is an available", "an available option", "available option", "exciting", "excellent",
    "essential", "great", "best", "strong option", "good option", "for businesses", "businesses with",
    # urgency variants
    "limited-term", "limited term", "limited offer", "take advantage", "this week",
    "until this", "secure your", "attractive", "competitive", "tailor",
    # audience-neutral wording
    "your", "yours", "limited",
]

# Token runs copied from a flagged sentence are banned unless they carry facts or names.
_FACT = re.compile(r"[0-9%$^<>]|p\.a\.")
_NEGATION = re.compile(r"\b(?:not|no|don't|doesn't|isn't|aren't|never|without|cannot|can't|won't)\b", re.I)
_PRODUCT_NAME = re.compile(r"\b[A-Z][A-Za-z]+\s+[A-Z][A-Za-z]+")


def banned_phrase_ids(tok):
    ids = set()
    for phrase in BANNED_PHRASES:
        for form in {phrase, phrase[0].upper() + phrase[1:], phrase.title()}:
            for variant in (form, " " + form):
                t = tuple(tok(variant, add_special_tokens=False)["input_ids"])
                if t:
                    ids.add(t)
    return [list(t) for t in sorted(ids)]


def copy_ban(tok, flagged_spans, n=6):
    """n-token runs of the flagged sentences, except runs with figures, markers, negations or product names."""
    runs = set()
    for span in flagged_spans:
        t = tok(span, add_special_tokens=False)["input_ids"]
        for k in range(len(t) - n + 1):
            run = tuple(t[k:k + n])
            text = tok.decode(list(run))
            if not (_FACT.search(text) or _NEGATION.search(text) or _PRODUCT_NAME.search(text)):
                runs.add(run)
    return runs


class NoBosAfterStart(LogitsProcessor):
    """BART: <s> is forced as the first token; afterwards it is banned (otherwise some inputs
    repeat <s> and decode to an empty string)."""

    def __init__(self, bos_id):
        self.bos_id = bos_id

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] >= 2:
            scores[:, self.bos_id] = -float("inf")
        return scores


class NoTripleRepeat(LogitsProcessor):
    """Never the same token three times in a row (the bans can otherwise cause stutters)."""

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] >= 2:
            same = input_ids[:, -1] == input_ids[:, -2]
            for r in torch.nonzero(same).flatten().tolist():
                scores[r, input_ids[r, -1]] = -float("inf")
        return scores


class NoCopyFlagged(LogitsProcessor):
    """Per row: block the last token of any banned n-token run whose first n-1 tokens were just generated."""

    def __init__(self, runs_per_row, n=6):
        self.runs, self.n = runs_per_row, n

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] < self.n:
            return scores
        for r in range(input_ids.shape[0]):
            prefix = tuple(input_ids[r, -(self.n - 1):].tolist())
            for run in self.runs[r]:
                if run[:-1] == prefix:
                    scores[r, run[-1]] = -float("inf")
        return scores


# ---------------------------------------------------------------- loop guard
# Works on text with newlines written as " [NL] " so sentences and lines split the same way.
_UNIT_SEP = re.compile(r"(?<=[.!?])\s+|\s*\[NL\]\s*")


def as_units(text):
    return re.sub(r"[ \t]*\n[ \t]*", " [NL] ", text).strip()


def _units(text):
    pos = 0
    for m in _UNIT_SEP.finditer(text):
        yield pos, text[pos:m.start()]
        pos = m.end()
    yield pos, text[pos:]


def _norm(unit):
    return " ".join(unit.lower().split()).rstrip(" .!?")


def repetition_stats(source):
    """How often sentences repeat in the source, and its longest run of blank lines."""
    counts = Counter(k for _, u in _units(source) if len((k := _norm(u)).split()) >= 5)
    runs = [len(re.findall(r"\[NL\]", m.group(0))) for m in re.finditer(r"(?:\s*\[NL\])+", source)]
    return counts, max(runs, default=0)


def find_loop(text, stats):
    """Offset where the output starts looping, or None: a 5+ word sentence repeated right after
    itself or seen 3 times (more than in the source), or more blank lines than the source has."""
    src_counts, src_run = stats
    cuts = []
    m = re.search(r"(?:\s*\[NL\]){%d,}" % (max(src_run, 3) + 1), text)
    if m:
        cuts.append(m.start())
    seen, first_dup, prev = Counter(), {}, None
    for start, unit in _units(text):
        key = _norm(unit)
        if not key:
            continue
        if len(key.split()) >= 5:
            seen[key] += 1
            if seen[key] == 2:
                first_dup[key] = start
            if seen[key] > src_counts.get(key, 0) and (key == prev or seen[key] >= 3):
                cuts.append(first_dup[key])
                break
        prev = key
    return min(cuts) if cuts else None


def trim_loop(text, cut):
    return re.sub(r"(?:\s*\[NL\])+\s*$", "", text[:cut]).rstrip()


class LoopAndLengthStop(StoppingCriteria):
    """Stop a row at its own length limit, or when it starts looping (checked after sentence/line ends)."""

    def __init__(self, tok, limits, stats):
        self.tok, self.limits, self.stats = tok, limits, stats
        pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
        self.unit_end = [bool(p) and (p == "[NL]" or "\n" in p or any(c in p for c in ".!?")) for p in pieces]

    def __call__(self, input_ids, scores, **kwargs):
        gen_len = input_ids.shape[1] - 1
        last = input_ids[:, -1].tolist()
        done = []
        for r in range(input_ids.shape[0]):
            if gen_len >= self.limits[r]:
                done.append(True)
            elif last[r] < len(self.unit_end) and self.unit_end[last[r]]:
                text = as_units(self.tok.decode(input_ids[r], skip_special_tokens=True))
                done.append(find_loop(text, self.stats[r]) is not None)
            else:
                done.append(False)
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)
