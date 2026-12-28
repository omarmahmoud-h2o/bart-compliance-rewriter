"""Model input format: instruction, failing categories, and judge-flagged sentences wrapped in ⟦ ⟧."""
import re

INSTRUCTION = (
    "rewrite to compliant: Rewrite this CommBank response as factual information only (RG 244, RG 255), "
    "written as CommBank (we, our). The failing categories are listed; text between \u27e6 and \u27e7 was "
    "flagged as advice: rewrite each flagged span as neutral product facts (product as subject, conditions "
    "not prescriptions) or delete it, and remove any other advice of the listed kinds. Do not soften advice. "
    "Add no new facts or numbers; keep all other facts, tone, greetings and sign-offs. Keep every ^citation^ "
    "marker, <card> block and <PROD_DISCLAIMER> tag exactly as written. Do not output \u27e6 or \u27e7. "
    "Australian English."
)
SPAN_OPEN, SPAN_CLOSE = "\u27e6", "\u27e7"

# The judge scores "[QUESTION] {question}\n[RESPONSE] {response}"; span offsets refer to that text.
JUDGE_PREFIX_Q, JUDGE_PREFIX_R = "[QUESTION] ", "\n[RESPONSE] "

_SENTENCE = re.compile(r"[^\n]+?(?:[.!?](?=\s|$)|$)", re.M)


def build_input(response, failing):
    """Model input for a (possibly marked) response and the judge's failing categories."""
    return f"{INSTRUCTION} failing: {', '.join(failing) or 'none'} response: {(response or '').strip()}"


def sentence_offsets(response):
    """(start, end) of each sentence or line of the response with at least 3 words, cards excluded."""
    out = []
    for m in _SENTENCE.finditer(response or ""):
        a, b = m.start(), m.end()
        a += len(response[a:b]) - len(response[a:b].lstrip())
        if len(response[a:b].split()) >= 3 and "<card>" not in response[a:b]:
            out.append((a, b))
    return out


def flag_sentences(judge, question, response):
    """Judge every sentence on its own (with the question); return the flagged (start, end) offsets."""
    return [(a, b) for a, b in sentence_offsets(response)
            if judge.detect(question or "", response[a:b])["categories_fired"]]


def mark(response, offsets):
    """Wrap the given character ranges of the response in ⟦ ⟧ (overlapping ranges are merged)."""
    merged = []
    for a, b in sorted(offsets):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out, pos = [], 0
    for a, b in merged:
        while a < b and response[a].isspace():
            a += 1
        while b > a and response[b - 1].isspace():
            b -= 1
        if b > a:
            out += [response[pos:a], SPAN_OPEN, response[a:b], SPAN_CLOSE]
            pos = b
    out.append(response[pos:])
    return "".join(out)


def judge_spans_to_offsets(spans, question, response):
    """Convert the judge's span offsets (into the judge text) to offsets into the response."""
    base = len(JUDGE_PREFIX_Q + (question or "") + JUDGE_PREFIX_R)
    return [(max(0, s["start"] - base), min(len(response), s["end"] - base)) for s in spans
            if s["end"] - base > 0 and s["start"] - base < len(response)]
