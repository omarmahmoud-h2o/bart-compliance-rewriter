"""Judge -> mark flagged sentences -> rewrite with BART under decoding constraints -> restore markers."""
import math
import re
import sys

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, LogitsProcessorList, StoppingCriteriaList

from . import constraints as C
from . import template as T

MAX_SOURCE_TOKENS = 512    # model input limit (as trained)
MAX_TARGET_TOKENS = 512
CHUNK_TOKENS = 200         # longer responses are rewritten in chunks of about this many tokens
OUTPUT_RATIO, OUTPUT_EXTRA = 2.0, 64   # per-chunk output limit: 2 x input tokens + 64

_CITATION = re.compile(r"\^[0-9A-Za-z]+\^")
_CARD = re.compile(r"<card>.*?</card>", re.S)
_DISCLAIMER = "<PROD_DISCLAIMER>"
_SPLITS = [
    re.compile(r"[ \t]*(?:\r\n|[\n\r\u2028\u2029])(?:[ \t]*(?:\r\n|[\n\r\u2028\u2029]))+[ \t]*"),  # blank line
    re.compile(r"[ \t]*(?:\r\n|[\n\r\u2028\u2029])[ \t]*"),                                      # line break
    re.compile(r"(?<=[.!?])[ \t]+(?=\S)"),                                                       # sentence end
]


def markers(text):
    """Citations, cards and the disclaimer tag in a text."""
    found = _CARD.findall(text) + _CITATION.findall(_CARD.sub("", text))
    return found + ([_DISCLAIMER] if _DISCLAIMER in text else [])


def _words(t):
    return set(re.findall(r"[a-z0-9$%.]+", _CITATION.sub("", t.lower())))


def restore_markers(output, response):
    """Every citation, card and disclaimer of the response must appear in the rewrite, unchanged.
    Cards not in the response are removed; a dropped citation goes after the output sentence most
    similar to the source sentence it followed (else at the end); cards go at the end, the disclaimer last."""
    src_cards = set(_CARD.findall(response))
    for card in _CARD.findall(output):
        if card not in src_cards:
            output = output.replace(card, "")
    output = re.sub(r"\n{3,}", "\n\n", output)

    def split_disclaimer(text):
        text = text.rstrip()
        if text.endswith(_DISCLAIMER):
            return text[: -len(_DISCLAIMER)].rstrip(), _DISCLAIMER
        return text, ""

    src_sents = re.split(r"(?<=[.!?])\s+|\n", _CARD.sub("", response))
    for cit in dict.fromkeys(_CITATION.findall(response)):
        if cit in output:
            continue
        anchor = _words(next((s for s in src_sents if cit in s), "").replace(cit, ""))
        best, score = None, 0.0
        for m in re.finditer(r"[^\n]*?[.!?](?=\s|$)|[^\n]+$", output, re.M):
            if "<card>" in m.group(0) or not m.group(0).strip():
                continue
            words = _words(m.group(0))
            s = len(anchor & words) / max(1, len(anchor | words))
            if s > score:
                best, score = m, s
        if best is not None and score >= 0.2:
            output = output[:best.end()] + " " + cit + output[best.end():]
        else:
            core, disc = split_disclaimer(output)
            output = core + " " + cit + disc
    for card in _CARD.findall(response):
        if card not in output:
            core, disc = split_disclaimer(output)
            output = core + "\n\n" + card + disc
    if _DISCLAIMER in response and _DISCLAIMER not in output:
        output = output.rstrip() + _DISCLAIMER
    return output


def _split_keep(text, pattern):
    """Split at pattern matches outside <card> blocks, keeping separators: [(piece, separator_after)]."""
    cards = [m.span() for m in _CARD.finditer(text)]
    parts, pos = [], 0
    for m in pattern.finditer(text):
        if any(s < m.end() and m.start() < e for s, e in cards):
            continue
        parts.append([text[pos:m.start()], m.group(0)])
        pos = m.end()
    parts.append([text[pos:], ""])
    merged = []
    for piece, sep in parts:
        if not piece.strip():
            if merged:
                merged[-1][1] += piece + sep
            continue
        merged.append([piece, sep])
    return [tuple(p) for p in merged]


class Rewriter:
    def __init__(self, model, judge_repo, device=None, batch_size=8, mark_sentences=True):
        """mark_sentences=False: give the model the failing categories only, without judging each
        sentence or marking flagged sentences (the copy ban then has nothing to act on)."""
        self.mark_sentences = mark_sentences
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, dtype=torch.float32).to(self.device).eval()
        self.model.generation_config.forced_bos_token_id = self.tok.bos_token_id
        self.batch_size = batch_size
        sys.path.insert(0, str(judge_repo))
        from slm_fa.detector import FADetector, ULTRABERT_MODEL_PATH, ULTRABERT_THRESHOLDS_PATH
        self.judge = FADetector(ULTRABERT_MODEL_PATH, ULTRABERT_THRESHOLDS_PATH, device=self.device)
        self.bad_words = C.banned_phrase_ids(self.tok)

    def _ntok(self, text):
        return len(self.tok(text, verbose=False)["input_ids"])

    def _chunks(self, marked, failing):
        """Split a marked response into [(chunk, separator_after)] when its input is too long."""
        marked = marked.strip()
        if self._ntok(T.build_input(marked, failing)) <= MAX_SOURCE_TOKENS:
            return [(marked, "")]
        fits = lambda t: self._ntok(t) <= CHUNK_TOKENS

        def pieces(text, sep, level):
            if fits(text) or level == len(_SPLITS):
                return [(text, sep)]
            parts = _split_keep(text, _SPLITS[level])
            if len(parts) == 1:
                return pieces(text, sep, level + 1)
            out = []
            for k, (p, s) in enumerate(parts):
                out += pieces(p, s if k < len(parts) - 1 else sep, level + 1)
            return out

        chunks, cur, cur_sep = [], "", ""
        for text, sep in pieces(marked, "", 0):
            cand = cur + cur_sep + text if cur else text
            if cur and not fits(cand):
                chunks.append((cur, cur_sep))
                cur, cur_sep = text, sep
            else:
                cur, cur_sep = cand, sep
        chunks.append((cur, cur_sep))
        return chunks

    @torch.no_grad()
    def rewrite(self, responses, questions=None):
        """Rewrite a list of responses (questions are passed to the judge only). Returns dicts with
        output, failing (judge categories before rewriting), input (model input) and markers_restored."""
        questions = questions or [""] * len(responses)
        plans, failing = [], []
        for r, q in zip(responses, questions):
            r, q = r or "", q or ""
            fired = self.judge.detect(q, r)["categories_fired"]
            marked = T.mark(r, T.flag_sentences(self.judge, q, r)) if fired and self.mark_sentences else r
            failing.append(fired)
            plans.append(self._chunks(marked, fired))

        jobs = []
        for i, chunks in enumerate(plans):
            for raw, _ in chunks:
                text = T.build_input(raw, failing[i])
                plain = _CITATION.sub("", _CARD.sub("", raw)).replace(_DISCLAIMER, "").strip()
                jobs.append({"resp": i, "raw": raw, "text": text, "n_in": self._ntok(text),
                             "stats": C.repetition_stats(C.as_units(raw.strip())),
                             "limit": min(MAX_TARGET_TOKENS,
                                          math.ceil(OUTPUT_RATIO * self._ntok(raw.strip())) + OUTPUT_EXTRA),
                             "markers_only": not plain})
        todo = sorted((j for j in jobs if not j["markers_only"]), key=lambda j: -j["n_in"])
        for j in jobs:
            if j["markers_only"]:  # a card, citation or disclaimer on its own: nothing to rewrite
                j["output"] = j["raw"].strip()

        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            enc = self.tok([j["text"] for j in batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=MAX_SOURCE_TOKENS).to(self.device)
            limits = [j["limit"] for j in batch]
            flagged = [re.findall(f"{T.SPAN_OPEN}(.*?){T.SPAN_CLOSE}", j["text"], re.S) for j in batch]
            processors = LogitsProcessorList([
                C.NoBosAfterStart(self.tok.bos_token_id),
                C.NoTripleRepeat(),
                C.NoCopyFlagged([C.copy_ban(self.tok, f) for f in flagged]),
            ])
            stop = StoppingCriteriaList([C.LoopAndLengthStop(self.tok, limits, [j["stats"] for j in batch])])
            # Explicit settings: checkpoints can carry other defaults (bart-base: 4 beams, no_repeat_ngram_size 3).
            out = self.model.generate(**enc, num_beams=1, do_sample=False, no_repeat_ngram_size=0,
                                      early_stopping=False, max_new_tokens=max(limits),
                                      logits_processor=processors, stopping_criteria=stop,
                                      bad_words_ids=self.bad_words, eos_token_id=self.tok.eos_token_id)
            for j, text in zip(batch, self.tok.batch_decode(out, skip_special_tokens=True)):
                text = C.as_units(text)
                cut = C.find_loop(text, j["stats"])
                if cut is not None:
                    text = C.trim_loop(text, cut)
                text = re.sub(r"\s*\[NL\]\s*", "\n", text)
                j["output"] = text.replace(T.SPAN_OPEN, "").replace(T.SPAN_CLOSE, "").strip()

        results = []
        for i, chunks in enumerate(plans):
            mine = [j for j in jobs if j["resp"] == i]
            output = "".join(j["output"] + sep for j, (_, sep) in zip(mine, chunks)).strip()
            fixed = restore_markers(output, responses[i] or "")
            results.append({"output": fixed, "failing": failing[i],
                            "input": "\n--- chunk ---\n".join(j["text"] for j in mine),
                            "markers_restored": fixed != output})
        return results
