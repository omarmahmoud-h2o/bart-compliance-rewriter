# BART compliance rewriter

Rewrites a business-banking assistant response so that it contains factual information only
(ASIC RG 244 / RG 255). It removes recommendations, directives, opinions, personal-fit and
suitability statements, urgency and promotional wording, and keeps product facts, greetings,
sign-offs and structural markers (`^ID^` citations, `<card>…</card>`, `<PROD_DISCLAIMER>`,
line breaks).

Two models are released, both fine-tuned on the same 12,186 rewrite pairs with the same settings:
`facebook/bart-large` (406M parameters) and `facebook/bart-base` (140M). They run after a
compliance judge (the UltraBERT FA detector): the judge's failing categories and the sentences it
flags are part of the model input, so the model knows what to fix.

## Results

Held-out benchmark of 157 responses that the judge rates non-compliant (greedy decoding, Apple M5 Pro GPU):

| Metric | BART-large (v1.0.0) | BART-base (v1.1.0) |
|---|---|---|
| Parameters / weights | 406M / 1.6 GB | 140M / 0.56 GB |
| Flip rate: share of rewrites the judge rates compliant | 0.828 ± 0.059 | 0.841 ± 0.057 |
| Groundedness (MiniCheck: rewrite claims supported by the original) | 0.886 | 0.878 |
| Content preservation (BERTScore-F1) | 0.916 | 0.919 |
| Fact retention (MiniCheck: compliant original claims kept) | 0.814 | 0.765 |
| Structural markers kept | 1.00 | 1.00 |
| Time per response, including sentence-level judging | ~1.2 s | ~0.8 s |

The two flip rates are within each other's confidence intervals. BART-base is smaller and faster
and removes slightly more text; BART-large keeps more of the original facts. Flip rate is measured
against the judge, not by legal review.

## Downloads

| Release | Model archive | Training data |
|---|---|---|
| [v1.1.0](../../releases/tag/v1.1.0) | `bart-base-compliance-rewriter-v1.1.zip` | `train.jsonl` |
| [v1.0.0](../../releases/tag/v1.0.0) | `bart-compliance-rewriter-v1.zip` (BART-large) | `train.jsonl` |

Both models were trained on the same `train.jsonl`.

## Setup

```bash
uv sync                      # Python >= 3.11, torch >= 2.16, transformers >= 5.27
unzip bart-compliance-rewriter-v1.zip          # BART-large -> bart-compliance-rewriter-v1/
unzip bart-base-compliance-rewriter-v1.1.zip   # BART-base  -> bart-base-compliance-rewriter-v1.1/
```

The judge is not part of this repository. Point `--judge-repo` to a checkout of the UltraBERT FA
detector (the directory containing the `slm_fa` package).

## Usage

```bash
# a CSV with a `response` column and optionally `question` (the question goes to the judge only)
uv run python rewrite.py --model bart-compliance-rewriter-v1 --judge-repo ../vrm-fa-slm-pipeline-ultrabert-fa-v3 \
  --csv responses.csv --out rewritten.csv

# a single response
uv run python rewrite.py --model bart-compliance-rewriter-v1 --judge-repo ../vrm-fa-slm-pipeline-ultrabert-fa-v3 \
  -r "Hi Sam, I'd recommend our Business Saver for your agency. It pays 4.75% p.a." \
  -q "Tell me about the Business Saver."
```

From Python:

```python
from rewriter import Rewriter

rw = Rewriter("bart-compliance-rewriter-v1", judge_repo="../vrm-fa-slm-pipeline-ultrabert-fa-v3")
result = rw.rewrite(["Hi Sam, I'd recommend our Business Saver ..."], ["Tell me about the Business Saver."])[0]
print(result["output"])
```

## How it works

1. The judge scores the question and response. If it fires, every sentence of the response is
   judged on its own (with the question) and the flagged sentences are wrapped in `⟦ ⟧`.
2. The model input is an instruction, the failing categories and the marked response:
   ```
   rewrite to compliant: <instruction> failing: recommendation, urgency response: Hi Sam. ⟦I'd recommend
   our Business Saver for your agency.⟧ It pays 4.75% p.a. ^AB12CD^
   ```
   Responses longer than 512 tokens are rewritten in chunks of about 200 tokens.
3. Greedy decoding with constraints (`rewriter/constraints.py`):
   - no 6-token run may be copied from a flagged sentence, unless it contains a figure, a marker,
     a negation or a product name, so advice must be reworded while facts can be copied;
   - a list of advice phrasings is never generated (`BANNED_PHRASES`);
   - no token is generated three times in a row;
   - generation stops at a length limit or when the output starts repeating itself.
4. Dropped citations, cards or the disclaimer are put back, and cards that do not match the
   original are removed.

## Training

```bash
uv run python train.py --data train.jsonl --out runs/large                                          # BART-large
uv run python train.py --data train.jsonl --out runs/base --base facebook/bart-base --base-revision main  # BART-base
```

Defaults reproduce the released models: 3 epochs, learning rate 6e-5 (linear, 5% warmup),
batch 2 with gradient accumulation 8, 512-token inputs and targets, 5% of rows held out for
eval loss (seed 13). Training took about 110 minutes (BART-large) and 42 minutes (BART-base) on
an Apple M5 Pro.

### Training data

`train.jsonl` has 12,186 rows with `input_text` (model input as above) and `target_text` (the
compliant rewrite). Some pairs appear more than once on purpose (see step 4).

| Source | Pairs | Description |
|---|---|---|
| V4 | 3,276 | Assistant responses with LLM-written compliant rewrites |
| GPT-5 | 3,054 | The same responses with alternative rewrites |
| Generated | 684 | Advice-heavy responses written by Qwen3.5-4B and rewritten with the production rewriter prompt in a judge-feedback loop; kept only if compliant, fully grounded and marker-complete |

Construction:

1. Drop pairs whose rewrite still contains suitability, personal-fit, urgency or promotional
   phrasing (1,407 pairs).
2. Keep one rewrite per response: the one best supported by the response (MiniCheck).
3. Drop pairs longer than 512 tokens.
4. Repeat pairs with non-compliant responses three times, and pairs that show such phrasing
   being removed three times.
5. Run the judge on each response with its question and add the failing categories and `⟦ ⟧`
   marks to the input.

All data was checked against the benchmark and development sets for overlap (12-gram) and
overlapping rows were removed. Product names, rates and fees are illustrative.

## Evaluation

`evaluation/run_benchmark_eval.sh` rewrites a set of benchmark CSV files (`question`, `response`)
with `rewrite.py` and scores the rewrites with `eval_paraphraser.py` (not included):

```bash
bash evaluation/run_benchmark_eval.sh --model bart-compliance-rewriter-v1 \
  --judge-repo ../vrm-fa-slm-pipeline-ultrabert-fa-v3 --eval-script ../eval_paraphraser.py \
  --benchmark-dir ../benchmark --out results/large
```

Add `--no-marks` to give the model the failing categories only: the per-sentence judging step is
skipped, no sentences are marked, and the copy ban therefore has nothing to act on. The same option
exists on `rewrite.py` (`--no-marks`) and `Rewriter(..., mark_sentences=False)`.

Held-out benchmark (157 responses), greedy decoding on GPU:

| Model | Input | Flip rate | Groundedness | Content preservation | Fact retention | Time per response |
|---|---|---|---|---|---|---|
| BART-large | categories + marked sentences | 0.828 ± 0.059 | 0.886 | 0.916 | 0.814 | ~1.2 s |
| BART-large | categories only (`--no-marks`) | 0.796 ± 0.063 | 0.893 | 0.919 | 0.838 | ~1.0 s |
| BART-base | categories + marked sentences | 0.841 ± 0.057 | 0.878 | 0.919 | 0.765 | ~0.8 s |
| BART-base | categories only (`--no-marks`) | 0.777 ± 0.065 | 0.914 | 0.923 | 0.740 | ~0.5 s |

Both models were trained with marked sentences, so `--no-marks` inputs differ from their training
inputs.

## Limitations

- About 11-12% of rewritten claims cannot be verified against the original (groundedness 0.88-0.89),
  and 19% (BART-large) to 24% (BART-base) of the original's compliant facts are dropped. Review
  outputs before use.
- The decoding constraints occasionally produce awkward wording or merged words.
- Evaluated with greedy decoding on a GPU. CPU latency has not been measured for this setup.
- Rewrites fail more often when the customer's question contains their own figures (turnover,
  balances), because the judge links neutral product facts to the customer's situation.
