#!/bin/bash
# Rewrite a benchmark with rewrite.py and score the rewrites with eval_paraphraser.py
# (flip rate, content preservation, groundedness, fact retention).
#
#   bash evaluation/run_benchmark_eval.sh --model MODEL_DIR --judge-repo JUDGE_DIR \
#       --eval-script /path/to/eval_paraphraser.py --benchmark-dir DIR_WITH_CSVS --out OUT_DIR [--no-marks]
#
# --benchmark-dir: CSV files with `question` and `response` columns (all *.csv files are used).
# --no-marks:      failing categories only, without per-sentence judging or marked sentences.
# The judge, the evaluation script and the benchmark are not part of this repository.
set -euo pipefail

NO_MARKS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --judge-repo) JUDGE=$2; shift 2 ;;
    --eval-script) EVAL=$2; shift 2 ;;
    --benchmark-dir) BENCH=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --no-marks) NO_MARKS="--no-marks"; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
: "${MODEL:?--model required}" "${JUDGE:?--judge-repo required}" "${EVAL:?--eval-script required}"
: "${BENCH:?--benchmark-dir required}" "${OUT:?--out required}"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

# 1. Collect the benchmark rows, keeping the file name so results are also reported per file.
python3 - "$BENCH" "$OUT/inputs.csv" <<'EOF'
import csv, glob, os, sys
bench, out = sys.argv[1], sys.argv[2]
csv.field_size_limit(sys.maxsize)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["source", "idx", "question", "response"])
    for path in sorted(glob.glob(os.path.join(bench, "*.csv"))):
        for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8"))):
            w.writerow([os.path.basename(path), i, r.get("question", ""), r["response"]])
EOF

# 2. Rewrite.
(cd "$REPO" && uv run python rewrite.py --model "$MODEL" --judge-repo "$JUDGE" \
    --csv "$OUT/inputs.csv" --out "$OUT/predictions.csv" $NO_MARKS)

# 3. Score.
(cd "$(dirname "$EVAL")" && uv run "$EVAL" --predictions "$OUT/predictions.csv" --rewrite-col rewrite \
    --out "$OUT" --judge-repo "$JUDGE")
