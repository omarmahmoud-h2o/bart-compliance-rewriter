"""Rewrite assistant responses as factual information only.

    python rewrite.py --model model/ --judge-repo ../vrm-fa-slm-pipeline-ultrabert-fa-v3 --csv in.csv --out out.csv
    python rewrite.py --model model/ --judge-repo ... -r "Response text" [-q "Customer question"]

The CSV needs a `response` column; a `question` column is optional and is passed to the judge only.
"""
import argparse
import csv
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from rewriter import Rewriter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder or Hugging Face repo id")
    ap.add_argument("--judge-repo", required=True, help="checkout of the UltraBERT FA detector (slm_fa package)")
    ap.add_argument("--csv", help="input CSV with a `response` column (and optionally `question`)")
    ap.add_argument("--out", help="output CSV (default: <input>.rewritten.csv)")
    ap.add_argument("-r", "--response", help="a single response to rewrite")
    ap.add_argument("-q", "--question", default="", help="customer question for --response (judge only)")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-marks", action="store_true",
                    help="failing categories only: no per-sentence judging, no marked sentences")
    a = ap.parse_args()
    if bool(a.csv) == bool(a.response):
        ap.error("give either --csv or --response")

    rw = Rewriter(a.model, a.judge_repo, device=a.device, batch_size=a.batch_size, mark_sentences=not a.no_marks)
    if a.response:
        res = rw.rewrite([a.response], [a.question])[0]
        print(f"failing: {', '.join(res['failing']) or 'none'}\n\n{res['output']}")
        return

    csv.field_size_limit(sys.maxsize)
    with open(a.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows, fields = list(reader), reader.fieldnames
    if "response" not in fields:
        sys.exit(f"{a.csv}: no `response` column")
    start = time.time()
    todo = [i for i, r in enumerate(rows) if (r["response"] or "").strip()]
    results = {}
    group = a.batch_size * 4  # rows per call; each call sorts its chunks by length into batches
    for k in range(0, len(todo), group):
        ids = todo[k:k + group]
        res = rw.rewrite([rows[i]["response"] for i in ids], [rows[i].get("question") or "" for i in ids])
        results.update(zip(ids, res))
        print(f"\r{len(results)}/{len(todo)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    empty = {"output": "", "failing": [], "markers_restored": False}

    out = a.out or a.csv.rsplit(".", 1)[0] + ".rewritten.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["rewrite", "failing", "markers_restored"])
        w.writeheader()
        for i, row in enumerate(rows):
            res = results.get(i, empty)
            w.writerow({**row, "rewrite": res["output"], "failing": ",".join(res["failing"]),
                        "markers_restored": res["markers_restored"]})
    print(f"wrote {out}: {len(rows)} rewrites in {time.time() - start:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
