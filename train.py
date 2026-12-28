"""Fine-tune BART-large on the rewriter training data (JSONL with input_text / target_text).

    python train.py --data train.jsonl --out model/

Defaults reproduce the released model: 3 epochs, lr 6e-5, batch 2 x grad-accum 8, 512/512 tokens,
5% of rows held out for eval loss (seed 13), best checkpoint by eval loss.
"""
import argparse
import json
import os
import random

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Apple GPUs: cap the allocator so a too-large batch fails fast instead of swapping.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")

import torch
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

BASE = "facebook/bart-large"
BASE_REVISION = "refs/pr/4"  # safetensors conversion of the official checkpoint


class Pairs(torch.utils.data.Dataset):
    def __init__(self, rows, tok, max_len):
        self.items = []
        for r in rows:
            src = tok(r["input_text"])["input_ids"]
            tgt = tok(text_target=r["target_text"])["input_ids"]
            src = src[: max_len - 1] + [tok.eos_token_id] if len(src) > max_len else src
            tgt = tgt[: max_len - 1] + [tok.eos_token_id] if len(tgt) > max_len else tgt
            self.items.append({"input_ids": src, "attention_mask": [1] * len(src), "labels": tgt})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def token_loss(outputs, labels, num_items_in_batch=None):
    """Cross-entropy averaged over all target tokens of the accumulated batch."""
    logits = outputs.logits
    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                                             ignore_index=-100, reduction="sum")
    return loss / (num_items_in_batch if num_items_in_batch is not None else labels.ne(-100).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--base-revision", default=BASE_REVISION)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0 (smoke tests)")
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--eval-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    set_seed(a.seed)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("input_text") and r.get("target_text")]
    random.Random(a.seed).shuffle(rows)
    n_eval = max(1, int(len(rows) * a.eval_ratio))
    train_rows, eval_rows = rows[n_eval:], rows[:n_eval]
    print(f"{len(train_rows)} train / {len(eval_rows)} eval pairs")

    tok = AutoTokenizer.from_pretrained(a.base, revision=a.base_revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.base, revision=a.base_revision, dtype=torch.float32)
    mps = torch.backends.mps.is_available() and not torch.cuda.is_available()
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    args = Seq2SeqTrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        learning_rate=a.lr,
        lr_scheduler_type="linear",
        warmup_steps=0.05,
        weight_decay=0.01,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        train_sampling_strategy="group_by_length",
        torch_empty_cache_steps=1 if mps else None,  # Apple GPUs otherwise accumulate cached memory
        bf16=bf16,
        eval_strategy="epoch" if a.max_steps <= 0 else "steps",
        save_strategy="epoch" if a.max_steps <= 0 else "steps",
        eval_steps=None if a.max_steps <= 0 else max(1, a.max_steps // 2),
        save_steps=None if a.max_steps <= 0 else max(1, a.max_steps // 2),
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        seed=a.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=Pairs(train_rows, tok, a.max_len),
        eval_dataset=Pairs(eval_rows, tok, a.max_len),
        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100, pad_to_multiple_of=128),
        processing_class=tok,
        compute_loss_func=token_loss,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()
    print(f"best eval loss: {trainer.evaluate()['eval_loss']:.4f}")
    final = os.path.join(a.out, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    print(f"saved to {final}")


if __name__ == "__main__":
    main()
