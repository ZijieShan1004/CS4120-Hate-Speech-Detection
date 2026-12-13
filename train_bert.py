"""Fine-tune BERT on the shared splits, select by dev macro F1, then score test once.

Pipeline:
  1. Load the fixed train/dev/test splits from shared.prepare() (same as the other models).
  2. For each learning rate, fine-tune bert-base-uncased from scratch for up to --epochs,
     scoring dev macro F1 after every epoch. The best (learning rate, epoch) overall is
     saved to data/local/bert. The test set is never used for any choice.
  3. Reload that checkpoint, time inference on test, and predict on both the original
     text and masked_text (slurs and identity terms replaced with MASKTOKEN).
  4. Write results/bert/{predictions.csv, tuning.csv, run.json, examples.json} and run the
     shared evaluator, which adds metrics.json, confusion.csv/png and masking.png.

Run from the repository root:  python train_bert.py          (full run)
                               python train_bert.py --smoke  (2-minute pipeline check)
"""
import argparse
import json
import platform
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from shared import LABELS, ROOT, SEED, prepare


def pick_device():
    """Use an NVIDIA GPU if present, else Apple Silicon (MPS), else CPU (slow: hours)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed):
    """Fix all random number generators so each learning rate starts from the same
    classifier-head initialization and sees batches in the same order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(texts, tokenizer, args, order=None):
    """Tokenize per batch so each batch pads only to its own longest tweet.

    Yields (row indices, tokenized batch). `order` gives the row order (a shuffled
    permutation during training); by default rows are visited in input order.
    Tweets longer than --max-len word pieces are truncated (64 covers almost all tweets).
    """
    order = np.arange(len(texts)) if order is None else order
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size]
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=args.max_len, return_tensors="pt")
        yield idx, enc


@torch.no_grad()
def predict(model, texts, tokenizer, args, device):
    """Deterministic eval-mode inference. Returns logits in input order.

    eval() turns off dropout, so the same text always gets the same prediction
    (up to tiny floating-point differences between GPU kernels).
    """
    model.eval()
    out = []
    for _, enc in batches(list(texts), tokenizer, args):
        out.append(model(**enc.to(device)).logits.float().cpu())
    return torch.cat(out).numpy()


def train_one(lr, train, dev, tokenizer, args, device, weights):
    """Train from the pretrained checkpoint with one learning rate.
    Yields (epoch, dev macro F1, elapsed training seconds, model) after every epoch."""
    seed_everything(SEED)
    # Pretrained BERT encoder plus a new, randomly initialized 3-way classification head.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS)).to(device)
    texts, labels = list(train.text), torch.tensor(train.label.to_numpy())
    steps = args.epochs * -(-len(texts) // args.batch_size)  # ceil division: total batches
    # Standard BERT fine-tuning recipe: AdamW with weight decay, learning rate warmed up
    # over the first 10% of steps and then decayed linearly to zero.
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * steps), steps)
    # Class-weighted loss so the rare hate class (~6% of tweets) is not ignored.
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    rng = np.random.default_rng(SEED)
    elapsed = 0.0  # training time only; dev scoring is excluded
    for epoch in range(1, args.epochs + 1):
        model.train()  # enables dropout
        tick = perf_counter()
        total = 0.0
        # Fresh shuffle every epoch, reproducible through the seeded generator.
        for step, (idx, enc) in enumerate(batches(texts, tokenizer, args, rng.permutation(len(texts)))):
            loss = loss_fn(model(**enc.to(device)).logits, labels[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # guard against spikes
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            total += loss.item()
            if step % 100 == 0:
                print(f"  lr={lr:g} epoch={epoch} step={step} loss={loss.item():.4f}", flush=True)
        elapsed += perf_counter() - tick
        # Model selection uses dev macro F1, the same criterion as the logistic model.
        score = f1_score(dev.label, predict(model, dev.text, tokenizer, args, device).argmax(1),
                         average="macro")
        yield epoch, score, total / (step + 1), elapsed, model


def explain(test, logits, preds, out):
    """Save the first error for each observed confusion pair with class probabilities.

    Mirrors the logistic model's examples.json so errors can be compared by ID. Look up
    the tweet text privately in data/local/test.csv; it is not copied into results/.
    """
    probs = torch.softmax(torch.tensor(logits), 1).numpy()
    cases = []
    for (gold, pred), part in preds[preds.label != preds.pred].groupby(["label", "pred"]):
        i = part.index[0]
        cases.append(dict(id=int(test.id.iloc[i]), gold=LABELS[gold], predicted=LABELS[pred],
                          probabilities={name: float(p) for name, p in zip(LABELS, probs[i])}))
    (out / "examples.json").write_text(json.dumps(cases, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--lrs", type=float, nargs="+", default=[2e-5, 3e-5])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny run on 512 train tweets to check the pipeline; writes to data/local")
    args = parser.parse_args()

    # Same cleaned text, splits and masked_text column as every other model.
    train, dev, test = prepare()
    out = ROOT / "results" / "bert"
    ckpt = ROOT / "data" / "local" / "bert"
    if args.smoke:
        train = train.sample(512, random_state=SEED).reset_index(drop=True)
        args.lrs, args.epochs = args.lrs[:1], 1
        out, ckpt = ROOT / "data" / "local" / "bert_smoke", ROOT / "data" / "local" / "bert_smoke" / "model"
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print("Device:", device, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Inverse-frequency weights, the same balancing used by the logistic model.
    weights = torch.tensor(compute_class_weight("balanced", classes=np.arange(len(LABELS)),
                                                y=train.label), dtype=torch.float)

    # Grid search over learning rate x epoch, scored on dev only.
    start = perf_counter()
    best, trials = -1.0, []
    for lr in args.lrs:
        for epoch, score, loss, elapsed, model in train_one(lr, train, dev, tokenizer, args, device, weights):
            trials.append(dict(lr=lr, epoch=epoch, train_loss=loss, dev_macro_f1=score, train_s=elapsed))
            print(trials[-1], flush=True)
            # Strict improvement breaks ties toward the smaller learning rate and fewer epochs.
            if score > best:
                best, chosen = score, trials[-1]
                model.save_pretrained(ckpt)
                tokenizer.save_pretrained(ckpt)
        del model  # free GPU memory before the next learning rate
    search_time = perf_counter() - start
    pd.DataFrame(trials).to_csv(out / "tuning.csv", index=False)

    # Test evaluation: reload the single selected checkpoint and score test exactly once.
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    predict(model, test.text.iloc[:16], tokenizer, args, device)  # warm-up
    # Time three full passes (tokenization included), as train_lr.py does; report the median.
    times = []
    for _ in range(3):
        tick = perf_counter()
        logits = predict(model, test.text, tokenizer, args, device)
        times.append(perf_counter() - tick)
    # Sensitivity experiment: same model, same settings, keyword-masked input.
    # MASKTOKEN is passed as ordinary text (BERT splits it into word pieces).
    masked = predict(model, test.masked_text, tokenizer, args, device).argmax(1)
    preds = test[["id", "label"]].assign(pred=logits.argmax(1), pred_masked=masked)
    preds.to_csv(out / "predictions.csv", index=False)

    # Record the selected settings, costs and software/hardware for the report.
    info = dict(seed=SEED, model=args.model, best_lr=chosen["lr"], best_epoch=chosen["epoch"],
                dev_macro_f1=best, max_len=args.max_len, batch_size=args.batch_size,
                train_size=len(train), selected_training_s=chosen["train_s"],
                total_search_s=search_time, inference_batch_s=times,
                median_ms_per_tweet=float(np.median(times) * 1000 / len(test)),
                device=str(device), platform=platform.platform(), processor=platform.processor(),
                python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__)
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    explain(test, logits, preds, out)
    from evaluate import evaluate
    evaluate(test, preds, out)


if __name__ == "__main__":
    main()
