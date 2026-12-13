"""Evaluate predictions by source ID, regardless of input row order."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from shared import DATA, LABELS


def align(test, preds):
    if not preds.id.is_unique or set(preds.id) != set(test.id):
        raise ValueError("Expected exactly one prediction for every test ID")
    p = preds.set_index("id").loc[test.id]
    if "label" in p and (p.label.to_numpy() != test.label.to_numpy()).any():
        raise ValueError("Inconsistent gold labels")
    if not p[["pred", "pred_masked"]].isin([0, 1, 2]).all().all():
        raise ValueError("Labels must be 0, 1 or 2")
    return test.assign(pred=p.pred.to_numpy(), pred_masked=p.pred_masked.to_numpy())


def evaluate(test, preds, out):
    data = align(test, preds)
    changed = data.pred.ne(data.pred_masked)
    results = {}
    for name, subset in [("overall", data), ("unanimous", data[data.group == "unanimous"]),
                         ("nonunanimous", data[data.group == "nonunanimous"])]:
        results[name] = classification_report(subset.label, subset.pred, labels=[0, 1, 2],
                                              target_names=LABELS, output_dict=True, zero_division=0)
    results["masking"] = dict(n=len(data), matched=int(data.matched.sum()),
                              flips=int(changed.sum()), flip_rate_all=float(changed.mean()),
                              flip_rate_matched=float(changed[data.matched].mean()) if data.matched.any() else None,
                              flips_without_match=int(changed[~data.matched].sum()))
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    cm = confusion_matrix(data.label, data.pred, labels=[0, 1, 2])
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(out / "confusion.csv", index_label="gold")
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ConfusionMatrixDisplay(cm, display_labels=["Hate", "Offensive", "Neither"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"{out.name.upper()} | Test predictions (n={len(data):,})")
    fig.savefig(out / "confusion.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    rates = [changed.mean(), changed[data.matched].mean()]
    bars = ax.barh(["All tweets", "Matched tweets"], rates, color=["#27658a", "#107766"])
    ax.bar_label(bars, labels=[f"{r:.1%}" for r in rates], padding=4)
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title(f"{out.name.upper()} | Prediction changes after masking")
    fig.savefig(out / "masking.png", dpi=220)
    plt.close(fig)
    print(results["overall"]["macro avg"], results["masking"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    evaluate(pd.read_csv(DATA / "local" / "test.csv"), pd.read_csv(args.predictions),
             args.predictions.parent)
