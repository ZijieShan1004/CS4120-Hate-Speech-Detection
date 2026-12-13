"""Merge common evaluation outputs into one report table."""
import json
import pandas as pd
from shared import ROOT
from evaluate import evaluate

results = ROOT / "results"
test = pd.read_csv(ROOT / "data/local/test.csv")
rows = []
for name in ("lr", "rules", "bert"):
    folder = results / name
    path = folder / "predictions.csv"
    if not path.exists():
        print("Missing predictions for", name)
        continue
    predictions = pd.read_csv(path)
    evaluate(test, predictions, folder)
    metrics = json.loads((folder / "metrics.json").read_text())
    overall = metrics["overall"]
    rows.append(dict(model=name, accuracy=overall["accuracy"],
                     macro_precision=overall["macro avg"]["precision"],
                     macro_recall=overall["macro avg"]["recall"],
                     macro_f1=overall["macro avg"]["f1-score"],
                     hate_f1=overall["hate_speech"]["f1-score"],
                     offensive_f1=overall["offensive_language"]["f1-score"],
                     neither_f1=overall["neither"]["f1-score"],
                     unanimous_f1=metrics["unanimous"]["macro avg"]["f1-score"],
                     nonunanimous_f1=metrics["nonunanimous"]["macro avg"]["f1-score"],
                     flip_all=metrics["masking"]["flip_rate_all"],
                     flip_matched=metrics["masking"]["flip_rate_matched"]))
if not rows:
    raise SystemExit("No prediction files found")
pd.DataFrame(rows).to_csv(results / "comparison.csv", index=False)
