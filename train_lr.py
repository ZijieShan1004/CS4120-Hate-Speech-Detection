"""Select regularization on dev, then evaluate the selected training-only model."""
import json
import platform
import warnings
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from shared import LABELS, ROOT, SEED, prepare


def features():
    common = dict(min_df=2, sublinear_tf=True, lowercase=True)
    return FeatureUnion([
        ("word", TfidfVectorizer(**common, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(**common, analyzer="char_wb", ngram_range=(3, 5))),
    ])


def explain(model, test, preds, out):
    """Save global coefficients and local evidence for one error per confusion pair."""
    names = model[0].get_feature_names_out()
    weights = model[1].coef_
    rows = []
    for label, vector in enumerate(weights):
        for i in vector.argsort()[-20:][::-1]:
            rows.append((LABELS[label], names[i], vector[i]))
    pd.DataFrame(rows, columns=["class", "feature", "weight"]).to_csv(
        out / "top_features.csv", index=False)
    cases = []
    for (gold, pred), part in preds[preds.label != preds.pred].groupby(["label", "pred"]):
        i = part.index[0]
        x = model[0].transform([test.text.iloc[i]]).tocsr()
        # This additive decomposition explains the predicted vs. gold logit margin.
        impact = x.data * (weights[pred, x.indices] - weights[gold, x.indices])
        bias = model[1].intercept_
        cases.append(dict(id=int(test.id.iloc[i]), gold=LABELS[gold], predicted=LABELS[pred],
                          intercept_gap=float(bias[pred] - bias[gold]),
                          logit_gap=float(impact.sum() + bias[pred] - bias[gold]),
                          strongest_terms=[dict(feature=names[x.indices[j]], contribution=float(impact[j]))
                                           for j in np.argsort(-abs(impact))[:8]]))
    (out / "examples.json").write_text(json.dumps(cases, indent=2), encoding="utf8")


def main():
    train, dev, test = prepare()
    out = ROOT / "results" / "lr"
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("error", ConvergenceWarning)
    start = perf_counter()
    vec = features()
    x = vec.fit_transform(train.text)
    fit_seconds = perf_counter() - start
    xd = vec.transform(dev.text)
    best = -1
    trials = []
    for c in (0.1, 1.0, 3.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs",
                                 max_iter=1000, tol=1e-5, random_state=SEED)
        tick = perf_counter()
        clf.fit(x, train.label)
        elapsed = perf_counter() - tick
        score = f1_score(dev.label, clf.predict(xd), average="macro")
        trials.append(dict(C=c, dev_macro_f1=score, iterations=int(clf.n_iter_[0]),
                           classifier_fit_s=elapsed))
        print(trials[-1], flush=True)
        if score > best:
            model = Pipeline([("features", vec), ("classifier", clf)])
            best, selected_seconds = score, elapsed
    search_time = perf_counter() - start
    pd.DataFrame(trials).to_csv(out / "tuning.csv", index=False)
    # Time complete batches including vectorization, after a small warm-up.
    model.predict(test.text.iloc[:16])
    times = []
    for _ in range(3):
        tick = perf_counter()
        pred = model.predict(test.text)
        times.append(perf_counter() - tick)
    masked = model.predict(test.masked_text)
    preds = test[["id", "label"]].assign(pred=pred, pred_masked=masked)
    preds.to_csv(out / "predictions.csv", index=False)
    info = dict(seed=SEED, best_C=model[1].C, dev_macro_f1=best, n_features=x.shape[1],
                selected_training_s=fit_seconds + selected_seconds, total_search_s=search_time,
                inference_batch_s=times, median_ms_per_tweet=float(np.median(times)*1000/len(test)),
                platform=platform.platform(), processor=platform.processor(),
                python=platform.python_version(), sklearn=sklearn.__version__, blas_threads=1)
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    joblib.dump(model, ROOT / "data" / "local" / "lr.joblib")
    explain(model, test, preds, out)
    from evaluate import evaluate
    evaluate(test, preds, out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
