"""Rule based classifier using HurtLex offensive language lexicon with identity related terms."""
import json
import platform
import re
from time import perf_counter

import numpy as np
import pandas as pd

from shared import DATA, ROOT, get_file, prepare, term_pattern


HATE_CATEGORIES = {"ps", "om"} # ps = ethnic slur, om = homosexuality
MASK_TOKEN = re.compile(r"(?<!\w)MASKTOKEN(?!\w)", re.I)

class RuleClassifier:
    def __init__(self, lexicon, identity_terms):
        conservative = lexicon[lexicon.level == "conservative"]
        self.offensive = term_pattern(conservative.lemma.dropna())
        self.hate = term_pattern(
            conservative.loc[conservative.category.isin(HATE_CATEGORIES), "lemma"].dropna())
        self.identity = term_pattern(identity_terms)

    def predict(self, texts):
        predictions = []
        for text in texts:
            text = "" if pd.isna(text) else text
            text = MASK_TOKEN.sub(" ", text)
            offensive = self.offensive.search(text)
            if self.hate.search(text) or (offensive and self.identity.search(text)):
                predictions.append(0)
            elif offensive:
                predictions.append(1)
            else:
                predictions.append(2)
        return np.array(predictions, dtype=int)


def main():
    _, _, test = prepare()
    out = ROOT / "results" / "rules"
    out.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    lexicon = pd.read_csv(get_file("hurtlex_EN.tsv"), sep="\t")
    identity_terms = (DATA / "identity_terms.txt").read_text(encoding="utf8").splitlines()
    model = RuleClassifier(lexicon, identity_terms)
    setup_seconds = perf_counter() - start

    model.predict(test.text.iloc[:16])
    times = []
    for _ in range(3):
        tick = perf_counter()
        pred = model.predict(test.text)
        times.append(perf_counter() - tick)
    masked = model.predict(test.masked_text)
    preds = test[["id", "label"]].assign(pred=pred, pred_masked=masked)
    preds.to_csv(out / "predictions.csv", index=False)
    info = dict(hate_categories=sorted(HATE_CATEGORIES),
                lexicon_level="conservative", setup_s=setup_seconds,
                inference_batch_s=times, median_ms_per_tweet=float(np.median(times) * 1000 / len(test)),
                platform=platform.platform(), processor=platform.processor(),
                python=platform.python_version())
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    from evaluate import evaluate
    evaluate(test, preds, out)


if __name__ == "__main__":
    main()