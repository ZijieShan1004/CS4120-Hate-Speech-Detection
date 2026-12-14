"""Run with python -m unittest -v after training."""
import json
import unittest
import joblib
import pandas as pd
from shared import clean, get_file, ROOT, DATA, LABELS
from evaluate import align
from train_rules import RuleClassifier


class ProjectTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean("RT @name: A &amp; B https://x.com/a"), "RT USERTOKEN : A & B URLTOKEN")

    def test_split(self):
        rows = pd.concat([pd.read_csv(DATA / "local" / f"{s}.csv") for s in ["train", "dev", "test"]])
        self.assertEqual(len(rows), 24783)
        self.assertTrue(rows.id.is_unique)
        self.assertTrue(rows[LABELS].sum(axis=1).eq(rows["count"]).all())
        self.assertEqual(rows.groupby(rows.text.str.lower()).split.nunique().max(), 1)

    def test_replay(self):
        test = pd.read_csv(DATA / "local/test.csv")
        preds = pd.read_csv(ROOT / "results/lr/predictions.csv")
        aligned = align(test, preds.iloc[::-1])
        model = joblib.load(DATA / "local/lr.joblib")
        for field, target in [("text", "pred"), ("masked_text", "pred_masked")]:
            self.assertTrue((model.predict(test[field]) == aligned[target]).all())
        self.assertFalse(((aligned.pred != aligned.pred_masked) & ~aligned.matched).any())
        with self.assertRaises(ValueError):
            align(test, preds.iloc[:-1])

    def test_rules(self):
        lexicon = pd.DataFrame([
            ("identity slur", "ps", "conservative"),
            ("orientation slur", "om", "conservative"),
            ("rude", "cds", "conservative"),
            ("nan", "cds", "conservative"),
            ("masktoken", "cds", "conservative"),
            ("inclusiveonly", "ps", "inclusive"),
            ("overlap", "cds", "conservative"),
            ("overlap", "ddf", "conservative"),
        ], columns=["lemma", "category", "level"])
        model = RuleClassifier(lexicon, ["group", "group member"])
        texts = ["IDENTITY SLUR!", "orientation slur", "rude group", "rude", "group",
                 "prudent", "inclusiveonly", "overlap", "rude group member",
                 "MASKTOKEN rude", "MASKTOKEN"]
        self.assertEqual(model.predict(texts).tolist(), [0, 0, 0, 1, 2, 2, 2, 1, 0, 1, 2])
        self.assertEqual(model.predict([float("nan"), pd.NA, None, "nan"]).tolist(), [2, 2, 2, 1])

    @unittest.skipUnless((ROOT / "results/rules/predictions.csv").exists(),
                         "Rules predictions not generated locally")
    def test_rules_replay(self):
        test = pd.read_csv(DATA / "local/test.csv", keep_default_na=False)
        preds = pd.read_csv(ROOT / "results/rules/predictions.csv")
        aligned = align(test, preds.iloc[::-1])
        lexicon = pd.read_csv(get_file("hurtlex_EN.tsv"), sep="\t")
        identity_terms = (DATA / "identity_terms.txt").read_text(encoding="utf8").splitlines()
        model = RuleClassifier(lexicon, identity_terms)
        for field, target in [("text", "pred"), ("masked_text", "pred_masked")]:
            self.assertTrue((model.predict(test[field]) == aligned[target].to_numpy()).all())
        self.assertFalse(((aligned.pred != aligned.pred_masked) & ~aligned.matched).any())

    @unittest.skipUnless((DATA / "local/bert").exists(), "BERT checkpoint not trained locally")
    def test_bert_replay(self):
        from train_bert import predict, pick_device
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import argparse
        run = json.loads((ROOT / "results/bert/run.json").read_text())
        args = argparse.Namespace(batch_size=run["batch_size"], max_len=run["max_len"])
        test = pd.read_csv(DATA / "local/test.csv")
        aligned = align(test, pd.read_csv(ROOT / "results/bert/predictions.csv"))
        device = pick_device()
        tokenizer = AutoTokenizer.from_pretrained(DATA / "local/bert")
        model = AutoModelForSequenceClassification.from_pretrained(DATA / "local/bert").to(device)
        for field, target in [("text", "pred"), ("masked_text", "pred_masked")]:
            pred = predict(model, test[field], tokenizer, args, device).argmax(1)
            # GPU kernels can differ in the last bits, so allow a near-tie or two to flip.
            self.assertLessEqual((pred != aligned[target].to_numpy()).sum(), 2)
