"""Common input contract for the rule, logistic regression and BERT models."""
import gzip
import hashlib
import html
import re
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 42
LABELS = ["hate_speech", "offensive_language", "neither"]
SOURCES = {
    "labeled_data.csv": (
        "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv",
        "fcb8bc7c68120ae4af04a5b9acd58585513ede11e1548ebf36a5c2040b6f6281"),
    "hurtlex_EN.tsv": (
        "https://raw.githubusercontent.com/valeriobasile/hurtlex/master/lexica/EN/1.2/hurtlex_EN.tsv",
        "a734820a63c87994781d182692e6dc7ec262c402016971a7fa31946ced0d470c"),
}


def get_file(name):
    url, digest = SOURCES[name]
    path = DATA / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    bundled = DATA / (name + ".gz")
    if bundled.exists():
        content = gzip.decompress(bundled.read_bytes())
    elif path.exists():
        content = path.read_bytes()
    else:
        print("Downloading", name, flush=True)
        with urlopen(url, timeout=90) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected bytes for {name}. Check the source version and line endings.")
    if not path.exists():
        path.write_bytes(content)
    return path


def clean(text):
    text = html.unescape(text)
    text = re.sub(r"(?i)(?:https?://|www\.)\S+", " URLTOKEN ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " USERTOKEN ", text)
    return " ".join(text.split())


def term_pattern(terms):
    words = sorted({t.strip() for t in terms if t.strip()}, key=lambda t: (-len(t), t))
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)", re.I)

def keyword_pattern():
    lex = pd.read_csv(get_file("hurtlex_EN.tsv"), sep="\t")
    terms = set(lex.loc[lex.level == "conservative", "lemma"].dropna().str.lower())
    terms.update((DATA / "identity_terms.txt").read_text(encoding="utf8").splitlines())
    # Longer phrases take priority. Word boundaries also match a hashtag's body.
    return term_pattern(terms)

def assign_split(df):
    # Keep identical model inputs together, including tweets differing only in handles.
    groups = df.text.str.lower()
    path = DATA / "splits.csv"
    if path.exists():
        split = pd.read_csv(path).set_index("id").split
        df["split"] = df.id.map(split)
    else:
        cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
        for i, (_, idx) in enumerate(cv.split(df, df.label, groups)):
            df.loc[idx, "split"] = {0: "test", 1: "dev"}.get(i, "train")
        df[["id", "split"]].to_csv(path, index=False)
    if (df.split.isna().any() or set(df.split) != {"train", "dev", "test"}
            or df.groupby(groups).split.nunique().max() != 1):
        raise ValueError("Invalid split manifest or cross-split duplicate")


def from_source():
    df = pd.read_csv(get_file("labeled_data.csv")).rename(
        columns={"Unnamed: 0": "id", "class": "label"})
    if len(df) != 24783 or not df.id.is_unique or not df[LABELS].sum(axis=1).eq(df["count"]).all():
        raise ValueError("Invalid dataset")
    df["text"] = df.tweet.map(clean)
    df = df.drop(columns="tweet")
    return df


def prepare():
    bundle = DATA / "tweets.csv.gz"
    if bundle.exists():
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != "259080270bb049a4a849cf23e75c1ea7b2941c1989751eb4b96986e962c04047":
            raise ValueError("Unexpected bundled data checksum")
        df = pd.read_csv(bundle, keep_default_na=False)
    else:
        df = from_source()
    df["agreement"] = df[LABELS].max(axis=1) / df["count"]
    df["group"] = df.agreement.eq(1).map({True: "unanimous", False: "nonunanimous"})
    assign_split(df)
    pattern = keyword_pattern()
    df["masked_text"] = df.text.map(lambda t: pattern.sub("MASKTOKEN", t))
    df["matched"] = df.text.ne(df.masked_text)
    local = DATA / "local"
    local.mkdir(exist_ok=True)
    for split, rows in df.groupby("split"):
        rows.to_csv(local / f"{split}.csv", index=False)
    print(pd.crosstab(df.split, df.label))
    return tuple(df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test"))


if __name__ == "__main__":
    prepare()
