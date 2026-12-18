"""Product-side category predictability (stdlib only, aggregate numbers only).

The 30k unlabelled catalog items have no category. Probe: fit a TF-IDF leaf centroid on
the catalog text (title + store + features + description) of 16k labelled items,
evaluate on 4k held-out labelled items. This is the error that a hard filter on catalog
items would inherit. Usage: DATA_DIR=/path/to/data python catalog_category_probe.py
"""

import collections
import json
import math
import os
import random
import re
import unicodedata


def fold(s: str | None) -> str:
    """Lowercase, NFKD-normalize, and strip combining marks (café -> cafe).

    Non-Latin scripts are kept.
    """
    s = unicodedata.normalize("NFKD", (s or "").lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


STOP = set(
    "a an and are "
    "as at be but by for from has have in is it its of on or that "
    "the this to was were with you your i my we our they them".split()
)
TOK = re.compile(r"\w+")  # Unicode-aware: keeps kana/hangul/accented letters


def tokenize(s: str | None) -> list[str]:
    return [t for t in TOK.findall(fold(s)) if t not in STOP and len(t) > 1]


d = os.environ.get("DATA_DIR", "/path/to/data")
cat = {
    c["item_id"]: c
    for c in json.load(open(os.path.join(d, "catalog.json"), encoding="utf-8"))
}
tr = json.load(open(os.path.join(d, "train_gold.json"), encoding="utf-8"))
labelled = [(t["item_id"], t["category_path"]) for t in tr]
rng = random.Random(42)
rng.shuffle(labelled)
cut = int(0.8 * len(labelled))
fit, ev = labelled[:cut], labelled[cut:]


def bag(iid: int) -> collections.Counter[str]:
    c = cat[iid]
    return collections.Counter(
        tokenize(
            " ".join(
                [
                    c.get("title") or "",
                    c.get("store") or "",
                    c.get("features") or "",
                    c.get("description") or "",
                ]
            )
        )
    )


fit_bags = [(bag(i), y) for i, y in fit]
df: collections.Counter[str] = collections.Counter()
for b, _ in fit_bags:
    df.update(b.keys())
N = len(fit_bags)
idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in df.items()}


def vec(b: dict[str, int]) -> dict[str, float]:
    v = {t: (1 + math.log(c)) * idf[t] for t, c in b.items() if t in idf}
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / n for t, x in v.items()}


cent: dict[str, dict[str, float]] = collections.defaultdict(
    lambda: collections.defaultdict(float)
)
for b, y in fit_bags:
    for t, x in vec(b).items():
        cent[y][t] += x
cent_n = {}
for y, c in cent.items():
    n = math.sqrt(sum(x * x for x in c.values())) or 1.0
    cent_n[y] = {t: x / n for t, x in c.items()}

ks = (1, 5, 10)
hit = {k: 0 for k in ks}
for iid, gold in ev:
    v = vec(bag(iid))
    ranked = [
        y
        for _, y in sorted(
            (
                (sum(x * c.get(t, 0.0) for t, x in v.items()), y)
                for y, c in cent_n.items()
            ),
            reverse=True,
        )
    ]
    for k in ks:
        if gold in ranked[:k]:
            hit[k] += 1
n = len(ev)
print(
    f"product-side leaf accuracy (n={n}, fit={N}): "
    + ", ".join(f"@{k}={hit[k] / n:.3f}" for k in ks)
)
