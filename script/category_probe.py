"""Leaf-category predictability probe (stdlib only, aggregate numbers only).

Review-side classifier: TF-IDF centroid per leaf, fit on 80% of train_gold, evaluated on
the held-out 20%. Answers: how often is the gold leaf inside the top-k predicted leaves
(hard-filter ceiling)? Usage: DATA_DIR=/path/to/data python category_probe.py
"""

import collections
import json
import math
import os
import random
import re
import unicodedata
from typing import Any

from common import query_text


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


d = os.environ["DATA_DIR"]  # required; no personal default in the repo
tr = json.load(open(os.path.join(d, "train_gold.json"), encoding="utf-8"))
rng = random.Random(42)
rng.shuffle(tr)
cut = int(0.8 * len(tr))
fit, ev = tr[:cut], tr[cut:]

df: collections.Counter[str] = collections.Counter()


def bag(q: dict[str, Any]) -> collections.Counter[str]:
    return collections.Counter(tokenize(query_text(q)))


fit_bags = [(bag(q), q["category_path"]) for q in fit]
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

ks = (1, 5, 10, 20, 50)
hit = {k: 0 for k in ks}
hit_l1 = 0
hit_l2 = 0
for q in ev:
    v = vec(bag(q))
    scores = sorted(
        ((sum(x * c.get(t, 0.0) for t, x in v.items()), y) for y, c in cent_n.items()),
        reverse=True,
    )
    ranked = [y for _, y in scores]
    gold = q["category_path"]
    for k in ks:
        if gold in ranked[:k]:
            hit[k] += 1
    top_l1 = {y.split(" > ")[0] for y in ranked[:10]}
    if gold.split(" > ")[0] in top_l1:
        hit_l1 += 1
    top_l2 = {" > ".join(y.split(" > ")[:2]) for y in ranked[:10]}
    if " > ".join(gold.split(" > ")[:2]) in top_l2:
        hit_l2 += 1

n = len(ev)
print(f"eval n={n}, fit n={N}, leaves={len(cent_n)}")
print("leaf recall@k: " + ", ".join(f"@{k}={hit[k] / n:.3f}" for k in ks))
print(
    f"level-1 hit in top-10 leaves: {hit_l1 / n:.3f}; "
    f"level-2 hit in top-10 leaves: {hit_l2 / n:.3f}"
)
