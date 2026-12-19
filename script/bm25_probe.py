"""Pure-stdlib BM25 probe on the DATA304 final-project data.

Aggregate numbers only; no text is printed.

Validation proxy: sample N train queries (seed 42); the gold item is train_gold.item_id.
Queries = the 5 reviews concatenated. Documents = catalog title + features + description
+ store. Reports Recall@10 / @100 and the category statistics needed to judge a hard
category filter.

Usage: DATA_DIR=/path/to/data python bm25_probe.py [--n 500]
"""

import argparse
import collections
import json
import math
import os
import random
import re
import time
import unicodedata
from typing import Any, Sequence

from common import query_text

# (postings, idf, doc lengths, average length, k1, b) as built by build_index
BM25Index = tuple[
    dict[str, list[tuple[int, int]]], dict[str, float], list[int], float, float, float
]


def fold(s: str | None) -> str:
    """Lowercase, NFKD-normalize, and strip combining marks (café -> cafe).

    Non-Latin scripts are kept.
    """
    s = (s or "").lower()
    if s.isascii():  # NFKD and combining-mark stripping are no-ops on ASCII
        return s
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


STOP = set(
    "a an and "
    "are as at be but by for from has have in is it its of on or that "
    "the this to was were with you your i my we our they them this".split()
)
TOK = re.compile(r"\w+")  # Unicode-aware: keeps kana/hangul/accented letters


def tokenize(s: str | None) -> list[str]:
    return [t for t in TOK.findall(fold(s)) if t not in STOP and len(t) > 1]


def build_index(
    docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75
) -> BM25Index:
    n = len(docs)
    lens = [len(d) for d in docs]
    avgdl = sum(lens) / n
    post = collections.defaultdict(list)  # term -> [(doc_idx, tf)]
    for i, toks in enumerate(docs):
        for t, tf in collections.Counter(toks).items():
            post[t].append((i, tf))
    idf = {
        t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in post.items()
    }
    return post, idf, lens, avgdl, k1, b


def search(index: BM25Index, qtoks: list[str], k: int) -> list[int]:
    post, idf, lens, avgdl, k1, b = index
    scores: dict[int, float] = collections.defaultdict(float)
    for t, qtf in collections.Counter(qtoks).items():
        if t not in post:
            continue
        w = idf[t]
        for i, tf in post[t]:
            scores[i] += w * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[i] / avgdl))
    return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument(
        "--dedupe-store",
        action="store_true",
        help="drop the store field from "
        "the document when all "
        "its tokens already "
        "occur in the title",
    )
    args = ap.parse_args()
    d = os.environ["DATA_DIR"]  # required; no personal default in the repo
    cat = json.load(open(os.path.join(d, "catalog.json"), encoding="utf-8"))
    tr = json.load(open(os.path.join(d, "train_gold.json"), encoding="utf-8"))

    t0 = time.time()

    def doc_text(c: dict[str, Any]) -> str:
        title, store = c.get("title") or "", c.get("store") or ""
        if args.dedupe_store and store and set(tokenize(store)) <= set(tokenize(title)):
            store = ""  # brand already in title: adding it again only inflates its tf
        return " ".join(
            [title, store, c.get("features") or "", c.get("description") or ""]
        )

    docs = [tokenize(doc_text(c)) for c in cat]
    print(f"dedupe_store={args.dedupe_store}")
    idx = build_index(docs)
    ids = [c["item_id"] for c in cat]
    pos = {x: i for i, x in enumerate(ids)}
    print(f"index: {len(docs)} docs, {len(idx[0])} terms, {time.time() - t0:.1f}s")

    rng = random.Random(42)
    sample = rng.sample(tr, args.n)
    hits = {1: 0, 10: 0, 100: 0}
    # gold leaf appears among categories of retrieved TRAIN items (labelled pool only)
    cat_hit_at10 = 0
    train_items = {t["item_id"]: t["category_path"] for t in tr}
    t0 = time.time()
    for q in sample:
        qtoks = tokenize(query_text(q))
        top = search(idx, qtoks, 100)
        top_ids = [ids[i] for i in top]
        gold = pos[q["item_id"]]
        rank = top.index(gold) + 1 if gold in top else None
        for k in hits:
            if rank is not None and rank <= k:
                hits[k] += 1
        labelled_cats = [train_items[x] for x in top_ids[:10] if x in train_items]
        if q["category_path"] in labelled_cats:
            cat_hit_at10 += 1
    n = len(sample)
    print(
        f"BM25 (n={n}, catalog pool 50k): "
        f"R@1={hits[1] / n:.3f} R@10={hits[10] / n:.3f} R@100={hits[100] / n:.3f}  "
        f"({time.time() - t0:.1f}s)"
    )
    print(
        f"gold leaf present among top-10 labelled items' leaves: {cat_hit_at10 / n:.3f}"
    )

    # Category structure (needed for the hard-filter vs soft-score decision)
    paths = [t["category_path"] for t in tr]
    lvl = [
        collections.Counter(" > ".join(p.split(" > ")[:k]) for p in paths)
        for k in (1, 2, 3)
    ]
    for k, c in zip((1, 2, 3), lvl):
        sizes = sorted(c.values())
        print(
            f"level {k}: {len(c)} groups, "
            f"min/median/max size = {sizes[0]}/{sizes[len(sizes) // 2]}/{sizes[-1]}"
        )
    leaf = collections.Counter(paths)
    print(
        f"leaf: {len(leaf)} classes, "
        f"min/median/max = {min(leaf.values())}/"
        f"{sorted(leaf.values())[len(leaf) // 2]}/{max(leaf.values())}"
    )


if __name__ == "__main__":
    main()
