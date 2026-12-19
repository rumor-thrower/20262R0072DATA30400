"""Evaluate dense retrieval and a BM25 hybrid on the held-out queries.

Dense embeddings come from dense_encode.py.

Needs numpy. BM25 uses script/bm25_probe.py (stdlib). Aggregate numbers only; no review
text is printed. The hybrid uses min-max normalised BM25 and dense cosine over the full
catalog, weighted by --alpha. alpha is chosen on the first half of the held-out queries
and reported on the second half.

Usage: python dense_eval.py --data-dir DATA --emb-dir EMB
"""

import argparse
import json
import os
import sys
import time
from typing import Sequence

import numpy as np
from common import heldout_queries, product_text, query_text

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25_probe import BM25Index, build_index, tokenize  # noqa: E402


def top_k_desc(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, best first."""
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


def bm25_full(index: BM25Index, qtoks: list[str], n_docs: int) -> np.ndarray:
    post, idf, lens, avgdl, k1, b = index
    out = np.zeros(n_docs, dtype=np.float32)
    for t in sorted(set(qtoks)):  # fixed order: float sums must not depend on hash seed
        if t not in post:
            continue
        w = idf[t]
        for i, tf in post[t]:
            out[i] += w * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[i] / avgdl))
    return out


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def recall_at(
    rank_lists: Sequence[Sequence[int]],
    gold: Sequence[int],
    ks: Sequence[int],
    idx: Sequence[int],
) -> dict[int, float]:
    out = {}
    for k in ks:
        out[k] = sum(gold[i] in rank_lists[i][:k] for i in idx) / len(idx)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    args = ap.parse_args()

    cat = json.load(open(os.path.join(args.data_dir, "catalog.json"), encoding="utf-8"))
    tr = json.load(
        open(os.path.join(args.data_dir, "train_gold.json"), encoding="utf-8")
    )
    held = heldout_queries(tr)
    ids = [c["item_id"] for c in cat]
    pos = {x: i for i, x in enumerate(ids)}

    C = np.load(os.path.join(args.emb_dir, "catalog_emb.npy")).astype(np.float32)
    cat_ids = json.load(open(os.path.join(args.emb_dir, "catalog_ids.json")))
    assert cat_ids == ids, "catalog embeddings do not match catalog.json order"
    Q = np.load(os.path.join(args.emb_dir, "heldout_emb.npy")).astype(np.float32)
    qids = json.load(open(os.path.join(args.emb_dir, "heldout_qids.json")))
    qmap = {q["query_id"]: q for q in held}
    held = [qmap[x] for x in qids]
    gold = [pos[q["item_id"]] for q in held]

    t0 = time.time()
    dense = Q @ C.T  # (1000, 50000)
    dense_rank = [list(np.argsort(-row)[:100]) for row in dense]
    print(f"dense: {time.time() - t0:.1f}s", flush=True)

    docs = [tokenize(product_text(c)) for c in cat]
    index = build_index(docs)
    bm = [bm25_full(index, tokenize(query_text(q)), len(ids)) for q in held]
    bm_rank = [list(np.argsort(-row)[:100]) for row in bm]
    print(f"bm25: {time.time() - t0:.1f}s", flush=True)

    A, B = range(0, 500), range(500, 1000)
    ks = (1, 10, 100)
    print(
        "BM25 (held-out, all 1000):",
        {k: round(v, 3) for k, v in recall_at(bm_rank, gold, ks, range(1000)).items()},
    )
    print(
        "dense bge-m3 (held-out, all 1000):",
        {
            k: round(v, 3)
            for k, v in recall_at(dense_rank, gold, ks, range(1000)).items()
        },
    )

    alphas = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
    hybs: dict[float, list[list[int]]] = {a: [] for a in alphas}
    for i in range(1000):
        bmn, dnn = minmax(bm[i]), minmax(dense[i])
        for alpha in alphas:
            hybs[alpha].append(
                list(np.argsort(-(alpha * bmn + (1 - alpha) * dnn))[:100])
            )
    best = None
    for alpha in alphas:
        hyb = hybs[alpha]
        ra = recall_at(hyb, gold, (10,), A)[10]
        rb = recall_at(hyb, gold, (10,), B)[10]
        print(
            f"hybrid alpha(BM25 weight)={alpha}: "
            f"R@10 halfA={ra:.3f} halfB={rb:.3f} "
            f"all={recall_at(hyb, gold, (10,), range(1000))[10]:.3f}",
            flush=True,
        )
        if best is None or ra > best[1]:
            best = (alpha, ra, rb)
    assert best is not None  # the alpha grid is never empty
    print(
        f"best alpha on half A = {best[0]} -> half B R@10 = {best[2]:.3f}", flush=True
    )


if __name__ == "__main__":
    main()
