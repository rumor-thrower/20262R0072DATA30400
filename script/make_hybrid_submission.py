"""Hybrid test submission: BM25 + bge-m3 dense, weighted by alpha.

The min-max normalised BM25 weight alpha is chosen by dense_eval.py.

Inputs: data dir (catalog.json, test_queries.json) and the embedding folder written by
dense_encode.py (catalog_emb.npy, catalog_ids.json, test_emb.npy, test_qids.json).
Output: query_id, item_id_1..item_id_10 (1st = best), validated like
dummy_baseline.ipynb. Review text is read locally and never printed.

Usage: python make_hybrid_submission.py --data-dir DATA --emb-dir EMB --out FILE
[--alpha 0.2] [--limit N]
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25_probe import build_index, tokenize  # noqa: E402
from dense_eval import bm25_full, minmax  # noqa: E402

TOP_K = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument(
        "--limit", type=int, default=0, help="smoke test: first N test queries only"
    )
    args = ap.parse_args()

    cat = json.load(open(os.path.join(args.data_dir, "catalog.json"), encoding="utf-8"))
    test = json.load(
        open(os.path.join(args.data_dir, "test_queries.json"), encoding="utf-8")
    )
    assert len(cat) == 50_000 and len(test) == 19_858

    ids = [c["item_id"] for c in cat]
    assert json.load(open(os.path.join(args.emb_dir, "catalog_ids.json"))) == ids
    C = np.load(os.path.join(args.emb_dir, "catalog_emb.npy")).astype(np.float32)
    T = np.load(os.path.join(args.emb_dir, "test_emb.npy")).astype(np.float32)
    tq = json.load(open(os.path.join(args.emb_dir, "test_qids.json")))
    assert len(tq) == len(test) == len(T), (
        "test embeddings do not match test_queries.json"
    )
    row_of = {qid: i for i, qid in enumerate(tq)}

    docs = [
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
        for c in cat
    ]
    index = build_index(docs)
    n = args.limit or len(test)
    t0 = time.time()
    fields = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k, q in enumerate(test[:n], 1):
            i = row_of[q["query_id"]]
            bm = bm25_full(
                index, tokenize(" ".join(r["text"] for r in q["reviews"])), len(ids)
            )
            dn = C @ T[i]
            score = args.alpha * minmax(bm) + (1 - args.alpha) * minmax(dn)
            top = np.argpartition(-score, TOP_K)[:TOP_K]
            top = top[np.argsort(-score[top])]
            w.writerow(
                {
                    "query_id": q["query_id"],
                    **{f"item_id_{r}": ids[top[r - 1]] for r in range(1, TOP_K + 1)},
                }
            )
            if k % 1000 == 0:
                print(f"{k}/{n} queries ({time.time() - t0:.0f}s)", flush=True)
    print(f"rows written: {n}", flush=True)

    with open(args.out, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cat_set = set(ids)
    assert len(rows) == n and [r["query_id"] for r in rows] == [
        q["query_id"] for q in test[:n]
    ]
    for r in rows:
        pred = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(pred)) == TOP_K and all(p in cat_set for p in pred)
    print("validation passed", flush=True)


if __name__ == "__main__":
    main()
