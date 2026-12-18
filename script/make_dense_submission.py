"""Dense-only test submission from bge-m3 embeddings (no BM25, no hybrid weight).

Inputs: data dir (catalog.json, test_queries.json) and an embedding folder written by
dense_encode.py (catalog_emb.npy, catalog_ids.json, test_emb.npy, test_qids.json). Works
for the base or fine-tuned model. Output: query_id, item_id_1..item_id_10 (1st = best),
validated like make_hybrid_submission.py. Review text is read locally and never printed.

Usage: python make_dense_submission.py --data-dir DATA --emb-dir EMB --out FILE [--limit
N]
"""

import argparse
import csv
import json
import time

import numpy as np

TOP_K = 10
CHUNK = 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--limit", type=int, default=0, help="smoke test: first N test queries only"
    )
    args = ap.parse_args()

    cat = json.load(open(f"{args.data_dir}/catalog.json", encoding="utf-8"))
    test = json.load(open(f"{args.data_dir}/test_queries.json", encoding="utf-8"))
    assert len(cat) == 50_000 and len(test) == 19_858

    ids = [c["item_id"] for c in cat]
    assert json.load(open(f"{args.emb_dir}/catalog_ids.json")) == ids
    C = np.load(f"{args.emb_dir}/catalog_emb.npy").astype(np.float32)
    T = np.load(f"{args.emb_dir}/test_emb.npy").astype(np.float32)
    tq = json.load(open(f"{args.emb_dir}/test_qids.json"))
    assert len(tq) == len(test) == len(T), (
        "test embeddings do not match test_queries.json"
    )
    assert [q["query_id"] for q in test] == tq, (
        "test embedding order does not match test_queries.json"
    )

    n = args.limit or len(test)
    fields = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    t0 = time.time()
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in range(0, n, CHUNK):
            S = (
                T[s : min(s + CHUNK, n)] @ C.T
            )  # cosine similarity; both sides are L2-normalised
            for j in range(S.shape[0]):
                row = S[j]
                top = np.argpartition(-row, TOP_K)[:TOP_K]
                top = top[np.argsort(-row[top])]
                w.writerow(
                    {
                        "query_id": tq[s + j],
                        **{
                            f"item_id_{r}": ids[top[r - 1]] for r in range(1, TOP_K + 1)
                        },
                    }
                )
            print(
                f"{min(s + CHUNK, n)}/{n} queries ({time.time() - t0:.0f}s)", flush=True
            )
    print(f"rows written: {n}", flush=True)

    with open(args.out, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cat_set = set(ids)
    assert len(rows) == n and [r["query_id"] for r in rows] == tq[:n]
    for r in rows:
        pred = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(pred)) == TOP_K and all(p in cat_set for p in pred)
    print("validation passed", flush=True)


if __name__ == "__main__":
    main()
