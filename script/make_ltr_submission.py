"""LTR test submission: train the seed-42 GBDT, then rank each test query.

Same features and model as ltr_eval.py (see that file). Queries are split across worker
processes (fork), because BM25 scoring is single-threaded Python. Output: query_id,
item_id_1..item_id_10, validated like dummy_baseline.ipynb. Review text is read locally
and never printed.

Usage: python make_ltr_submission.py --data-dir DATA --emb-dir EMB --out FILE [--workers
6]
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import sys
import time
from typing import Any

# One thread per process: each worker does its own matrix-vector products and tree
# predictions, and
# BLAS/OpenMP threads inside forked workers oversubscribe the cores (and can stall after
# fork).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25_probe import build_index, tokenize  # noqa: E402
from ltr_eval import SEED, candidates_for  # noqa: E402

TOP_K = 10
G: dict[str, Any] = {}  # shared with forked workers: index, C, extra, ids, n


def _train_row(
    args: tuple[str, list[str], np.ndarray, int],
) -> tuple[np.ndarray, np.ndarray]:
    qid, tokens, qv, gold_pos = args
    cand, f = candidates_for(tokens, G["index"], G["C"], qv, G["n"])
    f = np.column_stack([f, G["extra"][cand]])
    return f, (cand == gold_pos).astype(np.int8)


def _rank_row(args: tuple[str, list[str], np.ndarray]) -> tuple[str, list[str]]:
    qid, tokens, qv = args
    cand, f = candidates_for(tokens, G["index"], G["C"], qv, G["n"])
    f = np.column_stack([f, G["extra"][cand]])
    p = G["model"].predict_proba(f)[:, 1]
    mask = G["pool_mask"]
    p = np.where(
        mask[cand], p, -1.0
    )  # items outside the candidate pool can never be ranked first
    order = cand[np.argsort(-p)]
    top = [int(i) for i in order if mask[i]][:TOP_K]
    if (
        len(top) < TOP_K
    ):  # rare: too few pool items among the candidates, so fill from the dense ranking
        dn = G["C"] @ qv
        for i in np.argsort(-dn):
            if mask[i] and int(i) not in top:
                top.append(int(i))
                if len(top) == TOP_K:
                    break
    return qid, [G["ids"][i] for i in top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="smoke test: first N train and test queries only",
    )
    ap.add_argument(
        "--pool",
        choices=["all", "unlabelled"],
        default="all",
        help="unlabelled: rank "
        "only products "
        "that have "
        "no gold "
        "label in "
        "train_gold.json",
    )
    args = ap.parse_args()
    np.random.seed(SEED)
    random.seed(SEED)

    cat = json.load(open(os.path.join(args.data_dir, "catalog.json"), encoding="utf-8"))
    tr = json.load(
        open(os.path.join(args.data_dir, "train_gold.json"), encoding="utf-8")
    )
    test = json.load(
        open(os.path.join(args.data_dir, "test_queries.json"), encoding="utf-8")
    )
    assert len(cat) == 50_000 and (args.limit or len(test) == 19_858)
    if args.limit:
        test = test[: args.limit]
    ids = [c["item_id"] for c in cat]
    pos = {x: i for i, x in enumerate(ids)}
    n = len(ids)

    # The training sample is the one whose embeddings were produced (train_qids.json),
    # so it is
    # exactly the sample dense_encode.py --train-sample drew (seed 7, held-out queries
    # excluded).
    Tq = np.load(os.path.join(args.emb_dir, "train_emb.npy")).astype(np.float32)
    tqids = json.load(open(os.path.join(args.emb_dir, "train_qids.json")))
    train_by_id = {q["query_id"]: q for q in tr}
    if args.limit:
        tqids, Tq = tqids[: args.limit], Tq[: args.limit]
    Tq_q = [train_by_id[x] for x in tqids]

    C = np.load(os.path.join(args.emb_dir, "catalog_emb.npy")).astype(np.float32)
    assert json.load(open(os.path.join(args.emb_dir, "catalog_ids.json"))) == ids
    doc_text = [
        " ".join(
            [
                c.get("title") or "",
                c.get("store") or "",
                c.get("features") or "",
                c.get("description") or "",
            ]
        )
        for c in cat
    ]
    docs = [tokenize(t) for t in doc_text]
    index = build_index(docs)
    extra = np.column_stack(
        [
            np.array([len(d) for d in docs], dtype=np.float32),
            np.array(
                [1.0 if (c.get("store") or "").strip() else 0.0 for c in cat],
                dtype=np.float32,
            ),
            np.array(
                [1.0 if (c.get("features") or "").strip() else 0.0 for c in cat],
                dtype=np.float32,
            ),
        ]
    )
    gold_ids = {q["item_id"] for q in tr}
    pool_mask = np.array(
        [(args.pool == "all") or (x not in gold_ids) for x in ids], dtype=bool
    )
    print(f"candidate pool: {args.pool}, {int(pool_mask.sum())} products", flush=True)
    G.update(index=index, C=C, extra=extra, ids=ids, n=n, pool_mask=pool_mask)

    ctx = mp.get_context("fork")
    t0 = time.time()
    train_args = [
        (
            q["query_id"],
            tokenize(" ".join(r["text"] for r in q["reviews"])),
            Tq[k],
            pos[q["item_id"]],
        )
        for k, q in enumerate(Tq_q)
    ]
    X: Any = []
    y: Any = []
    with ctx.Pool(args.workers) as pool:
        for f, lab in pool.imap(_train_row, train_args, chunksize=16):
            X.append(f)
            y.append(lab)
    X, y = np.vstack(X), np.concatenate(y)
    print(
        f"train: {len(Tq_q)} queries, {len(y)} rows, "
        f"positives {int(y.sum())} ({time.time() - t0:.0f}s)",
        flush=True,
    )
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, random_state=SEED
    )
    model.fit(X, y)
    G["model"] = (
        # set before the ranking pool forks, so workers inherit it without pickling
        model
    )
    print(f"model fit ({time.time() - t0:.0f}s)", flush=True)

    Ts = np.load(os.path.join(args.emb_dir, "test_emb.npy")).astype(np.float32)
    tq = json.load(open(os.path.join(args.emb_dir, "test_qids.json")))
    if args.limit:
        tq, Ts = tq[: args.limit], Ts[: args.limit]
    assert len(tq) == len(test) == len(Ts)
    row_of = {qid: i for i, qid in enumerate(tq)}
    rank_args = [
        (
            q["query_id"],
            tokenize(" ".join(r["text"] for r in q["reviews"])),
            Ts[row_of[q["query_id"]]],
        )
        for q in test
    ]
    results = {}
    with ctx.Pool(args.workers) as pool:
        for k, (qid, top) in enumerate(
            pool.imap(_rank_row, rank_args, chunksize=32), 1
        ):
            results[qid] = top
            if k % 2000 == 0:
                print(f"{k}/{len(test)} queries ({time.time() - t0:.0f}s)", flush=True)

    fields = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for q in test:
            top = results[q["query_id"]]
            w.writerow(
                {
                    "query_id": q["query_id"],
                    **{f"item_id_{r}": top[r - 1] for r in range(1, TOP_K + 1)},
                }
            )
    print(f"rows written: {len(test)}", flush=True)

    with open(args.out, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cat_set = set(ids)
    assert len(rows) == len(test) and [r["query_id"] for r in rows] == [
        q["query_id"] for q in test
    ]
    for r in rows:
        pred = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(pred)) == TOP_K and all(p in cat_set for p in pred)
    print("validation passed", flush=True)


if __name__ == "__main__":
    main()
