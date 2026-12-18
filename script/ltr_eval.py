"""Learning-to-rank over BM25 + bge-m3 candidates (seed 42).

Evaluated on the 1,000 held-out queries.

Candidates per query = union of BM25 top-100 and dense top-100. Each candidate gets
features computed only from
review text, catalog metadata and the two retrieval scores (no category labels, so no
label leakage):
  bm25 raw, bm25 min-max, dense cosine, dense min-max, bm25 rank, dense rank, hybrid
  (0.2/0.8) score,
  product text length, has-store, has-features.
Model: sklearn HistGradientBoostingClassifier (pointwise, label = gold item), trained on
the train sample.
Training queries never include the held-out queries.

Needs numpy, scikit-learn, and embeddings from dense_encode.py --train-sample N
(train_emb.npy, train_qids.json). Usage: python ltr_eval.py --data-dir DATA --emb-dir
EMB
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25_probe import BM25Index, build_index, tokenize  # noqa: E402
from dense_eval import bm25_full, minmax  # noqa: E402

SEED = 42
K = 100


def candidates_for(
    q_txt_tokens: list[str], index: BM25Index, C: np.ndarray, qv: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    bm = bm25_full(index, q_txt_tokens, n)
    dn = C @ qv
    bm_top = np.argsort(-bm)[:K]
    dn_top = np.argsort(-dn)[:K]
    cand = np.array(sorted(set(bm_top.tolist()) | set(dn_top.tolist())))
    bm_rank = np.full(n, 10_000, dtype=np.int32)
    bm_rank[np.argsort(-bm)[:1000]] = np.arange(1, 1001)
    dn_rank = np.full(n, 10_000, dtype=np.int32)
    dn_rank[np.argsort(-dn)[:1000]] = np.arange(1, 1001)
    bmn, dnn = minmax(bm), minmax(dn)
    feats = np.column_stack(
        [
            bm[cand],
            bmn[cand],
            dn[cand],
            dnn[cand],
            bm_rank[cand],
            dn_rank[cand],
            0.2 * bmn[cand] + 0.8 * dnn[cand],
        ]
    )
    return cand, feats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--train-limit", type=int, default=0)
    args = ap.parse_args()
    np.random.seed(SEED)
    random.seed(SEED)

    cat = json.load(open(os.path.join(args.data_dir, "catalog.json"), encoding="utf-8"))
    tr = json.load(
        open(os.path.join(args.data_dir, "train_gold.json"), encoding="utf-8")
    )
    ids = [c["item_id"] for c in cat]
    pos = {x: i for i, x in enumerate(ids)}
    n = len(ids)
    held_all = random.Random(42).sample(tr, 1000)
    held_by_id = {q["query_id"]: q for q in held_all}

    C = np.load(os.path.join(args.emb_dir, "catalog_emb.npy")).astype(np.float32)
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

    t0 = time.time()
    # ---- training data
    Tq = np.load(os.path.join(args.emb_dir, "train_emb.npy")).astype(np.float32)
    tqids = json.load(open(os.path.join(args.emb_dir, "train_qids.json")))
    train_by_id = {q["query_id"]: q for q in tr}
    if args.train_limit:
        tqids, Tq = tqids[: args.train_limit], Tq[: args.train_limit]
    X: Any = []
    y: Any = []
    for k, qid in enumerate(tqids):
        q = train_by_id[qid]
        cand, f = candidates_for(
            tokenize(" ".join(r["text"] for r in q["reviews"])), index, C, Tq[k], n
        )
        f = np.column_stack([f, extra[cand]])
        X.append(f)
        y.append((cand == pos[q["item_id"]]).astype(np.int8))
    X, y = np.vstack(X), np.concatenate(y)
    print(
        f"train: {len(tqids)} queries, {len(y)} candidate rows, "
        f"positives {int(y.sum())} ({time.time() - t0:.0f}s)",
        flush=True,
    )

    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, random_state=SEED
    )
    model.fit(X, y)
    print(f"model fit ({time.time() - t0:.0f}s)", flush=True)

    # ---- held-out evaluation
    Hq = np.load(os.path.join(args.emb_dir, "heldout_emb.npy")).astype(np.float32)
    hqids = json.load(open(os.path.join(args.emb_dir, "heldout_qids.json")))
    gold, in_cand, ranks_ltr, ranks_hyb, ranks_bm, ranks_dn = [], [], [], [], [], []
    for k, qid in enumerate(hqids):
        q = held_by_id[qid]
        cand, f = candidates_for(
            tokenize(" ".join(r["text"] for r in q["reviews"])), index, C, Hq[k], n
        )
        f = np.column_stack([f, extra[cand]])
        p = model.predict_proba(f)[:, 1]
        gold.append(pos[q["item_id"]])
        in_cand.append(gold[-1] in set(cand.tolist()))
        ranks_ltr.append(cand[np.argsort(-p)[:10]].tolist())
        ranks_hyb.append(cand[np.argsort(-f[:, 6])[:10]].tolist())
        ranks_bm.append(cand[np.argsort(-f[:, 0])[:10]].tolist())
        ranks_dn.append(cand[np.argsort(-f[:, 2])[:10]].tolist())
    print(
        f"held-out: {len(gold)} queries, "
        f"candidate recall (union of top-100s) = {np.mean(in_cand):.3f} "
        f"({time.time() - t0:.0f}s)"
    )
    for name, r in (
        ("BM25 (cand-restricted)", ranks_bm),
        ("dense bge-m3 (cand-restricted)", ranks_dn),
        ("hybrid 0.2/0.8 (cand-restricted)", ranks_hyb),
        ("LTR (GBDT)", ranks_ltr),
    ):
        hit = [gold[i] in r[i] for i in range(len(gold))]
        print(
            f"{name}: R@10 all={np.mean(hit):.3f} "
            f"halfA={np.mean(hit[:500]):.3f} halfB={np.mean(hit[500:]):.3f}"
        )


if __name__ == "__main__":
    main()
