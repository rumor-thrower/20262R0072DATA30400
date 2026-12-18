"""Encode catalog and queries with BAAI/bge-m3 for dense retrieval.

Run on a GPU runtime, e.g. SageMaker Lab.

Writes, into --out-dir:
  catalog_ids.json, catalog_emb.npy     (float16, L2-normalised, one row per catalog
  item)
  heldout_qids.json, heldout_emb.npy    (the 1,000 held-out train queries, same sample
  as bm25 probes)
  test_qids.json, test_emb.npy          (all test queries)

Product text = title + store + features (+ description), truncated to --max-doc tokens.
Query text = the 5 reviews joined, truncated to --max-query tokens. Requires: sentence-
transformers, torch (CUDA recommended). Review text stays in the runtime; nothing is
sent elsewhere.

Usage: python dense_encode.py --data-dir DATA --out-dir OUT [--limit N] [--device cuda]
"""

import argparse
import json
import os
import random
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--max-doc", type=int, default=256)
    ap.add_argument("--max-query", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="smoke test: encode only the first N items/queries",
    )
    ap.add_argument(
        "--train-sample",
        type=int,
        default=0,
        help="also "
        "encode N train queries "
        "that are NOT in the "
        "held-out set (for "
        "learning-to-rank)",
    )
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    model = SentenceTransformer(args.model, device=device)
    if device == "cuda":
        model = model.half()

    cat = json.load(open(os.path.join(args.data_dir, "catalog.json"), encoding="utf-8"))
    tr = json.load(
        open(os.path.join(args.data_dir, "train_gold.json"), encoding="utf-8")
    )
    test = json.load(
        open(os.path.join(args.data_dir, "test_queries.json"), encoding="utf-8")
    )
    # Same held-out rule as script/bm25_probe.py (random.Random(42).sample(train, n)).
    held = random.Random(42).sample(tr, 1000)

    def enc(texts: list[str], max_len: int, name: str) -> np.ndarray:
        model.max_seq_length = max_len
        t0 = time.time()
        emb = model.encode(
            texts,
            batch_size=args.batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float16)
        print(f"{name}: {len(texts)} in {time.time() - t0:.0f}s", flush=True)
        return emb

    lim = args.limit or None
    cat = cat[:lim]
    cat_ids = [c["item_id"] for c in cat]
    cat_txt = [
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
    np.save(
        os.path.join(args.out_dir, "catalog_emb.npy"),
        enc(cat_txt, args.max_doc, "catalog"),
    )
    json.dump(cat_ids, open(os.path.join(args.out_dir, "catalog_ids.json"), "w"))

    jobs = [("heldout", held[:lim]), ("test", test[:lim])]
    if args.train_sample:
        held_ids = {q["query_id"] for q in held}
        rest = [q for q in tr if q["query_id"] not in held_ids]
        # Same seed as the held-out rule; the held-out queries are never used for
        # training.
        jobs.append(("train", random.Random(7).sample(rest, args.train_sample)))
    for name, qs in jobs:
        ids = [q["query_id"] for q in qs]
        txt = [" ".join(r["text"] for r in q["reviews"]) for q in qs]
        np.save(
            os.path.join(args.out_dir, f"{name}_emb.npy"),
            enc(txt, args.max_query, name),
        )
        json.dump(ids, open(os.path.join(args.out_dir, f"{name}_qids.json"), "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
