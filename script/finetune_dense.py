"""Contrastively fine-tune BAAI/bge-m3 on (review query, gold product) pairs.

Run on a GPU runtime, e.g. SageMaker Lab.

Training pairs come only from train_gold.json minus the 1,000 held-out queries (same
rule as dense_eval.py), so held-out evaluation stays clean. Loss:
MultipleNegativesRankingLoss (in-batch negatives). Product text and query text follow
dense_encode.py exactly.

Writes the fine-tuned model to --out-dir. Then encode and evaluate with:
  python dense_encode.py --data-dir DATA --out-dir OUT_EMB --model OUT_DIR
  python dense_eval.py  ...  (point it at OUT_EMB as usual)

Usage: python finetune_dense.py --data-dir DATA --out-dir ft_bge_m3 [--epochs 1]
[--batch 16] [--lr 1e-5]
"""

import argparse
import json
import os
import random
from typing import Any


def product_text(c: dict[str, Any]) -> str:
    return " ".join(
        [
            c.get("title") or "",
            c.get("store") or "",
            c.get("features") or "",
            c.get("description") or "",
        ]
    )


def query_text(q: dict[str, Any]) -> str:
    return " ".join(r["text"] for r in q["reviews"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument(
        "--max-query",
        type=int,
        default=256,
        help="training length; encoding later uses 512",
    )
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument(
        "--exclude-train-sample",
        type=int,
        default=0,
        help="also exclude "
        "the N LTR training "
        "queries chosen by "
        "dense_encode.py "
        "--train-sample N",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="smoke test: use only the first N training pairs",
    )
    args = ap.parse_args()

    import torch
    from sentence_transformers import InputExample, SentenceTransformer
    from sentence_transformers.sentence_transformer import losses
    from torch.utils.data import DataLoader

    cat = json.load(open(os.path.join(args.data_dir, "catalog.json"), encoding="utf-8"))
    tr = json.load(
        open(os.path.join(args.data_dir, "train_gold.json"), encoding="utf-8")
    )
    # Same held-out rule as dense_eval.py / dense_encode.py: these 1,000 queries are
    # never trained on.
    held_ids = {q["query_id"] for q in random.Random(42).sample(tr, 1000)}
    rest = [q for q in tr if q["query_id"] not in held_ids]
    if args.exclude_train_sample:
        # Same draw as dense_encode.py --train-sample (seed 7 over the non-held-out
        # list), so the LTR
        # training queries get dense scores from a model that never saw their labels.
        ltr_ids = {
            q["query_id"]
            for q in random.Random(7).sample(rest, args.exclude_train_sample)
        }
        rest = [q for q in rest if q["query_id"] not in ltr_ids]
        print(f"excluded {len(ltr_ids)} LTR training queries", flush=True)
    if args.limit:
        rest = rest[: args.limit]

    prod = {c["item_id"]: product_text(c) for c in cat}
    examples = [
        InputExample(texts=[query_text(q), prod[q["item_id"]]])
        for q in rest
        if q["item_id"] in prod
    ]
    random.Random(7).shuffle(examples)
    print(
        f"training pairs: {len(examples)} (held-out {len(held_ids)} excluded)",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = (
        args.max_query
    )  # one max length for both sides of the pair during training
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch, drop_last=True)
    # MNRL: each query's positive is the product; the other products in the batch are
    # negatives.
    loss = losses.MultipleNegativesRankingLoss(model)

    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=int(0.1 * len(loader) * args.epochs),
        optimizer_params={"lr": args.lr},
        use_amp=(device == "cuda"),
        show_progress_bar=True,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    model.save(args.out_dir)
    print("saved:", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
