"""Shared rules for the retrieval scripts: splits, sample draws, and text builders.

Every script that needs the held-out set, the LTR training sample, or the exact
product/query text used by the encoder imports it from here, so the rules cannot
drift apart. Changing any seed or text format here changes every script at once.
"""

import csv
import random
from collections.abc import Iterable
from typing import Any

# held-out evaluation queries; never used for training
HELDOUT_SEED = 42
HELDOUT_N = 1000
# LTR / fine-tune training draw, taken from the non-held-out queries
LTR_SAMPLE_SEED = 7
HYBRID_ALPHA = 0.2  # BM25 weight in the hybrid score (BM25 + dense)
TOP_K = 10  # items per query in a submission


def heldout_queries(tr: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return random.Random(HELDOUT_SEED).sample(tr, HELDOUT_N)


def non_heldout(tr: list[dict[str, Any]]) -> list[dict[str, Any]]:
    held_ids = {q["query_id"] for q in heldout_queries(tr)}
    return [q for q in tr if q["query_id"] not in held_ids]


def ltr_sample(rest: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    return random.Random(LTR_SAMPLE_SEED).sample(rest, n)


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


def validate_submission(
    path: str, expected_qids: list[str], cat_ids: list[str], top_k: int = TOP_K
) -> None:
    """Read back a submission CSV and check its shape, query order, and item IDs."""
    with open(path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cat_set = set(cat_ids)
    # Explicit raises, not assert: asserts are stripped under `python -O`, and the
    # caller prints "validation passed" after this returns.
    if len(rows) != len(expected_qids):
        raise ValueError(f"{len(rows)} rows, expected {len(expected_qids)}")
    if [r["query_id"] for r in rows] != expected_qids:
        raise ValueError("query_id order does not match the test queries")
    for r in rows:
        pred = [r[f"item_id_{k}"] for k in range(1, top_k + 1)]
        if len(set(pred)) != top_k or not all(p in cat_set for p in pred):
            raise ValueError(f"invalid ranking for {r['query_id']}: {pred}")


def write_submission(path: str, rows: Iterable[tuple[str, list[str]]]) -> None:
    """Write one `query_id, item_id_1..item_id_TOP_K` row per query."""
    fields = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for qid, top in rows:
            w.writerow(
                {
                    "query_id": qid,
                    **{f"item_id_{r}": top[r - 1] for r in range(1, TOP_K + 1)},
                }
            )
