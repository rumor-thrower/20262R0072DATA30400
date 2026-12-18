"""BM25 baseline submission for the DATA304 final project (stdlib only).

Query = the 5 reviews of a test query concatenated. Documents = title + store + features
+ description. Writes `query_id, item_id_1..item_id_10` (1st = most relevant), in the
same format as dummy_baseline.ipynb, and validates it the same way. Review text is read
locally and never printed.

Usage: DATA_DIR=/path/to/data python make_submission.py --out /path/to/submission.csv
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25_probe import build_index, search, tokenize  # noqa: E402

TOP_K = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = os.environ.get("DATA_DIR", "/path/to/data")
    cat = json.load(open(os.path.join(d, "catalog.json"), encoding="utf-8"))
    test = json.load(open(os.path.join(d, "test_queries.json"), encoding="utf-8"))
    assert len(cat) == 50_000 and len(test) == 19_858
    assert all(len(q["reviews"]) == 5 for q in test)

    t0 = time.time()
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
    idx = build_index(docs)
    ids = [c["item_id"] for c in cat]
    print(f"index built: {len(docs)} docs ({time.time() - t0:.1f}s)", flush=True)

    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        short = 0
        for n, q in enumerate(test, 1):
            qtoks = tokenize(" ".join(r["text"] for r in q["reviews"]))
            top = [ids[i] for i in search(idx, qtoks, TOP_K)]
            if (
                len(top) < TOP_K
            ):  # sparse match: pad with catalog order so each row has 10 distinct items
                short += 1
                for x in ids:
                    if len(top) == TOP_K:
                        break
                    if x not in top:
                        top.append(x)
            w.writerow(
                {
                    "query_id": q["query_id"],
                    **{f"item_id_{r}": top[r - 1] for r in range(1, TOP_K + 1)},
                }
            )
            if n % 2000 == 0:
                print(f"{n}/{len(test)} queries ({time.time() - t0:.0f}s)", flush=True)
    print(
        f"rows written: {len(test)}; rows padded (fewer than 10 BM25 hits): {short}",
        flush=True,
    )

    with open(args.out, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    catalog_set = set(ids)
    assert len(rows) == len(test)
    assert [r["query_id"] for r in rows] == [q["query_id"] for q in test]
    for r in rows:
        pred = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(pred)) == TOP_K and all(p in catalog_set for p in pred)
    print("validation passed", flush=True)


if __name__ == "__main__":
    main()
