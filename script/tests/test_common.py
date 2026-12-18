"""The shared split and text helpers must match the expressions they replaced."""

import os
import random
import sys

SCRIPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, SCRIPT_DIR)

from common import (  # noqa: E402
    HYBRID_ALPHA,
    heldout_queries,
    ltr_sample,
    non_heldout,
    product_text,
    query_text,
)


def _queries(n: int) -> list[dict]:
    return [
        {
            "query_id": f"Q{i:05d}",
            "item_id": f"I{i % 37:05d}",
            "reviews": [{"text": f"t{i}"}],
        }
        for i in range(n)
    ]


def test_heldout_matches_original_rule():
    tr = _queries(2000)
    assert heldout_queries(tr) == random.Random(42).sample(tr, 1000)


def test_non_heldout_excludes_exactly_the_heldout_queries_in_order():
    tr = _queries(2000)
    held = {q["query_id"] for q in heldout_queries(tr)}
    rest = non_heldout(tr)
    assert len(rest) == 1000
    assert not ({q["query_id"] for q in rest} & held)
    assert rest == [q for q in tr if q["query_id"] not in held]


def test_ltr_sample_matches_original_rule():
    rest = non_heldout(_queries(2000))
    assert ltr_sample(rest, 300) == random.Random(7).sample(rest, 300)


def test_product_text_matches_original_join():
    c = {"title": "Kettle", "store": None, "features": "steel", "description": ""}
    original = " ".join(
        [
            c.get("title") or "",
            c.get("store") or "",
            c.get("features") or "",
            c.get("description") or "",
        ]
    )
    assert product_text(c) == original == "Kettle  steel "


def test_query_text_matches_original_join():
    q = {"reviews": [{"text": "good"}, {"text": "cheap"}]}
    assert query_text(q) == " ".join(r["text"] for r in q["reviews"]) == "good cheap"


def test_hybrid_alpha_complement_is_exact():
    # ltr_eval used the literals 0.2 and 0.8 before; the complement must stay 0.8.
    assert HYBRID_ALPHA == 0.2
    assert 1 - HYBRID_ALPHA == 0.8
