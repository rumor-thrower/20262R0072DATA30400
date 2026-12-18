"""Characterization tests for the retrieval helpers, written before refactoring.

They pin down current behaviour so a refactor that changes scores, ranking or
tokenization fails loudly. Run from the repo root:
    /tmp/vizenv/bin/python -m pytest script/tests -v
(numpy is needed for dense_eval.py)
"""

import os
import sys
import unicodedata

import numpy as np
import pytest

SCRIPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, SCRIPT_DIR)

from bm25_probe import build_index, fold, search, tokenize  # noqa: E402
from dense_eval import bm25_full, minmax  # noqa: E402

DOCS = [
    ["coffee", "mug", "ceramic"],
    ["coffee", "grinder", "burr"],
    ["kettle", "steel"],
]


@pytest.fixture
def index():
    return build_index(DOCS)


# --- fold / tokenize -------------------------------------------------------


def test_fold_lowercases_and_strips_accents():
    assert fold("Café") == "cafe"


def test_fold_keeps_hangul_but_decomposes_it():
    # NFKD splits each syllable into jamo. Queries and documents are folded the
    # same way, so matching still works; this test pins that current behaviour.
    assert fold("커피") == unicodedata.normalize("NFKD", "커피")
    assert fold("커피") != "커피"


@pytest.mark.parametrize("value", [None, ""])
def test_fold_handles_none_and_empty(value):
    assert fold(value) == ""


def test_tokenize_drops_stopwords_and_single_chars():
    # "the", "a" are stopwords; "x" is one character and is dropped.
    assert tokenize("The a x Kettle") == ["kettle"]


def test_tokenize_splits_on_punctuation():
    assert tokenize("stainless-steel, kettle!") == ["stainless", "steel", "kettle"]


def test_tokenize_empty():
    assert tokenize("") == []


# --- search ----------------------------------------------------------------


def test_search_ranks_matching_doc_first(index):
    assert search(index, ["kettle"], 3)[0] == 2


def test_search_returns_at_most_k(index):
    assert len(search(index, ["coffee"], 1)) == 1


def test_search_ignores_unknown_terms(index):
    assert search(index, ["unknownterm"], 5) == []


def test_search_only_returns_docs_with_a_hit(index):
    # Only docs 0 and 1 contain "coffee".
    assert set(search(index, ["coffee"], 10)) == {0, 1}


# --- bm25_full -------------------------------------------------------------


def test_bm25_full_matches_search_scores(index):
    """bm25_full (dense array) and search (sparse dict) agree on the ranking."""
    qtoks = ["coffee", "burr", "grinder"]
    full = bm25_full(index, qtoks, len(DOCS))
    sparse_top = search(index, qtoks, len(DOCS))
    dense_top = [int(i) for i in np.argsort(-full) if full[i] > 0]
    assert sparse_top == dense_top


def test_bm25_full_zero_for_unmatched_docs(index):
    full = bm25_full(index, ["kettle"], len(DOCS))
    assert full[0] == 0.0
    assert full[1] == 0.0
    assert full[2] > 0.0


def test_bm25_full_counts_repeated_query_terms_once(index):
    once = bm25_full(index, ["kettle"], len(DOCS))
    twice = bm25_full(index, ["kettle", "kettle"], len(DOCS))
    np.testing.assert_allclose(once, twice)


# --- minmax ----------------------------------------------------------------


def test_minmax_scales_to_unit_interval():
    out = minmax(np.array([2.0, 4.0, 6.0], dtype=np.float32))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])


def test_minmax_constant_input_gives_zeros():
    # Guards against division by zero when all scores are equal.
    out = minmax(np.array([3.0, 3.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(out, [0.0, 0.0, 0.0])


def test_minmax_preserves_order():
    x = np.array([0.1, 0.9, 0.5], dtype=np.float32)
    assert list(np.argsort(minmax(x))) == list(np.argsort(x))
