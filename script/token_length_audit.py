"""Aggregate-only bert-base-uncased token-length audit (DATA304 final project).

Each query is made of its 5 reviews.

No review text is ever printed or written: every output leaf is a number/bool/None
(guard `check`).

Usage
  DATA_DIR=/path/with/json python token_length_audit.py --out toklen_stats.json
  [--sample 0] [--tokenizer bert-base-uncased]
  python token_length_audit.py --plot toklen_stats.json --fig toklen_hist.png      #
  figure from the numbers-only JSON
  python token_length_audit.py --decide toklen_stats.json                           #
  apply the pre-set decision rules

Reads train_gold.json and (if present) test_queries.json; record = {query_id, reviews:
[{text, ...} x5], ...}.
Per split, on the SAME set of queries (all, or a seed-42 sample of --sample queries per
split):
  * query length, "sep" format  = [CLS] r1 [SEP] r2 [SEP] ... r5 [SEP]   = sum(n_i) +
  6  (format of prereg v1.1 D3)
  * query length, "space" format = [CLS] r1 r2 ... r5 [SEP]              = sum(n_i) + 2
  * per-review length            = [CLS] r_i [SEP]                       = n_i + 2
  (non-empty reviews)
  n_i = wordpiece count of review i without special tokens. A sequence is truncated
  iff its length > max_length.
Additivity sum(n_i) == len(tokenize(" ".join(texts))) is checked on every query and the
mismatch count reported.
Truncation retention (kept tokens / total) is reported for three query-side policies at
L in {256, 512}:
  naive_tail (keep the first L-6 content tokens), fixed per-review budget
  floor((L-6)/5) (= 50 / 101),
  water-filling budget (unused budget of short reviews is redistributed), and for per-
  review encoding at
  Lr in {64, 128, 256}. Cost proxies: tokens and sum(len^2) per query (dynamic
  padding) relative to concat@512.
"""

import argparse
import json
import os
import random
from typing import Any, Sequence

import numpy as np

SEED = 42
QS = {
    "p01": 0.01,
    "p05": 0.05,
    "p10": 0.1,
    "p50": 0.5,
    "p90": 0.9,
    "p95": 0.95,
    "p99": 0.99,
    "max": 1.0,
}
L_QUERY = (256, 512)
L_REVIEW = (64, 128, 256)
N_SPECIAL_SEP, N_SPECIAL_SPACE = 6, 2
EDGES = list(range(0, 1025, 16))  # histogram bin edges (tokens); last bin open-ended
D_MODEL = 768  # bert-base hidden size, for the FLOPs proxy


def as_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return " ".join(as_text(i) for i in x)
    return str(x)


def review_texts(q: dict[str, Any], counters: dict[str, int]) -> list[str]:
    out = []
    revs = q.get("reviews")
    if not isinstance(revs, list):
        counters["queries_reviews_not_list"] += 1
        revs = []
    for r in revs:
        if isinstance(r, dict):
            if "text" not in r:
                counters["reviews_missing_text_key"] += 1
            elif r["text"] is None:
                counters["reviews_text_none"] += 1
            out.append(as_text(r.get("text")))
        else:
            counters["reviews_not_dict"] += 1
            out.append(as_text(r))
    return out


def stats(v: Any, thresholds: Sequence[float] = ()) -> dict[str, Any]:
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return {"n": 0}
    out = {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std())}
    out.update({k: float(np.quantile(v, q)) for k, q in QS.items()})
    for t in thresholds:
        out[f"share_gt_{t}"] = float(np.mean(v > t))
    return out


def hist(v: Any) -> list[int]:
    v = np.minimum(np.asarray(v, dtype=float), EDGES[-1] - 1e-9)
    return np.histogram(v, bins=EDGES)[0].tolist()


def waterfill(n: Any, budget: float) -> np.ndarray:
    """Max-min fair allocation of `budget` content tokens over reviews.

    `n` holds the review lengths (array). Returns kept tokens per review.
    """
    n = np.asarray(n, dtype=float)
    if n.sum() <= budget:
        return n.copy()
    lo, hi = 0.0, float(n.max())
    for _ in range(60):  # bisection on the per-review cap
        mid = (lo + hi) / 2
        if np.minimum(n, mid).sum() > budget:
            hi = mid
        else:
            lo = mid
    return np.minimum(n, np.floor(lo))


def audit_split(qs: Any, tok: Any, sample: Any, name: str) -> dict[str, Any]:
    counters = {
        k: 0
        for k in (
            "queries_reviews_not_list",
            "reviews_missing_text_key",
            "reviews_text_none",
            "reviews_not_dict",
        )
    }
    idx = list(range(len(qs)))
    if sample and sample < len(qs):
        idx = sorted(random.Random(SEED).sample(idx, sample))
    texts = [review_texts(qs[i], counters) for i in idx]
    flat = [t for ts in texts for t in ts]
    n_flat = (
        [len(x) for x in tok(flat, add_special_tokens=False)["input_ids"]]
        if flat
        else []
    )
    joined = [
        len(x)
        for x in tok([" ".join(ts) for ts in texts], add_special_tokens=False)[
            "input_ids"
        ]
    ]
    per_q, pos = [], 0
    for ts in texts:
        per_q.append(np.asarray(n_flat[pos : pos + len(ts)], dtype=float))
        pos += len(ts)
    sums = np.array([a.sum() for a in per_q])
    n_rev = np.array([len(a) for a in per_q])
    q_sep, q_space = sums + N_SPECIAL_SEP, sums + N_SPECIAL_SPACE
    empty = np.array([t.strip() == "" for t in flat], dtype=bool)
    n_arr = np.asarray(n_flat, dtype=float)
    r_len = n_arr[~empty] + 2

    out: dict[str, Any] = {
        "n_queries_total": len(qs),
        "n_queries_used": len(idx),
        "n_reviews_used": len(flat),
        "reviews_per_query": {
            str(k): int((n_rev == k).sum()) for k in sorted(set(n_rev.tolist()))
        },
        "empty_reviews": int(empty.sum()),
        "queries_all_empty": int(sum(all(t.strip() == "" for t in ts) for ts in texts)),
        "nonempty_reviews_zero_tokens": int(((n_arr == 0) & ~empty).sum()),
        "additivity_mismatch_queries": int(np.sum(np.asarray(joined) != sums)),
        "schema": counters,
        "query_sep_tokens": stats(q_sep, L_QUERY),
        "query_space_tokens": stats(q_space, L_QUERY),
        "review_tokens": stats(r_len, L_REVIEW + (512,)),
        "review_content_tokens_by_position": {
            str(p + 1): stats([a[p] for a in per_q if len(a) > p]) for p in range(5)
        },
        "longest_review_share_of_query": stats(
            [a.max() / a.sum() for a in per_q if a.sum() > 0]
        ),
        "hist_edges": EDGES,
        "hist_query_sep": hist(q_sep),
        "hist_review": hist(r_len),
    }

    trunc = {}
    for L in L_QUERY:
        budget = L - N_SPECIAL_SEP
        b_fix = budget // 5
        kept_naive, kept_fix, kept_wf, full_kept, rev5_lost, min_ret_fix, min_ret_wf = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for a in per_q:
            if a.sum() == 0:
                continue
            cum = np.cumsum(a)
            naive = np.clip(
                budget - (cum - a), 0, a
            )  # tokens of each review that survive tail truncation
            fix = np.minimum(a, b_fix)
            wf = waterfill(a, budget)
            kept_naive.append(naive.sum() / a.sum())
            kept_fix.append(fix.sum() / a.sum())
            kept_wf.append(wf.sum() / a.sum())
            full_kept.append(int((naive >= a).sum()))
            rev5_lost.append(bool(len(a) == 5 and a[4] > 0 and naive[4] == 0))
            nz = a > 0
            min_ret_fix.append(float((fix[nz] / a[nz]).min()))
            min_ret_wf.append(float((wf[nz] / a[nz]).min()))
        tot = sums[sums > 0].sum()
        trunc[f"L{L}"] = {
            "content_budget": budget,
            "fixed_per_review_budget": b_fix,
            "share_queries_truncated": float(np.mean(q_sep > L)),
            "naive_tail_token_retention_pooled": (
                float(np.sum(np.minimum(sums, budget)) / tot) if tot else None
            ),
            "naive_tail_retention_per_query": stats(kept_naive),
            "naive_tail_reviews_fully_kept": {
                str(k): int(np.sum(np.asarray(full_kept) == k)) for k in range(6)
            },
            "naive_tail_share_review5_fully_lost": (
                float(np.mean(rev5_lost)) if rev5_lost else None
            ),
            "fixed_budget_retention_per_query": stats(kept_fix),
            "fixed_budget_share_reviews_cut": (
                float(np.mean(n_arr[~empty] > b_fix)) if (~empty).any() else None
            ),
            "fixed_budget_min_review_retention": stats(min_ret_fix),
            "waterfill_retention_per_query": stats(kept_wf),
            "waterfill_min_review_retention": stats(min_ret_wf),
        }
    for Lr in L_REVIEW:
        nn = n_arr[~empty]
        trunc[f"per_review_L{Lr}"] = {
            "share_reviews_truncated": float(np.mean(nn + 2 > Lr)) if nn.size else None,
            "token_retention_pooled": (
                float(np.minimum(nn, Lr - 2).sum() / nn.sum()) if nn.sum() else None
            ),
            "share_queries_with_any_cut_review": float(
                np.mean([np.any(a + 2 > Lr) for a in per_q])
            ),
        }
    out["truncation"] = trunc

    # cost proxies per query with dynamic padding (tokens processed; sum len^2 ~
    # attention); relative to concat@512
    def cost(lens_list: Any) -> tuple[float, float]:
        return float(np.mean([np.sum(arr) for arr in lens_list])), float(
            np.mean([np.sum(np.square(arr)) for arr in lens_list])
        )

    def flops(
        lens_list: Any,
    ) -> (
        float
    ):  # per layer per sequence: 24 d^2 L (QKV/out/FFN matmuls) + 4 d L^2 (QK^T, AV)
        return float(
            np.mean(
                [
                    np.sum(
                        24 * D_MODEL**2 * np.asarray(arr, float)
                        + 4 * D_MODEL * np.square(np.asarray(arr, float))
                    )
                    for arr in lens_list
                ]
            )
        )

    ref_t, ref_a = cost([[min(x, 512)] for x in q_sep])
    ref_f = flops([[min(x, 512)] for x in q_sep])
    c: dict[str, Any] = {}
    for L in L_QUERY:
        t, a2 = cost([[min(x, L)] for x in q_sep])
        c[f"concat_L{L}"] = {
            "tokens_mean": t,
            "tokens_rel": t / ref_t,
            "attn_rel": a2 / ref_a,
            "flops_rel": flops([[min(x, L)] for x in q_sep]) / ref_f,
            "fixed_pad_flops_rel": flops([[L]]) / ref_f,
            "fixed_pad_tokens_rel": L / ref_t,
        }
    for Lr in L_REVIEW:
        lens = [np.minimum(a[a > 0] + 2, Lr) for a in per_q]
        t, a2 = cost(lens)
        c[f"per_review_L{Lr}"] = {
            "tokens_mean": t,
            "tokens_rel": t / ref_t,
            "attn_rel": a2 / ref_a,
            "flops_rel": flops(lens) / ref_f,
            "fixed_pad_flops_rel": flops([[Lr] * 5]) / ref_f,
            "fixed_pad_tokens_rel": 5 * Lr / ref_t,
        }
    out["cost_proxy_vs_concat512_dynamic"] = c
    out["_q_sep"] = q_sep
    return out


# ---- decision rules, fixed BEFORE seeing real numbers (thresholds are arbitrary
# choices, stated in the design note) ----
# share of queries/reviews truncated that counts as "inputs effectively identical"
T_NEGLIGIBLE = 0.01
T_SMALL = 0.05  # share of queries over 256 that still allows a 256 candidate
T_RET_P05 = (
    0.90  # 5th-percentile water-filling retention at 256 required for the 256 candidate
)
T_REVIEW_CUT = (
    0.02  # max share of reviews truncated when choosing the per-review max_length Lr
)
T_KS = 0.05  # train-vs-test KS D above which length shift is flagged


def decide(res: dict[str, Any], split: str = "train") -> Any:
    r = res[split]
    q, t, c = (
        r["query_sep_tokens"],
        r["truncation"],
        r["cost_proxy_vs_concat512_dynamic"],
    )
    s256, s512 = q["share_gt_256"], q["share_gt_512"]
    wf05 = t["L256"]["waterfill_retention_per_query"].get("p05", 1.0)
    out: dict[str, Any] = {}
    if s256 <= T_NEGLIGIBLE:
        out["Q1_max_length"] = (
            "256: >99% of queries "
            "fit, 256 and 512 "
            "see the same "
            "input; no "
            "ablation "
            "needed"
        )
    elif s256 <= T_SMALL and wf05 >= T_RET_P05:
        out["Q1_max_length"] = (
            "256 "
            "candidate (water-filling "
            "truncation); confirm "
            "non-inferiority vs 512 "
            "in one ablation"
        )
    else:
        out["Q1_max_length"] = (
            "512 (keep v1.1 anchor); 256 only as a cost-motivated contrast"
        )
    if s512 > T_SMALL:
        out["Q1_note"] = (
            "truncation still "
            "affects >5% of queries at "
            "512: D3 policy and a "
            "per-review arm are justified"
        )
    lr = next(
        (
            L
            for L in (64, 128, 256)
            if t[f"per_review_L{L}"]["share_reviews_truncated"] <= T_REVIEW_CUT
        ),
        256,
    )
    out["Q2_per_review_Lr"] = lr
    cut_c = t[f"per_review_L{lr}"]["share_reviews_truncated"]
    if s512 <= T_NEGLIGIBLE and cut_c <= T_NEGLIGIBLE:
        out["Q2_concat_vs_mean"] = (
            "lengths do "
            "NOT discriminate: both "
            "see ~all tokens, the "
            "difference is only "
            "aggregation "
            "(cross-review attention vs "
            "order-invariant "
            "mean) -> needs "
            "the paired "
            "experiment"
        )
    elif s512 > T_SMALL:
        out["Q2_concat_vs_mean"] = (
            "concat@512 loses "
            "tokens on >5% of "
            "queries while "
            "per-review@Lr keeps "
            "them "
            "-> "
            "per-review-mean "
            "arm justified; "
            "predicted gain "
            "concentrated in "
            "the >512 "
            "bucket"
        )
    else:
        out["Q2_concat_vs_mean"] = (
            "small "
            "truncation difference -> "
            "aggregation effect "
            "dominates; run the "
            "paired experiment"
        )
    out["cost_flops_rel"] = {k: round(v["flops_rel"], 3) for k, v in c.items()}
    out["cost_fixed_pad_flops_rel"] = {
        k: round(v["fixed_pad_flops_rel"], 3) for k, v in c.items()
    }
    if "train_vs_test" in res:
        out["length_shift_flag"] = res["train_vs_test"]["ks_stat"] > T_KS
    return out


def check(x: Any, path: str = "root") -> None:
    """Only numbers, bools, None, and lists of numbers may leave this script."""
    if isinstance(x, dict):
        for k, v in x.items():
            assert isinstance(k, str) and len(k) < 60, f"bad key at {path}"
            check(v, f"{path}.{k}")
    elif isinstance(x, list):
        for v in x:
            assert v is None or isinstance(v, (int, float, bool)), (
                f"non-numeric list item at {path}"
            )
    elif not (x is None or isinstance(x, (int, float, bool))):
        raise AssertionError(f"non-numeric leaf at {path}: {type(x).__name__}")


def summary_lines(res: dict[str, Any]) -> list[str]:
    rows = []
    for s in ("train", "test"):
        r = res.get(s)
        if not r:
            continue
        q, rv, t = r["query_sep_tokens"], r["review_tokens"], r["truncation"]
        rows.append(
            f"[{s}] queries={r['n_queries_used']} "
            f"reviews={r['n_reviews_used']} empty={r['empty_reviews']} "
            f"additivity_mismatch={r['additivity_mismatch_queries']}"
        )
        rows.append(
            f"  query(sep)  mean={q['mean']:.1f} p50={q['p50']:.0f} "
            f"p90={q['p90']:.0f} p99={q['p99']:.0f} "
            f">256={q['share_gt_256']:.3f} >512={q['share_gt_512']:.3f}"
        )
        rows.append(
            f"  review      mean={rv['mean']:.1f} p50={rv['p50']:.0f} "
            f"p90={rv['p90']:.0f} p99={rv['p99']:.0f} "
            f">64={rv['share_gt_64']:.3f} >128={rv['share_gt_128']:.3f} "
            f">256={rv['share_gt_256']:.3f} >512={rv['share_gt_512']:.3f}"
        )
        for L in L_QUERY:
            x = t[f"L{L}"]
            rows.append(
                f"  L={L}: naive retention "
                f"pooled={x['naive_tail_token_retention_pooled']:.3f} "
                f"rev5 lost={x['naive_tail_share_review5_fully_lost']:.3f} "
                f"fixed-budget({x['fixed_per_review_budget']}) "
                f"mean ret={x['fixed_budget_retention_per_query']['mean']:.3f} "
                f"waterfill mean ret={x['waterfill_retention_per_query']['mean']:.3f}"
            )
    if "train_vs_test" in res:
        rows.append(
            f"  KS(query sep) train vs test D={res['train_vs_test']['ks_stat']:.3f}"
        )
    return rows


def plot(json_path: str, fig_path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.load(open(json_path))
    e = np.asarray(res["train"]["hist_edges"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title, lines in (
        (axes[0], "hist_query_sep", "5-review query ([SEP] format)", L_QUERY),
        (axes[1], "hist_review", "single review ([CLS] r [SEP])", L_REVIEW),
    ):
        for s, col in (("train", "C0"), ("test", "C1")):
            if res.get(s):
                h = np.asarray(res[s][key], float)
                ax.step(e[:-1], h / h.sum(), where="post", color=col, label=s)
        for L in lines:
            ax.axvline(L, color="grey", ls="--", lw=0.8)
        ax.set_xlabel("bert-base-uncased tokens (incl. specials; last bin = >=1008)")
        ax.set_ylabel("share per 16-token bin")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="toklen_stats.json")
    ap.add_argument(
        "--sample",
        type=int,
        default=0,
        help="queries per split (0 = all); seed-42 sample",
    )
    ap.add_argument("--tokenizer", default="bert-base-uncased")
    ap.add_argument(
        "--plot", default=None, help="numbers-only JSON to plot (skips the audit)"
    )
    ap.add_argument("--fig", default="toklen_hist.png")
    ap.add_argument(
        "--decide",
        default=None,
        help="numbers-only JSON -> apply the pre-set rules and print",
    )
    args = ap.parse_args()
    if args.plot:
        plot(args.plot, args.fig)
        return
    if args.decide:
        print(json.dumps(decide(json.load(open(args.decide))), indent=1))
        return
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    # silences the ">512 tokens" warning; we only count tokens
    hf_logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    assert tok.is_fast, "use the fast tokenizer"
    d = os.environ["DATA_DIR"]
    res = {
        "tokenizer_vocab_size": len(tok),
        "sample_per_split": args.sample,
        "seed": SEED,
    }
    for name, fn in (("train", "train_gold.json"), ("test", "test_queries.json")):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                res[name] = audit_split(json.load(f), tok, args.sample, name)
    if res.get("train") and res.get("test"):
        from scipy.stats import ks_2samp

        ks = ks_2samp(res["train"]["_q_sep"], res["test"]["_q_sep"])
        res["train_vs_test"] = {
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
        }
    for s in ("train", "test"):
        if res.get(s):
            res[s].pop("_q_sep")
    check(res)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(summary_lines(res)))


if __name__ == "__main__":
    main()
