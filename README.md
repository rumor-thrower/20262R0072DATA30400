# 20262R0072DATA30400
Repo for DATA304 class final project

This section records how the submitted results were produced: data, models, commands,
and the scores they gave on Kaggle. Run commands from the repository root.

## Reproducing the results
### 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

The GPU steps (embedding with bge-m3, fine-tuning) ran on SageMaker Lab. Its versions of
`torch`, `sentence-transformers`, `datasets`, and `accelerate` are not yet recorded in
`requirements.txt`; see the comments there.

### 2. Data

`data/` is tracked in this repository. Verify it matches the files that produced the
results:

```
8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d  data/catalog.json
3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8  data/test_queries.json
8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c  data/train_gold.json
aeb6d7ed977ca6dc7525460e7ba9a5187d1c74f2b6ad0e201bfcbf5cc9db872f  data/category_taxonomy.txt
380db160e99a391459328405138a8ca004360faf21122925bf1e34dce1d312db  data/dummy_baseline.ipynb
```

Check with `sha256sum data/*`. Keep the files byte-identical: the pre-commit hooks skip
`data/` for this reason.

### 3. Models

- Base encoder: `BAAI/bge-m3`, Hugging Face commit `5617a9f61b028005a4858fdac845db406aefb181`.
  Pin it by revision when downloading (`revision=...`).
- Fine-tuned encoders (not in the repository; they exist only on Lab):
  - `ft_bge_m3`: trained on all training pairs except the 1,000 held-out queries.
  - `ft_bge_m3_v2`: also excludes the 3,000 queries used to train LTR (see step 4b).

### 4. Pipeline

#### a. Fine-tuning (Lab, GPU)

```bash
# v1: all training pairs except the held-out set (defaults: 1 epoch, batch 16, lr 1e-5)
python script/finetune_dense.py --data-dir data --out-dir ft_bge_m3

# v2: also exclude the 3,000 LTR training queries (must match step b's sample)
python script/finetune_dense.py --data-dir data --out-dir ft_bge_m3_v2 --exclude-train-sample 3000
```

#### b. Embeddings (Lab, GPU)

```bash
# base model
python script/dense_encode.py --data-dir data --out-dir embeddings --train-sample 3000
# fine-tuned v1 and v2
python script/dense_encode.py --data-dir data --out-dir embeddings/ft --model ft_bge_m3 --train-sample 3000
python script/dense_encode.py --data-dir data --out-dir embeddings/ft2 --model ft_bge_m3_v2 --train-sample 3000
```

The output folder holds `catalog_emb.npy`, `test_emb.npy`, `heldout_emb.npy`, and
`train_emb.npy` with their `*_qids.json` / `catalog_ids.json` files.

#### c. Submissions

```bash
mkdir -p submission
# BM25 baseline (reads DATA_DIR from the environment)
DATA_DIR=data python script/make_submission.py --out submission/submission_bm25.csv
# dense only
python script/make_dense_submission.py --data-dir data --emb-dir embeddings/ft --out submission/submission_dense_ft.csv
# hybrid (BM25 + dense, alpha 0.2)
python script/make_hybrid_submission.py --data-dir data --emb-dir embeddings --out submission/submission_hybrid.csv
# learning-to-rank on the v2 embeddings (best submission)
python script/make_ltr_submission.py --data-dir data --emb-dir embeddings/ft2 --out submission/submission_ltr_ft2.csv
```

`make_ltr_submission.py` runs with six worker processes by default (`--workers`).

### 5. Held-out checks

```bash
python script/dense_eval.py --data-dir data --emb-dir embeddings/ft2
python script/ltr_eval.py --data-dir data --emb-dir embeddings/ft2
```

Measured on the 1,000 held-out queries (ft2 embeddings):

| method | R@10 |
|---|---|
| BM25 (candidates restricted) | 0.304 |
| dense, bge-m3 ft2 | 0.582 |
| hybrid 0.2/0.8 | 0.595 |
| LTR (HistGradientBoosting) | 0.627 |

### 6. Kaggle public scores

| submission | score | notes |
|---|---|---|
| BM25 | 0.314 | |
| hybrid | 0.508 | |
| LTR, full catalog | 0.54768 | |
| dense, ft v1 | 0.61093 | |
| dense, ft v2 | 0.6066 | |
| LTR, ft v2 | 0.64085 | best so far |

These scores came from earlier commits. Two later changes can shift the outputs slightly:
the BM25 term order is now fixed (`fe1ea25`), which may move a near-tie item.
The sparse BM25 scorer gave identical LTR and hybrid outputs on the sample checked.
Regenerating a submission may therefore differ in the last decimals from the file
that was uploaded.

### 7. Known limits

- GPU embedding is not bit-for-bit deterministic across hardware.
- ColBERT late-interaction reranking was tested and did not beat LTR. Its scripts are on
  the local branch `colbert-experiment`, not `main`.
