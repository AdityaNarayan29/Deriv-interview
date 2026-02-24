# Product Classification — Approach

## Problem

Classify 500 unlabeled products into hierarchical `L1|L2|L3` categories using 10,000 labeled reference products with pre-computed embeddings.

## Approach: Weighted k-NN with Embedding Retrieval

### Pipeline

1. **Load reference data** — Parse 10,000 JSONL entries from `gt.json` into numpy arrays (titles, categories, embeddings).
2. **Exact string match** — 7 eval titles exist verbatim in the reference set. These are matched directly via dictionary lookup.
3. **Encode eval items** — Remaining 493 titles are encoded using the same `BAAI/bge-small-en-v1.5` model via `sentence-transformers` with `normalize_embeddings=True`.
4. **Dot product similarity** — Single matrix multiply: `eval_embeddings @ gt_embeddings.T` produces a (493, 10000) similarity matrix. Equivalent to cosine similarity since both sets are L2-normalized.
5. **Weighted k-NN (k=10)** — For each eval item, find top-10 nearest neighbors. Sum their similarity scores per category. Pick the category with the highest total weight.
6. **Output** — Write `predictions.csv` with columns `product_title` and `category`.

### Key Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| **Retrieval method** | Weighted k-NN (k=10) | Handles rare categories (174 of 570 have <10 items) better than centroids. Weighted voting respects similarity magnitude. |
| **Similarity metric** | Dot product | Embeddings are L2-normalized, so dot product = cosine similarity. Faster (no division). |
| **Classification level** | Full `L1\|L2\|L3` path | Avoids error propagation — if L1 is wrong in a hierarchical approach, L2/L3 are guaranteed wrong. |
| **Indexing** | NumPy only | 500 x 10,000 = 5M dot products runs in <0.1s. FAISS adds complexity for no gain at this scale. |
| **Exact match first** | Yes | Free accuracy for overlapping items. Dictionary lookup, zero cost. |

### Why Not Centroids?

174 categories have fewer than 10 items, some have just 1. A centroid for a 1-item category is that single point. For diverse categories like "kitchenware" (spans spoons, pans, trays), a centroid averages out meaningful distinctions. k-NN lets individual items vote directly.

### Why Not Hierarchical Classification?

Classifying L1 first, then L2 within that L1, then L3 introduces error propagation. One wrong L1 prediction makes L2 and L3 impossible to recover. Direct path classification lets a close neighbor carry the correct hierarchy at all three levels simultaneously.

## Known Limitations

- **Cross-category ambiguity**: Products like "Halawa Tahina" have neighbors spanning `deli`, `snacks`, and `breakfast food`. Weighted voting can be swayed when no single category dominates among the top-k.
- **No taxonomy awareness**: The model doesn't understand that "halawa" is a deli item — it only knows what's nearby in embedding space.

## Possible Improvements

1. **Tune k** — Sweep k=5,10,15,20 using a holdout from gt.json as validation.
2. **Two-stage classification** — Classify L1 first to narrow the search space, then classify L2/L3 within that L1.
3. **Ensemble with TF-IDF** — Keyword overlap catches things that semantic embeddings miss (e.g., exact product type words like "halawa").
4. **Distance-decay weighting** — Use `sim^2` or `exp(sim * temp)` to sharpen voting toward closest neighbors.

## Runtime

| Step | Time |
|------|------|
| Load gt.json | ~3s |
| Load model (cached) | ~2s |
| Encode 493 items (CPU) | ~5-10s |
| Matrix multiply + k-NN | <1s |
| **Total** | **~15-20s** |

## Dependencies

```
pip install sentence-transformers numpy
```

## Usage

```bash
python classify.py
```

Outputs `interview-dataset/dataset/predictions.csv`.
