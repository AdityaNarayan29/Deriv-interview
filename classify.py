import json
import csv
import time
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer

GT_PATH = "interview-dataset/dataset/gt.json"
EVAL_PATH = "interview-dataset/dataset/eval.csv"
OUTPUT_PATH = "interview-dataset/dataset/predictions.csv"
K = 10

start = time.time()

# --- Step 1: Load ground truth ---
print("Loading ground truth...")
gt_titles = []
gt_categories = []
gt_embeddings_list = []
title_to_category = {}

with open(GT_PATH) as f:
    for line in f:
        obj = json.loads(line)
        gt_titles.append(obj["product_title"])
        gt_categories.append(obj["category"])
        gt_embeddings_list.append(obj["embeddings"])
        if obj["product_title"] not in title_to_category:
            title_to_category[obj["product_title"]] = obj["category"]

gt_embeddings = np.array(gt_embeddings_list, dtype=np.float32)  # (10000, 384)
del gt_embeddings_list  # free memory
print(f"  Loaded {len(gt_titles)} items, embeddings shape: {gt_embeddings.shape}")

# --- Step 2: Load eval products ---
print("Loading eval products...")
eval_titles = []
with open(EVAL_PATH) as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    for row in reader:
        eval_titles.append(row[0])
print(f"  Loaded {len(eval_titles)} products")

# --- Step 3: Exact match pass ---
results = {}
remaining_indices = []

for i, title in enumerate(eval_titles):
    if title in title_to_category:
        results[i] = title_to_category[title]
    else:
        remaining_indices.append(i)

print(f"  Exact matches: {len(results)}, remaining: {len(remaining_indices)}")

# --- Step 4: Encode remaining eval items ---
print("Loading embedding model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

remaining_titles = [eval_titles[i] for i in remaining_indices]
print(f"Encoding {len(remaining_titles)} products...")
eval_embeddings = model.encode(
    remaining_titles,
    batch_size=64,
    normalize_embeddings=True,
    show_progress_bar=True,
)
eval_embeddings = np.array(eval_embeddings, dtype=np.float32)

# --- Step 5: Weighted k-NN classification ---
print("Computing similarities and classifying...")
similarity_matrix = eval_embeddings @ gt_embeddings.T  # (N, 10000)

for idx_in_remaining, eval_idx in enumerate(remaining_indices):
    sims = similarity_matrix[idx_in_remaining]

    # Top-K indices (partial sort for efficiency)
    top_k_indices = np.argpartition(sims, -K)[-K:]
    top_k_indices = top_k_indices[np.argsort(sims[top_k_indices])[::-1]]

    # Weighted vote
    category_weights = defaultdict(float)
    for ki in top_k_indices:
        category_weights[gt_categories[ki]] += sims[ki]

    best_category = max(category_weights, key=category_weights.get)
    results[eval_idx] = best_category

# --- Step 6: Write output ---
with open(OUTPUT_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["product_title", "category"])
    for i in range(len(eval_titles)):
        writer.writerow([eval_titles[i], results[i]])

elapsed = time.time() - start
print(f"\nWrote {len(results)} predictions to {OUTPUT_PATH}")
print(f"Total time: {elapsed:.1f}s")

# --- Step 7: Diagnostic sample ---
print("\n--- Sample Predictions (first 10) ---")
for idx_in_remaining in range(min(10, len(remaining_indices))):
    eval_idx = remaining_indices[idx_in_remaining]
    sims = similarity_matrix[idx_in_remaining]
    top_3 = np.argsort(sims)[-3:][::-1]

    print(f"\n  {eval_titles[eval_idx]}")
    print(f"  → Predicted: {results[eval_idx]}")
    for ki in top_3:
        print(f"    Neighbor: [{gt_titles[ki]}] sim={sims[ki]:.4f} cat={gt_categories[ki]}")
