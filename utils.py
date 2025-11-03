# utils.py
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from typing import List, Tuple

def load_names_from_csv(csv_path: str) -> List[str]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "name" not in df.columns:
        raise ValueError("CSV must contain a 'name' column header")
    names = df["name"].dropna().astype(str).tolist()
    # remove duplicates while preserving order
    seen = set()
    unique_names = []
    for n in names:
        n_strip = n.strip()
        if n_strip and n_strip.lower() not in seen:
            seen.add(n_strip.lower())
            unique_names.append(n_strip)
    return unique_names

def get_embeddings(names: List[str], model_name: str = "all-MiniLM-L6-v2", cache_path: str = None):
    """
    Loads SentenceTransformer model and returns embeddings for the list of names.
    If cache_path is provided and file exists, loads embeddings from cache (np.load).
    """
    model = SentenceTransformer(model_name)
    if cache_path and os.path.exists(cache_path):
        try:
            embeddings = np.load(cache_path)
            if embeddings.shape[0] != len(names):
                # cache mismatch: recompute
                raise ValueError("Embedding cache size mismatch. Recomputing embeddings.")
            return model, embeddings
        except Exception:
            # recompute below
            pass
    # compute embeddings
    embeddings = model.encode(names, convert_to_numpy=True, show_progress_bar=True)
    if cache_path:
        # ensure folder exists
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, embeddings)
    return model, embeddings

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between vector a (1 x d) and matrix b (n x d).
    Returns an array of shape (n,) with similarity scores in [-1,1].
    """
    # normalize
    a_norm = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return (a_norm @ b_norm.T).flatten()

def find_topk_similar(query: str, names: List[str], model: SentenceTransformer, embeddings: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
    """
    Return list of (name, similarity_score) sorted descending.
    Similarity is cosine in [ -1, 1 ]. We map to [0,1] for display by (score+1)/2.
    """
    q_emb = model.encode([query], convert_to_numpy=True)
    sims = _cosine_similarity(q_emb, embeddings)  # shape (n,)
    # argsort descending
    idx = np.argsort(-sims)[:top_k]
    results = []
    for i in idx:
        raw = float(sims[i])
        scaled = (raw + 1.0) / 2.0  # map [-1,1] -> [0,1]
        results.append((names[i], scaled))
    return results

def display_results(query: str, results: List[Tuple[str, float]]):
    print("\n================ MATCH RESULTS ================")
    print(f"Query: {query}")
    best = results[0]
    print(f"Best Match: {best[0]}  (Score: {best[1]:.4f})\n")
    print("Ranked Matches:")
    for i, (name, score) in enumerate(results, start=1):
        print(f"{i:2d}. {name:30s}  Score: {score:.4f}")
    print("==============================================")
