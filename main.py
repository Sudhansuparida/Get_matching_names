# main.py
"""
Get Matching Person Names (AI embeddings + cosine search)
- Reads names from data/names.csv (column "name")
- Builds / loads embeddings using sentence-transformers
- Finds top-k similar names for user input using cosine similarity (NumPy)
"""

import os
import sys
from utils import load_names_from_csv, get_embeddings, find_topk_similar, display_results

DATA_DIR = "data"
CSV_FILE = os.path.join(DATA_DIR, "names.csv")
EMBED_CACHE = os.path.join(DATA_DIR, "embeddings.npy")
MODEL_NAME = "all-MiniLM-L6-v2"  # small & fast
TOP_K = 10

def main():
    # Load names
    try:
        names = load_names_from_csv(CSV_FILE)
    except Exception as e:
        print(f"[ERROR] Could not load names CSV: {e}")
        sys.exit(1)

    print(f"✅ Loaded {len(names)} names from '{CSV_FILE}'.")

    # Build or load embeddings
    model, embeddings = get_embeddings(names, model_name=MODEL_NAME, cache_path=EMBED_CACHE)

    print("🚀 Ready. Type a name and press Enter (type 'exit' to quit).")
    while True:
        q = input("\nEnter name: ").strip()
        if not q:
            print("⚠️  Empty input — please type a name or 'exit'.")
            continue
        if q.lower() in ("exit", "quit"):
            print("👋 Exiting. Goodbye!")
            break

        results = find_topk_similar(q, names, model, embeddings, top_k=TOP_K)
        display_results(q, results)

if __name__ == "__main__":
    main()
