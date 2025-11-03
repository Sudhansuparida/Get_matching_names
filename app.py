# app.py
import streamlit as st
import os
from utils import load_names_from_csv, get_embeddings, find_topk_similar

DATA_DIR = "data"
CSV_FILE = os.path.join(DATA_DIR, "names.csv")
EMBED_CACHE = os.path.join(DATA_DIR, "embeddings.npy")
MODEL_NAME = "all-MiniLM-L6-v2"

# Streamlit UI settings
st.set_page_config(
    page_title="AI Name Matching System",
    page_icon="🔍",
    layout="centered",
)

st.title("🔍 Get Matching Person Names")
st.write("Find the most similar names from your dataset using AI embeddings and cosine similarity.")

# Load data
with st.spinner("Loading dataset..."):
    names = load_names_from_csv(CSV_FILE)
st.success(f"Loaded {len(names)} names ✅")

# Load model & embeddings
with st.spinner("Loading embeddings (first time may take 1–2 mins)..."):
    model, embeddings = get_embeddings(names, model_name=MODEL_NAME, cache_path=EMBED_CACHE)

st.markdown("---")
name_input = st.text_input("Enter a name to search:", placeholder="e.g. Geetha, John, Ayesha...")

if name_input:
    with st.spinner("Finding similar names..."):
        results = find_topk_similar(name_input, names, model, embeddings, top_k=10)

    if results:
        st.subheader(f"✨ Best Match: **{results[0][0]}** (Score: {results[0][1]:.4f})")
        st.markdown("### 🧩 Top 10 Matches:")
        for i, (name, score) in enumerate(results, start=1):
            st.write(f"{i}. **{name}** — Similarity: `{score:.4f}`")
else:
    st.info("Please type a name above to find similar names.")

st.markdown("---")
st.caption("Developed with ❤️ using Streamlit and Sentence Transformers")
