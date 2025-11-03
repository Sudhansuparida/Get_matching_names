===============================================
Get Matching Person Names  —  README (Single File)
===============================================

Project overview
----------------
This project is an AI-based name-matching system that finds the most similar names
from a CSV dataset when a user enters a name. It uses sentence-transformer embeddings
and cosine similarity. A Streamlit UI is included for easy interactive testing.

Project files (place these in one project folder)
------------------------------------------------
get_matching_names/
├── data/
│   └── names.csv            <-- CSV dataset (column header: name)
├── main.py                  <-- CLI script for testing
├── utils.py                 <-- core helper functions (load, embed, search)
├── app.py                   <-- Streamlit web app
├── requirements.txt         <-- dependencies
└── README.md (this file)    <-- documentation (you are here)

requirements.txt (paste this into your requirements.txt file)
--------------------------------------------------------------
pandas>=1.1.0
numpy>=1.19.0
sentence-transformers>=2.2.2
streamlit>=1.10.0

Step-by-step installation and run (Windows / Linux)
---------------------------------------------------

1) Open terminal or PyCharm terminal and navigate to the project folder:
   Example:
     cd path/to/get_matching_names

2) (Recommended) Create and activate a Python virtual environment:

   Windows (cmd):
     python -m venv venv
     venv\Scripts\activate

   Windows (PowerShell):
     python -m venv venv
     .\venv\Scripts\Activate.ps1

   Linux / macOS:
     python3 -m venv venv
     source venv/bin/activate

3) Install dependencies from requirements.txt:
   pip install -r requirements.txt

   - This installs sentence-transformers (and its torch dependency), pandas, streamlit, numpy.
   - The first time sentence-transformers is used it will download the small model (~tens of MB).

Prepare the dataset
-------------------
- Place your CSV file at: data/names.csv
- CSV MUST have header `name`, for example:

  name
  Geetha
  Gita
  Gitu
  Geeta
  Sita
  Seetha
  Rahul
  Ayesha
  ...

- If you already have a large CSV, copy it into data/names.csv.

How the project stores/cache embeddings
--------------------------------------
- The project saves computed embeddings to: data/embeddings.npy (created automatically).
- If you update data/names.csv, delete data/embeddings.npy so embeddings will be recomputed.

How to run (CLI)
----------------
1) Run the console version:
   python main.py

2) Example CLI session:
   - Terminal shows: "✅ Loaded X names from 'data/names.csv'."
   - Then prompt: Enter name:
   - Type: Geeta
   - Output example:
     ==================== MATCH RESULTS ====================
     Query: Geeta
     Best Match: Geetha  (Score: 0.9874)

     Ranked Matches:
      1. Geetha                        Score: 0.9874
      2. Geeta                         Score: 0.9836
      3. Gita                          Score: 0.9471
      4. Geetanjali                    Score: 0.7352
      5. Gitu                          Score: 0.7013
     ======================================================

How to run (Streamlit UI)
-------------------------
1) Start Streamlit:
   streamlit run app.py

2) After the server starts, open the browser URL it shows (typically http://localhost:8501).

3) UI usage:
   - Enter a name in the input box.
   - The app displays:
     • Best Match with score
     • Top N (default 10) matches with similarity scores.

Sample input/output (for Streamlit)
-----------------------------------
Input (type into text box): Geeta

Expected display:
 - Best Match: Geetha (Score: 0.9874)
 - Top 10 matches:
   1. Geetha — 0.9874
   2. Geeta  — 0.9836
   3. Gita   — 0.9471
   4. Gitu   — 0.7013
   5. Geetanjali — 0.7352
   ... (other names and scores)

Notes & troubleshooting
-----------------------
- If you see ModuleNotFoundError: run
    pip install -r requirements.txt

- If embeddings look wrong after editing names.csv:
  - Delete data/embeddings.npy and rerun (embeddings will be re-created).

- If the SentenceTransformer model download is slow:
  - It is a one-time download. Be patient (first-run only).

- Model & Memory:
  - The model used (all-MiniLM-L6-v2 / paraphrase-MiniLM) is small and works on CPU.
  - For extremely large datasets (100k+ names) consider FAISS for faster search.

File responsibilities (quick reference)
---------------------------------------
- data/names.csv : CSV dataset (one name per row under header "name")
- utils.py       : load_names_from_csv(), get_embeddings(), find_topk_similar(), display_results()
- main.py        : CLI runner that uses functions in utils.py
- app.py         : Streamlit web app that uses functions in utils.py
- requirements.txt: list of Python packages to install

Example minimal contents of utils.py (for reference)
----------------------------------------------------
(Your project already has utils.py; below is what it provides)
- load_names_from_csv(csv_path) -> list of unique names
- get_embeddings(names, model_name, cache_path) -> (model, embeddings)
- find_topk_similar(query, names, model, embeddings, top_k) -> list[(name, score)]
- display_results(query, results) -> prints in console

Security and privacy
---------------------
- Everything runs locally. No external APIs are called at runtime.
- Model downloads happen at install/first-run and are cached on your machine.

Extending the project
---------------------
- Add phonetic matching (Double Metaphone / Soundex) and combine with embedding score.
- Replace NumPy search with FAISS for large-scale datasets.
- Add CSV upload in Streamlit UI to dynamically change dataset from browser.

Contact / Notes
---------------
If you want, I can generate a single zip of the full project (including data/names.csv,
main.py, utils.py, app.py, requirements.txt) ready for upload into PyCharm — tell me and
I will prepare it.

👨‍💻 Author:
Sudhansu Parida
Data Science & AI Enthusiast
🚀Passionate about building intelligent systems with real-world impact.
===============================================
End of README
===============================================
