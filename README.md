# Biomedical Research Assistant (RAG)

Ask questions over biomedical abstracts or your own PDFs and get answers with citations.

## Method
- Keyword search (BM25), vector search (MiniLM + ChromaDB) and hybrid (reciprocal rank fusion)
- Uploaded files are split with LangChain (900 characters, 150 overlap)
- Gemini API writes the answer from the top 5 passages

## Run
    pip install -r requirements.txt
    python evaluate.py
    export GEMINI_API_KEY=your_key
    streamlit run app.py

## Results (SciFact, 300 test claims)
| Method | Recall@5 | MRR@5 |
|---|---|---|
| BM25 | to be filled | to be filled |
| Vector | to be filled | to be filled |
| Hybrid | to be filled | to be filled |

## Data
SciFact (Wadden et al., 2020), CC BY-NC, via the BEIR benchmark.
