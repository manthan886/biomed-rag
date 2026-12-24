import csv, io, json, os, re, urllib.request, uuid, zipfile
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
_model = None


def model():
    global _model
    if _model is None:
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _model


def load_scifact():
    """Return (corpus, test queries, relevant doc ids per query)."""
    root = Path("data/scifact")
    if not root.exists():
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall("data")

    def lines(name):
        with open(root / name, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    corpus = {d["_id"]: f'{d["title"]}. {d["text"]}' for d in lines("corpus.jsonl")}
    queries = {q["_id"]: q["text"] for q in lines("queries.jsonl")}
    qrels = {}
    with open(root / "qrels" / "test.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return corpus, {q: queries[q] for q in qrels}, qrels


def chunk(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    return splitter.split_text(text)


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, docs):
        """docs: {id: text}"""
        self.docs = docs
        self.ids = list(docs)
        texts = [docs[i] for i in self.ids]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.col = chromadb.EphemeralClient().create_collection(
            f"c{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
        vectors = model().encode(texts, batch_size=64, normalize_embeddings=True)
        for s in range(0, len(self.ids), 1000):
            self.col.add(ids=self.ids[s:s + 1000],
                         embeddings=vectors[s:s + 1000].tolist())

    def keyword(self, query, k=5):
        scores = self.bm25.get_scores(tokenize(query))
        return [self.ids[i] for i in scores.argsort()[::-1][:k]]

    def vector(self, query, k=5):
        q = model().encode([query], normalize_embeddings=True).tolist()
        return self.col.query(query_embeddings=q,
                              n_results=min(k, len(self.ids)))["ids"][0]

    def hybrid(self, query, k=5):
        # Reciprocal rank fusion of the two rankings
        scores = {}
        for ranking in (self.keyword(query, 50), self.vector(query, 50)):
            for rank, doc_id in enumerate(ranking):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (60 + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)[:k]


def answer(question, passages):
    from google import genai
    sources = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    prompt = ("Answer the question using only the sources below. Cite sources "
              "like [1]. If they do not contain the answer, say so.\n\n"
              f"Sources:\n{sources}\n\nQuestion: {question}")
    name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        client = genai.Client()
    return client.models.generate_content(model=name, contents=prompt).text
