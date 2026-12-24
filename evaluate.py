import json

from rag import Retriever, load_scifact

corpus, queries, qrels = load_scifact()
retriever = Retriever(corpus)
results = {}
for name in ["keyword", "vector", "hybrid"]:
    recall, mrr = 0.0, 0.0
    for qid, text in queries.items():
        top = getattr(retriever, name)(text, 5)
        recall += len(set(top) & qrels[qid]) / len(qrels[qid])
        mrr += next((1 / r for r, d in enumerate(top, 1) if d in qrels[qid]), 0)
    results[name] = {"recall@5": round(recall / len(queries), 4),
                     "mrr@5": round(mrr / len(queries), 4)}
    print(name, results[name])
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
