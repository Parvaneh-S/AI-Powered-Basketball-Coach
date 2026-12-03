"""Compare how well keyword, embedding and hybrid search find the right coaching-catalog topic.

Questions and their expected topics are in retrieval_questions.json. A question counts as found
when an expected topic is in the top K results. Embeddings come from the Gemini API (GEMINI_API_KEY)
and are cached in retrieval_embeddings.json, so a rerun makes no API calls unless the catalog,
questions or model change.

    python -m evaluation.retrieval_eval            # prints a summary, writes retrieval-results.json
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

from backend.app.agent.knowledge import KNOWLEDGE, SEARCH_PHRASES, normalized_query, search_knowledge

HERE = Path(__file__).parent
QUESTIONS = HERE / "retrieval_questions.json"
CACHE = HERE / "retrieval_embeddings.json"
RESULTS = HERE / "retrieval-results.json"
MODEL = "gemini-embedding-001"
DIMENSIONS = 768
BATCH = 100
METHODS = ("keyword", "embedding", "hybrid", "anchored")
RRF_K = 60  # reciprocal-rank-fusion constant; the usual default


def document(key):
    """The text embedded for one catalog entry: what it is about and when it applies."""
    item = KNOWLEDGE[key]
    phrases = "; ".join(item.get("phrases") or ())
    return "\n".join(filter(None, (item["topic"], phrases, item["principle"], item.get("use_when"))))


def digest(text, task):
    return hashlib.sha256(f"{MODEL}|{DIMENSIONS}|{task}|{text}".encode()).hexdigest()[:24]


def embed(texts, task, cache, client):
    """Unit vectors for texts, from the cache or the API (in batches)."""
    missing = [text for text in dict.fromkeys(texts) if digest(text, task) not in cache]
    for start in range(0, len(missing), BATCH):
        chunk = missing[start:start + BATCH]
        response = client.post(f"models/{MODEL}:batchEmbedContents", json={"requests": [
            {"model": f"models/{MODEL}", "content": {"parts": [{"text": text}]}, "taskType": task,
             "outputDimensionality": DIMENSIONS} for text in chunk]})
        response.raise_for_status()
        for text, item in zip(chunk, response.json()["embeddings"]):
            values = item["values"]
            norm = math.sqrt(sum(value * value for value in values)) or 1
            cache[digest(text, task)] = [round(value / norm, 6) for value in values]
    return [cache[digest(text, task)] for text in texts]


def ranked_by_embedding(query_vector, keys, vectors):
    scores = {key: sum(a * b for a, b in zip(query_vector, vector)) for key, vector in zip(keys, vectors)}
    return sorted(keys, key=lambda key: -scores[key])


def fused(*rankings):
    """Reciprocal rank fusion: a topic near the top of either ranking comes first."""
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0) + 1 / (RRF_K + rank + 1)
    return sorted(scores, key=lambda key: -scores[key])


def phrase_matches(query):
    """Catalog topics whose own multi-word phrase appears in the question, longest phrase first."""
    text = f" {normalized_query(query)} "
    hits = {key: max((weight for alias, weight in SEARCH_PHRASES[key] if alias in text), default=0)
            for key in KNOWLEDGE}
    return [key for key in sorted(hits, key=lambda key: -hits[key]) if hits[key] >= 2]


def anchored(query, keyword, embedding):
    """Embedding order, except that topics whose exact catalog phrase is in the question lead."""
    exact = [key for key in phrase_matches(query) if key in keyword]
    return list(dict.fromkeys(exact + embedding))


def metrics(rows, method, k):
    ranks = []
    for row in rows:
        ranking = row[method]
        rank = next((index + 1 for index, key in enumerate(ranking) if key in row["expected"]), None)
        ranks.append(rank)
    count = len(ranks)
    return {
        "hit_at_1": round(sum(rank == 1 for rank in ranks) / count, 3),
        f"hit_at_{k}": round(sum(rank is not None and rank <= k for rank in ranks) / count, 3),
        "mrr": round(sum(1 / rank for rank in ranks if rank) / count, 3),
        "no_result": round(sum(not row[method] for row in rows) / count, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=3, help="a question is found when an expected topic is in the top k")
    args = parser.parse_args()
    load_dotenv()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    unknown = {key for row in questions for key in row["expected"]} - KNOWLEDGE.keys()
    if unknown:
        raise SystemExit(f"Expected topics not in the catalog: {sorted(unknown)}")

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.is_file() else {}
    keys = list(KNOWLEDGE)
    with httpx.Client(base_url="https://generativelanguage.googleapis.com/v1beta/", timeout=60,
                      headers={"x-goog-api-key": os.getenv("GEMINI_API_KEY", "")}) as client:
        vectors = embed([document(key) for key in keys], "RETRIEVAL_DOCUMENT", cache, client)
        query_vectors = embed([row["q"] for row in questions], "RETRIEVAL_QUERY", cache, client)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")

    rows = []
    for row, query_vector in zip(questions, query_vectors):
        keyword = search_knowledge(row["q"], limit=len(keys), default_to_routine=False)
        embedding = ranked_by_embedding(query_vector, keys, vectors)
        rows.append({"q": row["q"], "expected": row["expected"], "keyword": keyword,
                     "embedding": embedding, "hybrid": fused(keyword, embedding),
                     "anchored": anchored(row["q"], keyword, embedding)})

    summary = {method: metrics(rows, method, args.k) for method in METHODS}
    report = {"model": MODEL, "dimensions": DIMENSIONS, "questions": len(rows), "k": args.k, "summary": summary,
              "per_question": [{"q": row["q"], "expected": row["expected"],
                                **{method: row[method][:args.k] for method in METHODS}}
                               for row in rows]}
    RESULTS.write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"{len(rows)} questions, found = expected topic in top {args.k}\n")
    print(f"{'method':<10} {'hit@1':>6} {'hit@' + str(args.k):>6} {'MRR':>6} {'no result':>10}")
    for method, values in summary.items():
        print(f"{method:<10} {values['hit_at_1']:>6.0%} {values[f'hit_at_{args.k}']:>6.0%} "
              f"{values['mrr']:>6.2f} {values['no_result']:>10.0%}")
    print("\nMissed by each method (top {}):".format(args.k))
    for method in METHODS:
        missed = [row["q"] for row in rows if not set(row[method][:args.k]) & set(row["expected"])]
        print(f"\n{method} ({len(missed)}):")
        for question in missed:
            print(f"  - {question}")


if __name__ == "__main__":
    main()
