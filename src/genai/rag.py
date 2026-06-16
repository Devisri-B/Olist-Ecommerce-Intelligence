"""GenAI layer: semantic search + RAG over real Olist review text.

Builds a local vector index of customer reviews using sentence-transformer
embeddings (multilingual MiniLM — handles the Portuguese text, runs on CPU, no
API key required). Two capabilities:

  * ``search`` — natural-language semantic retrieval over reviews
    ("problems with late delivery", "produto de boa qualidade").
  * ``answer`` — a retrieval-augmented answer. If an LLM API key is present
    (ANTHROPIC_API_KEY / OPENAI_API_KEY) it grounds a generated summary on the
    retrieved reviews; otherwise it returns an extractive summary. This keeps the
    project fully runnable offline while showing the RAG pattern.

Usage:
    python -m src.genai.rag --build          # build the index
    python -m src.genai.rag --query "atraso na entrega"
"""
from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger("genai.rag")

INDEX_PATH = config.MODELS_DIR / "review_index.pkl"
MAX_DOCS = 20000  # keep the local index light


def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL)


def build_index(max_docs: int = MAX_DOCS, out_path=INDEX_PATH) -> dict:
    df = pd.read_parquet(config.PROCESSED_DIR / "reviews_clean.parquet")
    df = df[df["comment_len"] > 15].copy()
    if len(df) > max_docs:
        df = df.sample(max_docs, random_state=config.RANDOM_STATE)
    texts = df["review_comment_message"].tolist()

    log.info("Embedding %d reviews with %s ...", len(texts), config.EMBEDDING_MODEL)
    model = _embedder()
    emb = model.encode(texts, batch_size=128, show_progress_bar=False,
                       normalize_embeddings=True)
    store = {
        "embeddings": np.asarray(emb, dtype="float32"),
        "texts": texts,
        "scores": df["review_score"].tolist(),
        "sentiment": df["sentiment"].tolist(),
        "model": config.EMBEDDING_MODEL,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump(store, fh)
    log.info("Saved index (%d docs, dim=%d) -> %s",
             len(texts), store["embeddings"].shape[1], out_path)
    return store


class ReviewRAG:
    def __init__(self, index_path=INDEX_PATH):
        with open(index_path, "rb") as fh:
            self.store = pickle.load(fh)
        self.model = _embedder()
        self.emb = self.store["embeddings"]

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.emb @ q  # cosine (embeddings are normalised)
        idx = np.argsort(-sims)[:k]
        return [{"text": self.store["texts"][i],
                 "review_score": int(self.store["scores"][i]),
                 "sentiment": self.store["sentiment"][i],
                 "similarity": round(float(sims[i]), 3)} for i in idx]

    def answer(self, question: str, k: int = 6) -> dict:
        hits = self.search(question, k=k)
        context = "\n".join(f"- ({h['review_score']}★) {h['text']}" for h in hits)
        prompt = ("You are an e-commerce analyst. Using ONLY the customer reviews "
                  f"below, answer the question concisely.\n\nQuestion: {question}\n\n"
                  f"Reviews:\n{context}\n\nAnswer:")
        answer = _maybe_llm(prompt)
        if answer is None:
            avg = np.mean([h["review_score"] for h in hits])
            answer = (f"[extractive — no LLM key set] {len(hits)} most relevant reviews "
                      f"(avg {avg:.1f}★). Top match: \"{hits[0]['text'][:160]}\"")
        return {"question": question, "answer": answer, "sources": hits}


def _maybe_llm(prompt: str) -> str | None:
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            client = anthropic.Anthropic()
            msg = client.messages.create(
                model="claude-opus-4-8", max_tokens=300,
                messages=[{"role": "user", "content": prompt}])
            return msg.content[0].text
        except Exception as exc:  # pragma: no cover
            log.warning("Anthropic call failed: %s", exc)
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            client = OpenAI()
            r = client.chat.completions.create(
                model="gpt-4o-mini", max_tokens=300,
                messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content
        except Exception as exc:  # pragma: no cover
            log.warning("OpenAI call failed: %s", exc)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--ask", type=str, default=None)
    args = ap.parse_args()

    if args.build or not INDEX_PATH.exists():
        build_index()
    if args.query:
        rag = ReviewRAG()
        for h in rag.search(args.query):
            print(f"  {h['similarity']:.3f} ({h['review_score']}★) {h['text'][:120]}")
    if args.ask:
        rag = ReviewRAG()
        print(rag.answer(args.ask)["answer"])


if __name__ == "__main__":
    main()
