"""The RAG pipeline: three ways to retrieve passages, and one way to answer.

    Retrieve  ->  BM25Retriever    (keyword match)
                  DenseRetriever   (meaning match, using embeddings)
                  HybridRetriever  (both, merged with Reciprocal Rank Fusion)
    Generate  ->  generate_answer  (an LLM, via OpenRouter, writes an answer citing the passages)

Every other script imports from here, so the evaluation measures exactly
the same code the demo runs.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # reads OPENROUTER_API_KEY (and optionally OPENROUTER_MODEL) from .env

PASSAGES_FILE = Path("data/passages_clean.parquet")
EMBEDDINGS_FILE = Path("index/embeddings.npy")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, runs on CPU


def load_passages():
    """Return passage ids and passage texts, in a fixed order."""
    df = pd.read_parquet(PASSAGES_FILE)
    return df["id"].tolist(), df["passage"].tolist()


# ---------------------------------------------------------------- Retrieve

def tokenize(text):
    """Lowercase and split into words: 'EGFR ligands?' -> ['egfr', 'ligands']."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Keyword search: scores passages by shared words, weighting rare words more."""

    name = "BM25 (keyword)"

    def __init__(self, ids, texts):
        from rank_bm25 import BM25Okapi

        self.ids = ids
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query, k=5):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [self.ids[i] for i in top]


class DenseRetriever:
    """Meaning search: compares the question's embedding with every passage's embedding."""

    name = "Dense (embeddings)"

    def __init__(self, ids, embeddings, model):
        self.ids = ids
        self.embeddings = embeddings  # one row per passage, already normalised
        self.model = model

    def search(self, query, k=5):
        q = self.model.encode(query, normalize_embeddings=True)
        # Vectors are normalised, so a dot product IS the cosine similarity.
        scores = self.embeddings @ q
        top = np.argsort(-scores)[:k]
        return [self.ids[i] for i in top]


class HybridRetriever:
    """Runs both retrievers and merges their rankings with Reciprocal Rank Fusion.

    RRF gives each passage 1 / (60 + rank) from every list it appears in and adds
    them up. A passage ranked well by BOTH retrievers rises to the top.
    """

    name = "Hybrid (BM25 + dense, RRF)"

    def __init__(self, retrievers, depth=50, c=60):
        self.retrievers = retrievers
        self.depth = depth  # how far down each list to look before merging
        self.c = c          # 60 is the standard constant from the RRF paper

    def search(self, query, k=5):
        scores = {}
        for retriever in self.retrievers:
            for rank, pid in enumerate(retriever.search(query, self.depth), start=1):
                scores[pid] = scores.get(pid, 0) + 1 / (self.c + rank)
        return sorted(scores, key=scores.get, reverse=True)[:k]


def load_retrievers():
    """Build all three retrievers. Run build_index.py once before this."""
    from sentence_transformers import SentenceTransformer

    ids, texts = load_passages()
    embeddings = np.load(EMBEDDINGS_FILE)
    assert len(embeddings) == len(ids), "Index is out of date: run build_index.py again"

    bm25 = BM25Retriever(ids, texts)
    dense = DenseRetriever(ids, embeddings, SentenceTransformer(EMBED_MODEL))
    hybrid = HybridRetriever([bm25, dense])
    id_to_text = dict(zip(ids, texts))
    return {"bm25": bm25, "dense": dense, "hybrid": hybrid}, id_to_text


# ---------------------------------------------------------------- Generate

# OpenRouter gives one API for many LLMs. Any model id from openrouter.ai/models
# works here; ids ending in ":free" cost nothing but have rate limits.
LLM_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")

SYSTEM_PROMPT = (
    "You answer biomedical questions for researchers using only the numbered "
    "passages you are given. Cite the passage number in square brackets after "
    "each claim, like [2]. If the passages don't contain the answer, say so "
    "instead of guessing. Keep the answer under 120 words."
)


class LLMUnavailable(Exception):
    """The answer couldn't be generated (no key, bad key, rate limit, network)."""


def generate_answer(question, passages):
    """Ask the LLM to answer from the retrieved passages.

    passages: list of (passage_id, text). Returns the answer as a string.
    """
    import openai

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise LLMUnavailable("No API key. Put OPENROUTER_API_KEY=... in a .env file.")

    numbered = "\n\n".join(
        f"[{n}] (PubMed {pid}) {text}" for n, (pid, text) in enumerate(passages, start=1)
    )
    # OpenRouter speaks the same protocol as OpenAI, so the openai library works
    # once we point it at OpenRouter's address.
    client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=1000,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Passages:\n\n{numbered}\n\nQuestion: {question}"},
            ],
        )
    except (openai.AuthenticationError, openai.PermissionDeniedError):
        raise LLMUnavailable("OpenRouter rejected the API key. Check OPENROUTER_API_KEY in .env.")
    except openai.RateLimitError:
        raise LLMUnavailable("Rate limited (free models allow only a few requests a minute). Try again shortly.")
    except openai.NotFoundError:
        raise LLMUnavailable(f"Model '{LLM_MODEL}' not found. Pick another id from openrouter.ai/models.")
    except openai.APIConnectionError:
        raise LLMUnavailable("Couldn't reach OpenRouter. Check your internet connection.")
    return response.choices[0].message.content
