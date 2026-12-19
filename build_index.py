"""Step 2 (offline): embed every passage once and save the vectors.

This is the slow part (a few minutes on a laptop CPU), so we do it once
and save the result. Asking a question later only embeds the question.

Run:  python build_index.py
"""
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from rag import EMBED_MODEL, EMBEDDINGS_FILE, load_passages


def main():
    ids, texts = load_passages()
    print(f"Embedding {len(texts):,} passages with {EMBED_MODEL} ...")

    start = time.time()
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,  # length 1, so dot product = cosine similarity
    )

    EMBEDDINGS_FILE.parent.mkdir(exist_ok=True)
    np.save(EMBEDDINGS_FILE, embeddings.astype(np.float32))
    print(f"Saved {embeddings.shape} to {EMBEDDINGS_FILE} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
