"""Embed the passages in data/processed and build the Chroma index."""

import glob
import json
import os
import shutil
import tempfile

import chromadb
from sentence_transformers import SentenceTransformer

from rag import COLLECTION_NAME, DB_DIR, EMBED_MODEL

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(_ROOT, "data", "processed")
BATCH = 1000    # Chroma limits how many records one add() accepts


def load_passages():
    passages = []
    for path in sorted(glob.glob(os.path.join(PROCESSED_DIR, "*.json"))):
        with open(path, encoding="utf-8") as f:
            paper = json.load(f)
        name = os.path.splitext(os.path.basename(path))[0]
        passages += [{"id": f"{name}_{i}", "text": text,
                      "metadata": {"paper_id": paper["id"], "title": paper["title"], "chunk_index": i}}
                     for i, text in enumerate(paper["passages"])]
    return passages


def text_to_embed(passage):
    """The title says what "our method" in a passage refers to."""
    return f"{passage['metadata']['title']}. {passage['text']}"


def check_lengths(model, texts):
    """The model cuts long input without saying so; fail instead."""
    longest = max(len(ids) for ids in model.tokenizer(texts, truncation=False, verbose=False)["input_ids"])
    if longest > model.max_seq_length:
        raise SystemExit(f"A passage has {longest} tokens, but {EMBED_MODEL} reads "
                         f"only {model.max_seq_length}. Lower MAX_TOKENS in chunk_papers.py.")


def write_index(folder, passages, embeddings):
    with chromadb.PersistentClient(path=folder) as client:
        collection = client.create_collection(
            COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}})
        for i in range(0, len(passages), BATCH):
            part = passages[i:i + BATCH]
            collection.add(ids=[p["id"] for p in part], documents=[p["text"] for p in part],
                           metadatas=[p["metadata"] for p in part], embeddings=embeddings[i:i + BATCH])


def replace_index(new, target):
    """Put a finished index in place. If that fails, the old one comes back."""
    old = target + "-old"
    if os.path.exists(target):
        os.rename(target, old)      # refused, harmlessly, while another program uses it
    try:
        # copied, not renamed: Windows keeps files that Chroma just wrote locked
        shutil.copytree(new, target)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        if os.path.exists(old):
            os.rename(old, target)
        raise
    shutil.rmtree(old, ignore_errors=True)


def main():
    passages = load_passages()
    texts = [text_to_embed(p) for p in passages]
    model = SentenceTransformer(EMBED_MODEL)
    check_lengths(model, texts)
    print(f"Embedding {len(texts)} passages (several minutes on a CPU)...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    # a fresh folder each time, so no files of earlier builds are left behind
    building = tempfile.mkdtemp(prefix="research-agent-build-")
    try:
        write_index(building, passages, embeddings)
        replace_index(building, DB_DIR)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    print(f"Done. Stored {len(passages)} passages in {DB_DIR}")


if __name__ == "__main__":
    main()
