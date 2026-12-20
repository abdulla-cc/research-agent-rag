"""Building and opening the index, with made-up embeddings and real Chroma files."""

import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import embed_chunks
import rag

PASSAGES = [{"id": str(i), "text": f"text {i}", "metadata": {"paper_id": "p", "title": "T", "chunk_index": i}}
            for i in range(2)]
VECTORS = [[1.0, 0.0], [0.0, 1.0]]


def snapshot(folder):
    return {os.path.relpath(os.path.join(d, f), folder): open(os.path.join(d, f), "rb").read()
            for d, _, files in os.walk(folder) for f in files}


@pytest.fixture
def index(tmp_path, monkeypatch):
    """A new index that has replaced an older one."""
    target = tmp_path / "chroma"
    target.mkdir()
    (target / "leftover").write_text("old build")
    embed_chunks.write_index(str(tmp_path / "new"), PASSAGES, VECTORS)
    embed_chunks.replace_index(str(tmp_path / "new"), str(target))
    monkeypatch.setattr(rag, "DB_DIR", str(target))
    rag.get_collection.cache_clear()
    yield target
    rag.get_collection.cache_clear()


def test_a_rebuild_leaves_nothing_of_the_old_index(index):
    assert not (index / "leftover").exists()
    assert sorted(p.name for p in index.parent.iterdir()) == ["chroma", "new"]


def test_searching_uses_cosine_distance_and_does_not_change_the_index(index):
    before = snapshot(index)
    with patch("rag.get_embedder") as embedder:
        embedder().encode().tolist.return_value = [[2.0, 0.0]]
        hits = rag.search("q", k=2)
    assert [(h["text"], round(h["distance"], 3)) for h in hits] == [("text 0", 0.0), ("text 1", 1.0)]
    assert snapshot(index) == before


def test_a_failed_swap_brings_the_old_index_back(tmp_path):
    target = tmp_path / "chroma"
    target.mkdir()
    (target / "data").write_text("old")
    with patch("embed_chunks.shutil.copytree", side_effect=PermissionError), pytest.raises(PermissionError):
        embed_chunks.replace_index(str(tmp_path / "new"), str(target))
    assert (target / "data").read_text() == "old"
