"""ChromaDB persistent vector store wrapper.

We always pass explicit `embeddings` / `query_embeddings` computed by our own model
wrappers, so ChromaDB never attempts to download its default ONNX MiniLM model.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault('ANONYMIZED_TELEMETRY', 'False')
import chromadb
from chromadb.config import Settings


class VectorStore:
    """Thin wrapper around ChromaDB for paper chunks and image embeddings."""

    def __init__(self, db_dir: str):
        self.db_dir = Path(db_dir).expanduser().resolve()
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.db_dir),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self.papers = self.client.get_or_create_collection(
            name="papers",
            metadata={"hnsw:space": "cosine", "description": "Paper chunks indexed by file_id"},
        )
        self.images = self.client.get_or_create_collection(
            name="images",
            metadata={"hnsw:space": "cosine", "description": "Image embeddings from CLIP"},
        )

    # ---------- generic helpers ----------
    @staticmethod
    def _existing_ids(collection, ids: List[str]) -> set:
        if not ids or collection.count() == 0:
            return set()
        found = set()
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            res = collection.get(ids=batch, include=[])
            found.update(res.get("ids") or [])
        return found

    def existing_paper_file_ids(self) -> set:
        if self.papers.count() == 0:
            return set()
        res = self.papers.get(include=["metadatas"])
        return {m["file_id"] for m in (res.get("metadatas") or []) if m and "file_id" in m}

    def existing_image_ids(self) -> set:
        return set(self.images.get(include=[]).get("ids") or []) if self.images.count() else set()

    # ---------- paper operations ----------
    def upsert_paper_chunks(
        self,
        file_id: str,
        documents: List[str],
        embeddings: List[list],
        metadatas: List[Dict],
        ids: List[str],
    ) -> None:
        # Remove previous chunks for this file_id (in case chunk count or path changed)
        self.papers.delete(where={"file_id": file_id})
        if not ids:
            return
        for s in range(0, len(ids), 512):
            e = min(s + 512, len(ids))
            try:
                self.papers.upsert(
                    ids=ids[s:e],
                    embeddings=embeddings[s:e],
                    documents=documents[s:e],
                    metadatas=metadatas[s:e],
                )
            except Exception as exc:
                if "dimension" in str(exc).lower():
                    raise RuntimeError(
                        "Embedding dimension mismatch with existing paper collection. "
                        "Please run `python main.py reset --collection papers` before re-indexing "
                        "with a different --text-model (or specify a different --db-dir)."
                    ) from exc
                raise

    def update_paper_path(self, file_id: str, new_source: str) -> None:
        if self.papers.count() == 0:
            return
        res = self.papers.get(where={"file_id": file_id}, include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        for i in range(0, len(ids), 512):
            upd = []
            for m in metas[i:i + 512]:
                m2 = dict(m)
                m2["source"] = new_source
                m2["filename"] = Path(new_source).name
                upd.append(m2)
            if upd:
                self.papers.update(ids=ids[i:i + 512], metadatas=upd)

    def delete_paper_file(self, file_id: str) -> None:
        self.papers.delete(where={"file_id": file_id})

    def query_papers(self, query_embedding: List[float], n_results: int) -> List[Dict]:
        total = self.papers.count()
        if total == 0:
            return []
        n = min(max(1, n_results), total)
        try:
            res = self.papers.query(
                query_embeddings=[query_embedding],
                n_results=n,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            msg = str(exc).lower()
            if "dimension" in msg or "invalid" in msg:
                raise RuntimeError(
                    f"Embedding dimension mismatch: index contains vectors different from "
                    f"{len(query_embedding)}-dim vectors from current model) differ. "
                    "Run `python main.py reset --collection papers` and re-index with the same model "
                    "(or use a separate --db-dir / matching --text-model)."
                ) from exc
            raise
        out: List[Dict] = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append({
                "id": res["ids"][0][len(out)],
                "document": doc,
                "metadata": meta,
                "similarity": float(1.0 - dist),
            })
        return out

    def get_all_paper_chunks(self) -> Dict[str, List]:
        """Return all indexed paper chunk ids, documents and metadatas (for BM25)."""
        if self.papers.count() == 0:
            return {"ids": [], "documents": [], "metadatas": []}
        res = self.papers.get(include=["documents", "metadatas"])
        return {
            "ids": res.get("ids") or [],
            "documents": res.get("documents") or [],
            "metadatas": res.get("metadatas") or [],
        }

    def get_indexed_papers(self) -> List[Dict]:
        """Return deduplicated list of indexed paper files (file_id, filename, title, source)."""
        if self.papers.count() == 0:
            return []
        res = self.papers.get(include=["metadatas"])
        seen: Dict[str, Dict] = {}
        for m in res.get("metadatas") or []:
            if not m:
                continue
            fid = m.get("file_id", "")
            if fid and fid not in seen:
                seen[fid] = {
                    "file_id": fid,
                    "filename": m.get("filename", ""),
                    "title": m.get("title", ""),
                    "source": m.get("source", ""),
                }
        return sorted(seen.values(), key=lambda x: x["filename"].lower())

    # ---------- image operations ----------
    def add_images(self, ids: List[str], embeddings: List[list], metadatas: List[Dict]) -> None:
        if not ids:
            return
        existing = self._existing_ids(self.images, ids)
        if existing:
            self.images.delete(ids=sorted(existing))
        for s in range(0, len(ids), 512):
            e = min(s + 512, len(ids))
            self.images.upsert(
                ids=ids[s:e],
                embeddings=embeddings[s:e],
                metadatas=metadatas[s:e],
                documents=[m["filename"] for m in metadatas[s:e]],
            )

    def query_images(self, query_embedding: List[float], n_results: int) -> List[Dict]:
        total = self.images.count()
        if total == 0:
            return []
        n = min(max(1, n_results), total)
        res = self.images.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["metadatas", "distances"],
        )
        out: List[Dict] = []
        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            out.append({"metadata": meta, "similarity": float(1.0 - dist)})
        return out

    def prune_missing_papers(self) -> int:
        """Remove paper chunks whose source PDF no longer exists on disk."""
        if self.papers.count() == 0:
            return 0
        res = self.papers.get(include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        stale = [cid for cid, m in zip(ids, metas) if m and not Path(m.get("source", "")).exists()]
        if stale:
            for s in range(0, len(stale), 512):
                self.papers.delete(ids=stale[s:s + 512])
        return len(stale)

    def stats(self) -> Dict[str, int]:
        return {
            "paper_files": len(self.get_indexed_papers()),
            "paper_chunks": self.papers.count(),
            "image_files": self.images.count(),
        }

    def reset(self, target: str = "all") -> None:
        if target in ("all", "papers"):
            self.client.delete_collection("papers")
            self.papers = self.client.get_or_create_collection(
                name="papers", metadata={"hnsw:space": "cosine"}
            )
        if target in ("all", "images"):
            self.client.delete_collection("images")
            self.images = self.client.get_or_create_collection(
                name="images", metadata={"hnsw:space": "cosine"}
            )
