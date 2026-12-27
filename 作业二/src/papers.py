"""Paper indexing, semantic search, and topic-based classification/organization."""
from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import TOPIC_EXPANSIONS, display_path, sanitize_folder_name
from .embeddings import TextEmbedder
from .pdf_utils import file_sha1, normalize_text, parse_pdf_chunks
from .vector_store import VectorStore


def parse_topics(topics: str) -> List[str]:
    parts = [t.strip() for t in topics.split(",") if t and t.strip()]
    if not parts:
        raise ValueError("--topics must contain at least one non-empty topic, e.g. 'CV,NLP,RL'")
    return parts


def topic_prompt_text(topic: str) -> str:
    """Return a rich semantic description for a topic label."""
    key = topic.strip().lower()
    desc = TOPIC_EXPANSIONS.get(key, topic.strip())
    return f"Research paper about {desc}"


def softmax_with_temp(scores: np.ndarray, temperature: float = 0.05) -> np.ndarray:
    scaled = scores / max(temperature, 1e-6)
    scaled = scaled - np.max(scaled)
    exp = np.exp(scaled)
    return exp / np.sum(exp)


def compute_paper_vector(embs: np.ndarray) -> np.ndarray:
    """Combine title/abstract summary (first chunks) with body centroid into a paper vector."""
    embs = np.asarray(embs, dtype=np.float32)
    summary_vec = embs[:min(10, len(embs))].mean(axis=0)
    body_vec = embs[::max(1, len(embs) // 60)].mean(axis=0)
    paper_vec = 0.6 * summary_vec + 0.4 * body_vec
    return paper_vec / (np.linalg.norm(paper_vec) + 1e-12)


_LATIN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def latin_tokens(text: str) -> List[str]:
    """Extract English/technical keyword tokens for BM25.

    Restricting BM25 to Latin tokens avoids false matches from CJK characters that
    appear inside Chinese-authored technical reports when handling Chinese queries.
    """
    return _LATIN_TOKEN_RE.findall(text.lower())


def classify_paper_vector(paper_vec: np.ndarray, topics: List[str], embedder: TextEmbedder) -> Tuple[str, Dict[str, float]]:
    """Zero-shot topic classification of a normalized paper vector over candidate topics."""
    topic_embs = embedder.encode([topic_prompt_text(t) for t in topics], is_query=True)
    sims = np.array([float(np.dot(paper_vec, te)) for te in topic_embs], dtype=np.float32)
    probs = softmax_with_temp(sims, temperature=0.06)
    scores = {t: float(p) for t, p in zip(topics, probs)}
    best_idx = int(np.argmax(probs))
    return topics[best_idx], scores


def unique_destination(target_dir: Path, filename: str) -> Path:
    """Return a non-colliding path inside target_dir for filename."""
    candidate = target_dir / filename
    if not candidate.exists():
        return candidate
    stem, suffix = Path(filename).stem, Path(filename).suffix
    i = 1
    while True:
        c = target_dir / f"{stem}_{i}{suffix}"
        if not c.exists():
            return c
        i += 1


def build_tree(root: Path, max_depth: int = 2) -> List[str]:
    """Generate a compact text directory tree for display."""
    lines = [f"{display_path(root)}/"]

    def _walk(cur: Path, prefix: str, depth: int):
        if depth > max_depth:
            return
        try:
            children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for idx, ch in enumerate(children):
            last = idx == len(children) - 1
            branch = "└── " if last else "├── "
            ext = "    " if last else "│   "
            if ch.is_dir():
                n_pdf = len(list(ch.glob("*.pdf")))
                lines.append(f"{prefix}{branch}{ch.name}/ ({n_pdf} PDFs)")
                _walk(ch, prefix + ext, depth + 1)
            else:
                lines.append(f"{prefix}{branch}{ch.name}")

    _walk(root, "", 1)
    return lines


class PaperManager:
    """High-level manager for local PDF paper library."""

    def __init__(self, store: VectorStore, embedder: TextEmbedder):
        self.store = store
        self.embedder = embedder
        self._bm25_cache = None  # (num_chunks, bm25_obj, ordered_ids, chunk_lookup_dict)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def _embed_and_upsert(self, pdf_path: Path) -> int:
        pdf_path = pdf_path.resolve()
        fid = file_sha1(pdf_path)
        title, chunks = parse_pdf_chunks(pdf_path)
        texts = [c for _, c in chunks]
        embs = self.embedder.encode(texts).tolist()
        ids, docs, metas = [], [], []
        for idx, ((page, txt), emb) in enumerate(zip(chunks, embs)):
            ids.append(f"{fid}_c{idx}")
            docs.append(txt)
            metas.append({
                "file_id": fid,
                "filename": pdf_path.name,
                "source": str(pdf_path),
                "title": title,
                "page": int(page),
                "chunk_index": int(idx),
            })
        self.store.upsert_paper_chunks(fid, docs, embs, metas, ids)
        return len(ids)

    def index_papers(self, dir_path: str, recursive: bool = True, prune: bool = True) -> Dict:
        root = Path(dir_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Paper directory does not exist: {root}")
        if root.is_file():
            pdfs = [root] if root.suffix.lower() == ".pdf" else []
        else:
            pdfs = sorted(root.rglob("*.pdf") if recursive else root.glob("*.pdf"))
        print(f"[index_papers] Scanning {root} -> found {len(pdfs)} PDF file(s).")
        if not pdfs:
            print("[index_papers] No PDF files found.")
            return {"found": 0, "indexed": 0, "skipped_cached": 0}

        indexed_sources: Dict[str, set] = defaultdict(set)
        for item in self.store.get_indexed_papers():
            indexed_sources[item["file_id"]].add(item["source"])

        n_new, n_cached, n_moved = 0, 0, 0
        for i, pdf in enumerate(pdfs, 1):
            pdf_res = pdf.resolve()
            fid = file_sha1(pdf_res)
            s_path = str(pdf_res)
            if s_path in indexed_sources.get(fid, set()):
                n_cached += 1
                continue
            if fid in indexed_sources and indexed_sources[fid]:
                # Same content already indexed, just moved -> refresh metadata paths
                self.store.update_paper_path(fid, s_path)
                indexed_sources[fid].add(s_path)
                n_moved += 1
                print(f"  [{i}/{len(pdfs)}] Path updated (already embedded): {display_path(pdf)}")
                continue
            n_chunks = self._embed_and_upsert(pdf_res)
            indexed_sources[fid].add(s_path)
            n_new += 1
            if n_new % 10 == 0 or i == len(pdfs):
                print(f"  [{i}/{len(pdfs)}] Indexed {pdf.name} ({n_chunks} chunks)", flush=True)

        stale_removed = self.store.prune_missing_papers() if prune else 0
        st = self.store.stats()
        print(
            f"[index_papers] Done: newly indexed={n_new}, path-updated={n_moved}, "
            f"already-indexed skipped={n_cached}, stale chunks removed={stale_removed}."
        )
        print(
            f"[index_papers] Library totals: {st['paper_files']} paper files, "
            f"{st['paper_chunks']} text chunks in vector DB ({self.store.db_dir})."
        )
        return {
            "found": len(pdfs),
            "indexed": n_new,
            "path_updated": n_moved,
            "skipped_cached": n_cached,
            "stale_removed": stale_removed,
            "total_files": st["paper_files"],
            "total_chunks": st["paper_chunks"],
        }

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _get_bm25(self, total_chunks: int):
        """Build (and cache in-process) a BM25 index over Latin keyword tokens.

        Returns (bm25, ordered_chunk_ids, chunk_id_to_doc_meta).
        """
        if self._bm25_cache is not None and self._bm25_cache[0] == total_chunks:
            return self._bm25_cache[1], self._bm25_cache[2], self._bm25_cache[3]
        from rank_bm25 import BM25Okapi

        data = self.store.get_all_paper_chunks()
        ordered_ids = list(data["ids"])
        corpus = [latin_tokens(d) for d in data["documents"]]
        bm25 = BM25Okapi(corpus)
        lookup = {
            cid: (doc, meta)
            for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
        }
        self._bm25_cache = (total_chunks, bm25, ordered_ids, lookup)
        return bm25, ordered_ids, lookup

    def search_paper(
        self,
        query: str,
        top_k: int = 5,
        files_only: bool = False,
        json_output: bool = False,
        search_mode: str = "hybrid",
        alpha: float = 0.7,
        rrf_k: int = 60,
    ):
        """Search papers using dense vectors or hybrid (dense + keyword BM25) RRF fusion.

        Args:
            search_mode: "hybrid" (default) fuses dense cosine retrieval with Latin-keyword
                         BM25 via Reciprocal Rank Fusion; "dense" uses pure vector similarity.
            alpha: Dense weight in RRF (1 - alpha is BM25 weight); only applies when the
                   query contains Latin keywords, otherwise pure vector ranking is used.
        """
        self.store.prune_missing_papers()
        total_chunks = self.store.papers.count()
        if total_chunks == 0:
            msg = "Paper index is empty. Run: python main.py index_papers <dir_path>"
            if json_output:
                print(json.dumps([], ensure_ascii=False))
            else:
                print(msg)
            return []

        q_emb = self.embedder.encode([query], is_query=True)[0].tolist()
        n_dense = min(max(top_k * 40, 200), 500, total_chunks)
        dense_hits = self.store.query_papers(q_emb, n_results=n_dense)
        cid_sim = {h["id"]: h["similarity"] for h in dense_hits}

        rrf: Dict[str, float] = defaultdict(float)
        for rank, h in enumerate(dense_hits, 1):
            rrf[h["id"]] += alpha / (rrf_k + rank)

        use_bm25 = (search_mode == "hybrid") and bool(latin_tokens(query))
        chunk_info = {h["id"]: (h["document"], h["metadata"]) for h in dense_hits}
        if use_bm25:
            bm25, ordered_ids, lookup = self._get_bm25(total_chunks)
            b_scores = bm25.get_scores(latin_tokens(query))
            b_top_idx = np.argsort(-b_scores)[:200]
            b_rank = 0
            for raw_idx in b_top_idx:
                idx = int(raw_idx)
                if b_scores[idx] <= 0:
                    break
                b_rank += 1
                cid = ordered_ids[idx]
                rrf[cid] += (1.0 - alpha) / (rrf_k + b_rank)
                if cid not in chunk_info:
                    chunk_info[cid] = lookup[cid]

        # Rank papers by their single best chunk in fused RRF space
        ranked_chunks = sorted(
            rrf.items(), key=lambda kv: (kv[1], cid_sim.get(kv[0], 0.0)), reverse=True
        )
        seen_fids = set()
        results: List[Dict] = []
        for cid, r_score in ranked_chunks:
            if cid not in chunk_info:
                continue
            doc, m = chunk_info[cid]
            fid = m["file_id"]
            if fid in seen_fids:
                continue
            seen_fids.add(fid)
            best_sim = cid_sim.get(cid)
            if best_sim is None:
                got = self.store.papers.get(ids=[cid], include=["embeddings"])
                embs = got.get("embeddings")
                if embs is not None and len(embs):
                    best_sim = float(np.dot(q_emb, np.asarray(embs[0], dtype=np.float32)))
                else:
                    best_sim = 0.0
            results.append({
                "file_id": fid,
                "filename": m["filename"],
                "title": m.get("title", m["filename"]),
                "source": m["source"],
                "best_page": m["page"],
                "best_similarity": round(float(best_sim), 4),
                "rrf_score": round(float(r_score), 6),
                "score": round(float(best_sim), 4),
                "snippet": doc,
            })
            if len(results) >= top_k:
                break

        mode_label = "hybrid (dense + BM25 RRF)" if use_bm25 else (
            "hybrid->dense (no Latin keywords)" if search_mode == "hybrid" else "dense vector"
        )

        if files_only:
            paths = [r["source"] for r in results]
            if json_output:
                print(json.dumps(paths, ensure_ascii=False, indent=2))
            else:
                for p in paths:
                    print(display_path(p))
            return paths

        if json_output:
            print(json.dumps(results, ensure_ascii=False, indent=2))
            return results

        st = self.store.stats()
        print(f'Query: "{query}"')
        print(f"Index scope: {st['paper_files']} papers ({st['paper_chunks']} chunks) | Mode: {mode_label} | Top-{len(results)} results:\n")
        for rank, r in enumerate(results, 1):
            snippet = normalize_text(r["snippet"])[:260] + ("..." if len(r["snippet"]) > 260 else "")
            print(f"[{rank}] {r['title']}")
            print(f"    File   : {display_path(r['source'])}")
            print(f"    Match  : page {r['best_page']}  |  cosine sim = {r['best_similarity']:.4f}  |  RRF = {r['rrf_score']:.5f}")
            print(f"    Snippet: {snippet}\n")
        return results

    def list_papers(self, files_only: bool = False, json_output: bool = False) -> List[Dict]:
        papers = self.store.get_indexed_papers()
        if files_only and not json_output:
            for p in papers:
                print(p["source"])
            return papers
        if json_output:
            print(json.dumps(papers, ensure_ascii=False, indent=2))
        else:
            print(f"Indexed papers ({len(papers)}):")
            for i, p in enumerate(papers, 1):
                print(f"{i:3d}. {p['title']}  |  {display_path(p['source'])}")
        return papers

    # ------------------------------------------------------------------
    # Classification & organization
    # ------------------------------------------------------------------
    def _move_or_copy(self, src: Path, target_dir: Path, copy: bool) -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = unique_destination(target_dir, src.name)
        if copy:
            shutil.copy2(str(src), str(dst))
        else:
            shutil.move(str(src), str(dst))
        return dst.resolve()

    def add_paper(
        self,
        pdf_path: str,
        topics_str: str,
        dest: Optional[str] = None,
        copy: bool = False,
        dry_run: bool = False,
    ) -> Dict:
        src = Path(pdf_path).expanduser().resolve()
        if not src.exists() or src.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF file does not exist: {src}")
        topics = parse_topics(topics_str)
        title, chunks = parse_pdf_chunks(src)
        texts = [c for _, c in chunks]
        embs = self.embedder.encode(texts)
        paper_vec = compute_paper_vector(embs)
        best_topic, scores = classify_paper_vector(paper_vec, topics, self.embedder)

        dest_root = Path(dest).expanduser().resolve() if dest else src.parent
        target_dir = dest_root / sanitize_folder_name(best_topic)

        print(f"[add_paper] Analyzing: {src.name}")
        print(f"  Title: {title}")
        print(f"  Candidate topics ({len(topics)}):")
        for t in topics:
            mark = " <-- BEST" if t == best_topic else ""
            print(f"    - {t:<24} confidence={scores[t] * 100:6.2f}%{mark}")

        result = {
            "file": str(src), "title": title, "predicted_topic": best_topic,
            "scores": scores, "dry_run": dry_run,
        }

        if dry_run:
            print(f"  [DRY RUN] Would move to: {display_path(target_dir / src.name)} (not moved)")
            result["target"] = str(target_dir / src.name)
            return result

        # Reuse computed embeddings for indexing after moving/copying
        if src.parent == target_dir.resolve():
            final_path = src
        else:
            final_path = self._move_or_copy(src, target_dir, copy=copy)
        print(f"  {'Copied' if copy else 'Moved'} to: {display_path(final_path)}")

        fid = file_sha1(final_path)
        ids, docs, metas = [], [], []
        for idx, ((page, txt), emb) in enumerate(zip(chunks, embs.tolist())):
            ids.append(f"{fid}_c{idx}")
            docs.append(txt)
            metas.append({
                "file_id": fid,
                "filename": final_path.name,
                "source": str(final_path),
                "title": title,
                "page": int(page),
                "chunk_index": int(idx),
            })
        self.store.upsert_paper_chunks(fid, docs, embs.tolist(), metas, ids)
        result["target"] = str(final_path)
        print(f"  Indexed in vector DB ({len(ids)} chunks).")
        return result

    def organize_papers(
        self,
        dir_path: str,
        topics_str: str,
        copy: bool = False,
        dry_run: bool = False,
        recursive: bool = True,
    ) -> Dict:
        root = Path(dir_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Directory does not exist: {root}")
        topics = parse_topics(topics_str)
        topic_folder_names = {sanitize_folder_name(t).lower() for t in topics}

        # Collect PDFs that are NOT already inside a top-level topic subfolder of root
        all_pdfs = sorted(root.rglob("*.pdf") if recursive else root.glob("*.pdf"))
        to_process, already_organized = [], []
        for p in all_pdfs:
            rel = p.resolve().relative_to(root)
            if len(rel.parts) > 1 and rel.parts[0].lower() in topic_folder_names:
                already_organized.append(p)
            else:
                to_process.append(p)

        print(f"[organize_papers] Root directory : {root}")
        print(f"[organize_papers] Candidate topics: {', '.join(topics)}")
        print(f"[organize_papers] Found {len(all_pdfs)} PDFs total -> {len(to_process)} to classify, "
              f"{len(already_organized)} already inside topic folders (skipped).")

        counts: Dict[str, int] = {t: 0 for t in topics}
        details = []
        for i, pdf in enumerate(to_process, 1):
            title, chunks = parse_pdf_chunks(pdf)
            texts = [c for _, c in chunks]
            embs = self.embedder.encode(texts)
            paper_vec = compute_paper_vector(embs)
            best_topic, scores = classify_paper_vector(paper_vec, topics, self.embedder)
            conf = scores[best_topic]

            target_dir = root / sanitize_folder_name(best_topic)
            action = "Would move" if dry_run else ("Copied" if copy else "Moved")
            final_path = pdf.resolve()
            if not dry_run and pdf.parent != target_dir:
                final_path = self._move_or_copy(pdf.resolve(), target_dir, copy=copy)
                # Update vector index using already computed embeddings
                fid = file_sha1(final_path)
                ids, docs, metas = [], [], []
                for idx, ((page, txt), emb) in enumerate(zip(chunks, embs.tolist())):
                    ids.append(f"{fid}_c{idx}")
                    docs.append(txt)
                    metas.append({
                        "file_id": fid,
                        "filename": final_path.name,
                        "source": str(final_path),
                        "title": title,
                        "page": int(page),
                        "chunk_index": int(idx),
                    })
                self.store.upsert_paper_chunks(fid, docs, embs.tolist(), metas, ids)

            counts[best_topic] += 1
            details.append({
                "filename": pdf.name, "predicted_topic": best_topic,
                "confidence": round(conf, 4), "target": str(final_path),
            })
            rel_target = target_dir.name + "/" + final_path.name
            print(f"  [{i:02d}/{len(to_process)}] {pdf.name[:52]:<52} -> {best_topic:<12} ({conf*100:5.1f}%) [{action}] {rel_target}", flush=True)

        print("\n[organize_papers] Summary:")
        for t in topics:
            print(f"  {t:<20}: {counts[t]} file(s)")
        if dry_run:
            print("[organize_papers] Dry run finished (no files were moved or modified).")
        else:
            print("\nOrganized directory structure:")
            for line in build_tree(root, max_depth=2):
                print("  " + line)
        return {
            "processed": len(to_process),
            "skipped_already_organized": len(already_organized),
            "counts": counts,
            "dry_run": dry_run,
            "details": details,
        }
