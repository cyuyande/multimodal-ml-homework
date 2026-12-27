#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local Multimodal AI Agent — Unified CLI Entry Point.

Core commands (evaluation interface):
    python main.py index_papers <dir_path>
    python main.py index_images <dir_path>
    python main.py add_paper <path> --topics "Topic1,Topic2"
    python main.py organize_papers <dir_path> --topics "Topic1,Topic2"
    python main.py search_paper <query>
    python main.py search_image <query>

Extra commands:
    python main.py list_papers [--files-only]
    python main.py stats
    python main.py reset --collection papers|images|all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Keep third-party library logs quiet so CLI output is clean and readable.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
# Prevent OpenMP runtime collisions between ChromaDB (hnswlib) and PyTorch/ONNXRuntime
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = "4"

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CLIP_MODEL,
    DEFAULT_DB_DIR,
    DEFAULT_TEXT_MODEL,
    DEFAULT_TOP_K,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Local Multimodal AI Agent: semantic paper & image management assistant.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    def add_common(p: argparse.ArgumentParser, need_text: bool = True, need_clip: bool = False):
        p.add_argument("--db-dir", default=DEFAULT_DB_DIR,
                       help=f"ChromaDB directory (default: {DEFAULT_DB_DIR})")
        if need_text:
            p.add_argument("--text-model", default=DEFAULT_TEXT_MODEL,
                           help=f"SentenceTransformers model name or local path (default: {DEFAULT_TEXT_MODEL})")
        if need_clip:
            p.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL,
                           help=f"CLIP model name or local path (default: {DEFAULT_CLIP_MODEL})")
        p.add_argument("--device", default=None, choices=["cpu", "cuda"],
                       help="Inference device (default: cuda if available else cpu)")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. index_papers
    p = sub.add_parser("index_papers", help="Index all PDF papers in a directory into the vector DB")
    p.add_argument("dir_path", help="Directory containing PDF files")
    p.add_argument("--no-recursive", action="store_true", help="Only scan top-level PDFs (not subdirectories)")
    add_common(p, need_text=True)

    # 2. index_images
    p = sub.add_parser("index_images", help="Index all images in a directory with CLIP embeddings")
    p.add_argument("dir_path", help="Directory containing image files")
    add_common(p, need_text=False, need_clip=True)

    # 3. add_paper
    p = sub.add_parser("add_paper", help="Classify a single PDF into topic folders and index it")
    p.add_argument("path", help="Path to the PDF file")
    p.add_argument("--topics", required=True, help='Comma-separated candidate topics, e.g. "CV,NLP,RL"')
    p.add_argument("--dest", default=None, help="Destination root directory (default: parent dir of the PDF)")
    p.add_argument("--copy", action="store_true", help="Copy PDF instead of moving it")
    p.add_argument("--dry-run", action="store_true", help="Only show classification result without moving/indexing")
    add_common(p, need_text=True)

    # 4. organize_papers
    p = sub.add_parser("organize_papers", help="Batch classify and organize all PDFs in a messy folder")
    p.add_argument("dir_path", help="Directory of messy PDFs to organize")
    p.add_argument("--topics", required=True, help='Comma-separated candidate topics, e.g. "CV,NLP,RL"')
    p.add_argument("--copy", action="store_true", help="Copy PDFs into topic subfolders instead of moving")
    p.add_argument("--dry-run", action="store_true", help="Preview classification without moving files")
    p.add_argument("--no-recursive", action="store_true", help="Only scan top-level PDFs")
    add_common(p, need_text=True)

    # 5. search_paper
    p = sub.add_parser("search_paper", help="Semantic search over indexed papers")
    p.add_argument("query", help="Natural language query (Chinese or English)")
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Number of papers to return (default: {DEFAULT_TOP_K})")
    p.add_argument("--search-mode", default="hybrid", choices=["hybrid", "dense"],
                   help="Retrieval mode: hybrid = vector + BM25 RRF fusion (default), dense = pure vector")
    p.add_argument("--alpha", type=float, default=0.7,
                   help="Dense RRF weight in hybrid mode, BM25 weight = 1-alpha (default: 0.7)")
    p.add_argument("--files-only", action="store_true", help="Print only the matched PDF file paths, one per line")
    p.add_argument("--json", action="store_true", dest="json_output", help="Output results in JSON format")
    add_common(p, need_text=True)

    # 6. search_image
    p = sub.add_parser("search_image", help="Search local images by natural language description (CLIP)")
    p.add_argument("query", help="Natural language image description, e.g. 'a dog playing frisbee'")
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Number of images to return (default: {DEFAULT_TOP_K})")
    p.add_argument("--files-only", action="store_true", help="Print only matched image paths")
    p.add_argument("--json", action="store_true", dest="json_output", help="Output results in JSON format")
    p.add_argument("--save-grid", default=None, metavar="OUT_IMAGE",
                   help="Save a contact-sheet image of the top-k results to OUT_IMAGE")
    add_common(p, need_text=False, need_clip=True)

    # Extra: list_papers / list_images / stats / reset
    p = sub.add_parser("list_papers", help="List indexed paper files")
    p.add_argument("--files-only", action="store_true", help="Print only PDF file paths")
    p.add_argument("--json", action="store_true", dest="json_output", help="Output JSON list")
    add_common(p, need_text=False)

    p = sub.add_parser("list_images", help="List indexed image files")
    p.add_argument("--files-only", action="store_true")
    add_common(p, need_text=False)

    p = sub.add_parser("stats", help="Show vector database statistics")
    add_common(p, need_text=False)

    p = sub.add_parser("reset", help="Reset (clear) a collection in the vector database")
    p.add_argument("--collection", default="all", choices=["all", "papers", "images"], help="Which collection to clear")
    add_common(p, need_text=False)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from src.vector_store import VectorStore
    store = VectorStore(args.db_dir)
    cmd = args.command

    if cmd == "stats":
        st = store.stats()
        st["db_dir"] = str(store.db_dir)
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0

    if cmd == "reset":
        store.reset(args.collection)
        print(f"Reset collection '{args.collection}' successfully.")
        return 0

    if cmd == "list_papers":
        from src.papers import PaperManager
        pm = PaperManager(store, embedder=None)
        pm.list_papers(files_only=args.files_only, json_output=args.json_output)
        return 0

    if cmd == "list_images":
        if args.files_only:
            res = store.images.get(include=["metadatas"])
            for m in res.get("metadatas") or []:
                print(m["source"])
        else:
            st = store.stats()
            print(f"Indexed images: {st['image_files']}")
        return 0

    # Commands requiring embedding models below
    if cmd in ("index_images", "search_image"):
        from src.embeddings import ClipEmbedder
        from src.images import ImageManager
        embedder = ClipEmbedder(args.clip_model, device=args.device)
        im = ImageManager(store, embedder)
        if cmd == "index_images":
            im.index_images(args.dir_path)
        else:
            im.search_image(
                args.query, top_k=args.top_k, json_output=args.json_output,
                save_grid=args.save_grid, files_only=args.files_only,
            )
        return 0

    # Paper text commands
    from src.embeddings import TextEmbedder
    from src.papers import PaperManager
    embedder = TextEmbedder(args.text_model, device=args.device)
    pm = PaperManager(store, embedder)

    if cmd == "index_papers":
        pm.index_papers(args.dir_path, recursive=not args.no_recursive)
    elif cmd == "search_paper":
        pm.search_paper(
            args.query, top_k=args.top_k,
            files_only=args.files_only, json_output=args.json_output,
            search_mode=args.search_mode, alpha=args.alpha,
        )
    elif cmd == "add_paper":
        pm.add_paper(
            args.path, args.topics, dest=args.dest,
            copy=args.copy, dry_run=args.dry_run,
        )
    elif cmd == "organize_papers":
        pm.organize_papers(
            args.dir_path, args.topics,
            copy=args.copy, dry_run=args.dry_run,
            recursive=not args.no_recursive,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
