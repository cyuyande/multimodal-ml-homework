"""Image indexing and text-to-image semantic search with CLIP."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .config import IMAGE_EXTS, display_path
from .embeddings import ClipEmbedder
from .pdf_utils import file_sha1
from .vector_store import VectorStore


class ImageManager:
    """Manage local images using CLIP embeddings and ChromaDB."""

    def __init__(self, store: VectorStore, embedder: ClipEmbedder):
        self.store = store
        self.embedder = embedder

    def index_images(self, dir_path: str) -> Dict:
        root = Path(dir_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Image directory does not exist: {root}")
        exts = tuple(IMAGE_EXTS)
        paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        print(f"[index_images] Scanning {root} -> found {len(paths)} image file(s).")
        if not paths:
            return {"found": 0, "indexed": 0, "total": self.store.images.count()}

        existing = self.store.existing_image_ids()
        to_index = []
        for p in paths:
            iid = file_sha1(p)
            if iid not in existing:
                to_index.append((iid, p))
        print(f"[index_images] {len(paths) - len(to_index)} already indexed (cached), {len(to_index)} new images to encode.")

        n_done = 0
        for start in range(0, len(to_index), 32):
            batch = to_index[start:start + 32]
            img_paths = [str(p.resolve()) for _, p in batch]
            embs = self.embedder.encode_images(img_paths, batch_size=32).tolist()
            ids, metas = [], []
            for (iid, p), _ in zip(batch, embs):
                ids.append(iid)
                metas.append({
                    "filename": p.name,
                    "source": str(p.resolve()),
                })
            self.store.add_images(ids, embs, metas)
            n_done += len(batch)
            print(f"  Encoded {min(n_done, len(to_index))}/{len(to_index)} new images...", flush=True)

        print(f"[index_images] Done. Total images in vector DB: {self.store.images.count()} ({self.store.db_dir}).")
        return {
            "found": len(paths),
            "indexed": len(to_index),
            "total": self.store.images.count(),
        }

    def search_image(
        self,
        query: str,
        top_k: int = 5,
        json_output: bool = False,
        save_grid: Optional[str] = None,
        files_only: bool = False,
    ):
        total = self.store.images.count()
        if total == 0:
            print("Image index is empty. Run: python main.py index_images <dir_path>")
            if json_output:
                print("[]")
            return []

        q_emb = self.embedder.encode_texts([query])[0].tolist()
        hits = self.store.query_images(q_emb, n_results=top_k)
        results = [
            {
                "rank": i + 1,
                "filename": h["metadata"]["filename"],
                "source": h["metadata"]["source"],
                "similarity": round(h["similarity"], 4),
            }
            for i, h in enumerate(hits)
        ]

        if files_only:
            for r in results:
                print(display_path(r["source"]))
        elif json_output:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        else:
            print(f'Image query: "{query}"  (indexed images: {total}, top-{len(results)})')
            for r in results:
                print(f"  [{r['rank']}] similarity={r['similarity']:.4f}  {display_path(r['source'])}")

        if save_grid and results:
            self._save_grid(results, query, save_grid)
            print(f"[search_image] Saved result grid image to: {save_grid}")
        return results

    @staticmethod
    def _save_grid(results: List[Dict], query: str, save_path: str) -> None:
        from PIL import Image, ImageDraw, ImageFont

        font_candidates_bold = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        font_candidates_reg = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
        font_title = font_cap = None
        for fp in font_candidates_bold:
            try:
                font_title = ImageFont.truetype(fp, 24)
                break
            except Exception:
                continue
        for fp in font_candidates_reg:
            try:
                font_cap = ImageFont.truetype(fp, 15)
                break
            except Exception:
                continue
        if font_title is None:
            font_title = ImageFont.load_default()
        if font_cap is None:
            font_cap = ImageFont.load_default()

        cols = min(4, len(results))
        rows = (len(results) + cols - 1) // cols
        cell_w, cell_h = 360, 300
        header_h = 70
        canvas = Image.new("RGB", (cols * cell_w, header_h + rows * cell_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 18), f'Text-to-Image Search: "{query}"', fill=(20, 20, 20), font=font_title)

        for idx, r in enumerate(results):
            col, row = idx % cols, idx // cols
            x0, y0 = col * cell_w, header_h + row * cell_h
            try:
                with Image.open(r["source"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((cell_w - 24, cell_h - 70))
                    canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + 8))
            except Exception as e:
                draw.text((x0 + 10, y0 + 40), f"(cannot open: {e})", fill=(200, 0, 0), font=font_cap)
            draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=(215, 215, 215), width=1)
            cap1 = f"#{r['rank']}  sim={r['similarity']:.4f}"
            cap2 = r["filename"][:34]
            draw.text((x0 + 12, y0 + cell_h - 56), cap1, fill=(20, 110, 60), font=font_cap)
            draw.text((x0 + 12, y0 + cell_h - 32), cap2, fill=(60, 60, 60), font=font_cap)

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(save_path, quality=92)
