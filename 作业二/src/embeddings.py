"""Embedding model wrappers: SentenceTransformers for text, CLIP for vision-language."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


def default_device(preferred: Optional[str] = None) -> str:
    if preferred:
        return preferred
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class TextEmbedder:
    """Wrapper around sentence-transformers models (normalized embeddings).

    Automatically applies E5 'query: ' / 'passage: ' prefixes when an E5 model is used.
    """

    def __init__(self, model_name: str, device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.is_e5 = "e5" in Path(model_name).name.lower()
        self.device = default_device(device)
        local_only = os.environ.get("AGENT_OFFLINE", "0") == "1" or Path(model_name).is_dir()
        self.model = SentenceTransformer(model_name, device=self.device, local_files_only=local_only)
        if self.is_e5:
            self.model.max_seq_length = min(512, self.model.max_seq_length or 512)

    def encode(self, texts: List[str], batch_size: int = 64, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        if self.is_e5:
            prefix = "query: " if is_query else "passage: "
            texts = [prefix + t for t in texts]
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embs, dtype=np.float32)


class ClipEmbedder:
    """Wrapper around OpenAI CLIP models via HuggingFace transformers."""

    def __init__(self, model_name: str, device: Optional[str] = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.model_name = model_name
        self.device = default_device(device)
        self._torch = torch
        local_only = os.environ.get("AGENT_OFFLINE", "0") == "1" or Path(model_name).is_dir()
        self.model = CLIPModel.from_pretrained(model_name, local_files_only=local_only).eval().to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=local_only)

    def encode_images(self, image_paths: List[str], batch_size: int = 32) -> np.ndarray:
        import torch.nn.functional as F
        from PIL import Image

        out: List[np.ndarray] = []
        with self._torch.inference_mode():
            for start in range(0, len(image_paths), batch_size):
                batch = image_paths[start:start + batch_size]
                images = []
                for p in batch:
                    with Image.open(p) as im:
                        images.append(im.convert("RGB"))
                inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                feats = self.model.get_image_features(**inputs)
                feats = F.normalize(feats, dim=-1)
                out.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, 512), dtype=np.float32)

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        import torch.nn.functional as F

        out: List[np.ndarray] = []
        with self._torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                inputs = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
                feats = self.model.get_text_features(**inputs)
                feats = F.normalize(feats, dim=-1)
                out.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(out)
