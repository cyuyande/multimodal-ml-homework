"""Default configuration and environment variable overrides."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Vector database directory (ChromaDB persistent storage)
DEFAULT_DB_DIR = os.environ.get("AGENT_DB_DIR", str(PROJECT_ROOT / "data" / "chroma_db"))

# Text embedding model: multilingual MiniLM supports BOTH Chinese and English queries
# matching English papers out of the box. Can be switched to "sentence-transformers/all-MiniLM-L6-v2".
DEFAULT_TEXT_MODEL = os.environ.get(
    "AGENT_TEXT_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Image model (CLIP ViT-B/32)
DEFAULT_CLIP_MODEL = os.environ.get("AGENT_CLIP_MODEL", "openai/clip-vit-base-patch32")

# PDF chunking parameters (characters). ~420 chars ~= 70-100 tokens, fits 128-token encoder window.
CHUNK_SIZE = int(os.environ.get("AGENT_CHUNK_SIZE", "420"))
CHUNK_OVERLAP = int(os.environ.get("AGENT_CHUNK_OVERLAP", "80"))
MAX_CHUNKS_PER_PAPER = 300

# Default search result count
DEFAULT_TOP_K = 5

# Supported file extensions
PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Topic alias expansion for zero-shot topic classification.
# Keys are lowercase canonical topic strings; values describe the semantic topic space.
TOPIC_EXPANSIONS = {
    "cv": "computer vision, image recognition, object detection, image segmentation, convolutional neural network, visual features",
    "computer vision": "computer vision, image recognition, object detection, image segmentation, convolutional neural network, vision transformer",
    "视觉": "computer vision, image recognition, object detection, image segmentation",
    "计算机视觉": "computer vision, image recognition, object detection, image segmentation",
    "nlp": "natural language processing, large language model, text understanding, machine translation, question answering, pre-training",
    "natural language processing": "natural language processing, large language model, text understanding, machine translation, question answering",
    "自然语言处理": "natural language processing, language model, text understanding, question answering",
    "rl": "reinforcement learning, policy optimization, actor critic, reward maximization, Markov decision process, agent learning",
    "reinforcement learning": "reinforcement learning, policy optimization, actor critic, reward maximization, Markov decision process",
    "强化学习": "reinforcement learning, policy optimization, reward, agent learning",
    "multimodal": "multimodal learning, vision language model, image text pretraining, cross modal alignment, multimodal understanding",
    "multimodal learning": "multimodal learning, vision language model, image text pretraining, cross modal alignment, multimodal understanding",
    "vision-language": "multimodal learning, vision language model, image text pretraining, vision-language-action",
    "多模态": "multimodal learning, vision language model, image text pretraining",
    "多模态学习": "multimodal learning, vision language model, image text pretraining",
    "generative": "generative model, diffusion model, generative adversarial network, variational autoencoder, flow matching, image synthesis",
    "generative models": "generative model, diffusion model, generative adversarial network, variational autoencoder, flow matching, image synthesis",
    "生成模型": "generative model, diffusion model, generative adversarial network, image synthesis",
    "embodied": "embodied intelligence, robotics, robot manipulation, vision language action model, robotic control, video prediction for robot planning",
    "embodied ai": "embodied intelligence, robotics, robot manipulation, vision language action model, robotic control",
    "embodied intelligence": "embodied intelligence, robotics, robot manipulation, vision language action model, robotic control",
    "robotics": "robotics, robot manipulation, robotic control, vision language action model, embodied intelligence",
    "具身智能": "embodied intelligence, robotics, vision language action model, robot control",
}


def sanitize_folder_name(topic: str) -> str:
    """Convert an arbitrary topic string into a safe folder name."""
    cleaned = "".join(ch for ch in topic.strip() if ch not in '<>:"/\\|?*').strip(" .")
    return cleaned or "Other"



def display_path(path) -> str:
    """Return a concise path relative to CWD for terminal display (if inside CWD)."""
    import os
    try:
        rel = os.path.relpath(str(path), str(Path.cwd()))
        if not rel.startswith(".."):
            return rel
    except ValueError:
        pass
    return str(path)
