#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quantitative evaluation for Local Multimodal AI Agent.

Evaluates (without modifying the on-disk paper library):
1. Zero-shot topic classification accuracy on 24 prototypical papers (6 topics x 4).
2. Semantic search Top-1 and Top-5 hit rate on 20 bilingual queries (10 English, 10 Chinese),
   comparing pure dense vector retrieval vs. hybrid (dense + BM25 RRF) retrieval.

Each query is associated with a multi-relevance gold set of arXiv IDs (all papers in
the benchmark genuinely covering that query intent), following standard IR practice.

Prerequisite: run `python main.py index_papers data/papers_raw` first.

Usage:
    python scripts/evaluate.py --out docs/evaluation_results.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_DB_DIR, DEFAULT_TEXT_MODEL  # noqa: E402
from src.embeddings import TextEmbedder  # noqa: E402
from src.papers import PaperManager, classify_paper_vector, compute_paper_vector  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

# 24 prototypical papers with unambiguous ground-truth topic labels (6 topics x 4 papers)
GROUND_TRUTH_24 = {
    "CV": ["1512.03385", "2010.11929", "1506.02640", "1703.06870"],
    "NLP": ["1810.04805", "2005.14165", "1908.10084", "2005.11401"],
    "Multimodal": ["2103.00020", "2201.12086", "2301.12597", "2304.08485"],
    "Generative": ["1312.6114", "1406.2661", "2006.11239", "2112.10752"],
    "RL": ["1312.5602", "1707.06347", "1801.01290", "1803.10122"],
    "Embodied": ["2307.15818", "2406.09246", "2410.24164", "2605.30280"],
}

# 20 evaluation queries (10 English, 10 Chinese): 12 primary + 8 additional holdout queries.
# Each entry: (query, list_of_relevant_arxiv_ids, split)
EVAL_QUERY_SET = [
    ("What is the core architecture of the Transformer?", ["1706.03762"], "primary"),
    ("How does denoising diffusion probabilistic modeling generate data?", ["2006.11239", "2010.02502", "2112.10752"], "primary"),
    ("Vision-Language-Action models for robotic control", ["2307.15818", "2406.09246", "2410.24164", "2605.30280"], "primary"),
    ("Dense passage retrieval for open-domain question answering", ["2004.04906", "2005.11401"], "primary"),
    ("Proximal policy optimization and actor-critic reinforcement learning", ["1707.06347", "1801.01290", "1312.5602"], "primary"),
    ("Contrastive language-image pre-training zero-shot image recognition", ["2103.00020", "2303.15343", "2502.14786"], "primary"),
    ("Transformer 的核心架构是什么？", ["1706.03762"], "primary"),
    ("图像生成中的扩散模型原理是什么", ["2006.11239", "2010.02502", "2112.10752", "2212.09748"], "primary"),
    ("如何用强化学习进行策略优化与控制？", ["1707.06347", "1801.01290", "1312.5602"], "primary"),
    ("视觉语言模型如何将图像和文本对齐？", ["2103.00020", "2201.12086", "2301.12597", "2204.14198", "2303.15343"], "primary"),
    ("大语言模型的指令微调和视觉问答能力", ["2304.08485", "2407.21783", "2505.09388", "2511.21631"], "primary"),
    ("面向机器人操作的视觉语言动作模型", ["2307.15818", "2406.09246", "2410.24164", "2605.30280"], "primary"),
    # 8 additional holdout queries (different sub-topics for broader coverage)
    ("Mask R-CNN object detection and instance segmentation", ["1703.06870", "2005.12872", "2304.02643"], "extra"),
    ("How to pretrain bidirectional encoder representations from masked language modeling?", ["1810.04805"], "extra"),
    ("latent diffusion model for high resolution image synthesis", ["2112.10752", "2212.09748"], "extra"),
    ("large multimodal model with vision encoder and LLM for visual reasoning", ["2304.08485", "2301.12597", "2204.14198"], "extra"),
    ("视觉自监督特征学习方法", ["2304.07193", "2111.06377", "2508.10104"], "extra"),
    ("视觉生成模型中的流匹配与扩散采样加速", ["2210.02747", "2209.03003", "2010.02502"], "extra"),
    # Gold covers RLHF / reward-model RL (Llama 3, GPT-4, Qwen3) and RL for reasoning (DeepSeek-R1)
    ("基于人类反馈或推理强化学习的大模型训练方法", ["2501.12948", "2407.21783", "2505.09388", "2303.08774"], "extra"),
    ("视频预测世界模型与机器人规划", ["2506.09985", "1803.10122", "2603.14482"], "extra"),
]

# Backwards-compatible alias
EVAL_QUERIES = [(q, g) for q, g, _ in EVAL_QUERY_SET]


def get_arxiv_id(filename: str) -> str:
    stem = Path(filename).stem
    if "_" in stem:
        tail = stem.rsplit("_", 1)[-1]
        if "." in tail and tail.split(".")[0].isdigit():
            return tail
    return ""


def main():
    ap = argparse.ArgumentParser(description="Evaluate retrieval and classification performance")
    ap.add_argument("--db-dir", default=DEFAULT_DB_DIR)
    ap.add_argument("--text-model", default=DEFAULT_TEXT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    store = VectorStore(args.db_dir)
    embedder = TextEmbedder(args.text_model, device=args.device)
    pm = PaperManager(store, embedder)

    # 1. Classification on 24 ground-truth papers (using stored embeddings, no re-encoding)
    gt_map = {aid: topic for topic, aids in GROUND_TRUTH_24.items() for aid in aids}
    topics = list(GROUND_TRUTH_24.keys())

    res = store.papers.get(include=["metadatas", "embeddings"])
    embs_by_file = defaultdict(list)
    meta_by_file = {}
    for m, e in zip(res["metadatas"], res["embeddings"]):
        m, e = dict(m), np.asarray(e, dtype=np.float32)
        embs_by_file[m["file_id"]].append((m["chunk_index"], e))
        meta_by_file[m["file_id"]] = m

    correct = 0
    confusion = {t: {t2: 0 for t2 in topics} for t in topics}
    details = []
    for fid, items in sorted(embs_by_file.items(), key=lambda kv: meta_by_file[kv[0]]["filename"]):
        m = meta_by_file[fid]
        aid = get_arxiv_id(m["filename"])
        if aid not in gt_map:
            continue
        items.sort(key=lambda x: x[0])
        pvec = compute_paper_vector(np.stack([e for _, e in items]))
        pred, scores = classify_paper_vector(pvec, topics, embedder)
        gold = gt_map[aid]
        ok = pred == gold
        correct += int(ok)
        confusion[gold][pred] += 1
        details.append({"arxiv_id": aid, "file": m["filename"], "gold": gold, "pred": pred, "ok": ok})
        print(f"[{'OK' if ok else 'XX'}] {aid} gold={gold:<12} pred={pred}")

    total_gt = len(details)
    cls_acc = correct / total_gt if total_gt else 0.0
    print(f"\nTopic classification accuracy: {correct}/{total_gt} = {cls_acc:.2%}")

    # 2. Bilingual semantic search: compare dense-only vs hybrid RRF
    retrieval_modes = {}
    for mode in ("dense", "hybrid"):
        t1_hits = t5_hits = en_t1 = en_t5 = zh_t1 = zh_t5 = en_n = zh_n = 0
        q_rows = []
        print(f"\n--- Retrieval mode: {mode} ---")
        for q, gold_ids, split in EVAL_QUERY_SET:
            with contextlib.redirect_stdout(io.StringIO()):
                hits = pm.search_paper(q, top_k=5, json_output=True, search_mode=mode, alpha=args.alpha)
            hit_ids = [get_arxiv_id(h["filename"]) for h in hits]
            t1 = any(aid in gold_ids for aid in hit_ids[:1])
            t5 = any(aid in gold_ids for aid in hit_ids[:5])
            t1_hits += int(t1)
            t5_hits += int(t5)
            lang = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in q) else "en"
            if lang == "en":
                en_n += 1
                en_t1 += int(t1)
                en_t5 += int(t5)
            else:
                zh_n += 1
                zh_t1 += int(t1)
                zh_t5 += int(t5)
            q_rows.append({
                "query": q, "lang": lang, "split": split, "gold_arxiv_ids": gold_ids,
                "top5_arxiv_ids": hit_ids, "top5_titles": [h["title"] for h in hits],
                "best_pages": [h["best_page"] for h in hits],
                "top1_hit": t1, "top5_hit": t5,
            })
            print(f"[{'OK' if t1 else ('~5' if t5 else 'XX')}] ({lang}) {q}  -> top1={hit_ids[:1]}")

        nq = len(EVAL_QUERY_SET)
        print(f"[{mode}] Top-1: {t1_hits}/{nq} ({t1_hits/nq:.2%}) | Top-5: {t5_hits}/{nq} ({t5_hits/nq:.2%})")
        print(f"       EN Top-1 {en_t1}/{en_n}, Top-5 {en_t5}/{en_n} | ZH Top-1 {zh_t1}/{zh_n}, Top-5 {zh_t5}/{zh_n}")
        retrieval_modes[mode] = {
            "top1_hits": t1_hits, "top5_hits": t5_hits, "total": nq,
            "top1_accuracy": round(t1_hits / nq, 4),
            "top5_hit_rate": round(t5_hits / nq, 4),
            "en": {"n": en_n, "top1_hits": en_t1, "top5_hits": en_t5},
            "zh": {"n": zh_n, "top1_hits": zh_t1, "top5_hits": zh_t5},
            "queries": q_rows,
        }

    # Also keep legacy key pointing to hybrid results for compatibility
    summary = {
        "text_model": args.text_model,
        "hybrid_alpha": args.alpha,
        "num_indexed_papers": store.stats()["paper_files"],
        "num_indexed_chunks": store.stats()["paper_chunks"],
        "classification_24": {
            "correct": correct, "total": total_gt, "accuracy": round(cls_acc, 4),
            "topics": topics, "confusion_matrix": confusion, "details": details,
        },
        "retrieval_modes": retrieval_modes,
        "semantic_search_20_hybrid": retrieval_modes["hybrid"],
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation results to {args.out}")


if __name__ == "__main__":
    main()
