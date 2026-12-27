#!/usr/bin/env python3
"""Generate architecture diagram and combined image-search comparison figure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
from PIL import Image, ImageOps

RP = Path(__file__).resolve().parent.parent


def setup_font():
    for fp in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [n for n in ["Noto Sans CJK JP", "DejaVu Sans"] if n in installed] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def make_architecture():
    setup_font()
    fig, ax = plt.subplots(figsize=(11, 6.4), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#E8F1FB", ec="#2B6CB0", title_color="#1A365D"):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                   linewidth=1.6, edgecolor=ec, facecolor=fc)
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=11.5, weight="bold", color=title_color)
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=9.2, color="#333333")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=11, weight="bold", color=title_color)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#4A5568", shrinkA=2, shrinkB=2))

    ax.text(5.5, 6.12, "Local Multimodal AI Agent — 系统整体架构", ha="center", va="center",
            fontsize=15, weight="bold", color="#1A202C")

    # Layer 1
    box(1.2, 5.15, 8.6, 0.68, "统一命令行入口  main.py",
        "index_papers · index_images · add_paper · organize_papers · search_paper · search_image  (+--top-k / --files-only / --json)",
        fc="#EBF8FF", ec="#3182CE")

    # Layer 2
    box(0.7, 3.55, 4.6, 1.05, "PaperManager（文献管理）",
        "混合语义检索(Dense+BM25 RRF，页码+片段) / 零样本主题分类归档", fc="#F0FFF4", ec="#38A169", title_color="#22543D")
    box(5.7, 3.55, 4.6, 1.05, "ImageManager（图像管理）",
        "图像批量编码入库 / 自然语言以文搜图 / Top-K 结果拼图导出", fc="#FFFAF0", ec="#DD6B20", title_color="#7B341E")
    arrow(4.2, 5.15, 3.0, 4.60)
    arrow(6.8, 5.15, 8.0, 4.60)

    # Layer 3: parsers & embedders
    box(0.7, 2.05, 2.2, 0.9, "PyMuPDF 解析", "按页提取 + 重叠分块\n保留页码元数据", fc="#F7FAFC", ec="#718096", title_color="#2D3748")
    box(3.1, 2.05, 2.2, 0.9, "TextEmbedder", "multilingual-MiniLM\nL12-v2 (384d)\n+ BM25(RRF α=0.7)", fc="#F7FAFC", ec="#718096", title_color="#2D3748")
    box(5.7, 2.05, 4.6, 0.9, "ClipEmbedder（CLIP ViT-B/32）", "图文共享向量空间：图像特征与文本查询余弦相似度匹配", fc="#F7FAFC", ec="#718096", title_color="#2D3748")
    arrow(2.0, 3.55, 1.8, 2.95)
    arrow(3.8, 3.55, 4.2, 2.95)
    arrow(8.0, 3.55, 8.0, 2.95)

    # Layer 4
    box(1.2, 0.35, 8.6, 1.0, "ChromaDB 嵌入式向量数据库（Cosine HNSW）",
        "Collection: papers（分块向量 + 页码/标题/路径元数据）   |   Collection: images（CLIP 图像向量）   |   内容哈希去重与路径自动同步",
        fc="#FAF5FF", ec="#805AD5", title_color="#44337A")
    arrow(1.8, 2.05, 2.6, 1.35)
    arrow(4.2, 2.05, 4.4, 1.35)
    arrow(8.0, 2.05, 8.4, 1.35)

    fig.tight_layout(pad=0.3)
    out = RP / "docs" / "figures" / "architecture.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_image_overview(slugs):
    data = json.loads((RP / "docs" / "logs" / "image_search_results.json").read_text(encoding="utf-8"))
    cols = 4
    cell_w, cell_h = 380, 320
    row_label_h = 52
    header_h = 64
    n_rows = len(slugs)
    W = cols * cell_w + 20
    H = header_h + n_rows * (cell_h + row_label_h) + 20
    canvas = Image.new("RGB", (W, H), "white")

    from PIL import ImageDraw, ImageFont
    font_t = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 22)
    font_q = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 20)
    draw = ImageDraw.Draw(canvas)
    draw.text((W // 2, 32), "COCO128 以文搜图 Top-4 检索结果示例", anchor="mm", font=font_t, fill=(25, 25, 25))

    y = header_h
    for slug in slugs:
        info = data[slug]
        q = info["query"]
        res = info["results"]
        draw.rectangle([8, y, W - 8, y + row_label_h - 6], fill=(232, 240, 254))
        draw.text((20, y + 12), f"查询: \"{q}\"", font=font_q, fill=(20, 60, 130))
        y += row_label_h
        for j, r in enumerate(res):
            x0 = 10 + j * cell_w
            with Image.open(r["source"]) as im:
                im = ImageOps.pad(im.convert("RGB"), (cell_w - 24, cell_h - 60), color=(250, 250, 250))
            canvas.paste(im, (x0 + 12, y))
            draw.text((x0 + 16, y + cell_h - 52), f"Top-{r['rank']}  cos={r['similarity']:.4f}", font=font_q, fill=(30, 130, 60))
            draw.text((x0 + 16, y + cell_h - 26), r["filename"][:32], font=font_q, fill=(90, 90, 90))
        y += cell_h + 6
    out = RP / "docs" / "figures" / "image_search_overview.png"
    canvas.save(out, quality=93)
    print("Saved", out)


def make_eval_charts():
    setup_font()
    import numpy as np
    data = json.loads((RP / "docs" / "evaluation_results.json").read_text(encoding="utf-8"))

    # 1. Confusion matrix
    cls = data["classification_24"]
    topics = cls["topics"]
    cm = np.array([[cls["confusion_matrix"][g][p] for p in topics] for g in topics])
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=180)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(topics)))
    ax.set_yticks(range(len(topics)))
    ax.set_xticklabels(topics, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(topics, fontsize=10)
    ax.set_xlabel("预测主题 (Predicted)", fontsize=11)
    ax.set_ylabel("真实主题 (Ground Truth)", fontsize=11)
    ax.set_title(f"零样本主题分类混淆矩阵（24 篇代表论文，准确率 {cls['accuracy']*100:.2f}%）", fontsize=11.5, pad=12)
    for i in range(len(topics)):
        for j in range(len(topics)):
            v = int(cm[i, j])
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() * 0.5 else "#1A202C", fontsize=11, weight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(RP / "docs" / "figures" / "confusion_matrix.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Retrieval ablation bar chart (dense vs hybrid)
    modes = data["retrieval_modes"]
    labels = ["英文 Top-1\n(10条)", "中文 Top-1\n(10条)", "总体 Top-1\n(20条)", "总体 Top-5\n(20条)"]
    d_m, h_m = modes["dense"], modes["hybrid"]
    dense_vals = [
        d_m["en"]["top1_hits"] / d_m["en"]["n"] * 100,
        d_m["zh"]["top1_hits"] / d_m["zh"]["n"] * 100,
        d_m["top1_accuracy"] * 100,
        d_m["top5_hit_rate"] * 100,
    ]
    hyb_vals = [
        h_m["en"]["top1_hits"] / h_m["en"]["n"] * 100,
        h_m["zh"]["top1_hits"] / h_m["zh"]["n"] * 100,
        h_m["top1_accuracy"] * 100,
        h_m["top5_hit_rate"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=180)
    b1 = ax.bar(x - w / 2, dense_vals, w, label="纯向量检索 (Dense)", color="#90CDF4", edgecolor="#2B6CB0")
    b2 = ax.bar(x + w / 2, hyb_vals, w, label="混合检索 (Dense + BM25 RRF)", color="#68D391", edgecolor="#276749")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}%",
                    ha="center", va="bottom", fontsize=10, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 114)
    ax.set_ylabel("命中率 (%)", fontsize=11)
    ax.set_title("文献语义检索消融对比（20 条中英文查询，50 篇 arXiv 论文）", fontsize=12.5, pad=10)
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(RP / "docs" / "figures" / "retrieval_metrics.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved confusion_matrix.png and retrieval_metrics.png")


if __name__ == "__main__":
    make_architecture()
    # Default slugs (can be overridden by CLI args after visual inspection)
    slugs = sys.argv[1:] or ["people_playing_frisbee", "giraffes_field", "pizza_food"]
    if (RP / "docs" / "logs" / "image_search_results.json").exists():
        make_image_overview(slugs)
    if (RP / "docs" / "evaluation_results.json").exists():
        make_eval_charts()
