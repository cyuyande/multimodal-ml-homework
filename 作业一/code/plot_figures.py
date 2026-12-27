# -*- coding: utf-8 -*-
"""
Step 3: 根据 scores.json 与检测结果绘制实验报告插图。
运行：python plot_figures.py --data Experiment1 --results results
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageOps


def setup_font():
    # 显式注册常见中文字体文件，保证中英文都能正常渲染
    font_files = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for fp in font_files:
        if Path(fp).exists():
            try:
                font_manager.fontManager.addfont(fp)
            except Exception:
                pass
    installed = {f.name for f in font_manager.fontManager.ttflist}
    zh_fonts = [n for n in ["Noto Sans CJK JP", "Noto Sans CJK SC", "Microsoft YaHei",
                            "SimHei", "Droid Sans Fallback"] if n in installed]
    plt.rcParams["font.sans-serif"] = zh_fonts + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def short(text, n=24):
    s = text.split(",")[0].strip()
    return s if len(s) <= n else s[:n - 1] + "…"


def main():
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", default="Experiment1", help="数据集目录")
    parser.add_argument("--results", default=str(here.parent / "results"))
    args = parser.parse_args()

    setup_font()
    res = Path(args.results)
    d = json.loads((res / "scores.json").read_text(encoding="utf-8"))
    labels, rows, scores = d["labels"], d["rows"], d["scores"]
    audit = {}
    import csv
    with (res / "audit_all.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            audit[r["filename"]] = r
    nj = json.loads((res / "noisy_labels.json").read_text(encoding="utf-8"))
    true_map = {x["filename"]: x["true_label"] for x in nj}

    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 图 1：margin 排序曲线 + 得分散点图 ----------
    margins = sorted([max(s) - s[labels.index(r["annotation_cls"])] for r, s in zip(rows, scores)],
                     reverse=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    ax1.plot(range(1, len(margins) + 1), margins, color="#4C78A8", lw=1.8)
    ax1.fill_between(range(1, 51), margins[:50], color="#E45756", alpha=0.25)
    ax1.axvline(50, color="#E45756", ls="--", lw=1.3)
    thr = (margins[49] + margins[50]) / 2
    ax1.axhline(thr, color="#2E7D32", ls=":", lw=1.5)
    ax1.annotate(f"第 50 名: {margins[49]:.4f}\n第 51 名: {margins[50]:.4f}",
                 xy=(50, margins[50]), xytext=(105, 0.145),
                 arrowprops=dict(arrowstyle="->", color="#333"), fontsize=9.5)
    ax1.text(245, thr + 0.005, f"自动阈值 = {thr:.4f}", color="#2E7D32", fontsize=9.5)
    ax1.text(280, 0.2, "噪声区 (50 张)", color="#C62828", fontsize=10, weight="bold")
    ax1.text(245, 0.012, "干净区 (391 张)", color="#1565C0", fontsize=10)
    ax1.set_xlabel("按 CLIP margin 降序排列的样本序号")
    ax1.set_ylabel("CLIP margin（最高得分 − 原标注得分）")
    ax1.set_title("(a) 全部样本 margin 排序与最大间隔阈值")
    ax1.set_xlim(0, 441)
    ax1.grid(alpha=0.25)

    given_s, top1_s, colors = [], [], []
    for r, s in zip(rows, scores):
        gs = s[labels.index(r["annotation_cls"])]
        ms = max(s)
        given_s.append(gs)
        top1_s.append(ms)
        colors.append("#E45756" if r["filename"] in true_map else "#4C78A8")
    ax2.scatter(given_s, top1_s, c=colors, s=18, alpha=0.75, edgecolors="none")
    lims = [0.04, max(top1_s) + 0.015]
    ax2.plot(lims, lims, "k--", lw=1, label="对角线：原标注即最高得分")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#E45756", markersize=7, label="识别出的噪声样本 (50)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C78A8", markersize=7, label="其余样本 (391)")]
    ax2.legend(handles=handles, loc="upper left", fontsize=9)
    ax2.set_xlabel("原标注类别的 CLIP 相似度得分")
    ax2.set_ylabel("最高类别的 CLIP 相似度得分")
    ax2.set_title("(b) 原标注得分与最高得分的关系")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_margin_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 图 2：原标注在 CLIP 预测中的排名分布 ----------
    buckets = [("第 1 名", lambda k: k == 1), ("第 2–5 名", lambda k: 2 <= k <= 5),
               ("第 6–20 名", lambda k: 6 <= k <= 20), ("第 21–50 名", lambda k: 21 <= k <= 50),
               ("第 51–97 名", lambda k: k >= 51)]
    clean_counts, noisy_counts = [0] * len(buckets), [0] * len(buckets)
    for r, s in zip(rows, scores):
        gi = labels.index(r["annotation_cls"])
        rk = 1 + sum(1 for v in s if v > s[gi])
        is_n = r["filename"] in true_map
        for idx, (_, fn) in enumerate(buckets):
            if fn(rk):
                (noisy_counts if is_n else clean_counts)[idx] += 1
    import numpy as np
    x = np.arange(len(buckets))
    fig, ax = plt.subplots(figsize=(8.5, 3.9), dpi=200)
    b1 = ax.bar(x - 0.18, clean_counts, width=0.36, color="#4C78A8", label="干净样本 (n=391)")
    b2 = ax.bar(x + 0.18, noisy_counts, width=0.36, color="#E45756", label="识别出的噪声样本 (n=50)")
    ax.bar_label(b1, padding=2, fontsize=9)
    ax.bar_label(b2, padding=2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in buckets])
    ax.set_ylabel("样本数量")
    ax.set_xlabel("原标注类别在 CLIP 全部 97 类预测中的排名区间")
    ax.set_title("干净样本与噪声样本的原标注 CLIP 排名分布对比")
    ax.set_ylim(0, 435)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_given_rank_dist.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 图 3：代表性噪声样本可视化（含特殊样本） ----------
    picks = [
        "n02105641_12123.JPEG",  # 古牧 被标成 火蝾螈
        "n02951358_11450.JPEG",  # 独木舟 被标成 狨猴
        "n07546848_33567.JPEG",  # 菠萝蜜 被标成 火蝾螈 (or actual)
        "n01753488_6703.JPEG",   # 角蝰 被标成 纽芬兰犬 (组内仅 2 票但正确)
        "n04372370_15845.JPEG",  # 开关 被标成 步行虫 (margin 最小的噪声样本)
        "n07584110_7415.JPEG",   # 清汤 被标成 集装箱船
        "n04596742_11751.JPEG",  # 炒锅 被标成 盲蛛
        "n04201297_5915.JPEG",   # 障子 被标成 两栖车
        "n03930630_19004.JPEG",  # 皮卡 被标成 古牧
        "n03759954_18744.JPEG",  # 麦克风(黑白照) 被标成 史宾格犬 —— CLIP Top-1 误判而众数纠正的案例
    ]
    # 若某文件名不在结果里，用相近候选兜底
    nj_fnames = [x["filename"] for x in nj]
    picks = [p if p in true_map else None for p in picks]
    remaining = [f for f in nj_fnames if f not in picks]
    picks = [p if p is not None else remaining.pop(0) for p in picks]

    fig, axes = plt.subplots(2, 5, figsize=(12.5, 6.2), dpi=200)
    for ax, fn in zip(axes.flat, picks):
        im_path = Path(args.data) / "Experiment1_Image" / fn
        with Image.open(im_path) as im:
            im = ImageOps.pad(im.convert("RGB"), (360, 270), color=(255, 255, 255))
        ax.imshow(im)
        ax.axis("off")
        rec = audit[fn]
        ax.set_title(fn, fontsize=8.5, pad=3)
        ax.text(0.5, -0.10, f"原标注: {short(rec['annotation_cls'])}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#C62828")
        ax.text(0.5, -0.21, f"真实标签: {short(true_map[fn])}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#2E7D32", weight="bold")
        ax.text(0.5, -0.32, f"margin={float(rec['clip_margin']):.3f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="#555555")
    fig.subplots_adjust(wspace=0.10, hspace=0.62, top=0.88, bottom=0.12)
    fig.suptitle("部分噪声标签样本示例（红色为错误原标注，绿色为推断的真实标签）", fontsize=12, y=0.99)
    fig.savefig(fig_dir / "fig3_noisy_examples.png", bbox_inches="tight")
    plt.close(fig)

    print("Figures saved to", fig_dir)


if __name__ == "__main__":
    main()
