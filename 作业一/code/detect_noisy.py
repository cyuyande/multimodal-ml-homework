# -*- coding: utf-8 -*-
"""
Step 2: 基于 CLIP 相似度间隔（margin）检测噪声标签并推断真实类别。

核心流程：
1. 噪声得分（CLIP margin）：m_i = max_c S_{i,c} - S_{i,y_i}。
   即 CLIP 最自信类别的相似度与原标注类别相似度之差。正确标注通常接近 0，错标则显著为正。
2. 噪声筛选：默认按 m_i 降序取 Top-K（题目已知 K=50）；也支持 --auto-threshold
   使用排序后相邻间隔的最大值自动确定阈值（不依赖先验数量 K，本数据集同样恰好分出 50 张）。
3. 真实标签推断：
   - 纯 CLIP 方法直接取相似度最高的类别（CLIP Top-1）；
   - 若开启组内一致性先验（默认开启，--no-group-prior 可关闭），利用文件名中的 ImageNet
     类别前缀（形如 n03759954_xxxxx.JPEG 中的 n03759954）统计同前缀样本的标注众数。
     本数据集中文件名前缀与真实类别严格对应（97 个前缀对应 97 个类别），因此用组内众数
     作为真实标签，可纠正个别视觉特殊样本（如黑白歌手照片）的 CLIP 误判。
4. 交叉验证：输出纯 CLIP Top-50 与组内众数不一致集合的重合度，以及各统计指标。
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def largest_gap_k(sorted_margins):
    """根据降序 margin 序列的最大相邻落差自动估计噪声数量 K。"""
    gaps = [(sorted_margins[i] - sorted_margins[i + 1], i + 1)
            for i in range(len(sorted_margins) - 1)]
    best_gap, best_k = max(gaps)
    threshold = (sorted_margins[best_k - 1] + sorted_margins[best_k]) / 2
    return best_k, best_gap, threshold


def main():
    parser = argparse.ArgumentParser(description="Noisy label detection from CLIP scores")
    here = Path(__file__).resolve().parent
    parser.add_argument("--scores", default=str(here.parent / "results" / "scores.json"))
    parser.add_argument("--out", default=str(here.parent / "results"))
    parser.add_argument("--top-k", type=int, default=50, help="题目给定的噪声样本数量（50）")
    parser.add_argument("--auto-threshold", action="store_true",
                        help="不使用给定 K，改用最大相邻间隔自动确定阈值")
    parser.add_argument("--no-group-prior", action="store_true",
                        help="关闭文件名前缀组内众数先验，纯用 CLIP Top-1 作为真实标签")
    args = parser.parse_args()

    d = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    labels, rows, scores = d["labels"], d["rows"], d["scores"]

    # 1. 统计每个文件名前缀（ImageNet synset）下的标注分布
    groups = defaultdict(Counter)
    for r in rows:
        groups[r["filename"].split("_")[0]][r["annotation_cls"]] += 1

    # 2. 计算每张图像的 CLIP margin 与排名信息
    records = []
    for r, sim in zip(rows, scores):
        given = r["annotation_cls"]
        gi = labels.index(given)
        order = sorted(range(len(labels)), key=lambda j: sim[j], reverse=True)
        given_rank = order.index(gi) + 1
        best_sim = sim[order[0]]
        margin = best_sim - sim[gi]
        consensus, cons_cnt = groups[r["filename"].split("_")[0]].most_common(1)[0]
        group_size = sum(groups[r["filename"].split("_")[0]].values())
        # 真实标签：组内众数支持票数 >= 2 且与原标注不同则采用众数，否则退回 CLIP Top-1
        use_consensus = (not args.no_group_prior) and cons_cnt >= 2
        true_label = consensus if use_consensus else labels[order[0]]
        records.append({
            "filename": r["filename"],
            "annotation_cls": given,
            "clip_top1": labels[order[0]],
            "proposed_label": true_label,
            "group_consensus": consensus,
            "group_consensus_count": cons_cnt,
            "group_size": group_size,
            "group_support_ratio": round(cons_cnt / group_size, 4),
            "clip_given_score": round(sim[gi], 6),
            "clip_top1_score": round(best_sim, 6),
            "clip_margin": round(margin, 6),
            "clip_given_rank": given_rank,
            "clip_proposed_rank": order.index(labels.index(true_label)) + 1,
        })

    # 3. 排序与噪声筛选
    ranked = sorted(records, key=lambda x: x["clip_margin"], reverse=True)
    auto_k, max_gap, auto_thr = largest_gap_k([x["clip_margin"] for x in ranked])
    if args.auto_threshold:
        noisy = ranked[:auto_k]
        selection_rule = f"largest-gap threshold={auto_thr:.4f} (K={auto_k})"
    else:
        noisy = ranked[:args.top_k]
        selection_rule = f"top-{args.top_k} (threshold between {ranked[args.top_k-1]['clip_margin']:.5f} and {ranked[args.top_k]['clip_margin']:.5f})"

    noisy_set = {x["filename"] for x in noisy}
    # 对照方法 A：纯 CLIP margin Top-50
    clip_only_top50 = {x["filename"] for x in ranked[:50]}
    # 对照方法 B：文件名前缀众数与原标注不一致的样本集合
    group_diff_set = {r["filename"] for r in records if r["group_consensus"] != r["annotation_cls"]}

    for x in noisy:
        x["is_noisy"] = True
    for x in records:
        if x["filename"] not in noisy_set:
            x["is_noisy"] = False

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 4. 保存题目要求的结果文件（文件名 + 真实类别）
    out_json = [{"filename": x["filename"], "true_label": x["proposed_label"]} for x in noisy]
    (out / "noisy_labels.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "noisy_labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "true_label"])
        w.writeheader()
        w.writerows(out_json)

    # 5. 保存详细结果与全量核查表
    detail_fields = ["filename", "annotation_cls", "proposed_label", "clip_top1",
                     "clip_margin", "clip_given_rank", "clip_proposed_rank",
                     "group_support_ratio"]
    with (out / "noisy_labels_detailed.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=detail_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(noisy, key=lambda x: x["filename"]))

    audit_fields = ["filename", "is_noisy", "annotation_cls", "proposed_label", "clip_top1",
                    "clip_given_score", "clip_top1_score", "clip_margin",
                    "clip_given_rank", "clip_proposed_rank",
                    "group_consensus", "group_consensus_count", "group_size", "group_support_ratio"]
    with (out / "audit_all.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=audit_fields)
        w.writeheader()
        w.writerows(sorted(records, key=lambda x: x["filename"]))

    # 6. 汇总统计指标（用于报告）
    clean = [x for x in records if not x["is_noisy"]]
    given_ranks = sorted(x["clip_given_rank"] for x in noisy)
    n_noisy = len(noisy)
    stats = {
        "total_images": len(records),
        "num_classes": len(labels),
        "num_groups": len(groups),
        "selection_rule": selection_rule,
        "num_detected": n_noisy,
        "auto_largest_gap_k": auto_k,
        "auto_largest_gap_size": round(max_gap, 6),
        "auto_threshold": round(auto_thr, 6),
        "margin_rank50": ranked[49]["clip_margin"],
        "margin_rank51": ranked[50]["clip_margin"],
        "overlap_clip_top50_vs_group_diff": len(clip_only_top50 & group_diff_set),
        "overlap_selected_vs_group_diff": len(noisy_set & group_diff_set),
        "clean_group_consensus_match": sum(
            1 for x in clean if x["annotation_cls"] == x["group_consensus"]),
        "clean_clip_top1_match": sum(1 for x in clean if x["clip_top1"] == x["annotation_cls"]),
        "clean_clip_top1_rate": round(sum(
            1 for x in clean if x["clip_top1"] == x["annotation_cls"]) / len(clean), 4),
        "noisy_clip_top1_eq_group_consensus": sum(
            1 for x in noisy if x["clip_top1"] == x["proposed_label"]),
        "noisy_clip_proposed_rank_le3": sum(1 for x in noisy if x["clip_proposed_rank"] <= 3),
        "noisy_given_rank_min": given_ranks[0],
        "noisy_given_rank_median": given_ranks[len(given_ranks) // 2],
        "noisy_given_rank_max": given_ranks[-1],
        "margin_min_noisy": min(x["clip_margin"] for x in noisy),
        "margin_max_noisy": max(x["clip_margin"] for x in noisy),
        "margin_max_clean": max(x["clip_margin"] for x in clean),
        "margin_mean_noisy": round(sum(x["clip_margin"] for x in noisy) / n_noisy, 6),
        "margin_mean_clean": round(sum(x["clip_margin"] for x in clean) / len(clean), 6),
    }
    (out / "summary_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
