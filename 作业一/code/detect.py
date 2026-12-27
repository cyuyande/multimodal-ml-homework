# -*- coding: utf-8 -*-
"""
Step 1: 使用预训练多模态模型 CLIP (ViT-L/14) 计算零样本图像-文本余弦相似度矩阵。

方法要点：
1. 对 97 个候选类别，按英文逗号拆分同义别名（ImageNet 类别名常含多个别名），
   每个别名分别套用 3 个提示模板，编码后取平均并做 L2 归一化，得到类别文本原型。
2. 对每张图像编码得到图像特征，与全部类别文本原型计算余弦相似度；
   一个类别下多个别名的得分取最大值（max-over-aliases）。
3. 将全部 441 x 97 的相似度矩阵及元数据保存为 scores.json，供后续检测与复现使用。
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# 多提示模板集成，降低单一提示措辞带来的偏差
TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a close-up photo of a {}.",
]


def main():
    parser = argparse.ArgumentParser(description="CLIP zero-shot similarity computation")
    parser.add_argument("--data", default="Experiment1",
                        help="数据集根目录（包含 experiment_1_infos.json 和 Experiment1_Image/）")
    parser.add_argument("--model", default="openai/clip-vit-large-patch14",
                        help="HuggingFace CLIP 模型名或本地模型目录")
    parser.add_argument("--output", default="results/scores.json", help="相似度输出路径")
    parser.add_argument("--local-files-only", action="store_true", help="仅使用本地缓存模型")
    args = parser.parse_args()

    root = Path(args.data)
    rows = json.loads((root / "experiment_1_infos.json").read_text(encoding="utf-8"))
    # 兼容元数据字段命名（实验数据实际字段为 filename / annotation_cls）
    for r in rows:
        r["filename"] = r.get("filename", r.get("image_name"))
        r["annotation_cls"] = r.get("annotation_cls", r.get("label"))

    labels = sorted({r["annotation_cls"] for r in rows})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}, images: {len(rows)}, classes: {len(labels)}")

    model = CLIPModel.from_pretrained(args.model, local_files_only=args.local_files_only).eval().to(device)
    processor = CLIPProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)

    # 构建 (类别 id, 别名) 列表与对应的提示文本
    aliases = [(i, a.strip()) for i, label in enumerate(labels)
               for a in label.split(",") if a.strip()]
    texts = [t.format(a) for _, a in aliases for t in TEMPLATES]

    # 预先记录每个类别对应的别名索引，便于取 max
    label_to_cols = []
    col = 0
    for i in range(len(labels)):
        n_alias = sum(1 for idx, _ in aliases if idx == i)
        label_to_cols.append(list(range(col, col + n_alias)))
        col += n_alias

    with torch.inference_mode():
        # 1) 文本特征
        text_feats = []
        for start in range(0, len(texts), 64):
            inputs = processor(text=texts[start:start + 64], return_tensors="pt",
                               padding=True, truncation=True).to(device)
            text_feats.append(F.normalize(model.get_text_features(**inputs), dim=-1))
        # 同一别名的多个模板取平均后再归一化
        text_features = F.normalize(
            torch.cat(text_feats).reshape(len(aliases), len(TEMPLATES), -1).mean(1), dim=-1
        )

        # 2) 图像特征与类别相似度
        all_scores = []
        for start in range(0, len(rows), 32):
            images = []
            for row in rows[start:start + 32]:
                with Image.open(root / "Experiment1_Image" / row["filename"]) as im:
                    images.append(im.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            image_features = F.normalize(model.get_image_features(**inputs), dim=-1)
            alias_scores = image_features @ text_features.T
            scores = torch.stack(
                [alias_scores[:, cols].max(dim=1).values for cols in label_to_cols], dim=1
            )
            all_scores.extend(scores.cpu().tolist())
            print(f"Scored {min(start + 32, len(rows))}/{len(rows)}", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"labels": labels, "rows": rows, "scores": all_scores}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved scores to {out_path}")


if __name__ == "__main__":
    main()
