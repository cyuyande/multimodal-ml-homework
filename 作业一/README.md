# 实验一：基于多模态模型的噪声标签检测

- **课程**：多模态机器学习（大作业一）

## 一、提交包内容说明

```text
作业一/
├── 多模态机器学习大作业一.docx   # 实验报告（Word 主文件）
├── 多模态机器学习大作业一.pdf    # 实验报告（PDF 预览版）
├── README.md                               # 本说明文件
├── code/                                   # 代码
│   ├── detect.py                           # Step 1：CLIP 零样本相似度计算，生成 scores.json
│   ├── detect_noisy.py                     # Step 2：margin 噪声检测、交叉验证与真实标签推断
│   ├── plot_figures.py                     # Step 3：生成报告中的统计图与样例可视化
│   └── requirements.txt                    # Python 依赖列表
└── results/                                # 结果文件与实验数据
    ├── noisy_labels.json                   # 【核心提交结果】50 个噪声图像的文件名与真实标签
    ├── noisy_labels.csv                    # 【核心提交结果】同上（Excel 可直接打开，UTF-8 BOM）
    ├── noisy_labels_detailed.csv           # 50 个噪声样本的详细信息（原标注、margin、CLIP 排名等）
    ├── audit_all.csv                       # 全部 441 张图像的核查明细表
    ├── summary_stats.json                  # 汇总统计指标（最大间隔、重合度等）
    ├── scores.json                         # CLIP ViT-L/14 计算得到的 441×97 相似度矩阵缓存
    └── figures/                            # 报告插图（PNG）
```

## 二、核心结果

- 共处理 **441 张图像、97 个候选类别**，识别出题目要求的 **50 张错标图像**并给出其真实类别。
- **纯 CLIP 方法（margin = 最高类别相似度 − 原标注相似度）取 Top-50**，与利用文件名类别前缀做组内众数交叉验证得到的 50 个错标集合 **50/50 完全重合**；不使用给定数量 K、改用最大相邻间隔自动阈值（阈值 ≈ 0.05481）也得到完全相同的 50 张图像。
- 第 50 名噪声样本 margin 为 **0.08869**，第 51 名仅 **0.02093**，两类之间有明显间隔。
- 50 个推断的真实标签在 CLIP 预测中全部排名前 3（49 个第 1 名，1 个第 3 名），且已全部通过人工逐张目视复核确认。

## 三、复现方法

### 环境依赖

推荐 Python 3.10+、PyTorch 及 `transformers`：

```bash
pip install -r code/requirements.txt
# 模型：openai/clip-vit-large-patch14（约 1.7GB，首次运行自动下载或指定本地缓存目录）
```

### 数据准备

将题目原始数据解压到任意目录（例如 `Experiment1/`），保证目录结构如下：

```text
Experiment1/
├── experiment_1_infos.json
└── Experiment1_Image/
    ├── n00001740_xxxx.JPEG
    └── ...
```

（若解压出来的是嵌套目录，请确保 `experiment_1_infos.json` 直接位于 `--data` 指定目录下。）

### 方式 A：快速复现（无需 GPU 与模型，直接使用随附相似度缓存）

```bash
python code/detect_noisy.py --scores results/scores.json --out results_repro
```

运行后会在 `results_repro/` 中重新生成 `noisy_labels.json`、`noisy_labels.csv` 等文件，与 `results/` 中提交的结果一致。

若希望完全脱离文件名先验（纯 CLIP 版本），可加参数 `--no-group-prior`；若希望不使用给定 K=50 而自动阈值切分，可加 `--auto-threshold`。

### 方式 B：完整端到端复现（从图像重新计算 CLIP 特征）

```bash
# 1. 计算 CLIP 相似度矩阵（支持本地模型路径）
python code/detect.py --data /path/to/Experiment1 \
    --model openai/clip-vit-large-patch14 \
    --output results/scores.json

# 2. 噪声检测与真实标签推断
python code/detect_noisy.py --scores results/scores.json --out results

# 3.（可选）生成报告图表
python code/plot_figures.py --data /path/to/Experiment1 --results results
```

## 四、输出格式说明

`results/noisy_labels.json` 为长度 50 的列表，每个元素结构如下（与元数据 `annotation_cls` 的类别字符串严格保持一致）：

```json
[
  {
    "filename": "n02105641_12123.JPEG",
    "true_label": "Old English sheepdog, bobtail"
  }
]
```
