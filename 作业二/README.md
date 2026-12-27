# 本地 AI 智能文献与图像管理助手 (Local Multimodal AI Agent)

一个**完全本地离线运行**的多模态 AI 助手，帮助你用自然语言管理本地 PDF 论文与图片素材：

- **文献语义搜索**：支持中文或英文提问，返回最相关的论文文件、**具体原文片段与页码**（进阶要求）；支持 `--files-only` 仅输出文件列表。
- **自动分类与整理**：支持单篇论文 `add_paper` 自动归类移动至主题子文件夹，以及混乱文件夹 `organize_papers` 一键批量整理（自动幂等跳过已归档文件、移动后自动同步向量索引）。
- **以文搜图**：基于 OpenAI CLIP ViT-B/32 图文共享向量空间，用自然语言描述搜索本地图片，支持导出 Top-K 结果拼图。

> 📄 **PDF 演示报告（含全部运行截图、目录结构、混淆矩阵与消融实验）**：[`docs/demo_report.pdf`](docs/demo_report.pdf)
>
> 📁 **目录说明**：本项目位于合并仓库的 `作业二/` 子文件夹中（作业一在同级 `作业一/` 中）。下述命令默认在当前目录（即 `作业二/`）执行；在仓库根目录直接运行 `python main.py ...` 也可以，根目录入口会自动转发到本目录的 `main.py` 并切换到本目录执行。

---

## 1. 核心功能列表

| 模块 | 核心功能 | CLI 子命令 | 进阶/扩展特性 |
| --- | --- | --- | --- |
| 文献索引 | 批量导入目录下全部 PDF（递归） | `index_papers` | 内容哈希 `file_id` 去重、缓存跳过、文件移动后自动更新路径、自动清理已删除文件的陈旧向量 |
| 图像索引 | 批量编码本地图片入库 | `index_images` | 支持 jpg/png/webp/bmp 等、增量编码去重 |
| 文献检索 | 自然语言语义搜索 | `search_paper` | 返回片段与页码、混合检索（Dense + BM25 RRF）、`--files-only`、`--json`、中英文跨语言检索 |
| 单篇归档 | 新论文按主题分类并移动 | `add_paper` | 零样本主题匹配 + 置信度输出、`--copy`、`--dry-run`、`--dest`、归档后自动复用已算向量入库 |
| 批量整理 | 混乱文件夹一键整理 | `organize_papers` | 打印目录树、跳过已在主题子目录中的文件（幂等）、`--copy`、`--dry-run` |
| 以文搜图 | CLIP 图文匹配搜索 | `search_image` | `--save-grid` 生成可视化结果拼图、`--files-only`、`--json` |
| 辅助工具 | 统计与维护 | `stats` / `list_papers` / `list_images` / `reset` | 查看库规模、列出文件清单、清空指定集合 |

![系统整体架构](docs/figures/architecture.png)

---

## 2. 环境配置与依赖安装

### 2.1 环境要求

- **操作系统**：Windows / macOS / Linux
- **Python**：3.8 及以上（已在 Python 3.8 与 Python 3.10+ 环境兼容设计）
- **硬件**：建议内存 8GB 及以上；有 NVIDIA GPU 时自动使用 CUDA 加速，无 GPU 时自动回退 CPU 运行。
- **磁盘空间**：约 3 GB（含两个文本/图像模型权重与默认向量索引；50 篇论文原始 PDF 另需约 1.5 GB）。

### 2.2 安装依赖

```bash
# 建议创建独立虚拟环境
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

主要依赖说明：

- `chromadb>=0.5.20,<0.6`：嵌入式向量数据库（本地持久化，无需启动独立服务）。
- `sentence-transformers` / `transformers` / `torch`：文本句向量与 CLIP 多模态特征提取。
- `pymupdf`：PDF 文本按页解析（导入名为 `fitz`）。
- `rank-bm25`：BM25 关键词检索，用于混合检索增强精确术语匹配。
- `pillow`：图像读取与检索结果拼图绘制。

> **国内/离线网络提示**：
> - 首次运行默认从 HuggingFace Hub 下载模型（`paraphrase-multilingual-MiniLM-L12-v2` 约 470MB，`clip-vit-base-patch32` 约 600MB）。若访问 HuggingFace 较慢，可设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`（Windows PowerShell 用 `$env:HF_ENDPOINT="https://hf-mirror.com"`）。
> - 若模型已下载到本地目录，可用 `--text-model /path/to/model` 和 `--clip-model /path/to/clip` 指定本地路径，或设置环境变量 `AGENT_TEXT_MODEL`、`AGENT_CLIP_MODEL`；完全离线缓存运行可设 `AGENT_OFFLINE=1`。

---

## 3. 测试数据准备

作业给定的参考数据为 **50 篇 arXiv 论文**（覆盖 CV、NLP、多模态、生成模型、强化学习、具身智能 6 个方向）和 **COCO128** 图像（128 张）。本仓库提供了自动下载脚本（内含 50 篇论文链接清单 `scripts/papers_manifest.json`，优先调用 `aria2c` 多线程下载并自动回退 `requests`）：

```bash
python scripts/download_test_data.py
# 默认输出：
#   论文 PDF -> data/papers_raw/  (50 篇)
#   图像     -> data/images_coco128/  (128 张，来自 coco128/images/train2017/)
```

也可使用你自己已有的任意 PDF 文件夹和图片文件夹，无需特定文件名或目录格式。数据集、模型权重和本地向量库不会提交到 Git（已在 `.gitignore` 中忽略），`docs/` 下仅保留演示报告、截图与结果 JSON。

---

## 4. 使用说明（命令行示例）

项目根目录统一入口为 `main.py`。以下命令与课程评测接口完全一致：

### 4.1 导入论文库 `index_papers`

```bash
python main.py index_papers data/papers_raw
# 可选：仅扫描顶层目录（不递归子目录）
python main.py index_papers data/papers_raw --no-recursive
```

### 4.2 导入图片库 `index_images`

```bash
python main.py index_images data/images_coco128
```

### 4.3 添加/分类单篇论文 `add_paper`

根据指定主题自动分析 PDF 内容、输出各主题置信度、将 PDF 移动到对应子文件夹并加入向量库：

```bash
python main.py add_paper /path/to/new_paper.pdf --topics "CV,NLP,RL"
# 完整 6 主题示例 + 指定目标根目录（默认移动到 PDF 当前所在目录下）：
python main.py add_paper data/inbox/paper1.pdf \
  --topics "CV,NLP,Multimodal,Generative,RL,Embodied" \
  --dest data/my_library
# 预览模式（只显示分类结果，不移动也不入库）：--dry-run；保留原文件复制而非移动：--copy
```

### 4.4 一键批量整理论文 `organize_papers`

自动扫描文件夹下所有 PDF，分类并移动到对应的主题子文件夹，同时更新向量数据库：

```bash
python main.py organize_papers data/messy_papers \
  --topics "CV,NLP,Multimodal,Generative,RL,Embodied"
# 提示：支持重复执行（幂等）。已处于 CV/、NLP/ 等主题子文件夹内的 PDF 会自动跳过，不会重复移动。
```

### 4.5 文献语义搜索 `search_paper`

支持中文或英文自然语言查询。默认使用 **Dense 向量检索 + BM25 关键词检索的 RRF 混合检索**，返回论文标题、文件路径、页码、相似度和匹配原文片段：

```bash
python main.py search_paper "Transformer 的核心架构是什么？"
python main.py search_paper "What is the core architecture of the Transformer?" --top-k 3

# 进阶：仅返回相关文件路径列表（方便脚本批量处理或直接打开）
python main.py search_paper "强化学习中的策略优化算法" --files-only --top-k 3

# 输出 JSON 结构化结果（含 title, source, best_page, best_similarity, snippet 等字段）
python main.py search_paper "diffusion models for image generation" --json

# 切换为纯向量检索，或调整混合检索中的向量权重 alpha（默认 0.7）
python main.py search_paper "Proximal policy optimization" --search-mode dense
python main.py search_paper "Proximal policy optimization" --search-mode hybrid --alpha 0.8
```

### 4.6 以文搜图 `search_image`

基于 CLIP 多模态向量匹配（英文描述效果最佳，建议用具体场景/物体描述）：

```bash
python main.py search_image "a group of people playing frisbee" --top-k 5
python main.py search_image "giraffes standing in a field" --top-k 4 --save-grid results_giraffe.png
python main.py search_image "pizza on a table" --files-only
```

### 4.7 其他实用命令与参数

```bash
python main.py stats                       # 查看当前向量库论文/文本块/图像数量
python main.py list_papers                 # 列出全部已入库论文标题与路径
python main.py list_papers --files-only    # 仅列出 PDF 文件路径
python main.py reset --collection papers   # 清空论文集合（可选 all / papers / images）
```

**全局通用参数**：`--db-dir`（默认 `data/chroma_db`）、`--text-model`、`--clip-model`、`--device cpu|cuda`（默认自动检测）。`reset`、`index_papers`、`add_paper` 等支持 `--copy` / `--dry-run` 的命令均通过参数指定，具体可用 `python main.py <子命令> -h` 查看。

---

## 5. 真实运行演示与效果截图

> 以下截图均由真实命令行输出渲染生成（原始文本日志位于 `docs/logs/`），可用 `python tools/capture_demo.py` 一键复现。

### 5.1 批量索引论文与图像

![索引运行截图](docs/figures/term_01_indexing.png)

### 5.2 英文文献检索（返回片段与页码）与中文跨语言检索

![英文检索截图](docs/figures/term_02_search_en.png)

![中文检索与纯文件列表](docs/figures/term_03_search_zh_files.png)

### 5.3 单篇论文分类与混乱文件夹批量整理

![单篇归档](docs/figures/term_04_add_paper.png)

![批量整理过程](docs/figures/term_05_organize.png)

![整理后目录树](docs/figures/term_05b_organize_tree.png)

![整理后文件位置核验](docs/figures/term_06_organize_verify.png)

### 5.4 以文搜图（COCO128 Top-4 示例）

![以文搜图结果总览](docs/figures/image_search_overview.png)

---

## 6. 定量评估结果

评估脚本 `python scripts/evaluate.py --out docs/evaluation_results.json` 在全量 50 篇论文索引上运行，无需重新训练任何模型：

1. **零样本主题分类**：从 6 个方向各选 4 篇经典代表论文（共 24 篇），准确率 **23/24 = 95.83%**。
2. **中英文语义检索**：20 条自然语言查询（10 条英文、10 条中文，含不同子主题），按多相关性金标准（同一查询意图下所有切实相关的论文均视为命中）统计：

| 检索策略 | 英文 Top-1 (10) | 中文 Top-1 (10) | 总体 Top-1 (20) | 英文 Top-5 (10) | 中文 Top-5 (10) | 总体 Top-5 (20) |
| --- | --- | --- | --- | --- | --- | --- |
| 纯向量 Dense | 6/10 (60%) | 7/10 (70%) | 13/20 (65%) | 10/10 (100%) | 10/10 (100%) | 20/20 (100%) |
| 混合检索 Hybrid (默认) | **7/10 (70%)** | **7/10 (70%)** | **14/20 (70%)** | 10/10 (100%) | 10/10 (100%) | **20/20 (100%)** |

3. **批量整理实测**：将上述 24 篇代表论文重命名为 `paper_01.pdf` ~ `paper_24.pdf` 打乱后放入同一目录，执行 `organize_papers` 后用 `scripts/verify_organize.py` 逐文件核对落盘位置，实测准确率 **23/24 = 95.83%**（唯一误分为 *World Models* 被归入 Embodied，与分类评估中的主题边界歧义一致）。

![混淆矩阵](docs/figures/confusion_matrix.png)

![检索消融对比](docs/figures/retrieval_metrics.png)

---

## 7. 技术选型与实现细节

### 7.1 文本嵌入：多语言 MiniLM（可无缝替换 e5）

- **默认模型**：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（384 维，约 118M 参数，模型权重约 470MB）。
- **选型原因**：作业测试集中**查询可能是中文而论文正文是英文**。英文单语模型（如 `all-MiniLM-L6-v2`）在此场景下跨语言匹配很弱；多语言版 MiniLM 原生支持中英跨语言语义对齐，同时保持轻量级（CPU 上也可快速完成 50 篇论文编码）。
- **对比实验**：我们也实测了更大的 `intfloat/multilingual-e5-base`（768 维，约 1.1GB 权重，需 `query:` / `passage:` 前缀）。在最初 12 条开发查询上其纯向量 Top-1 为 8/12（MiniLM 为 7/12），分类准确率同为 23/24，但参数量与编码耗时高出一倍以上。考虑到本地化轻量部署需求，默认保留 MiniLM，并通过混合检索提升精确匹配；代码已内置对 E5 前缀的自动识别，换用 `--text-model intfloat/multilingual-e5-base`（需先重新 `reset` 论文集合并重建索引）即可切换。

### 7.2 混合检索：Dense + BM25 的 RRF 融合（α=0.7）

- **为什么需要 BM25**：纯向量检索擅长概念语义，但对精确模型缩写、专有术语（如 *Transformer*、*PPO*、*DPR*）的精确命中偶有偏差；纯 BM25 又完全无法做跨语言匹配（实测纯中文查询 BM25 Top-1 为 0/6）。
- **RRF 融合**：采用倒数排名融合 `RRF(c) = α/(k+rank_dense) + (1-α)/(k+rank_bm25)`（`k=60`，默认 `α=0.7`），取每篇论文最优匹配块进行排序。
- **语言自适应处理**：BM25 索引**仅对拉丁字母/数字技术词（含连字符）建词项**，而不对中文单字/双字建索引；纯中文查询（不含英文术语）自动退化为纯向量检索，避免中文分词匹配到 Qwen/DeepSeek 报告内嵌中文段落造成无关噪声。

### 7.3 PDF 解析与论文级零样本分类

- **分块策略**：PyMuPDF 逐页提取文本，统一 LaTeX 连字符（`ﬁ`→`fi` 等）与空白字符，按 **420 字符、重叠 80 字符**切分（兼顾 MiniLM 128 token 编码窗口与上下文完整性），每块记录 `page`（页码，从 1 开始）、`chunk_index`、`title` 与 `file_id`。标题提取优先读取 PDF metadata，否则取首页 Abstract 上方最大字号文本行（过滤 arXiv 水印戳与日期行）。
- **论文级向量**：`0.6 × 前 10 块均值（标题/摘要区域） + 0.4 × 全文均匀采样块均值`，兼顾主旨与正文覆盖面。
- **主题语义扩展**：对 `--topics` 中的标签（支持中英文，如 `CV` / `计算机视觉` / `RL`）映射到丰富的英文研究子领域描述句，编码后计算余弦相似度并经 `softmax(T=0.06)` 归一化为置信度。

### 7.4 向量数据库与文件同步

- **ChromaDB PersistentClient**：免部署服务端，基于 SQLite + HNSW（Cosine 距离空间）持久化索引。代码始终显式传入 `embeddings` / `query_embeddings`，避免 Chroma 自动下载默认 ONNX 模型或触发联网失败。
- **内容哈希去重**：`file_id = SHA1(文件字节)[:16]`，文件名或路径改变不影响身份识别；移动文件后复用已计算好的向量更新元数据路径，不重复编码。
- **幂等整理**：`organize_papers` 会跳过已在目标主题目录中的文件；对同目录同名文件冲突自动生成 `_1` 后缀，防止覆盖。

### 7.5 图像模型：OpenAI CLIP ViT-B/32

- 使用 `transformers.CLIPModel` 提取图像与文本特征并做 L2 归一化，在共享的 512 维向量空间中以余弦相似度检索。
- COCO128 上的典型查询（`a group of people playing frisbee`、`giraffes standing in a field`、`pizza with toppings on a table` 等）均能在 Top-4 返回高度契合的图片。

---

## 8. 项目目录结构与测试

```text
Local-Multimodal-AI-Agent/
├── main.py                       # 统一评测入口（6 个必需子命令 + 辅助命令）
├── requirements.txt              # 依赖清单
├── README.md                     # 项目说明文档（本文）
├── LICENSE
├── src/                          # 核心模块
│   ├── config.py                 # 默认模型、分块参数、主题扩展词典
│   ├── embeddings.py             # TextEmbedder（支持 E5 前缀）与 ClipEmbedder
│   ├── pdf_utils.py              # PDF 页级解析、标题提取、重叠分块、SHA-1 哈希
│   ├── vector_store.py           # ChromaDB 持久化封装（papers / images 集合）
│   ├── papers.py                 # 论文索引、混合检索、零样本分类与批量整理
│   └── images.py                 # 图像编码入库与以文搜图（含拼图导出）
├── scripts/
│   ├── download_test_data.py     # 自动下载 50 篇 arXiv 论文与 COCO128
│   ├── papers_manifest.json      # 50 篇论文元数据与 PDF 链接
│   ├── evaluate.py               # 分类与双语检索定量评估脚本
│   └── verify_organize.py        # 核验批量整理后文件落盘位置准确率
├── tests/
│   └── test_smoke.py             # 端到端冒烟测试（自动生成小 PDF/图片，覆盖全部 6 个命令）
├── tools/                        # 演示截图/报告生成工具脚本
└── docs/
    ├── demo_report.pdf           # PDF 演示报告
    ├── evaluation_results.json   # 定量评估原始结果
    ├── organize_demo_results.json# 批量整理实测结果
    ├── figures/                  # 架构图、终端截图、混淆矩阵与检索结果图
    └── logs/                     # 真实命令行输出日志文本
```

### 运行冒烟测试与定量评估

```bash
# 1. 冒烟测试（临时目录生成小型 PDF 与图片，验证全部 6 个命令，测试后自动清理）
python tests/test_smoke.py

# 2. 全量数据上的定量评估（需先运行 index_papers 导入 50 篇论文）
python scripts/evaluate.py --out docs/evaluation_results.json
```
