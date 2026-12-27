# 多模态机器学习大作业（作业一 + 作业二）

- **课程**：多模态机器学习

本仓库汇总了多模态机器学习课程的两次大作业内容，分别整理在 **`作业一/`** 和 **`作业二/`** 两个独立文件夹中，包含完整代码、实验报告（Word / PDF）与运行结果文件。

## 目录结构

```text
.
├── README.md                 # 本文件（总览说明）
├── main.py                   # 作业二命令行入口（自动转发至 作业二/main.py）
├── .gitignore                # 忽略数据集、模型缓存与向量数据库，报告 PDF 正常提交
│
├── 作业一/                    # 大作业一：基于 CLIP 的多模态噪声标签检测
│   ├── README.md
│   ├── 多模态机器学习大作业一.docx   # 实验报告（Word）
│   ├── 多模态机器学习大作业一.pdf    # 实验报告（PDF）
│   ├── code/                 # detect.py / detect_noisy.py / plot_figures.py / requirements.txt
│   └── results/              # noisy_labels.json / .csv、详细核查表、scores.json、图表
│
└── 作业二/                    # 大作业二：本地多模态 AI 智能文献与图像管理助手
    ├── README.md             # 详细说明、安装依赖、命令示例、技术选型与运行截图
    ├── main.py               # 作业二主程序（支持全部 6 个评测命令）
    ├── requirements.txt
    ├── src/                  # 向量库、PDF 解析分块、Embedding、文献与图像管理模块
    ├── scripts/              # 测试数据自动下载、定量评估、整理结果核验脚本
    ├── tests/                # 覆盖全部 6 个核心命令的端到端冒烟测试
    └── docs/                 # PDF 演示报告 demo_report.pdf、运行截图、评估 JSON 与日志
```

---

## 作业一：基于多模态模型的噪声标签检测

- **报告文件**：
  - [Word 报告](作业一/多模态机器学习大作业一.docx)
  - [PDF 报告](作业一/多模态机器学习大作业一.pdf)
- **详细说明**：[作业一/README.md](作业一/README.md)
- **核心结果**：对 441 张图像、97 个候选类别进行 CLIP ViT-L/14 零样本相似度计算，利用分类 margin、多提示模板聚合与最大间隔自动阈值检测出 **50 张错标图像**并推断真实标签（与文件名 synset 前缀交叉验证 50/50 重合，人工复核全部正确）。结果见 [noisy_labels.json](作业一/results/noisy_labels.json) 与 [noisy_labels.csv](作业一/results/noisy_labels.csv)。

---

## 作业二：本地多模态 AI 智能文献与图像管理助手

- **PDF 演示报告**：[作业二/docs/demo_report.pdf](作业二/docs/demo_report.pdf)（含真实运行截图、分类后文件夹结构、混淆矩阵与消融实验）
- **详细说明**：[作业二/README.md](作业二/README.md)
- **实测指标**：文献主题分类准确率 **23/24 (95.83%)**；混乱文件夹（无意义文件名）实际落盘整理准确率 **23/24 (95.83%)**；中英文混合检索 Top-5 命中率 **20/20 (100%)**；以文搜图基于 CLIP ViT-B/32。

### 快速运行作业二

以下命令在**仓库根目录**或 **`作业二/` 目录**下均可执行（根目录 `main.py` 会自动转发到 `作业二/main.py`，并将工作目录切换到 `作业二/`）：

```bash
# 1. 安装依赖
pip install -r 作业二/requirements.txt

# 2. （可选）自动下载 50 篇测试论文与 COCO128 图像到 作业二/data/ 下
python 作业二/scripts/download_test_data.py

# 3. 索引文献与图像
python main.py index_papers data/papers_raw
python main.py index_images data/images_coco128

# 4. 语义搜索文献（默认返回相关片段与页码；--files-only 仅返回文件路径列表）
python main.py search_paper "reinforcement learning from human feedback"
python main.py search_paper "强化学习中的策略优化算法" --files-only --top-k 3

# 5. 单文件自动分类并移动到对应主题子文件夹
python main.py add_paper <paper.pdf> --topics "CV,NLP,RL,Generative"

# 6. 混乱文件夹批量一键整理
python main.py organize_papers <messy_dir> --topics "CV,NLP,RL,Generative,Multimodal,Embodied"

# 7. 基于 CLIP 的以文搜图（--save-grid 可保存结果拼图）
python main.py search_image "a dog playing with a ball"
```
