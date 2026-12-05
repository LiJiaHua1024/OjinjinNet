# OjinjinNet

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.5.1-brightgreen.svg)](../../releases)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20INT8-green.svg)](https://onnxruntime.ai/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

`OjinjinNet` 是一个面向中文社区评论区的轻量级端侧 AI 评论检测模型家族。所有模型均导出为纯 CPU ONNX INT8 格式（纯净三档覆盖 `1.08 MB – 49.49 MB`，每档体积约 `7×` 清晰阶梯），不依赖 PyTorch 或移动端 GPU，重点解决去掉常见关键词与模板口癖后的隐蔽 AI 评论识别问题，并支持 `Nano → Pro` 两级级联分诊。

> **需要 30–44 KB 零依赖纯 JS 方案（适用于油猴脚本或浏览器扩展）？**
> 配套零依赖蒸馏产物 [**OjinjinRules v2.1.0**](https://github.com/LiJiaHua1024/OjinjinRules)（`29.1 – 44.1 KB` 纯 ES5 JS / `9.9 – 15.7 KB` gzip，无 WASM / 无 ONNX / 无联网，`0.086 – 0.101 ms / 20 条`）在封存卷 `Bench-v3 Real` 上纯文本 `PR-AUC` 达 **`0.9447`**，平衡档精准率 **`99.0%`**、召回率 **`94.3%`**、高难真人 `0 / 307` 误杀，严格档 `0 / 2,881` 误杀。本次 `v1.5.0` 仅升级神经网络家族，`OjinjinRules` 继续沿用现役 `v2.1.0`。

### 主要特性

- **纯净三档纯 CPU ONNX INT8 梯度（`v1.5.0`）**：提供 **`1.08 MB`（Nano，`RepConv17` 重参数卷积 Static QDQ INT8）**、**`7.30 MB`（Lite，`MiniRBT-H256` 6 层 + `RichPool` 四路池化 Dynamic INT8）**、**`49.49 MB`（Pro，`MacBERT-6L` SmoothQuant INT8）** 三档清晰阶梯。原 `16.86 MB Standard` 档已被 `7.30 MB Lite v1.5` 全面反超并在本代正式退役。
- **高精确区间大幅收紧与越级提升（`v1.5.0`）**：在封存双卷 `Bench-v3 Real (2,987)` 与 `Hard (1,434)` 上，`Pro v1.5` 的 `Hard` 纯文本 `PR-AUC` 升至 **`0.9398`（`+1.87 pp`）**、`R@P99%` 由 `47.7%` 升至 **`67.7%`**、`Hard` 开箱误杀由 `8` 条降至 **`5` 条**（硬负误杀减半至 `3` 条）；`7.30 MB Lite v1.5` 的 `Hard` 纯文本 `PR-AUC` 达 **`0.9246`（`+2.42 pp`）**、`Hard` 综合 **`0.9837`**，以约 `1/7` 体积越级反超上代 `49.49 MB Pro v1.4`；`1.08 MB Nano v1.5` 体积较上代再减 `11%`，`Real` 综合 `PR-AUC 0.9964`、`Best F0.5 0.9922`、开箱 **`99.0%` 精准 / `97.2%` 召回 / 仅 `1` 条误杀**（近 1 年前 4 个视频年龄段全 `0` 误杀，`>1 年` 老视频 `100%` 召回）。
- **开箱即用的 `Nano v1.5 → Pro v1.5` 两级级联（`OjinjinCascadeClassifier`）**：`Nano` 先在 `2.23 ms` 内完成绝大多数明确评论分诊，在 `Bench-v3 Real` 上 `L2D-FP 10%` 档仅将 **`4.65%`** 边界评论转交 `Pro` 复核（20 条整页估算均值约 **`~9.2 ms`**），`Real` 纯文本 `PR-AUC` 达 **`0.9659`**，`Hard` 端到端综合 `PR-AUC` 达 **`0.9830`** 且开箱误杀压至全系最低 **`4` 条（`-43%`，硬负仅 `3` 条）**。
- **极简运行时与长度分桶**：Python 推理包仅依赖 `onnxruntime` 与 `numpy`，内置单遍 WordPiece 分词、8K 词片缓存、自动长度分桶并行批处理（`parallel_buckets=True`，常见整页分布串并行输出 `max_logit_diff = 0`）及 1 KB 元信息融合权重，便于移植至 Kotlin、Swift、Rust 或 JavaScript。

---

## 封存盲测实绩一览（`OjinjinBench-v3 Real & Hard`）

![六代同卷历史演进（OjinjinNet v1.0 至 v1.5）](docs/charts/v15/ojinjinnet_v15_card_5_history.png)

![纯文本赛道专项对比（Bench-v3 Hard 与 Real 双帕累托）](docs/charts/v15/ojinjinnet_v15_card_2_text_only.png)

![端到端融合专项对比（耗时帕累托、Hard 误杀对比与 Real 五个视频年龄段）](docs/charts/v15/ojinjinnet_v15_card_3_fusion.png)

> 交互式评测看板：[`docs/index.html`](docs/index.html)（支持切换 `Bench-v3 Real / Hard`、`Bench-v2`、`Bench-v1` 及历史基线横向对比），完整评测协议、局部 ROC 曲线与六代数据明细见 [`docs/BENCHMARK.md`](docs/BENCHMARK.md)。

---

## 模型规格与实测性能（`OjinjinNet v1.5.0`）

ONNX 模型权重通过 [GitHub Releases](../../releases) 分发，每档压缩包包含 `model_int8.onnx`（Nano 另含 `1.07 MB` 的 `model_cascade_int8.onnx`）、`vocab.txt`、`fusion_weights.json`、`manifest.json` 与 `NOTICE`，并附带 `SHA256SUMS.txt` 校验文件。

| 规格 | 底座 / 量化方式 | 体积 | PC 4 线程 (`--parallel-buckets`)<br>64-tok 单条 / 整页 20 条 (p50) | 适用场景 |
|---|---|---:|---:|---|
| *配套 Tier 0：[`OjinjinRules v2.1`](https://github.com/LiJiaHua1024/OjinjinRules)* | *纯 ES5 JS 静态蒸馏规则（零依赖，现役未变）* | ***29.1 – 44.1 KB*** | ***4.3–5.1 µs / 0.086–0.101 ms (V8)*** | *油猴脚本、浏览器扩展、无 WASM 同步拦截* |
| **`OjinjinNet-Nano v1.5`** | 2 阶段 `RepConv17` + 16K Bigram / 8K Skip-Bigram，Static QDQ INT8 | **1.08 MB** | **0.45 ms / 2.23 ms** | 极致轻快、移动端与弹幕流（`20.9k 条/秒`）、两级级联第一级 |
| **`OjinjinNet-Lite v1.5`** | MiniRBT-h256 (6L-256H, `RichPool` + Balanced KD)，Dynamic INT8 | **7.30 MB** | **3.19 ms / 26.1 ms** | 端侧/移动端主力推荐，Hard 全面反超上代 Pro 并替代旧 Standard |
| **`OjinjinNet-Pro v1.5`** | MacBERT-6L 剪枝 (6L-768H)，SmoothQuant INT8 (`r=0.9991`) | 49.49 MB | 16.5 ms / 150.5 ms | 单模型语义上限，`Hard` 纯文 `0.9398` / 综合 `0.9855` / 仅 5 误杀 |
| **`Nano → Pro v1.5` 级联** | `Nano` (`L2D-FP 10%`) + `4.65%` 转交 `Pro` | 1.08 + 49.49 MB | — / 估算均值 **~9.2 ms** | 服务端/高精准综合推荐，`Hard` 仅 4 误杀 (`-43%`)、`Real` 纯文 `0.9659` |

> **实测说明**：统一最大序列长度 `max_len=192`（Head 140 + Tail 50），整页 20 条分桶采用 `ojinjinnet-speedbench` 确定性混合长度分布（`12×32 + 5×64 + 3×128`），在同机空闲 PC（AMD Ryzen 5 5600X，4 线程 ONNX Runtime，`--parallel-buckets`）实测，串行与并行输出完全一致（`max_logit_diff = 0`）；串行分桶参考耗时分别为 `Nano 4.38 ms`、`Lite 37.1 ms`、`Pro 206.9 ms`。

---

## 快速开始

1. 从 [GitHub Releases](../../releases) 下载任意规格的 `v1.5.0` 模型包（如 `ojinjinnet-lite-int8-v1.5.0.zip`，或级联组合 `ojinjinnet-nano-int8-v1.5.0.zip` + `ojinjinnet-pro-int8-v1.5.0.zip`），解压至 `./models/lite/`、`./models/nano/`、`./models/pro/`。
2. 使用 `uv` 安装推理依赖（仅 `onnxruntime` 与 `numpy`）：

```bash
uv sync
```

3. 命令行直接推理或开启两级级联：

```bash
# 单模型主力推理（7.30 MB Lite v1.5）
uv run ojinjinnet --model-dir ./models/lite --parallel-buckets \
  "这波属实难绷，看完了直接笑出声" \
  "不得不说这个视角确实很独特，不是简单的情绪宣泄，而是从底层逻辑剖析了问题本质，值得深思。"

# Nano -> Pro 两级级联（默认 L2D-FP 10% 档，真实分布仅 ~4.65% 转交 Pro）
uv run ojinjinnet --model-dir ./models/nano --cascade-strong-dir ./models/pro --parallel-buckets \
  "这波属实难绷" "怕的不是工具变强，是判断力变懒——这才是隐形成本。"

# 本机线程与并行分桶速度校验
uv run ojinjinnet-speedbench --model-dir ./models/nano --threads 1,2,4
```

4. Python API 调用：

```python
from ojinjinnet import OjinjinCascadeClassifier, OjinjinClassifier

# 单模型主力（7.30 MB Lite v1.5 或 1.08 MB Nano v1.5）
clf = OjinjinClassifier("./models/lite", num_threads=4, parallel_buckets=True)
scores = clf.predict_proba([
    "哈哈哈太真实了，笑死我了",
    "平心而论，这个观点看似犀利实则忽略了现实中的复杂博弈，让人看完颇有触动。",
])

# 两级级联（L2D-FP 防误杀分诊头，真实分布约 95% 由 1.08 MB Nano 直接处理）
cascade = OjinjinCascadeClassifier(
    fast_model_dir="./models/nano",
    strong_model_dir="./models/pro",
    strategy="l2d",       # 可选 "l2d" 或 "naive"
    target_budget=10,     # 预设转交预算：10 / 15 / 20 (%)
    parallel_buckets=True,
)
print(cascade.predict_detailed(["确实难绷", "怕的不是工具变强，是判断力变懒——这才是隐形成本。"]))
```

---

## 评测结果（封存 `Bench-v3 Real & Hard` 与六代演进）

### 1. 封存全实景双卷：`OjinjinBench-v3 Real (2,987)` & `Bench-v3 Hard (1,434)`

两套封存考卷与所有训练、蒸馏、主动学习语料在视频 `bvid` 与脱敏账号 `mid_hash` 上严格零重叠：
- **`Bench-v3 Real`（2,987 条，116 个视频）**：按实证推荐流配比抽样（首页推荐 + 相关视频 + 中性搜索，横跨 `≤14 天` 到 `>1 年` 全部 5 个视频年龄段），纯文本 AI `92` 条、综合 AI `106` 条（`3.55%` 低正例），高难真人 `307` 条、常规真人 `2,574` 条。
- **`Bench-v3 Hard`（1,434 条，127 个视频）**：抗饱和困难压测卷（含 `455` 条 `>1 年` 老视频边界样本），纯文本 AI `155` 条、综合 AI `214` 条，隐蔽 AI `159` 条、高难真人 `394` 条。

| 方案（导出产物实测） | 体积 | 20 条耗时 | `Real` 纯文<br>PR / F0.5 / R@P99 | `Real` 综合<br>PR / F0.5 (R@P95) | `Real` 开箱默认<br>精 / 召 / 误杀 | `Hard` 纯文<br>PR / F0.5 / R@P99 | `Hard` 综合<br>PR / R@P95 / 误杀 |
|---|---:|---:|---|---|---|---|---|
| **`OjinjinNet-Pro v1.5`** | 49.49 MB | 150.5 ms | **`0.9667`** / **`0.9681`** / **`85.9%`** | **`0.9965`** / `0.9796` (`98.1%`) | 97.1% / 96.2% / 3 FP (**0 HH**) | **`0.9398`** / **`0.9259`** / **`67.7%`** | **`0.9855`** / **`94.4%`** / **5 FP (3 HH)** |
| **`OjinjinNet-Lite v1.5`** (`RichPool`) | **7.30 MB** | 26.1 ms | `0.9590` / `0.9566` / `81.5%` | `0.9959` / `0.9783` (**`99.1%`**) | 97.1% / 96.2% / 3 FP (1 HH) | `0.9246` / `0.9045` / `54.8%` | `0.9837` / `93.9%` / 8 FP (6 HH) |
| **`OjinjinNet-Nano v1.5`** (`RepConv17`) | **1.08 MB** | **2.23 ms** | `0.9506` / `0.9530` / `78.3%` | `0.9964` / **`0.9922`** (**`99.1%`**) | **99.0%** / **97.2%** / **1 FP** (近 1 年全 0) | `0.8987` / `0.8756` / `49.0%` | `0.9768` / `90.7%` / 7 FP (5 HH) |
| **`Nano → Pro v1.5`（L2D 10%）** | 1.08+49.5 MB | ~9.2 ms | `0.9659` / **`0.9696`** / — | `0.9961` / `0.9846` (`98.1%`) | 97.1% / 96.2% / 3 FP (`4.65%` 转交) | `0.9324` / **`0.9295`** / — | `0.9830` / `93.0%` / **4 FP (3 HH)** |
| *上代对照：`OjinjinNet-Pro v1.4`* | *49.49 MB* | *158.6 ms* | *0.9535 / 0.9536 / 80.4%* | *0.9944 / 0.9825 (97.2%)* | *98.1% / 95.3% / 2 FP (0 HH)* | *0.9211 / 0.9155 / 47.7%* | *0.9802 / 92.1% / 8 FP (6 HH)* |
| *上代对照：`OjinjinNet-Std v1.4`（已退役）* | *16.86 MB* | *48.0 ms* | *0.9524 / 0.9596 / 82.6%* | *0.9950 / 0.9804 (99.1%)* | *99.0% / 94.3% / 1 FP (0 HH)* | *0.9164 / 0.9105 / 20.6%* | *0.9802 / 94.4% / 8 FP (5 HH)* |
| *上代对照：`OjinjinNet-Lite v1.4`* | *7.05 MB* | *23.0 ms* | *0.9559 / 0.9505 / 79.3%* | *0.9960 / 0.9796 (99.1%)* | *98.0% / 93.4% / 2 FP (1 HH)* | *0.9004 / 0.8909 / 28.4%* | *0.9771 / 90.2% / 9 FP (5 HH)* |
| *上代对照：`OjinjinNet-Nano v1.4`* | *1.22 MB* | *1.84 ms* | *0.9507 / 0.9407 / 70.7%* | *0.9956 / 0.9774 (98.1%)* | *97.1% / 96.2% / 3 FP (1 HH)* | *0.8890 / 0.8838 / 36.1%* | *0.9783 / 93.0% / 6 FP (4 HH)* |
| *现役纯规则参考：`OjinjinRules v2.1 Pro`* | *44.1 KB JS* | *0.101 ms* | *0.9447 / 0.9311 / 55.4%* | *0.9936 / 0.9839 (97.2%)* | *99.0% / 94.3% / 1 FP (0 HH)*<br>*严格档 100% / 90.6% / 0 FP* | *0.8768 / 0.8881 / 44.5%* | *0.9665 / 88.8% / 8 FP (3 HH)* |

### 2. 六代历史同卷演进（`v1.0 → v1.5` 全部归档权重统一在封存 `Bench-v3` 重跑）

| 规格 | `Bench-v3 Hard` 纯文本 PR-AUC (`v1.0 → v1.5`) | `Bench-v3 Real` 纯文本 PR-AUC (`v1.0 → v1.5`) | `Bench-v3 Hard` 开箱误杀条数 (`v1.0 → v1.5`) |
|---|---|---|---|
| **Pro (49.5 MB)** | `0.8455 → 0.8575 → 0.8673 → 0.8883 → 0.9211 → 0.9398` | `0.9054 → 0.9118 → 0.9337 → 0.9394 → 0.9535 → 0.9667` | `16 → 16 → 12 → 16 → 8 → 5` |
| **Lite (7.30 MB)** | `0.6816 → 0.7711 → 0.8132 → 0.8379 → 0.9004 → 0.9246` | `0.8325 → 0.9079 → 0.9216 → 0.9233 → 0.9559 → 0.9590` | `44 → 24 → 24 → 16 → 9 → 8` |
| **Nano (1.08 MB)** | `— → — → 0.7459 → 0.7993 → 0.8890 → 0.8987` | `— → — → 0.8955 → 0.9130 → 0.9507 → 0.9506` | `— → — → 20 → 16 → 6 → 7` |
| *Standard (16.9 MB · 已退役)* | *`0.7537 → 0.7617 → 0.7070 → 0.8732 → 0.9164 → —`* | *`0.9014 → 0.9068 → 0.9059 → 0.9376 → 0.9524 → —`* | *`20 → 20 → 41 → 16 → 8 → —`* |
| *Rules Pro (44 KB · 现役 v2.1)* | *`— → — → 0.7988 (v1) → 0.8262 (v2.0) → 0.8768 (v2.1)`* | *`— → — → 0.9009 → 0.9278 → 0.9447`* | *`— → — → 4 → 10 → 8`* |

### 3. 历史考卷与全市场公开基线对照

在冻结的 `OjinjinBench-v2`（1,476 条）与 `OjinjinBench-v1`（1,310 条）上与 8 款 HuggingFace 开源中文/多语言 AI 文本检测器（`390 MB – 1.06 GB`）、冻结 `bge-small-zh-v1.5` 向量检索方案、2 款零样本端侧小大模型（`Qwen2.5-0.5B` / `Qwen3-0.6B`）及 12 款匿名社区规则插件 A–L 的完整明细见 [`docs/BENCHMARK.md`](docs/BENCHMARK.md) 与交互看板 [`docs/index.html#arena`](docs/index.html#arena)。

---

## 技术实现要点

1. **第 5 轮委员会主动学习（`AL-R5`）与四教师超级集成蒸馏（`v1.5.0`）**：新增 9,442 条零重叠高价值金标样本（涵盖高难真人长评与去模板隐蔽 AI），构建 42,465 条核心金标与 4 教师超级集成（`Dev-v3 Real 0.9821 / Hard 0.9651`），在 172,465 条零泄漏蒸馏池上统一蒸馏小模型，重点拉升 `R@P99%` 高精确左尾区间。
2. **`RichPool` 四路池化 + 平衡蒸馏打破轻量模型上限**：`Lite v1.5` 在 6 层 `MiniRBT-H256` 顶部引入 `CLS + Mean + Max + Attention` 四路丰富池化，并采用 `Hinton T=2` KL 与分桶平衡目标，单凭 `7.30 MB` 体积即在 `Hard` 双赛道反超上代 `49.49 MB Pro v1.4` 与 4 层 `16.86 MB Standard`。
3. **`RepConv17` 数学等价结构重参数化（`Nano v1.5`）**：训练期保持 4 路多尺度空洞深度卷积（`k=3` 与 `k=5, d∈{1,2,4}`）捕捉长距离句式，导出 ONNX 前将 4 路卷积与偏置数学等价折叠为单层 `Conv1d(k=17)`（数值误差 `<2e-7`），配合低秩词表嵌入与去 Trigram 精简，使 `Nano` 从初版 `1.72 MB / 3.42 ms` 压缩至 **`1.08 MB / 2.23 ms`**（同时较 `v1.4` 缩小 `11%`），保持 `20.9k 条/秒` 弹幕级吞吐。
4. **SmoothQuant 修复 768 维中文 Encoder 的 INT8 精度损失**：在导出 `MacBERT-6L` 阶段插入等价通道缩放（`α=0.80`，权重增量约 `60 KB`），缓解 FFN 输出 `18×` 离群值导致的量化退化，`v1.5 Pro` INT8 与 FP32 相关系数达 `0.9991`。
5. **词表按频裁剪、Head-Tail 截断与并行分桶推理**：词表裁剪至 `4,096 / 8,192 / 10,000`，超长评论保留前 140 与后 50 token；内置 8K 词片 LRU 缓存、`≤32 / ≤64 / ≤128 / ≤192` token 分桶、桶内长度排序与约 1K padded-token 自适应并行批大小（`--parallel-buckets`），在常见整页分布上串并行输出零误差（`max_logit_diff = 0`）。
6. **位精确 ONNX 图优化工具（`tools/optimize_onnx.py`）**：对发布的 INT8 模型做纯结构性图改写——注意力掩码链化简为 `Unsqueeze + Where`、恒为零的 token-type 嵌入常数折叠、跨层共享并直连 `Shape(input_ids)` 的 reshape 形状算术、Nano 偶数通道半切合并为单次 `Split`；不改任何激活/权重算术，输出与原模型**逐位一致**（`bitwise exact`，测试覆盖多种 batch/序列长度/padding）。Lite 节点数 `759 → 411`、Pro `708 → 372`、Nano `309 → 223`（含 `Constant` 节点转 initializer，常量不再占运行时 kernel）。该优化随模型文件分发，对手机 ONNX Runtime、桌面与 `onnxruntime-web`（JS/WASM）等所有运行时透明生效，模型加载+图优化耗时显著下降（`onnxruntime-web` 实测 Lite `124→80 ms`、Pro `223→184 ms`、Nano `57→50 ms`），对图优化能力受限的精简/移动端构建收益更明显。用法：`python tools/optimize_onnx.py models/lite/model_int8.onnx out/lite_opt.onnx`。

---

## 版本更新记录

### v1.5.0

围绕 `AL-R5` 主动学习、四教师蒸馏与模型架构演进，将神经网络家族精简为纯净三档（`Nano 1.08 MB` / `Lite 7.30 MB` / `Pro 49.49 MB` + `Nano → Pro` 两级级联），全部成绩在封存双卷 `OjinjinBench-v3 Real (2,987)` 与 `Hard (1,434)` 上一次性验证（配套纯 JS 引擎 `OjinjinRules` 继续沿用现役 `v2.1.0`）：

- **旗舰与轻量双双刷新上限，原 `Standard` 档正式退役**：`Pro v1.5`（49.49 MB）在 `Hard` 纯文本 `PR-AUC` 升至 `0.9398`（`+1.87 pp`，`R@P99% 47.7% → 67.7%`）、`Real` 纯文本升至 `0.9667`（`+1.32 pp`）、`Hard` 综合升至 `0.9855` 且开箱误杀由 `8` 条降至 **`5` 条**（硬负误杀 `6 → 3` 条）；`Lite v1.5`（7.30 MB，`RichPool` + 平衡蒸馏）在 `Hard` 纯文本升至 `0.9246`（`+2.42 pp`，`R@P99% 28.4% → 54.8%`）、`Hard` 综合 `0.9837`，全面反超上代 `49.49 MB Pro v1.4` 与 4 层 `16.86 MB Standard`，原 `Standard` 档本代正式退役。
- **`Nano v1.5` 通过 `RepConv17` 重参数瘦身至 `1.08 MB`**：体积较 `v1.4`（1.22 MB）再降 `11%`，整页 20 条并行耗时 `2.23 ms`（`20.9k 条/秒` 弹幕吞吐），`Hard` 纯文本升至 `0.8987`（`R@P99% 36.1% → 49.0%`），`Real` 综合 `PR-AUC 0.9964` / `Best F0.5 0.9922` / 开箱 **`99.0%` 精准、`97.2%` 召回、仅 `1` 条误杀**（近 1 年前 4 个视频年龄段全 `0` 误杀，`>1 年` 召回 `100%`）。
- **`Nano → Pro v1.5 (L2D 10%)` 两级级联误杀再降**：`Real` 仅 `4.65%` 样本转交 `Pro`（整页估算均值 `~9.2 ms`），`Real` 纯文本 `PR-AUC` 达 `0.9659`、`Hard` 端到端综合 `0.9830`，`Hard` 开箱误杀压至全系最低 **`4` 条（`-43%`，硬负仅 `3` 条）**。

### v1.4.0

全系四档 ONNX INT8、`Nano → Pro` 两级级联与配套纯 ES5 JS 引擎 [**OjinjinRules v2.1.0**](https://github.com/LiJiaHua1024/OjinjinRules) 同步升级，全部成绩在封存双卷 `OjinjinBench-v3 Real (2,987)` 与 `Hard (1,434)` 上验证：

- **纯文本跨代提升**：`Pro v1.4` 在 `Hard` 纯文本 `PR-AUC` 升至 `0.9211`（`+3.3 pp`）；`Standard v1.4` 升至 `0.9164`（`+4.3 pp`）；`Lite v1.4` 升至 `0.9004`（`+6.3 pp`）；`1.22 MB Nano v1.4` 在 `Hard` 升至 `0.8890`（`+9.0 pp`）、`Real` 升至 `0.9507`（`+3.8 pp`），双卷均超过上代 49.5 MB `Pro v1.3`。
- **Hard 误杀减半与 Real 零硬核误杀**：四档 ONNX 在 `Bench-v3 Hard` 开箱默认阈值下的误杀数由 `v1.3` 的 `16` 条全部降至 `6–9` 条；配套 44.1 KB `OjinjinRules v2.1 Pro` 的 `Real` 纯文本 `PR-AUC` 升至 `0.9447`、`Hard` 纯文本升至 `0.8768`（`+5.1 pp`）。

### v1.3.0

- 完成 67,612 条实证推荐流抓取与第 3 轮委员会主动学习（`AL-R3`，新增 2,297 条高分歧金标、清理 369 条灰区），引入反稀释全量重训并在封存双卷 `OjinjinBench-v3 Real (2,987)` + `Hard (1,434)` 上验证；同步发布 `OjinjinRules v2.0`。

### v1.2.0

- 引入第 2 轮委员会主动学习（`AL-R2`，1,354 条）与 `Bench-v2`（1,476 条）时间外盲测；新增 **1.22 MB `OjinjinNet-Nano`**、**`OjinjinCascadeClassifier`** 两级级联与 `--parallel-buckets` 并行分桶加速。

### v1.1.0

- 引入第 1 轮委员会主动学习（840 条）与自动长度分桶批处理（`bucketed=True`），`Lite` `Hard-Only R@P95%` 提升 `+15.6%`。

### v1.0.0

- 首次发布 `Lite / Standard / Pro` 三档纯 CPU ONNX INT8 模型权重、零 PyTorch 推理包与 `OjinjinBench-v1` 评测规范。

---

## 数据隐私与合规说明

为尊重社区用户隐私、原始 UGC 权益与平台内容规范，本仓库**不公开发布原始抓取评论文本及含可识别用户身份信息的训练集与评测集**（详见 [`docs/BENCHMARK.md`](docs/BENCHMARK.md)）。仓库完整公开模型推理代码、评测指标脚本、方法论文档与 ONNX INT8 权重。

---

## 开源协议与致谢

- 本项目代码与衍生权重采用 [Apache License 2.0](LICENSE) 开源，允许个人、开源项目与商业应用集成与二次开发。
- 致谢以下中文开源预训练模型（详见 [`NOTICE`](NOTICE)）：
  - 哈工大讯飞联合实验室（HFL）：[MiniRBT](https://github.com/ymcui/MiniRBT)、[MacBERT](https://github.com/ymcui/MacBERT)、[Chinese-ELECTRA](https://github.com/ymcui/Chinese-ELECTRA)（Apache-2.0）
  - 智源研究院（BAAI）：[BGE-small-zh-v1.5](https://github.com/FlagOpen/FlagEmbedding)（MIT）
