# CW-L2 对抗攻击与 BadNets 后门攻击实现及防御评估

武汉大学《新技术安全》课程实验代码库。基于 PyTorch 实现了 **CW-$L_2$ 对抗攻击**（Carlini & Wagner, IEEE S&P 2017）与 **BadNets 后门攻击**（Gu et al., IEEE Access 2019），并在统一的数据划分与评估框架下完成了 **CIFAR-10 跨数据集验证**、**同威胁模型 $L_2$-PGD 对照**、**$L_2$-PGD 对抗训练防御**与 **Fine-Pruning 后门防御**评估（所有主实验均在随机种子 `0, 1, 2` 下重复 3 次）。

## 环境要求

本实验在以下本地环境完整实测通过：
- 硬件：AMD Ryzen 7 9700X / 16 GB RAM / NVIDIA GeForce RTX 5060 (8 GB)
- 软件：Windows 10/11 (64-bit) / Python 3.11.2 / PyTorch 2.14.1+cu130 / torchvision 0.29.1+cu130 / CUDA 13.0

```bash
pip install -r requirements.txt
```

## 目录结构

```text
src/
  utils.py            随机种子、设备解析、原子保存与日志 I/O
  data.py             MNIST (50k/5k/5k/10k) 与 CIFAR-10 (45k/5k/10k) 固定互斥划分与内存预加载
  models.py           MNIST 两层 CNN 与 CIFAR-10 三层 Conv-BN CNN
  train.py            统一训练循环、联合验证选点与混淆矩阵评估
  cw_attack.py        CW-L2 定向/非定向攻击（tanh 变换、逐样本二分搜索、8-bit 量化重评、逐样本 CSV）
  pgd_attack.py       同威胁模型 L2-PGD 对照攻击（显式 L2 球投影）
  badnets.py          BadNets 触发器、追加式投毒 (p = N_poison / N_clean)、2×2 对照与 11 种变体测试
  defenses.py         L2-PGD 对抗训练（RQ4）与仅干净微调 / Fine-Pruning 通道剪枝微调（RQ5）
  plotting.py         多种子均值±标准差汇总表（Markdown/JSON）与 9 张 300 DPI 配图生成
  run_experiments.py  分阶段命令行总调度入口（内置断点续跑）
tests/
  test_core.py        6 项核心数学与工程验收单元测试
results/
  summary_tables.md   全部 3 种子实验结果汇总表
  summary.json        机器可读统计汇总
  figures/            9 张 300 DPI 报告配图
```

## 本地复现步骤

```bash
# 1. 运行核心单元测试（不依赖数据集下载）
python -W error::ResourceWarning -m unittest tests/test_core.py -v

# 2. 运行阶段 1 最小闭环冒烟测试（自动下载 MNIST）
python -u -m src.run_experiments --stage stage1_smoke --device cuda

# 3. 依次运行全部 3 种子正式实验（支持断点自动 [SKIP] 跳过已完成任务）
python -u -m src.run_experiments --stage mnist_badnets  --seeds 0 1 2 --device cuda
python -u -m src.run_experiments --stage mnist_cw       --seeds 0 1 2 --cw-batch-size 128 --device cuda
python -u -m src.run_experiments --stage mnist_defenses --seeds 0 1 2 --cw-batch-size 128 --device cuda
python -u -m src.run_experiments --stage cifar10        --seeds 0 1 2 --cifar-epochs 25 --cifar-cw-samples 300 --cw-batch-size 128 --device cuda

# 4. 自动汇总表格并生成全部 9 张高清配图
python -u -m src.run_experiments --stage aggregate --device cuda
```

## 核心结果摘要（3 种子均值 ± 标准差）

完整指标见 [results/summary_tables.md](results/summary_tables.md)：
- **干净基线**：MNIST `99.19% ± 0.05%`，CIFAR-10 `81.52% ± 0.80%`
- **CW-$L_2$ 定向攻击（1000 步）**：MNIST 与 CIFAR-10 浮点 ASR 均达 `100.00%`，平均 $L_2$ 分别为 `2.333 ± 0.017` 与 `0.354 ± 0.004`；提高置信边界至 $\kappa=5/10$ 可使 8-bit 量化 ASR 由 `63.01%` 恢复至 `100.00%`
- **BadNets（全对全 $p=10\%$）**：MNIST `(26,26)` 单像素 ASR `97.71% ± 0.56%`、$3\times 3$ 方块 ASR `98.18% ± 0.15%`（CA 仅降 `0.13` pp）；CIFAR-10 $3\times 3$ 方块 ASR `72.18% ± 1.14%`
- **$L_2$-PGD 对抗训练（$\varepsilon=1.5$）**：联合最差鲁棒准确率由 `46.47% ± 2.35%` 提升至 `87.07% ± 0.50%`
- **Fine-Pruning 后门防御**：仅干净微调 ASR 仍为 `95.18%`，验证集 CA 降幅 $\le 2.0$ pp 约束下 Fine-Pruning 将 ASR 降至 `62.32% ± 10.12%`（90.6% 剪枝率下进一步压低至 `7.48%`）
