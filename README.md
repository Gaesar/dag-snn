# DAG-SNN

## 面向低功耗持续学习的类脑动态脉冲网络

本仓库提供课程论文《DAG-SNN：面向低功耗持续学习的类脑动态脉冲网络》的实验代码，包含图结构脉冲神经网络、任务增量训练、历史通路保护、计算成本估算和图表生成。

大脑以较低能耗支持知识积累与灵活适应，其连接组织与选择性稳定机制为持续学习提供了启发。DAG-SNN 在固定容量的有向无环图上学习任务相关通路，结合历史特征复用与二值脉冲传播，探索知识保持、结构灵活性和低功耗计算的协同设计。

![DAG-SNN 总体架构](runs/report_paper/fig1_architecture.png)

## 核心机制

### 1. 拓扑感知的动态通路选择

共享 DAG-GRU 沿候选图的拓扑顺序聚合前驱节点状态，结合任务向量与节点位置生成路由表示。节点状态预测节点内两组卷积的通道分数，边的起点与终点状态共同预测连接分数。分组 Top-K 选择边与通道，形成任务相关子网络，并通过直通估计联合学习路由与分类。

### 2. 相似性感知的知识复用

以历史任务的特征原型为参照，评估当前任务与已有知识的相似性。相似度共同影响新增容量预算与历史通道的复用优先级，使模型能够组合稳定的历史特征与可训练的新通道。

### 3. 路由稳定性驱动的知识保护

任务结束后冻结有效通路中新增的卷积输出通道及对应 BN 参数与统计量。学习后续任务时，通过边界间隔损失维护历史路由的 Top-K 选择集合，同时保护已学表征及其调用关系。推理时由共享路由器根据任务编号重建通路。

图内分支融合与残差连接采用逻辑或运算，通道选择采用二值掩码，避免幅值调制破坏二值脉冲形式，为事件驱动计算提供结构基础。

## 实验结果

### 持续学习性能

CIFAR-100 按原始类别编号连续划分为 5、10、20 个任务，每个任务分别包含 20、10、5 类。

| 任务数 | 每任务类别数 | 最终平均准确率 AAC（%） | 平均遗忘（百分点） |
| --- | --- | --- | --- |
| 5 | 20 | 69.07 | 0.000 |
| 10 | 10 | 71.87 | 0.022 |
| 20 | 5 | 74.50 | 0.263 |

以上为论文所用 `seed=0` 的运行结果，每任务训练 40 个 epoch。AAC 为最终阶段各任务测试准确率的算术平均，平均遗忘根据历史任务的历次最高准确率与最终准确率之差计算。

### 有效结构与理论能耗

10 任务设置下，对最终模型的各任务通路等权平均。

| 模型 | 有效连接数（M） | 单步运算量（10^8） | 结构能耗估算（mJ/图） | 事件能耗估算（mJ/图） |
| --- | --- | --- | --- | --- |
| DAG-SNN | 1.603 | 1.183 | 0.426 | 0.05967 |
| DAG-SNN full | 9.147 | 6.453 | 2.323 | 0.5189 |

相较同一主干的全开结构，动态通路的单步运算量减少约 81.7%，事件能耗估算降低约 88.50%。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── train.py                 # 单组训练、阶段评估、能耗统计和检查点保存
├── run_all.py               # 顺序运行 5/10/20 任务实验并生成报告
├── report.py                # 从 results.json 汇总表格和图像
├── brain_figure.py          # 类脑架构示意图
├── test_v2.py               # 自动化测试
├── dagsnn/
│   ├── backbone.py          # 图结构脉冲主干
│   ├── router.py            # DAG-GRU、容量分配与路由保护
│   ├── node.py              # 脉冲节点与残差融合
│   ├── layers.py            # 通道保护等基础层
│   ├── graph.py             # 候选 DAG 构建
│   ├── data.py              # 数据增强与任务划分
│   ├── energy.py            # 结构成本与事件能耗估算
│   ├── metrics.py           # 持续学习指标
│   └── utils.py             # 设备、随机种子与日志工具
└── runs/
    ├── main_s5_seed0/
    ├── main_s10_seed0/
    ├── main_s20_seed0/
    ├── report_main/         # 脚本汇总结果
    └── report_paper/        # 论文使用的图表资产
```

## 环境安装

以下命令均在本仓库根目录运行。项目使用 Python 3.10、PyTorch 2.5.1、torchvision 0.20.1 和 SpikingJelly 0.0.0.0.14。论文实验使用 NVIDIA RTX 4090 D，启用混合精度。

已有 `dagsnn` Conda 环境可直接复用。

```bash
conda activate dagsnn
```

如需从零配置环境，可执行以下命令。

```bash
conda create -n dagsnn python=3.10 -y
conda activate dagsnn
```

先安装与驱动兼容的 CUDA 版 PyTorch，再安装仓库依赖。以下采用项目依赖文件中给出的 CUDA 12.1 安装方案。

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

检查 GPU 是否可用。

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable')"
```

正式训练时显式指定 `--device cuda`。若 CUDA 不可用，程序会报错，便于及时发现环境问题。`--lif-backend torch` 同样可以使用 GPU，CuPy 为可选加速后端；默认 `auto` 仅在 CuPy 前向与反向探测均成功时启用。

## 快速检查

先运行自动化测试。

```bash
python test_v2.py
```

无需下载 CIFAR-100 的 CPU 冒烟检查可使用模拟数据。

```bash
python train.py --smoke --fake-data --device cpu --workers 0 --tag sanity
```

检查真实数据与 GPU 训练流程。

```bash
python train.py --smoke --device cuda --data-root ./data --tag gpu_check
```

冒烟模式使用缩小的模型、数据量与训练轮数，仅验证流程。正式报告默认排除此类结果。

## 复现实验

### 数据准备

首次运行时，torchvision 会将 CIFAR-100 自动下载到 `--data-root` 指定的目录，默认 `./data`。离线运行时，可提前准备 `data/cifar-100-python/`。训练使用随机裁剪和水平翻转，测试使用标准化后的原图。

### 完整实验

依次运行三个任务划分，并在全部训练完成后生成汇总图表。

```bash
python run_all.py --device cuda --amp --tag main --seeds 0
```

主要默认设置如下。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--epochs` | 40 | 每任务训练轮数 |
| `--batch-size` | 64 | 训练批量 |
| `--eval-batch-size` | 128 | 测试批量 |
| `--lr` | 0.001 | Adam 初始学习率，结合余弦衰减 |
| `--T` | 4 | 脉冲时间步数 |
| `--nodes` | 30 | 候选图节点数 |
| `--dim` | 128 | 节点卷积通道数 |
| `--hidden` | 128 | 路由器隐藏状态维度 |
| `--p` | 0.25 | 候选图连接采样概率 |
| `--rho` | 0.5 | 目标通道比例 |
| `--rho-edge` | 0.5 | 分组边选择比例 |
| `--probe` | 128 | 任务探测图像数 |
| `--alpha` | 1.0 | 路由保护损失权重 |
| `--margin` | 0.1 | 路由保护间隔 |

注意，代码参数 `--alpha` 对应路由保护权重；论文容量分配公式中的相似度调节系数对应代码参数 `--adapt`，默认值为 0.5。

单独训练 10 任务设置。

```bash
python train.py --steps 10 --device cuda --amp --seed 0 --tag main
```

多随机种子实验可使用 `--seeds 0 1 2`。变更模型或训练配置时应使用新的 `--tag`，避免混合不同设置的结果。完整参数列表可通过 `python train.py --help` 查看。

### 检查点与续训

每个完整任务结束后保存检查点。单组续训时保持原模型和训练参数一致，并提供检查点路径。

```bash
python train.py --steps 10 --device cuda --amp --seed 0 --tag main --resume runs/main_s10_seed0/checkpoint.pt
```

重复执行相同的 `run_all.py` 命令时，会自动恢复各组已有检查点。恢复粒度为任务，任务中途退出后，该任务需要重新训练。仅加载可信来源的检查点。

### 训练进度与日志

终端通过 tqdm 显示每个 epoch 的进度、已用时间和预计剩余时间。任务结束后的校准、评估与保存时间单独产生。`--no-progress` 可关闭动态进度条，逐轮日志仍会保留。

显存不足时，可在新实验中统一减小 `--batch-size` 与 `--eval-batch-size`。数据加载异常时，可用 `--workers 0` 排查。训练阶段为直通估计保留全图计算，需按完整模型准备显存。

## 输出与图表

每组实验写入 `runs/<tag>_s<steps>_seed<seed>/`。

| 文件 | 内容 |
| --- | --- |
| `results.json` | 配置、训练记录、准确率、路由、容量及能耗统计 |
| `log.txt` | 配置与设备信息、逐轮损失和耗时、任务评估与保存日志 |
| `checkpoint.pt` | 用于续训的模型、训练状态与历史任务信息 |

图表从磁盘上的 `results.json` 读取，可在训练结束后独立重新生成，无需保留训练进程或重新训练。

```bash
python report.py --runs runs --tag main --seed 0 --out runs/report_regenerated
```

`--seed` 选择机制图所用的 10 任务运行，表格和分类曲线汇总所有匹配的完整运行。脚本会检查运行完整性，缺少必要实验时不能生成全部图表。

| 输出名称 | 内容 |
| --- | --- |
| `table1` | 三种任务划分的最终平均准确率 |
| `table2` | 10 任务设置的有效结构与计算成本 |
| `fig1_architecture` | 总体架构 |
| `fig2_stability` | 分类表现与历史通路一致性 |
| `fig3_reuse` | 任务通路、原型相似度及通道复用 |
| `fig4_energy` | 通道容量、脉冲率与事件能耗 |

## 引用与致谢

本项目的随机图及脉冲节点改编自 CogniSNN 公开代码，通道资源管理与动态通路设计参考 DSD-SNN、ADR-SNN，二值脉冲残差传播参考 Spikingformer。实现使用 PyTorch、torchvision、SpikingJelly、NetworkX 等工具。OpenAI Codex 辅助方案讨论、编程调试、统计分析、可视化与写作。

- **CogniSNN** — *CogniSNN: Enabling neuron-expandability, pathway-reusability, and dynamic-configurability in spiking neural networks.*
- **DSD-SNN** — *Enhancing Efficient Continual Learning with Dynamic Structure Development of Spiking Neural Networks.*
- **ADR-SNN** — *Adaptive Reorganization of Neural Pathways for Continual Learning with Spiking Neural Networks.* arXiv:2309.09550.
- **Spikingformer** — *Spikingformer: Spike-driven Residual Learning for Transformer-based Spiking Neural Network.* arXiv:2304.11954.
- **SpikingJelly** — *SpikingJelly: An open-source machine learning infrastructure platform for spike-based intelligence.*
