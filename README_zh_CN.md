<p align="center">
  <img src="./docs/en/source/_static/logo.png" width="370" alt="SNNGrow">
</p>

<h1 align="center">SNNGrow</h1>
<p align="center"><strong>用 PyTorch 训练脉冲神经网络，让脉冲以 1 bit 在层间传递</strong></p>
<p align="center">
  <a href="./README.md">English</a> · <a href="./README_zh_CN.md">简体中文</a> ·
  <a href="#start">快速开始</a> · <a href="#models">训练</a> ·
  <a href="#results">性能与能耗</a> · <a href="#operators">算子</a> ·
  <a href="https://snngrow.readthedocs.io/">原版文档</a>
</p>

SNNGrow 是面向通用 GPU 的脉冲神经网络框架。一次放电只需要回答“发放了吗”。位打包算子把八个答案装在一个字节里，卷积和线性层读到置位的脉冲才累加对应权重。训练仍使用实值膜电位、权重和替代梯度，可沿用熟悉的 PyTorch 训练流程。

这个开发分支提供可直接安装的训练器、Spiking ResNet 和 SEW-ResNet。CIFAR-10 与 CIFAR-100 的三种子测试准确率分别为 **78.72%** 和 **51.24%**。在同一批脉冲和权重下，两套网络的推理吞吐分别为 PyTorch 参考的 **1.37 倍**和 **1.74 倍**。

![两套网络的推理吞吐与增量峰值显存](docs/research/network-inference.svg)

同一检查点在各后端做 FP32 推理。显存只统计输入与权重就绪后 PyTorch 分配器的增量峰值。[完整测量条件](#results) · [实验进展](#updates) · [项目来源与引用](#cite)

<a id="start"></a>

## 从源码安装

在独立环境安装匹配的 PyTorch、torchvision 和 CUDA Toolkit，确认 `nvcc` 可用。从仓库根目录执行以下命令。RTX 4090 用 8.9，RTX 3090 用 8.6。

```bash
git clone --branch codex/boolean-spike-foundation-20261226 --single-branch https://github.com/lypxzdxiaodi/snngrow.git
cd snngrow
python -m pip install ninja setuptools wheel pytest numpy
MAX_JOBS=3 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 python -m pip install --no-build-isolation --no-deps .
python -m pytest -q tests
```

主要验证环境为 Linux、Python 3.9、PyTorch 2.5.1+cu118、CUDA 11.8 和 RTX 4090。独立训练使用 RTX 3090 和 PyTorch 2.7.1+cu118。跨后端测试另需 SpikingJelly 0.0.0.0.14 和匹配 CUDA 的 CuPy。只测试参考实现时可用 `SNNGROW_CPU_ONLY=1` 替换编译命令中的 CUDA 环境变量，并选用 CPU 设备和默认后端。

原版精简包可用 `pip install snngrow` 安装。本文的位打包 API 需要从上面的分支编译。

### 第一个位打包网络

```python
import torch
from snngrow.experimental import PackedSpikes, PackedLinear

device = "cuda" if torch.cuda.is_available() else "cpu"
x = PackedSpikes.from_bool(torch.rand(4, 8, 256, device=device) < 0.1)
layer = PackedLinear(256, 10).to(device)
scores = layer(x).mean(0)
scores.square().mean().backward()
print(x.storage_nbytes, scores.shape)  # 1024, torch.Size([8, 10])
```

输入为 4 个时间步、8 个样本、每样本 256 个脉冲。8,192 个脉冲占 1,024 字节。这里只计算载荷，训练时还会分配电流、状态与梯度。

<a id="models"></a>

## 从训练到续训

先用合成数据验证 GPU 安装。训练器和命令行共用模型配置、数据划分、编码器及检查点格式。

```python
from snngrow.training import CIFARData, Trainer

data = CIFARData("cifar10", fake=True, val_size=8, batch_size=2, steps=2, device="cuda")
trainer = Trainer(data=data, model="sew_resnet18", profile="tiny", epochs=2,
                  max_train_batches=2, max_eval_batches=1)
trainer.fit(stop_after=1)
Trainer().fit(resume=trainer.output / "last.pt")
best = trainer.output / "best.pt"
print(trainer.evaluate(best)["eval"]["top1"])
model = trainer.load_model(best)
```

用 `create_model("spiking_resnet34", dataset="cifar100", neuron="plif", device="cuda")` 可单独构造模型。该函数同样从 `snngrow.training` 导入。遍历数据时为每个数据划分建立一次 `g = data.generator(split)`，逐批调用 `data.encode(images, g)`。

<details>
<summary><b>用真实数据训练 100 轮并与四个后端对照</b></summary>

把 torchvision 的 CIFAR 数据放在 ./data 下，首次获取可显式加 --download。以下为单种子示例，检查点目录需为空。

```bash
python -m snngrow.training --data ./data --dataset cifar10 --model sew_resnet18 \
  --neuron if --cnf ADD --steps 4 --val-size 5000 --epochs 100 --lr .05 \
  --batch-size 64 --amp bf16 --bn-mode torch --calibrate --memory-budget-mib 5500 \
  --add-backend auto --numeric-policy exact --graph-policy auto --compact-pool \
  --seed 2026 --validation-seed 2026 --output runs/c10
python -m tools.compare_cifar --resume runs/c10/best.pt --test --batch-size 32 \
  --max-eval-batches 313 --output scores.json
```

中断后用 `python -m tools.train_cifar --resume runs/c10/last.pt` 从轮次边界恢复。CIFAR-100 使用 `--dataset cifar100 --model spiking_resnet18 --neuron plif` 并更换输出目录。可先用 `--fake --profile tiny --epochs 1` 验证流程。用 `python -m tools.compare_cifar_thresholds --help` 查看逐层数值诊断选项。

评测工具请在源码目录运行。需要根据训练期间的性能变化复测图策略时，可改为 `--graph-policy dynamic`。CUDA Graph 训练支持 FP32 和 BF16。FP16 训练请使用 `--graph-policy eager`。

</details>

<a id="results"></a>

## 性能与能耗

### 六次完整训练

![三种子逐轮验证准确率与训练交叉熵](docs/research/multiseed-cifar.svg)

**六次训练**分别使用固定的 45,000 张训练图、5,000 张验证图和 10,000 张测试图。每次训练 100 轮，T=4，批大小 64，BF16，验证种子 2026。按验证集最佳轮次选权重。± 表示三个训练种子的样本标准差，单位为百分点。

| 测试 top-1 (%) | 2026 | 2027 | 2028 | 平均值 ± 标准差 |
|---|---:|---:|---:|---:|
| CIFAR-10 · SEW-ResNet18 ADD IF | 78.97 | 78.61 | 78.57 | **78.72 ± 0.22** |
| CIFAR-100 · Spiking ResNet18 PLIF | 51.19 | 51.43 | 51.09 | **51.24 ± 0.17** |

图中为验证曲线，表中为各自最佳验证轮次的独立测试结果。四个推理后端共享每次训练的权重和输入。位打包与 PyTorch 的逐图预测一致率分别为 99.947% 和 99.703%。

<details>
<summary>查看四个后端的准确率、吞吐、显存和测量口径</summary>

**RTX 3090 推理**。每个检查点在四个后端共用权重和脉冲输入。表中每格依次为测试 top-1 (%)、张/秒、增量峰值 MiB。三次均值，FP32，关闭 TF32，T=4，N=32。

| 后端 | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| SNNGrow | **78.717 / 3415 / 92.0** | **51.237 / 1839 / 115.0** |
| PyTorch | 78.690 / 2492 / 368.6 | 51.257 / 1059 / 336.6 |
| SpikingJelly torch | 78.690 / 2682 / 408.8 | 51.257 / 1080 / 404.8 |
| SpikingJelly CuPy* | 78.690 / 2686 / 408.8 | 51.260 / 1277 / 532.8 |

*CuPy 推理探针在 PLIF 上观察到自定义节点，在 IF 上只确认了配置。同步计时包括神经元重置，排除读取、传输、编码、解包和评分。显存统计仅含 PyTorch 分配器在准备好输入和权重后的峰值增量。CIFAR-100 评测时另有训练并发。四后端复用同一检查点，不能据此比较各框架独立训练的收敛性。

**RTX 4090 训练**。首个验证批次重复 21 次，FP32，T=4，N=16。每格为张/秒和增量峰值 MiB，包括前向、交叉熵和反向，不含优化器更新。重算模式进一步压低峰值，代价是额外计算。

| 模型 | PyTorch | SJ torch | SJ CuPy | 位打包保存 | 位打包重算 |
|---|---:|---:|---:|---:|---:|
| SEW-ResNet18 IF | 327 / 706 | 275 / 706 | 356 / 698 | **548 / 338** | 469 / **196** |
| Spiking ResNet18 PLIF | 316 / 790 | 249 / 790 | 344 / 765 | **576 / 444** | 525 / **180** |

</details>

### 残差卷积在什么情况下更快？

![高发放率双路和三路卷积的前向耗时](docs/research/convolution.svg)

输入为 64 通道、32×32，卷积核 3×3。两路输出 64 通道，三路输出 128 通道。将时间和批维合并后，N=16 的三路卷积耗时从 199.34 降至 **42.06 µs**，同组 cuDNN 为 56.32 µs。N=128 时降幅为 4.8%，仍约为 cuDNN 的 2.12 倍耗时。双路在 N=8、16、24 时缩短 8.3%–19.0%，大批量沿用原实现。

测试使用独立随机位流，发放率 80%。输入已就绪，cuDNN 的输入也已预先相加。关闭 TF32，交错 19 轮，每轮 3 次，取 CUDA Event 中位数。实测性能随形状、数据分布与设备而变。

```bash
python -m tools.benchmark_cifar_tiles --ordered --wide-only --seed 914 \
  --batches 8 16 24 64 128 --rate 0.8 --inner 3 --repeats 19 --output tiles.json
```

<details>
<summary>历史数据 · 线性层、张量数乘、稀疏卷积与更长残差</summary>

**历次单算子评测**。下表为 RTX 4090 的 FP32 延迟，单位 µs。各行单独对照。Linear 使用 CUDA Graph。多路卷积的 cuDNN 输入已预先相加。

| 形状与发放率 | PyTorch | 早期或默认实现 | 优化实现 |
|---|---:|---:|---:|
| Linear 256×2048 → 1024 · 1% | 92.57 | 73.93 | 17.61 input-major |
| Linear 256×2048 → 1024 · 10% | 92.98 | 80.08 | 85.40 input-major |
| Scale [1024,1024] × [1024,1] · 10% | 5.53 | 10.24 bool + cast | 4.51 packed |
| Conv 3×3 N8 32→64 32² · 0.1% | 16.38 | — | 8.60 packed |
| ADD ×2 3×3 N128 64→64 32² · 1% | 181.76 | — | 167.94 ordered |
| ADD ×2 3×3 N128 64→64 32² · 80% | 184.32 | — | 377.34 ordered |
| ADD ×3 3×3 N32 64→64 32² · 80% | 50.18 | 811.01 | 152.58 ordered |
| ADD ×8 3×3 N32 64→64 32² · 80% | 49.15 | 1149.95 | 430.08 ordered |

</details>

### 每次卷积消耗多少能量？

![限载条件下每次卷积的板卡总能耗](docs/research/board-energy.svg)

**在这四组高发放率测试中，位打包卷积每次前向的板卡总能耗为 cuDNN 的 1.33–1.87 倍。** 例如 N=16 三路卷积为 21.88 对 16.46 mJ。速度图采用单次算子计时，能耗图使用限载的 CUDA Graph 重放，两者不能直接相乘或换算。

计算使用 RTX 4090，输入形状、发放率与上方相同，TF32 关闭。每张图包含 8 次前向，每组交错 4 对窗口，每窗至少 1.2 秒。用 NVML 累计毫焦差除以实际前向调用次数，取中位数。运行与同步占 32.4%–32.9%，其余时间用于降温。结果包含休息、同步和板卡静态功耗，排除准备输入、捕获与反向，最高采样温度 67°C。这组数据不能说明满载、整网训练或整机用电。

<details>
<summary>复现板卡能耗测量</summary>

选择空闲 GPU，确保 Linux 驱动支持 NVML 累计能量及进程查询。两个设备编号应指向同一物理 GPU。脚本在温度达到 78°C 或检测到其他计算进程时中止。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 --output energy.json
```

</details>

### 训练图如何复用显存

![保存卷积结果的图池显存与单步时间](docs/research/graph-memory.svg)

对原先保存激活的训练块，紧凑图池现在保留 BN 前的电流，在反向时恢复电压轨迹，让不同层复用临时存储。20 批配对测试中，CIFAR-10 FP32 的图池从 678 降到 **424 MiB**，CIFAR-100 BF16 从 910 降到 **460 MiB**。单步增加 0.10 和 0.49 ms。选择完整卷积重算时，图池仍为 280 和 234 MiB。图池是分配器的一部分，整进程显存需另计。

训练参数组合为 `--bn-mode torch --memory-efficient false --graph-policy sgd --compact-pool`。完整重算用 `--memory-efficient true`。`dynamic` 初始按实测成本选择，若两个连续窗口均明显变慢且剩余训练足够长，在下一轮最多复测一次。

<a id="operators"></a>

## 位打包算子

|用途|Python 接口|运算与存储|
|---|---|---|
|输入与编码|`PackedSpikes.from_bool`、`encode_rate`、`encode_latency`、`encode_static`|每字节 8 个脉冲。布尔输入不隐式阈值化。用 `unpack()` 检查结果。|
|逻辑与数乘|`&`、`\|`、`^`、`~`、`packed_mul(x, scale)`|逐位逻辑保持打包。数乘按发放位选择缩放值或零，输出数值张量。|
|突触|`PackedLinear`、`PackedConv2d`|从位流读取激活并累加实数权重。支持分组、深度卷积和非对齐尾部。宽线性层可试 `input_major=True`。|
|神经元与归一化|`PackedIFCell`、`PackedLIFCell`、`PackedPLIFCell`、`PackedBatchNorm2d`|膜电位和电流保持浮点。`PackedIFSequence` 和 `PackedPLIFSequence` 处理时间维，替代梯度支持反向传播。|
|训练与残差|`PackedConvBNNeuron`、`PackedDropout`、`PackedResidual`、`packed_terms_conv2d`|融合块可保存或重算激活。OR 是逻辑并集。SEW-ADD 的重合脉冲贡献两次，可传入多路打包输入和无偏置卷积。|
|池化与网络|`PackedMaxPool2d`、`PackedGlobalAvgPool2d`、`packed_sew_resnet18`、`packed_spiking_resnet34`|最大池化可保留位流。平均值为数值。两类网络均有 18/34 层，默认输出时间平均得分，`return_sequence=True` 返回每步得分。|

脉冲载荷占 `ceil(numel/8)` 字节。权重、膜电位、BN 统计量、梯度与优化器状态另计。CUDA 路径在寄存器或分块内读取脉冲，部分内核使用 CUTLASS 组件。浮点矩阵乘法可利用 cuBLAS。`exact` 约束自动校准时 ADD 的累加次序，`counted` 合并重合发放，可能改变舍入。默认稠密后端在阈值附近仍会产生分歧。

三路 ADD 把三个输入位转换为“至少有一路”“至少有两路”和“三路都发放”三个位掩码。内核按掩码依次累加同一权重，保留逐次舍入。CUTLASS 分块承载权重和寄存器片段，实值 Linear 及部分 1×1 卷积的输入梯度调用 cuBLAS。

<details>
<summary>完整示例 · 卷积、BN、PLIF、Dropout、残差与反向传播</summary>

### 从脉冲到损失

输入顺序为 `[T,N,C,H,W]`。以下 CUDA 示例训练一个卷积块，再用同一组权重计算两路脉冲的数值和卷积。

```python
import torch
from torch import nn
from snngrow.experimental import (
    PackedSpikes, PackedConv2d, PackedConvBNNeuron, PackedPLIFCell,
    PackedDropout, PackedResidual, PackedLinear, packed_terms_conv2d,
)

block = PackedConvBNNeuron(
    PackedConv2d(8, 8, 3, padding=1, bias=False, backend="cuda"),
    nn.BatchNorm2d(8), PackedPLIFCell(backend="cuda"),
).cuda()
drop = PackedDropout(.25, locked=True, step_mode="m").cuda()
skip = PackedResidual("OR").cuda()
head = PackedLinear(8 * 16 * 16, 10).cuda()
x = PackedSpikes.from_bool(torch.rand(4, 2, 8, 16, 16, device="cuda") < .1)
drop.reset()
y, v = block(x)
scores = head(skip(drop(y), x).flatten(2)).mean(0)
nn.functional.cross_entropy(scores, torch.tensor([1, 4], device="cuda")).backward()

with torch.no_grad():
    current = packed_terms_conv2d([x, y], block.conv, add_backend="ordered")
    print(x.storage_nbytes, scores.shape, current.shape)
```

该示例输出 2,048 字节的输入载荷、`[2,10]` 分类得分和 `[4,2,8,16,16]` 电流。锁定的 Dropout 在独立序列间调用 `reset()`。

</details>

## 从 SpikeTensor 到 PackedSpikes

最早的 SNNGrow 用 `SpikeTensor` 表达脉冲，每个脉冲占 1 字节。下列原项目图片记录了 RTX 3090 上两种规模的矩阵乘法，分别报告 2.51 倍和 2.07 倍的速度。现在的 `PackedSpikes` 把同样数量的布尔脉冲压缩到约八分之一的载荷。两个版本的速度需要分别测量。

![原项目 RTX 3090 脉冲矩阵乘法速度图](docs/en/source/_static/compute.png)

<details>
<summary>原版 GPU 指令、内存吞吐和占用率图</summary>

下图比较主要 GPU 指令，展示条件累加对加法和乘加指令分布的影响。指令计数无法直接换算为焦耳。

![原版加法与乘加指令分布](docs/en/source/_static/instruction.png)

原版的内存吞吐率和占用率反映硬件资源使用情况，与前面的峰值分配显存口径不同。

![原版内存吞吐与占用率](docs/en/source/_static/memory.png)

</details>

### 脑启发学习与稀疏连接

原有 `snngrow.base` 保留了 LIF、Sigmoid 替代梯度、稀疏突触和脉冲时序依赖可塑性（STDP）接口。下图展示放电时序对连接权重变化的影响。

![输入脉冲、输出脉冲与 STDP 权重变化](docs/en/source/_static/test_stdp.png)

<a id="updates"></a>

## 开发进展与数值边界

- **P12.1** · 统一 `CIFARData`、`create_model` 和 `Trainer`。两套旧权重在新版安装包上完整复测，测试准确率为 78.97% 和 51.19%。这两个数来自种子 2026。
- **P11.10** · 跨层复用图池，按需恢复 IF 和 PLIF 的反向轨迹。两套真实数据的 BF16 短训各 4 步，捕获 SGD 并中途恢复后，参数、BN、优化器与随机数状态和 eager 完全相同。
- **P10.13** · 对照 PyTorch、SpikingJelly torch 和 CuPy。18/34 层、FP32/FP16/BF16 共 12 组，每组 512 张。对齐归约、精度与神经元实现后，约 194 亿次阈值判断中未观察到翻转，最大参数梯度相对 L2 为 3.58×10⁻⁶。默认后端仍有翻转和明显梯度差异。原生 SJ CuPy 不接受 BF16，另测 FP32 神经元适配。34 层仅用 128 张真实图片做过 8 步预训练，尚无收敛结论。
- **P9.14** · 优化双路和三路位流分块。新旧算子在 144 组跨精度对照中逐位相同。集成后的扩展又在 12 组新批次与 6 组小批次上通过对齐参考检查。
- **P9.13** · 完成两套 CIFAR 网络各三个种子的训练，以及上文的跨后端推理与反向评测。

在 RTX 4090 上，源码和独立安装的 CUDA wheel 各通过 **2,175 项测试**。CPU wheel 通过 538 项，跳过 1,488 项。复现时使用 `python -m pytest -q tests`。阈值诊断可通过 `python -m tools.compare_cifar_thresholds --help` 查看选项。

<a id="cite"></a>

## 项目来源与引用

SNNGrow 由北京理工大学 [AETAS 实验室](https://www.aetasbit.com/)、清华大学 [DSP-LAB](https://dsp.ime.tsinghua.edu.cn/)、北京师范大学和[北京市优智创芯有限公司](https://www.utarn.com/w/home)等共同开发。本分支在[原项目](https://github.com/snngrow/snngrow)的基础上扩展位打包训练。

```bibtex
@misc{SNNGrow,
    title = {SNNGrow},
    author = {Lei, Yunlin and Gao, Lanyu and Yang, Xu and other contributors},
    year = {2024},
    publisher = {GitHub},
    journal = {GitHub repository},
    howpublished = {\url{https://github.com/snngrow/snngrow}},
}
```
