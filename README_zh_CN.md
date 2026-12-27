# SNNGrow

<p align="center">
  	<img alt="SNNGrow" src="./docs/en/source/_static/logo.png" width=50%>
</p> 

[English](./README.md) | 中文(Chinese)

SNNGrow是一款低能耗大规模脉冲神经网络训练和运行框架，本项目不依赖专门设计的硬件实现底层节能的脉冲计算模式，充分利用脉冲特性。本项目使用Cutlass开发针对脉冲数据的基础运算（如GEMM），将高功耗的乘加运算替换成低功耗的加法运算，同时进一步利用脉冲的二值特性降低存储和带宽开销，带来数倍的提速和存储节省。SNNGrow在保持低能耗的同时，提供大规模SNN优异的学习能力，从而以高效率模拟生物体的认知大脑。

SNNGrow的愿景是解码人类智能及其进化机制，并为未来人与 人工智能共生社会中研制受脑启发的的智能体提供支持。

- **[文档](https://snngrow.readthedocs.io/)**
- **[代码](https://github.com/snngrow/snngrow/)**

## 安装
SNNGrow提供两种安装方式，在终端中分别运行以下命令都能安装项目：
### 一、本地安装（推荐）：
1、安装依赖PyTorch
2、本地安装CUDA，请确保CUDA版本和Pytorch的CUDA版本一致
3、克隆我们的github仓库：
```
git clone https://github.com/snngrow/snngrow.git
```
4、进入目录，使用setuptools本地安装：
```
cd snngrow
python setup.py install
```
### 二、从PyPI上安装精简版，精简版不支持脉冲计算模式：
```
pip install snngrow
```


## 快速上手

SNNGrow的代码风格和Pytorch保持一致
您可以使用简单的代码构建脉冲神经网络
```
from snngrow.base import utils
from snngrow.base.neuron import LIFNode
import torch

x = torch.randn(2, 3, 5, 5)

net = torch.nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3),
    LIFNode(),
    nn.Flatten(),
    nn.Linear(54, 1)
)

y = net(x)
```
如果使用脉冲计算模式，构建网络的例子如下：
```
import torch
import torch.nn as nn
from snngrow.base.neuron.LIFNode import LIFNode
from snngrow.base.surrogate import Sigmoid
import snngrow.base.nn as snngrow_nn
class SimpleNet(nn.Module):
    def __init__(self, T):
        super(SimpleNet, self).__init__()
        self.T = T
        self.surrogate = Sigmoid.Sigmoid(spike_out=True)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            LIFNode(T=T, spike_out=True, surrogate_function=self.surrogate),
            snngrow_nn.Linear(512, 512, spike_in=True),
            LIFNode(T=T, spike_out=True, surrogate_function=self.surrogate),
            snngrow_nn.Linear(512, 128, spike_in=True),
            nn.Linear(128, 10)
        )
```

## 超低能耗稀疏脉冲神经网络计算

SNNGrow支持低功耗的脉冲稀疏计算，针对脉冲数据，自定义了一个SpikeTensor的数据结构，得益于脉冲的二值化特性，这个数据结构在底层使用低比特的存储，只需要1Byte来存储脉冲数据。同时，针对SpikeTensor，SNNGrow使用CUDA和CUTLASS定制低能耗的算子，如针对SpikeTensor的矩阵乘法，真正地实现从底层将乘法替换成加法。

可视化GPU上脉冲矩阵乘法和torch的矩阵乘法指令调用情况，在SNNGrow中，相比于torch，实现了完全使用加法运算来进行矩阵乘法，这将节省非常多的能耗，同时减少对存储的需求。

<p align="center">
  	<img alt="instruction" src="./docs/en/source/_static/instruction.png" width=100%>
</p> 

SNNGrow将会带来数倍的速度提升，我们实测了矩阵乘法的速度，和同规模的torch矩阵乘法相比，SNNGrow可以带来2倍以上的速度提升。

<p align="center">
  	<img alt="compute" src="./docs/en/source/_static/compute.png" width=100%>
</p> 

得益于脉冲的数据形式，SNNGrow只要求更少的内存占用和带宽需求，这意味着在同样的硬件资源下，SNNGrow可以运行更大的模型。

<p align="center">
  	<img alt="memory" src="./docs/en/source/_static/memory.png" width=100%>
</p> 

## 脑启发学习算法支持

Snngrow中提供了STDP(Spike Timing Dependent Plasticity)学习规则，可以用于全连接层的权重学习。

<p align="center">
  	<img alt="test_stdp" src="./docs/en/source/_static/test_stdp.png" width=100%>
</p> 

## 仿生结构支持

Snngrow中提供了稀疏突触的连接方式，可以用于构建稀疏结构。
如果使用稀疏突触连接，构建网络的例子如下：
```
import torch
import torch.nn as nn
from snngrow.base.neuron.LIFNode import LIFNode
from snngrow.base.nn.modules import SparseSynapse
class SparseNet(nn.Module):
    def __init__(self, T):
        super(SparseNet, self).__init__()
        self.T = T
        self.classifier = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            LIFNode(parallel_optim=False, T=T, spike_out=False),
            nn.MaxPool2d(kernel_size=1),
            nn.Conv2d(32, 64, kernel_size=3),
            LIFNode(parallel_optim=False, T=T, spike_out=False),
            nn.Flatten(),
            SparseSynapse(36864, 128, connection="random"),
            SparseSynapse(128, 10, connection="random"),
        )
```

## 开发计划

SNNGrow仍在持续开发中：
- [x] 深度脉冲神经网络支持
- [x] 超低能耗稀疏脉冲神经网络计算
- [x] 脑启发学习算法支持
- [x] 仿生结构支持

## 引用

如果您在自己工作中使用了SNNGrow，请您考虑用如下格式引用：
```
@misc{SNNGrow,
    title = {SNNGrow},
    author = {Lei, Yunlin and Gao, Lanyu and Yang, Xu and other contributors},
    year = {2024},
    publisher = {GitHub},
    journal = {GitHub repository},
    howpublished = {\url{https://github.com/snngrow/snngrow}},
}
```
## 项目信息


北京理工大学[AETAS实验室](https://www.aetasbit.com/), 清华大学[DSP-LAB](dsp.ime.tsinghua.edu.cn), 北京师范大学和[北京市优智创芯有限公司](https://www.utarn.com/w/home)是本项目的主要开发者。

---

## 位打包脉冲计算与训练报告 · P9.13

本节对应当前研究分支。上文保留了项目最早的介绍。请从这个分支编译，在 Python 中显式导入 `snngrow.experimental`。原版 PyPI 安装不包含这些接口。

**适合什么任务？** 在两套 CIFAR 网络上，位打包推理相对 PyTorch 达到 1.37× 和 1.74× 吞吐，分配器增量峰值显存分别降低约 75% 和 66%。单算子的表现取决于发放率、尺寸和累加次序。高发放率双路卷积仍可比 cuDNN 慢一倍以上。

### 从源码安装

在独立环境安装匹配的 PyTorch、torchvision 和 CUDA Toolkit，确认 `nvcc` 可用。从仓库根目录执行以下命令。RTX 4090 用 8.9，RTX 3090 用 8.6。

```bash
python -m pip install ninja setuptools wheel pytest
MAX_JOBS=3 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 python -m pip install --no-build-isolation --no-deps .
python -m pytest -q tests
```

主要验证环境为 Linux、Python 3.9、PyTorch 2.5.1+cu118、CUDA 11.8 和 RTX 4090。独立训练使用 RTX 3090 和 PyTorch 2.7.1+cu118。跨后端测试另需 SpikingJelly 0.0.0.0.14 和匹配 CUDA 的 CuPy。只测试参考实现时可用 `SNNGROW_CPU_ONLY=1` 替换编译命令中的 CUDA 环境变量，并选用 CPU 设备和默认后端。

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

### 算子与数值约定

|用途|Python 接口|运算与存储|
|---|---|---|
|输入与编码|`PackedSpikes.from_bool`、`encode_rate`、`encode_latency`、`encode_static`|每字节 8 个脉冲。布尔输入不隐式阈值化。用 `unpack()` 检查结果。|
|逻辑与数乘|`&`、`\|`、`^`、`~`、`packed_mul(x, scale)`|逐位逻辑保持打包。数乘按发放位选择缩放值或零，输出数值张量。|
|突触|`PackedLinear`、`PackedConv2d`|从位流读取激活并累加实数权重。支持分组、深度卷积和非对齐尾部。宽线性层可试 `input_major=True`。|
|神经元与归一化|`PackedIFCell`、`PackedLIFCell`、`PackedPLIFCell`、`PackedBatchNorm2d`|膜电位和电流保持浮点。`PackedIFSequence` 和 `PackedPLIFSequence` 处理时间维，替代梯度支持反向传播。|
|训练与残差|`PackedConvBNNeuron`、`PackedDropout`、`PackedResidual`、`packed_terms_conv2d`|融合块可保存或重算激活。OR 是逻辑并集。SEW-ADD 的重合脉冲贡献两次，可传入多路打包输入和无偏置卷积。|
|池化与网络|`PackedMaxPool2d`、`PackedGlobalAvgPool2d`、`packed_sew_resnet18`、`packed_spiking_resnet34`|最大池化可保留位流。平均值为数值。两类网络均有 18/34 层，默认输出时间平均得分，`return_sequence=True` 返回每步得分。|

脉冲载荷占 `ceil(numel/8)` 字节。权重、膜电位、BN 统计量、梯度与优化器状态另计。CUDA 路径在寄存器或分块内读取脉冲，部分内核使用 CUTLASS 组件。浮点矩阵乘法可利用 cuBLAS。`exact` 约束自动校准时 ADD 的累加次序，`counted` 合并重合发放，可能改变舍入。默认稠密后端在阈值附近仍会产生分歧。

### 实测结果

**六次训练**分别使用固定的 45,000 张训练图、5,000 张验证图和 10,000 张测试图。每次训练 100 轮，T=4，批大小 64，BF16，验证种子 2026。按验证集最佳轮次选权重。± 表示三个训练种子的样本标准差，单位为百分点。

| 测试 top-1 (%) | 2026 | 2027 | 2028 | 平均值 ± 标准差 |
|---|---:|---:|---:|---:|
| CIFAR-10 · SEW-ResNet18 ADD IF | 78.97 | 78.61 | 78.57 | **78.72 ± 0.22** |
| CIFAR-100 · Spiking ResNet18 PLIF | 51.19 | 51.43 | 51.09 | **51.24 ± 0.17** |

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

自动调度会比较执行方式与显存预算。一次 320 步续训实验把捕获次数从 8 次降至 1 次。相对 PyTorch 的逐图预测一致率为 99.947% 和 99.703%。原生后端微小的累加差异在阈值处可能改变脉冲，并放大梯度误差。对齐累加与神经元实现的诊断路径在两套网络各 640 张验证图上未观察到翻转。此结论限于这些输入与配置。

### 复现训练与后端对比

把 torchvision 的 CIFAR 数据放在 ./data 下，首次获取可显式加 --download。以下为单种子示例，检查点目录需为空。

```bash
python -m tools.train_cifar --data ./data --dataset cifar10 --model sew_resnet18 \
  --neuron if --cnf ADD --steps 4 --val-size 5000 --epochs 100 --lr .05 \
  --batch-size 64 --amp bf16 --bn-mode torch --calibrate --memory-budget-mib 5500 \
  --add-backend auto --numeric-policy exact --graph-policy auto --compact-pool \
  --seed 2026 --validation-seed 2026 --output runs/c10
python -m tools.compare_cifar --resume runs/c10/best.pt --test --batch-size 32 \
  --max-eval-batches 313 --output scores.json
```

中断后用 `python -m tools.train_cifar --resume runs/c10/last.pt` 从轮次边界恢复。CIFAR-100 使用 `--dataset cifar100 --model spiking_resnet18 --neuron plif` 并更换输出目录。可先用 `--fake --profile tiny --epochs 1` 验证流程。用 `python -m tools.compare_cifar_thresholds --help` 查看逐层数值诊断选项。
