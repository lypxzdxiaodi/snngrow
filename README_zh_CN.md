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

训练器支持自定义位打包网络、Spiking ResNet 和 SEW-ResNet。最新 12 组从头训练已完成。三个种子平均测试准确率（FP16 / BF16）在 CIFAR-10 上为 **78.89% / 78.55%**，在 CIFAR-100 上为 **51.15% / 51.15%**。[查看曲线和逐样本预测差异](#results)。下图来自早期 BF16 检查点，四种后端使用相同权重和脉冲。

![两套网络的推理吞吐与增量峰值显存](docs/research/network-inference.svg)

同一检查点在各后端做 FP32 推理。显存只统计输入与权重就绪后 PyTorch 分配器的增量峰值。[RTX 4090 推理能耗](#power) · [完整测量条件](#results) · [实验进展](#updates) · [项目来源与引用](#cite)

**本轮进展**　[通道位流与归约](#results-933) · [整网验证与用法](#channel-933)

**P9.32**　[权重反传与 cuDNN](#results-932) · [对齐 AMP](#amp-932) · [训练与能耗](#train-932)

**P9.31**　[位打包 Tensor Core](#results-931) · [前向与反向对比](#layers-931)

**前期工作**　[权重梯度与 cuDNN](#results-930) · [混合精度训练](#precision-930) · [对比 cuDNN](#results-929) · [启用 IF-BN 融合](#ifbn-929) · [冷启动训练](#cold-929) · [按通道重算](#channel-929)

**训练实测**　[训练图与整卡能耗](#epoch) · [卷积与反向传播](#partial) · [脉冲传输](#transport) · [混合精度梯度](#readout) · [自定义训练图](#custom)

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
from snngrow.training import CIFARData, Trainer, create_model

data = CIFARData("cifar10", fake=True, val_size=8, batch_size=2, steps=2, device="cuda")
model = create_model("sew_resnet18", profile="tiny", device="cuda")
trainer = Trainer(model=model, data=data, epochs=2, max_train_batches=2, max_eval_batches=1)
history = []
trainer.fit(stop_after=1, on_epoch_end=history.append)
trainer.fit(resume=trainer.output / "last.pt", on_epoch_end=history.append)
print(trainer.evaluate()["eval"]["top1"])
logits = next(trainer.predict_batches(data.loader("validation")))
print(logits.shape)
```

传入 `create_model` 或 `Trainer.load_model` 构造的兼容模型后，训练与恢复会原地更新该实例。请保留原始结构、设备和可训练参数。每轮写完日志和检查点后，回调接收独立的指标副本。`evaluate()` 评估当前模型，`evaluate(trainer.output / "best.pt")` 可评估最佳检查点。`predict` 和 `predict_batches` 都能接收图像或已打包脉冲，后者无需重新编码。并列得分时，复现训练器的 top-1 请使用 `logits.topk(5).indices[:, 0]`。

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

<a id="custom"></a>

### 注册自己的脉冲分类器

`@register_model` 将可信构造函数注册到当前 Python 进程。构造函数按关键字接收 `num_classes` 和 `backend`。模型接收 `[T,N,3,H,W]` 的 `PackedSpikes`，返回 `[N,类别数]` 的浮点 logits。下面的网络只在全局池化后使用实值分类头。


```python
from torch import nn
from snngrow.experimental import (
    PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedGlobalAvgPool2d
)
from snngrow.training import CIFARData, Trainer, register_model


@register_model("my_snn_v1", graph_safe=True)
class MySNN(nn.Module):
    def __init__(self, *, num_classes, backend):
        super().__init__()
        self.block = PackedConvBNNeuron(
            PackedConv2d(3, 8, 3, stride=2, padding=1, bias=False, backend=backend),
            nn.BatchNorm2d(8), PackedIFCell(backend=backend))
        self.pool = PackedGlobalAvgPool2d(keepdim=False, backend=backend)
        self.head = nn.Linear(8, num_classes)

    def forward(self, spikes):
        hidden, _ = self.block(spikes)
        return self.head(self.pool(hidden).mean(0))


data = CIFARData(fake=True, val_size=8, steps=2, batch_size=2, device="cuda")
run = Trainer(model="my_snn_v1", data=data, epochs=2, max_train_batches=2,
              graph_policy="auto", compact_pool=True)
run.fit(stop_after=1)
run.fit(resume=run.output / "last.pt")
print(run.evaluate()["eval"]["top1"])
```

用 `snngrow.training.list_models()` 查看已注册的名称。跨进程恢复前须重新注册同名构造函数。检查点保存张量和训练状态，恢复时检查结构与参数顺序。需要跨步保存状态的模块可定义 `reset_sequence()`，训练器会在每批之前调用。

要捕获自定义训练图，请显式声明 `graph_safe=True`。要求输入形状固定、前向确定、全部参数以 FP32 参与训练，计算可选 FP32 或 BF16。模型应可深复制，序列状态只在前向内使用，BN 缓冲区地址保持固定。预检在副本上识别随机数调用、钩子和常见的状态修改。使用者仍需排除主机同步、Python 副作用和依赖数据的控制流。需要逐批重置内部状态或使用 FP16 时请用 eager。

**什么情况下值得校准？** 训练器会先检查已有记录，再考虑剩余更新次数。没有可复用记录、剩余完整更新不超过 42 次时，`auto` 和 `dynamic` 默认直接走 eager。依据是 3 个候选各需要 2 次预热和 5 次计时，合计 21 次，至少相当于剩余工作量的一半。这是保守的经验规则。显式校准、重新测量或指定显存预算仍可触发探测。

在 tiny SEW-ResNet 的 12 步训练中，跳过首次探测后，FP32 总耗时中位数从 **281 降至 99 毫秒**，BF16 从 **299 降至 109 毫秒**。固定 eager 分别耗时 102 和 106 毫秒。三种策略最后都用 eager。合成数据为 48 张训练、16 张验证，T=2、N=16，计时含 4 轮训练、验证和写检查点。轮换顺序实测 3 次，模型、优化器、调度器和受检随机状态一致。完成实测后，`execution_calibration` 会列出决策时间、实际捕获时间及预计收回开销所需的更新次数。

```bash
python -m tools.probe_training_payback --epochs 4 --rounds 3 --amp off
python -m tools.probe_training_payback --epochs 4 --rounds 3 --amp bf16
```

<details>
<summary>P12.4 自定义网络训练图校准实测</summary>

![示例网络的单步耗时、准备成本与显存峰值](docs/research/custom-graphs-zh.svg)

`graph_policy="auto"` 可以在副本上实测 eager、计算图、包含 SGD 的计算图。已声明图安全的自定义网络也可以单独传 `calibrate=True` 来选择执行方式。各层实现由构造函数指定。用 `"dynamic"` 在持续变慢后重新评估，或用 `"graph"`、`"sgd"` 指定捕获方式。可在每轮回调的 `row["execution_calibration"]` 查看记录。验证和不足一批的尾批始终走 eager。

上面的示例网络使用 57 张合成训练图和 7 张验证图，T=2，N=16，开启确定性 cuDNN 和紧凑图池。计划训练 12 轮时有 36 个完整批次，两种精度都选 eager。80 轮有 240 个完整批次，两种精度都选含 SGD 的图。FP32 单步中位数从 **892 降至 240 微秒**。完整校准耗时 **141 毫秒**，被选方案的图准备耗时 43 毫秒。单步数据不含准备、加载与编码，整次任务能否加速还要计入这些成本。图中显存取每次探测期间已分配与已预留显存峰值增量的较大值。

</details>

<a id="results"></a>

## 性能与能耗

### FP16 和 BF16 在哪些方面一致？

![两个数据集的百轮验证曲线、测试准确率和逐样本预测一致率](docs/research/amp-100-zh.svg)

在 `8fad1bb` 上从随机初始化开始的 12 组全宽网络训练已全部完成。每组 100 轮，共 **844,800 次 SGD 更新，零跳步**。每对实验共用种子和数据划分，训练、验证、测试集分别为 45,000、5,000 和 10,000 张。图中曲线是验证准确率。下表为各次训练按验证集选优后的测试 Top-1。原精度复测时，12 组 Top-1 和 Top-5 都与记录一致。

| 测试 Top-1 (%) | 2026 | 2027 | 2028 | 均值 ± 样本标准差 |
|:---|---:|---:|---:|---:|
| CIFAR-10 · SEW-ADD IF · FP16 | 78.75 | 78.83 | 79.08 | **78.887 ± 0.172** |
| CIFAR-10 · SEW-ADD IF · BF16 | 78.71 | 78.28 | 78.67 | **78.553 ± 0.238** |
| CIFAR-100 · Spiking PLIF · FP16 | 50.50 | 51.68 | 51.28 | **51.153 ± 0.600** |
| CIFAR-100 · Spiking PLIF · BF16 | 51.36 | 51.11 | 50.97 | **51.147 ± 0.198** |

**两条验证曲线逐渐靠近。** 按同种子、同轮次计算两种精度的验证准确率绝对差，再取平均。比较最初和最后 10 轮，CIFAR-10 从 2.15 降至 0.45 个百分点，CIFAR-100 从 1.49 降至 0.48 个百分点。第 91–100 轮相对第 81–90 轮仍提升 0.86–1.02 个百分点。计划轮次已跑满，准确率仍在上升。

**平均准确率接近时，预测类别仍可能不同。** CIFAR-100 三个种子的 BF16 减 FP16 分别为 +0.86、−0.57、−0.31 个百分点，平均差仅 −0.007 个百分点，逐样本预测却有 37.37% 不一致。固定同一份权重和 BN 统计量，只切换推理精度，仍有约 25% 的预测改变。三个种子共用同一测试集，不能据此判定两种精度等价。[训练与预测复核命令](#readout)

<details>
<summary>早期 BF16 检查点和四后端推理</summary>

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

</details>

<a id="epoch"></a>

### 提前准备一批数据，整步训练快了多少？

![异步预取、整步和反向吞吐、整卡能耗](docs/research/lookahead-training-zh.svg)

CIFAR-100 反向吞吐从 `122aa8f` 的 1,570 张/秒提高到新内核的 1,617 张/秒，开启预取后达到 **1,634 张/秒**。从旧版到新版预取，整卡能耗中位数由 513.9 升至 539.8 mJ/张，范围重叠。CIFAR-100 上图捕获含 SGD 的整步吞吐最高。CIFAR-10 上 SpikingJelly CuPy 的单独反向最快。

保存激活时，预取把 CIFAR-10、CIFAR-100 的平均每步加载等待分别从 0.874 降到 0.352 ms、从 0.666 降到 0.254 ms。活跃吞吐分别从 1,120 变为 1,110 张/秒、从 991 变为 994 张/秒。默认仍用同步加载。内置 CUDA 模型配合真实 CIFAR 数据、原生页锁定批处理和零工作进程时，可用 `Trainer(async_prefetch=True)` 或 `--async-prefetch` 开启。一个生产线程在独立 CUDA 流预传下一批，计算流通过事件等待。普通训练和捕获 SGD 的短测中，两种加载方式的模型、优化器、缩放器和随机数状态均一致。

图中包含 48 次独立启动，另留四次保存激活的运行验证调度。每个数据集的 26 次运行均核对了起始检查点、训练输入和验证输入哈希。使用种子 2026 的 FP16 检查点，以 FP32 重新初始化 SGD，关闭 TF32。活跃时间不计限速等待，整卡能耗计入等待。两者均排除初始化、预热和验证。每次训练 48 步、验证 8 批，不能据此判断完整收敛。

CIFAR-10 换用对应检查点、批量 64 和 c10 前缀。两个版本在独立目录中各去掉预取选项测 saved，作为同步加载对照。轮换每轮的执行顺序。

```bash
for trial in a b c; do
  for method in saved replay graph_sgd torch sj_torch sj_cupy; do
    CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
      --resume runs/2026/fp16/cifar100/best.pt --data ./data --batch-size 32 \
      --bn-mode torch --add-backend ordered --epochs 1 --duty .40 --lr .001 \
      --train-batches 48 --eval-batches 8 --async-prefetch --methods "$method" \
      --output "c100-$method-$trial.json"
  done
done
```

<details>
<summary>P11.20 · 从加载到更新，整步训练的表现如何？</summary>

### 从加载到更新，整步训练的表现如何？

![两套网络的训练和反向吞吐以及整卡能耗](docs/research/training-pipeline-zh.svg)

表中为**活跃张/秒 / 整卡 mJ/张**，每列取中位数。所有当前后端都用相同的 C++ 加载路径。图中另列上版使用原加载器、保存激活的结果。

| 后端 | CIFAR-10 | CIFAR-100 |
|:---|---:|---:|
| PyTorch | 813 / 622.7 | 673 / 864.1 |
| SpikingJelly torch | 768 / 648.0 | 611 / 913.0 |
| SpikingJelly CuPy | 1064 / 548.7 | 964 / 610.1 |
| SNNGrow saved | 1117 / 535.9 | 977 / 518.7 |
| SNNGrow replay | 861 / 617.4 | 838 / 573.0 |
| SNNGrow graph + SGD | 1082 / 549.4 | 1072 / 550.1 |

与 SpikingJelly CuPy 相比，保存激活的整步吞吐在 CIFAR-10 和 CIFAR-100 上分别高 5.0% 和 1.4%。只看 CIFAR-10 反向，CuPy 更快（1,885 对 1,711 张/秒）。CIFAR-100 上图捕获加 SGD 吞吐最高，保存激活能耗最低。

**测量顺序的影响。** 在图中分时段测量的两版里，新版保存激活的吞吐分别低 1.5% 和 4.4%，整卡能耗从 525.4、480.1 升至 535.9、518.7 mJ/张。另将上版和新版交替运行，每个数据集四对，共 16 次。CIFAR-10 从 1,071 升至 1,119 张/秒，整卡能耗从 547.3 降至 533.2 mJ/张。CIFAR-100 从 968 升至 979 张/秒，能耗从 576.8 降至 526.7 mJ/张，但单独反向吞吐从 1,652 降至 1,590 张/秒。加载等待缩短抵消了这部分回退。两组测量方向不同，整网收益随负载变化。

**加载器单独测量。** 在 CUDA、零工作进程和标准 CIFAR 字节布局下，默认的 `--cifar-loader batch` 用 C++ 一次完成裁剪、翻转、归一化并直接写入页锁定内存。其他布局和多工作进程保留原路径。交替测 12 轮，每轮连续取 48 批。CIFAR-10（批量 64）每批从 0.621 降到 0.121 ms，CIFAR-100（批量 32）从 0.327 降到 0.069 ms。像素、标签、增强和采样器随机数状态一致。训练中的逐批等待受主机调度影响，不能按此比例推算整网提速。

<details>
<summary>复现实验</summary>

使用种子 2026 的 FP16 最佳检查点（CIFAR-10 第 100 轮、CIFAR-100 第 89 轮），以 FP32 重新初始化 SGD，关闭 TF32。每次训练 48 步并验证 8 批。上图包括取数、传输、脉冲编码、稠密参考的解包、前向、反向、SGD 和指标统计。活跃时间不含限速等待，NVML 整卡能耗包含等待。均不计初始化、预热和验证。图捕获合并计时，无法单独报告反向。

```bash
for method in saved replay graph_sgd torch sj_torch sj_cupy; do
  case "$method" in
    saved|replay|graph_sgd) trials="a b c d" ;;
    *) trials="a b c" ;;
  esac
  for trial in $trials; do
    CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
      --resume runs/2026/fp16/cifar10/best.pt --data ./data --batch-size 64 --bn-mode torch \
      --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 48 \
      --eval-batches 8 --methods "$method" --output "c10-$method-$trial.json"
  done
done
```

CIFAR-100 使用对应检查点、批量 32 和 c100 前缀。对照组在 `4ae0c7c` 下另存目录，使用 torch、sj_torch、sj_cupy 和 saved，各测三次。共 66 次运行，按数据集核对起始检查点和两阶段输入哈希。

</details>

</details>

<details>
<summary>P11.19 训练和加载时间对照</summary>

### 反向提速后，整步训练快了多少？

![同等设置下的整网训练、反向吞吐和整卡能耗](docs/research/training-backward-zh.svg)

**CIFAR-10** 保存激活时，活跃吞吐为 1,069 张/秒，能耗 552 mJ/张。SpikingJelly CuPy 为 1,032 张/秒、564 mJ/张。单看反向，CuPy 仍以 1,887 张/秒领先于 1,707 张/秒。**CIFAR-100** 保存激活为 966 张/秒、534 mJ/张。图捕获加 SGD 达到 1,013 张/秒，未计初始化时已消耗 566 mJ/张。

**为何图中旧版的整步吞吐更高？** 分时段各测三次时，CIFAR-10 加载 48 批的中位时间在 `8fad1bb` 为 62 ms，在新版为 170 ms。每个数据集再交替测四对，CIFAR-10 加载时间分别为 166 和 168 ms。此时保存激活的吞吐从 **1,060 升到 1,071 张/秒**，反向从 1,677 升到 1,708 张/秒，能耗从 546.3 变为 546.9 mJ/张。PLIF 对照从 950 变为 954 张/秒，能耗从 534.8 变为 530.0 mJ/张。两个任务的新旧能耗范围都有重叠。SEW 反向有小幅提升，整步耗时对主机负载敏感。

<details>
<summary>复现 42 次整网对照与 16 次交替复测</summary>

图中按方法和数据集各独立启动三次，各列分别取中位数。旧版使用保存激活。42 次实验已按数据集核对起始检查点、训练和验证输入哈希。载入种子 2026 的 FP16 最佳验证检查点（第 100 和 89 轮），重新初始化 SGD，使用 FP32 并关闭 TF32。训练窗口包含 48 次更新，计入加载、传输、编码、稠密参考的解包、指标和 SGD。活跃吞吐不计限速等待，NVML 整卡能耗含等待且不扣空闲功耗。均不含初始化、预热和 8 批验证。短程更新仅用于性能测量。

```bash
for method in saved replay graph_sgd torch sj_torch sj_cupy; do
  for trial in a b c; do
    CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
      --resume runs/2026/fp16/cifar10/best.pt --data ./data --batch-size 64 --bn-mode torch \
      --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 48 \
      --eval-batches 8 --methods "$method" --output "c10-$method-$trial.json"
  done
done
```

CIFAR-100 改用对应检查点、批量 32 和 `c100-` 文件名前缀。上一版另存目录，只跑 `saved`。交替复测只测 `saved`，依次用新旧、旧新、旧新、新旧的顺序，每次更换输出文件名。下方调度器只传入当前版本三种位打包策略的记录。

</details>

</details>

<details>
<summary>P11.18 上一版整网训练对照</summary>

### 局部反向提速能否改善整网训练？

![两套 CIFAR 任务的整网训练速度、能耗和显存](docs/research/training-comparison-zh.svg)

**SEW-ResNet18 保存激活时达到 1,061 张/秒**，同机复测的 `520c319` 为 1,048 张/秒。反向吞吐从 1,638 提升到 1,676 张/秒，每张训练能耗从 561.3 降到 553.4 mJ，两组能耗范围有重叠。单看反向，SpikingJelly CuPy 仍领先。在 PLIF 的 Spiking ResNet18 上，保存激活达到 **966 张/秒**，CuPy 和 PyTorch 分别为 805 和 678 张/秒。

| 后端 | C10 张/秒 | C10 反向张/秒 | C10 mJ/张 | C100 张/秒 | C100 反向张/秒 | C100 mJ/张 |
|:--|--:|--:|--:|--:|--:|--:|
| PyTorch | 786 | 1275 | 620.1 | 678 | 1115 | 845.5 |
| SpikingJelly torch | 778 | 1198 | 651.4 | 610 | 990 | 944.9 |
| SpikingJelly CuPy | 1030 | 1889 | 555.2 | 805 | 1503 | 616.5 |
| SNNGrow saved | 1061 | 1676 | 553.4 | 966 | 1637 | 579.2 |
| SNNGrow replay | 795 | 1117 | 593.7 | 824 | 1261 | 548.9 |
| SNNGrow graph + SGD | 1032 | — | 566.3 | 990 | — | 534.6 |

<details>
<summary>公平对照、计时范围和复现命令</summary>

同一张 RTX 3090，每列取三次独立运行的中位数。每个任务的六种后端使用同一批输入脉冲和标签，核验了 36 次运行及 CIFAR-10 旧版三次复测的哈希。稠密对照使用相同加载器并计入解包。每个数据集共用相同检查点，各自初始化 SGD。CIFAR-10 用第 95 轮、批量 64，CIFAR-100 用第 99 轮、批量 32。每次启动训练 48 步、验证 8 批，T=4，FP32 关闭 TF32。

活跃吞吐不计 40% 占空比限载等待，NVML 整卡能耗计入等待，不扣空闲功耗。两者均排除验证、预热和图初始化。图模式合并计时整个更新，无法单列反向吞吐。另在确定性 cuDNN 下固定批次交替测试新旧版本，34 步输出及最终模型状态逐值一致。去掉四步预热，整步中位数从 61.05 降到 60.22 毫秒。计时实验不用于判断准确率差异。

```bash
for method in saved replay graph_sgd torch sj_torch sj_cupy; do
  for trial in a b c; do
    CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
      --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
      --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 48 \
      --eval-batches 8 --methods "$method" --output "c10-$method-$trial.json"
  done
done
```

换成 CIFAR-100 的检查点、批量 32 和 `c100-` 文件名前缀再次运行。使用新的输出目录。下方调度只使用三种位打包策略的报告。

</details>

</details>

<details>
<summary>P11.17 批量读取与整网对比</summary>

### 整网训练吞吐如何恢复？

![五种后端采用批量读取前后的吞吐、能耗和显存](docs/research/cifar-pipeline-zh.svg)

**批量处理 CIFAR 图像后，eager 从 972 提升到 1,044 张/秒（+7.4%）。** 每张训练能耗从 582.7 降到 561.2 mJ（−3.7%）。捕获 SGD 的图模式从 954 提升到 1,013 张/秒。五种后端统一使用新加载器，eager 比 PyTorch 快 33%，仅比 SpikingJelly CuPy 快 1.6%。单看反向传播，CuPy 仍最快。

| 当前版本 | 活跃张/秒 | 反向张/秒 | 训练 mJ/张 | 保留 MiB | 训练及验证 kJ | 验证 top-1 |
|:--|--:|--:|--:|--:|--:|--:|
| PyTorch | 782 | 1266 | 611.3 | 3290 | 5.208 | 77.64% |
| SpikingJelly torch | 746 | 1188 | 651.4 | 3774 | 5.827 | 77.64% |
| SpikingJelly CuPy | 1028 | 1882 | 567.8 | 3054 | 5.156 | 77.73% |
| SNNGrow eager | 1044 | 1638 | 561.2 | 1960 | 4.722 | 77.64% |
| SNNGrow graph + SGD | 1013 | — | 576.2 | 1152 | 4.862 | 77.44% |

收益主要来自 GPU 计算之外。eager 每批活跃时间从 65.84 降到 61.32 毫秒，CUDA 事件测得的前向、反向与 SGD 合计从 56.14 升到 56.75 毫秒。另用固定批次和确定性 cuDNN 交替测试新旧原生扩展，34 次输出和最终模型状态逐值相同。去掉四步预热后，整步中位数分别为 61.07 和 61.10 毫秒。GPU 单步仍是瓶颈。位打包卷积继续使用 CUTLASS 分块，线性层稠密输入梯度沿用 cuBLAS 路径。

<details>
<summary>加载行为、计时边界与复现方法</summary>

真实 CIFAR 数据默认从字节数组直接裁剪、翻转并写入批次，最后统一转浮点。直接索引 `loader.dataset` 时拿到 uint8 图像。如需逐张变换，使用 `CIFARData(cifar_loader="torchvision")` 或 `--cifar-loader torchvision`。两套数据的训练和验证分别以 0、2 个 worker 检查前 64 批，结果一致。0 个 worker 单测训练批次准备时间，CIFAR-10 从 5.13 降到 0.95 毫秒，CIFAR-100 从 5.06 降到 0.92 毫秒。

RTX 3090、CIFAR-10、SEW-ResNet18 ADD IF，T=4、批量 64、torch BN、有序累加、FP32 关闭 TF32。每个进程从第 95 轮相同权重和新的 SGD 状态开始，种子为 2026。五种方法在 `cb119ae` 和新版各运行三次。30 次运行的 8,192 张训练和 1,024 张验证输入及标签哈希一致。表中各列独立取中位数，验证仅用子集，重复运行的准确率存在波动。

活跃时间包含输入校验、传输、编码、对照组的稠密转换和指标统计。NVML 整卡能耗计入 40% 占空比限载等待。eager 计入等待后为 416 张/秒。表格不计预热、阶段间降温和训练图初始化（421 毫秒、83 J）。训练保留峰值按 PyTorch 统计，不含 CuPy 外部分配。图重放合并计时整个更新。两个版本使用独立输出目录，旧版去掉 `--cifar-loader batch`。

```bash
for method in saved graph_sgd torch sj_torch sj_cupy; do
  for trial in a b c; do
    CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
      --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
      --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 128 \
      --eval-batches 16 --methods "$method" --cifar-loader batch \
      --output "$method-$trial.json"
  done
done
```

</details>

</details>

<details>
<summary>P11.16 末端融合与训练对照</summary>

### 末端融合能降低整网训练成本吗？

![整网吞吐、每张训练能耗及显存保留峰值](docs/research/sew-training-zh.svg)

融合加快了末端归约。只在同一版程序内切换池化方式，**整步训练没有测到加速**。重复同一批输入，用 CUDA Event 交替记录 30 对前向、反向和 SGD，逐路计算中位数 61.10 毫秒，融合后 61.13 毫秒。计入四次预热，34 步 logits 均相同，两份模型最终状态一致。该测试不计加载与编码。

分进程运行时，新版 eager 中位数为 **963 张/秒，每张训练能耗 591 mJ**，相对上版吞吐低 2.0%，能耗高 2.2%。相对 PyTorch 吞吐高 31%，接近 SpikingJelly CuPy 的 965 张/秒。CuPy 每张训练能耗为 581 mJ。捕获 SGD 后，图初始化从 520 降至 419 毫秒，训练期间保留峰值从 1,148 微升至 1,152 MiB。测量顺序、主机负载和温度都会影响小幅差异。

| 实现 | 活跃训练（张/秒） | 反向（张/秒） | 保留峰值（MiB） | 训练及验证（kJ） | 验证 top-1 |
|:--|--:|--:|--:|--:|--:|
| PyTorch | 733 | 1266 | 3290 | 5.351 | 78.13% |
| SpikingJelly torch | 735 | 1187 | 3774 | 5.831 | 78.22% |
| SpikingJelly CuPy | 965 | 1883 | 3054 | 5.318 | 77.15% |
| d0b7e64 · eager | 983 | 1640 | 1960 | 4.889 | 77.83% |
| SNNGrow · eager | 963 | 1638 | 1960 | 5.012 | 77.25% |
| d0b7e64 · graph + SGD | 957 | — | 1148 | 5.096 | 77.34% |
| SNNGrow · graph + SGD | 941 | — | 1152 | 5.091 | 77.73% |

<details>
<summary>测试负载、计量范围与复现方法</summary>

CIFAR-10 的 SEW-ResNet18 ADD 从第 95 轮检查点出发，批量 64，T=4，torch BN，FP32 关闭 TF32。每次独立启动训练 128 步、8,192 张，验证 1,024 张。21 次的输入和标签哈希一致。各列独立取中位数，种子均为 2026。此处 top-1 仅对应验证子集，短测不能判断长期收敛。

活跃时间包括数据、编码、传输、输入校验与指标统计。NVML 整卡能耗含 40% 占空比下的限载等待。表格不计预热、阶段间降温和图初始化。训练显存为 PyTorch 保留峰值，不包含 CuPy 在其外分配的内存。捕获后前向、反向与 SGD 合并计时。新版图初始化中位数为 419 毫秒、87 J，捕获阶段保留峰值为 3,312 MiB。计入图初始化后，训练与验证总能耗中位数为 5.190 kJ。21 次短训采样最高 65°C。

每种方法（`torch`、`sj_torch`、`sj_cupy`、`saved`、`graph_sgd`）各用独立进程与新文件名运行三次。在 `d0b7e64` 上重复后两种位打包方法。用 `python -m tools.summarize_training_energy` 核验每组结果。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 128 \
  --eval-batches 16 --methods saved --output saved-a.json
```

</details>

</details>

<a id="pooling"></a>

### 反向传播如何复用位流和输出梯度？

![投影分支按四个输入和四个输出通道分块前后的耗时](docs/research/projection-backward-zh.svg)

步长 2 的 1×1 投影分支让 16 个权重梯度系数复用四个脉冲位和四个输出梯度。4×4 输入的 3×3 卷积在超过 64 帧时让两个输入通道复用同一输出梯度。全部 **60 组**权重梯度与 `122aa8f` 逐位一致。18 组投影耗时缩短 24.55%–61.65%。4×4 输入、80% 发放率时，128 和 256 帧分别缩短 2.37% 和 0.62%。

另用固定批次执行 34 步确定性 SGD。两套网络每步输出和全部参数梯度、最终模型状态都与基线一致。去掉四步预热，Spiking ResNet18 反向中位耗时从 22.05 降至 **21.79 ms**，SEW-ResNet18 从 41.65 降至 41.60 ms。

```bash
for kernel in 1 3; do
  CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_cifar_dw \
    --baseline ../prior/snngrow_backend*.so --kernel "$kernel" \
    --batches 32 128 256 --rates .1 .8 --rounds 11
done
```

<details>
<summary>P11.20 · 反向传播的收益来自哪里？</summary>

### 反向传播的收益来自哪里？

![28 组单路位打包权重反向的耗时变化](docs/research/cifar-warp-reduction-zh.svg)

让一个 warp 的线程共同归约 36 个系数，8×8 输入则让两个半 warp 分别处理独立分块。每个系数的累加顺序保持不变。128 帧、16×16、步长 2 时，10% 发放率耗时缩短 **13.35%**，80% 时缩短 **13.08%**。全部形状中最大回退为 0.14%。28 组权重梯度与旧版逐位一致。

时间反向遇到由一个标量广播的梯度时，直接读取该标量，省去一张完整梯度图。普通逐位置梯度仍按原路径处理。另试了四时间步循环展开，与上版二进制直接对测后未见稳定收益，未启用。

在确定性固定批次对照中，两套网络各运行 34 步，每步输出和所有参数梯度、最终模型状态均与上版一致。去掉四步预热，SEW-ResNet18 反向中位耗时从 41.86 降至 41.71 ms，Spiking ResNet18 从 22.27 降至 22.05 ms。整网收益小于局部最优结果。

</details>

<details>
<summary>P11.19 连续残差块共享前缀梯度</summary>

### 连续 SEW-ADD 块共享前缀梯度

残差和从 `(a, b)` 扩展到 `(a, b, c)` 时，三路都收到下一投影层的梯度，只有前两路还要加上中间块的输入梯度。现在公共部分只加一次，再传回两个上游分支。前向保留每一路原始 1-bit 载荷，投影后重新建立前缀。遇到钩子、自定义阶段、分路卷积和追踪时沿用原路径。

固定一个批次，开启确定性 cuDNN，新旧版本交替运行，**两套网络各执行 34 步 SGD**。每步输出和全部参数梯度、最后的模型状态均与 `8fad1bb` 逐值一致。去掉四步预热，SEW-ResNet18 反向时间中位数从 **42.42 降至 41.82 ms**。Spiking PLIF 对照保持在约 22.27 ms。测试还覆盖多层累加、奇数边长、重算和 FP16、BF16 自动混合精度。

</details>

<details>
<summary>P11.18 投影共享梯度</summary>

### SEW-ADD 的投影分支共享输入梯度

![投影输入反向的时间与梯度存储](docs/research/projection-gradient-zh.svg)

3×3 主分支和 1×1 捷径都读取同一组脉冲之和，每条输入位流都需要两条分支的梯度之和。合并一次后，三路可共用同一份实值梯度。32×32 时，输入反向从 2.05 降到 **1.57 毫秒**，增量分配峰值从 **320 降至 192 MiB**。8×8 时耗时仅降低约 2%。

共享路径要求独立的 FP32 梯度载体。同一载体重复出现时保留原累加顺序。模块钩子、编译追踪和逐路独立卷积保留原行为。运行 `python -m tools.benchmark_projection_gradient` 可单独复测输入反向，排除前向和权重梯度。

</details>

<details>
<summary>P11.17 池化梯度与时间反向</summary>

### 池化梯度可以直接交给神经元反向吗？

![神经元反向时间与节省的分配量](docs/research/pool-bptt-zh.svg)

全局平均池化按时间步、样本和通道分别返回一个梯度。IF、PLIF 反向现在可从广播视图直接读取这个值。内核检查布局和空间面积后按紧凑地址取数，其他梯度继续走通用路径。实值状态、替代梯度和衰减系数的归约方式保持不变。

4×4、512 通道时，IF 反向从 **46.1 降至 27.0 微秒**，PLIF 从 **56.9 降至 38.1 微秒**，增量分配峰值均减少 8 MiB。八组梯度与显式复制结果逐值一致。运行 `python -m tools.benchmark_pool_bptt` 交替测量 16 轮，每轮重放 20 次 CUDA Graph。计时只覆盖梯度传递和神经元反向。

另测了多路卷积权重反向的共享条件判断、显式 PTX 和更宽的寄存器分块。32×32 双路、50% 发放时均未超过现有实现。低发放率方案在一个尺寸有收益，但在 16×16 出现回退，因此保留原权重梯度内核。

</details>

<details>
<summary>P11.16 多路池化融合</summary>

### 在 SEW-ADD 末端融合全局平均池化

![全局平均池化前向与输入梯度耗时](docs/research/packed-readout-zh.svg)

位打包 ResNet 现在用一次 CUDA 启动处理最多八路输出。当每个通道的空间面积为 8–1,024 之间的二次幂时，FP32 可以精确表示这里的平均值。内核直接对位图计数并求和，最后只缩放一次，反向在各分支间共用同一份展开梯度。分类器仍接收浮点发放率。池化钩子、自定义池化层、编译追踪与不支持的形状沿用逐路实现。

三路、4×4、512 通道的读出层前向与输入梯度合计从 **28.0 降到 18.9 微秒**。运行 `python -m tools.benchmark_add_pool` 交替测量 20 轮，每轮重放 100 次 CUDA Graph。计时止于替代梯度入口，不含分类器。整网训练表现见上方结果。

</details>

<a id="capture"></a>

### 如何根据最近的加载等待调整下一次训练？

![在线调度的加载等待时间、实测范围与推荐](docs/research/online-load-replay-zh.svg)

`snngrow.training.OnlineEnergyScheduler` 在初始化时核验报告。每个新窗口调用 `observe(load_ms=..., updates=..., current="saved")`，传入累计等待毫秒数和已完成更新次数。常规切换要求连续两次推荐同一策略，预计节能至少 3%。超出预算或超过允许的减速幅度时优先处理。若有推荐，可将返回的选项用于下一次独立训练。调度计入图初始化成本，保留运行中的优化器状态。

回放 `122aa8f` 的八个独立同步加载窗口。CIFAR-10 的四个窗口都超出共同范围，CIFAR-100 的两个窗口在容差内缺少覆盖目标的观测。其余两个都保持保存激活，校准后 CPU 决策约 30 微秒，不计文件读写。预计训练加验证 837.8 J，实测 866.3 和 850.3 J。

开启预取后，另留的四个窗口都缺少足够覆盖。CIFAR-100 每种策略各三次测量仍无共同负载区间，应补充测量后再切换。同步和异步报告分开校准。下面的 Bash 命令使用预取报告，独立观测保存在 `trace.json` 中，格式如 `[{"load_ms":16.8,"updates":48,"current":"saved"}]`。

```bash
python -m tools.plan_training_energy c100-{saved,replay,graph_sgd}-{a,b,c}.json \
  --match async_prefetch=true --expected-steps 48 --expected-validations 1 \
  --online-trace trace.json
```

<details>
<summary>P12.11 · 按相近的加载等待时间选择训练策略</summary>

### 按相近的加载等待时间选择训练策略

![独立运行中的加载等待、匹配后的整卡能耗与重采样结果](docs/research/load-matching-zh.svg)

48 步训练加 8 批验证，两套模型都只有**保存激活**在最快可行方案活跃时间的 3% 以内，256 次重采样均选中它。加上 **900 MiB 验证显存上限**后，CIFAR-10 改选重算，CIFAR-100 改选图捕获加 SGD。后者验证阶段预留 832 MiB，初始化达到 1,958 MiB，限制初始化峰值需另设预算。

这里的负载指标是训练时每步等待下一批数据的时间，也受 CPU 调度影响。每种策略各独立启动四次。三种策略的实测范围交集在 CIFAR-10 为 0.932–0.938 ms，在 CIFAR-100 为 0.703–0.715 ms。以交集中点为目标，容差约 10%，每种策略匹配三次运行。重采样票数反映选择对这几次观测的敏感程度，不能当作在新机器上的成功概率。

```bash
python -m tools.plan_training_energy c*-saved-*.json c*-replay-*.json c*-graph_sgd-*.json \
  --match dataset=cifar100 --match collation=native_pinned \
  --expected-steps 48 --expected-validations 1 \
  --target-load-ms 0.70911 --load-tolerance-ms 0.07091
```

第一次先省略最后两个负载参数，在自己的机器上查看 `load.common_range_ms`。Python 的 `snngrow.training.plan_training_energy` 支持 `target_load_ms` 和 `load_tolerance_ms`。每个候选都需要至少两次实测覆盖目标。取中位数时匹配等量运行，检查硬预算时保留窗口内**全部**记录。调度器拒绝超范围外推，核对检查点、输入与加载实现。追加 `--validation-budget-mib 900` 可复现显存限制。这里的验证只覆盖 512 或 256 张图像。

</details>

<details>
<summary>P12.10 训练与验证预算</summary>

### 加上验证以后，哪种策略符合预算？

![含一次验证的能耗、活跃时间以及分阶段显存峰值](docs/research/validation-budget-zh.svg)

训练 48 步并验证 8 批，两套网络默认都选**保存激活**。把验证显存上限设为 900 MiB 后，两套都选**重算**。CIFAR-10 上图捕获加 SGD 在验证阶段预留 1,346 MiB，初始化却达到 3,208 MiB。要约束这个峰值，还需单独设置初始化预算。

```bash
python -m tools.plan_training_energy c*-saved-*.json c*-replay-*.json c*-graph_sgd-*.json \
  --match dataset=cifar100 --match batch=32 --expected-steps 48 \
  --expected-validations 1 --validation-budget-mib 900 --output plan.json
```

Python 接口 `snngrow.training.plan_training_energy` 新增 `expected_validations`（默认 0）和 `validation_budget_mib`。每次验证都按实测的一整段计费，可查 `validation_window.full_split` 判断是否覆盖完整验证集。每次独立运行内先合计一次初始化、按步折算的训练和验证，再跨运行取中位数。绝对预算按观测最大值检查。`pareto` 列出在能耗、活跃时间、总用时和预留显存峰值四项上没有被其他可行策略全面超越的选择。`energy_overlap` 标记与所选方案能耗区间重叠的策略，例如未加上限时 CIFAR-100 的保存激活与重算。实测范围不能当成置信区间。

</details>

<details>
<summary>P12.9 只计训练的预算</summary>

### 根据训练预算选择执行方式

![计入图初始化后的训练时间、实测能耗与保留峰值](docs/research/policy-frontier-zh.svg)

48 步训练、默认允许活跃时间慢 3% 时，两套网络都选 **saved**。只看每种策略的前两次测量也得到相同选择。第三次验证中，saved 在 CIFAR-10 和 CIFAR-100 分别用电 1,700 J 和 835 J。CIFAR-10 训练保留显存限制为 900 MiB 时改选重算。CIFAR-100 限制 875 J 时也选重算，因计入一次图初始化后，重算、捕获 SGD 和保存激活三种策略的能耗最大值分别约为 872、883 和 916 J。假设每步成本不变，**外推至 512 步**，CIFAR-100 的默认选择转为捕获 SGD。

```bash
python -m tools.plan_training_energy c*-saved-*.json c*-replay-*.json c*-graph_sgd-*.json \
  --match dataset=cifar100 --match batch=32 --expected-steps 48 \
  --energy-budget-j 875 --output plan.json
```

提供各次独立运行的原始 FP32 报告。调度器按工作负载字段精确匹配并核验检查点及输入哈希，拒绝歧义和混用。先按每个策略的实测或外推最大值检查预算，再从速度足够接近最快可行策略的候选中选择能耗中位数最低者。计算不含验证，能耗和墙钟时间含限载等待。

Python 可从 `snngrow.training` 调用 `plan_training_energy(records, workload={"dataset": "cifar100", "batch": 32}, expected_steps=48, energy_budget_j=875)`，将返回结果的 `plan["options"]` 传给配置匹配的 Trainer。还可指定 `--train-budget-mib`、`--setup-budget-mib`、`--active-budget-s` 和 `--wall-budget-s`。软硬件环境变化后应重新测量。历史最大值无法保证下次一定满足预算。

</details>

<details>
<summary>P12.8 训练图与能耗预算</summary>

### 训练器应该捕获 SGD 吗？

![训练与初始化的能耗、时间和保留显存峰值](docs/research/training-policy-zh.svg)

**这组负载优先用 eager，训练期间显存紧张时再考虑图模式。** 每种策略用前两次实测选出 eager，留出的第三次独立验证中，计入初始化后，eager 训练消耗 **4.60 kJ**，图模式含 SGD 为 **4.81 kJ**。后者把训练保留峰值从 1,960 降至 1,152 MiB，但初始化达到 3,312 MiB。只限制训练期 1,500 MiB 会选图，只限制初始化 2,500 MiB 会选 eager。两项同时限制则两者都不可用。

<details>
<summary>从实测能耗生成训练配置</summary>

使用上方整网基准的 FP32 原始报告。两种策略独立启动次数相同，各至少两次。调度器检查检查点摘要、输入、完整批次和测量配置。按每次运行单独计入一次图初始化，以两个阶段的显存限制筛选，再从活跃时间比最快可行方案慢 3% 以内的策略中选能耗中位数最低者。计算不含验证，长任务外推假设每步成本不变。

```bash
python -m tools.plan_training_energy saved-*.json graph_sgd-*.json \
  --expected-steps 128 --max-slowdown .03 --output plan.json
```

```python
import json
from pathlib import Path
from snngrow.training import Trainer

plan = json.loads(Path("plan.json").read_text(encoding="utf-8"))
print(plan["chosen"], plan["measured_workload"])
trainer = Trainer(model="sew_resnet18", device="cuda", amp="off", data="./data",
                  bn_mode="torch", add_backend="ordered", batch_size=64,
                  steps=4, val_size=5000, **plan["options"])
```

用 `--train-budget-mib` 和 `--setup-budget-mib` 分别限制两阶段显存。也可把同一组记录传给 `snngrow.training.plan_training_energy`。仅对相同工作负载复用配置。示例只配置执行策略，不加载检查点，也不预留显存。更换模型、硬件或限载方式后需重新测量。

</details>

</details>

<details>
<summary>P12.7 训练图初始化</summary>

### 把 SGD 留到最后录制，能省下什么？

![训练图准备时间、整卡能耗与新增分配峰值](docs/research/graph-startup-zh.svg)

梯度连续时，搜索图池方案后只为选中的地址录制一次 SGD，并推迟分配缺失的动量缓冲区。梯度不连续时，仍在每次试验中记录布局复制成本。显存充足时，首次捕获可跳过进程级 Python 垃圾回收。

全宽 SEW-ResNet18 开启激活重算后，SGD 录制次数从 **8 降至 1**。冷启动中位数从 **539 降至 455 毫秒**，新增分配峰值从 **325 降至 282 MiB**。图私有池仍为 266 MiB。复用分配计划重新建图从 229 降至 192 毫秒。固定批次重放约 829 张/秒，能耗从每张 425 变为 428 mJ。

<details>
<summary>复现捕获实验</summary>

同一张 RTX 3090 上与 `d0b7e64` 交替测量三对，固定上版算子以分离图调度变化。合成脉冲发放率 40%，T=2，N=64，FP32、torch BN、带动量的 SGD。先做三次更新等价性检查，再计时十次重放。冷启动能耗中位数从 139 降至 104 J。每个窗口不足一秒，能耗仅供参考。上方整网训练对照使用 T=4 并保留激活。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.probe_training_pool --batch-size 64 \
  --replays 10 --device-index 0
```

</details>

</details>

<details>
<summary>P11.15 权重梯度优化与训练对照</summary>

### 权重梯度加速后，整网训练会更快吗？

![训练吞吐、每张训练能耗与 PyTorch 显存保留峰值](docs/research/backward-energy-zh.svg)

新版让两个输出通道的最多三个相邻卷积位置共用一次脉冲位判断，保留各位置内部的 FP32 累加次序。12 组单路 3×3 卷积中，权重梯度耗时降幅中位数为 **32×32 下降 6.1%，16×16 下降 5.2%**。梯度均与上版逐位一致，相对 cuDNN 的最大绝对差为 6.62×10⁻⁵。总帧数 128 和 256，步长 1，发放率 1%、6%、80%，CUDA Event 交替测量 19 轮。

在 SEW-ResNet18 上，eager 反向吞吐提高 **0.9%**，活跃训练吞吐下降 **1.7%**，每张训练能耗上升 **1.8%**。SpikingJelly CuPy 的训练吞吐最高、纯训练能耗最低。计入验证后，位打包 eager 能耗中位数低于 CuPy。捕获 SGD 可减少训练阶段的显存保留量，峰值出现在初始化阶段。

| 实现 | 活跃训练（张/秒） | 反向（张/秒） | 保留峰值（MiB） | 训练及验证（kJ） | 验证 top-1 |
|:--|--:|--:|--:|--:|--:|
| PyTorch | 738 | 1265 | 3290 | 5.378 | 78.03% |
| SpikingJelly torch | 720 | 1186 | 3774 | 5.869 | 77.83% |
| SpikingJelly CuPy | 1000 | 1884 | 3054 | 5.257 | 77.44% |
| 59b75e4 · eager | 978 | 1624 | 1960 | 5.015 | 77.44% |
| SNNGrow · eager | 962 | 1638 | 1960 | 5.071 | 78.32% |
| 59b75e4 · graph + SGD | 954 | — | 1184 | 4.903 | 78.03% |
| SNNGrow · graph + SGD | 939 | — | 1148 | 5.094 | 77.54% |

<details>
<summary>测量边界、图初始化与复现</summary>

各项独立取三次启动的中位数。同一张 RTX 3090、CIFAR-10 第 95 轮检查点，种子 2026，T=4，FP32、关闭 TF32。每次进行 128 次更新，训练 8,192 张，验证 1,024 张。21 次运行的输入和标签哈希均一致。三次短测使用相同种子，用于比较执行效率，不能判断长期收敛。测试顺序和温度可能影响小幅差异，采样最高温度 65°C。

活跃时间包含加载、编码、传输、输入校验和指标统计。NVML 整卡能耗含 40% 占空比下的等待。表格排除预热、阶段间降温及初始化。新版训练图初始化中位数为 522 毫秒、113 焦耳。先计入各次初始化再取中位数，总能耗为 5.205 kJ。两个版本捕获阶段的 PyTorch 保留峰值均为 **3,312 MiB**。训练期间图模式的保留峰值从 1,184 降至 1,148 MiB。图将前向、反向和更新合并执行，无法单独计时反向。

每种方法（`torch`、`sj_torch`、`sj_cupy`、`saved`、`graph_sgd`）各用独立进程及新文件名，重复三次。每轮将各方法的一份结果交给 `python -m tools.summarize_training_energy` 汇总。上版位打包对照在 `59b75e4` 上加入了相同的显存记录。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 128 \
  --eval-batches 16 --methods saved --output saved-a.json
```

</details>

</details>

<details>
<summary>P11.14 整轮训练图实测</summary>

### 捕获 SGD 能让整轮训练更快吗？

![训练吞吐、限载后的实际吞吐和计入验证的整卡能耗](docs/research/training-graph-energy-zh.svg)

这次 CIFAR-10 实测中，**eager 比捕获 SGD 的图更快**。相对上一版位打包实现，新版 eager 的反向吞吐提高 **2.2%**，活跃训练吞吐下降 0.8%。SpikingJelly CuPy 的吞吐最高，能耗最低。图回放比新版 eager 少用 0.20 kJ，计入初始化后只少 0.10 kJ。每种实现只跑一次，无法据此判断稳定的能耗或准确率优势。

| 实现 | 活跃训练（张/秒） | 反向（张/秒） | 分配峰值（MiB） | 训练及验证（kJ） | 验证 top-1 |
|:--|--:|--:|--:|--:|--:|
| PyTorch | 750 | 1263 | 2829 | 28.19 | 79.12% |
| SpikingJelly torch | 716 | 1186 | 3279 | 30.94 | 78.82% |
| SpikingJelly CuPy | 998 | 1884 | 2966 | 27.45 | 78.66% |
| SNNGrow · 14ad843 | 964 | 1584 | 1398 | 27.95 | 78.64% |
| SNNGrow · eager | 956 | 1619 | 1398 | 27.89 | 78.90% |
| SNNGrow · graph + SGD | 939 | — | 372 | 27.69 | 78.80% |

<details>
<summary>训练图显存、计时边界与复现</summary>

**训练图显存需结合两项读数判断。** 表中是训练阶段 PyTorch 活跃分配峰值，不含捕获过程，图池还会保留显存用于复用。按约一秒一次的整卡采样，相对空闲时可用显存，**训练图最多减少 2,288 MiB，eager 减少 2,292 MiB**。采样可能遗漏瞬时峰值，单看 372 MiB 会高估节省量。

各组从同一个 SEW-ResNet18 ADD 检查点（第 95 轮，种子 2026）开始微调一轮。独立初始化 SGD，动量 0.9，权重衰减 0.0005。训练和验证脉冲哈希均一致。FP32、关闭 TF32，T=4、N=64。训练图回放 703 步，最后 8 个样本和验证用 eager。图模式下合并计时的 CUDA 训练步为 1,095 张/秒，无法独立计时反向。

活跃吞吐包含加载、编码、传输、输入校验、指标统计和参数更新，排除主动限载等待。NVML 整卡能耗包含限载等待及验证，排除预热、阶段间降温和初始化。图初始化另需 **0.509 秒、105.8 焦耳**，加上这部分共 **27.79 kJ**。六次运行的采样最高温度为 66°C。每次运行使用新输出文件，上版位打包数据来自 `14ad843` 的 `saved`。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend ordered --epochs 1 --duty .40 --lr .001 --output graph.json \
  --methods torch sj_cupy sj_torch saved graph_sgd
python -m tools.summarize_training_energy graph.json --output totals.json
```

</details>

</details>

<details>
<summary>此前的单轮与连续两轮评测</summary>

### SEW-ResNet18 连续两轮微调

![两轮训练的有效吞吐、反向吞吐和含验证的整卡能耗](docs/research/two-epochs-zh.svg)

在 **CIFAR-10** 上，位打包网络扣除主动限载后的训练吞吐为 **927 张/秒**，两轮训练和验证共消耗 **52.87 kJ**。对比 PyTorch，训练吞吐提高 21.1%，能耗降低 15.6%，PyTorch 分配器的训练峰值降低 50.6%。SpikingJelly CuPy 以 971 张/秒、51.67 kJ 领先。SNNGrow 比 CuPy 多用 2.3% 能量，反向吞吐低 16.3%。本次相对上版，反向吞吐提高 1.85%，总能耗降低 1.56%。

<details>
<summary>分轮能耗、验证准确率和复现步骤</summary>

各组均从种子 2026、第 95 轮的同一检查点开始，重新初始化 SGD。每轮训练 45,000 张增强图像、验证 5,000 张。这里观察连续微调表现，前面的 6 次 100 轮训练另报最终测试准确率。旧版取 `90c2c11`，两个位打包版本都保存激活并使用有序 ADD。

| 后端 | 含限载训练吞吐（张/秒） | 训练峰值 MiB | 第 1 / 2 轮 kJ | 第 1 / 2 轮验证准确率 % |
|:--|--:|--:|--:|--:|
| PyTorch | 344 | 2829 | 31.02 / 31.64 | 78.84 / 78.08 |
| SpikingJelly torch | 323 | 3279 | 30.93 / 31.11 | 78.78 / 78.42 |
| SpikingJelly CuPy | 436 | 2966 | 26.01 / 25.66 | 78.60 / 78.62 |
| SNNGrow · 上版 | 415 | 1398 | 26.84 / 26.86 | 78.78 / 78.06 |
| SNNGrow · 新版 | 416 | 1398 | 26.39 / 26.48 | 78.68 / 78.44 |

各后端依次运行在同一张 RTX 3090 上，使用 FP32、IF、T=4、批量 64、原生 BN、发放率编码，关闭 TF32。每组共 1,408 次 SGD 更新，学习率 0.001、动量 0.9、权重衰减 0.0005。逐轮核对训练和验证的脉冲及标签哈希，全部一致。各后端独立更新参数。每组只运行一次，不能据此判断长期收敛优势。另做了前三步更新复测，启用确定性 cuDNN 后，新旧位打包版本的梯度、参数及 BN 缓冲区逐位相同。使用默认算法时，即便重复同一版本，梯度的末位也可能不同。排查时可在训练器使用 `--deterministic-cudnn`。

有效训练时间包括取数、传输、编码、校验、稠密路径解包、前向、损失、反向、SGD 和指标统计。表中吞吐还计入目标占空比 45% 的主动间隔。反向用 CUDA Event 单独计时。整卡能耗取 NVML 累计计数器差值，包括训练、验证和阶段内限载，排除准备、预热、阶段间降温与写文件。训练峰值不含 CuPy 独立分配的显存。这组训练的最高采样温度为 69°C。

请选择空闲且 CUDA 与 NVML 编号一致的设备。也可将分次运行的多个 JSON 一起传给汇总工具，它会校验配置和输入哈希，按总样本数和总时间计算吞吐。起始权重及物理设备需单独核对。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend ordered --epochs 2 --duty .45 --lr .001 --output two-epochs.json \
  --methods torch sj_cupy sj_torch saved
python -m tools.summarize_training_energy two-epochs.json --output pooled.json
```

</details>

<details>
<summary>此前的 CIFAR-10、CIFAR-100 单轮能耗对照</summary>

### 从第一批训练到整轮验证

![逐后端整轮能耗、训练和反向吞吐](docs/research/training-energy.svg)

**CIFAR-100 · RTX 4090**　保存激活的 SNNGrow 每轮消耗 **18.42 kJ**，PyTorch 为 28.47 kJ，SpikingJelly torch 和 CuPy 为 30.29 与 25.42 kJ。选择卷积重算后，训练峰值从 1,875 降至 **721 MiB**，每轮能耗升至 19.57 kJ，反向吞吐从 2,175 降至 1,907 张/秒。两条位打包路径的验证 top-1 均为 50.34%。

**CIFAR-10 · RTX 3090**　保存激活的 SNNGrow 为 **27.36 kJ/轮**，PyTorch 为 28.27 kJ/轮。本次记录的整轮节能幅度为 3.2%，两者反向吞吐分别为 1558 和 1264 张/秒。SpikingJelly CuPy 反向最快（1,881 张/秒）。它在训练阶段消耗 26.29 kJ，低于位打包的 26.53 kJ。计入验证后，CuPy 为 27.71 kJ，和位打包的差距仅 0.34 kJ。每个数据集的所有后端在同一张卡上测试。排除了因温度或并发进程检查而中止的测量。请在同一数据集内比较。

<details>
<summary>训练协议、能耗边界和复现命令</summary>

每行是一轮完整的微调和验证。按数据集分别从种子 2026 的第 95 和 99 轮检查点出发，重建 SGD，学习率 0.001，动量 0.9，权重衰减 0.0005。训练 45,000 张，共 704 次更新，含最后 8 张的尾批，再验证 5,000 张。各后端的脉冲载荷和标签哈希一致。各自独立更新，原生后端的参数可能逐步分歧。各行各跑一次，不能从这里推算 100 轮的总能耗。

每格依次为包含限载等待的训练吞吐（张/秒）、训练峰值（MiB）和轮末验证 top-1（%）。验证集仅用于比较本轮输出，完整测试集结果见上文。

| 后端 | CIFAR-10 · RTX 3090 | CIFAR-100 · RTX 4090 |
|---|---:|---:|
| PyTorch | 306 / 2829 / 79.16 | 422 / 3200 / 50.08 |
| SJ torch | 296 / 3279 / 78.84 | 368 / 3600 / 51.00 |
| SJ CuPy | 398 / 2966 / 78.76 | 455 / 3197 / 49.92 |
| SNNGrow 保存 | 391 / 1398 / 78.80 | 580 / 1875 / 50.34 |
| SNNGrow 重算 | — | 543 / 721 / 50.34 |

- 训练与验证使用 eager、FP32、T=4、N=64，关闭 TF32。训练吞吐含数据迭代和增强、主机传输、速率编码、输入校验、参考后端解包、前向、交叉熵、反向、SGD、同步及指标计算，扣除主动降温。反向一列只计 CUDA Event 包围的 `loss.backward()`。
- 能耗为训练与验证两个阶段的 NVML 整卡累计能量差之和，含静态功耗与阶段内降温，不含模型准备、热身、阶段间休息和文件写入。训练实际运行占比分别为 41.9–41.9% 和 52.4–54.8%，图中各测量的最高采样温度 73°C。显存取 PyTorch 分配器的训练峰值，CuPy 独立分配另计。
- 下面命令以 CIFAR-100 为例。CIFAR-10 改用对应检查点、`--add-backend ordered --duty .42`，去掉 `replay`。运行前确认 CUDA 和 NVML 编号指向同一块空闲设备。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c100/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend auto --epochs 1 --duty .55 --lr .001 --output epoch.json \
  --methods torch sj_torch sj_cupy saved replay
```

</details>

</details>

</details>

<a id="power"></a>

### 固定形状推理的吞吐与每张能耗

![RTX 4090 上四种后端的常规推理、CUDA Graph 吞吐与整卡能耗](docs/research/network-energy.svg)

**CIFAR-10** 的位打包图在捕获前实测 10 层，其中 8 层选用有序累加。吞吐从 8,325 提至 **9,232 张/秒**，每张从 65.2 降至 **59.4 mJ**。同组 PyTorch 图为 103.6 mJ，SpikingJelly torch 图为 95.5 mJ。**CIFAR-100** 使用普通残差，默认位打包图为 **56.2 mJ/张**。这两组样本的分类结果均与 PyTorch 一致，原生后端间的 logits 仍有差异。

<details>
<summary>复现限载推理，或在自己的 SEW-ADD 模型上选择卷积路径</summary>

每个模型使用种子 2026 的最佳检查点。分别取验证集前 8 和 7 批，每批 32 张，T=4，FP32，关闭 TF32。每批按轮换顺序对各后端测量至少 1.2 秒。图中为各窗口中位数。速度按执行和同步时间计算，NVML 总能耗包含降温间隔和静态功耗，运行占比约三分之一。最高采样温度 58°C。每批重复计时，仅评分一次。完整测试集准确率见上表。

计时含神经元重置，图重放含输入复制及输出克隆。排除数据读取、主机传输、编码、解包、打分、选路与捕获。CuPy 的临时分配可能在 PyTorch 图池之外，因此只测常规执行。仅在 PLIF 上观察到 CuPy 自定义神经元内核，IF 只确认了后端配置。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_cifar_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 32 --max-eval-batches 8 \
  --torch-graphs --output inference.json
```

将下面的 `model` 换成已加载权重的模型，`example` 和 `batch` 为同形状、同设备的 `PackedSpikes`。在同一 CUDA 流上调用。更换权重、形状或流后重新构建。

```python
from snngrow.experimental import PackedInference

runner = PackedInference(model.eval(), example, tune_add=True)
logits = runner(batch)
print(runner.add_profile)
```

可在 `tune_add=True` 时传入 `guard_samples=[low, high]`，让同形状的多个打包样本参与校准。`runner.add_profile` 会记录每层有两路以上同时发放的位置占比。候选须在所有样本上保持电流逐位相同，延迟中位数的平均值降低超过 3%，最大重叠样本的回退不超过 3%，其他样本不超过 10%。训练时 `model.calibrate_(example, guard_samples=[low, high], numeric_policy="exact")` 也采用此规则。仅在 `auto` 且没有预设推理方案时选路，重放时不测密度。

一次 CIFAR-10 对照以三批各 32 张校准，另用 256 张验证，预测 logits 与默认图一致。默认图、单批选路和三批选路分别为 7,939、8,909 和 8,893 张/秒。额外样本用于排除回退，本次没有进一步提速。

</details>

<a id="partial"></a>

### 有序双路卷积距离 cuDNN 还有多远？

![双路卷积在不同发放率与重叠模式下的延迟](docs/research/dual-stream-rate-zh.svg)

两路独立发放、**发放率 80%**、128 帧时，位打包前向耗时中位数从 728.7 降至 **706.5 微秒**。三个种子的配对降幅为 3.06%–3.40%。预求和的 cuDNN 耗时 331.7 微秒。**发放率 0.1%** 时，同一内核从 501.7 降至 123.6 微秒，速度为该稠密对照的 2.44 倍。新版可在两路活动不同时跳过空通道，同时发放的位置仍按原顺序执行两次 FP32 加法。

![双路卷积前向的整卡能耗与活跃耗时](docs/research/dual-stream-energy-zh.svg)

80% 发放率时，单次能耗中位数从 380.7 降至 362.5 mJ，下降 **4.8%**。两组范围有重叠（353.5–397.9、358.2–395.1 mJ）。新版仍耗费预求和 cuDNN 的 1.83 倍能量。即使计入两路浮点输入求和，也要用 1.44 倍。较低的平均功率未能抵消较长的计算时间。

<details>
<summary>为什么仅减少输入传输量可能不足以缩小差距？</summary>

本次 SM86 编译结果中，高密度路径每处理四个通道的热循环有 2,604 条指令，其中 2,304 条是带谓词的 FP32 加法。128 帧下，完整分块共有约 96.6 亿个潜在加法位置。这提示加法指令吞吐可能限制性能。静态指令统计无法直接确认硬件瓶颈。把连续两次相加折成乘法可能改变舍入结果，继而改变脉冲。

24 组配对与上版位打包输出完全一致，与预求和 cuDNN 的最大绝对差为 8.11×10⁻⁶。64 帧下三个 80% 种子中有一个回退 3.2%。128 帧共享 12/16 个通道也略慢。共享行实验共用 24/32 行。3×3 卷积，步长 1，输入输出各 64 通道，FP32、关闭 TF32。每个种子按 CUDA Event 交替测量 23 轮。独立 80% 取 919、1919、2919，其他取 919。配对测试用 `--baseline` 指向可信、ABI 兼容的 `59b75e4` 扩展，仅延迟测试再加 `--baseline-ordered`。单独的整卡实验使用种子 914，NVML 限载测八轮。

```bash
python -m tools.benchmark_cifar_tiles --dual-only --ordered --batches 64 128 \
  --rate .8 --seed 919 --repeats 23 --inner 3 --output dual.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 2 --include-merge --batches 128 --rate .8 --pairs 8 \
  --duty .36 --seconds 1 --output dual-energy.json
```

</details>

<a id="results-933"></a>

## P9.33 · IF 直接输出通道位流

**权重反传主内核的全局加载扇区减少约 48%（单路）和 43%（双路）。** 在 32×32 的测试中，新路径让一份输出梯度服务于 16 个输入通道。双路需要多执行约 38% 的 warp 指令来解码计数，所以保留为可选策略。两台服务器的 GPU 在本轮测量期间都有其他任务。下面报告硬件计数和数值验证结果，尚无空闲卡数据证明已超过 cuDNN channels-last 或降低了训练能耗。

![三种位流路径的全局加载、warp 指令和 Tensor 管线活跃度](docs/research/tc933-profile-zh.svg)

- **归约与解码**　两个输出片段轮流使用一块 6 KiB 共享内存，原来共需 12 KiB。保留四个 warp 的 FP32 归约顺序。空间位流的单路解码省去进位处理，多路将三次水平采样共用的位移提到循环外。
- **跨层布局**　标准 SEW-ADD 块的第一个 IF 直接把同一像素的 16 个通道写入一个 16 位字。第二个 3×3 卷积的前向和反传共用它，不必保留第二份空间掩码。每个有效位置仍为 1 bit，零边界另占空间。步长 1 的 ADD 卷积可让权重反传直接读取低位和进位，精确保留最多三路重叠。公开 `PackedSpikes` 格式不变。
- **矩阵运算**　CUTLASS MMA 在寄存器中使用 FP16/BF16 片段并按 FP32 累加，1×1 投影的输入梯度继续用 cuBLAS GemmEx。通道路径的权重反传每个 warp 计算 16 个输出与 16 个输入通道，空间路径为 32×8。

<a id="channel-933"></a>

### 整网更新是否一致？

![单份通道位流如何服务两次计算及其显存代价](docs/research/tc933-layout-zh.svg)

CIFAR-10 SEW-ResNet18 ADD 的三个种子（2026、2027、2028）分别从第 100 轮检查点取一个训练批次，批量 32，四时间步。FP16 和 BF16 共六组，逐组比较本版空间路径与通道路径，二者都开启 AMP 舍入对齐。**首步 logits、损失、62 个参数梯度、60 个缓冲区和更新后的参数一致**，各自的 CUDA Graph 首次更新也通过 eager 对照。图捕获分配峰值增量从 507.3 增至 511.5 MiB，增加约 4.2 MiB。测试只覆盖首步。[整网记录](docs/research/tc933-network.csv)

另外，每组取两个训练批次做独立前向对照，不更新参数。两条位打包路径在 20 个 IF 节点的 943,718,400 次判定中记录到 **0 位差异**，logits 逐位一致。直接写通道位流时，IF 主内核的 warp 指令数比原 IF 与转置两个内核之和减少约 53%，此项计数不含零边界初始化和分配。[逐组脉冲对照](docs/research/tc933-events.csv) · [IF 计数](docs/research/tc933-if.csv)

24 组 3×3 权重反传结果与 P9.32 二进制逐位一致，其中 12 组步长 1 的形状还验证了通道路径。步长 2 使用空间路径，CSV 中通道结果留空。[分形状校验](docs/research/tc933-dw.csv) · [Nsight Compute 计数](docs/research/tc933-profile.csv)

<details>
<summary>开启原生通道布局与复测</summary>

使用 `native_channels=True` 时需同时启用 `match_amp=True`，沿用下节的标准 IF 和原生 BN 限制。在隐层边界注册模块钩子会让该连接保留常规位流。以下示例检查实际选中的路径。

```python
import torch
from snngrow.experimental import PackedResNet, PackedSpikes, packed_tensor_cores

model = PackedResNet(sew="ADD", small_stem=True, num_classes=10,
                     backend="cuda", add_backend="ordered", bn_mode="torch",
                     memory_efficient=False, device="cuda").train()
spikes = PackedSpikes.from_bool(torch.rand(4, 2, 3, 32, 32, device="cuda") < .25)
with packed_tensor_cores(reuse_tiles=True, match_amp=True, native_channels=True) as calls:
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        seq = model(spikes, return_sequence=True)
    loss = seq.float().mean(0).square().mean()
loss.backward()
assert calls["channel_forwards"] == calls["channel_dweights"] == 6
assert calls["counted_dweights"] == calls["layout_reuses"] == 3
```

空闲卡复测时，设置 `CHECKPOINT`、`DATA`，可选的 `P932_EXTENSION` 应指向自行从 `5a720eb` 构建且 ABI 相同的可信扩展绝对路径。加载扩展会执行原生代码。未准备旧二进制时去掉 `--previous`。若使用其他物理卡，同时修改 `CUDA_VISIBLE_DEVICES` 并为三条命令指定相同的 `--device-index`。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_tc_channel --previous "$P932_EXTENSION" --output dw.json
for dtype in fp16 bf16
do
  python -m tools.probe_tc_threshold --resume "$CHECKPOINT" --data "$DATA" \
    --dtype "$dtype" --compare-channels --batches 1 --output "events-$dtype.json"
  python -m tools.benchmark_sew_tensorcore --resume "$CHECKPOINT" --data "$DATA" \
    --dtype "$dtype" --compare-channels --steps 8 --windows 4 --chunk 2 --duty .15 \
    --output "train-$dtype.json"
done
```

单层工具比较预先准备好的 NCHW、channels-last 和位打包输入。整网工具比较原生 PyTorch AMP、对齐舍入的空间与通道路径，分别报告执行吞吐、含散热间隔的吞吐、分配峰值和 NVML 整卡能耗。上图为共享 RTX 3090 上的 Nsight Compute 2022.2 诊断，3×3、步长 1、128 帧、64 进出通道、独立 80% 发放。使用原时钟和缓存，每种精度、每条路径各一次，仅分析主内核，不含分段合并。加载扇区数来自 L1/TEX，不能直接换算成显存流量或焦耳。

</details>

<a id="results-932"></a>

## P9.32 · 复用位打包卷积窗口，对齐混合精度放电

**最明显的整网收益是显存。** 在 CIFAR-10 的 SEW-ResNet18 ADD 上，按 PyTorch AMP 的位置舍入，CUDA Graph 捕获时的峰值分配增量从原生 AMP 的 **801.9 MiB 降到 507.3 MiB**。三个检查点的首批脉冲和 logits 都与原生 AMP 一致，梯度仍有差异。高发放率权重反传已接近包含布局转换的 cuDNN，预先采用 channels-last 的 cuDNN 仍更快。

![权重反传相对上一版的加速比和两种 cuDNN 布局的内核时间](docs/research/tc932-dw-zh.svg)

**为什么能加速？** 每个 warp 把同一组三个水平卷积位置的脉冲片段用于 32 个输出通道，原来只用于 16 个。CUTLASS MMA 的输入片段在寄存器里生成，FP32 分段累加的顺序保持不变。RTX 4060 Laptop 上与 P9.31 二进制交错测试，24 组权重梯度逐位一致，耗时比的中位数为 **1.32×**。这是单算子开发测试，运行中频率可能变化。[24 组原始中位数](docs/research/tc932-dw.csv)

在 RTX 3090 上，Nsight Compute 记录了 128 帧、64 进出通道、32×32、步长 1、两路独立 80% 发放的 3×3 权重反传。FP16 和 BF16 的主内核均执行 236 万条 Tensor Core 指令。每次执行的 warp 指令总数由 1.00 亿降到 5,331 万，全局加载扇区减少约 16%。每线程寄存器从 39 增至 55，每块共享内存由 6 增至 12 KiB，活跃 warp 占比从约 83% 降至 45%。FP16 的矩阵运算主内核仍需 266 µs，cuDNN 只需 184 µs，后者从 NCHW 转换输入和梯度另需约 84 µs。下一步值得减少解码指令和共享内存归约开销。[硬件计数](docs/research/tc932-profile.csv) · [逐内核耗时](docs/research/tc932-cudnn.csv)

<a id="amp-932"></a>

### 两个独立开关

- `reuse_tiles=True` 让 SEW-ADD 降采样的 3×3 主支路和 1×1 捷径共用一次通道重排。每路脉冲仍占 1 bit，两到三路的和按 16 个通道存为低位和进位，重叠次数完整保留。临时位面只在本次前向的两次消费之间存在，反向保存原始位流。1×1 输入梯度用 cuBLAS GemmEx。
- `match_amp=True` 将突触电流在原生 BatchNorm 之前舍入，并按 FP16 或 BF16 逐步更新 IF 膜电位。CUDA 用 warp ballot 直接写出位流。默认保留原 FP32 路径。使用标准 IF、阈值 1、复位 0、α=4、零初态和可导复位，关闭重算、缓存和 IF-BN 反向融合。此模式也会返回低精度末电位。

```python
import torch
from snngrow.experimental import PackedResNet, PackedSpikes, packed_tensor_cores

model = PackedResNet(sew="ADD", small_stem=True, num_classes=10,
                     backend="cuda", add_backend="ordered", bn_mode="torch",
                     memory_efficient=False, device="cuda").train()
spikes = PackedSpikes.from_bool(torch.rand(4, 2, 3, 32, 32, device="cuda") < .25)
with packed_tensor_cores(reuse_tiles=True, match_amp=True) as calls:
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        seq = model(spikes, return_sequence=True)
    loss = seq.float().mean(0).square().mean()
loss.backward()
assert calls["layout_reuses"] == 3
```

![同一组样本在 20 个 IF 层上的发放差异和梯度误差](docs/research/tc932-amp-zh.svg)

三个种子 2026、2027、2028 各取第 100 轮检查点的一个训练批次，批量 32，四时间步。每种精度共比较 235,929,600 次判定。仅复用布局时 FP16、BF16 分别有 940,492 和 1,689,342 位不同，最早出现在输入层。再对齐舍入后两者都降为 0，预测差异都从 10/96 降到 0/96。62 组参数首步梯度相对 L2 中位数分别从 0.567、0.672 降至 **0.000387、0.00491**。残差梯度仍按 FP32 合并，权重梯度的归约及写回精度也与原生 AMP 不同。该结果只覆盖所测批次，不能保证新样本或后续训练步一致。[发放汇总](docs/research/tc932-events.csv) · [分层和分时间步](docs/research/tc932-cells.csv) · [梯度和预测](docs/research/tc932-grad.csv)

<a id="train-932"></a>

### 整网更新与共享 GPU 能耗

![共享 GPU 上四种训练路径的吞吐、显存和整卡能耗范围](docs/research/tc932-train-zh.svg)

对齐路径和 PyTorch 的执行时吞吐中位数分别为 FP16 **747 / 723**、BF16 **724 / 694 张/秒**。仅增加位面复用时，FP16 从 758 变为 756，BF16 从 758 变为 783 张/秒。各轮范围有重叠，尚未证明稳定提速。首步吻合也没有延续为相同的训练轨迹，8 步平均损失在 BF16 下分别为 0.3567 和 0.3666。

每窗运行四组两步更新，中间三次各暂停 0.45 秒散热。计入暂停后，对齐路径的 FP16、BF16 吞吐分别约为 151 和 150 张/秒。NVML 整卡累计能耗包含间隔和另外四个计算进程，按本任务处理的图片归一。对齐路径和 PyTorch 分别为 FP16 **1,705 / 1,673**、BF16 **1,714.5 / 1,709.8 mJ/张**。这些是共享负载读数，无法从中分离单个模型的能耗。正式窗口最高采样温度为 69°C。触及 70°C 而中止的试跑均未计入。[逐窗口吞吐、显存与能耗](docs/research/tc932-shared.csv)

<details>
<summary>计量范围与独占 GPU 复测命令</summary>

Linux RTX 3090，PyTorch 2.7.1+cu118，CUDA Toolkit 11.7。使用种子 2026 的第 100 轮检查点，每个窗口重置模型与动量，循环轮换路径顺序，重放相同的 8 批编码输入。CUDA Graph 包含前向、交叉熵、反向与 SGD。FP16 的损失缩放为 32，BF16 为 1。逐路径验证捕获后的首次更新与 eager 一致。内存取相对本路径模型加载前的 PyTorch 峰值分配增量。Nsight Compute 2022.2 使用原时钟和缓存，每条算子路径采一次，图中为各内核耗时之和，排除输入准备和主机开销。在该形状上，相对 cuDNN 的 FP16、BF16 误差分别为 0.000202、0.00164。

公开计量工具要求单张空闲 GPU。设置 `CHECKPOINT` 和 `DATA` 指向可信的完整训练检查点及 CIFAR 目录。`P931_EXTENSION` 是自己用相同 ABI 从 `84314d6` 构建的扩展绝对路径，加载时会执行原生代码。独占复测额外包含门控基线，使用工具默认计量尾窗，与共享卡测量条件不同。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_tc_dw --previous "$P931_EXTENSION" --output dw.json
for dtype in fp16 bf16
do
  python -m tools.probe_tc_threshold --resume "$CHECKPOINT" --data "$DATA" \
    --dtype "$dtype" --batches 1 --output "events-$dtype.json"
  python -m tools.benchmark_sew_tensorcore --resume "$CHECKPOINT" --data "$DATA" \
    --dtype "$dtype" --compare-policies --steps 8 --windows 4 --output "train-$dtype.json"
done
```

</details>

<a id="results-931"></a>

## P9.31 · 用 Tensor Core 计算位打包卷积

**与原位打包门控路径相比，新内核将 FP16 训练吞吐提高了 35%，BF16 提高了 34%。** 原生 PyTorch AMP 的吞吐更高，实测整卡能耗更低。位打包路径在 CUDA Graph 捕获时的分配峰值增量低约 6.5%。本轮为 RTX 4060 Laptop 短测，两种精度在同一张卡上分别对照。

![位打包训练吞吐、能耗与显存](docs/research/sew-tc-train-zh.svg)

[训练数据](docs/research/sew-tc-train.csv) · [首步梯度对照](docs/research/sew-tc-grad.csv)

**脉冲如何进入 Tensor Core？** 每路脉冲仍按每个事件 1 bit 存储。线程束将位从空间方向转为通道方向，双路和三路使用两个位面保存 0 到 3 的精确计数。只有送入 CUTLASS 16×8×16 矩阵乘累加（MMA）的寄存器片段才展开为 FP16 或 BF16。Tensor Core 执行数值乘累加，原有条件加法路径仍可选。位打包内核不生成整张浮点脉冲图或稠密 im2col 缓冲区。

3×3 前向和权重梯度均使用 FP32 累加。反向直接读取原始位流，复用三个横向卷积位置的窗口，按固定顺序归并部分权重梯度。3×3 输入梯度使用 cuDNN，结果转回 FP32。捷径分支的 1×1 输入梯度用 cuBLAS GemmEx 计算，FP32 累加。新策略会把传入梯度舍入到自动混合精度指定的类型，因此需要显式开启，并配合适当的损失缩放和溢出检查。

<a id="layers-931"></a>

### 哪些场景快于 cuDNN？

![相对两种稠密布局中较快一项的卷积时延](docs/research/sew-tc-layers-zh.svg)

80% 发放率下，位打包前向对比 NCHW 赢了 **9/12** 组，对比 NCHW 与 channels_last 中较快的一种赢了 **5/12** 组。32×32 三路 FP16 投影的前向耗时为 **285 µs**，更快的稠密对照为 **414 µs**。同一层的权重反传仍需 **781 µs**，稠密对照为 **466 µs**。这仍是最大的性能差距。[逐形状时延与误差](docs/research/sew-tc-layers.csv)

**梯度是否一致？** 单层相对原生 AMP 的 L2 相对误差，FP16 低于 0.00030，BF16 低于 0.0024。整网首步中，三个检查点与两种精度组成的六组测试均与位打包门控路径的 logits 一致，两种精度下的最大梯度相对误差分别低于 0.00024 和 0.00192。对比原生 PyTorch AMP，最大梯度相对误差则达到 **0.695 和 0.899**，每批 32 张中有 0–4 个预测发生变化。位打包模型保留 FP32 电流用于归一化，阈值附近的微小差异可能逐层传播，两条路径的训练数值仍有明显区别。

### 使用位打包 MMA

```python
import torch
from snngrow.experimental import PackedConv2d, PackedSpikes, packed_tensor_cores

conv = PackedConv2d(64, 128, 3, stride=2, padding=1, bias=False,
                    device="cuda", backend="cuda")
bits = PackedSpikes.from_bool(torch.rand(8, 64, 32, 32, device="cuda") < .8)
with packed_tensor_cores() as calls, torch.autocast("cuda", dtype=torch.bfloat16):
    current = conv(bits)
current.square().mean().backward()
assert calls["forward"] == calls["dweight"] == 1
```

适用条件为 SM80 及以上 GPU、CUDA 自动混合精度、`memory_efficient=False`、边长为 8/16/32 的方形输入、步长 1 或 2、3×3 卷积填充 1、膨胀率 1、单组及 64–1024 之间的 64 倍数输入输出通道。CPU、FP32、torch.compile 和未覆盖的形状沿用原实现。ADD 通过 `packed_terms_conv2d` 传入无偏置卷积。可在即时执行或图捕获时检查计数，图回放不重复执行 Python。

<details>
<summary>P9.31 计量条件与 Linux 复测命令</summary>

- **单层。** 每种精度六种形状，128 帧，独立发放的位流，每张图调用四次，交错随机测试 11 轮。计时包含通道位重排、填充和前向权重布局转换。两条稠密对照都使用提前求和的数值输入。各阶段按目标精度准备操作数。各路径的输入梯度均使用两个数值操作数。
- **整网。** CIFAR-10 SEW-ResNet18 ADD、T=4、批量 32。种子 2026–2028 分别使用第 100、99、94 轮检查点。每个检查点每条路径测三个窗口，恢复权重并重置动量，使用相同八批数据，学习率 0.001。FP16 固定损失缩放为 32。逐次核对 13 个 MMA 前向、13 个 MMA 权重反传、13 个数值 3×3 输入梯度和三次 cuBLAS 调用。输入层和 4×4 阶段保留门控。各路径首步图回放均与自身即时执行一致。关闭 IF-BN 反向融合和 TF32。
- **计量范围。** Windows、Python 3.13、PyTorch 2.6.0+cu124、CUDA Toolkit 12.8、cuDNN 9.1.0。训练包含设备内复制、SGD、指标和监测开销，不含数据准备及图捕获。捕获分配峰值扣除之前已驻留的图。Windows NVML 整卡读数包含桌面活动和每个窗口额外的 0.5 秒，训练最高采样温度为 59°C。短窗口不能验证持续负载功耗和收敛。
- **性能分析。** 两台服务器的显卡均在忙。Linux SM89 构建的反汇编确认了 FP16 和 BF16 HMMA 指令。32×32、步长 1、双路输入时，驱动给出的理论驻留上限为前向 20/48 个线程束（每线程 88 个寄存器）、权重梯度 48/48 个线程束（每线程 39 个寄存器）。WSL 上的 Nsight Compute 2025.4.1 返回 `ERR_NVGPUCTRPERM`，尚未取得实际占用率和停顿计数。

在 Linux 上使用一张空闲 GPU、nvcc、对应的物理 NVML 编号和可信的完整训练检查点，每个种子指定全新的输出路径。硬件计数器需要性能分析权限。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_tc_conv --device-index 0 --rate .8 --rounds 11 --output conv.json
for dtype in fp16 bf16; do
  python -m tools.benchmark_sew_tensorcore --resume best.pt --data ./data \
    --device-index 0 --windows 3 --steps 8 --start-temp 53 \
    --dtype "$dtype" --output "train-$dtype.json"
done
ncu --clock-control none --cache-control none --profile-from-start off \
  --kernel-name-base function -k 'regex:.*(pack_channel_tiles|gate_mma|packed_dw_mma).*' \
  --section LaunchStats --section SpeedOfLight --section WarpStateStats \
  -o packed-mma python -m tools.benchmark_tc_conv --device-index 0 --profile
```

</details>

<a id="results-930"></a>

## P9.30 · 位打包训练超过 cuDNN 了吗？

在 RTX 4060 Laptop 上，位打包 FP32 整网训练快于稠密 FP32 对照，显存分配也更低。PyTorch AMP 的训练吞吐更高。单独看卷积权重梯度，**高发放率下的六种形状均由 cuDNN 领先**。这轮在兼作桌面显示的 GPU 上做短测，与[此前 RTX 4090 实验](#results-929)的条件不同。

![不同发放率下的权重梯度相对耗时](docs/research/sew-gate-reuse-zh.svg)

3×3 权重反传按输入通道和计数位面遍历窗口，一次脉冲位判断最多供三个相邻位置复用。每次加载梯度后，进位需要的两倍梯度只算一次。每个卷积位置仍先处理低位，再处理进位，每个位面按从左到右的顺序累加四个像素。输入流保持每个脉冲 1 bit，状态、权重和梯度使用 FP32。

[18 组权重梯度](docs/research/sew-gate-reuse.csv)均与 P9.29 逐位一致，相对 cuDNN 的最大 L2 相对误差低于 1.14×10⁻⁶。1% 发放率下，位打包在六种形状中赢了四种。17% 和 80% 发放率下，六种形状均由 cuDNN 领先。80% 时相对上版的耗时降幅中位数为 6.8%，仍需 cuDNN 的 1.36–2.03 倍时间。

<a id="precision-930"></a>

### 吞吐、显存与梯度差异

![训练吞吐、图捕获分配峰值与整卡能耗](docs/research/sew-precision-sgd-zh.svg)

[训练窗口数据](docs/research/sew-precision-sgd.csv) · [推理校验数据](docs/research/sew-projection-graph.csv)

- 启用 IF-BN 反向融合后，训练吞吐为 **389 张/秒**，PyTorch FP32 为 **280**，AMP FP16 为 **647**。图捕获时分配峰值增量依次为 **742、1,471、802 MiB**。该指标扣除了先前已驻留的图，与分配器保留显存不同。两条位打包路径的能耗区间有重叠。
- 各路径的图回放首步均精确复现了自身即时执行的输出、损失、梯度、模型参数和 BN 缓冲区。以按序 FP32 为参照，IF-BN 保持输出一致，梯度相对 L2 误差低于 1.63×10⁻⁷。PyTorch FP32 的首批预测全部相同，梯度相对误差仍可达 **0.209**。FP16 和 BF16 每 32 张有 1–4 个预测变化，梯度相对误差最高约 **0.769**。仅比较分类结果会漏掉训练差异。
- 只把 `layer2.0.first` 改成三路 Conv-BN-IF 单内核，九组检查点与批次组合的 37,748,736 个投影脉冲位和全部 logits 均逐位一致。即时执行的额外分配峰值仍为 92 MiB。各检查点的整网图回放中位时延变化均不到 1%，方向不一致，暂时保留为推理实验。

<details>
<summary>P9.30 计量条件与 Linux 复测命令</summary>

RTX 4090 和 3090 均在忙，本轮实测使用 Windows RTX 4060 Laptop、PyTorch 2.6.0+cu124 和 cuDNN 9.1.0。第一张图直接运行 CUDA 11.8 编译的 SM89 内核，每张图执行五次，随机交错 13 轮。稠密对照使用预先求和的输入。实测内核与最终打包版本的机器指令段逐字节一致。32×32 内核中，步长 1 和 2 的静态 LOP3 指令数分别从 75 降至 24、95 降至 32，每线程寄存器从 56 增至 64 和 63。这些是编译产物的静态计数，本轮没有取得新的 Nsight Compute 运行时计数器。

[Windows 扩展复核](docs/research/sew-gate-windows.csv)使用 CUDA Toolkit 12.8，每张图八次调用，测试 3%、17%、80% 三档发放率，每组九轮。18 组梯度与旧版逐位一致，15 组中位时延下降，另三组回退，最大回退 3.4%。测试期间频率有变化，两个构建的绝对时间应分开看。

第二张图使用 CUDA Toolkit 12.8 编译的扩展和推理 DLL，预先准备 CIFAR-10 批次，用 Windows NVML 读取本机整卡数据。种子 2026–2028 分别使用第 100、99、94 轮检查点。每组交错运行两个窗口，重置动量，学习率为 0.001，同一种子各路径使用相同编码批次。按序 FP32 参与两组实验，共 12 个窗口，其余路径各六个。逐一核实了稠密模型 20 个卷积输出的实际数据类型。TF32 仅表示允许使用，未确认实际指令。FP16 使用固定损失缩放 32。时间维求均值和交叉熵均用 FP32。

吞吐包含设备内复制、参数更新、指标计算和监测开销。NVML 读数还包含桌面活动和每个窗口额外的 0.5 秒。训练采样最高 59°C。短窗口重启测试无法判断持续负载能效或收敛。推理对每个种子使用三个验证批次，交替回放 12 轮，计时不含输入复制。

在 Linux 上独立复测时，只暴露一张空闲 GPU，匹配其物理 NVML 编号，安装 nvcc，将 ABI 兼容的 P9.29（`936b541`）构建放在 `../prior/` 下。使用可信的 CIFAR-10 SEW-ResNet18 ADD IF 四时间步检查点，每个种子指定全新的输出路径。下列命令使用 Linux 空闲卡检查并直接加载 CIFAR-10。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_sew_dw --baseline ../prior/snngrow_backend*.so \
  --device-index 0 --rounds 9 --output dw.json
python -m tools.benchmark_sew_precision --resume best.pt --data ./data \
  --device-index 0 --windows 2 --steps 8 --start-temp 53 \
  --modes ifbn torch_fp32 --output fp32.json
python -m tools.benchmark_sew_precision --resume best.pt --data ./data \
  --device-index 0 --windows 2 --steps 8 --start-temp 53 \
  --modes torch_tf32 torch_fp16 torch_bf16 --output mixed.json
python -m tools.benchmark_sew_single --resume best.pt --data ./data \
  --device-index 0 --batches 3 --rounds 12 --output single.json
```

</details>

<a id="results-929"></a>

## P9.29 · 哪些场景快于 cuDNN？

**整网训练**。在单张 RTX 4090 上，启用 IF 与 BN 反向融合的 SEW-ResNet18 ADD 短窗口达到 **2,096 张/秒**，采用 cuDNN 卷积的 PyTorch 参考实现为 **1,340 张/秒**。两者的差异还包括神经元和替代梯度的实现。稠密参考使用 PyTorch 运算实现这些步骤。

**单层卷积**。15 组 3×3 权重梯度对照中，位打包路径有 5 组计时中位数更低，其中 2 组领先不足 1%。发放率达到 80% 时，5 种形状均由 cuDNN 领先。

![不同尺寸和发放率的权重梯度](docs/research/sew-dw-tiles-zh.svg)

在 8×8、步长 2、256 → 512 通道、发放率 17% 下，新 CUDA 路径把耗时从 **447.6 降到 279.4 微秒**。cuDNN 直接使用已求和的稠密输入，耗时 **183.0 微秒**。每路脉冲仍占 1 bit。新内核为每个窗口生成低位和进位两个计数位面，在成对的输入和输出通道间复用，保留同时发放的脉冲次数。15 组结果与旧扩展均逐字节相同，相对 cuDNN 的最大梯度相对 L2 误差低于 9e−7。

专用路径适用于对齐的 128 帧双路或三路 SEW 层。空间边长为 8、16 或 32，输入通道数为 2048 除以边长，输出通道数为输入通道数乘以步长 1 或 2。临时窗口最多占 16 MiB，整理开销已计时。其他形状沿用原调度。

Nsight Compute 2022.3 在真实训练首批的 8×8 三路降采样层测得，权重梯度主内核每线程寄存器从 80 减至 56，长延迟数据依赖停顿从 64.4% 降至 34.2%，SM 吞吐占峰值的比例从 33.6% 升到 80.7%。旧内核耗时 425.2 微秒，窗口整理和新主内核分别为 4.7 和 195.3 微秒。融合后的 16×16 IF 与 BN 局部归约仍占用约 92% 峰值显存带宽。计数器回放与上图随机位流的 CUDA 事件计时分开。

<a id="ifbn-929"></a>

### 启用 IF 与 BatchNorm 反向融合

```python
from snngrow.experimental import packed_sew_resnet18

model = packed_sew_resnet18(
    small_stem=True, num_classes=10, add_backend="ordered",
    bn_mode="torch", memory_efficient=False, backend="cuda"
).cuda().train()
model.fuse_if_bn_backward_()
```

在校准或捕获 CUDA Graph 前启用，开关独立于模型参数字典。用 `model.fuse_if_bn_backward_(False)` 关闭。符合条件的层只做一次原生训练态 BN，沿用其均值和逆标准差。第一个内核合并 IF 逆序递推、替代梯度和 BN 局部归约，第二个内核完成 BN 并复用梯度缓冲。适用于保存激活的 FP32 训练、4 步 IF、批量不超过 32、16×16 或 32×32 特征图。其他配置自动沿用原实现。

![短窗口整网训练](docs/research/sew-burst-zh.svg)

CIFAR-10、批量 32、4 步、确定性 FP32，关闭 TF32。每条路径交替运行 4 个窗口，每次恢复种子 2026 第 100 轮权重并清零动量。每窗口连续执行 4 次 SGD 更新，学习率 0.001，包括设备内输入复制、交叉熵、反向、参数更新和指标计算。吞吐中位数不含准备、图捕获和窗口间散热。短窗口的 NVML 计量额外包含固定的 0.5 秒尾段。两条新版路径的能耗区间有重叠。

整网有 10 个融合节点。首批输出与 BN 缓冲相同，融合后 62 组参数梯度相对未融合的 L2 误差为 1.47e−7。默认按序路径与旧扩展逐位一致。扣除空闲基线，单批即时执行及图捕获的分配峰值均为 741.7 MiB，PyTorch 为 1,471.3 MiB。融合会改变反向归约顺序，因此需显式启用。

<a id="cold-929"></a>

### 温控下从头训练

![冷启动训练损失和准确率](docs/research/sew-cold-zh.svg)

三条路径使用相同的随机初始化和连续 128 个批次，共 4,096 张训练图像。SGD 学习率 0.01，动量 0.9，权重衰减 0.0005。整个过程中保留权重、BN 统计和动量，检查点仅提供配置。每条路径复用一张训练图，计时不含输入准备和图捕获。

每步结束后按 8% 目标占空比限载，并等待卡温恢复。按序、PyTorch、IF-BN 融合依次运行，均从 55°C 开始，峰值不超过 65°C。三条路径的有效吞吐依次为 1,841、1,318、1,887 张/秒。实际耗时为 90、195、167 秒，其中真正执行训练的时间仅 2.22、3.11、2.17 秒。**实际吞吐和整卡能耗主要受散热等待和运行顺序影响**，不能由此推算长期满载性能。

融合路径前 32 步与后 32 步的平均损失从 2.365 下降到 2.238，PyTorch 从 2.363 下降到 2.235，未融合按序从 2.366 下降到 2.251。最后 32 步训练准确率分别为 15.33%、15.53%、14.84%。单种子、不到一个训练轮次的结果只能比较起步趋势，无法判断最终收敛或泛化能力。

<a id="channel-929"></a>

### 从整层重算缩小到输出通道

![按通道重算与梯度误差](docs/research/sew-channel-replay-zh.svg)

诊断工具先用自身的稠密 BN 和复位前膜电位筛查。某个输出通道有位置接近阈值时，才对该通道的全部帧和空间位置做按序位打包卷积，保留 BN 样本间关联。反向统一计算输入梯度和位打包权重梯度。独立审计把选中的通道与整层按序结果对照，参考答案不参与筛选，也不替换任何脉冲。

种子 2026、2027 和 2028 分别使用第 100、99 和 94 轮检查点，每份各 10 批。3e−6 邻域只需重算 144,000 个输出通道中的 **1,809 个**（含补齐）。按稠密卷积规模加权，等价重算量从整层策略的 **74.35% 降到 2.46%**。相对按序参考，PyTorch 原有的 799,561 个脉冲差异与 13 个预测变化均降至 0。最大梯度相对 L2 误差从整层重算的 1.23e−6 略升至 1.26e−6。扩大至 3e−4 后，等价重算量为 49.52%，最大误差降至 1.15e−6。

这组固定权重诊断仍需完整稠密筛查和主机决策。工作量只统计追加卷积，包含对齐和填充，不含审计、筛查或打包。比例不代表实测加速，未用于上面的整网计时。

[算子耗时](docs/research/sew-dw-tiles.csv) · [Nsight 计数器](docs/research/sew-windows-ncu.csv) · [短窗口数据](docs/research/sew-burst.csv) · [学习曲线](docs/research/sew-cold.csv) · [重算与梯度](docs/research/sew-channel-replay.csv)

<details>
<summary>复现 P9.29</summary>

新旧扩展采用相同的 Linux SM89 构建环境（Python 3.9、PyTorch 2.5.1+cu118、cuDNN 9.1.0），将可信的 `ca32b65` 版扩展放入 `../prior/`。使用可信的 CIFAR-10 SEW-ResNet18 ADD、4 步 IF 完整配置检查点。阈值实验按种子分目录执行。仅暴露一张空闲卡，核对物理 NVML 编号并监测温度，各项之间充分冷却。Nsight Compute 需要性能计数器权限。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_sew_dw --baseline ../prior/snngrow_backend*.so \
  --device-index 0 --rounds 19 --output dw.json
python -m tools.benchmark_sew_load --resume best.pt --data ./data \
  --device-index 0 --steps 4 --windows 4 --start-temp 52 --ifbn \
  --baseline ../prior/snngrow_backend*.so --output bursts.json
python -m tools.benchmark_sew_load --resume best.pt --data ./data \
  --device-index 0 --steps 128 --windows 1 --start-temp 55 --fresh --lr .01 \
  --chunk 1 --duty .08 --ifbn --output cold.json
python -m tools.probe_sew_threshold --resume best.pt --data ./data \
  --device-index 0 --batches 10 --channels --audit-channels --packed-grad \
  --margin 3e-6 1e-5 3e-5 --output channels.json
python -m tools.probe_sew_threshold --resume best.pt --data ./data \
  --device-index 0 --batches 10 --channels --audit-channels --packed-grad \
  --margin 1e-4 3e-4 --output wide.json
metrics='gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,smsp__inst_executed.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread'
ncu --clock-control none --cache-control none --profile-from-start no \
  --kernel-name-base function -k 'regex:.*(build_windows|window_dw).*' \
  --launch-count 10 --metrics "$metrics" -o windows \
  python -m tools.profile_sew_backward --resume best.pt --data ./data
ncu --clock-control none --cache-control none --profile-from-start no \
  --kernel-name-base function -k 'regex:.*(training_tile|pair_tile).*' \
  --launch-count 9 --metrics "$metrics" -o previous \
  python -m tools.profile_sew_backward --resume best.pt --data ./data \
  --baseline ../prior/snngrow_backend*.so
ncu --clock-control none --cache-control none --profile-from-start no \
  --kernel-name-base function -k 'regex:.*(if_bn_partials|bn_finish).*' \
  --launch-count 6 --metrics "$metrics" -o fusion \
  python -m tools.profile_sew_backward --resume best.pt --data ./data --ifbn
```

</details>

<details>
<summary>P9.28 · 反向传播、层间融合和阈值诊断</summary>

<a id="backward-928"></a>

## P9.28 · 一次训练更新快了多少

**SEW-ResNet18 ADD 含 SGD 的有效吞吐达到 1,964 张/秒**，比上版位打包扩展的 1,848 张/秒提高 6.3%。采用 cuDNN 卷积的 PyTorch 参考实现为 1,324 张/秒。实验在一张 RTX 4090 上使用 CIFAR-10、FP32、4 步 IF 和批量 32。整网结果受该参考实现影响，单层卷积仍有 cuDNN 更快的情形。

![整网训练吞吐、显存与板卡能耗](docs/research/sew-sgd-zh.svg)

每条路径交替测 4 个窗口，每次恢复种子 2026 第 100 轮权重并清零动量。每窗口更新 8 次，包括设备内输入复制、交叉熵、反向传播及 SGD，学习率 0.001。有效吞吐包含指标计算和同步，扣除准备、捕获和散热等待。NVML 计量**包含**目标占空比 8% 下的等待。新版按序、旧版按序、PyTorch 分别为 **582、613、845 mJ/张**。两版位打包路径的能耗区间有重叠，不能据此推算满负载能耗。

单批即时执行峰值扣除空闲分配。新版按序、旧版按序、PyTorch 在图捕获时的峰值分别为 741.7、728.3、1,471.3 MiB。重算激活可降至 308.9 MiB，吞吐为 1,638 张/秒。计入输入队列和分配器缓存，四条路径回放时的预留峰值依次为 1,159、1,098、1,807、716 MiB。各路径首次图更新均与自身即时执行一致。新版按序与旧版、重算的首批输出、损失、62 组参数梯度及 BN 缓冲逐位相同。PyTorch 有 1 个预测不同。这组短测不用于判断训练收敛。

### 反向传播瓶颈

![反向算子配对计时](docs/research/sew-backward-zh.svg)

固定同一真实批次，24 轮图回放、不含 SGD，反向时间从 **12.26 降至 11.28 ms**，PyTorch 为 **17.30 ms**。前向和反向合计从 16.46 降至 15.47 ms，PyTorch 为 23.10 ms。上图单独使用固定种子的随机张量，六项输出均通过逐字节对照。权重梯度输入为三路独立、发放率 17% 的位流。

* **输入梯度 dInput** 在 8×8 → 4×4 降采样处使用 cuBLAS 矩阵乘，再按固定顺序累加空间贡献。操作数是实值梯度和权重，全程无需展开脉冲。Nsight Compute 2022.3 测得原 cuDNN 内核执行约 198.7 亿次 FP32 乘加，cuBLAS 本次选择的 CUTLASS 内核执行约 24.2 亿次。代价是临时列缓冲，整网即时执行峰值增加 13.4 MiB。仅在连续 FP32、128 帧、256 → 512 通道、3×3 步长 2 填充 1、SM89、确定性 cuDNN 9.1.0 且关闭自动寻优和 TF32 时启用。
* **权重梯度 dWeight** 对 1×1 去掉边界检查，短行提前加载下一组数据。3×3 耗时持平，L2 命中率达 99.6%，等待长延迟数据依赖的停顿占比仍达 68.0%。
* **IF 替代梯度** 先读取四步电压和上游梯度，再逆序递推。32×32 的指令数从 2,650 万降至 1,210 万，显存带宽利用率已接近 94%，耗时基本不变。BN 反向的带宽利用率约 78%。性能计数器回放与图中计时分开进行。

<a id="fusion-928"></a>

### 训练反向融合与单内核推理

![训练反向与推理融合](docs/research/sew-local-fusion-zh.svg)

训练原型把 IF 替代梯度和 BN 局部归约合并，再用第二个内核原位写回。16×16 电流、缩放和偏移梯度的相对 L2 误差均小于 1.95e−7。冻结参数的三路投影在时间步间复用预载权重，跳过无脉冲通道。单内核输出位流逐字节一致，额外分配比原两段融合少 16 MiB，速度仍略慢。两项原型均未接入默认训练路径，也未计入上面的整网收益。

<a id="margin-928"></a>

### 定位并减少阈值翻转

![阈值邻域与梯度分歧](docs/research/sew-margins-zh.svg)

细小的舍入差异一旦跨过 IF 阈值，就会改变复位轨迹，进而影响下游梯度。诊断工具只检查 PyTorch 训练路径**自身的膜电位**。任一位置进入阈值邻域，就把该层整个批次、全部时间步的输入重新按位打包，执行按序卷积，保留 BN 样本间的关联。参考脉冲只用于核对。

用每个种子的第 0–5 批选出 3e−6，再单独验证第 6–9 批。种子 2026、2027、2028 分别使用第 100、99、94 轮检查点。合计 30 批与按序路径相比，**脉冲差异从 799,561 降至 0，预测变化从 13 降至 0**，最差梯度相对 L2 误差从 0.504 降至 1.23e−6。代价是 600 次卷积中重算 438 次。该混合路径含稠密筛查和主机决策，仅用于固定权重诊断。更换数据、权重或精度仍可能出现翻转。

[训练窗口](docs/research/sew-sgd.csv) · [前反向分项](docs/research/sew-phases.csv) · [算子计时](docs/research/sew-kernels.csv) · [Nsight 计数器](docs/research/sew-ncu.csv) · [逐批梯度](docs/research/sew-margins.csv)

<details>
<summary>复现 P9.28</summary>

使用可信的 CIFAR-10 SEW-ResNet18 ADD、IF、4 步完整训练检查点。仅暴露一张空闲卡，核对 NVML 物理编号。将上版 `8beb65d` 的兼容扩展放入 `../prior/`。融合实验需要 Linux 和 nvcc。计数器需要 Nsight Compute 权限。每个种子分目录执行阈值实验，后一个文件只追加统计第 6–9 批。监测温度，各组间充分冷却。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_real_triple --resume best.pt --data ./data \
  --batch-size 32 --batch-index 0 --device-index 0 --export case.pt
python -m tools.profile_sew_backward --micro --baseline ../prior/snngrow_backend*.so
python -m tools.benchmark_sew_fusion --case case.pt --device-index 0 \
  --rounds 19 --pairs 4 --seconds .55 --duty .08 --output bn.json
python -m tools.benchmark_single_triple --case case.pt --device-index 0 \
  --rounds 19 --pairs 4 --seconds .55 --duty .08 --output single.json
python -m tools.benchmark_sew_graph --resume best.pt --data ./data \
  --baseline ../prior/snngrow_backend*.so --device-index 0 \
  --graph-rounds 24 --duty .08 --output graphs.json
python -m tools.benchmark_sew_steps --resume best.pt --data ./data \
  --baseline ../prior/snngrow_backend*.so --device-index 0 \
  --steps 8 --pairs 4 --duty .08 --replay --output sgd.json
python -m tools.probe_sew_threshold --resume best.pt --data ./data \
  --device-index 0 --batches 6 --margin 1e-6 2e-6 3e-6 1e-5 --output margin.json
python -m tools.probe_sew_threshold --resume best.pt --data ./data \
  --device-index 0 --batches 10 --margin 3e-6 1e-5 --output check.json
metrics='gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,smsp__inst_executed.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread'
ncu --profile-from-start no --clock-control none --cache-control none \
  --kernel-name-base function -k 'regex:.*(training_tile|sew_dx|^Kernel$|dgrad2d_alg1).*' \
  --launch-count 12 --metrics "$metrics" -o conv python -m tools.profile_sew_backward \
  --resume best.pt --data ./data
ncu --profile-from-start no --clock-control none --cache-control none \
  --kernel-name-base function -k 'regex:.*(bptt_if4|bn_bw_1C11_kernel_new).*' \
  --launch-skip 26 --launch-count 8 --metrics "$metrics" -o bn \
  python -m tools.profile_sew_backward --resume best.pt --data ./data
```

</details>

</details>

<details>
<summary>P9.27 · 自适应三路卷积、单内核推理和训练图</summary>

<a id="transport"></a>

### 三路位打包卷积的自适应调度

![自动选择前后的卷积延迟和整卡能耗](docs/research/adaptive-stripes-zh.svg)

在 CIFAR-10 SEW-ResNet18 ADD 中，默认 `auto` 对满足条件的大批量 32×32 三路输入、3×3 卷积、步长 2 自动选择 ordered 内核。单层延迟下降 **39.4%**（236.42 → 143.23 µs），整卡能耗下降 **39.5%**（239.05 → 144.73 mJ）。大部分收益来自内核选择。旧版显式 ordered 已达到 144.77 µs 和 141.78 mJ，本轮相对它的延迟改善为 1.1%，两版 ordered 能耗范围有重叠。

分别回放三个检查点（种子 2026–2028）的验证集首批，32 张图像 × 4 步，64 → 128 通道。图中先按种子取中位数，再取三者的中位数。CUDA 事件测量每图 8 次调用的重放时间，不含建图。NVML 另以独立窗口测量整卡能耗，计入间歇。从相同三路位流开始，单次解码并求和再调用 cuDNN 耗时 158.58 µs。预先求和的 cuDNN 耗时 148.74 µs。

每路脉冲仍为 1 bit，重复脉冲按次数逐次加权。每个线程束为 16 个输入通道判断 4×16 输出窗口的占用情况，覆盖含共享边缘在内的 9 行输入。整个通道组没有重叠时，累加只读奇偶位并跳过空通道。否则按各通道出现的最高计数选择循环。稠密和整块相同输入仍保留专用路径。循环展开两个通道，保持浮点累加顺序。每次 CUDA Graph 重放都会在 GPU 内重新判断，无需回传统计量或生成全局计数图。

种子 2026 的 2,048 个通道组中有 522 组没有重叠。Nsight Compute 2022.3 在热缓存下测得，ordered 的线程束指令从 **1.1772 亿降至 1.1721 亿**，短记分板等待比例从 10.27% 降至 8.13%。两版均使用 80 个寄存器，实际执行 509,325,568 次 FP32 加法。旧 auto 执行了 2.2046 亿条线程束指令。显式行预取和逐像素分支均未超过最终方案。

<a id="one-kernel"></a>

#### 单内核推理

![三种卷积电流消费方式的对比](docs/research/single-triple-zh.svg)

一次 CUDA 启动直接读取三路位流，完成卷积和冻结 BN，在寄存器内递推四步 IF 膜电位，最后写出打包脉冲。权重块在共享内存中转置，按 8 个滤波器对齐读取。三种方案输出逐字节相同。单内核仅新增 **0.50 MiB** 即时分配，耗时 153.47 µs。卷积接融合 BN + IF 耗时 147.58 µs，二者能耗范围重叠。单内核是 Linux nvcc 实验，针对 64 → 128 通道、FP32、无外部初始状态的推理，尚未用于训练或默认推理。

<a id="sew-step"></a>

#### 单层收益能否延伸到整网训练？

![整网即时执行的活跃吞吐和能耗范围](docs/research/sew-updates-zh.svg)

**尚未看到稳定的整网提速。** 使用全新 SGD 优化器，auto 的活跃吞吐从 864 变为 863 张/秒。ordered 从 967 降到 823 张/秒，窗口范围有重叠。PyTorch 配合 cuDNN 达到 491 张/秒。每种后端独立测量 4 个窗口，每个窗口从种子 2026 的同一检查点开始，使用预先准备的相同 5 批训练数据。计入前向、交叉熵、反向、更新和同步。能耗计入 8% 目标占空比下的间歇，不含加载、编码和初始化。

用 CUDA Graph 固定输入和权重，单独测量 24 轮。auto 含交叉熵前向从 **4.615 降至 4.514 ms**，反向从 12.249 变为 12.265 ms，总耗时从 **16.868 降至 16.779 ms**，24 轮中有 23 轮用时更短。显式 ordered 两版均为 16.447 ms，counted 为 16.016 ms，PyTorch 为 23.105 ms。各后端首次重放的输出、损失和梯度均与自身即时执行结果一致。计时不含建图、输入拷贝和 SGD。

在四组单层输入中，ordered 的电流、脉冲、输入及权重梯度均与逐路门控参考逐位一致。整网训练首批上，新旧 auto 和 ordered 的分类输出、损失、62 个参数梯度和 60 个 BN 缓冲区逐位一致。counted 预测不变，梯度相对 L2 误差为 2.48 × 10⁻⁷。标准 PyTorch 路径在 `layer1.0.first.cell` 第 4 步首次出现 1 个不同脉冲，距离阈值仅 5.96 × 10⁻⁸。最终 1 个预测变化，梯度相对误差达到 0.286。分歧开始于本次优化层之前。短测不能评价收敛。

[卷积逐种子数据](docs/research/adaptive-stripes.csv) · [整网训练与梯度数据](docs/research/sew-updates.csv)

<details>
<summary>复现 P9.27</summary>

使用可信的 CIFAR-10 SEW-ResNet18 ADD、IF、4 步完整训练检查点。只暴露一张空闲显卡，设备编号匹配 NVML 物理编号。将上版 `e2d7ef6` 的兼容扩展放在 `../prior/`。两个稠密对照需要 Triton，单内核实验需要 Linux 和 nvcc，Nsight Compute 需要性能计数器权限。检查点及派生缓存仅供本地使用。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_real_triple --resume best.pt --data ./data \
  --batch-size 32 --batch-index 0 --device-index 0 --export case.pt
python -m tools.benchmark_real_triple --case case.pt --device-index 0 \
  --baseline ../prior/snngrow_backend*.so --fused-controls \
  --rounds 19 --pairs 4 --seconds .55 --duty .08 --output forward.json
python -m tools.check_triple_gradients case.pt --output gradients.json
python -m tools.benchmark_single_triple --case case.pt --device-index 0 \
  --rounds 19 --pairs 4 --seconds .55 --duty .08 --output single.json
python -m tools.benchmark_sew_training --resume best.pt --data ./data \
  --baseline ../prior/snngrow_backend*.so --device-index 0 \
  --steps 5 --pairs 4 --duty .08 --output training.json
python -m tools.benchmark_sew_graph --resume best.pt --data ./data \
  --baseline ../prior/snngrow_backend*.so --device-index 0 \
  --graph-rounds 24 --duty .08 --output graphs.json
ncu --clock-control none --cache-control none --profile-from-start no \
  --metrics smsp__inst_executed.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,launch__registers_per_thread \
  -o triple python -m tools.benchmark_real_triple --case case.pt --device-index 0 \
  --baseline ../prior/snngrow_backend*.so --profile
```

</details>

</details>

<details>
<summary>P9.26 · 真实三路卷积与空窗口跳过</summary>

<a id="windows-926"></a>

### 真实 SEW-ResNet18 脉冲上的三路卷积

![位打包与稠密卷积前向延迟和整卡能耗](docs/research/sew-windows-zh.svg)

在 CIFAR-10 上，跳过全零窗口使 ordered 延迟降低 **21.0%**（180.22 → 142.34 µs），整卡能耗中位数降低 **20.6%**（174.19 → 138.31 mJ）。counted 耗时 141.66 µs。从相同三路位流开始，单次解码求和再调用 cuDNN 耗时 157.95 µs。直接给 cuDNN 预先求和的 FP32 输入耗时 147.97 µs。

图中先对每个种子的验证集首批取中位数，再取三个种子的中位数。在全部 12 组配对窗口中，新版 ordered 的整卡能耗均低于旧版。该层采用 3×3 卷积、步长 2、填充 1，将 64 × 32 × 32 映射为 128 × 16 × 16。每次处理 32 张图像、4 个时间步。CUDA 事件测量每图 8 次调用的重放时间，NVML 另以独立窗口累计整卡能耗，含间歇。均不计提取、建图、BN 和 IF。结论限于该层、精度和占空比，不能据此推断整网或满载表现。 [分种子计时与能耗区间](docs/research/sew-windows.csv) 中的最后一列表示配对窗口内 ordered 整卡能耗较低的次数。

<a id="sew-counters"></a>

#### 为什么保留 4×16 分块？

![窗口稀疏度、分块耗时和硬件指令计数](docs/research/sew-dispatch-zh.svg)

三路脉冲各占 1 bit。XOR 和多数位组成两位计数。若两位在整个窗口内处处相等，计数只可能是 0 或 3。此时若多数位也始终为零，整个线程束就跳过该输入通道的累加。判断覆盖相邻输出共享的边缘行。内核根据每个窗口的内容选择分支，无需统计整层发放率、单独构建索引或写出浮点计数图。重复脉冲仍逐次加权。

种子 2026 的首批中，79.02% 的位置三路全零，但包含感受野边缘后，只有 11.72% 的 4×16 输出窗口可以整块跳过。对照两个使用相同通道掩码的实验内核，2×16 使这一比例升至 14.94%，每个线程处理的输出位置从两个减到一个。指令发射活跃率下降，耗时反增 17.8%。最终内核保留 4×16，只在两位相等时检查多数位。

Nsight Compute 2022.3 在热缓存下采集主内核。每线程仍用 80 个寄存器，L2 命中率约 99.86%。相对旧版，线程束指令减少 **19.39%**，实际执行的浮点加法不变。新版短记分板等待比例从 5.11% 升至 10.26%，提示后续值得检查共享内存依赖。cuDNN 主内核执行的线程束指令仍少于 ordered。预先求和省去了两次稠密加法，两次加法各自的显存吞吐率都超过峰值的 92%。这些计数仅代表该输入和缓存条件。

单独用 21 轮交错计时比较编译候选与上版，四组真实输入耗时由 169.47–189.67 降至 142.08–148.86 µs。独立 80% 发放的合成输入仅从 244.35 变为 243.97 µs。高发放率的瓶颈仍在。

**数值与梯度。** 用 FP16 训练的三个检查点（种子 2026–2028）分别回放验证集首批，再加上种子 2026 的第二批，共四组输入，覆盖 64 张不同图像。FP32 下，ordered 电流与上版逐位一致。与逐路门控参考相比，电流、脉冲、三路输入梯度和权重梯度均逐位相同，经过 BN 和 IF 后仍成立。验证使用固定的随机上游梯度，未执行优化器更新。

counted 和 cuDNN 相对 ordered 的电流最大绝对误差均不超过 2.39 × 10⁻⁶。冻结 BN 时都没有翻转脉冲。使用批统计量时，两个后端在 16,777,216 个输出中各翻转 2 个，均发生在第 4 步。对应权重梯度相对 L2 误差最大分别为 5.06 × 10⁻⁷ 和 8.20 × 10⁻⁷。需要保持门控加法顺序时选 `add_backend="ordered"`。counted 将局部计数与权重相乘，舍入结果可能不同。

<a id="sew-fusion"></a>

#### 从卷积向神经元传递电流

![BN 与 IF 的耗时、整卡能耗和新增显存峰值](docs/research/sew-epilogue-zh.svg)

种子 2026 的首批数据上，ordered 卷积接已有的 BN + IF 融合内核，活跃耗时从 **149.89 降到 134.25 µs**。按 64 个输出通道分块能将新增峰值降到 **8.75 MiB**，耗时增至 156.97 µs。分块仍写出局部 FP32 电流并拷贝打包结果。三条路径的输出字节完全相同。该推理实验不跨批保留状态，分块方案只用于基准测试。能耗取目标占空比 15% 下 6 个窗口的中位数，区间有重叠。

<details>
<summary>复现实验与硬件计数</summary>

使用可信的 CIFAR-10 SEW-ResNet18 ADD、IF、4 步完整训练检查点。只向 CUDA 暴露一张空闲显卡，并将设备编号改为对应的 NVML 物理编号。将上版 `34f77c6` 在相同环境下编译的扩展放在 `../prior/`。额外两个稠密对照需要 Triton。Nsight Compute 需要性能计数器访问权限。可为梯度检查传入多个缓存。缓存包含权重和数据集衍生信息，请保留在本地。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.benchmark_real_triple --resume best.pt --data ./data \
  --batch-size 32 --batch-index 0 --device-index 0 --export case.pt
python -m tools.benchmark_real_triple --case case.pt --device-index 0 \
  --baseline ../prior/snngrow_backend*.so --fused-controls \
  --rounds 19 --pairs 4 --seconds .55 --duty .08 --output forward.json
python -m tools.check_triple_gradients case.pt --output gradients.json
python -m tools.benchmark_triple_fusion --case case.pt --device-index 0 \
  --tile 64 --pairs 6 --seconds .55 --duty .15 --output fusion.json
ncu --clock-control none --cache-control none --profile-from-start no \
  --metrics smsp__inst_executed.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,lts__t_sector_hit_rate.pct,smsp__issue_active.avg.pct_of_peak_sustained_active \
  -o triple python -m tools.benchmark_real_triple --case case.pt --device-index 0 \
  --baseline ../prior/snngrow_backend*.so --profile
```

</details>

</details>

<details>
<summary>P9.25 · 如何复用三路脉冲计数？</summary>

### 三路独立位流如何共用两张计数位面？

![独立双路和三路卷积的耗时与整卡能耗](docs/research/three-stream-counts-zh.svg)

RTX 3090 上，每路独立发放率 80% 时，三路前向从 535.99 降到 **526.81 微秒**，整卡能耗从 282.77 降到 **276.34 mJ/次**。另测八轮更长窗口，耗时从 535.91 降至 526.43 微秒，能耗从 290.72 降至 279.96 mJ。两组合计 14 对中有 10 对能耗下降，两版范围重叠。现场求和后再调用 cuDNN 的能耗中位数仍较低，分别为 261.78 和 278.87 mJ。已求和的 cuDNN 跳过合并，只用约 299 微秒。

32×32、步长 2 的有序内核保持每路每位置 1 bit。三路异或产生计数低位，至少两路发放时高位置一。同一个高位控制连续两次 FP32 加法，保持舍入顺序，无需全局计数张量。SM89 编译后每个线程块共享内存从 15,552 降至 13,440 字节。内核使用 CUTLASS 对齐片段，适配的浮点输入梯度沿用 cuBLAS 路径。

另测 15 轮 CUDA Event，独立发放率 80% 时，64、128、256 帧耗时分别缩短 0.69%、1.90%、1.81%。64 帧、1% 发放率时慢 4.68%，三路完全重合且发放率 80% 时慢 0.95%。本节及权重反向均用可信的同 ABI 旧版 `122aa8f` 扩展作为基线。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 2 3 --batches 128 --rate .8 --pairs 6 --seconds .60 --duty .36 \
  --include-merge --baseline ../prior/snngrow_backend*.so --output forward.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 3 --batches 128 --rate .8 --pairs 8 --seconds .90 --duty .36 \
  --include-merge --baseline ../prior/snngrow_backend*.so --output repeat.json
```

</details>

<details>
<summary>P9.24 · 独立三路卷积复用带来多少收益？</summary>

### 独立三路卷积复用带来多少收益？

![独立发放率 80% 的有序前向与 cuDNN 对照](docs/research/ordered-three-streams-zh.svg)

RTX 3090 上，每路独立发放 80% 时，三路前向从 **546.38 降到 535.50 微秒**，耗时缩短 2.0%。每次能耗中位数却从 275.62 **升至** 286.86 mJ，两版区间重叠。相比现场相加 FP32 输入再调用 cuDNN，耗时少 1.3%。输入已求和的 cuDNN 仍只需 299.66 微秒。双路耗时保持在 703 微秒附近。

每半个 warp 只选择一次位面地址，在九行内复用。稠密分支同时加载四个通道，保留每次脉冲门控 FP32 加法的原始顺序，无需额外的全局计数图。另用 CUDA Event 测 15 轮，128 帧三路在发放率 1%、15% 时分别慢了 0.51%、0.32%，在 80% 时耗时缩短 1.55%。

<details>
<summary>复现前向和权重反向对照</summary>

基线使用从 `4ae0c7c` 编译的可信同 ABI 扩展。两组测试都预先准备数据，使用 3×3 卷积和 CUDA Graph 重放。前向用 FP32，关闭 TF32。双路输出 64 通道、步长 1，三路输出 128 通道、步长 2。NVML 整卡能耗含 36% 占空比的等待，不扣空闲功耗。单路权重反向另用 CUDA Event 计时。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 2 3 --batches 128 --rate .8 --pairs 6 --seconds .6 --duty .36 \
  --include-merge --baseline ../prior/snngrow_backend*.so --output forward.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_cifar_dw \
  --baseline ../prior/snngrow_backend*.so --batches 128 256 --rates .1 .8 --rounds 9
```

</details>

</details>

<details>
<summary>P9.23 双路和三路权重梯度</summary>

### 独立高发放率下，两条位面能节省多少时间？

![独立及完全重合位流的权重梯度耗时和能耗](docs/research/bitplane-gradients-zh.svg)

每路独立发放 80% 时，**双路权重反向**相对 `8fad1bb` 从 1,242 降到 1,204 微秒，缩短 3.1%。**三路权重反向**从 650 降到 607 微秒，缩短 6.6%。每次整卡能耗中位数分别从 674 降到 632 mJ、从 374 降到 342 mJ。两组新旧能耗区间均有重叠。独立输入下，预求和 cuDNN 仍然更快、更省电。

对齐的 32×32 输入用异或和多数逻辑生成两条寄存器位面，表示 0–3 次发放。四个输出像素及所有卷积核位置复用同一滑窗，步长 1 取六位，步长 2 取九位。跳过全空位面，其余位分别门控原梯度及两倍梯度。CUTLASS 片段保存实数梯度，Linear 输入梯度继续使用 cuBLAS。脉冲无需展开成稠密张量。SM86、SM89 的四个特化内核每线程均使用 72 个寄存器，栈与本地存储均为零字节。

| GPU · 路数 · 步长 | 位打包前向 | 预求和 cuDNN | 先相加再 cuDNN | 位打包 dW | cuDNN dW |
|:--|--:|--:|--:|--:|--:|
| 3090 · 2 · 1 | 703 / 362 | 327 / 191 | 447 / 249 | 1204 / 632 | 931 / 510 |
| 3090 · 3 · 2 | 546 / 277 | 300 / 182 | 543 / 264 | 607 / 342 | 472 / 271 |
| 4090 · 2 · 1 | 313 / 209 | 168 / 110 | 272 / 151 | 542 / 343 | 465 / 284 |
| 4090 · 3 · 2 | 250 / 160 | 141 / 99 | 293 / 155 | 303 / 200 | 234 / 136 |

表中为独立输入每次调用的**活跃微秒数 / 整卡毫焦数**。RTX 4090 上原有的三路有序前向比现场相加 FP32 输入再调用 cuDNN 更快，两者能耗区间重叠。两种位打包前向都慢于输入已求和的 cuDNN。RTX 3090 上完全重合的双路 dW 快于 cuDNN，但相对上一版位打包内核，能耗中位数从 428 升到 450 mJ。

<details>
<summary>分别测量前向与权重反向</summary>

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --dw --streams 2 3 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 \
  --baseline ../prior/snngrow_backend*.so --output dw.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 2 3 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 \
  --include-merge --output forward.json
```

FP32，关闭 TF32，128 帧，3×3 卷积，步长 1 输出 64 通道，步长 2 输出 128 通道。输入与输出梯度已准备好。NVML 统计限速图重放期间的整卡能耗，未扣空闲功耗。RTX 3090 占空比 36%，RTX 4090 为 28%，应在同卡内对比。仅 3090 加载从 `8fad1bb` 编译的可信同 ABI 扩展。完全重合用 `--coincident`，固定几何用 `--dw-stride 1` 或 `--dw-stride 2`。另测三路步长 1，耗时从 1,351 降至 1,237 微秒，能耗仍在 700 mJ 附近。

</details>

</details>

<details>
<summary>P9.22 双路权重反向</summary>

### 两路脉冲的重合度怎样影响权重反向？

![双路卷积权重反向的时延、能耗与功率](docs/research/dual-window-dw-zh.svg)

发放率同为 80%，两路完全相同时，新内核每次 **813 微秒、418 mJ**，比预求和 cuDNN 用时少 12.7%、能耗低 15.2%。两路独立时为 **1,242 微秒、602 mJ**，比原位流内核用时少 6.4%、能耗低 7.9%，仍比 cuDNN 多用约 33% 时间和 24% 能量。这里仅测量权重反向。

对齐的 32×32 双路输入、3×3 卷积、步长 1 时，用 XOR 标记只累加一次输出梯度的位置，用 AND 标记累加两次的位置。每行六位的滑窗留在寄存器内，整个位面为空时跳过计算，保留原有累加顺序。层间脉冲保持位打包，实值梯度使用 CUTLASS 分块。线性层输入梯度沿用 cuBLAS。

<details>
<summary>编译回退与测量方法</summary>

把新逻辑直接放入通用模板时，CUDA 11.7 在其他分块上产生了每线程 144 字节的栈分配。一层 16×16 权重反向从 1.47 增至 28.85 毫秒。独立内核把该层恢复到 1.47 毫秒。固定 SEW-ResNet18 的一次输入，十个多路卷积层的权重梯度都与旧版逐值一致。SM86 和 SM89 两次构建中，18 个训练分块的栈与本地内存用量都为零。

用相同工具链和 ABI 单独编译 `520c319` 的扩展，只加载可信本地文件。完全重合实验加上 `--coincident` 并更换输出文件名。

```bash
python -m tools.check_dw_resources ./snngrow_backend*.so --require-zero-stack
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --dw --streams 2 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 \
  --baseline ../prior/snngrow_backend*.so --output independent.json
```

单张 RTX 3090 测四轮，FP32 关闭 TF32。位打包输入、预求和稠密对照及输出梯度均在计时前就绪。NVML 测量限载 CUDA Graph 重放期间的整卡能耗。各列独立取中位数。完全相同时，两组能耗范围 413–487 mJ 和 483–573 mJ 有小幅重叠。

</details>

</details>

<details>
<summary>P9.21 可复用的计数索引</summary>

### 什么时候值得为计数建索引？

![原始位流、直读与分块索引的延迟、能耗及功率](docs/research/indexed-gates-zh.svg)

**多个滤波器复用同一份已脱离梯度链的和**时，可以尝试分块索引。每 32 个通道为每四行及相邻边界行记录重叠和相同标记。两张连续位图分别表示至少发放一次、恰好发放两次。权重反向直接读取这两张位图，前向配合 CUTLASS 权重分块复用标记，保留有序 FP32 加法。

128 帧时，索引在两张位图上增加 16,384 字节，总计 2,113,536 字节（+0.78%）。下文的三进制传输载荷为 1,677,722 字节。80% 独立发放时，复用索引从三进制直读的 725 降到 **708 微秒**。两路完全相同时从 690 降到 **676 微秒**。原始双路分别为 703 和 677 微秒，能耗范围与索引路径重叠。普通训练继续使用原始位流。独立输入时，预先求和的 cuDNN 用时 328 微秒、消耗 210 mJ，索引路径为 708 微秒、368 mJ。稠密对照未计入输入构造成本。

<details>
<summary>一次准备，供多个滤波器复用</summary>

收到 `PackedAddPair` 消息时也可调用 `msg.prepare()`。索引留在同一块 GPU，输入变化时重新构建。带替代梯度的输入保留原路径。输入 32×32，共享 3×3 卷积，步长 1、填充 1、膨胀率 1、单组、无偏置。输入和输出通道数分别为 32 和 8 的倍数。FP32 主权重可搭配 FP16/BF16 自动混合精度。

```python
import torch
from snngrow.experimental import PackedAddPair, PackedConv2d, PackedSpikes

a, b = [PackedSpikes.from_bool(torch.rand(8, 64, 32, 32, device="cuda") < .8)
        for _ in range(2)]
tiles = PackedAddPair.prepare_from_spikes(a, b)
filters = [PackedConv2d(64, 64, 3, padding=1, bias=False, device="cuda")
           for _ in range(2)]
loss = sum(tiles.conv2d(f).square().mean() for f in filters)
loss.backward()
assert all(f.weight.grad is not None for f in filters)
```

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 2 --batches 128 --rate .8 --pair --indexed --pairs 4 \
  --seconds .6 --duty .36 --output indexed.json
```

完全重合的输入加上 `--coincident` 并更换文件名。RTX 3090 上用 CUDA Graph 做四轮配对测量，目标占空比 36%。只有建索引加卷积一行计入从两路位流构建索引的开销，不计传输和收到三进制消息后转换索引的成本。整卡能耗含限载等待。

</details>

</details>

<details>
<summary>P9.20 三进制直读与 P9.19 传输实验</summary>

### 卷积能直接读取压缩计数吗？

![独立与全重合双路输入的卷积时间、整卡能耗及功率](docs/research/compressed-conv-zh.svg)

**同一张卡上建议保留两路原始位流。** 如果接收方已经拿到脱离梯度链的三进制和，现可用 `msg.conv2d(conv)` 直接读取。128 帧时，输入和权重就绪后的前向增量显存从 **34 降到 32 MiB**。原始位流仍更快，直读只在显式调用时启用。

80% 发放率下，独立输入直读 **725 微秒**，先解码 **720 微秒**，预先求和的 FP32 cuDNN **327 微秒**。两路完全相同时分别为 **690、694、328 微秒**。两种输入直读耗能分别为 373、331 mJ，先解码为 363、333 mJ，测量范围重叠。计入同卡编码，直读耗时分别为 740、706 微秒。

每个线程块按行读取七到八字节，在共享内存恢复两张门控位图，供八个输出通道使用。重合的门控共用一次判断。计数为二时仍按顺序做两次 FP32 加法，保留每次舍入。即使两路完全重合，仍需逐行解码。单独用 CUDA Event 测量时，32 行中有 24 行相同的直读耗时 697 微秒，每 16 个通道有 12 个相同为 713 微秒。独立输入换三个种子，直读比先解码慢 0.6%–0.8%。三条位打包路径结果逐位相同。

<details>
<summary>直读接口与复现方法</summary>

输入形状为 `[..., C, 32, 32]`，输入通道数为 32 的倍数，输出通道数为 8 的倍数。共享 3×3 卷积使用填充 1、步长 1、膨胀率 1、单组、无偏置。主权重使用 FP32，可开启 FP16/BF16 自动混合精度。支持 eager 和 CUDA Graph 重放。权重反向按需解码两张位图，已脱离梯度链的消息不传输入梯度。其他形状可用 `msg.as_terms()` 配合 `packed_terms_conv2d`。

```python
import torch
from snngrow.experimental import PackedAddPair, PackedConv2d, PackedSpikes

a, b = [PackedSpikes.from_bool(torch.rand(8, 64, 32, 32, device="cuda") < .8)
        for _ in range(2)]
msg = PackedAddPair.from_spikes(a, b)
conv = PackedConv2d(64, 64, 3, padding=1, bias=False, device="cuda")
current = msg.conv2d(conv)
current.square().mean().backward()
assert conv.weight.grad is not None
```

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --rate .8 --streams 2 --batches 128 --pair --pairs 6 --seconds .6 \
  --duty .36 --output independent.json
```

完全重合的测试加上 `--coincident` 并更换输出文件名。RTX 3090 关闭 TF32，CUDA Graph 目标占空比 36%，能耗含限载等待，每种输入测六轮取中位数。另测部分重合时使用 CUDA Event，随机轮换 23 轮，每轮三次调用。这里均不计主机传输。

</details>

### 两路脉冲何时值得合并传输？

![锁页内存往返及编解码成本](docs/research/pair-transport-zh.svg)

只有在**接收方只需要和**且输入已脱离梯度链时，才使用 `PackedAddPair`。每字节存五个三进制数位，先出现的位置放在低位。每位记录零、一次或两次发放。形状单独传递，末尾不足五位补零。解码直接写出“至少一路发放”和“两路都发放”两个单比特平面，交给共享无偏置权重的 `packed_terms_conv2d`。需要区分来源、分别使用权重或跨边界反传时，保留两路原始脉冲。

128 帧的载荷从 **2,097,152 降到 1,677,722 字节**。同一块 GPU 经主机锁页内存往返，预编码后仅传输需 143.5 微秒，计入编解码需 **183.5 微秒**。两路分开传为 188.0 微秒，已连续存放则为 177.3 微秒。设备内解码再卷积为 725.0 微秒，原始输入直接卷积为 709.0 微秒。建议同卡层间保留原布局，在带宽受限或能复用编码时评估新格式。本次未测网络传输。

基准使用预分配的拷贝缓冲区和本地产生的可信数据。CUDA Event 交替计时 25 轮，每轮 5 次。接收外部载荷时，公开构造函数会复制、校验，可能触发 CUDA 同步。示例仅为核验结果解包。

```python
import torch
from snngrow.experimental import PackedAddPair, PackedSpikes

a, b = [PackedSpikes.from_bool(torch.rand(2, 13) < 0.8) for _ in range(2)]
msg = PackedAddPair.from_spikes(a, b)
received = PackedAddPair(msg.payload, msg.shape)
u, v = received.as_terms()
assert torch.equal(u.unpack().int() + v.unpack(), a.unpack().int() + b.unpack())
```

```bash
python -m tools.benchmark_pair_transport --batches 16 128 --output pair.json
```

</details>

<details>
<summary>P9.18 卷积与小尺寸权重梯度</summary>

### 位打包卷积与 cuDNN 还有多少差距？

![四种发放率下单、双、三路独立脉冲卷积的延迟](docs/research/cifar-firing-zh.svg)

**发放率 80%** 时，相对 `14ad843`，单、双、三路配对延迟降幅的中位数分别为 **6.4%、2.6%、7.8%**。相对 cuDNN 的耗时倍数中位数分别从 1.21 降到 **1.13**、从 2.24 降到 **2.18**、从 1.95 降到 **1.80**。稠密对照从预先求和的数值输入开始计时，位打包卷积直接读取各路单比特脉冲。双路的差距仍最大。

单路卷积用一次 warp 投票筛出活跃通道，复用卷积位置对应的位选择器。有序 ADD 在整个 warp 的各重叠平面都有工作时统一选择执行路径，在寄存器中用带谓词的 FP32 加法逐次累加重合脉冲。33 组新旧输出完全一致，另有 72 组跨精度检查逐位相同。

![高发放率卷积的活跃耗时、平均功率和单次能耗](docs/research/firing-energy-zh.svg)

单路能耗已接近预备好输入的 cuDNN。三路活跃耗时从 593 降至 546 微秒，整卡平均功率从 176 升至 195 瓦。新版双路能耗范围为 343–437 mJ，与旧版的 361–459 mJ 重叠。这四轮测量尚不能证明双路或三路节能。

<details>
<summary>发放率影响、算子能耗及复现方法</summary>

20% 发放率的三路回退 5.5%，0.1% 的单路回退 5.0%。80% 发放率的单路也有一个种子慢于上版。图中各列分别取中位数，正文的百分比和倍数先配对再取中位数。每个种子按 CUDA Event 交替测量 19 轮，每轮调用 3 次。80% 使用种子 918、1918、2918，其他发放率用 918。80% 的种子 918 先测 64 帧再测 128 帧，便于复现随机输入。RTX 3090、FP32、关闭 TF32，T×N=128。3×3 卷积有 64 个输入通道，步长 1 时输出 64 通道，步长 2 时输出 128 通道。

80% 发放率下，整卡能耗以 mJ/次计（上版 → 新版 / 预备好输入的 cuDNN）。单路 **232.4 → 192.0 / 191.9**，双路 **380.9 → 381.9 / 192.0**，三路 **296.2 → 302.7 / 161.4**。本次多路卷积提速没有带来节能。能耗实验独立进行，种子 914，CUDA Graph 限载回放四轮配对，目标占空比 36%，NVML 读数未扣除空闲功耗。

配对计时可加 `--baseline` 指向从 `14ad843` 编译、可信且 ABI 兼容的扩展，同时加 `--baseline-ordered`。能耗对照只加 `--baseline`。

```bash
python -m tools.benchmark_cifar_tiles --ordered --wide-only --include-single \
  --batches 64 128 --seed 918 --rate .8 --repeats 19 --inner 3 --output high-rate.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 1 2 3 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 --output board.json
```

</details>

### 卷积权重梯度加速了多少？

![CIFAR 后几层的单路卷积权重梯度耗时](docs/research/small-map-backward-zh.svg)

8×8、步长 1 时，每个线程在 CUTLASS 寄存器分块中让四个输入通道复用同一组输出梯度，读取三行位打包数据，按卷积位置取位。步长 2 和 4×4 的路径按批量调整循环展开。16×16 和 32×32 的试验未取得加速，保留原实现。部分 1×1 卷积等实值输入梯度仍用 cuBLAS 计算。

发放率 1%、6%、80%，总帧数 16、64、128、256。与 `14ad843` 相比，8×8 步长 1、8×8 步长 2、4×4 步长 1 的配对耗时降幅中位数分别为 **33.5%、6.7%、2.3%**。36 组单路权重梯度与旧版的 FP32 位表示全部相同，与 cuDNN 的最大绝对差为 4.03×10⁻⁵。256 帧、80% 发放率下，8×8 步长 1 仍需 944 微秒，cuDNN 为 509 微秒。可用 `python -m pytest -q tests/test_cifar_dw.py` 做正确性检查。

</details>

<details>
<summary>P9.17 部分重叠与 SEW-ADD 反向传播</summary>

### 部分重叠的位流可以共享哪些计算？

![双路和三路位打包卷积在部分共享、独立及完全相同输入下的前向耗时](docs/research/partial-overlap-zh.svg)

在 32×32 有序 ADD 卷积中，每个 warp 负责 4 行输出。内核逐通道比较这些行及卷积边界需要的位流并集和交集。两者相同时只判断一次脉冲门控，每路权重仍以原顺序分别累加。其他通道继续用重叠掩码。输入、残差和共享内存里都保持位打包。

**共享 12/16 个通道或 24/32 行**时，相对上版，双路延迟降低 3.5%–4.3%，三路降低 9.3%–9.5%。独立双路慢了 1.2%，完全相同的两组变化不足 0.4%。预先求和的 cuDNN 在部分共享时仍快 1.8–2.2 倍。它的计时从已生成的浮点输入开始。

<details>
<summary>复现部分重叠实验</summary>

RTX 3090，FP32，关闭 TF32。图中 T×N=128，每种输入打乱顺序交替测 19 轮，每轮 3 次，取 CUDA Event 中位数。加上 T×N=64 后，16 组新旧结果最大绝对差为零。另有 72 组 FP32、FP16、BF16 检查与原有序实现逐位相同。对比旧版时，用 `--baseline` 指向从 `90c2c11` 编译、可信且 ABI 兼容的扩展，并加 `--baseline-ordered`。用 `--shared-rows 24` 替换通道选项可测行共享。

```bash
python -m tools.benchmark_cifar_tiles --ordered --wide-only --seed 917 --shared-channels 12 \
  --batches 64 128 --rate .8 --inner 3 --repeats 19 --output partial.json
```

</details>

### 位打包 SEW-ADD 反向传播

![双路与三路脉冲卷积的权重梯度耗时](docs/research/sew-weight-gradient-zh.svg)

CUDA 启动时分别选择双路或三路实现，直接从打包字节读取脉冲，在寄存器内生成低位和进位掩码。相邻输入通道复用同一份 CUTLASS 输出梯度片段。低位逐个控制加法，进位窗口全空时跳过整段。仍按原来的 128 线程顺序归约 FP32 梯度。

T×N=256、发放率 6% 时，6 组 3×3 卷积的权重梯度延迟相对 `90c2c11` 降低 **1.5%–16.9%**，32×32 的 1×1 投影则**慢了 2.5%**。预先求和的 cuDNN 在图中 9 组里仍然更快。这里仅测权重梯度。整网反向还包括实值导数，Linear 和部分 1×1 卷积的输入梯度继续用 cuBLAS。

<details>
<summary>验证归约顺序并测试全部 9 种形状</summary>

T×N 为 128 或 256，发放率 1%、6%、80%。54 组权重梯度和上版逐位相同，与 cuDNN 的最大绝对差为 1.44×10⁻⁴。36 组 3×3 中有 35 组测得更快，各形状延迟降幅的中位数为 10.1%。18 组投影有 11 组更快，最差慢 4.2%。 使用已准备的输入，以 CUDA Event 交替计时 19 轮，每轮 3 次。添加 `--baseline` 并指向从 `90c2c11` 编译、可信且 ABI 兼容的扩展，可逐位比较 FP32 输出，包括正负零。使用 `--rate .01` 和 `--rate .8` 配合新文件名复测其他发放率。

```bash
python -m pytest -q tests/test_sew_backward.py
python -m tools.benchmark_cifar_tiles --operation dw --training-tiles --seed 917 \
  --batches 128 256 --rate .06 --inner 3 --repeats 19 --output gradients.json
```

</details>

</details>

<details>
<summary>P9.16 完全重合的位流分块</summary>

### 两路或三路完全重合时可以省掉什么？

![独立与完全重合位流的双路、三路卷积延迟](docs/research/coincident-latency.svg)

同一块中的位流逐位相同时，可以共用一次门控判断。P9.16 把异或结果的集体判断并入 CUDA 块内同步，保留每路单独的 FP32 加法。只要有一位不同，就走原来的重叠掩码路径。卷积始终读取打包字节，CUTLASS 分块承载寄存器数据。cuBLAS 继续用于实值 Linear 和部分 1×1 卷积的输入梯度。

发放率 80% 且掩码完全相同时，N=64 和 128 的四组延迟缩短 **8.4%–9.9%**。独立随机位流虽然有大量重叠，但几乎没有完全相同的块，额外判断使延迟增加 0.7%–1.6%。两种场景都慢于预合并输入的 cuDNN。48 组跨精度对照中新旧内核输出逐位一致。新旧配对时可传入 `--baseline` 指定用 `55ecb40` 编译、可信且 ABI 兼容的扩展，并加上 `--baseline-ordered`。下列命令去掉 `--coincident` 即可复测独立位流。

```bash
python -m pytest -q tests/test_ordered_add.py -k ordered_coincident_chunks
python -m tools.benchmark_cifar_tiles --ordered --wide-only --seed 916 --coincident \
  --batches 64 128 --rate .8 --inner 3 --repeats 19 --output coincident.json
```

</details>

<details>
<summary>P9.15 的大批量卷积和重叠率实验</summary>

### 大批量三路卷积

![三路 ADD 卷积在四个发放率和两个批量上的前向耗时](docs/research/ordered-latency.svg)

P9.15 直接读取三条位流。一个线程束通过一次 `__ballot_sync` 生成 16 个输入通道的重叠掩码，跳过确认为空的第二、第三位平面。CUTLASS 分块内仍按原顺序逐次累加 FP32 权重。新旧内核在 48 个跨精度和形状的对照中结果逐位相同。双路候选没有稳定收益，沿用原实现。

N=128 时，6% 发放率的延迟从 228.0 降至 **170.4 µs**，缩短 25.3%。80% 时只从 256.9 降至 **252.2 µs**，缩短 1.8%，cuDNN 为 130.4 µs。N=64 时对应降幅为 25.5% 和 2.7%。输入已准备好，cuDNN 使用预先相加的张量。不同轮次的时钟和调度会影响小幅变化。

### 为什么高发放率更费电？

![相同发放率下的重叠、合并开销与整卡能耗](docs/research/overlap-energy.svg)

**三路 80% 时，89.6% 的位置有至少两路同时发放。** 很少能跳过重复累加。图中整卡平均功率为 189 W，低于预合并 cuDNN 的 198 W，但每次执行和同步耗时 253 对 129 µs。两者占空比接近，所以每次前向消耗 **146.9 对 78.6 mJ**。若还需要先把三路浮点输入相加，cuDNN 路径升到 **139.8 mJ**。同一口径下，双路仍是 187.0 对 148.4 mJ。

**发放率相同也可能得出相反结论。** 三路各自独立发放 1% 时，位打包与预合并 cuDNN 分别消耗 50.9 和 74.7 mJ。三路共用同一掩码时变成 89.6 和 81.1 mJ。调度需要考虑重叠和输入是否已经合并。

<details>
<summary>测量方法、旧内核配对结果与复现命令</summary>

每个柱子使用四个交错窗口的 NVML 总能量除以总调用次数，包含同步、降温和静态功耗。每窗至少 1.2 秒，目标占空比约三分之一，每次 CUDA Graph 重放 8 次前向，最高采样温度 72°C。能耗约等于窗口平均功率乘以每次执行和同步时间，再除以占空比。图中三路 80% 一行比较同轮的三种输入准备方式。另一次新旧内核配对复测中，三路 80% 从 167.3 降到 159.5 mJ，6% 从 101.1 降到 82.6 mJ。对不同轮次只比较同组数据。

下列命令使用同一块空闲 GPU。将 `--rate` 改为 `.01` 并分别加上和去掉 `--coincident` 可对比重叠。复测旧版本可用 `--baseline` 指向由提交 `2cf6d64` 构建、可信且 ABI 兼容的扩展。每次使用新输出文件。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --batches 128 --pairs 4 --rate .8 --include-merge --output merge.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --batches 128 --pairs 4 --rate .06 --output sparse.json
```

</details>

</details>

<details>
<summary>P9.14 及更早版本的性能与能耗图表</summary>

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

</details>

### 训练图如何复用显存

![保存卷积结果的图池显存与单步时间](docs/research/graph-memory.svg)

对原先保存激活的训练块，紧凑图池现在保留 BN 前的电流，在反向时恢复电压轨迹，让不同层复用临时存储。20 批配对测试中，CIFAR-10 FP32 的图池从 678 降到 **424 MiB**，CIFAR-100 BF16 从 910 降到 **460 MiB**。单步增加 0.10 和 0.49 ms。选择完整卷积重算时，图池仍为 280 和 234 MiB。图池是分配器的一部分，整进程显存需另计。

训练参数组合为 `--bn-mode torch --memory-efficient false --graph-policy sgd --compact-pool`。完整重算用 `--memory-efficient true`。`dynamic` 初始按实测成本选择，若两个连续窗口均明显变慢且剩余训练足够长，在下一轮最多复测一次。

最后一轮验证前，训练器会释放不再重放的图和借用的梯度缓冲区。在两轮合成数据的 SEW-ResNet18 训练中（BF16，T=4，N=16，捕获 SGD），首次和末次验证前同步并清空空闲缓存后，分配器保留量从 466 降至 148 MiB，正好相差一个 318 MiB 的图池。此处比较验证前的常驻显存，训练峰值另计。

### 训练图能复用多少显存？

![SEW-ResNet18 的 CUDA Graph 私有池保留量](docs/research/graph-reservation-zh.svg)

紧凑显存池按大小分配块的实际占比细化初始块大小。SEW-ResNet18、T=2、批量 64、FP32 重算时，私有池保留量从 **278 降到 266 MiB**，其余五组持平。旧估算在六组中都高报了 2 MiB。通过 `graph.reuse_stats["pool_snapshot"]` 可查看分配器是否提供了图归属信息。缺少归属数据时仍使用估算。

上述批量 64 的冷启动搜索从捕获 5 次增加到 8 次，单次观测从 510 增至 532 毫秒。复用方案时只捕获 1 次。两次图更新中间插入半批 eager 更新，logits、损失、梯度、BN、参数和优化器状态都与确定性 eager 逐值一致。输入为合成脉冲，使用 torch BN 和带动量的 SGD。

```bash
python -m tools.probe_training_pool --batch-size 32 64
python -m tools.probe_training_pool --batch-size 32 64 --bf16
python -m tools.probe_training_pool --batch-size 32 64 --save-current
```

<a id="readout"></a>

### 只重算阈值附近的神经元，能减少多少翻转？

![输入层翻转、预测分歧和准确率变化](docs/research/amp-voltage-band-zh.svg)

两种精度独立选点。只要任一步复位前电压与阈值相差不超过 0.001，就从位打包 RGB 输入读取对应位置，按原顺序用 FP32 权重重算该神经元全部时间步的电流，再执行 BN 和复位。诊断限于评估模式下使用 torch BN 的 3×3 CIFAR 输入层。首批会与全输入层 FP32 结果核对选中位置的电流。

CIFAR-10 和 CIFAR-100 分别重算 **0.298% 和 0.238%** 的神经元时序，输入层翻转减少 **64.90% 和 74.32%**，末层只减少 3.50% 和 2.73%。CIFAR-100 消除了 3,613 次预测分歧，同时新增 3,466 次。12 个检查点中有 9 个预测分歧减少，10 个平均准确率下降。该功能仅用于诊断。选点比例没有计入探测、索引、全层 BN 和神经元重放的开销。

对同一检查点、同一编码输入分别用 FP16 和 BF16 推理。两个数据集各用三个种子（2026–2028）和两种训练精度，每个数据集的六个检查点重复使用同一批 5,000 张验证图像。原精度和全输入层 FP32 对照均复现上轮结果。

```bash
python -m tools.trace_amp_divergence runs --data ./data --dataset cifar100 \
  --seed 2026 --weights fp16 --stem-margin .001
```

<details>
<summary>P10.23 · 改变混合精度后，哪个脉冲最先翻转？</summary>

### 改变混合精度后，哪个脉冲最先翻转？

![首个翻转与仅输入层使用 FP32 的对照](docs/research/amp-first-flip-zh.svg)

对每个检查点固定权重和位打包输入，分别以 FP16 和 BF16 推理。所有对照的首个翻转都发生在**输入层**，绝大部分位于第一个时间步。首次翻转处，两侧复位前膜电位距阈值均不超过 0.001 的比例，在 CIFAR-10 和 CIFAR-100 上分别为 75.72% 和 51.12%。这里先按层的执行顺序，再按时间、通道和像素位置定位。

仅让输入层使用 FP32，首个分歧移到第一个残差块。CIFAR-100 有 3,770 次预测分歧消失，同时新增 3,308 次。分歧率从 **25.23% 降至 23.69%**，平均验证准确率略降。CIFAR-10 甚至有一个检查点从 410 次分歧增至 436 次。因此只将该设置用于诊断。

每个数据集使用上一轮完整训练中的六个检查点（三个种子、两种训练精度），重复使用相同的 5,000 张验证图像。12 组原精度验证分数全部复现。每个数据集共 30,000 次比较，样本之间有重复。上方的万张测试集数据比较的是各自独立训练的模型。

```bash
python -m tools.trace_amp_divergence runs --data ./data --dataset cifar10 --seed 2026 --weights fp16
```

对两个数据集、2026–2028 三个种子和两种训练精度分别运行。仅诊断时保存膜电位并展开异或掩码。诊断耗时与显存不代表正常推理或训练开销。

</details>

### FP16 与 BF16 从头训练

![两套数据从随机初始化开始训练的首轮结果](docs/research/amp-first-epoch-zh.svg)

已完成 12 组全宽网络从头训练实验。两个数据集分别用 2026、2027、2028 三个训练种子配对比较 FP16 和 BF16。验证种子固定为 2026，重新初始化带动量的 SGD，余弦调度 100 轮。每轮 704 批，保留末尾 8 张图。图中为**种子 2026 的第一轮快照**，四组都完成 704 次更新，零跳步。[完整曲线与测试结果](#results)见上文。

在 CIFAR-10 上，用上版原生内核和相同缩放配置复现首轮。同一种精度下，新旧模型、优化器、学习率调度器、缩放器及随机数状态逐值一致。这个对照验证了实现变更。FP16 与 BF16 本身的训练轨迹仍有差别。

<details>
<summary>复现一次训练并审核完整实验矩阵</summary>

```bash
run=runs/2026/fp16/cifar10
python -m snngrow.training --data ./data --output "$run" --device cuda \
  --dataset cifar10 --model sew_resnet18 --neuron if --add-backend ordered \
  --amp fp16 --amp-scale 128 --seed 2026 --validation-seed 2026 --val-size 5000 \
  --epochs 100 --batch-size 64 --steps 4 --lr .05 --bn-mode torch \
  --memory-efficient false --graph-policy eager --deterministic-cudnn \
  --numeric-policy exact --cifar-loader batch
python -m snngrow.training --eval-only --test --resume "$run/best.pt" > "$run/test.json"
python -m tools.summarize_amp_training runs --curves --require-clean --require-test
python -m tools.compare_amp_predictions runs --data ./data --dataset cifar10 --seed 2026
```

在 `runs/种子/精度/数据集` 下为每一组新建独立输出目录。BF16 改用 `--amp bf16` 并去掉 `--amp-scale`。CIFAR-100 改用 `--dataset cifar100 --model spiking_resnet18 --neuron plif --add-backend auto`。用 `--resume .../last.pt` 恢复，所有种子共用验证划分。训练结束后只用验证集选出的最佳检查点评估 10,000 张测试图。

Trainer 设置 `amp_scale=128` 后，FP16 在本训练周期内关闭常规的周期性增档，仍检测溢出并按需回退。省略参数保留默认动态缩放行为。配对曲线仅汇总所有指定种子都达到的轮次。训练中可省略两个 `--require-*` 标志，另查 `skipped_steps` 确认实际更新次数。

</details>

<details>
<summary>P10.20 混合精度梯度与短程微调</summary>

### 混合精度梯度对齐能保持几步？

![第一次和第十二次更新的梯度误差，以及恢复相同参数后的误差](docs/research/amp-trajectories-zh.svg)

**这批样本上，前五次更新的 36 对比较均在相对 L2 误差 10⁻⁵ 以内。** 第六次有 3 对超过 0.001，第十二次有 17 对超过 0.001。第十二步中位数为 6.25×10⁻⁶，最大值达到 1.44。将各对照恢复到位打包模型最后一次更新前的参数和 BN 缓冲区，所有误差都回到 **1.27×10⁻⁶ 以内**，logits 完全相同。回放可以定位当步差异，无法消除独立训练已经积累的优化器状态差异。

每个种子使用 192 张训练图和固定的 128 张验证图。48 条轨迹的训练损失都下降，验证损失只有 22 条下降。下表为三个种子的验证 top-1 均值。

| 数据与精度 | 初始值 | 位打包 | PyTorch | SJ torch | SJ CuPy |
|:--|--:|--:|--:|--:|--:|
| CIFAR-10 FP16 | 75.78% | 78.91% | 78.91% | 78.91% | 78.65% |
| CIFAR-10 BF16 | 76.56% | 80.47% | 80.73% | 80.73% | 80.47% |
| CIFAR-100 FP16 | 55.47% | 53.91% | 53.91% | 53.91% | 53.65% |
| CIFAR-100 BF16 | 56.25% | 53.91% | 53.13% | 53.13% | 53.13% |

<details>
<summary>复现独立更新与同状态回放</summary>

CIFAR-10 从 SEW-ResNet18 IF 第 95 轮检查点出发，CIFAR-100 从 Spiking ResNet18 PLIF 第 99 轮检查点出发。T=4。各后端使用独立的新 SGD 状态，动量 0.9。种子改变训练顺序、增强和频率编码。跨后端和精度的训练输入及标签一致。FP16 损失缩放为 128，BF16 为 1。

稠密对照使用下文的补行、FP32 累加与 PLIF 局部舍入设置。各自的最终权重和 BN 缓冲区均由同一个位打包模型评估。数值对齐实验与 FP32 性能测试分别进行。

```bash
python -m tools.probe_amp_convergence --resume runs/c10/best.pt --data ./data \
  --amp fp16 --seeds 4101 4102 4103 --batch-size 16 --updates 12 \
  --lr .001 --val-offset 4800 --val-batches 8 --output drift-c10-fp16.json
```

更换检查点并用 `--amp bf16` 重复测试，每次使用不同输出文件。默认还会使用同一套权重和缓冲区复算最后一次梯度，不执行额外更新。

</details>

### 再训练 128 步，降低学习率有用吗？

![位打包模型两档学习率的训练与验证损失](docs/research/amp-finetune-zh.svg)

24 次微调的训练损失都下降了。重新初始化 SGD，学习率为 0.001 时，**12 次验证损失全部上升**。降到 0.0001 后，有 6 次验证损失下降，8 次验证 top-1 持平或提高。CIFAR-10 BF16 平均提高 1.30 个百分点，CIFAR-100 BF16 仍下降 1.69 个百分点。

| 位打包模型 | 起点 | 学习率 0.001 | 学习率 0.0001 | 0.0001 时三种子范围 |
|:--|--:|--:|--:|--:|
| CIFAR-10 FP16 | 78.71% | 76.56% | 79.36% | 79.10–79.69% |
| CIFAR-10 BF16 | 78.91% | 76.82% | 80.21% | 79.49–81.45% |
| CIFAR-100 FP16 | 50.20% | 48.31% | 50.59% | 49.61–51.17% |
| CIFAR-100 BF16 | 51.76% | 48.70% | 50.07% | 49.61–50.39% |

表中为固定 512 张验证图上的三种子均值。每次使用 2,048 张训练图，跨学习率和精度的输入哈希一致。验证集范围与上方 12 步实验不同。这里检验的是从已有检查点继续训练时对学习率的敏感性，从头训练的混合精度多种子收敛仍待验证。

```bash
python -m tools.probe_amp_convergence --resume runs/c10/best.pt --data ./data \
  --amp bf16 --backends packed --seeds 4101 4102 4103 --batch-size 16 \
  --updates 128 --lr .0001 --val-offset 4480 --val-batches 32 --output c10-bf16-low.json
```

</details>

<details>
<summary>P10.19 PLIF 局部舍入与检查点验证</summary>

### 保留 CuPy 全局设置，PLIF 还能对齐吗？

![局部舍入前后的阈值翻转、预测变化与梯度误差](docs/research/plif-local-zh.svg)

在下文的 cuDNN 补行对照中可以。只对指定模型的 17 个 CuPy PLIF 神经元层调整充电计算，先对 FP32 乘积舍入，再加到膜电位。CIFAR-100 两种精度合计 **315,292 次阈值翻转、6 次预测变化，均降到零**。CIFAR-10 使用 IF，直接复用补行对照。进程全局编译选项和 SpikingJelly 反向核保持原样。

三种对齐配置的脉冲、logits 和损失均与位打包模型一致，整网梯度最大相对 L2 误差 **1.32×10⁻⁶**，BN 缓冲区最大绝对差不超过 **5.97×10⁻⁸**。这里固定检查点，以训练模式运行普通 AMP 分类头。默认 AMP 仍可能出现分歧。此项没有更新权重，不能判断训练收敛。

<details>
<summary>复现实验或只在指定模型启用局部舍入</summary>

用 `from snngrow.experimental import rounded_cupy_plif` 导入，在 `with rounded_cupy_plif(model, require_all=True):` 作用域中执行前向。适用于 SpikingJelly 0.0.0.0.14 的 FP32 多步 CuPy PLIF，同一模型在该作用域中不要并发调用。对齐实验还需舍入卷积权重、保持 FP32 累加，并为指定小尺寸 cuDNN 卷积补行。

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 \
  --skip 292 --max-eval-batches 300 --local-plif --require-local 1e-5 \
  --require-aligned 1e-5 --output local-c10-fp16.json
```

改用 BF16 并更换输出文件名重复测量。CIFAR-100 更换检查点并改用 `--add-backend auto`。验证集第 293–300 批，每个数据集 128 张图，两种精度复用相同输入。T=4，每个后端共 32 批、1,199,570,944 个阈值位置。

</details>

</details>

<details>
<summary>P10.18 保留 cuDNN 的补行对照</summary>

### 混合精度对照能否保留 cuDNN？

![训练模式下相对位打包模型的阈值与梯度差异](docs/research/amp-cudnn-zh.svg)

本次两套网络在测试硬件上可以做到。权重按 AMP 精度舍入，累加、BN、神经元与主权重梯度保留 FP32。在 4×4、8×8 和 16×16 特征图的步长 1、3×3 卷积中，给输入和滤波器底部各补一行零。数学结果和输出形状不变，cuDNN 归约方式改变。PyTorch 和 SpikingJelly torch 的阈值翻转均降为 **0**。旧版仅在 8×8 和 16×16 关闭 cuDNN 的方案，三种对照仍各有 1,031 次翻转。

保留原编译选项时，SpikingJelly CuPy 补行后仍有 **370,652 次翻转，11 次分类改变**。关闭神经元乘加融合后，该对照也实现零翻转。三种对齐配置的整网最大梯度相对 L2 小于 **1.291×10⁻⁶**。这些设置用于稠密对照，位打包训练路径保持不变。默认 AMP 仍可能出现分歧。

<details>
<summary>在调试批次以外复现</summary>

数值分支可用 `dense_gate_conv2d(x, w, padding=1, pad_kernel_row=True)`。补行会增加计算量，也可能改变算法选择。单独测量 8×8、256 通道、FP16 的前向加反向，默认 FP32 累加耗时 403 微秒，补行后 1,142 微秒，关闭 cuDNN 时为 1,559 微秒。结果受硬件、布局和库版本影响。

每种数据集和精度各运行两次，使用不同输出文件。第二段改为 `--skip 288 --max-eval-batches 292`。另一种精度使用 `--amp bf16`，CIFAR-100 更换检查点并使用 `--add-backend auto`。固定检查点、T=4、训练模式，普通 AMP 分类头，不更新参数。跨精度输入相同。每个后端共 32 批，1,199,570,944 次阈值判断。CuPy 的 BF16 基线使用 FP32 神经元，另设 `--fmad=false` 对照。误差门限只用于有序参考。

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 \
  --skip 284 --max-eval-batches 288 --native-fp32 --probe-small --probe-cudnn \
  --require-aligned 1e-5 --output heldout-c10-fp16.json
```

</details>

</details>

<details>
<summary>P10.17 原生 AMP 对照</summary>

### 原生 AMP 能保持相同的脉冲吗？

![与位打包模型相比的阈值翻转和梯度分歧](docs/research/native-amp-zh.svg)

每个后端共 32 批、**1,199,570,944 次阈值判断**。累加、BN、神经元和主权重梯度保留 FP32 后，相对位打包模型，PyTorch 的翻转从 14,164,177 降至 164,824，SpikingJelly torch 从 12,557,415 降至 164,824，SpikingJelly CuPy 从 13,232,727 降至 256,131。关闭 CuPy 神经元乘加融合后也降至 164,824。

16×16 诊断在前半组全部消除翻转。后半组三种对照仍各有 **2,338 次翻转**，集中在 CIFAR-10 BF16 第 273 批，最早出现在 `layer3.0.second.cell`。分类预测全部一致，但最大梯度相对 L2 为 **0.0271**。严格核验可用全有序参考，本轮**零翻转**，最大梯度相对 L2 为 **1.205×10⁻⁶**。诊断结果不能保证原生 AMP 普遍等价。

将诊断范围扩到 8×8 和 16×16 后，每个后端的 32 批都达到**零翻转，最大梯度相对 L2 小于 1.690×10⁻⁶**。扩大范围的决定用到了第 273 批。另测 CIFAR-10 BF16 第 277–280 批，两种范围均为零翻转。这四批未计入图表。

<details>
<summary>精度策略、诊断对照与复现步骤</summary>

`dense_gate_conv2d` 是面向 PyTorch 对照和混合网络数值分支的**稠密参考算子**。保留原卷积形状，FP32 主权重先按 AMP 精度舍入，供前向和输入梯度使用。电流累加和主权重梯度保留 FP32。传入 FP32 张量，使用 FP32 的 BN 和神经元，对照时关闭 TF32。位打包层仍直接读取脉冲比特，参考算子不会替换它们。

`--native-fp32` 在原生及有序结果之外增加上述对照。这里的 SpikingJelly CuPy 不支持原生 BF16 神经元，BF16 基线改用 FP32 神经元。单独的 CuPy 编译对照使用 `--fmad=false`。`--probe-small` 为 3×3 卷积增加两组局部关闭 cuDNN 的对照。第一组只处理 16×16 输入，第二组同时处理 8×8 和 16×16 输入，均保留原形状。第一组在第 269–272 批定位，以第 273–276 批复核。第二组是在检查第 273 批后补充的。`--require-aligned` 只检查有序参考路径。

两个 CIFAR 检查点都要另测 `--amp bf16`。CIFAR-100 设为 `--add-backend auto`，对应更换权重和输出文件。固定权重、训练模式、普通 AMP 分类头，T=4、每批 16 张，不更新参数。相同验证图片分别测两种精度。分类改变指相对位打包模型的预测差异，梯度误差按取消缩放后的全网参数计算相对 L2。

```python
import torch
from snngrow.experimental import dense_gate_conv2d

x = torch.randn(4, 8, 16, 16, device="cuda")
w = torch.randn(16, 8, 3, 3, device="cuda", requires_grad=True)
with torch.autocast("cuda", dtype=torch.float16):
    current = dense_gate_conv2d(x, w, padding=1)
current.square().mean().backward()
assert current.dtype == w.grad.dtype == torch.float32
```

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 \
  --skip 268 --max-eval-batches 276 --native-fp32 --probe-small \
  --require-aligned 1e-5 --output c10-fp16.json
```

</details>

</details>

<details>
<summary>P10.16 及此前版本的 FP32 分类头与 PLIF 梯度</summary>

### 混合精度梯度在哪些条件下能对齐？

内置网络用 `create_model("sew_resnet18", fp32_readout=True, device="cuda")`、`Trainer(..., fp32_readout=True)` 或命令行 `--fp32-readout`。自定义网络可将最后的 `nn.Linear` 换成 `snngrow.experimental.FP32Readout`。开启 autocast 时，池化后的分类头、logits 及分类头梯度使用 FP32。突触仍接收位打包输入，权重沿用混合精度策略。主参数须保留 FP32。旧检查点默认使用原有 autocast 行为。

固定 FP32 池化特征，分类头在 **24/24 批**中与独立 FP32 投影的 logits、输入发放率梯度、权重和偏置梯度完全一致。输入此前已发生的舍入无法恢复。表中两列整网结果都使用 FP32 分类头，列出相对位打包网络的最大梯度相对 L2 误差。

| 验证集 · 精度 | 原 AMP 分类头 | FP32 分类头 | 对齐参考整网 | 原生后端整网¹ |
|:--|--:|--:|--:|--:|
| CIFAR-10 · FP16 | 1.59e-3 | 0 | 1.12e-6 | 0.872 |
| CIFAR-10 · BF16 | 6.79e-3 | 0 | 1.12e-6 | 0.983 |
| CIFAR-100 · FP16 | 7.76e-4 | 0 | 8.74e-7 | 0.793 |
| CIFAR-100 · BF16 | 5.43e-3 | 0 | 8.98e-7 | 0.760 |

**对齐参考下，阈值翻转为零，BN 缓冲区、logits 及损失全部一致**，整网梯度最大相对 L2 误差为 1.125×10⁻⁶。原生卷积和神经元的运算次序仍可能改变发放决策，单独提升分类头精度无法消除这部分分歧。

<details>
<summary>检查方法、后端限制与复现</summary>

RTX 3090 上，每行使用验证集第 263–268 批，训练模式，96 张图，T=4，N=16，不更新参数。四组共对每个对齐后端检查 899,678,208 个脉冲位置。FP16 的损失缩放为 128，BF16 为 1。整网按全部参数合并计算相对 L2，分类头按上述三组导数合并计算，取各批次及适用后端中的最大值。

¹ PyTorch 和 SpikingJelly torch 保留各自内核。原生 SpikingJelly CuPy 只测得 FP16，BF16 的 CuPy 对照单独使用 FP32 神经元。对齐参考遵循位打包门控顺序和精度策略。SM86、cuDNN 9.1 上，T×N=64、128 通道、16×16 的一组卷积发生了归约顺序变化。稠密诊断对照为这个形状交错插入第三个零列。位打包训练内核无需补列。测 PLIF 时换成 CIFAR-100 检查点和 `--add-backend auto`。换用 `--amp bf16` 重测时请指定新文件名。

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 --skip 262 \
  --max-eval-batches 268 --fp32-readout --require-aligned 1e-5 --output readout.json
```

</details>

### PLIF 重算怎样保留梯度精度？

![PLIF 精确重算与原缓存、原重算的耗时和增量峰值对照](docs/research/plif-replay.svg)

旧版 PLIF 保存激活与重算时对衰减参数采用不同的归约顺序。P10.15 统一为每块 256 个线程的归约树。对 CIFAR-100 的第 255–262 个验证批次做训练态对照，每种精度 128 张。FP32、FP16 和 BF16 共 24 组，重算与保存路径的**全部参数梯度逐位相同**，旧版为 0/24。测试过程中禁用了脉冲解包。

T=4、N=16、64 通道、32×32 时，原缓存路径会临时重建电压和替代梯度轨迹。直接重算将这一步从 69.63 降至 **29.37 µs**，增量峰值从 48.02 降至 **16.02 MiB**。原先允许归约舍入差异的普通重算为 24.47 µs。图中仅测 BN 后电流到神经元反向这一步。

<details>
<summary>区分 SNNGrow 自身一致性、CuPy 重复性和跨后端误差</summary>

在另 8 批 CIFAR-100 数据上，SpikingJelly CuPy 对齐参考的 PLIF 梯度重复两次，使用原子累加时 0/24 组逐位相同。诊断适配器先写出每块的部分和再统一归约，24/24 组逐位相同。对齐参考与位打包网络之间的约 8.56 亿个阈值判断位置未出现翻转，最大整网梯度相对 L2 误差为 6.60×10⁻⁷。此适配器只用于诊断，原生后端仍可能分歧。BF16 对照沿用 FP32 神经元。

```bash
python -m pytest -q tests/test_replay_cuda.py -k plif_native_bn_replay_exact_vjp
python -m tools.compare_cifar_thresholds --resume runs/c100/best.pt --data ./data \
  --bn-mode torch --add-backend auto --batch-size 16 --amp fp16 --skip 246 \
  --max-eval-batches 254 --repeat-plif --require-aligned 1e-5 --output plif.json
```

</details>

### 为什么前向相同，梯度仍可能不同？

将两个 18 层模型分别以 FP32、FP16、BF16 在验证批次 217–244 上训练态前后向，每组 448 张。三个对齐参考共用相同输入，对约 **63 亿个阈值判断位置**逐一比较。未观察到阈值翻转、logits、损失或 BN 统计量偏差，整网参数梯度最大相对 L2 误差为 **7.21×10⁻⁷**。这组检查固定了卷积归约、精度和神经元算术，原生后端没有同等保证。

<details>
<summary>分开检查卷积布局、权重梯度舍入和神经元乘加</summary>

- 批次 217–236 的 FP16 对照保留常规 cuDNN 布局时，两套网络分别出现 4,550 和 87,973 次翻转。改变权重梯度的舍入位置，即使 logits 一致，FP16 和 BF16 的相对梯度误差也可达到约 2.08×10⁻⁴ 和 1.66×10⁻³。
- 批次 237–244 的 CIFAR-100 PLIF 对照固定布局，仅改变 CuPy 神经元的乘加融合。允许融合时，FP32 和 BF16 分别出现 179,172 和 283,731 次翻转。禁用后两者均为零。原生 SJ CuPy 不支持 BF16，这里使用 FP32 神经元适配。PLIF 标量梯度仍受归约顺序影响。
- 下方命令会保留原生对照，仅对对齐参考执行容差检查。CIFAR-100 更换检查点并使用 `--add-backend auto`。

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 \
  --skip 216 --max-eval-batches 244 --factorize --require-aligned 1e-5 --output thresholds.json
```

</details>

</details>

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

- **P9.33** · [原生通道位流](#results-933)，IF 直接生成通道位流，前向与权重反传复用位面。
- **P9.32** · [卷积窗口与通道位面复用](#results-932)，对齐 AMP 舍入并比较共享负载下的训练表现。
- **P9.31** · [混合精度位打包卷积](#results-931)，比较两种 cuDNN 布局及三个种子的整网训练。
- **P9.30** · [复用脉冲位判断](#results-930)，对比三种子的整网精度、吞吐、显存与能耗。
- **P9.29** · [通过位面复用加速权重梯度](#results-929)，接入 IF-BN 反向融合，按通道重算并实测训练。
- **P9.28** · [优化反向传播并验证整网 SGD](#backward-928)，对比层间融合和阈值重算。
- **P9.27** · [按窗口占用调度三路卷积](#transport)，验证单内核推理和整网训练。
- **P9.26** · [三路全零窗口跳过](#windows-926)、真实发放率回放、硬件计数与局部梯度验证。
- **P12.12** · 按独立运行窗口观测在线推荐，增加切换门槛和预算检查。
- **P11.21** · 复用投影权重梯度，支持单批次异步预取和按后端测量。
- **P10.24** · 在阈值附近选择性重算完整神经元时序。
- **P9.25** · 用两个计数位复用三路位流，保持加法顺序。
- **P12.11** · 按加载等待时间匹配能耗实测，统计重复采样下的选择稳定性。
- **P11.20** · 让更多线程参与权重梯度归约，CIFAR 图像直接写入页锁定内存。
- **P10.23** · 按层和时间步定位阈值翻转，单独检验输入层精度的影响。
- **P9.24** · 高发放率三路有序卷积复用位面地址。
- **P12.10** · 把实测验证窗口纳入预算，列出可行策略及能耗区间重叠情况。
- **P11.19** · 连续残差块共享梯度，逐步核对两套网络的 SGD 更新。
- **P10.22** · 完成 12 次从头训练，固定权重或推理精度复核预测一致性。
- **P9.23** · 双路、三路权重反向复用寄存器位面，覆盖两种卷积步长。
- **P12.9** · 按实测工作负载匹配三种执行策略，分别限制时间、能耗和两阶段显存。
- **P11.18** · SEW-ADD 投影分支共享输入梯度，重复载体保留原有累加顺序。
- **P10.21** · 从随机初始化配对验证 FP16 与 BF16，检查实际更新、跳步、断点和共同训练轮次。
- **P9.22** · CUDA 寄存器内双路位面滑窗优化卷积权重反向，新增编译产物栈空间检查。
- **P12.8** · 用配对实测数据选择 eager 或带 SGD 的训练图，分别检查训练和初始化显存预算。
- **P11.17** · 批量读取并增强 CIFAR 输入。池化与 IF/PLIF 反向之间直接传递广播梯度。
- **P10.20** · 比较四种后端的独立训练轨迹，用相同状态复算梯度，并用三个种子检查两档学习率。
- **P9.21** · 为可复用的双路脉冲和建立分块索引，对比权重反向、延迟和整卡能耗。
- **P12.7** · 推迟分配动量缓冲区，连续梯度只在选定图池后录制 SGD。
- **P11.16** · 融合末端位流计数、全局平均池化与多路相加，反向共用输入梯度。
- **P10.19** · 在指定 CuPy PLIF 模型内分开舍入充电乘法和加法，新增跨后端误差检查。
- **P9.20** · CUDA 卷积直接读取压缩计数，测量编码、重叠、共享内存与整卡能耗。
- **P12.6** · 按图归属实测私有池，细化初始分配量，复用实测方案。
- **P11.15** · 相邻权重梯度共享同一次位判断，单独记录训练与捕获的显存保留峰值。
- **P10.18** · 保留 cuDNN 的补行对照，用新批次分离 CuPy 神经元运算差异。
- **P9.19** · 双路有序卷积跳过空通道，评测每字节五个计数的精确求和传输格式。
- **P12.5** · 复用训练策略，短任务跳过高成本探测，报告实际捕获和回本开销。
- **P11.14** · 四通道复用输出梯度，增加包含 SGD 的整轮训练图评测。
- **P10.17** · 在原生卷积布局下对照 AMP 与 FP32 累加策略，保持相同权重。
- **P9.18** · 使用 warp 投票和带谓词的 FP32 加法优化高发放率卷积。
- **P12.4** · 自定义位打包分类器支持显式启用训练图和自动校准。
- **P11.13** · 优化 SEW-ADD 权重梯度，汇总匹配输入的多轮训练指标。
- **P10.16** · 混合精度可选 FP32 分类头，分离分类头与整网梯度检查。
- **P9.17** · 有序 ADD 支持逐通道、分行检测局部共享。
- **P12.3** · 注册自定义分类器，支持混合精度、续训和预测。
- **P11.12** · 增加完整训练轮次与验证的整卡能耗，单独统计反向和 SGD。
- **P10.15** · 统一 PLIF 的梯度归约，增加 SpikingJelly CuPy 固定顺序诊断。
- **P9.16** · 完全重合的位流共享门控，校准同时考虑多个批次的重叠程度。
- **P12.2** · 支持模型实例、轮末回调、原地续训、在线评估和流式预测。
- **P11.11** · 末轮验证前释放训练图。推理支持按样例选路，并提供与 PyTorch 图同口径的能耗测试。
- **P10.14** · 将卷积布局、BN 精度、权重梯度舍入和神经元乘加拆开验证。最终扩展另测批次 245–246 的六组对照，约 4.50 亿个阈值位置无翻转，最大相对梯度误差 6.87×10⁻⁷。
- **P9.15** · 按通道跳过没有重叠的位平面，补充同发放率、不同重叠和输入合并成本的配对实验。
- **P12.1** · 统一 `CIFARData`、`create_model` 和 `Trainer`。两套旧权重在新版安装包上完整复测，测试准确率为 78.97% 和 51.19%。这两个数来自种子 2026。
- **P11.10** · 跨层复用图池，按需恢复 IF 和 PLIF 的反向轨迹。两套真实数据的 BF16 短训各 4 步，捕获 SGD 并中途恢复后，参数、BN、优化器与随机数状态和 eager 完全相同。
- **P10.13** · 对照 PyTorch、SpikingJelly torch 和 CuPy。18/34 层、FP32/FP16/BF16 共 12 组，每组 512 张。对齐归约、精度与神经元实现后，约 194 亿次阈值判断中未观察到翻转，最大参数梯度相对 L2 为 3.58×10⁻⁶。默认后端仍有翻转和明显梯度差异。原生 SJ CuPy 不接受 BF16，另测 FP32 神经元适配。34 层仅用 128 张真实图片做过 8 步预训练，尚无收敛结论。
- **P9.14** · 优化双路和三路位流分块。新旧算子在 144 组跨精度对照中逐位相同。集成后的扩展又在 12 组新批次与 6 组小批次上通过对齐参考检查。
- **P9.13** · 完成两套 CIFAR 网络各三个种子的训练，以及上文的跨后端推理与反向评测。

**P9.33** Windows CPU 通过 982 项、跳过 1,886 项。独立 Linux CPU wheel 通过 985 项、跳过 1,883 项。RTX 3090 的 SM86 CUDA wheel 按温度分段运行全量测试，按唯一测试 ID 汇总为 3,057 项通过、5 项跳过。SM89 Linux CUDA wheel 完成构建和导入检查。

**P9.32** Windows CPU 通过 965 项、跳过 1,855 项。独立 Linux CPU wheel 通过 968 项、跳过 1,852 项。RTX 3090 的 SM86 CUDA wheel 通过 3,009 项、跳过 5 项。SM89 Linux CUDA wheel 完成构建和导入检查。

**P9.31** Windows CUDA 全量测试通过 2,893 项，跳过 27 项。Windows CPU 通过 949 项、跳过 1,822 项。独立 Linux CPU wheel 通过 952 项、跳过 1,819 项。CUDA 11.8 编译通过 SM86 和 SM89，Linux SM89 wheel 中的新内核也在本机 WSL 下完成启动验证，未在服务器显卡执行。

**P9.30** 在 RTX 4060 Laptop 上运行 Windows CUDA 全套测试，通过 2,823 项、跳过 27 项。环境为 Python 3.13、PyTorch 2.6.0+cu124、CUDA Toolkit 12.8 和 triton-windows 3.2.0.post21。Windows CPU 通过 932 项、跳过 1,769 项。独立安装的 Linux CPU wheel 通过 935 项、跳过 1,766 项。Linux CUDA wheel 已构建，扩展与源码目录构建的二进制逐字节相同。因服务器繁忙，尚未在 4090 或 3090 上运行本版 wheel。

**P9.29** 在 RTX 4090 上，源码与独立安装的 CUDA wheel 各通过 **2,807 项测试**（Python 3.9、PyTorch 2.5.1+cu118、CUDA Toolkit 11.8、cuDNN 9.1、Triton 3.1）。各跳过 20 项需要多卡、SM86 或可选依赖 SpikingJelly、CuPy 的测试。Linux CPU wheel 通过 914 项、跳过 1,764 项。Windows CPU 通过 911 项、跳过 1,767 项。P9.29 仅使用 RTX 4090 实测，早期图表保留原有软硬件设置。完整测试命令为 `python -m pytest -q tests`。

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
