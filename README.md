# SNNGrow

<p align="center">
  	<img alt="SNNGrow" src="./docs/en/source/_static/logo.png" width=50%>
</p>

English | [中文(Chinese)](./README_zh_CN.md) 

SNNGrow is a low-power, large-scale spiking neural network training and inference framework. SNNGrow does not rely on specialized hardware to implement an energy-efficient spiking computation mode. Using Cutlass, SNNGrow develops fundamental operations for spiking data (such as GEMM), replacing high-power-consuming multiply-add(MAD) operations with low-power addition(ADD) operations. Additionally, SNNGrow further reduces storage and bandwidth costs by utilizing the binary nature of spikes, resulting in several times speedup and storage savings. It preserves minimal energy cosumption while providing the superior learning abilities of large spiking neural network.

The vision of SNNGrow is to decode human intelligence and the mechanisms of its evolution, and to provide support for the development of brain-inspired intelligent agents in a future society where humans coexist with artificial intelligence.

- **[Documentation](https://snngrow.readthedocs.io/)**
- **[Source](https://github.com/snngrow/snngrow/)**

## Install

SNNGrow offers two installation methods.
Running the following command in your terminal will install the project:
### Install from Local(Recommended):
1. Install Pytorch
2. Install CUDA locally, make sure the CUDA version is consistent with the Pytorch CUDA version
3.  Download or clone SNNGrow from github
```
git clone https://github.com/snngrow/snngrow.git
```
4.  Enter the folder of SNNGrow and install braincog locally with setuptools
```
cd snngrow
python setup.py install
```
### Install Lite Version from PyPI(The Lite version does not support spiking computation mode):

```
pip install snngrow
```

## Quickstart

The code style of SNNGrow is consistent with Pytorch, allowing you to build spiking neural networks with simple code:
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
utils.reset(net)

```
An example of building a network using spiking computation mode:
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

## Ultra-low energy consumption sparse spiking neural network computing

SNNGrow supports low-power sparse computation. It defines a SpikeTensor data structure for spike data. Thanks to the binarization property of spike, this data structure uses low bit storage at the underlying level, and only needs 1Byte to store the spike data. Meanwhile, for SpikeTensor, SNNGrow uses CUDA and CUTLASS to customize low-energy operators, such as matrix multiplication for SpikeTensor, to really replace multiplication with addition from the bottom layer.

Visualizing the matrix multiplication instruction call of spike matrix multiplication and torch on GPU, in SNNGrow, compared with torch, the matrix multiplication is realized by completely using addition operation, which will save a lot of energy consumption and reduce the storage requirements.

<p align="center">
  	<img alt="instruction" src="./docs/en/source/_static/instruction.png" width=100%>
</p> 

SNNGrow will bring several times the speed up. We measured the speed of matrix multiplication. Compared to the same scale torch matrix multiplication, SNNGrow can bring more than 2 times the speed up.

<p align="center">
  	<img alt="compute" src="./docs/en/source/_static/compute.png" width=100%>
</p> 

Benefiting from the data form of pulses, SNNGrow only requires less memory footprint and bandwidth requirements, which means that SNNGrow can run larger models with the same hardware resources.

<p align="center">
  	<img alt="memory" src="./docs/en/source/_static/memory.png" width=100%>
</p> 

## Brain-inspired learning algorithm support

Snngrow provides STDP(Spike Timing Dependent Plasticity) learning rule, which can be used to learn the weights of fully connected layers.

<p align="center">
  	<img alt="test_stdp" src="./docs/en/source/_static/test_stdp.png" width=100%>
</p> 

## Bionic neural network sparse structure support

Snngrow provides connection mode of sparse synapses, which can be used to build sparse structures.
An example of building a network using sparse synaptic connections:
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

## Development plans

SNNGrow is still under active development:
- [x] Large-scale deep spiking neural network training and inference
- [x] Ultra-low energy consumption sparse spiking neural network computing
- [x] Brain-inspired learning algorithm support
- [x] Bionic neural network sparse structure support

## Cite

If you are using SNNGrow, please consider citing it as follows:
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

## About

Beijing Institute of Technology [AETAS Laboratory](https://www.aetasbit.com/), Tsinghua University [DSP-LAB](dsp.ime.tsinghua.edu.cn),  Beijing Normal University and [Utarn Technology Co., Ltd.](https://www.utarn.com/w/home) are the main developers of SNNGrow.

---

## Packed spike operators and training results · P9.13

This section covers the research branch. The original project introduction is preserved above. Build from this branch and import `snngrow.experimental` explicitly. The original PyPI package predates these APIs.

**Where does packing help?** On two CIFAR networks, inference processed 1.37× and 1.74× as many images per second as PyTorch and reduced peak incremental allocations by about 75% and 66%. Individual kernels depend on firing rate, shape and accumulation order. Dense two-stream convolutions can still take more than twice as long as cuDNN.

### Build from source

Use an isolated environment with compatible PyTorch, torchvision and CUDA Toolkit builds. Check that `nvcc` is on PATH. From the checkout, use 8.9 for RTX 4090 or 8.6 for RTX 3090.

```bash
python -m pip install ninja setuptools wheel pytest
MAX_JOBS=3 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 python -m pip install --no-build-isolation --no-deps .
python -m pytest -q tests
```

The operator tests used Linux, Python 3.9, PyTorch 2.5.1+cu118, CUDA 11.8 and RTX 4090. Full training used RTX 3090 with PyTorch 2.7.1+cu118. Comparisons also require SpikingJelly 0.0.0.0.14 and a compatible CuPy. For CPU reference work replace the CUDA build flags with `SNNGROW_CPU_ONLY=1` and use CPU devices with the default backend.

### From spikes to loss

The CUDA example takes `[T,N,C,H,W]` input. It differentiates a convolutional block, then uses the same weights for a numerical two-stream convolution.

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

The input payload occupies 2,048 bytes. Scores have shape `[2,10]` and currents have shape `[4,2,8,16,16]`. Call `reset()` between independent sequences with locked dropout.

### Operator semantics

|Use|Python API|Computation and storage|
|---|---|---|
|Inputs|`PackedSpikes.from_bool`, `encode_rate`, `encode_latency`, `encode_static`|Eight spikes per byte. Supply boolean values explicitly. Inspect with `unpack()`.|
|Logic and scaling|`&`, `\|`, `^`, `~`, `packed_mul(x, scale)`|Bitwise logic preserves packing. Scaling selects a numerical value or zero at each gate.|
|Synapses|`PackedLinear`, `PackedConv2d`|Accumulate real weights selected by bits. Convolutions support groups, depthwise filters and unaligned tails. Try `input_major=True` for wide linear layers.|
|State and normalization|`PackedIFCell`, `PackedLIFCell`, `PackedPLIFCell`, `PackedBatchNorm2d`|Currents and voltages stay floating point. `PackedIFSequence` and `PackedPLIFSequence` handle time with surrogate gradients.|
|Training and residuals|`PackedConvBNNeuron`, `PackedDropout`, `PackedResidual`, `packed_terms_conv2d`|Save or recompute activations. OR computes a union. SEW-ADD counts coincident spikes twice and accepts multiple packed streams with a bias-free convolution.|
|Pooling and networks|`PackedMaxPool2d`, `PackedGlobalAvgPool2d`, `packed_sew_resnet18`, `packed_spiking_resnet34`|Max pooling can preserve bits. Averages are numeric. Both families support 18 and 34 layers. Use `return_sequence=True` for per-step scores instead of the temporal mean.|

The payload takes `ceil(numel/8)` bytes. Account separately for weights, voltage, BN statistics, gradients and optimizer state. CUDA kernels read spikes in registers or tiles. Selected kernels use CUTLASS components, and floating matrix products can use cuBLAS. The `exact` policy constrains ADD order during calibration. Combining coincident spikes with `counted` can change rounding. Native dense backends can still diverge near thresholds.

### Measurements

**Six full training runs** shared a fixed split of 45,000 training, 5,000 validation and 10,000 test images. Each ran for 100 epochs with T=4, batch 64, BF16 and validation seed 2026. Select the best epoch by validation accuracy. The spread is the sample standard deviation across three training seeds in percentage points.

| Test top-1 (%) | 2026 | 2027 | 2028 | Mean ± SD |
|---|---:|---:|---:|---:|
| CIFAR-10 · SEW-ResNet18 ADD IF | 78.97 | 78.61 | 78.57 | **78.72 ± 0.22** |
| CIFAR-100 · Spiking ResNet18 PLIF | 51.19 | 51.43 | 51.09 | **51.24 ± 0.17** |

**RTX 3090 inference** used identical weights and spikes for all four backends per checkpoint. Cells show test top-1 (%) / images per second / peak incremental MiB. Means over three seeds, FP32, TF32 off, T=4, N=32.

| Backend | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| SNNGrow | **78.717 / 3415 / 92.0** | **51.237 / 1839 / 115.0** |
| PyTorch | 78.690 / 2492 / 368.6 | 51.257 / 1059 / 336.6 |
| SpikingJelly torch | 78.690 / 2682 / 408.8 | 51.257 / 1080 / 404.8 |
| SpikingJelly CuPy* | 78.690 / 2686 / 408.8 | 51.260 / 1277 / 532.8 |

*The inference probe saw a custom CuPy node for PLIF. For IF only the configuration was verified. Synchronized timing includes neuron resets and excludes loading, transfers, encoding, unpacking and scoring. Memory counts PyTorch allocator growth above prepared inputs and weights. CIFAR-100 evaluation overlapped another training job. Shared weights do not establish independent training convergence across frameworks.

**RTX 4090 training** repeated the first validation batch 21 times with FP32, T=4 and N=16. Each cell shows images per second / peak incremental MiB for forward, cross entropy and backward, excluding the optimizer update. Recomputation trades some speed for lower memory.

| Model | PyTorch | SJ torch | SJ CuPy | Packed save | Packed replay |
|---|---:|---:|---:|---:|---:|
| SEW-ResNet18 IF | 327 / 706 | 275 / 706 | 356 / 698 | **548 / 338** | 469 / **196** |
| Spiking ResNet18 PLIF | 316 / 790 | 249 / 790 | 344 / 765 | **576 / 444** | 525 / **180** |

**Selected operator measurements** on RTX 4090, FP32 latency in µs. Compare within each row. Linear uses CUDA Graph. The cuDNN baseline receives the pre-summed dense input.

| Shape and firing rate | PyTorch | Earlier or default | Optimized |
|---|---:|---:|---:|
| Linear 256×2048 → 1024 · 1% | 92.57 | 73.93 | 17.61 input-major |
| Linear 256×2048 → 1024 · 10% | 92.98 | 80.08 | 85.40 input-major |
| Scale [1024,1024] × [1024,1] · 10% | 5.53 | 10.24 bool + cast | 4.51 packed |
| Conv 3×3 N8 32→64 32² · 0.1% | 16.38 | — | 8.60 packed |
| ADD ×2 3×3 N128 64→64 32² · 1% | 181.76 | — | 167.94 ordered |
| ADD ×2 3×3 N128 64→64 32² · 80% | 184.32 | — | 377.34 ordered |
| ADD ×3 3×3 N32 64→64 32² · 80% | 50.18 | 811.01 | 152.58 ordered |
| ADD ×8 3×3 N32 64→64 32² · 80% | 49.15 | 1149.95 | 430.08 ordered |

The scheduler compares execution modes under a memory budget. In a 320-step resume experiment, captures fell from eight to one. Prediction agreement with PyTorch was 99.947% and 99.703%. Small accumulation differences can flip a threshold and amplify gradient error. A diagnostic reference matching reduction order and neuron arithmetic observed zero flips on 640 validation images per network. This finding is specific to those inputs and settings.

### Run training and compare backends

Use a torchvision CIFAR dataset under ./data or explicitly add --download on the first run. Choose a fresh output path for this single-seed example.

```bash
python -m tools.train_cifar --data ./data --dataset cifar10 --model sew_resnet18 \
  --neuron if --cnf ADD --steps 4 --val-size 5000 --epochs 100 --lr .05 \
  --batch-size 64 --amp bf16 --bn-mode torch --calibrate --memory-budget-mib 5500 \
  --add-backend auto --numeric-policy exact --graph-policy auto --compact-pool \
  --seed 2026 --validation-seed 2026 --output runs/c10
python -m tools.compare_cifar --resume runs/c10/best.pt --test --batch-size 32 \
  --max-eval-batches 313 --output scores.json
```

Resume at an epoch boundary with `python -m tools.train_cifar --resume runs/c10/last.pt`. For CIFAR-100 use `--dataset cifar100 --model spiking_resnet18 --neuron plif` and a separate output. Try `--fake --profile tiny --epochs 1` for a smoke test. Run `python -m tools.compare_cifar_thresholds --help` for layer-wise numerical diagnostics.
