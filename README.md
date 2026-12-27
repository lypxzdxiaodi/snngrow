<p align="center">
  <img src="./docs/en/source/_static/logo.png" width="370" alt="SNNGrow">
</p>

<h1 align="center">SNNGrow</h1>
<p align="center"><strong>Train spiking networks with PyTorch and carry each spike in one bit</strong></p>
<p align="center">
  <a href="./README.md">English</a> · <a href="./README_zh_CN.md">简体中文</a> ·
  <a href="#start">Quick start</a> · <a href="#models">Training</a> ·
  <a href="#results">Benchmarks</a> · <a href="#operators">Operators</a> ·
  <a href="https://snngrow.readthedocs.io/">Original docs</a>
</p>

SNNGrow trains and runs spiking neural networks on general-purpose GPUs. Each spike answers a yes-or-no question. Packed layers store eight answers per byte, and convolutions and linear layers add weights selected by those bits. Membrane potentials, weights and surrogate gradients remain real-valued so models can train with PyTorch.

This development branch includes an installable trainer, Spiking ResNet and SEW-ResNet. Mean test accuracy over three seeds reached **78.72%** on CIFAR-10 and **51.24%** on CIFAR-100. With matched spikes and weights, the two models ran at **1.37×** and **1.74×** the PyTorch reference throughput.

![Inference throughput and peak extra allocations on two networks](docs/research/network-inference.svg)

FP32 inference shares checkpoints across backends. Memory counts peak PyTorch allocator growth above prepared inputs and weights. [Measurement details](#results) · [Development log](#updates) · [Credits and citation](#cite)

<a id="start"></a>

## Build from source

Use an isolated environment with compatible PyTorch, torchvision and CUDA Toolkit builds. Check that `nvcc` is on PATH. From the checkout, use 8.9 for RTX 4090 or 8.6 for RTX 3090.

```bash
git clone --branch codex/boolean-spike-foundation-20261226 --single-branch https://github.com/lypxzdxiaodi/snngrow.git
cd snngrow
python -m pip install ninja setuptools wheel pytest numpy
MAX_JOBS=3 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 python -m pip install --no-build-isolation --no-deps .
python -m pytest -q tests
```

The operator tests used Linux, Python 3.9, PyTorch 2.5.1+cu118, CUDA 11.8 and RTX 4090. Full training used RTX 3090 with PyTorch 2.7.1+cu118. Comparisons also require SpikingJelly 0.0.0.0.14 and a compatible CuPy. For CPU reference work replace the CUDA build flags with `SNNGROW_CPU_ONLY=1` and use CPU devices with the default backend.

The original lightweight package is available through `pip install snngrow`. Build the branch above for the packed APIs shown here.

### Your first packed layer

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

Four steps, eight samples and 256 spikes per sample give 8,192 spikes in 1,024 bytes. This counts only the payload. Currents, states and gradients use additional memory.

<a id="models"></a>

## Training and resuming

Check the GPU installation on synthetic data. The trainer and CLI share model configuration, data splits, encoding and checkpoint format.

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

Import `create_model` from `snngrow.training` to build a standalone model with `create_model("spiking_resnet34", dataset="cifar100", neuron="plif", device="cuda")`. For manual iteration create one `g = data.generator(split)` per split and pass it to `data.encode(images, g)` across batches.

<details>
<summary><b>Train for 100 epochs and compare four backends</b></summary>

Use a torchvision CIFAR dataset under ./data or explicitly add --download on the first run. Choose a fresh output path for this single-seed example.

```bash
python -m snngrow.training --data ./data --dataset cifar10 --model sew_resnet18 \
  --neuron if --cnf ADD --steps 4 --val-size 5000 --epochs 100 --lr .05 \
  --batch-size 64 --amp bf16 --bn-mode torch --calibrate --memory-budget-mib 5500 \
  --add-backend auto --numeric-policy exact --graph-policy auto --compact-pool \
  --seed 2026 --validation-seed 2026 --output runs/c10
python -m tools.compare_cifar --resume runs/c10/best.pt --test --batch-size 32 \
  --max-eval-batches 313 --output scores.json
```

Resume at an epoch boundary with `python -m tools.train_cifar --resume runs/c10/last.pt`. For CIFAR-100 use `--dataset cifar100 --model spiking_resnet18 --neuron plif` and a separate output. Try `--fake --profile tiny --epochs 1` for a smoke test. Run `python -m tools.compare_cifar_thresholds --help` for layer-wise numerical diagnostics.

Run comparison tools from the checkout. Select `--graph-policy dynamic` to reassess graph selection after sustained slowdowns. CUDA Graph training supports FP32 and BF16. Use `--graph-policy eager` for FP16 training.

</details>

<a id="results"></a>

## Benchmarks and energy

### Six complete training runs

![Validation top-1 and training loss by seed and epoch](docs/research/multiseed-cifar.svg)

**Six full training runs** shared a fixed split of 45,000 training, 5,000 validation and 10,000 test images. Each ran for 100 epochs with T=4, batch 64, BF16 and validation seed 2026. Select the best epoch by validation accuracy. The spread is the sample standard deviation across three training seeds in percentage points.

| Test top-1 (%) | 2026 | 2027 | 2028 | Mean ± SD |
|---|---:|---:|---:|---:|
| CIFAR-10 · SEW-ResNet18 ADD IF | 78.97 | 78.61 | 78.57 | **78.72 ± 0.22** |
| CIFAR-100 · Spiking ResNet18 PLIF | 51.19 | 51.43 | 51.09 | **51.24 ± 0.17** |

The curves show validation accuracy. The table reports test results at each run's best validation epoch. All four inference backends share the same trained weights and input spikes. Agreement with PyTorch on individual predictions reached 99.947% and 99.703%.

<details>
<summary>Accuracy, throughput, memory and timing boundaries for all four backends</summary>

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

</details>

### When is residual convolution faster?

![Two- and three-stream forward latency at high firing rates](docs/research/convolution.svg)

For 64 input channels at 32×32 with a 3×3 kernel, the two-stream case emits 64 channels and the three-stream case emits 128. With time and batch folded into N=16, the three-stream kernel fell from 199.34 to **42.06 µs**, compared with 56.32 µs for cuDNN. At N=128 it improved by 4.8% and still took 2.12× as long as cuDNN. Two-stream latency dropped 8.3–19.0% at N=8, 16 and 24. Larger two-stream batches retain the earlier kernel.

Independent bit streams fire at 80%. Both paths receive prepared inputs, including the pre-summed dense tensor. TF32 is off. Timings are medians of 19 interleaved CUDA Event rounds with three calls per round. Runtime depends on geometry, firing patterns and hardware.

```bash
python -m tools.benchmark_cifar_tiles --ordered --wide-only --seed 914 \
  --batches 8 16 24 64 128 --rate 0.8 --inner 3 --repeats 19 --output tiles.json
```

<details>
<summary>Earlier measurements of linear layers, scaling, sparse convolution and longer skips</summary>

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

</details>

### How much energy does a convolution use?

![Gross board energy per convolution at a controlled duty cycle](docs/research/board-energy.svg)

**Packed convolution consumed 1.33–1.87× as much board energy per forward pass as cuDNN in these four high-rate cases.** For example, three streams at N=16 used 21.88 versus 16.46 mJ. The latency figure times individual operators. The energy figure uses paced CUDA Graph replay, so the two measurements cannot be converted into each other.

The RTX 4090 test uses the shapes above with TF32 off. Each graph contains eight forwards. Four alternating pairs of windows per case run for at least 1.2 seconds each. The median uses NVML cumulative millijoules divided by the forward count in each window. Replay and synchronization occupy 32.4–32.9% of each window. Energy includes cooling pauses, synchronization and background board power. It excludes preparing inputs, capture and backward. Peak sampled temperature was 67°C. The results do not predict continuous load, whole-model training or system energy.

<details>
<summary>Reproduce board energy measurements</summary>

Use an idle GPU and a Linux driver with NVML total energy and process queries. Both device indices must refer to the same physical GPU. The script stops at 78°C or if another compute client appears.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 --output energy.json
```

</details>

### Training speed and memory

![Graph memory and time per update with cached convolution currents](docs/research/graph-memory.svg)

For blocks that saved activations, compact capture now keeps pre-BN currents and regenerates voltage trajectories during backward. Temporary buffers can be reused across layers. Over 20 paired batches the graph pool shrank from 678 to **424 MiB** on CIFAR-10 FP32 and from 910 to **460 MiB** on CIFAR-100 BF16. Steps took 0.10 and 0.49 ms longer. Full convolution recomputation retained its 280 and 234 MiB pools. Graph pool sizes exclude other process allocations.

Use `--bn-mode torch --memory-efficient false --graph-policy sgd --compact-pool` to cache currents or `--memory-efficient true` to replay convolutions. The `dynamic` policy starts with measured costs. After two slow windows it can reprofile once at the next epoch if enough updates remain.

<a id="operators"></a>

## Packed operators

|Use|Python API|Computation and storage|
|---|---|---|
|Inputs|`PackedSpikes.from_bool`, `encode_rate`, `encode_latency`, `encode_static`|Eight spikes per byte. Supply boolean values explicitly. Inspect with `unpack()`.|
|Logic and scaling|`&`, `\|`, `^`, `~`, `packed_mul(x, scale)`|Bitwise logic preserves packing. Scaling selects a numerical value or zero at each gate.|
|Synapses|`PackedLinear`, `PackedConv2d`|Accumulate real weights selected by bits. Convolutions support groups, depthwise filters and unaligned tails. Try `input_major=True` for wide linear layers.|
|State and normalization|`PackedIFCell`, `PackedLIFCell`, `PackedPLIFCell`, `PackedBatchNorm2d`|Currents and voltages stay floating point. `PackedIFSequence` and `PackedPLIFSequence` handle time with surrogate gradients.|
|Training and residuals|`PackedConvBNNeuron`, `PackedDropout`, `PackedResidual`, `packed_terms_conv2d`|Save or recompute activations. OR computes a union. SEW-ADD counts coincident spikes twice and accepts multiple packed streams with a bias-free convolution.|
|Pooling and networks|`PackedMaxPool2d`, `PackedGlobalAvgPool2d`, `packed_sew_resnet18`, `packed_spiking_resnet34`|Max pooling can preserve bits. Averages are numeric. Both families support 18 and 34 layers. Use `return_sequence=True` for per-step scores instead of the temporal mean.|

The payload takes `ceil(numel/8)` bytes. Account separately for weights, voltage, BN statistics, gradients and optimizer state. CUDA kernels read spikes in registers or tiles. Selected kernels use CUTLASS components, and floating matrix products can use cuBLAS. The `exact` policy constrains ADD order during calibration. Combining coincident spikes with `counted` can change rounding. Native dense backends can still diverge near thresholds.

Three-stream ADD forms bit masks for at least one spike, at least two and all three. Repeated additions preserve the rounding of individual gates. CUTLASS fragments hold weight and register tiles. Real-valued input gradients for linear and selected 1×1 convolution paths use cuBLAS.

<details>
<summary>Worked example with convolution, BN, PLIF, dropout, a skip and backward</summary>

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

</details>

## From SpikeTensor to PackedSpikes

The original SNNGrow used a byte per spike in `SpikeTensor`. The original project measured 2.51× and 2.07× speedups at two matrix sizes on RTX 3090. Today `PackedSpikes` fits the same boolean payload into about one eighth of the bytes. The two generations have separate speed measurements.

![Original RTX 3090 matrix multiplication timings](docs/en/source/_static/compute.png)

<details>
<summary>Original GPU instruction, memory throughput and occupancy figures</summary>

The instruction mix shows how conditional addition affects FADD and FFMA counts. Instruction counts alone cannot establish an energy saving in joules.

![Original FADD and FFMA instruction profile](docs/en/source/_static/instruction.png)

Memory throughput and occupancy describe resource utilization. Peak allocation in the network plots measures a different quantity.

![Original memory throughput and occupancy](docs/en/source/_static/memory.png)

</details>

### Biological learning rules and sparse connections

The original `snngrow.base` package provides LIF neurons, sigmoid surrogate gradients, sparse synapses and spike-timing-dependent plasticity (STDP). The figure shows how the timing of spikes changes synaptic weights.

![Input and output spikes with STDP weight updates](docs/en/source/_static/test_stdp.png)

<a id="updates"></a>

## Development log and numerical limits

- **P12.1** · `CIFARData`, `create_model` and `Trainer` share an installed API. Seed 2026 checkpoints reproduced 78.97% and 51.19% on the full test sets with the new wheel.
- **P11.10** · Graph pools reuse temporary storage across layers. Four BF16 updates per dataset with captured SGD and one restart matched eager parameters, BN, optimizer and RNG states exactly.
- **P10.13** · Twelve checks cover both networks at 18 and 34 layers with FP32, FP16 and BF16, using 512 samples each. After matching reductions, precision and neuron arithmetic across PyTorch and SpikingJelly torch/CuPy, about 19.4 billion threshold decisions showed zero flips and the worst relative parameter-gradient L2 error was 3.58×10⁻⁶. Native settings still show flips and substantial gradient differences. Native SJ CuPy rejects BF16, so FP32 neuron adaptation is reported separately. The 34-layer weights saw only eight warm-up updates on 128 real images. Their convergence remains untested.
- **P9.14** · New two- and three-stream tiles matched earlier kernels bitwise across 144 precision and shape cases. The integrated extension passed 12 additional reference comparisons and six small-batch checks.
- **P9.13** · Completed the six CIFAR training runs and paired inference and backward comparisons above.

On RTX 4090 the checkout and separately installed CUDA wheel each passed **2,175 tests**. The CPU wheel passed 538 and skipped 1,488. Run `python -m pytest -q tests` for the suite or `python -m tools.compare_cifar_thresholds --help` for threshold diagnostics.

<a id="cite"></a>

## Credits and citation

SNNGrow was developed by Beijing Institute of Technology's [AETAS Laboratory](https://www.aetasbit.com/), Tsinghua University's [DSP-LAB](https://dsp.ime.tsinghua.edu.cn/), Beijing Normal University and [Utarn Technology Co., Ltd.](https://www.utarn.com/w/home). This branch extends the [original project](https://github.com/snngrow/snngrow) with packed training.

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
