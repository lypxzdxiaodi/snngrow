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

The trainer supports custom packed networks, Spiking ResNet and SEW-ResNet. Across three seeds, the latest FP16 / BF16 runs reached **78.89% / 78.55%** on CIFAR-10 and **51.15% / 51.15%** on CIFAR-100. [See the curves and prediction differences](#results). The inference chart below uses an earlier set of BF16 checkpoints with matched weights and spikes across backends.

![Inference throughput and peak extra allocations on two networks](docs/research/network-inference.svg)

FP32 inference shares checkpoints across backends. Memory counts peak PyTorch allocator growth above prepared inputs and weights. [RTX 4090 inference energy](#power) · [Measurement details](#results) · [Development log](#updates) · [Credits and citation](#cite)

**Latest work**　[Channel layout and reduction](#results-933) · [Network checks and usage](#channel-933)

**P9.32**　[dWeight and cuDNN](#results-932) · [AMP thresholds](#amp-932) · [Training and energy](#train-932)

**P9.31**　[Packed Tensor Cores](#results-931) · [Forward and backward](#layers-931)

**Previous work**　[Weight gradients](#results-930) · [Mixed precision](#precision-930) · [cuDNN comparison](#results-929) · [IF + BN fusion](#ifbn-929) · [Cold start](#cold-929) · [Channel replay](#channel-929)

**Training results**　[Training graphs and energy](#epoch) · [Convolution and gradients](#partial) · [Spike transport](#transport) · [Mixed-precision gradients](#readout) · [Custom CUDA Graphs](#custom)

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

Train or resume in place with a compatible model from `create_model` or `Trainer.load_model`. Keep its structure, device and trainable parameters unchanged. Each callback receives a copy of the metrics after the checkpoint and log have been written. Use `evaluate()` for the live model or `evaluate(trainer.output / "best.pt")` for the best checkpoint. Both `predict` and `predict_batches` accept images or packed spikes. Packed inputs skip encoding. For tied scores, `logits.topk(5).indices[:, 0]` reproduces the trainer's top-1 convention.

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

<a id="custom"></a>

### Register your own spiking classifier

`@register_model` registers a trusted factory in the current Python process. It receives `num_classes` and `backend`. The model takes `[T,N,3,H,W]` `PackedSpikes` and returns floating `[N,classes]` logits. Here the real-valued head follows global pooling.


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

Use `snngrow.training.list_models()` to inspect registered names. Register the same factory before restoring a checkpoint in a new process. Checkpoints store tensors and training state. Restoration checks structure and parameter order. For stateful modules define `reset_sequence()` to clear state before each batch.

For CUDA Graph training, explicitly set `graph_safe=True` on a deterministic, fixed-shape classifier with trainable FP32 parameters. Use FP32 or BF16. Keep sequence state local, preserve BN buffer addresses and support `deepcopy`. Preflight on a copy can reject random draws, hooks and common mutations. You must still rule out host synchronization, Python side effects and data-dependent control flow. Keep eager execution for stateful resets or FP16.

**How long should I train before profiling?** The trainer now checks previous measurements and the remaining update count before committing to a new calibration. With no reusable profile it defaults to eager for at most 42 full updates under `auto` or `dynamic`. Three candidates each need two warm-ups and five timed steps, which would consume at least half that horizon. This is a conservative heuristic. An explicit calibration, reprofile request or memory budget can still trigger measurement.

On a tiny SEW-ResNet with 12 updates, skipping a cold probe cut median FP32 fit time from **281 to 99 ms** and BF16 from **299 to 109 ms**. Fixed eager took 102 and 106 ms. All three policies ultimately ran eagerly. Times cover four synthetic epochs including validation and checkpoint writes, with T=2, N=16, 48 training images and 16 validation images. The final model, optimizer, scheduler and sampled RNG states matched across the three rotated runs. For a measured plan, `execution_calibration` reports selection and live capture times plus an estimated break-even step count.

```bash
python -m tools.probe_training_payback --epochs 4 --rounds 3 --amp off
python -m tools.probe_training_payback --epochs 4 --rounds 3 --amp bf16
```

<details>
<summary>P12.4 custom model graph calibration</summary>

![Single-step time, setup and peak memory for the custom network above](docs/research/custom-graphs.svg)

`graph_policy="auto"` can benchmark eager, graph and graph with SGD on copies. `calibrate=True` alone also enables this choice for registered graph-safe models. It calibrates execution only. The factory selects layer implementations. Use `"dynamic"` to recheck sustained slowdowns or `"graph"` and `"sgd"` for explicit capture. Check `row["execution_calibration"]` in the epoch callback. Validation and incomplete batches stay eager.

For the example architecture we used 57 synthetic training images, 7 validation images, T=2, N=16, deterministic cuDNN and compact graph pools. With 12 epochs (36 full batches) both precisions chose eager. With 80 epochs (240 full batches) both chose a graph that included SGD. FP32 median step time fell from **892 to 240 µs**. The full calibration cost **141 ms**, and graph setup for the selected policy cost 43 ms. A faster captured step alone does not establish a faster job. Memory counts the larger of peak allocated and reserved growth during each probe. The reported steps exclude setup, data loading and encoding.

</details>

<a id="results"></a>

## Benchmarks and energy

### What do FP16 and BF16 agree on?

![Validation curves and test prediction agreement for two AMP formats](docs/research/amp-100.svg)

All 12 full-width runs at `8fad1bb` finished 100 epochs from random initialization, with **844,800 SGD updates and zero skipped steps**. Each pair used the same seed and data split (45,000 train, 5,000 validation, 10,000 test). The chart tracks validation accuracy. The table gives test top-1 at each run’s best validation epoch. The original checkpoints reproduced all 12 native top-1 and top-5 scores.

| Test top-1 (%) | 2026 | 2027 | 2028 | Mean ± sample SD |
|:---|---:|---:|---:|---:|
| CIFAR-10 · SEW-ADD IF · FP16 | 78.75 | 78.83 | 79.08 | **78.887 ± 0.172** |
| CIFAR-10 · SEW-ADD IF · BF16 | 78.71 | 78.28 | 78.67 | **78.553 ± 0.238** |
| CIFAR-100 · Spiking PLIF · FP16 | 50.50 | 51.68 | 51.28 | **51.153 ± 0.600** |
| CIFAR-100 · Spiking PLIF · BF16 | 51.36 | 51.11 | 50.97 | **51.147 ± 0.198** |

**The validation curves drew closer.** The mean absolute gap between paired seeds at the same epoch fell from 2.15 to 0.45 percentage points on CIFAR-10 and 1.49 to 0.48 on CIFAR-100, comparing the first and last ten epochs. Both formats still gained 0.86–1.02 points in epochs 91–100 over 81–90. The schedule finished while accuracy was still improving.

**Equal scores can hide different mistakes.** On CIFAR-100 the three BF16 minus FP16 differences were +0.86, −0.57 and −0.31 points. The mean was −0.007 points, yet the models predicted different labels on 37.37% of comparisons. Holding the weights and BN statistics fixed and switching only inference precision still changed about 25% of labels. Three seeds on one split cannot establish equivalence. [Training and prediction commands](#readout)

<details>
<summary>BF16 checkpoints and four-backend inference</summary>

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

</details>

<a id="epoch"></a>

### Does prefetch improve the whole training step?

![Training throughput, backward and gross energy with and without prefetch](docs/research/lookahead-training.svg)

CIFAR-100 backward throughput rose from 1,570 images/s on `122aa8f` to 1,617 with the new kernels and **1,634 with prefetch**. Gross energy increased from 513.9 to 539.8 mJ/image with prefetch and the ranges overlap. Graph replay with SGD achieved the highest full-step throughput on CIFAR-100. SpikingJelly CuPy led isolated backward throughput on CIFAR-10.

With saved activations, prefetch cut blocking wait from 0.874 to 0.352 ms/step on CIFAR-10 and 0.666 to 0.254 on CIFAR-100. Active throughput changed from 1,120 to 1,110 and from 991 to 994 images/s. Opt in with `Trainer(async_prefetch=True)` or `--async-prefetch` for built-in CUDA models, real CIFAR data, native pinned collation and zero workers. One producer queues the next batch on a copy stream. Events order consumption. Eager and captured SGD smoke tests matched synchronous model, optimizer, scaler and RNG states.

The chart covers 48 launches. Four additional saved-activation runs were held out for online decisions. Within each dataset, all 26 matched the checkpoint and training and validation input hashes. Each launch starts fresh FP32 SGD from the seed 2026 FP16 checkpoint, with TF32 off. Active throughput excludes pacing. Board energy includes it. Both exclude setup, warmup and validation. These are 48 updates and eight validation batches, not a full convergence study.

Repeat with the CIFAR-10 checkpoint, batch 64 and a c10 prefix. Run saved without prefetch on both builds in separate directories for the synchronous controls. Rotate the order across trials.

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
<summary>P11.20 · Training from input loading through the optimizer step</summary>

### Training from input loading through the optimizer step

![Training throughput, backward speed and board energy](docs/research/training-pipeline.svg)

Cells show **active images/s / gross mJ per image**, with independent medians. The current backends share one C++ collation path. The chart also includes the previous build with its original loader and saved activations.

| Backend | CIFAR-10 | CIFAR-100 |
|:---|---:|---:|
| PyTorch | 813 / 622.7 | 673 / 864.1 |
| SpikingJelly torch | 768 / 648.0 | 611 / 913.0 |
| SpikingJelly CuPy | 1064 / 548.7 | 964 / 610.1 |
| SNNGrow saved | 1117 / 535.9 | 977 / 518.7 |
| SNNGrow replay | 861 / 617.4 | 838 / 573.0 |
| SNNGrow graph + SGD | 1082 / 549.4 | 1072 / 550.1 |

Saving activations was 5.0% faster on CIFAR-10 and 1.4% faster on CIFAR-100 than SpikingJelly CuPy for a full training step. CuPy ran backward faster on CIFAR-10 (1,885 vs 1,711 images/s). Graph replay with SGD led CIFAR-100 throughput, while saving activations used less energy.

**Effect of measurement order.** The builds in the plot ran in separate time windows. With saved activations the new build was 1.5% and 4.4% slower, and board energy rose from 525.4 and 480.1 to 535.9 and 518.7 mJ/image. We then alternated builds for four pairs per dataset (16 extra launches). CIFAR-10 went from 1,071 to 1,119 images/s and from 547.3 to 533.2 mJ/image. CIFAR-100 went from 968 to 979 images/s and from 576.8 to 526.7 mJ/image. Shorter loader waits offset a backward slowdown from 1,652 to 1,590 images/s on CIFAR-100. The reversal across runs limits how far we can generalize the whole-step gains.

**Loader in isolation.** With CUDA, zero workers and the standard CIFAR byte layout, the default `--cifar-loader batch` gathers, crops, flips and normalizes directly into pinned memory in C++. Other layouts and worker processes keep the previous path. In 12 alternating trials of 48 consecutive batches, loading fell from 0.621 to 0.121 ms/batch on CIFAR-10 (batch 64), and from 0.327 to 0.069 ms on CIFAR-100 (batch 32). Pixels, labels, augmentation and sampler RNG states matched. Blocking times measured during training also reflect host scheduling.

<details>
<summary>Reproduce the training comparison</summary>

Each run started fresh SGD at the seed 2026 FP16 checkpoints (epochs 100 and 89), using FP32 with TF32 disabled. We trained 48 steps and validated eight batches. Training includes loading, transfers, encoding, unpacking for dense controls, forward, backward, SGD and metrics. Active time excludes pacing. NVML board energy includes it. Both exclude graph setup, warmup and validation. Graph replay does not isolate backward timing.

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

Repeat for CIFAR-100 with its checkpoint, batch 32 and a c100 prefix. For the earlier build at `4ae0c7c`, run torch, sj_torch, sj_cupy and saved three times each in another directory. Checkpoint, training and validation input hashes matched within each dataset across 66 launches.

</details>

</details>

<details>
<summary>P11.19 Training and loader controls</summary>

### Does faster backward improve training?

![Training, backward throughput and board energy at matched settings](docs/research/training-backward.svg)

**On CIFAR-10**, saving activations reached 1,069 active images/s and 552 mJ/image. SpikingJelly CuPy reached 1,032 and 564. CuPy led on backward alone at 1,887 versus 1,707 images/s. **On CIFAR-100**, saved reached 966 images/s and 534 mJ/image. Graph SGD ran faster at 1,013 but cost 566 mJ/image before setup.

**Why does the earlier build look faster in the chart?** In the separate three-run groups, the median CIFAR-10 loader time for 48 batches was 62 ms for `8fad1bb` and 170 ms for the new build. We repeated the comparison with four alternating pairs per dataset. Loader times on CIFAR-10 were then 166 and 168 ms. Saved training went from **1,060 to 1,071 images/s**, backward from 1,677 to 1,708, and energy from 546.3 to 546.9 mJ/image. The PLIF control moved from 950 to 954 images/s and 534.8 to 530.0 mJ/image. Both energy ranges overlap. These results support a modest SEW backward gain. Whole-step timing is sensitive to the host.

<details>
<summary>Reproduce the 42 comparison runs and 16 alternating runs</summary>

The chart uses independent medians from three launches per method and dataset. The older build used saved activations. All 42 runs shared checkpoint and input hashes within each dataset, including validation. Start fresh SGD from the validation-selected seed 2026 FP16 checkpoints (epochs 100 and 89), then run FP32 with TF32 off. Training covers 48 updates including loading, transfer, spike encoding, unpacking for dense references, metrics and SGD. Active throughput omits pacing. NVML board energy includes it, with no idle subtraction. Both exclude setup, warmup and eight validation batches. The short trajectories measure performance only.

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

For CIFAR-100 change the checkpoint, batch size to 32 and output prefix to `c100-`. Run `saved` on the prior build in a separate directory. For the follow-up run only `saved` with new/old, old/new, old/new and new/old order, using new filenames. Keep only the three current packed policies for the planner.

</details>

</details>

<details>
<summary>P11.18 Previous training comparison</summary>

### Does faster backward improve network training?

![Training speed, energy and memory on both CIFAR workloads](docs/research/training-comparison.svg)

**On SEW-ResNet18, saving activations reached 1,061 images/s.** The same-machine `520c319` baseline reached 1,048. Backward throughput rose from 1,638 to 1,676 images/s. Training energy went from 561.3 to 553.4 mJ/image. Energy ranges overlap. SpikingJelly CuPy still leads on the backward pass alone. On Spiking ResNet18 with PLIF, the saved path reached **966 images/s** versus 805 for CuPy and 678 for PyTorch.

| Backend | C10 img/s | C10 backward | C10 mJ/img | C100 img/s | C100 backward | C100 mJ/img |
|:--|--:|--:|--:|--:|--:|--:|
| PyTorch | 786 | 1275 | 620.1 | 678 | 1115 | 845.5 |
| SpikingJelly torch | 778 | 1198 | 651.4 | 610 | 990 | 944.9 |
| SpikingJelly CuPy | 1030 | 1889 | 555.2 | 805 | 1503 | 616.5 |
| SNNGrow saved | 1061 | 1676 | 553.4 | 966 | 1637 | 579.2 |
| SNNGrow replay | 795 | 1117 | 593.7 | 824 | 1261 | 548.9 |
| SNNGrow graph + SGD | 1032 | — | 566.3 | 990 | — | 534.6 |

<details>
<summary>Matched controls, timing and commands</summary>

Each column is a median from three independent runs on an RTX 3090. The six backends shared the same input spikes and labels on each workload. We checked hashes across 36 launches plus three baseline runs on CIFAR-10. The dense controls used the same loader and included unpacking. All methods started fresh SGD at the same checkpoint per dataset. CIFAR-10 used epoch 95, batch 64. CIFAR-100 used epoch 99, batch 32. Each process trained for 48 updates and validated for eight batches with T=4, FP32 and TF32 disabled.

Active speed excludes 40% duty pacing. NVML board energy includes the waits, without idle subtraction. Both exclude validation, warmup and graph setup. Graph capture combines the entire step, so its backward rate is unavailable. In a separate fixed-batch run with deterministic cuDNN, alternating builds for 34 steps gave identical logits and final model states. Median step time after four warmups went from 61.05 to 60.22 ms. The timing runs do not establish accuracy differences.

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

Repeat for the CIFAR-100 checkpoint with batch 32 and a `c100-` prefix. Use a fresh output directory. Keep only the three packed policies when planning below.

</details>

</details>

<details>
<summary>P11.17 batch loading and training results</summary>

### What restored end-to-end training throughput?

![Throughput, energy and memory for all five training paths before and after batch loading](docs/research/cifar-pipeline.svg)

**Batching the CIFAR transforms lifted eager throughput from 972 to 1,044 images/s (+7.4%).** Training energy fell from 582.7 to 561.2 mJ/image (−3.7%). Graph SGD went from 954 to 1,013 images/s. All five backends used the same new loader. Eager was 33% faster than PyTorch and only 1.6% ahead of SpikingJelly CuPy, which still had the fastest backward pass.

| Current build | Active img/s | Backward img/s | Train mJ/img | Reserved MiB | Train + val kJ | Val top-1 |
|:--|--:|--:|--:|--:|--:|--:|
| PyTorch | 782 | 1266 | 611.3 | 3290 | 5.208 | 77.64% |
| SpikingJelly torch | 746 | 1188 | 651.4 | 3774 | 5.827 | 77.64% |
| SpikingJelly CuPy | 1028 | 1882 | 567.8 | 3054 | 5.156 | 77.73% |
| SNNGrow eager | 1044 | 1638 | 561.2 | 1960 | 4.722 | 77.64% |
| SNNGrow graph + SGD | 1013 | — | 576.2 | 1152 | 4.862 | 77.44% |

The gain came mainly from work outside the GPU step. Eager time per batch fell from 65.84 to 61.32 ms, while the sum of CUDA event times for forward, backward and SGD rose from 56.14 to 56.75 ms. In a separate test alternating the old and new native extensions on one fixed batch with deterministic cuDNN, logits on all 34 steps and the final model state matched exactly. Median step times after four warmups were 61.07 and 61.10 ms. The GPU step remains a bottleneck. Packed convolution still uses CUTLASS fragments and the existing cuBLAS path handles dense linear input gradients.

<details>
<summary>Loader behavior, timing boundaries and reproduction</summary>

The default real CIFAR loader crops and flips raw byte arrays directly into the batch before converting to floating point. When indexing `loader.dataset` directly, expect uint8 images. To retain per-item transforms use `CIFARData(cifar_loader="torchvision")` or `--cifar-loader torchvision`. The first 64 batches matched for both datasets, training and validation, with zero and two workers. With zero workers, isolated training batch preparation fell from 5.13 to 0.95 ms on CIFAR-10 and from 5.06 to 0.92 ms on CIFAR-100.

RTX 3090, CIFAR-10, SEW-ResNet18 ADD IF, T=4, batch 64, torch BN, ordered addition, FP32, TF32 off. Each process started fresh SGD from the same epoch-95 weights with seed 2026. Every method ran three times on both `cb119ae` and the current build. The 8,192 training and 1,024 validation inputs and labels matched by hash across all 30 launches. The table reports per-column medians. Validation is a subset and scores vary across repeated launches.

Active time includes input checks, transfers, encoding, dense adaptation for controls and metrics. Gross NVML energy includes 40% duty pacing. Eager wall throughput including waits was 416 images/s. The table excludes warmup, phase cooldown and graph setup (421 ms and 83 J). PyTorch training reservations exclude external CuPy memory. Graph replay times the entire update together. Use separate output directories for each version and omit `--cifar-loader batch` on the previous build.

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
<summary>P11.16 readout fusion and training measurements</summary>

### How much does readout fusion change training cost?

![Throughput, energy per training image and memory reservations](docs/research/sew-training.svg)

The fused readout speeds up the last reduction. **We saw no full-step speedup** when switching only that reduction in the same build. On one repeated batch, 30 alternating CUDA Event pairs took 61.10 ms separately and 61.13 ms fused for forward, backward and SGD. All 34 logits tensors including four warmups matched and both model states ended identical. This isolates the operation from data loading and encoding.

In separate launches the new eager median was **963 images/s** at **591 mJ per training image**, 2.0% slower and 2.2% higher in energy than the previous revision. It was 31% faster than PyTorch and close to SpikingJelly CuPy at 965 images/s. CuPy used 581 mJ per training image. With SGD captured, setup fell from 520 to 419 ms. Training reservations rose slightly from 1,148 to 1,152 MiB. Order, host load and temperature can change small differences.

| Implementation | Active train (img/s) | Backward (img/s) | Reserved (MiB) | Train + val (kJ) | Val top-1 |
|:--|--:|--:|--:|--:|--:|
| PyTorch | 733 | 1266 | 3290 | 5.351 | 78.13% |
| SpikingJelly torch | 735 | 1187 | 3774 | 5.831 | 78.22% |
| SpikingJelly CuPy | 965 | 1883 | 3054 | 5.318 | 77.15% |
| d0b7e64 · eager | 983 | 1640 | 1960 | 4.889 | 77.83% |
| SNNGrow · eager | 963 | 1638 | 1960 | 5.012 | 77.25% |
| d0b7e64 · graph + SGD | 957 | — | 1148 | 5.096 | 77.34% |
| SNNGrow · graph + SGD | 941 | — | 1152 | 5.091 | 77.73% |

<details>
<summary>Workload, timing and reproduction</summary>

SEW-ResNet18 ADD on CIFAR-10, epoch-95 checkpoint, batch 64, T=4, torch BN, FP32 with TF32 disabled. Each independent launch trained on 8,192 examples over 128 steps and validated on 1,024. Input and label hashes matched across all 21 launches. Medians are per column. These are short execution tests with the same seed, 2026. The top-1 values describe just the validation subset.

Active time includes data, encoding, transfers, input checks and reporting. NVML measures gross board energy including 40% duty pacing. The table excludes warmup, phase cooldown and graph initialization. The training memory column measures peak PyTorch reservations and excludes external CuPy allocations. Captured steps combine forward, backward and SGD. Graph setup took a median 419 ms and 87 J, with 3,312 MiB peak reserved. Including setup, the per-run median total was 5.190 kJ. Peak sampled temperature across the 21 runs was 65°C.

Run each method (`torch`, `sj_torch`, `sj_cupy`, `saved`, `graph_sgd`) three times with fresh filenames and processes. Repeat the two packed methods on `d0b7e64`. Use `python -m tools.summarize_training_energy` to validate each set.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 128 \
  --eval-batches 16 --methods saved --output saved-a.json
```

</details>

</details>

<a id="pooling"></a>

### Sharing packed gates and output gradients on the backward pass

![Projection gradients before and after four-by-four channel tiling](docs/research/projection-backward.svg)

The stride-two 1×1 filter gradient shares four packed gates and four output gradients across 16 coefficients. For 3×3 filters on 4×4 inputs above 64 frames, two input channels reuse each output gradient. All **60** tested gradients matched `122aa8f` bit for bit. The 18 projection cases took 24.55–61.65% less time. On 4×4 inputs at 80% firing, latency fell 2.37% at 128 frames and 0.62% at 256.

In a separate fixed-batch test, both networks matched at each step on logits and all parameter gradients and finished in the same model state after 34 deterministic SGD steps. Excluding four warmups, median backward time went from 22.05 to **21.79 ms** for Spiking ResNet18 and 41.65 to 41.60 ms for SEW-ResNet18.

```bash
for kernel in 1 3; do
  CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_cifar_dw \
    --baseline ../prior/snngrow_backend*.so --kernel "$kernel" \
    --batches 32 128 256 --rates .1 .8 --rounds 11
done
```

<details>
<summary>P11.20 · Where did the backward pass get faster?</summary>

### Where did the backward pass get faster?

![Time saved for 28 single-stream weight gradients](docs/research/cifar-warp-reduction.svg)

A warp shares the reduction of 36 coefficients across its lanes. For 8×8 inputs the two half warps reduce independent tiles. The order of additions for each coefficient stays fixed. The largest measured reduction in time was **13.35%** for 128 frames at 16×16, stride 2, 10% firing. The same geometry saved **13.08%** at 80%. The slowest regression was 0.14%. Every weight gradient matched the previous build bit for bit.

Reverse-time gradients broadcast from one scalar can now read that scalar directly. The optimization avoids one dense gradient map. It does not apply to ordinary per-site gradients. A separate four-step unrolling experiment showed no repeatable benefit against the previous binary and was left out.

In deterministic fixed-batch training, the two builds matched on every logit and parameter gradient for 34 steps per network, including the final model state. After four warmups, backward medians changed from 41.86 to 41.71 ms on SEW-ResNet18 and from 22.27 to 22.05 ms on Spiking ResNet18. End-to-end gains are smaller than the best tile result.

</details>

<details>
<summary>P11.19 Residual gradient sharing</summary>

### Share gradients across consecutive SEW-ADD blocks

For a residual sum growing from `(a, b)` to `(a, b, c)`, all three terms receive the next projection gradient. Only the first two receive the intervening block’s input gradient. SNNGrow adds those gradients once for the common prefix, then passes the result to both producers. Forward keeps each one-bit payload. A projection starts a new prefix. Hooks, customized stages, separate convolutions and tracing keep their ordinary paths.

With one fixed batch, deterministic cuDNN and alternating builds for **34 SGD steps per network**, every logit and parameter gradient matched `8fad1bb` at every step. Final model states matched too. After four warmups, median backward time went from **42.42 to 41.82 ms** on SEW-ResNet18. The Spiking PLIF control stayed near 22.27 ms. Tests also cover nested sums, odd shapes, recomputation and FP16/BF16 autocast.

</details>

<details>
<summary>P11.18 Shared projections</summary>

### Share one input gradient across an ADD projection

![Projection backward time and gradient storage](docs/research/projection-gradient.svg)

The 3×3 main branch and 1×1 shortcut both read the sum of the same spikes. Each input needs their two gradients added together. Accumulating this result once lets three consumers share one real gradient. At 32×32, backward took **1.57 ms** instead of 2.05 ms and peak incremental allocation dropped from **320 to 192 MiB**. The 8×8 gain was only 2%.

This path uses independent FP32 gradient carriers. Repeated carriers keep the prior addition order. Module hooks, tracing and separate per-stream convolutions keep their usual behavior. Run `python -m tools.benchmark_projection_gradient` to time both input-gradient paths without forward or weight gradients.

</details>

<details>
<summary>P11.17 pooling gradients and BPTT</summary>

### Can a neuron use the pooled gradient without copying it?

![Neuron backward latency and allocation savings](docs/research/pool-bptt.svg)

Yes. Global average pooling sends one gradient per time step, sample and channel. IF and PLIF backward can read it directly from a broadcast view. The kernel checks the layout and spatial area before using the compact address calculation. Other gradients keep the general path. Floating-point state, surrogate derivatives and decay reduction are unchanged.

For 4×4 maps with 512 channels, IF backward fell from **46.1 to 27.0 µs** and PLIF from **56.9 to 38.1 µs**. Both saved 8 MiB in peak incremental allocation. All eight cases matched gradients exactly. Run `python -m tools.benchmark_pool_bptt` for the 16-round comparison, with 20 CUDA Graph replays per round. This measures the gradient handoff and neuron backward alone.

We also tested shared predicates, explicit PTX and wider register tiles for multi-stream weight gradients. On 32×32 two-stream input at 50% firing none beat the current implementation. The low-rate variant improved one case but regressed on 16×16. The shipped weight-gradient kernel remains unchanged.

</details>

<details>
<summary>P11.16 multi-stream pooling</summary>

### Fusing the last SEW-ADD with global average pooling

![Pooling forward and input-gradient microbenchmark](docs/research/packed-readout.svg)

Packed ResNet now counts up to eight output streams in a single CUDA launch. A channel with 8–1,024 spatial positions and a power-of-two area has an exact FP32 average. We sum integer bit counts before scaling, then share one expanded gradient across all branches. The dense classifier still receives floating-point rates. Hooks, custom pools, tracing and unsupported geometries retain the separate path.

On the 4×4, 512-channel, three-stream readout this reduced forward plus input-gradient time from **28.0 to 18.9 µs**. Run `python -m tools.benchmark_add_pool` for 20 alternating rounds, 100 CUDA Graph replays per round. Timing stops at the surrogate edges and excludes the classifier. See the end-to-end results above for the effect on training.

</details>

<a id="capture"></a>

### Online decisions between training runs

![Observed loader waits and supported decisions](docs/research/online-load-replay.svg)

`snngrow.training.OnlineEnergyScheduler` validates reports once. Pass each new window's total wait in milliseconds and completed updates to `observe(load_ms=..., updates=..., current="saved")`. A switch normally requires two consecutive recommendations and at least 3% projected savings. Budget or slowdown violations take priority. Apply returned options to the next independent Trainer when a choice is available. The scheduler prices graph setup and leaves live optimizers unchanged.

We replayed eight held-out synchronous windows from `122aa8f`. All four CIFAR-10 windows fell outside common support. Two CIFAR-100 windows lacked nearby measurements bracketing the target. The other two kept saved activations. Decisions took about 30 µs each on CPU after calibration, excluding I/O. Predicted training plus validation energy was 837.8 J against 866.3 and 850.3 J observed.

With prefetch, none of four held-out windows had enough support. Three trials per policy left no common load range on CIFAR-100. Collect more measurements before switching. Keep synchronous and asynchronous reports separate. For the new prefetched trials, supply independent observations in `trace.json`, for example `[{"load_ms":16.8,"updates":48,"current":"saved"}]`. Run in Bash.

```bash
python -m tools.plan_training_energy c100-{saved,replay,graph_sgd}-{a,b,c}.json \
  --match async_prefetch=true --expected-steps 48 --expected-validations 1 \
  --online-trace trace.json
```

<details>
<summary>P12.11 · Choose a training policy under comparable input load</summary>

### Choose a training policy under comparable input load

![Loader delay per launch and total energy for matched trials](docs/research/load-matching.svg)

At 48 updates plus one eight-batch validation window, **saved** was the only option within 3% of the fastest feasible active time on both models. It won all 256 resamples of the matched launches. A **900 MiB validation** limit switched CIFAR-10 to replay and CIFAR-100 to graph SGD. The latter reserved 832 MiB at validation but 1,958 MiB during setup. Set a separate setup cap to constrain that peak.

Here load is the time blocked on the next training batch per update. It includes CPU scheduling effects. The four launches per policy gave a common range of 0.932–0.938 ms on CIFAR-10 and 0.703–0.715 ms on CIFAR-100. We used each midpoint with a 10% tolerance and matched three launches per policy. The 256 votes describe sensitivity to resampling these few observations. They cannot establish a success probability on a new host.

```bash
python -m tools.plan_training_energy c*-saved-*.json c*-replay-*.json c*-graph_sgd-*.json \
  --match dataset=cifar100 --match collation=native_pinned \
  --expected-steps 48 --expected-validations 1 \
  --target-load-ms 0.70911 --load-tolerance-ms 0.07091
```

Start without the two load flags to inspect `load.common_range_ms` on your hardware. Python accepts `target_load_ms` and `load_tolerance_ms` in `snngrow.training.plan_training_energy`. Each candidate needs at least two launches bracketing the target. The planner balances counts for medians, checks budgets against **all** in-window runs and refuses to extrapolate. It also checks checkpoint, input and collation identity. Use `--validation-budget-mib 900` to reproduce the cap. Here each validation covers 512 or 256 images only.

</details>

<details>
<summary>P12.10 Validation budgets</summary>

### What fits when validation is included?

![Energy, active time and peak memory including one validation window](docs/research/validation-budget.svg)

For 48 updates and one eight-batch validation window the planner chose **saved** on both workloads. Add a 900 MiB validation limit and it selects **replay** for both. On CIFAR-10, graph SGD reserved 1,346 MiB during validation but needed 3,208 MiB at setup. Set a separate setup budget if that peak matters.

```bash
python -m tools.plan_training_energy c*-saved-*.json c*-replay-*.json c*-graph_sgd-*.json \
  --match dataset=cifar100 --match batch=32 --expected-steps 48 \
  --expected-validations 1 --validation-budget-mib 900 --output plan.json
```

`snngrow.training.plan_training_energy` accepts `expected_validations` (default 0) and `validation_budget_mib`. Each validation repeats exactly the measured window. Check `validation_window.full_split` in the output. The planner totals startup once, scaled training and validation within each launch before comparing medians. It checks absolute budgets against observed maxima. `pareto` lists feasible policies that no other feasible choice beats across energy, active time, elapsed time and peak reservations. `energy_overlap` flags overlapping ranges, including saved and replay on CIFAR-100 without the cap. These are measured ranges, not confidence intervals.

</details>

<details>
<summary>P12.9 Training-only budgets</summary>

### Choose a policy for a specific training budget

![Latency, measured energy and peak reservations including graph setup](docs/research/policy-frontier.svg)

At 48 updates, **saved** wins on both models under the default 3% active-time tolerance. The first two runs per policy gave the same choices. In the third run, saved used 1,700 J on CIFAR-10 and 835 J on CIFAR-100. A 900 MiB training cap on CIFAR-10 selects replay. For CIFAR-100, an 875 J cap selects replay because the worst observed totals with one setup were 872 J for replay, 883 J for graph SGD and 916 J for saved. At **512 projected steps**, the default switches to graph SGD for CIFAR-100. This estimate holds per-step cost constant.

```bash
python -m tools.plan_training_energy c*-saved-*.json c*-replay-*.json c*-graph_sgd-*.json \
  --match dataset=cifar100 --match batch=32 --expected-steps 48 \
  --energy-budget-j 875 --output plan.json
```

Use raw FP32 reports from independent runs. The planner matches workload fields and checks the checkpoint and input hashes. It rejects ambiguous matches and mixed inputs. It compares the largest measured or projected value per strategy against each budget, then selects the lowest median energy among the strategies close enough to the fastest feasible one. Validation is excluded. Energy and elapsed time include pacing.

In Python call `plan_training_energy(records, workload={"dataset": "cifar100", "batch": 32}, expected_steps=48, energy_budget_j=875)` from `snngrow.training`. Apply `plan["options"]` to a Trainer for the same configuration. Other limits include `--train-budget-mib`, `--setup-budget-mib`, `--active-budget-s` and `--wall-budget-s`. Recalibrate with the intended hardware and software. Observed maxima cannot guarantee a future run will meet the caps.

</details>

<details>
<summary>P12.8 graph setup and energy costs</summary>

### Should the trainer capture SGD?

![Energy, time and peak memory during setup and training](docs/research/training-policy.svg)

**Use eager for this workload unless training memory is tight.** The first two runs per strategy selected eager. On the held-out third pair, training including setup used **4.60 kJ** for eager and **4.81 kJ** for graph SGD. Training reservations fell from 1,960 to 1,152 MiB with the graph, but setup peaked at 3,312 MiB. A training budget of 1,500 MiB selects the graph. A setup budget of 2,500 MiB alone selects eager. Together they rule out both candidates.

<details>
<summary>Plan a run from measured energy</summary>

Pass the raw FP32 logs from the training benchmark above. Use equal numbers of independent launches, at least two per method. The planner checks the checkpoint digest, inputs, full batches and measurement settings. It adds one graph setup to each run, filters by the two reservation limits and selects the lowest median energy within 3% of the fastest feasible active time. It excludes validation. Longer schedules assume constant cost per update.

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

Use `--train-budget-mib` and `--setup-budget-mib` for separate limits. Python callers can pass the same records to `snngrow.training.plan_training_energy`. Apply only to matching workloads. This configures execution without loading weights or reserving memory. Recalibrate after changing the model, hardware or pacing.

</details>

</details>

<details>
<summary>P12.7 graph initialization</summary>

### What changes when SGD is captured last?

![Graph setup latency, board energy and allocated peak](docs/research/graph-startup.svg)

When gradients are contiguous, pool search can record SGD once with the winning addresses. Missing momentum buffers are allocated later. Non-contiguous gradients still participate in each trial so layout copies count toward memory. With sufficient free memory, the first capture avoids a process-wide Python garbage collection.

On a full-width SEW-ResNet18 with activation recomputation, this cut SGD recordings from **8 to 1**. Median cold setup fell from **539 to 455 ms** and peak additional allocation from **325 to 282 MiB**. The graph-owned pool held at 266 MiB. Cached recapture took 192 ms, down from 229 ms. Fixed-batch replay stayed near 829 images/s and used 428 versus 425 mJ/image.

<details>
<summary>Reproduce the capture experiment</summary>

Three alternating pairs isolate the graph changes against `d0b7e64` on the same RTX 3090 with the previous kernels. Synthetic 40% firing, T=2, N=64, FP32, torch BN, momentum SGD and three exact update checks before ten timed replays. Cold setup energy fell from 139 to 104 J by median. Each window was under one second, so these readings are exploratory. The training comparison above uses T=4 and retains activations.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.probe_training_pool --batch-size 64 \
  --replays 10 --device-index 0
```

</details>

</details>

<details>
<summary>P11.15 weight gradients and training results</summary>

### Do faster weight gradients speed up training?

![Training throughput, energy per input and PyTorch reservations](docs/research/backward-energy.svg)

Each input bit now gates up to three adjacent filter positions for two output channels, preserving the order of FP32 additions within each tap. Across 12 single-stream 3×3 cases, median weight-gradient latency fell **6.1% at 32×32 and 5.2% at 16×16**. All gradients matched the previous packed bits. The maximum absolute difference from cuDNN was 6.62×10⁻⁵. We used 128 and 256 frames, stride 1, firing rates of 1%, 6% and 80%, and 19 interleaved CUDA Event rounds.

In SEW-ResNet18, eager backward throughput rose **0.9%**, while active training throughput fell **1.7%** and board energy per training image rose **1.8%**. SpikingJelly CuPy led both training speed and training-only energy. With validation included, the packed eager median was lower than CuPy's. Training with SGD captured used less reserved memory during the measured steps, with a larger peak at setup.

| Implementation | Active train (img/s) | Backward (img/s) | Reserved (MiB) | Train + val (kJ) | Val top-1 |
|:--|--:|--:|--:|--:|--:|
| PyTorch | 738 | 1265 | 3290 | 5.378 | 78.03% |
| SpikingJelly torch | 720 | 1186 | 3774 | 5.869 | 77.83% |
| SpikingJelly CuPy | 1000 | 1884 | 3054 | 5.257 | 77.44% |
| 59b75e4 · eager | 978 | 1624 | 1960 | 5.015 | 77.44% |
| SNNGrow · eager | 962 | 1638 | 1960 | 5.071 | 78.32% |
| 59b75e4 · graph + SGD | 954 | — | 1184 | 4.903 | 78.03% |
| SNNGrow · graph + SGD | 939 | — | 1148 | 5.094 | 77.54% |

<details>
<summary>Scope, graph setup and reproduction</summary>

Each entry is the median of three fresh starts on the same RTX 3090, from the same CIFAR-10 epoch-95 checkpoint (seed 2026, T=4, FP32, TF32 off). Each run made 128 updates on 8,192 samples and evaluated 1,024 samples. All 21 runs matched on input and label hashes. These short runs used the same seed. They measure execution, not convergence. Run order and temperature can affect small differences. The peak sampled temperature was 65°C.

Active time includes loading, encoding, transfers, auditing and metrics. Gross NVML energy includes 40% duty pacing. The table excludes warm-up, cooling gaps and setup. Graph setup took a median 522 ms and 113 J for the current build. Including setup, the median of per-run totals was 5.205 kJ. The PyTorch reservation peak during capture was **3,312 MiB** for both builds. During training the graph peak fell from 1,184 to 1,148 MiB. The graph combines forward, backward and update, so there is no independent backward time.

Run each method (`torch`, `sj_torch`, `sj_cupy`, `saved`, `graph_sgd`) in its own process, with fresh filenames. Repeat three times. Pass one report per method per repetition to `python -m tools.summarize_training_energy`. The older packed rows use `59b75e4` with the same reservation instrumentation.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend ordered --epochs 1 --duty .40 --lr .001 --train-batches 128 \
  --eval-batches 16 --methods saved --output saved-a.json
```

</details>

</details>

<details>
<summary>P11.14 full-epoch graph measurements</summary>

### Does capturing SGD speed up a full epoch?

![Training throughput with and without pacing, and energy through validation](docs/research/training-graph-energy.svg)

For this CIFAR-10 run, **eager was faster than capture with SGD**. Backward throughput rose **2.2%** versus the previous packed build, while active training throughput fell 0.8%. SpikingJelly CuPy led both throughput and board energy. Graph replay used 0.20 kJ less than packed eager before setup, or 0.10 kJ less including setup. A single run per method cannot establish a reliable energy or accuracy advantage.

| Implementation | Active train (img/s) | Backward (img/s) | Peak allocated (MiB) | Train + val (kJ) | Val top-1 |
|:--|--:|--:|--:|--:|--:|
| PyTorch | 750 | 1263 | 2829 | 28.19 | 79.12% |
| SpikingJelly torch | 716 | 1186 | 3279 | 30.94 | 78.82% |
| SpikingJelly CuPy | 998 | 1884 | 2966 | 27.45 | 78.66% |
| SNNGrow · 14ad843 | 964 | 1584 | 1398 | 27.95 | 78.64% |
| SNNGrow · eager | 956 | 1619 | 1398 | 27.89 | 78.90% |
| SNNGrow · graph + SGD | 939 | — | 372 | 27.69 | 78.80% |

<details>
<summary>Graph memory, timing boundaries and reproduction</summary>

**Graph memory needs two readings.** The table shows peak live PyTorch allocations during training. The graph reserves memory for reuse and capture is outside that window. In the one-second device samples, free VRAM fell by **2,288 MiB for the graph and 2,292 MiB for eager** from the idle baseline. Sampled values can miss short peaks. The 372 MiB counter alone would overstate savings.

Starting from the same SEW-ResNet18 ADD checkpoint (epoch 95, seed 2026), each method fine-tuned once with fresh SGD, momentum 0.9 and weight decay 0.0005. The training and validation spike hashes matched. FP32, TF32 off, T=4 and N=64. The graph replayed 703 full steps, then ran the final 8 examples and validation eagerly. Its combined CUDA step ran at 1,095 images/s. The backward phase cannot be timed separately inside this replay.

Active throughput includes loading, encoding, transfer, input verification, metrics and updates. It excludes deliberate waits. NVML board energy includes pacing and validation, excluding warm-up, inter-phase cooling and setup. Graph setup took **0.509 s and 105.8 J**. Including setup gives **27.79 kJ**. The peak sampled temperature in the six runs was 66°C. Use a new output file for each run. The prior packed row uses `saved` at `14ad843`.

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
<summary>Earlier one- and two-epoch measurements</summary>

### Two consecutive epochs with SEW-ResNet18

![Active training throughput, backward throughput and total energy across two epochs](docs/research/two-epochs.svg)

On **CIFAR-10** the packed network trained at **927 images/s** of active time and used **52.87 kJ** including validation. Compared with PyTorch this was 21.1% higher training throughput, 15.6% less energy and 50.6% lower peak PyTorch allocation. SpikingJelly CuPy led at 971 images/s and 51.67 kJ. SNNGrow used 2.3% more energy than CuPy and processed 16.3% fewer images/s during backward. Compared with the previous packed build, backward throughput was 1.85% higher and total energy was 1.56% lower in this run.

<details>
<summary>Per-epoch energy, validation accuracy and reproduction</summary>

Each run began with the same seed 2026 checkpoint from epoch 95 and a fresh SGD optimizer. Each epoch included 45,000 augmented training images and 5,000 validation images. This is continued training with two validations. The six 100-epoch runs above measure final test accuracy. The prior packed row uses `90c2c11`. The packed runs saved activations and used ordered ADD.

| Backend | Wall img/s | Peak MiB | Epoch 1 / 2 · kJ | Validation 1 / 2 · % |
|:--|--:|--:|--:|--:|
| PyTorch | 344 | 2829 | 31.02 / 31.64 | 78.84 / 78.08 |
| SpikingJelly torch | 323 | 3279 | 30.93 / 31.11 | 78.78 / 78.42 |
| SpikingJelly CuPy | 436 | 2966 | 26.01 / 25.66 | 78.60 / 78.62 |
| SNNGrow · prior | 415 | 1398 | 26.84 / 26.86 | 78.78 / 78.06 |
| SNNGrow · current | 416 | 1398 | 26.39 / 26.48 | 78.68 / 78.44 |

All methods ran sequentially on a single RTX 3090 with FP32, TF32 off, IF, T=4, batch size 64, native BN, rate coding and 1,408 updates each. SGD used learning rate 0.001, momentum 0.9 and weight decay 0.0005. Input spike and label hashes matched for every training and validation phase. Each trajectory then evolved independently. A single run per method cannot establish a convergence advantage. In a separate three-update replay with deterministic cuDNN, gradients, parameters and BN buffers matched bitwise across the two packed builds. With default algorithm selection even repeats of the same build gave different gradient bits. Use `--deterministic-cudnn` for diagnostic training.

Active time covers input iteration, transfers, encoding, checks, dense unpack where needed, forward, loss, backward, SGD and metrics. Wall throughput includes deliberate pauses at a target 45% duty. Backward uses CUDA Events. Gross GPU board energy uses NVML counter deltas across both training and validation, including pacing. It excludes setup, warm-up, cooling between phases and report writes. Peak training allocation excludes memory allocated independently by CuPy. The highest sampled board temperature across these runs was 69°C.

Run the commands below on a free board with matching CUDA and NVML indices. You can also give the summary tool multiple per-method JSON files. It checks settings and input hashes and pools total counts and times. Verify the checkpoint and physical board separately.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 64 --bn-mode torch \
  --add-backend ordered --epochs 2 --duty .45 --lr .001 --output two-epochs.json \
  --methods torch sj_cupy sj_torch saved
python -m tools.summarize_training_energy two-epochs.json --output pooled.json
```

</details>

<details>
<summary>Earlier single-epoch energy measurements on CIFAR-10 and CIFAR-100</summary>

### Training energy through the end of validation

![One epoch of training and validation, backward throughput and board energy by backend](docs/research/training-energy.svg)

**CIFAR-100 · RTX 4090**　Saving activations used **18.42 kJ** for one SNNGrow epoch. PyTorch used 28.47 kJ, SpikingJelly torch 30.29 and CuPy 25.42. Recomputing convolutions cut the training peak from 1,875 to **721 MiB**, raised energy to 19.57 kJ and reduced backward throughput from 2,175 to 1,907 images/s. Both packed modes reached 50.34% validation top-1.

**CIFAR-10 · RTX 3090**　SNNGrow with saved activations used **27.36 kJ/epoch** versus 28.27 for PyTorch. The measured difference in energy was 3.2%. Backward throughput reached 1558 and 1264 images/s respectively. SpikingJelly CuPy led backward at 1,881 images/s. Training alone used 26.29 kJ for CuPy versus 26.53 for packed. With validation included, CuPy used 27.71 kJ, only 0.34 kJ above packed. Compare within each dataset, where all backends share a physical board. Measurements interrupted by temperature or process checks were excluded.

<details>
<summary>Training protocol, measurement boundaries and reproduction</summary>

Each row covers one complete fine-tuning epoch plus validation. For CIFAR-10 and CIFAR-100 we used seed 2026 checkpoints at epochs 95 and 99 respectively. Fresh SGD used learning rate 0.001, momentum 0.9 and weight decay 0.0005. Each run trained on 45,000 images in 704 updates including the last 8 images, then evaluated 5,000. Hashes of spike payloads and labels matched across backends. Each backend updates independently and native parameters can diverge. One run per row gives no estimate of a 100-epoch energy total.

Cells show training images/s including pacing, peak allocated MiB and end-of-epoch validation top-1 (%). The full test set is reported separately above.

| Backend | CIFAR-10 · RTX 3090 | CIFAR-100 · RTX 4090 |
|---|---:|---:|
| PyTorch | 306 / 2829 / 79.16 | 422 / 3200 / 50.08 |
| SJ torch | 296 / 3279 / 78.84 | 368 / 3600 / 51.00 |
| SJ CuPy | 398 / 2966 / 78.76 | 455 / 3197 / 49.92 |
| SNNGrow saved | 391 / 1398 / 78.80 | 580 / 1875 / 50.34 |
| SNNGrow replay | — | 543 / 721 / 50.34 |

- Eager FP32, T=4, N=64, TF32 off. Active throughput includes data iteration with augmentation, host transfer, rate encoding, input audits, unpacking on dense paths, forward, cross entropy, backward, SGD, synchronization and metrics. It excludes intentional pauses. Backward throughput uses CUDA Events around `loss.backward()` only.
- Energy sums NVML board counter deltas for training and validation, including idle power and pauses within each phase. Setup, warmup, inter-phase cooling and file writes are excluded. Actual training duty was 41.9–41.9% and 52.4–54.8% respectively. Peak sampled temperature across these measurements was 73°C. Training peaks use the PyTorch allocator and exclude independent CuPy allocations.
- The command below measures CIFAR-100. For CIFAR-10 change the checkpoint, set `--add-backend ordered --duty .42` and omit `replay`. Choose a free device with matching CUDA and NVML indices.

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

### Fixed-shape inference throughput and energy per image

![Eager and CUDA Graph inference throughput and gross board energy on RTX 4090](docs/research/network-energy.svg)

On **CIFAR-10**, the profiler selected ordered accumulation for 8 of 10 eligible layers. Packed graph throughput rose from 8,325 to **9,232 images/s** and energy fell from 65.2 to **59.4 mJ/image**. PyTorch and SpikingJelly torch graphs used 103.6 and 95.5 mJ/image. On **CIFAR-100**, the default packed graph for the plain residual model used **56.2 mJ/image**. All predicted classes matched PyTorch on these subsets. Native logits still differed.

<details>
<summary>Reproduce paced inference or tune a SEW-ADD model</summary>

We used the best seed 2026 checkpoints and the first 8 and 7 validation batches respectively, with 32 images each, T=4, FP32 and TF32 off. Each batch ran for at least 1.2 seconds per backend in rotating order. Bars show window medians. Throughput uses active wall time including synchronization. Gross NVML energy includes cooling pauses and idle board power at about one-third duty. Peak sampled temperature was 58°C. Each batch was scored once despite repeated timing. See the table above for full test accuracy.

Timing includes neuron reset. Graphs copy inputs and clone outputs. We excluded loading, host transfer, encoding, unpacking, scoring, tuning and capture. CuPy ran eager because it may allocate outside the PyTorch graph pool. We observed a custom CuPy neuron kernel for PLIF. For IF we verified only the backend setting.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_cifar_energy --device-index 0 \
  --resume runs/c10/best.pt --data ./data --batch-size 32 --max-eval-batches 8 \
  --torch-graphs --output inference.json
```

Use a trained `model` and matching `PackedSpikes` for `example` and `batch`. Replay on the preparation stream. Rebuild after changing weights, shape, device or stream.

```python
from snngrow.experimental import PackedInference

runner = PackedInference(model.eval(), example, tune_add=True)
logits = runner(batch)
print(runner.add_profile)
```

With `tune_add=True`, pass `guard_samples=[low, high]` to calibrate on additional matching packed batches. Inspect `runner.add_profile` for the fraction of positions with at least two active streams. A candidate must preserve all current bits, reduce the mean of per-batch median latencies by more than 3%, and stay within 3% of baseline on the highest-overlap batch and 10% on every other batch. Training supports the same checks via `model.calibrate_(example, guard_samples=[low, high], numeric_policy="exact")`. Tuning requires `auto` and no preset inference plan. Replay does no density readback.

One CIFAR-10 check used three batches of 32 for calibration and 256 other images for validation. Logits matched the default graph. Default, single-batch and three-batch selection reached 7,939, 8,909 and 8,893 images/s respectively. Extra samples guard against regressions and gave no additional speedup in this run.

</details>

<a id="partial"></a>

### Can an ordered pair catch up with cuDNN?

![Latency of two-stream convolution across firing rates and overlap patterns](docs/research/dual-stream-rate.svg)

With two independently firing inputs at **80%**, the packed forward took **706.5 µs** at 128 frames, compared with 728.7 µs before and 331.7 µs for pre-summed cuDNN. Paired improvements ranged from 3.06% to 3.40% across seeds. At **0.1%** the same kernel dropped from 501.7 to 123.6 µs, 2.44× faster than that dense control. The warp now skips empty channels even when the two streams have different activity. It still adds coincident weights twice in FP32.

![Board energy and active time of a two-stream forward](docs/research/dual-stream-energy.svg)

At 80% firing the median energy fell **4.8%**, from 380.7 to 362.5 mJ per forward. Ranges overlapped (353.5–397.9 and 358.2–395.1 mJ). The new kernel still consumed 1.83× the energy of pre-summed cuDNN, or 1.44× when cuDNN also had to add the dense inputs. Lower power did not offset longer execution.

<details>
<summary>Why reducing input traffic alone may not close the gap</summary>

In this SM86 build, 2,304 of the 2,604 instructions in the four-channel dense loop were predicated FP32 adds. At 128 frames the full tile schedule has 9.66 billion possible additions. This points to arithmetic issue cost. Static instruction counts cannot establish the hardware bottleneck. Collapsing two sequential adds into a multiplication can change rounding and subsequent spikes.

All 24 paired cases matched the previous packed output exactly. The maximum absolute difference from pre-summed cuDNN was 8.11×10⁻⁶. At 64 frames one of the three 80% cases regressed 3.2%. Sharing 12 of 16 channels at 128 frames was also slightly slower. The shared-row case ties 24 of 32 rows. The dual-stream path uses 3×3 filters, stride 1, 64 input and output channels, FP32 with TF32 off. Use 23 interleaved CUDA Event rounds per seed (919, 1919, 2919 for independent 80% and 919 elsewhere). Compare against `59b75e4` with `--baseline` pointing to its trusted ABI-compatible extension. Add `--baseline-ordered` for latency only. The separate board test uses seed 914 and eight paced rounds with NVML.

```bash
python -m tools.benchmark_cifar_tiles --dual-only --ordered --batches 64 128 \
  --rate .8 --seed 919 --repeats 23 --inner 3 --output dual.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 2 --include-merge --batches 128 --rate .8 --pairs 8 \
  --duty .36 --seconds 1 --output dual-energy.json
```

</details>

<a id="results-933"></a>

## P9.33 · Direct channel packing from IF

**The main weight-gradient kernel requested about 48% fewer global load sectors for one stream and 43% fewer for two.** The new path reuses each output gradient across 16 input channels on the 32×32 test. Decoding two streams also cost about 38% more warp instructions, so this layout is opt-in. Both servers were busy during profiling. These counters and correctness checks leave the idle-GPU comparison against cuDNN channels-last and training energy open.

![Global loads, warp instructions and tensor pipe activity across three layouts](docs/research/tc933-profile.svg)

- **Reduction and decoding**　Two fragments share one 6 KiB buffer, down from 12 KiB. The order of the four-warp FP32 reduction is unchanged. Spatial decoding skips carry handling for a single stream and shares bit shifts across three horizontal taps for multiple streams.
- **Between layers**　The first IF in a stock SEW-ADD block writes one 16-bit word per group of 16 channels at a pixel. The next 3×3 convolution uses the same buffer in forward and backward. Each logical spike takes one bit, plus storage for the zero border. Unit-stride ADD convolutions reuse low and carry planes for dWeight, preserving counts across up to three overlapping streams. The public `PackedSpikes` format stays unchanged.
- **Matrix operations**　CUTLASS MMA uses FP16/BF16 register fragments and FP32 accumulation. The 1×1 projection input gradient still uses cuBLAS GemmEx. Each channel-layout dWeight warp covers 16 output and 16 input channels. The spatial path uses 32×8.

<a id="channel-933"></a>

### Does the network update match?

![How one channel buffer serves forward and backward, with its allocation cost](docs/research/tc933-layout.svg)

We tested CIFAR-10 SEW-ResNet18 ADD from three epoch-100 checkpoints (seeds 2026, 2027 and 2028), one batch of 32 and four time steps each. Across all six FP16/BF16 cases, this version’s spatial and channel paths used the same AMP rounding policy. **First-step logits, loss, 62 parameter gradients, 60 buffers and updated parameters matched.** Each first CUDA Graph update also matched its eager counterpart. Incremental peak allocation during capture rose from 507.3 to 511.5 MiB, about 4.2 MiB more. This test covers one step. [Network checks](docs/research/tc933-network.csv)

A separate forward check used two training batches per case without optimizer updates. Across 20 IF cells and 943,718,400 decisions, the two packed layouts had **zero spike differences** and bitwise-identical logits. The native IF kernel executed about 53% fewer warp instructions than the original IF and transpose kernels combined, excluding border initialization and allocation. [Event checks](docs/research/tc933-events.csv) · [IF counters](docs/research/tc933-if.csv)

All 24 packed 3×3 weight-gradient cases matched the P9.32 binary bit for bit. Twelve unit-stride cases also tested the channel path. Stride-two cases use spatial bits and leave that CSV field empty. [Per-shape checks](docs/research/tc933-dw.csv) · [Nsight Compute counters](docs/research/tc933-profile.csv)

<details>
<summary>Enable the channel layout and repeat the comparisons</summary>

Set `native_channels=True` together with `match_amp=True`. The standard IF and native BN requirements in the next section still apply. Module hooks at the hidden boundary preserve conventional packed spikes there. The example checks actual dispatch.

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

For an idle GPU, set `CHECKPOINT` and `DATA`. The optional `P932_EXTENSION` must be an absolute path to a trusted, ABI-compatible extension you built from `5a720eb`. Loading the extension executes native code. Omit `--previous` without this binary. For another physical GPU, set both `CUDA_VISIBLE_DEVICES` and the three commands’ `--device-index` accordingly.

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

The layer benchmark starts with prepared NCHW, channels-last and packed operands. The network comparison covers PyTorch AMP and both AMP-matched packed layouts, reporting active and paced throughput, peak allocations and total NVML board energy. The figure uses Nsight Compute 2022.2 on a shared RTX 3090 at 3×3, stride 1, 128 frames, 64 input and output channels and independent 80% firing. We left clocks and caches unchanged and profiled each path once per precision. The counters cover the main kernel, excluding split merging. L1/TEX load sectors do not directly measure DRAM traffic or joules.

</details>

<a id="results-932"></a>

## P9.32 · Reusing packed windows and matching AMP thresholds

**The clearest network gain was memory.** On CIFAR-10 SEW-ResNet18 ADD, the packed path with AMP rounding used **507.3 MiB** of incremental peak allocation during CUDA Graph capture, down from **801.9 MiB** with native PyTorch AMP. Spikes and logits matched on the first batch from each of three checkpoints. Gradients still differed. The packed weight gradient came close to cuDNN including layout conversions. Prepared channels-last inputs still gave cuDNN a clear lead.

![Weight gradient speedup over P9.31 and a breakdown against two cuDNN layouts](docs/research/tc932-dw.svg)

**Where did the speedup come from?** A warp now uses each three-tap packed window for 32 output channels instead of 16. It forms CUTLASS MMA fragments in registers and keeps the same FP32 split reduction order. Across 24 paired tests against the P9.31 binary on an RTX 4060 Laptop, weight gradients matched bit for bit and the median speedup was **1.32×**. These are development microbenchmarks subject to clock variation. [Per-case medians](docs/research/tc932-dw.csv)

Nsight Compute profiled 3×3 dWeight on an RTX 3090 with 128 frames, 64 input and output channels, 32×32 pixels, unit stride and two independent streams at 80% firing. The main kernel executed 2.36 million Tensor Core instructions in both versions and both precisions. Total warp instructions fell from 100.0 to 53.3 million and global load sectors fell by about 16%. Registers per thread rose from 39 to 55 and shared memory per block from 6 to 12 KiB. Active warps dropped from about 83% to 45% of peak. The main FP16 kernel still took 266 µs against 184 µs for cuDNN, which spent another 84 µs converting NCHW activations and gradients. Decoding and shared-memory reduction remain useful targets. [Counters](docs/research/tc932-profile.csv) · [Kernel durations](docs/research/tc932-cudnn.csv)

<a id="amp-932"></a>

### Two independent options

- `reuse_tiles=True` shares one channel transpose between the main 3×3 and shortcut 1×1 branches of SEW-ADD projections. Each source stays at one bit per spike. Two planes per 16 channels preserve counts from two or three streams, including overlaps. The scratch tile lives only between the two uses. Backward retains the original bits and uses cuBLAS GemmEx for the 1×1 input gradient.
- `match_amp=True` rounds currents before native BatchNorm and updates the IF voltage in FP16 or BF16 at each step. A CUDA warp ballot writes packed events directly. The default keeps FP32 normalization and state. Use an IF cell with threshold 1, reset 0, α=4, zero initial state and differentiable reset. Disable recomputation, current caching and IF-BN backward fusion. The final voltage also uses the AMP dtype.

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

![Spike differences across 20 IF cells and relative gradient errors](docs/research/tc932-amp.svg)

We used one training batch of 32 with four time steps per epoch-100 checkpoint, seeds 2026, 2027 and 2028. Each precision covered 235,929,600 decisions. With tile reuse alone, FP16 and BF16 differed from PyTorch AMP at 940,492 and 1,689,342 positions, starting at the stem. Matching rounding brought both counts to zero. Top-1 changes fell from 10/96 to 0/96 in each precision. Median first-step relative L2 across 62 parameter gradients fell from 0.567 and 0.672 to **0.000387 and 0.00491**. Residual gradients still accumulate in FP32. Weight gradient reductions and output precision differ from native AMP. Agreement on these examples does not guarantee identical results on new inputs or later updates. [Totals](docs/research/tc932-events.csv) · [Per cell and step](docs/research/tc932-cells.csv) · [Gradients and predictions](docs/research/tc932-grad.csv)

<a id="train-932"></a>

### Full training steps on a shared GPU

![Ranges of active throughput, capture memory and shared board energy across four paths](docs/research/tc932-train.svg)

Median active throughput for matched AMP versus PyTorch was **747 / 723 images/s in FP16** and **724 / 694 in BF16**. Tile reuse alone moved FP16 from 758 to 756 and BF16 from 758 to 783 images/s. The observed ranges overlap. A consistent speedup remains unproven. The matching first step also did not imply identical training trajectories. Mean loss over eight updates in BF16 was 0.3567 versus 0.3666.

Four pairs of updates per window were separated by three 0.45 s cooling breaks. Including breaks, the matched path processed 151 and 150 images/s in FP16 and BF16. NVML cumulative energy included those breaks and four other compute processes, normalized by images from this task. Matched AMP versus PyTorch measured **1,705 / 1,673 mJ/image in FP16** and **1,714.5 / 1,709.8 in BF16**. These shared board readings cannot isolate model energy. The highest sampled temperature in the reported windows was 69°C. Trials stopped at 70°C were excluded. [Per-window throughput, memory and energy](docs/research/tc932-shared.csv)

<details>
<summary>Measurement conditions and commands for an idle GPU</summary>

Linux RTX 3090, PyTorch 2.7.1+cu118, CUDA Toolkit 11.7. Each window resets model and momentum at epoch 100 of seed 2026. We rotated path order and replayed the same eight encoded batches. Each CUDA Graph covers forward, cross entropy, backward and SGD. Static loss scales were 32 for FP16 and 1 for BF16. Each first graph update matched eager execution of the same path. Capture figures measure peak PyTorch allocations above the baseline before loading each model. Nsight Compute 2022.2 left caches and clocks unchanged. The layer chart sums kernel durations from one trace per path and excludes input preparation and host time. Relative dWeight L2 against cuDNN was 0.000202 in FP16 and 0.00164 in BF16.

The public measurement tools require an idle GPU. Set `CHECKPOINT` and `DATA` to a trusted full training checkpoint and CIFAR directory. `P931_EXTENSION` must be an absolute path to an ABI-compatible extension you built from `84314d6`. Loading it executes native code. The idle run includes an additional gate baseline and the standard metering tail. Its energy protocol differs from the shared measurements.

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

## P9.31 · Packed convolution on Tensor Cores

**The new kernels raise packed training throughput by 35% in FP16 and 34% in BF16.** Native PyTorch AMP still leads in throughput and measured board energy. The packed path uses about 6.5% less memory at CUDA Graph capture. These are short runs on an RTX 4060 Laptop, with measurements for each precision taken on the same GPU.

![Packed training throughput, energy and memory](docs/research/sew-tc-train.svg)

[Training measurements](docs/research/sew-tc-train.csv) · [First-step gradient comparisons](docs/research/sew-tc-grad.csv)

**How the computation works.** Each spike stream stays at one bit per event. A warp transposes bits from spatial to channel order. For two or three streams, two bit planes preserve counts from zero through three. Only register fragments expand to FP16 or BF16 for CUTLASS 16×8×16 matrix multiply-accumulate (MMA). These are numeric Tensor Core operations. The gate backend remains available for conditional addition. No dense spike map or dense im2col buffer is created by the packed kernels.

The 3×3 forward and weight gradient accumulate in FP32. Backward reads the original bits, shares a three-tap window and combines partial weights in fixed order. Numeric 3×3 input gradients use cuDNN and widen to FP32. Shortcut 1×1 input gradients use cuBLAS GemmEx with FP32 accumulation. The policy is opt-in because it rounds the incoming gradient to the autocast dtype. Use appropriate loss scaling and check gradients for overflow.

<a id="layers-931"></a>

### When does it beat cuDNN?

![Convolution latency against the faster dense layout](docs/research/sew-tc-layers.svg)

At 80% firing, packed forward won **9 of 12** comparisons against NCHW and **5 of 12** against the faster of NCHW and channels_last. On the 32×32 three-stream FP16 projection it took **285 µs** versus **414 µs** for the faster dense baseline. The weight gradient still took **781 µs** versus **466 µs**. This remains the largest gap. [Per-shape times and errors](docs/research/sew-tc-layers.csv)

**Gradient agreement.** On individual convolutions, relative L2 error against native AMP stayed below 0.00030 in FP16 and 0.0024 in BF16. For the first full-model update, logits matched the packed gate path on all six checkpoint/precision pairs. The largest relative gradient errors versus gates were 0.00024 and 0.00192. Against PyTorch AMP the same comparison reached **0.695 and 0.899**, with 0–4 changed predictions per batch. The packed model retains FP32 currents through normalization. Errors near firing thresholds can propagate through the network. Treat these paths as numerically distinct.

### Try packed MMA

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

Use SM80+ CUDA autocast, `memory_efficient=False`, 8/16/32 square inputs, stride 1 or 2, 3×3 padding 1, unit dilation, one group and 64–1024 input and output channels in multiples of 64. CPU, FP32, torch.compile and unsupported geometries retain their existing implementations. Use `packed_terms_conv2d` with a bias-free filter for ADD. Inspect the counters during eager execution or graph capture. Graph replays do not re-enter Python.

<details>
<summary>Measurement protocol and Linux commands for P9.31</summary>

- **Operators.** Six shapes per precision, 128 frames, independent streams, 11 shuffled rounds of four calls per graph. The packed timing includes channel packing, padding and forward weight layout. Both dense baselines start from summed numeric inputs. Phase inputs use their target precision. The two input-gradient operands are numeric on every path.
- **Network.** CIFAR-10 SEW-ResNet18 ADD, T=4, batch 32, three checkpoints (seeds 2026–2028 at epochs 100, 99 and 94). Each path ran three windows per checkpoint with the same eight batches, restored weights, fresh momentum and LR 0.001. FP16 used a fixed loss scale of 32. We checked 13 MMA forwards, 13 MMA weight gradients, 13 numeric 3×3 input gradients and three cuBLAS calls per update. The stem and 4×4 stages retain gates. All first graph updates matched eager results for their own path. IF-BN backward fusion and TF32 were off.
- **Scope.** Windows, Python 3.13, PyTorch 2.6.0+cu124, CUDA Toolkit 12.8 and cuDNN 9.1.0. Training includes device copies, SGD, metrics and polling. Data preparation and capture are excluded. Incremental capture peaks exclude earlier graphs. Windows NVML includes desktop activity and a 0.5 s tail for each window. Training reached 59°C sampled. These windows cannot establish steady-state power or convergence.
- **Profiling.** Both server GPUs were busy. Disassembly of the Linux SM89 build confirmed FP16 and BF16 HMMA. In the 32×32 stride-one two-stream case the driver reported theoretical residency of 20/48 warps for forward (88 registers/thread) and 48/48 for dWeight (39 registers/thread). Nsight Compute 2025.4.1 on WSL returned `ERR_NVGPUCTRPERM`. Actual occupancy and stall counters remain unmeasured.

Use one idle Linux GPU with nvcc, a matching NVML index, a trusted full checkpoint and new output paths for each seed. Hardware counters require profiling access.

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

## P9.30 · Does packed training beat cuDNN?

On an RTX 4060 Laptop, packed FP32 trained faster than the dense FP32 control and used less memory. PyTorch AMP trained faster than either FP32 path. For a single convolution's weight gradient, **cuDNN won all six high-firing cases**. These are short measurements on a shared display GPU. The [earlier RTX 4090 results](#results-929) use a different protocol.

![Relative weight gradient latency by firing rate](docs/research/sew-gate-reuse.svg)

The 3×3 backward kernel reads each window bit once per input channel and count plane to gate up to three adjacent contributions. It doubles each loaded gradient once for the carry plane. Each tap still consumes four pixels from left to right, low plane before carry. The input streams stay at one bit per spike. State, weights and gradients stay FP32.

Across [18 cases](docs/research/sew-gate-reuse.csv), every weight gradient matched P9.29 bit for bit. The largest relative L2 difference from cuDNN was 1.14e−6 or less. At 1% firing, packed won four of six comparisons. At 17% and 80%, cuDNN won all six. At 80% the median latency reduction against P9.29 was 6.8%, with packed still taking 1.36–2.03× the cuDNN time.

<a id="precision-930"></a>

### Throughput, memory and gradient differences

![Training throughput, capture allocations and board energy](docs/research/sew-precision-sgd.svg)

[Training windows](docs/research/sew-precision-sgd.csv) · [Inference checks](docs/research/sew-projection-graph.csv)

- With IF-BN backward enabled, training reached **389 images/s** versus **280** for PyTorch FP32 and **647** for AMP FP16. Incremental peak allocation at graph capture was **742 MiB** versus **1,471** and **802 MiB** respectively. These figures exclude earlier graphs and differ from reserved memory. The two packed modes had overlapping energy ranges.
- Every captured first update reproduced its own eager logits, loss, gradients, parameters and BN buffers. Compared with ordered FP32, IF-BN preserved logits with relative gradient L2 below 1.63e−7. PyTorch FP32 agreed on all first-batch predictions, yet its relative gradient error reached **0.209**. FP16 and BF16 changed 1–4 predictions per 32 examples and reached **0.769**. Equal classifications alone cannot establish training equivalence.
- Replacing only `layer2.0.first` with single-kernel three-stream Conv-BN-IF preserved all 37,748,736 projection bits and all logits across nine checkpoint/batch pairs. Eager allocation above the prepared model stayed at 92 MiB. Median graph latency moved less than 1% per checkpoint in either direction. This remains an inference experiment.

<details>
<summary>Measurement conditions and Linux commands for P9.30</summary>

The RTX 4090 and 3090 were busy. We used a Windows RTX 4060 Laptop GPU, PyTorch 2.6.0+cu124 and cuDNN 9.1.0. We ran the CUDA 11.8 SM89 kernel binaries directly for the first chart, with five calls per graph and 13 shuffled rounds. The dense control started from pre-summed inputs. The packaged kernel instruction sections matched the measured ones. In the 32×32 kernels, static LOP3 counts fell from 75 to 24 at stride 1 and from 95 to 32 at stride 2. Registers rose from 56 to 64 and 63 respectively. These are binary counts. No new Nsight Compute runtime counters were available.

[Windows extension cross-check](docs/research/sew-gate-windows.csv) used CUDA Toolkit 12.8, eight calls per graph and nine rounds at 3%, 17% and 80%. All 18 gradients matched the previous extension bitwise. Fifteen medians improved, three regressed by up to 3.4%. GPU clocks varied between rounds. Avoid combining absolute times across builds.

For the second chart, we compiled the extension and inference DLL with CUDA Toolkit 12.8, staged the CIFAR-10 batches and used Windows NVML for local checks. The seeds 2026–2028 used checkpoints from epochs 100, 99 and 94. Each ran two alternating windows per group with fresh momentum, LR 0.001 and identical encoded batches within each seed. Ordered FP32 ran in both groups (12 windows versus six per other path). We verified 20 dense convolution output dtypes per model. TF32 was permitted, actual use was unverified. FP16 used a fixed loss scale of 32. All paths used FP32 temporal readout reduction and cross entropy.

Throughput includes device copies, updates, metrics and polling. NVML readings also include desktop activity and an extra 0.5 s per window. The highest sampled training temperature was 59°C. Short restarts cannot measure sustained efficiency or convergence. Inference used three validation batches per seed and 12 alternating replay rounds without input copies.

For a separate Linux run, expose one idle GPU, match its NVML index, install nvcc, and keep an ABI-compatible P9.29 (`936b541`) build in `../prior/`. Use a trusted T=4 CIFAR-10 SEW-ResNet18 ADD IF checkpoint and fresh output paths per seed. These commands use the Linux idle-board checks and load CIFAR-10 directly.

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

## P9.29 · When is SNNGrow faster than cuDNN?

**Whole model.** A short SEW-ResNet18 ADD training burst with optional IF + BN backward fusion reached **2,096 images/s** on an RTX 4090. The PyTorch reference using cuDNN convolutions reached **1,340**. This is a comparison of two network implementations. The dense reference implements IF and its surrogate with PyTorch operations.

**One convolution.** In 15 matched tests of 3×3 weight gradients, the packed implementation was faster in 5 by median time. Two leads were below 1%. At 80% firing, cuDNN won all five shapes. The chart shows where to expect a gap.

![Weight gradients by size and firing rate](docs/research/sew-dw-tiles.svg)

At 8×8, stride 2, 256 → 512 channels and 17% firing, the new CUDA path cut latency from **447.6 to 279.4 µs**. cuDNN took **183.0 µs** with the dense input sum already prepared. Each packed stream uses one bit per spike. The kernel prepares two count planes per window once, then reuses them across pairs of input and output channels. Coincident spikes keep their multiplicity. All 15 outputs matched the previous extension byte for byte. Worst relative L2 against cuDNN was below 9e−7.

This path targets aligned 128-frame SEW stages with 8, 16 or 32 pixels per side, 2048 / width input channels, 1× or 2× as many output channels according to stride, and two or three streams. It allocates up to 16 MiB of temporary windows. The chart includes that work. Other shapes keep the previous dispatch.

Nsight Compute 2022.3 on a real training batch showed 80 → 56 registers per thread for the main 8×8 three-stream transition kernel. Long scoreboard stalls fell from 64.4% to 34.2% and SM throughput rose from 33.6% to 80.7% of peak. The old kernel took 425.2 µs vs 4.7 µs for preparation and 195.3 µs for the new kernel. Fused 16×16 IF and BN partial reductions still reached about 92% of peak DRAM bandwidth. These replay counters are separate from the seeded CUDA event tests above.

<a id="ifbn-929"></a>

### Using fused IF and BatchNorm gradients

```python
from snngrow.experimental import packed_sew_resnet18

model = packed_sew_resnet18(
    small_stem=True, num_classes=10, add_backend="ordered",
    bn_mode="torch", memory_efficient=False, backend="cuda"
).cuda().train()
model.fuse_if_bn_backward_()
```

Enable before calibration or CUDA Graph capture. The switch is outside the state dictionary. Use `model.fuse_if_bn_backward_(False)` to disable it. Eligible blocks use native training BN once and reuse its saved statistics. The first kernel combines the IF recurrence, surrogate and partial BN sums. The second finishes BN and reuses the gradient buffer. This requires saved FP32 activations, four IF steps, batch ≤32 and 16×16 or 32×32 maps. Unsupported cases retain their previous implementation.

![Short training windows](docs/research/sew-burst.svg)

CIFAR-10, batch 32, 4 steps, deterministic FP32 with TF32 off. Each path restarted from the seed-2026 epoch-100 checkpoint with fresh momentum for four alternating windows. Each window timed four consecutive SGD updates (LR 0.001), including device input copies, cross entropy, backward, optimization and metrics. Median rates exclude preparation, capture and between-window cooling. Short NVML energy measurements include a fixed 0.5 s tail. The energy ranges of the two new variants overlap.

Ten fused nodes ran. The first logits and BN buffers were identical. Gradient relative L2 across 62 parameters was 1.47e−7 vs unfused. The default ordered path matched the previous extension bit for bit. Single-batch allocation above idle was 741.7 MiB for either packed variant vs 1,471.3 MiB for PyTorch, both in eager execution and during graph capture. Fusion is opt-in because its reduction order changes.

<a id="cold-929"></a>

### Training from scratch under a thermal limit

![Early training loss and accuracy](docs/research/sew-cold.svg)

The three runs used the same random initialization, the same 128 successive batches (4,096 training images), SGD at 0.01, momentum 0.9 and weight decay 0.0005. Weights, BN statistics and momentum carried across updates. The checkpoint supplied configuration only. Each run used a single graph and excluded data staging and graph setup.

Each step was paced to an 8% duty target with extra thermal waits. Ordered, PyTorch and fused ran in that order, starting at 55°C and peaking at or below 65°C. Active throughput was 1,841 / 1,318 / 1,887 images/s respectively. Only 2.22 / 3.11 / 2.17 seconds of the 90 / 195 / 167 seconds elapsed were active. **Cooling and run order dominate elapsed throughput and board energy.** This run does not establish sustained full-load performance.

Comparing the first and last 32 updates, mean loss fell from 2.365 to 2.238 for fusion, 2.363 to 2.235 for PyTorch and 2.366 to 2.251 for ordered. Training top-1 over the last 32 updates was 15.33% / 15.53% / 14.84% respectively. One seed and less than an epoch only show early learning. Final accuracy and convergence remain open.

<a id="channel-929"></a>

### Replaying filters near threshold

![Channel replay and gradient error](docs/research/sew-channel-replay.svg)

The diagnostic first screens its own dense BN and pre-reset voltage. For each filter with a near-threshold site it runs ordered packed convolution across all frames and positions, retaining BN coupling. The backward pass uses a single input gradient and packed weight gradient across all filters. A separate audit checks selected channels against a full ordered replay. The reference never supplies decisions or overrides a spike.

We used 10 batches each from seeds 2026, 2027 and 2028 at epochs 100, 99 and 94. A 3e−6 margin replayed **1,809 of 144,000** output channels including alignment. Weighting by dense convolution geometry, extra work fell from **74.35% to 2.46%** vs whole-layer replay. The 799,561 spike differences and 13 prediction changes in the PyTorch control fell to zero on these inputs. Worst gradient relative L2 increased slightly from 1.23e−6 with whole-layer replay to 1.26e−6. Widening the margin to 3e−4 reduced that error to 1.15e−6 at 49.52% extra work.

This fixed-weight diagnostic still uses full dense screening and host decisions. The estimate covers additional convolutions including alignment and padding. It excludes audits, screening and packing. It cannot predict speedup and was excluded from the network timings.

[Kernel latency](docs/research/sew-dw-tiles.csv) · [Nsight counters](docs/research/sew-windows-ncu.csv) · [Short windows](docs/research/sew-burst.csv) · [Learning curves](docs/research/sew-cold.csv) · [Replay and gradients](docs/research/sew-channel-replay.csv)

<details>
<summary>Reproduce P9.29</summary>

Use the same Linux SM89 build for both extensions (Python 3.9, PyTorch 2.5.1+cu118, cuDNN 9.1.0). Keep the trusted `ca32b65` extension under `../prior/`. Use a trusted full CIFAR-10 SEW-ResNet18 ADD IF T=4 checkpoint. Run the threshold probes in separate directories for each seed. Expose one idle GPU and match the physical NVML index. Monitor temperatures and cool between measurements. Nsight Compute requires counter access.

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
<summary>P9.28 · Backward kernels, fusion and threshold diagnostics</summary>

<a id="backward-928"></a>

## P9.28 · What changed in a training step

**SEW-ResNet18 ADD reached 1,964 images/s with SGD**, up 6.3% from 1,848 on the previous packed extension. The PyTorch reference with cuDNN convolutions reached 1,324. These are short FP32 runs on a single RTX 4090 with CIFAR-10, four IF steps and batch size 32. They measure this network and reference implementation. Individual cuDNN convolutions can still be faster.

![Training throughput, memory and board energy](docs/research/sew-sgd.svg)

Each of four alternating windows starts from the same seed-2026 epoch-100 weights with fresh momentum buffers. Eight updates include a device input copy, cross entropy, backward and SGD (LR 0.001). Active throughput includes metrics and synchronization. It excludes preparation, capture and cooling. NVML energy **includes** cooling at an 8% target duty cycle. Ordered used **582 vs 613 vs 845 mJ/image** for the new extension, prior extension and PyTorch respectively. The window ranges for the two packed versions overlap. These are paced board readings, not sustained power estimates.

One-batch eager peaks subtract idle allocation. Capturing the graph took 741.7 MiB for ordered, 728.3 for prior and 1,471.3 for PyTorch above idle. Recomputing activations reduced capture to 308.9 MiB at 1,638 images/s. Including staged inputs and allocator caches, replay reservations were 1,159 / 1,098 / 1,807 / 716 MiB respectively. Each path matched its own eager first update. Ordered matched prior and recompute bit for bit on first-batch logits, loss, 62 parameter gradients and BN buffers. PyTorch differed on one prediction. This protocol cannot establish convergence.

### Backward kernels

![Paired CUDA event measurements](docs/research/sew-backward.svg)

On a fixed real batch, 24 graph rounds without SGD put backward at **12.26 → 11.28 ms** vs **17.30 ms** for PyTorch. Forward plus backward took 16.46 → 15.47 ms vs 23.10 ms. The chart isolates individual operations on seeded tensors. All six outputs passed byte comparisons. dWeight uses three independently packed streams at 17% density.

* **dInput** at the 8×8 → 4×4 transition uses a cuBLAS SGEMM and ordered spatial sums. Both operands are real gradients or weights. No spikes are expanded. Nsight Compute 2022.3 counted 19.87 billion executed FP32 FMAs in the previous cuDNN kernel vs 2.42 billion in the selected CUTLASS SGEMM. The new path trades temporary columns for speed and adds 13.4 MiB to the measured eager peak. Dispatch is limited to contiguous FP32, 128 frames, 256 → 512 channels, 3×3 stride 2 with padding 1, SM89 and deterministic cuDNN 9.1.0, with benchmarking and TF32 off.
* **dWeight** skips padding checks for 1×1 and overlaps loads for short rows. The 3×3 kernel stayed flat. A 99.6% L2 hit rate and 68.0% long scoreboard stalls point to dependent loads even when data is cached.
* **IF backward** preloads four voltages and upstream gradients before the reverse recurrence. At 32×32, instructions fell from 26.5 to 12.1 million, but DRAM throughput was already near 94% of peak. BN backward reached 78%. Counter replay times are separate from the chart.

<a id="fusion-928"></a>

### Two fusion experiments

![Training and inference fusion](docs/research/sew-local-fusion.svg)

Training combines the IF surrogate with BN partial sums, then finishes BN in place in a second kernel. At 16×16 the largest relative L2 error across current, scale and bias gradients was 1.95e−7 or less. A frozen three-stream projection preloads weights across time and skips inactive channels. Its single kernel produced identical packed bytes and saved 16 MiB vs the existing two-stage path, which was still slightly faster. Both experiments remain outside the training defaults and the network results above.

<a id="margin-928"></a>

### Catching threshold flips

![Threshold bands and gradient differences](docs/research/sew-margins.svg)

Small rounding differences can cross an IF threshold, change the reset and alter downstream gradients. The diagnostic screens **its own** PyTorch training voltages. If any site falls within the chosen distance of threshold, it reruns that convolution with ordered packed inputs for the entire batch and sequence. This preserves BN coupling. No reference spikes are injected.

We selected 3e−6 on batches 0–5 of each seed and checked batches 6–9 separately. Across seeds 2026 / 2027 / 2028 (checkpoint epochs 100 / 99 / 94), the 30 batches had **799,561 → 0 spike differences** and **13 → 0 prediction changes** vs ordered. Worst relative gradient L2 fell from 0.504 to 1.23e−6. That required 438 of 600 convolution replays. The hybrid uses dense screening and host decisions, so this is a diagnostic result on fixed weights. Other inputs, weights or dtypes can still flip.

[Training windows](docs/research/sew-sgd.csv) · [Forward and backward](docs/research/sew-phases.csv) · [Kernel timings](docs/research/sew-kernels.csv) · [Nsight counters](docs/research/sew-ncu.csv) · [Per-batch gradients](docs/research/sew-margins.csv)

<details>
<summary>Reproduce P9.28</summary>

Use a trusted full CIFAR-10 SEW-ResNet18 ADD IF checkpoint at four steps. Expose one idle GPU and check its physical NVML index. Place a compatible build of `8beb65d` in `../prior/`. Fusion needs Linux and nvcc. Profiling needs Nsight Compute permissions. Run the margin probes in a fresh directory per seed, counting only batches 6–9 from the second file. Monitor temperature and cool between groups.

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
<summary>P9.27 · Adaptive convolution, single-kernel inference and training graphs</summary>

<a id="transport"></a>

### Adaptive scheduling for three packed streams

![Latency and gross board energy with and without automatic selection](docs/research/adaptive-stripes.svg)

On CIFAR-10 SEW-ResNet18 ADD, the default `auto` now selects the ordered CUDA tile for large three-stream 32×32 projections with a 3×3 kernel and stride 2. Layer latency fell **39.4%** (236.42 → 143.23 µs) and board energy fell **39.5%** (239.05 → 144.73 mJ). Most of this comes from kernel selection. The previous explicit ordered path took 144.77 µs and 141.78 mJ. Its latency improvement was 1.1%. Measured energy ranges for the two ordered versions overlap.

We replayed the first validation batch from three checkpoints (seeds 2026–2028), 32 images × four steps, 64 → 128 channels. Bars show the median of the three per-seed medians. Event timing covers graphs of eight layer calls, excluding setup. Separate NVML intervals include pauses. Starting with the same packed streams, decoding and adding them in one pass before cuDNN took 158.58 µs. Pre-summed cuDNN took 148.74 µs.

The gate stays numeric. Within a 4×16 output stripe, a warp votes on all nine input rows, including shared halos, for 16 input channels. If no site contains two or more spikes, the warp reads only parity for the additions and skips inactive channels. Otherwise it checks the highest occupied count per channel. Dense and all-tied fast paths stay in place. Both loops interleave two channels, keeping additions in order. Each new input reselects the loop inside CUDA Graph replay. No host readback or global count map is needed.

On seed 2026, 522 of 2,048 channel groups had no overlap. With warm caches, Nsight Compute 2022.3 measured **117.72 → 117.21 million** warp instructions for ordered. Short scoreboard stalls fell from 10.27% to 8.13%, with 80 registers per thread and 509,325,568 active FP32 additions in both builds. The previous auto kernel used 220.46 million instructions. Explicit row prefetch and per-pixel branches did not improve the selected tile.

<a id="one-kernel"></a>

#### Single-kernel inference

![Three ways of consuming convolution currents](docs/research/single-triple.svg)

One CUDA launch consumes three 1-bit streams, applies frozen BN, carries IF voltage in registers for four steps and writes packed spikes. Aligned eight-filter loads reuse the transposed shared weight tile. All three outputs match byte for byte. The single kernel needs only **0.50 MiB** of extra eager allocation. It takes 153.47 µs versus 147.58 µs for convolution followed by fused BN + IF. Energy ranges overlap. This Linux nvcc experiment covers 64 → 128 channels, FP32 and zero external state. It stays outside the training and default inference paths.

<a id="sew-step"></a>

#### Does this improve the training step?

![Active throughput and gross energy ranges in eager training](docs/research/sew-updates.svg)

**No consistent whole-network speedup yet.** With fresh SGD, auto went from 864 to 863 active images/s. Ordered fell from 967 to 823, with overlapping ranges. PyTorch with cuDNN reached 491. Each of four windows per backend starts from the same seed-2026 checkpoint and uses the same five prepared training batches. This includes forward, CE, backward, SGD and synchronization. The energy counter includes pauses at 8% target duty. Data loading, encoding and setup are excluded.

CUDA Graph replay isolates the kernel work. Over 24 rounds on a fixed batch, auto forward including CE went from **4.615 to 4.514 ms**, backward from 12.249 to 12.265 ms and the combined duration from **16.868 to 16.779 ms**. New auto finished sooner in 23 of 24 comparisons. Explicit ordered took 16.447 ms in both builds. Counted took 16.016 ms and PyTorch 23.105 ms. Each graph matched its own eager logits, loss and gradients on first replay. Timing excludes capture, copies and SGD.

Across four layer inputs, ordered matches per-stream gates bitwise for currents, spikes, input and weight gradients. On the first training batch, new and prior auto and ordered match bitwise for logits, loss, 62 parameter gradients and 60 BN buffers. Counted keeps the predictions with a gradient relative L2 error of 2.48 × 10⁻⁷. The standard PyTorch path first differs by one spike in `layer1.0.first.cell` at step four, just 5.96 × 10⁻⁸ from threshold. One prediction changes and the relative gradient error reaches 0.286. This starts upstream of the optimized layer. These short runs do not measure convergence.

[Per-seed measurements](docs/research/adaptive-stripes.csv) · [Training steps and gradients](docs/research/sew-updates.csv)

<details>
<summary>Reproduce P9.27</summary>

Use a trusted full CIFAR-10 SEW-ResNet18 ADD IF checkpoint with four steps. Expose one idle GPU, match the physical NVML index and put a compatible build of `e2d7ef6` in `../prior/`. The extra dense controls need Triton. Single-kernel inference needs Linux and nvcc. Nsight Compute requires counter access. Keep weights and activation caches local.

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
<summary>P9.26 · Skipping empty windows in real SEW inputs</summary>

<a id="windows-926"></a>

### Three-stream convolution on real SEW-ResNet18 spikes

![Packed and dense forward latency and board energy](docs/research/sew-windows.svg)

On CIFAR-10, skipping empty stripes reduced ordered latency by **21.0%** (180.22 → 142.34 µs) and median board energy by **20.6%** (174.19 → 138.31 mJ). Counted took 141.66 µs. Starting with the same three packed streams, a one-pass decode and sum followed by cuDNN took 157.95 µs. cuDNN with a pre-summed FP32 input took 147.97 µs.

The bars show medians of the three seed medians on the first validation batch. Ordered used less board energy in 12 of 12 matched windows against its predecessor. The layer maps 64 × 32 × 32 to 128 × 16 × 16 with a 3×3 kernel, stride 2 and padding 1. Each call processes 32 images over four steps. CUDA events time graphs of eight calls. NVML measures gross board energy including pauses in separate windows. Extraction, graph setup, BN and IF are excluded. Results apply to this layer, precision and pacing. They do not predict whole-network or sustained-load performance. The last column of the [per-seed results and energy ranges](docs/research/sew-windows.csv) counts paired windows where ordered used less board energy.

<a id="sew-counters"></a>

#### Why keep a 4×16 tile?

![Spatial sparsity, tiling and hardware instruction counts](docs/research/sew-dispatch.svg)

Each stream uses one bit per spike. XOR and majority form the two count bits. If both bits match everywhere in a stripe, each count is zero or three. When the majority bit is also absent, the warp skips that input channel's accumulation. The test includes the shared halo rows. Each warp chooses its path locally without a layer-wide rate estimate, an index pass or a dense count map. Repeated contributions still add one at a time.

On the first 2026 batch, 79.02% of sites were empty across all three streams. Only 11.72% of per-channel 4×16 output windows were empty across their entire receptive field. In two experimental kernels with the same channel mask, 2×16 raised that share to 14.94% and reduced outputs per thread from two to one. Issue activity dropped and latency rose 17.8%. The shipped kernel keeps 4×16 and only checks the majority vote for matching bit planes.

Nsight Compute 2022.3 profiled warm main kernels. Both ordered builds used 80 registers per thread and reached about 99.86% L2 hits. The new kernel executed **19.39% fewer warp instructions** with the same active FP32 additions. Short scoreboard stalls rose from 5.11% to 10.26%, suggesting a closer look at shared-memory dependencies. The cuDNN main kernel still executed fewer warp instructions than ordered. Pre-summing also removes two dense adds that each exceeded 92% of peak DRAM throughput. These counters describe this input and cache state.

A separate 21-round shuffled comparison of the selected build candidate against its predecessor reduced latency from 169.47–189.67 to 142.08–148.86 µs across four real inputs. Independent synthetic streams at 80% firing changed only from 244.35 to 243.97 µs. Dense firing remains a bottleneck.

**Numerics.** We replayed four input sets, the first validation batch for each of three FP16-trained checkpoints (seeds 2026–2028) and the next batch for 2026. These share a split and contain 64 distinct images. In FP32, ordered matched the prior kernel's currents bit for bit. Against the independent per-stream gates, the currents, spikes and all three input gradients and weight gradients matched bit for bit, including after BN and IF. A fixed random output gradient probes each block. No optimizer step is timed.

Counted and cuDNN differed from ordered by at most 2.39 × 10⁻⁶ in current. Neither changed a spike with frozen BN. With batch statistics each flipped two of 16,777,216 outputs at the fourth step. The largest relative L2 error for the resulting weight gradient was 5.06 × 10⁻⁷ for counted and 8.20 × 10⁻⁷ for cuDNN. Keep `add_backend="ordered"` for reproducible gate order. Counted multiplies the local count by a weight, which can round differently.

<a id="sew-fusion"></a>

#### Passing the convolution result to the neuron

![Time, board energy and extra allocation for BN and IF](docs/research/sew-epilogue.svg)

On the first 2026 batch, feeding ordered convolution to the existing fused BN + IF kernel cut active time from **149.89 to 134.25 µs**. The 64-channel experiment reduced extra allocation to **8.75 MiB** but took 156.97 µs. It still writes a tile of FP32 currents and copies packed output slices. All three paths emitted identical bytes. This inference benchmark excludes state carry across batches. The tiled prototype stays in the benchmark. Energy medians use six windows at 15% target duty and the ranges overlap.

<details>
<summary>Reproduce the benchmarks and counters</summary>

Use a trusted full CIFAR-10 SEW-ResNet18 ADD checkpoint with IF and four steps. Expose one idle GPU and match the device index to its physical NVML index. Put a compatible build of `34f77c6` in `../prior/`. The two extra dense controls require Triton. Nsight Compute needs counter access. The gradient checker accepts multiple caches. Keep caches local because they contain weights and data derived from the dataset.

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
<summary>P9.25 · Can three streams share two count bits?</summary>

### Can three independent spike streams share two count bits?

![Two- and three-stream latency and board energy](docs/research/three-stream-counts.svg)

At 80% firing the three-stream forward took **526.81 µs** on RTX 3090, down from 535.99 µs. Board energy went from 282.77 to **276.34 mJ/call**. Eight longer windows gave 535.91 → 526.43 µs and 290.72 → 279.96 mJ. Energy fell in 10 of 14 pairs. The ranges overlap. Summing dense inputs then calling cuDNN used less energy at both medians (261.78 and 278.87 mJ). Pre-summed cuDNN skips the merge and takes about 299 µs.

For the ordered 32×32 stride-two kernel, each stream stays packed at one bit per site. The low count bit is XOR, the high bit is a majority vote. One high-bit predicate gates two successive FP32 additions. This preserves rounding order without a global count tensor. Shared memory per block fell from 15,552 to 13,440 bytes in the SM89 build. The kernel uses CUTLASS aligned fragments. Existing cuBLAS paths handle applicable floating-point input gradients.

A separate 15-round CUDA event sweep at 80% independent firing reduced latency by 0.69%, 1.90% and 1.81% for 64, 128 and 256 frames. At 64 frames it rose 4.68% for 1% firing and 0.95% for identical 80% streams. Use a trusted ABI-compatible extension from `122aa8f` as the baseline here and below.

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
<summary>P9.24 · When does three-stream reuse pay off?</summary>

### When does three-stream reuse pay off?

![Ordered forward on independent 80% firing streams versus cuDNN](docs/research/ordered-three-streams.svg)

On an RTX 3090 with independent 80% firing, three-stream forward went from **546.38 to 535.50 µs** (2.0% less time). Median energy went **up** from 275.62 to 286.86 mJ/call. The ranges overlap. The kernel beat explicit FP32 summation followed by cuDNN by 1.3% on time, while a pre-summed cuDNN input still took only 299.66 µs. Two-stream time stayed near 703 µs.

Each half warp selects a bit-plane address once for nine rows. The dense loop loads four channels at a time, keeping every gated FP32 addition in order. There is no extra global count map. In a separate 15-round event test at 128 frames the three-stream path took 0.51% longer at 1% firing and 0.32% longer at 15%. At 80% it saved 1.55%.

<details>
<summary>Reproduce the two kernel comparisons</summary>

Use a trusted ABI-compatible extension built at `4ae0c7c`. Both tests use prepared operands, 3×3 filters and CUDA Graph replay. Forward uses FP32 with TF32 disabled. Two streams use 64 output channels and stride 1. Three use 128 and stride 2. The NVML board counter includes pacing at 36% duty, with no idle subtraction. The gradient test times single-stream kernels independently with CUDA events.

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
<summary>P9.23 Two- and three-way filter gradients</summary>

### How much faster are independent high-rate streams?

![Weight-gradient time and energy for independent and identical streams](docs/research/bitplane-gradients.svg)

At 80% firing, the **dual-stream weight gradient** took 1,204 µs, down 3.1% from 1,242 µs at `8fad1bb`. The **three-stream gradient** fell 6.6%, from 650 to 607 µs. Median board energy dropped from 674 to 632 and 374 to 342 mJ per call. The measured energy ranges overlap in both comparisons. Pre-summed cuDNN still took less time and energy on these independent inputs.

For aligned 32×32 inputs, XOR and majority store the counts 0–3 in two register bit planes. One sliding window serves four output pixels and every tap. Stride 1 needs six bits and stride 2 needs nine. An empty plane skips work. Each active plane gates the original floating-point gradient or its double. CUTLASS fragments hold gradients, and cuBLAS remains on the linear input-gradient path. No dense spike map is required. All four specialized tiles used 72 registers per thread and zero stack or local bytes on SM86 and SM89.

| GPU · streams · stride | Packed forward | cuDNN pre-summed | Add then cuDNN | Packed dW | cuDNN dW |
|:--|--:|--:|--:|--:|--:|
| 3090 · 2 · 1 | 703 / 362 | 327 / 191 | 447 / 249 | 1204 / 632 | 931 / 510 |
| 3090 · 3 · 2 | 546 / 277 | 300 / 182 | 543 / 264 | 607 / 342 | 472 / 271 |
| 4090 · 2 · 1 | 313 / 209 | 168 / 110 | 272 / 151 | 542 / 343 | 465 / 284 |
| 4090 · 3 · 2 | 250 / 160 | 141 / 99 | 293 / 155 | 303 / 200 | 234 / 136 |

Cells show **active µs / gross mJ per call** for independent inputs. The existing ordered three-stream forward on RTX 4090 beats explicit FP32 addition followed by cuDNN on time, with overlapping energy ranges. Neither packed forward beats an already summed cuDNN input. With identical streams on RTX 3090, two-way dW beat cuDNN, but its energy rose from 428 to 450 mJ against the prior packed kernel.

<details>
<summary>Measure forward and backward separately</summary>

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --dw --streams 2 3 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 \
  --baseline ../prior/snngrow_backend*.so --output dw.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 2 3 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 \
  --include-merge --output forward.json
```

FP32, TF32 off, 128 frames, 3×3 filters, stride 1 with 64 outputs or stride 2 with 128. Inputs and dY were ready. GPU board energy uses NVML without idle subtraction during paced graph replay. Use 36% duty on RTX 3090 and 28% on RTX 4090. Compare within a board. Only the 3090 run loaded a trusted, ABI-matched extension built from `8fad1bb`. Add `--coincident` for identical inputs or `--dw-stride 1` / `--dw-stride 2` to hold geometry fixed. The three-stream stride-one check improved time from 1,351 to 1,237 µs but energy stayed near 700 mJ.

</details>

</details>

<details>
<summary>P9.22 Two-stream filter gradients</summary>

### When does high overlap help the weight gradient?

![Timing, energy and power for two-stream convolution weight gradients](docs/research/dual-window-dw.svg)

At 80% firing the answer depends on how often the streams agree. With identical inputs, the new kernel took **813 µs and 418 mJ** per call, 12.7% less time and 15.2% less energy than pre-summed cuDNN. Independent inputs took **1,242 µs and 602 mJ**, improvements of 6.4% and 7.9% over the previous packed kernel. They still cost 33% more time and 24% more energy than cuDNN. These measurements cover the weight gradient alone.

In the aligned dual-stream 32×32, 3×3 stride-one kernel, XOR selects one copy of the output gradient and AND selects two. The kernel keeps six-bit row windows in registers, skips empty planes and preserves the original summation order. Spikes remain bit-packed. CUTLASS fragments hold real gradients. Linear input gradients continue to use cuBLAS.

<details>
<summary>Compiler regression and measurement protocol</summary>

Placing this code inside the general template caused CUDA 11.7 to allocate 144 bytes of stack per thread on other tiles. A 16×16 gradient went from 1.47 to 28.85 ms. A separate kernel restored 1.47 ms. All ten multi-stream layers in a fixed SEW-ResNet18 step matched the previous weight gradients exactly. All 18 compiled training tiles reported zero stack and local bytes on the tested SM86 and SM89 builds.

Build the old extension separately from `520c319` with the same toolchain and ABI. Use a trusted local binary only. Repeat with `--coincident` for identical streams and a fresh output filename.

```bash
python -m tools.check_dw_resources ./snngrow_backend*.so --require-zero-stack
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --dw --streams 2 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 \
  --baseline ../prior/snngrow_backend*.so --output independent.json
```

Four rounds on one RTX 3090 with FP32 and TF32 off. The compact input, the pre-summed dense reference and the output gradient were ready before timing. NVML records gross board energy during paced CUDA Graph replay. Each column shows an independent median. For identical streams the ranges of 413–487 mJ and 483–573 mJ overlap slightly.

</details>

</details>

<details>
<summary>P9.21 reusable count index</summary>

### When is it worth indexing spike counts?

![Latency, energy and power for indexed and original bitstreams](docs/research/indexed-gates.svg)

Try the index when **several filters consume the same detached sum**. A block of 32 channels stores overlap and equality flags for each four-row strip including its halo. Two contiguous bit planes encode counts of at least one and exactly two. The weight gradient reads those planes directly. Forward reuses the flags with CUTLASS weight fragments and keeps every ordered FP32 addition.

At 128 frames, the index adds 16,384 bytes to the two original planes, bringing storage to 2,113,536 bytes (+0.78%). The base-3 transport message below uses 1,677,722 bytes. With independent 80% inputs, reusing the index takes **708 µs**, down from 725 µs for direct base-3 reads. Identical inputs take **676 µs** versus 690 µs. The original streams took 703 and 677 µs. Their energy ranges overlap with the indexed runs. We retain the original route for ordinary training. On independent inputs, pre-summed cuDNN took 328 µs and 210 mJ against 708 µs and 368 mJ for the index. This dense reference excludes the cost of constructing its input.

<details>
<summary>Prepare once and reuse with several filters</summary>

A received `PackedAddPair` also supports `msg.prepare()`. Keep the index on the same CUDA device and rebuild it when the input changes. Inputs with surrogate gradients must stay on the original path. Use shared 3×3 filters on 32×32 input, stride 1, padding 1, unit dilation, no groups or bias. Input and output channel counts must be multiples of 32 and 8 respectively. Master parameters stay FP32 with optional FP16/BF16 autocast.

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

Use a new filename and add `--coincident` for identical inputs. Four paired CUDA Graph rounds at 36% duty on one RTX 3090. Only the build + conv row includes preparation from two bitstreams. Transport and the wire-to-index conversion are outside these windows. Board energy includes pacing.

</details>

</details>

<details>
<summary>P9.20 base-3 reads and P9.19 transport measurements</summary>

### Can a convolution read compressed counts directly?

![Forward latency, board energy and power for independent and identical inputs](docs/research/compressed-conv.svg)

**Keep two packed streams on the same GPU.** If a detached sum has already arrived in base 3, `msg.conv2d(conv)` can now consume it directly. At 128 frames the forward allocation above prepared operands fell from **34 to 32 MiB**. The original streams still ran faster. We keep direct reads opt-in.

At 80% firing, independent inputs took **725 µs** with direct reads, **720 µs** with explicit decoding and **327 µs** with pre-summed FP32 cuDNN. For identical inputs those times were **690, 694 and 328 µs**. Direct reads used 373 and 331 mJ per call versus 363 and 333 mJ with decoding. The energy ranges overlap. Encoding on the same device brings the direct times to 740 and 706 µs.

A block reads seven or eight bytes per row, decodes locally and shares the two threshold masks across eight filters. Matching gates reuse their predicate. A count of two still adds the same weight twice in FP32 to preserve rounding. The extra decoding work remains even when the masks coincide. In separate CUDA Event tests, sharing 24 of 32 rows took 697 µs and sharing 12 of every 16 channels took 713 µs. Three independent seeds put direct reads 0.6–0.8% behind splitting first. All three packed routes matched bit for bit.

<details>
<summary>Direct convolution API and reproduction</summary>

Use contiguous logical `[..., C, 32, 32]` with C divisible by 32 and output channels divisible by 8. The shared 3×3 filter has padding 1, stride 1, dilation 1, one group and no bias. Use FP32 parameters with optional FP16 or BF16 autocast. This path supports eager execution and CUDA Graph replay. The weight gradient decodes the two bit planes on demand. The detached message carries no input gradients. For other shapes use `msg.as_terms()` with `packed_terms_conv2d`.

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

Add `--coincident` with a fresh output path for identical streams. CUDA Graph windows include pacing at 36% duty. Each median uses six rounds per input pattern on one RTX 3090 with TF32 off. The separate overlap sweep used 23 shuffled CUDA Event rounds of three calls each. No host transfer is timed here.

</details>

### When should two spike streams travel together?

![Pinned memory transfer including the cost of encoding and decoding](docs/research/pair-transport.svg)

Use `PackedAddPair` only at a detached boundary where **the sum is the message**. Each byte holds five base-3 digits with the earliest position least significant. Each digit records zero, one or two firings. Send the shape separately. Missing digits must be zero. The decoder writes two one-bit planes (at least one fired, both fired) directly, without an unpacked spike tensor. Pass them to `packed_terms_conv2d` with a shared bias-free filter. Keep both original streams for source-specific logic, distinct weights or gradients through the boundary.

At 128 frames the payload shrank from **2,097,152 to 1,677,722 bytes**. A pinned host round trip on one GPU took 143.5 µs for prepared codes and **183.5 µs** including the codec. Two separate streams took 188.0 µs. An already contiguous pair took 177.3 µs. On-device decode plus convolution took 725.0 µs versus 709.0 µs for the original pair. Keep the existing layout between GPU layers. The wire format may help when bytes are expensive or codes are reused. Network transport was not measured.

The benchmark uses 25 interleaved CUDA Event rounds of five calls, preallocated copy buffers and locally generated trusted bytes. The public constructor copies and validates external payloads and can synchronize CUDA. The example uses unpacking only to check the result.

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
<summary>P9.18 convolution and small-map gradients</summary>

### How close is packed convolution to cuDNN?

![Latency for one, two and three independent spike streams at four firing rates](docs/research/cifar-firing.svg)

At **80% firing**, median paired latency reductions against `14ad843` were **6.4%, 2.6% and 7.8%** for one, two and three streams. The corresponding median latency ratios to cuDNN fell from 1.21× to **1.13×**, 2.24× to **2.18×** and 1.95× to **1.80×**. The dense control starts from ready-to-use, pre-summed values. Packed convolution consumes the actual one-bit streams. Two-stream convolution remains the biggest gap.

The single-stream tile uses one warp ballot for active channels and reuses tap selectors. Ordered ADD can decide once per warp when every overlap plane has work. Register fragments use predicated FP32 additions and preserve each contribution from coincident spikes. All 33 paired cases matched the previous packed output exactly. Another 72 cross-precision checks matched bitwise.

![Active time, mean board power and energy per convolution](docs/research/firing-energy.svg)

Single-stream energy approached the prepared cuDNN result. For three streams, active time fell from 593 to 546 µs while mean board power rose from 176 to 195 W. The new two-stream measurements ranged from 343 to 437 mJ, overlapping the previous 361–459 mJ. These four rounds do not establish an energy improvement for either multi-stream case.

<details>
<summary>Firing-rate trade-offs, energy and reproducibility</summary>

The three-stream case at 20% firing regressed by 5.5%, and the single-stream case at 0.1% regressed by 5.0%. One of the three high-rate seeds was also slower for single-stream convolution. The chart uses separate column medians. The percentages and ratios above use medians of paired changes. Each seed uses 19 interleaved rounds of three CUDA Event calls. Use seeds 918, 1918 and 2918 at 80% and 918 at the other rates. Seed 918 at 80% starts with a 64-frame case before 128 to match the RNG stream. The 3×3 filters use 64 input channels, 64 outputs at stride 1 or 128 at stride 2, T×N=128, FP32 with TF32 off on RTX 3090.

At 80% firing, gross board energy in mJ per call (prior → current / prepared cuDNN) was **232.4 → 192.0 / 191.9** for one stream, **380.9 → 381.9 / 192.0** for two and **296.2 → 302.7 / 161.4** for three. The faster multi-stream kernels did not reduce energy in this run. This separate experiment uses seed 914, four paired rounds of paced CUDA Graph replay, a 36% target duty cycle and NVML without subtracting idle power.

For paired timing, add `--baseline` pointing to a trusted ABI-compatible extension from `14ad843` and `--baseline-ordered`. For energy, add only `--baseline`.

```bash
python -m tools.benchmark_cifar_tiles --ordered --wide-only --include-single \
  --batches 64 128 --seed 918 --rate .8 --repeats 19 --inner 3 --output high-rate.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --streams 1 2 3 --batches 128 --rate .8 --pairs 4 --seconds .6 --duty .36 --output board.json
```

</details>

### How much faster is the weight gradient?

![Single-stream weight gradients for the last CIFAR stages](docs/research/small-map-backward.svg)

For 8×8 inputs at stride 1, each lane reuses output gradients across four input channels in a CUTLASS register tile. It reads three packed rows and tests the bits for each kernel position. At stride 2 and on 4×4 maps the unroll factor depends on the batch size. The 16×16 and 32×32 variants kept their earlier implementation after trials failed to improve timing. Real-valued input gradients still use cuBLAS where applicable, including selected 1×1 convolutions.

Across 1%, 6% and 80% firing with 16, 64, 128 and 256 frames, median reductions versus `14ad843` were **33.5%** at 8×8 stride 1, **6.7%** at 8×8 stride 2 and **2.3%** at 4×4 stride 1. All 36 single-stream weight gradients matched the previous FP32 bits. The largest absolute difference from cuDNN was 4.03×10⁻⁵. At 256 frames and 80% firing, the 8×8 stride 1 case still took 944 µs versus 509 µs for cuDNN. Run `python -m pytest -q tests/test_cifar_dw.py` for correctness.

</details>

<details>
<summary>P9.17 partial overlap and SEW-ADD backward</summary>

### Where can partially overlapping streams share work?

![Paired forward timings for partial, independent and identical spike streams](docs/research/partial-overlap.svg)

Each warp covers four output rows in 32×32 ordered ADD. Per channel it compares the union and intersection of packed streams over those rows and their halo. Equality lets the warp test each gate once while retaining each weight addition in its original order. Other channels keep their overlap masks. Inputs, skips and shared-memory tiles stay bit-packed.

**Sharing 12 of 16 channels or 24 of 32 rows** reduced latency by 3.5–4.3% for pairs and 9.3–9.5% for triples versus the prior packed version. Independent pairs were 1.2% slower. Both identical cases changed by less than 0.4%. On partially shared inputs cuDNN was still 1.8–2.2× faster, starting from an already summed floating tensor.

<details>
<summary>Reproduce the partial-overlap measurements</summary>

RTX 3090, FP32, TF32 off. The figure uses T×N=128 and medians of 19 shuffled CUDA Event rounds with three calls each. Including T×N=64, all 16 comparisons had zero maximum absolute change. Another 72 FP32, FP16 and BF16 checks matched the previous ordered path bit for bit. For a paired run, add `--baseline` with a trusted, ABI-compatible extension built from `90c2c11` and `--baseline-ordered`. Replace the channel option with `--shared-rows 24` for shared rows.

```bash
python -m tools.benchmark_cifar_tiles --ordered --wide-only --seed 917 --shared-channels 12 \
  --batches 64 128 --rate .8 --inner 3 --repeats 19 --output partial.json
```

</details>

### SEW-ADD backward on packed spikes

![Weight-gradient time for two and three spike streams](docs/research/sew-weight-gradient.svg)

The CUDA kernel selects a two- or three-stream specialization at launch. It reads packed bytes directly, builds low and carry masks in registers and reuses a CUTLASS fragment of output gradients across neighboring input channels. The low plane gates individual additions. An empty carry window can skip the whole second pass. The same 128 lanes reduce the FP32 sums in the original order.

With T×N=256 and 6% firing, the six 3×3 cases cut latency by **1.5–16.9%** against `90c2c11`. The 32×32 projection took **2.5% longer**. cuDNN with a prepared, summed input still led in all nine cases shown. These timings isolate the weight gradient. The complete backward pass also uses real-valued derivatives, including cuBLAS for Linear and selected 1×1 input gradients.

<details>
<summary>Check the reduction order and benchmark all nine shapes</summary>

At T×N=128 and 256, with 1%, 6% and 80% firing, all 54 weight gradients matched the prior version bitwise. Maximum absolute difference from cuDNN was 1.44×10⁻⁴. Of 36 spatial 3×3 cases, 35 measured faster, with a median latency reduction of 10.1% across the 36. Eleven of 18 projections were faster. The largest regression was 4.2%. We used 19 interleaved CUDA Event rounds of three calls with prepared operands. To check against a prior build, add `--baseline` with a trusted ABI-compatible extension from `90c2c11`. This mode compares the FP32 bits, including signed zero. Repeat with `--rate .01` and `--rate .8` and new output filenames.

```bash
python -m pytest -q tests/test_sew_backward.py
python -m tools.benchmark_cifar_tiles --operation dw --training-tiles --seed 917 \
  --batches 128 256 --rate .06 --inner 3 --repeats 19 --output gradients.json
```

</details>

</details>

<details>
<summary>P9.16 measurements with identical tiles</summary>

### What can two or three identical streams share?

![Paired convolution latency for independent and identical packed streams](docs/research/coincident-latency.svg)

An identical tile can share a single gate test. P9.16 folds an XOR check into the CUDA block barrier and preserves each separate FP32 weight addition. One differing bit selects the usual overlap masks. Convolution reads packed bytes throughout. CUTLASS fragments hold register tiles. cuBLAS handles real-valued input gradients in Linear and selected 1×1 convolution paths.

At 80% firing with identical masks, latency fell **8.4%–9.9%** in four cases at N=64 and 128. Independent random streams had many coincident spikes but few identical tiles. The extra check cost 0.7%–1.6% there. Both patterns still trailed cuDNN with pre-summed inputs. The new kernel matched the old one bitwise in 48 cross-precision checks. For paired measurements, add `--baseline-ordered` and point `--baseline` to a trusted ABI-compatible extension built from `55ecb40`. Omit `--coincident` below for independent streams.

```bash
python -m pytest -q tests/test_ordered_add.py -k ordered_coincident_chunks
python -m tools.benchmark_cifar_tiles --ordered --wide-only --seed 916 --coincident \
  --batches 64 128 --rate .8 --inner 3 --repeats 19 --output coincident.json
```

</details>

<details>
<summary>P9.15 large-batch convolution and overlap measurements</summary>

### Large-batch three-stream convolution

![Three-stream ADD latency at four firing rates and two batch sizes](docs/research/ordered-latency.svg)

P9.15 reads three packed streams directly. One warp ballot (`__ballot_sync`) builds overlap masks for 16 input channels. Empty second and third bit planes can be skipped. CUTLASS tiles retain each FP32 weight addition in the original order. Outputs matched the prior kernels bit for bit across 48 shape and precision checks. Two-stream candidates gave inconsistent gains, so that path retains the earlier implementation.

At N=128 and 6% firing, latency fell 25.3%, from 228.0 to **170.4 µs**. At 80% it fell just 1.8%, from 256.9 to **252.2 µs**, compared with 130.4 µs for cuDNN. At N=64 the reductions were 25.5% and 2.7% respectively. Inputs were prepared in advance, including a pre-summed tensor for cuDNN. Small changes can vary with clocks and scheduling.

### Why does high firing cost more energy?

![Energy at matched firing rates with different overlap and merge costs](docs/research/overlap-energy.svg)

**At 80% firing, at least two of three streams fired together at 89.6% of positions.** Few repeated additions can be skipped. Mean board power was 189 W versus 198 W for pre-summed cuDNN, but active time including synchronization was 253 versus 129 µs. At similar duty this cost **146.9 versus 78.6 mJ** per forward. Including the sum of three floating inputs raised the dense path to **139.8 mJ**. For two streams the packed and merge-inclusive dense paths used 187.0 and 148.4 mJ.

**Equal firing rates can reverse the ranking.** With three independent streams at 1%, packed and pre-summed cuDNN used 50.9 and 74.7 mJ. Reusing the same mask across streams gave 89.6 and 81.1 mJ. Both overlap and input preparation matter for dispatch.

<details>
<summary>Measurement protocol, paired kernel comparison and reproduction</summary>

Each bar divides gross NVML energy by total calls across four interleaved windows. This includes synchronization, cooling and idle board power. Each window ran for at least 1.2 seconds at about one-third duty with eight forwards per CUDA Graph replay. Peak sampled temperature was 72°C. Energy per call is mean board power times active time per call divided by duty. The 80% row compares three input treatments in one run. In a separate paired run against the previous kernel, three-stream energy fell from 167.3 to 159.5 mJ at 80% and from 101.1 to 82.6 mJ at 6%. Compare within each run.

Use the same idle device for the commands below. Test `--rate .01` with and without `--coincident` to vary overlap. To compare releases pass `--baseline` with a trusted ABI-compatible extension built from `2cf6d64`. Choose a new output path each time.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --batches 128 --pairs 4 --rate .8 --include-merge --output merge.json
CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --device-index 0 \
  --batches 128 --pairs 4 --rate .06 --output sparse.json
```

</details>

</details>

<details>
<summary>Performance and energy plots from P9.14 and earlier</summary>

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

</details>

### Training speed and memory

![Graph memory and time per update with cached convolution currents](docs/research/graph-memory.svg)

For blocks that saved activations, compact capture now keeps pre-BN currents and regenerates voltage trajectories during backward. Temporary buffers can be reused across layers. Over 20 paired batches the graph pool shrank from 678 to **424 MiB** on CIFAR-10 FP32 and from 910 to **460 MiB** on CIFAR-100 BF16. Steps took 0.10 and 0.49 ms longer. Full convolution recomputation retained its 280 and 234 MiB pools. Graph pool sizes exclude other process allocations.

Use `--bn-mode torch --memory-efficient false --graph-policy sgd --compact-pool` to cache currents or `--memory-efficient true` to replay convolutions. The `dynamic` policy starts with measured costs. After two slow windows it can reprofile once at the next epoch if enough updates remain.

Before final validation the trainer releases the graph and borrowed gradient buffers after their last replay. In a two-epoch synthetic SEW-ResNet18 run (BF16, T=4, N=16, captured SGD), reserved memory after synchronization and emptying unused cache fell from 466 MiB before the first validation to 148 MiB before the last. The difference equals the 318 MiB graph pool. These are pre-validation readings. Peak training memory is a separate metric.

### How much memory can a training graph actually reuse?

![CUDA Graph private pool reservations on SEW-ResNet18](docs/research/graph-reservation.svg)

The compact allocator searches for a better initial block size using the measured split between small and large allocations. For SEW-ResNet18, T=2, batch 64 and FP32 recomputation, private-pool reservations fell from **278 to 266 MiB**. The other five configurations were unchanged. The old estimate exceeded the pool by 2 MiB in every case. Check `graph.reuse_stats["pool_snapshot"]` to see whether the allocator exposed graph ownership. An estimate is used when ownership data is absent.

In that 64-image case the cold search recorded eight graphs instead of five and took 532 versus 510 ms in one run. Reusing the plan took one capture. Two graph updates with an eager half batch between them matched deterministic eager exactly for logits, loss, gradients, BN, parameters and optimizer state. These tests used synthetic spikes, torch BN and momentum SGD.

```bash
python -m tools.probe_training_pool --batch-size 32 64
python -m tools.probe_training_pool --batch-size 32 64 --bf16
python -m tools.probe_training_pool --batch-size 32 64 --save-current
```

<a id="readout"></a>

### Can selective FP32 replay prevent threshold flips?

![Stem disagreements, prediction changes and accuracy](docs/research/amp-voltage-band.svg)

Each precision selects a neuron if any pre-reset voltage falls within ±0.001 of threshold. The probe recomputes its entire time series from packed RGB inputs and FP32 weights in tap order, then reruns BN and reset. It supports the 3×3 CIFAR stem in evaluation with torch BN and checks the selected currents against a full FP32 stem on the first batch.

Recomputing **0.298% / 0.238%** of trajectories cut stem differences by **64.90% / 74.32%** on CIFAR-10 / CIFAR-100. Final-layer differences fell only 3.50% / 2.73%. On CIFAR-100 the probe resolved 3,613 prediction disagreements and introduced 3,466. Nine of 12 checkpoints showed fewer disagreements, but ten lost mean accuracy. This remains a diagnostic option. The selection fraction excludes the cost of probing, indexing and full BN and neuron replay.

Each checkpoint compares FP16 and BF16 inference with identical weights and encoded inputs. Repeat for both datasets, seeds 2026–2028 and both training formats. Each dataset reuses 5,000 validation images across six checkpoints. The native and full FP32 stem controls reproduced the previous measurements.

```bash
python -m tools.trace_amp_divergence runs --data ./data --dataset cifar100 \
  --seed 2026 --weights fp16 --stem-margin .001
```

<details>
<summary>P10.23 · Where does changing AMP precision first change a spike?</summary>

### Where does changing AMP precision first change a spike?

![First spike differences and a controlled FP32 stem comparison](docs/research/amp-first-flip.svg)

We compared FP16 and BF16 inference on the same packed input and the same weights. The first differing spike was in the **stem** in every comparison, almost always at timestep zero. On CIFAR-10, 75.72% of first differences had both pre-reset voltages within 0.001 of threshold. The proportion on CIFAR-100 was 51.12%. First means layer execution order, then timestep, then channel and pixel order.

Running just the stem in FP32 moved the first difference to the first residual block. On CIFAR-100 this resolved 3,770 prediction disagreements and introduced 3,308 others. Disagreement fell from **25.23% to 23.69%**, while average validation accuracy fell slightly. On CIFAR-10 one checkpoint even went from 410 to 436 disagreements. We keep this intervention in the diagnostic tool.

Each dataset reuses 5,000 validation images for six checkpoints trained at `8fad1bb` and evaluated at `4ae0c7c` (three seeds, two training formats). All 12 native validation scores reproduced. These comparisons share images and use the validation split. The earlier 10,000-image test scores above measure separately trained models.

```bash
python -m tools.trace_amp_divergence runs --data ./data --dataset cifar10 --seed 2026 --weights fp16
```

Repeat with both datasets, seeds 2026–2028 and both training formats. The probe saves voltage and unpacks XOR masks only for inspection. Its timing and memory do not describe normal training or inference.

</details>

### FP16 and BF16 training from scratch

![First epoch of paired training on two datasets](docs/research/amp-first-epoch.svg)

All 12 full-width runs finished. Each dataset pairs FP16 and BF16 with training seeds 2026, 2027 and 2028, a common validation seed of 2026, 100 cosine-scheduled epochs and fresh momentum SGD. Each epoch has 704 batches including the last eight images. The chart is an **epoch-one snapshot for seed 2026**. All four runs made 704 updates with no skipped batches. [Full curves and test results](#results) are available above.

On CIFAR-10, replaying the first epoch with the preceding native kernels and the same scale settings produced identical model, optimizer, scheduler, scaler and RNG states in each precision. This checks the implementation change within each precision. FP16 and BF16 follow different trajectories.

<details>
<summary>Reproduce one run and audit the complete matrix</summary>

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

Run the first command in a fresh directory for each seed, precision and dataset under `runs/SEED/AMP/DATASET`. For BF16 use `--amp bf16` and omit `--amp-scale`. For CIFAR-100 use `--dataset cifar100 --model spiking_resnet18 --neuron plif --add-backend auto`. Use `--resume .../last.pt` to continue. Evaluate the validation-selected best checkpoint once on 10,000 test images after training. The split is identical across seeds.

With `amp_scale=128` in Trainer, FP16 keeps overflow checks and reduces the scale if needed, with periodic growth suppressed for this schedule. Omitting it keeps the usual dynamic scaling. The audit reports only epochs common to all requested seeds in its paired curves. For partial runs omit the two `--require-*` flags. Check `skipped_steps` separately when comparing update counts.

</details>

<details>
<summary>P10.20 AMP gradients and short fine-tuning runs</summary>

### How long do aligned mixed-precision gradients stay close?

![Gradient error on the first and twelfth updates and with shared parameters restored](docs/research/amp-trajectories.svg)

**On these samples the first five updates stayed within 10⁻⁵ relative L2 error across 36 comparisons.** Three pairs exceeded 0.001 on update six. By update twelve, 17 pairs exceeded 0.001. The median was 6.25×10⁻⁶ but the maximum reached 1.44. Restoring the packed parameters and BN buffers just before the last update brought every comparison back below **1.27×10⁻⁶**, with identical logits. Replaying one step cannot reverse the optimizer history of independent runs.

Each seed used 192 training images and a fixed 128-image validation subset. Across 48 runs all training losses fell. Only 22 validation losses fell. These are mean validation top-1 scores over three seeds.

| Model input | Initial | Packed | PyTorch | SJ torch | SJ CuPy |
|:--|--:|--:|--:|--:|--:|
| CIFAR-10 FP16 | 75.78% | 78.91% | 78.91% | 78.91% | 78.65% |
| CIFAR-10 BF16 | 76.56% | 80.47% | 80.73% | 80.73% | 80.47% |
| CIFAR-100 FP16 | 55.47% | 53.91% | 53.91% | 53.91% | 53.65% |
| CIFAR-100 BF16 | 56.25% | 53.91% | 53.13% | 53.13% | 53.13% |

<details>
<summary>Reproduce the independent updates and shared-state replay</summary>

Start from the same CIFAR-10 SEW-ResNet18 IF checkpoint at epoch 95 or CIFAR-100 Spiking ResNet18 PLIF at epoch 99. T=4. Each backend starts fresh momentum SGD with momentum 0.9. Seeds change data order, augmentation and rate encoding. Training inputs and labels are matched across backends and precisions. Loss scales are 128 for FP16 and 1 for BF16.

The dense controls use the padded FP32 accumulation and local PLIF settings described below. Each trained state is evaluated with its own BN buffers in a common packed model. These controls test numerical behavior separately from the FP32 timing experiments.

```bash
python -m tools.probe_amp_convergence --resume runs/c10/best.pt --data ./data \
  --amp fp16 --seeds 4101 4102 4103 --batch-size 16 --updates 12 \
  --lr .001 --val-offset 4800 --val-batches 8 --output drift-c10-fp16.json
```

Repeat with `--amp bf16`, the other checkpoint and distinct output filenames. Default settings also compare the last gradient on shared weights and buffers without a further update.

</details>

### Does a lower learning rate help after 128 updates?

![Training and validation losses for the packed models](docs/research/amp-finetune.svg)

All 24 runs reduced training loss. With a fresh SGD optimizer and a learning rate of 0.001, **all 12 validation losses rose**. At 0.0001, six fell. Eight runs maintained or improved validation top-1. The largest mean improvement was 1.30 percentage points on CIFAR-10 BF16. CIFAR-100 BF16 still lost 1.69 points.

| Packed model | Initial | LR 0.001 | LR 0.0001 | Three-seed range at 0.0001 |
|:--|--:|--:|--:|--:|
| CIFAR-10 FP16 | 78.71% | 76.56% | 79.36% | 79.10–79.69% |
| CIFAR-10 BF16 | 78.91% | 76.82% | 80.21% | 79.49–81.45% |
| CIFAR-100 FP16 | 50.20% | 48.31% | 50.59% | 49.61–51.17% |
| CIFAR-100 BF16 | 51.76% | 48.70% | 50.07% | 49.61–50.39% |

The table shows means on 512 fixed validation images. Each run used 2,048 training examples. Input hashes matched across learning rates and precisions. The larger validation subset differs from the 12-step probe above. These checkpoint experiments measure sensitivity to continued training. Full multi-seed AMP convergence from initialization remains unverified.

```bash
python -m tools.probe_amp_convergence --resume runs/c10/best.pt --data ./data \
  --amp bf16 --backends packed --seeds 4101 4102 4103 --batch-size 16 \
  --updates 128 --lr .0001 --val-offset 4480 --val-batches 32 --output c10-bf16-low.json
```

</details>

<details>
<summary>P10.19 local PLIF rounding and checkpoint validation</summary>

### Can PLIF match without changing global CuPy settings?

![CuPy threshold flips, prediction changes and gradient error](docs/research/plif-local.svg)

Yes, for the tested models with the padded cuDNN control below. We rounded the FP32 charge product before adding it to the membrane voltage, only inside the selected model's 17 CuPy PLIF cells. Across the two CIFAR-100 precision runs, **315,292 threshold flips and six prediction changes fell to zero**. The IF-only CIFAR-10 model reused the padded control. This change leaves the process-wide compiler options and SpikingJelly backward kernel intact.

All three aligned controls matched the packed spikes, logits and loss. The largest relative L2 gradient error was **1.32×10⁻⁶** and the largest absolute BN buffer difference was **5.97×10⁻⁸** or less. This comparison uses fixed checkpoints in training mode and the regular AMP classifier. Unmodified AMP can still diverge. No optimizer updates or convergence claims are involved.

<details>
<summary>Run the comparison or scope local rounding to one model</summary>

Use `from snngrow.experimental import rounded_cupy_plif` and wrap the forward call in `with rounded_cupy_plif(model, require_all=True):` for FP32 multi-step CuPy PLIF cells in SpikingJelly 0.0.0.0.14. Avoid concurrent calls to the same model within this scope. The alignment test also rounds convolution weights, uses FP32 accumulation and pads selected small cuDNN convolutions.

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 \
  --skip 292 --max-eval-batches 300 --local-plif --require-local 1e-5 \
  --require-aligned 1e-5 --output local-c10-fp16.json
```

Repeat with BF16 and fresh filenames. For CIFAR-100 use its checkpoint and `--add-backend auto`. Validation batches 293–300 contain 128 images per dataset, reused for both precisions. With T=4 each backend sees 1,199,570,944 threshold decisions over 32 batches.

</details>

</details>

<details>
<summary>P10.18 padded cuDNN controls</summary>

### Can cuDNN stay enabled for the mixed-precision control?

![Training-mode threshold and gradient differences versus packed gates](docs/research/amp-cudnn.svg)

Yes, on the two networks and hardware tested. We kept the AMP-rounded weights and FP32 accumulation, BN, neurons and master gradients. On stride-1, 3×3 convolutions at 4×4, 8×8 and 16×16, adding one zero row to both input and filter changed the cuDNN reduction while preserving the mathematical output shape and values. PyTorch and SpikingJelly torch then had **zero threshold flips**. The old 8×8 and 16×16 bypass still had 1,031 flips per backend.

SpikingJelly CuPy with its original compiler options still had **370,652 flips and 11 prediction changes** after padding. With neuron FMA disabled, that control also matched all firing decisions. Maximum whole-network relative gradient L2 across the three aligned controls was below **1.291×10⁻⁶**. These are dense comparison settings. The packed training path remains unchanged. Default AMP can still diverge.

<details>
<summary>Reproduce on validation samples outside the tuning range</summary>

Use `dense_gate_conv2d(x, w, padding=1, pad_kernel_row=True)` for a numeric branch. This can change algorithm selection and costs extra work. In a separate 8×8, 256-channel FP16 forward and backward probe, default FP32 accumulation took 403 µs, the padded control 1,142 µs and the cuDNN bypass 1,559 µs. Results depend on hardware, tensor layout and libraries.

For each dataset and precision, run the command below twice with distinct files. The second range uses `--skip 288 --max-eval-batches 292`. Use `--amp bf16` for the second precision and the corresponding checkpoint with `--add-backend auto` for CIFAR-100. The two checkpoints were fixed, with T=4 in training mode, no optimizer step and ordinary autocast readout. Inputs matched across precisions. Each backend saw 1,199,570,944 decisions in 32 batches. The BF16 CuPy baseline substitutes FP32 cells. The extra CuPy control uses `--fmad=false`. The error gate applies only to the ordered reference.

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 \
  --skip 284 --max-eval-batches 288 --native-fp32 --probe-small --probe-cudnn \
  --require-aligned 1e-5 --output heldout-c10-fp16.json
```

</details>

</details>

<details>
<summary>P10.17 native AMP comparisons</summary>

### Can native AMP keep the same spikes?

![Threshold flips and gradient drift against the packed model](docs/research/native-amp.svg)

Each backend made **1,199,570,944** threshold decisions across 32 batches. With FP32 accumulation, BN, neurons and master gradients, mismatches against the packed run fell from 14,164,177 to 164,824 for PyTorch, 12,557,415 to 164,824 for SpikingJelly torch and 13,232,727 to 256,131 for SpikingJelly CuPy. Turning off CuPy neuron FMA brought its count to 164,824.

The 16×16 diagnostic removed all flips on the first half. On the second half, all three controls still showed **2,338 flips** in CIFAR-10 BF16 batch 273, first at `layer3.0.second.cell`. Top-1 predictions matched throughout, but maximum relative gradient L2 was **0.0271**. The fully ordered reference had **zero flips** and maximum relative gradient L2 **1.205×10⁻⁶**. Use it to verify strict agreement. The diagnostic cannot guarantee native AMP equivalence.

Including 8×8 inputs in the same diagnostic gave **zero flips and a maximum relative gradient L2 below 1.690×10⁻⁶** across the 32 batches per backend. We chose this scope after seeing batch 273. In four extra CIFAR-10 BF16 batches (277–280), both scopes had zero flips. These extra batches are outside the chart.

<details>
<summary>Precision policy, diagnostic controls and reproduction</summary>

`dense_gate_conv2d` is a **dense numerical control** for PyTorch comparisons and hybrid branches. It keeps the usual convolution shape, rounds the FP32 master weight once to the chosen AMP format for the forward pass and input gradient, and accumulates the current and master gradient in FP32. Feed FP32 tensors, use FP32 BN and neurons, and disable TF32 for comparisons. Packed layers continue to read bits directly. The control makes no change to those layers.

`--native-fp32` adds these controls alongside the native and ordered results. Stock SJ CuPy lacks a BF16 neuron path here, so its BF16 baseline uses FP32 cells. The separate CuPy compiler control uses `--fmad=false`. `--probe-small` adds two controls that bypass cuDNN for 3×3 filters, first on 16×16 inputs alone, then on both 8×8 and 16×16 inputs. All shapes stay unchanged. The 16×16 control was chosen on batches 269–272 and tested on 273–276. The wider control was chosen after examining batch 273. Only the ordered reference is gated by `--require-aligned`.

Use both CIFAR checkpoints and repeat with `--amp bf16`. For CIFAR-100 choose `--add-backend auto` and change the checkpoint and output paths. Each run uses fixed weights in training mode, ordinary AMP readout, T=4 and 16 images per batch, with no SGD update. The same validation images appear once per precision. Classification changes count disagreements with the packed prediction. Gradient error is relative L2 across all parameters after unscaling.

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
<summary>P10.16 and earlier · FP32 readout and PLIF gradients</summary>

### Which mixed-precision gradients can be aligned?

Use `create_model("sew_resnet18", fp32_readout=True, device="cuda")`, `Trainer(..., fp32_readout=True)` or `--fp32-readout` on built-in networks. Custom factories can use `snngrow.experimental.FP32Readout` in place of a final `nn.Linear`. This keeps the pooled classifier, logits and its gradient arithmetic in FP32 under autocast while the synapses keep their packed inputs and AMP weight policy. Keep FP32 master parameters. Earlier checkpoints default to ordinary autocast.

On fixed FP32 pooled features the classifier matched an independent FP32 projection in **24/24 batches** for logits and gradients of input rates, weights and bias. An already rounded input cannot regain lost precision. The two network columns use the FP32 head in both cases. They report maximum relative gradient L2 errors against the packed network.

| Validation split · AMP | Head under AMP | FP32 head | Aligned network | Native network¹ |
|:--|--:|--:|--:|--:|
| CIFAR-10 · FP16 | 1.59e-3 | 0 | 1.12e-6 | 0.872 |
| CIFAR-10 · BF16 | 6.79e-3 | 0 | 1.12e-6 | 0.983 |
| CIFAR-100 · FP16 | 7.76e-4 | 0 | 8.74e-7 | 0.793 |
| CIFAR-100 · BF16 | 5.43e-3 | 0 | 8.98e-7 | 0.760 |

**Aligned references had zero spike flips, identical BN buffers, logits and loss.** Maximum whole-network relative gradient L2 error was 1.125×10⁻⁶. Native convolution and neuron arithmetic can change which spikes fire. FP32 readout alone leaves those differences intact.

<details>
<summary>Protocols, backend limits and reproduction</summary>

The RTX 3090 checks used validation batches 263–268 in training mode for each row, 96 images per row, T=4, N=16 and no parameter updates. Across the four rows we compared 899,678,208 spike positions per aligned backend. Loss scale was 128 for FP16 and 1 for BF16. The relative L2 norm combines all parameters for network comparisons and all three derivatives for the isolated classifier. Maxima cover the batches and applicable backends.

¹ PyTorch and SpikingJelly torch use their own kernels. Native SpikingJelly CuPy was available for FP16 only. The separate BF16 CuPy comparison uses FP32 neurons. The aligned controls follow the packed gate order and precision policy. On SM86 with cuDNN 9.1 a 128-channel, 16×16 stage at T×N=64 changed reduction order. The dense diagnostic interleaves a third zero column for this case. The packed training kernel does not need this padding. Use a CIFAR-100 checkpoint and `--add-backend auto` for PLIF. Repeat with `--amp bf16` and a fresh output path.

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 --skip 262 \
  --max-eval-batches 268 --fp32-readout --require-aligned 1e-5 --output readout.json
```

</details>

### How PLIF replay preserves gradient precision

![PLIF backward latency and incremental memory with a fixed reduction tree](docs/research/plif-replay.svg)

The saved and replay paths used different summation orders for the decay gradient. P10.15 uses the same 256-thread reduction tree in both. We checked CIFAR-100 validation batches 255–262 in training mode, 128 images per precision across FP32, FP16 and BF16. **Every parameter gradient matched bit for bit** in 24/24 comparisons, up from 0/24 with the previous replay kernel. Unpacking spikes was disabled.

At T=4, N=16, 64 channels and 32×32, the old cache path temporarily rebuilt voltage and surrogate traces. Direct replay cut this step from 69.63 to **29.37 µs** and peak growth from 48.02 to **16.02 MiB**. The previous replay kernel took 24.47 µs and rounded the decay gradient differently. This plot measures neuron backward from normalized currents only.

<details>
<summary>Separate packed agreement, CuPy repeatability and cross-backend error</summary>

On eight other CIFAR-100 batches, two passes of the aligned SpikingJelly CuPy reference produced bitwise equal PLIF gradients in 0/24 cases with atomic summation. A diagnostic adapter that reduces block partials in a second pass gave 24/24. Aligned references had zero flips across 856 million threshold positions compared with the packed model. Maximum whole-network relative gradient L2 error was 6.60×10⁻⁷. Native backends can still diverge. The adapter runs only in diagnostics and BF16 comparisons use FP32 neurons.

```bash
python -m pytest -q tests/test_replay_cuda.py -k plif_native_bn_replay_exact_vjp
python -m tools.compare_cifar_thresholds --resume runs/c100/best.pt --data ./data \
  --bn-mode torch --add-backend auto --batch-size 16 --amp fp16 --skip 246 \
  --max-eval-batches 254 --repeat-plif --require-aligned 1e-5 --output plif.json
```

</details>

### Why can gradients differ when logits match?

We ran training-mode forward and backward on validation batches 217–244 of both 18-layer models in FP32, FP16 and BF16, 448 images per setting. We compared **6.30 billion threshold positions** against each of three aligned references. Spikes, logits, loss and BN statistics matched. Worst relative L2 error across the full parameter gradient was **7.21×10⁻⁷**. This control aligns convolution reductions, precision and neuron arithmetic. Native backends can still diverge.

<details>
<summary>Isolate convolution layout, weight-gradient rounding and fused neuron arithmetic</summary>

- On batches 217–236, keeping the usual cuDNN layout in an FP16 control gave 4,550 and 87,973 flips on the two networks. Moving the weight-gradient rounding step alone could yield relative gradient errors around 2.08×10⁻⁴ in FP16 and 1.66×10⁻³ in BF16 even with equal logits.
- On CIFAR-100 PLIF batches 237–244, holding layout fixed and enabling fused multiply-add in the CuPy neuron gave 179,172 flips in FP32 and 283,731 in BF16. Disabling contraction gave zero for both. The BF16 case adapts neurons to FP32 because native SJ CuPy lacks BF16 support. Reduction order can still affect the PLIF scalar gradient.
- The command retains native controls and checks tolerance only for aligned references. For CIFAR-100 change the checkpoint and use `--add-backend auto`.

```bash
python -m tools.compare_cifar_thresholds --resume runs/c10/best.pt --data ./data \
  --bn-mode torch --add-backend ordered --batch-size 16 --amp fp16 \
  --skip 216 --max-eval-batches 244 --factorize --require-aligned 1e-5 --output thresholds.json
```

</details>

</details>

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

- **P9.33** · [Native channel packing](#results-933) for the IF handoff and reuse of count planes in dWeight.
- **P9.32** · [Reuse convolution windows and channel tiles](#results-932), align AMP rounding and measure training under contention.
- **P9.31** · [Packed mixed-precision convolutions](#results-931), two cuDNN layouts and three-seed training comparisons.
- **P9.30** · [Reuse spike gates](#results-930) and compare precision, throughput, memory and board energy on three seeds.
- **P9.29** · [Reuse packed windows for weight gradients](#results-929), integrate IF + BN backward, measure training and replay selected filters.
- **P9.28** · [Optimize backward and benchmark full SGD updates](#backward-928), layer fusion and threshold replay.
- **P9.27** · [Schedule three packed streams by occupancy](#transport) and measure single-kernel inference and full training steps.
- **P9.26** · [Skip empty stripes](#windows-926) and replay real inputs for counter and gradient checks.
- **P12.12** · Recommend policies for the next run with hysteresis and budget checks.
- **P11.21** · Share output gradients across projection filters and optionally prefetch one CIFAR batch.
- **P10.24** · Recompute selected neuron trajectories near threshold in FP32.
- **P9.25** · Share two count bits across three packed streams with ordered FP32 additions.
- **P12.11** · Compare energy under matched loader delays and report repeatability across resampled launches.
- **P11.20** · Distribute filter reductions across warp lanes and prepare CIFAR crops directly in pinned memory.
- **P10.23** · Locate threshold flips by layer and timestep, then isolate the effect of stem precision.
- **P9.24** · Reuse bit-plane addresses in the three-stream ordered convolution at high firing rates.
- **P12.10** · Budget for measured validation windows and report feasible trade-offs and overlapping energy ranges.
- **P11.19** · Share gradients across nested ADD terms and verify both networks through SGD updates.
- **P10.22** · Complete 12 training runs and compare test predictions with fixed weights or fixed inference precision.
- **P9.23** · Reuse register bit planes across two or three streams at both convolution strides.
- **P12.9** · Match three execution policies to measured workloads and enforce energy, time and memory budgets.
- **P11.18** · Share SEW projection gradients and preserve accumulation order for repeated carriers.
- **P10.21** · Start paired FP16 and BF16 training from scratch. Audit checkpoints, updates and common epochs.
- **P9.22** · Use two register bit planes for filter gradients. Check compiled CUDA tiles for local memory.
- **P12.8** · Select eager or captured SGD from paired energy runs with separate setup and training budgets.
- **P11.17** · Batch CIFAR transforms and read broadcast gradients directly in IF and PLIF backward.
- **P10.20** · Compare four independent AMP trajectories, replay shared weights and test two learning rates with three seeds.
- **P9.21** · Index reusable sums of two packed spike streams. Check weight gradients, latency and board energy.
- **P12.7** · Defer momentum storage and record contiguous SGD updates after pool selection.
- **P11.16** · Combine packed counting, global average pooling and residual addition. Share input gradients.
- **P10.19** · Round CuPy PLIF charge locally and check alignment across backends.
- **P9.20** · Read compressed counts in a CUDA convolution tile. Measure overlap, encoding and board energy.
- **P12.6** · Measure graph-owned segments and refine the initial pool allocation. Reuse the best plan.
- **P11.15** · Use one predicate for neighboring weight-gradient taps. Report reserved memory during training and capture.
- **P10.18** · Add a cuDNN padding control and isolate CuPy neuron arithmetic on new validation batches.
- **P9.19** · Skip empty channels in ordered pairs. Evaluate exact sum transport with five counts per byte.
- **P12.5** · Reuse training profiles and skip expensive probes on short runs. Report capture and payback costs.
- **P11.14** · Reuse derivatives over four packed channels and measure full SGD graph training.
- **P10.17** · Compare native-layout AMP policies with and without FP32 accumulation on the same weights.
- **P9.18** · Use warp ballots and predicated FP32 additions for high firing rates.
- **P12.4** · Opt-in training graphs and automatic selection for registered packed classifiers.
- **P11.13** · Specialized SEW-ADD weight gradients and matched multi-epoch training reports.
- **P10.16** · Optional FP32 classifier under AMP, with isolated and whole-network gradient checks.
- **P9.17** · Detect partially shared channels and row spans in ordered ADD.
- **P12.3** · Registered custom classifiers support mixed precision, resume and prediction.
- **P11.12** · Added energy measurements for complete training and validation epochs with separate backward and SGD timing.
- **P10.15** · Aligned PLIF gradient reductions and added a fixed-order SpikingJelly CuPy diagnostic.
- **P9.16** · Identical spike tiles share gate tests. Calibration checks overlap on multiple batches.
- **P12.2** · Added training on model instances, epoch callbacks, in-place resume, live evaluation and streaming prediction.
- **P11.11** · Release training graphs before final validation. Added input-guided inference tuning and matched PyTorch graph energy tests.
- **P10.14** · Isolated convolution layout, BN precision, weight-gradient rounding and neuron contraction. Six further checks on batches 245–246 with the final extension showed zero flips across 450 million positions and worst relative gradient error of 6.87×10⁻⁷.
- **P9.15** · Skip empty overlap planes per channel and measure the effect of overlap and dense merge costs at matched firing rates.
- **P12.1** · `CIFARData`, `create_model` and `Trainer` share an installed API. Seed 2026 checkpoints reproduced 78.97% and 51.19% on the full test sets with the new wheel.
- **P11.10** · Graph pools reuse temporary storage across layers. Four BF16 updates per dataset with captured SGD and one restart matched eager parameters, BN, optimizer and RNG states exactly.
- **P10.13** · Twelve checks cover both networks at 18 and 34 layers with FP32, FP16 and BF16, using 512 samples each. After matching reductions, precision and neuron arithmetic across PyTorch and SpikingJelly torch/CuPy, about 19.4 billion threshold decisions showed zero flips and the worst relative parameter-gradient L2 error was 3.58×10⁻⁶. Native settings still show flips and substantial gradient differences. Native SJ CuPy rejects BF16, so FP32 neuron adaptation is reported separately. The 34-layer weights saw only eight warm-up updates on 128 real images. Their convergence remains untested.
- **P9.14** · New two- and three-stream tiles matched earlier kernels bitwise across 144 precision and shape cases. The integrated extension passed 12 additional reference comparisons and six small-batch checks.
- **P9.13** · Completed the six CIFAR training runs and paired inference and backward comparisons above.

**P9.33** Windows CPU passed 982 tests with 1,886 skipped. The isolated Linux CPU wheel passed 985 with 1,883 skipped. The SM86 CUDA wheel on RTX 3090 passed 3,057 unique tests with five skipped across temperature-limited runs. The Linux SM89 CUDA wheel built and imported successfully.

**P9.32** Windows CPU passed 965 tests with 1,855 skipped. The isolated Linux CPU wheel passed 968 with 1,852 skipped. The SM86 CUDA wheel on RTX 3090 passed 3,009 with five skipped. The Linux SM89 CUDA wheel built and imported successfully.

**P9.31** Windows CUDA passed 2,893 tests and skipped 27. Windows CPU passed 949 and skipped 1,822. The isolated Linux CPU wheel passed 952 and skipped 1,819. CUDA 11.8 built the new kernels for SM86 and SM89. The SM89 kernels from the Linux wheel also launched under WSL. Neither server ran the new GPU tests.

**P9.30** On the RTX 4060 Laptop, the Windows CUDA suite passed 2,823 tests and skipped 27 with Python 3.13, PyTorch 2.6.0+cu124, CUDA Toolkit 12.8 and triton-windows 3.2.0.post21. The Windows CPU run passed 932 and skipped 1,769. The installed Linux CPU wheel passed 935 and skipped 1,766. The Linux CUDA wheel built successfully and matched the in-place extension byte for byte. The busy servers precluded running that wheel on a 4090 or 3090.

**P9.29** On RTX 4090, the source and a separately installed CUDA wheel each passed **2,807 tests** (Python 3.9, PyTorch 2.5.1+cu118, CUDA Toolkit 11.8, cuDNN 9.1, Triton 3.1). Each skipped 20 checks that need multiple GPUs, SM86 or optional SpikingJelly or CuPy packages. The Linux CPU wheel passed 914 and skipped 1,764. Windows CPU checks passed 911 and skipped 1,767. GPU measurements for P9.29 used only RTX 4090. Older charts retain their original hardware and software settings. Run `python -m pytest -q tests` for the suite.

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
