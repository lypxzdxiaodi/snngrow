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

The trainer supports custom packed networks, Spiking ResNet and SEW-ResNet. Mean test accuracy over three seeds reached **78.72%** on CIFAR-10 and **51.24%** on CIFAR-100. On RTX 3090 with matched spikes and weights, the two models ran at **1.37×** and **1.74×** the PyTorch reference throughput.

![Inference throughput and peak extra allocations on two networks](docs/research/network-inference.svg)

FP32 inference shares checkpoints across backends. Memory counts peak PyTorch allocator growth above prepared inputs and weights. [RTX 4090 inference energy](#power) · [Measurement details](#results) · [Development log](#updates) · [Credits and citation](#cite)

**Training results**　[Two epochs and board energy](#epoch) · [SEW-ADD forward and backward](#partial) · [Mixed-precision gradients](#readout) · [Custom CUDA Graphs](#custom)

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

<details>
<summary>Choosing a training graph for a custom model</summary>

![Single-step time, setup and peak memory for the custom network above](docs/research/custom-graphs.svg)

`graph_policy="auto"` times eager, graph and graph with SGD on copies. `calibrate=True` alone also enables this choice for registered graph-safe models. It calibrates execution only. The factory selects layer implementations. Use `"dynamic"` to recheck sustained slowdowns or `"graph"` and `"sgd"` for explicit capture. Check `row["execution_calibration"]` in the epoch callback. Validation and incomplete batches stay eager.

For the example architecture we used 57 synthetic training images, 7 validation images, T=2, N=16, deterministic cuDNN and compact graph pools. With 12 epochs (36 full batches) both precisions chose eager. With 80 epochs (240 full batches) both chose a graph that included SGD. FP32 median step time fell from **892 to 240 µs**. The full calibration cost **141 ms**, and graph setup for the selected policy cost 43 ms. A faster captured step alone does not establish a faster job. Memory counts the larger of peak allocated and reserved growth during each probe. The reported steps exclude setup, data loading and encoding.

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

<a id="epoch"></a>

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

<a id="readout"></a>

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

The source and independently installed CUDA wheel each passed **2,310 tests** on RTX 3090 (Python 3.9, PyTorch 2.7.1+cu118, CUDA Toolkit 11.7). The CPU wheel passed 600 tests and skipped 1,561. Windows CPU checks passed 85 and skipped 209. The SM89 extension compiled with CUDA 11.8. Earlier RTX 4090 measurements above come from previous builds. Run `python -m pytest -q tests` for the suite.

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
