# 用位打包脉冲训练卷积网络

本轮代码提交为 `8451250` 和 `5e07206`，基线为 `b9a40e8`。
`snngrow.experimental` 提供 PyTorch 风格的模块和函数。层间脉冲按 1 bit 存储，
突触电流、权重、膜电位和反向梯度保留浮点。下方结果来自完整的 Linux 检出和独立安装的 wheel。
上一轮记录保留在 [参考实现](boolean-spike-foundation.md)。

## 安装与最小训练示例

在独立 Python 环境中安装匹配 CUDA 的 PyTorch、torchvision、torchaudio 和 ninja。
构建需要本地 CUDA Toolkit 与 C++ 编译器。下面使用 RTX 4090 对应的架构。
其他显卡可根据硬件修改或移除 `TORCH_CUDA_ARCH_LIST`。

```bash
git clone --branch codex/boolean-spike-foundation-20261226 https://github.com/lypxzdxiaodi/snngrow.git
cd snngrow
python tools/snngrow_preflight.py
MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.9 FORCE_CUDA=1 python -m pip install --no-build-isolation .
python -c 'import torch, snngrow_backend as b; print(b.packed_conv2d_cuda)'
python -m pytest -q tests
```

CPU 可运行 `SNNGROW_CPU_ONLY=1 python -m pip install --no-build-isolation .`。
如果已有同版本的旧扩展，请使用干净环境，并确认实际加载的 `snngrow_backend.__file__`。

```python
import torch
from snngrow.experimental import PackedSpikes, PackedConv2d, PackedLIFCell, PackedLinear

conv = PackedConv2d(1, 8, 3, padding=1, device="cuda", backend="cuda")
cell = PackedLIFCell(v_threshold=0.3, v_reset=None, backend="cuda")
head = PackedLinear(8 * 12 * 12, 10, device="cuda", backend="cuda")
opt = torch.optim.Adam([*conv.parameters(), *head.parameters()], lr=1e-3)
events = torch.rand(4, 8, 1, 12, 12, device="cuda") < 0.15
state = None
logits = []
opt.zero_grad(set_to_none=True)
for event in events:
    current = conv(PackedSpikes.from_bool(event))
    spikes, state = cell(current, state)
    logits.append(head(spikes.flatten(1)))
target = torch.arange(8, device="cuda")
loss = torch.nn.functional.cross_entropy(torch.stack(logits).mean(0), target)
loss.backward()
opt.step()
```

每条新序列从 `state=None` 开始。截断时间反向传播时在片段间使用 `state.detach()`。
如已有 torchvision 格式的 MNIST，指定包含 `MNIST/raw` 的父目录即可运行示例，脚本不会下载数据。

```bash
python -m tools.train_packed_mnist --data /path/to/data --steps 8 --batch-size 16 --timesteps 4
```

## 算子和训练语义

| 接口 | 计算与约束 |
| --- | --- |
| `PackedSpikes.from_bool` | 按逻辑行主序展平，低位在前，末字节高位补零。支持非连续输入，浮点输入需明确阈值。 |
| `packed_sigmoid` / `PackedSigmoid` | 前向以 ≥ 0 发放，CUDA FP32 使用 warp ballot 直接生成字节。反向使用 Sigmoid 替代导数，默认 α=4。 |
| `PackedLIFCell` | 单步 LIF，显式返回脉冲和电位。支持输入衰减、硬复位、软复位和 detach_reset。 |
| `packed_linear` / `PackedLinear` | 输入 [..., K]，权重 [N, K]。CUDA 前向与权重梯度从位载荷条件加法，输入梯度用当前流的 cuBLAS SGEMM。 |
| `packed_conv2d` / `PackedConv2d` | 输入 [..., C, H, W]，权重 [O, C/groups, kH, kW]。支持步幅、数值零填充、valid、膨胀、分组及深度卷积。 |
| `linear_reference` / `conv2d_reference` | 按列或卷积核位置读取位载荷的 FP32/FP64 参考实现，用于对照。 |

- `backend="cuda"` 严格要求 FP32 CUDA 张量和新版扩展。`"reference"` 强制走参考算法。
  `"auto"` 优先选用支持的 CUDA 内核，其他受支持的输入走条件加法参考算法。
- 任意前导维可以合并为独立样本。时间递归由调用方逐步传回 LIF 状态。
  `flatten` 只改逻辑形状。模块可以直接读入同规格 PyTorch Linear、Conv2d 的 state_dict。
- 训练时，私有梯度连接以单标量扩展视图承接浮点上游梯度，前向不读取该视图。
  Sigmoid 导数需要保存浮点电压。LIF 还需保留电位和局部复位信息。位载荷大小为 ceil(元素数/8)，
  不能据此推断峰值显存、总访存或能耗。导出 payload、unpack、重新导入字节不携带训练图。
- `& | ^ ~` 对已打包字节使用 PyTorch 位运算，按形状严格匹配。
  有梯度的脉冲做布尔运算前需显式 detach。普通加法与逻辑 OR 语义不同。
- 常规 GEMM 用 32×64 输出块。行数 ≤ 16、输出数 ≤ 32、K ≥ 1024 的分类层按每个输出一个线程块做确定性规约。
  卷积直接索引位图，复用通道间的脉冲读取，无需全量 im2col。卷积输入梯度用 PyTorch
  `conv2d_input`。旧 byte-bool GEMM 保留 CUTLASS SIMT，检查设备、当前流、类型、形状和状态。
- 保证范围为有限值、一阶梯度和 eager 调用。尚未验证 AMP、二阶梯度、torch.compile、跨进程通信或其他 GPU 架构。
  不支持字符串 same 填充、非零填充模式或 OpenCL。旧 SpikeTensor 的通用运算分派仍非完整的 PyTorch 替代。

## 验证记录

2026-12-26，Linux，RTX 4090（SM 8.9），驱动 535.309.01，CUDA Toolkit 11.8.89，
GCC 11.4，Python 3.9.20，PyTorch 2.5.1+cu118，pytest 8.4.2。
测试从仓库根目录之外导入独立安装包，使用 `python -m pytest -q --import-mode=importlib <checkout>/tests`。

- 原始分支 `b9a40e8` 的完整源码测试 97 项通过。原生旧 GEMM 的一次随机 [19,17]×[17,13]
  对照中，最大绝对误差为 9.54e-7。
- `5e07206` 从干净检出构建 CUDA wheel，两张卡可见时 238 项通过，零跳过。
  包括自定义流与图回放、跨设备检查、空输入、尾部位、负视图、梯度对照、三步 LIF 时间反传，
  以及拦截 unpack 调用的卷积到线性层训练测试。双卡测试检查设备选择，不涉及分布式训练。
- 同一提交从 sdist 构建纯 Python wheel，屏蔽 CUDA 后 84 项通过、86 项跳过。
  项目按可用设备生成参数化用例，两个环境的用例总数不同。
- 已有 MNIST 训练集的 8 次 Adam 更新，每批 16 个样本，4 个时间步。各批损失为 2.243–2.344，
  卷积权重梯度范数为 0.0625–0.1147。仅用于检查数据加载、发放、反传与更新，未评估收敛或测试集准确率。

## 在共享 GPU 上测得的延迟

```bash
for rate in 0.01 0.1 0.5; do
    python -m tools.benchmark_packed --warmup 6 --inner 10 --repeats 31 --rate "$rate"
done
```

固定种子 2026，关闭 TF32，计时前校验输出和训练梯度。表中为 CUDA Event 每次调用中位数，单位 μs。
[完整测量数据](packed-cuda-benchmarks.json) 保留实际发放率、中位绝对偏差、阈值融合和解包耗时。
每个路径单独计时，其他作业会改变 GPU 调度和频率，因此各列不能直接加减推导单个内核成本。

| 任务 | 目标发放率 | FP32 | bool 转 FP32 后计算 | 预打包 | bool 打包后计算 | 旧 CUTLASS 已转置 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linear | 1% | 18.9 | 23.1 | 48.7 | 55.7 | 78.4 |
| conv2d | 1% | 15.4 | 18.2 | 28.1 | 25.3 | — |
| classifier | 1% | 48.9 | 57.0 | 4.5 | 35.5 | 1467.3 |
| linear | 10% | 12.7 | 20.1 | 55.8 | 63.4 | 62.4 |
| conv2d | 10% | 16.1 | 19.1 | 28.3 | 34.1 | — |
| classifier | 10% | 48.6 | 55.7 | 4.9 | 36.7 | 1388.2 |
| linear | 50% | 18.0 | 17.7 | 48.4 | 55.1 | 74.9 |
| conv2d | 50% | 12.9 | 14.2 | 31.6 | 37.1 | — |
| classifier | 50% | 48.3 | 48.0 | 24.2 | 40.7 | 1388.1 |

linear 为 [256,512] → 256，classifier 为 [8,8192] → 10，conv2d 为 [8,16,16,16] → 32 通道，
3×3 卷积、步幅 1、填充 1。常规线性层和卷积落后于 FP32，小型长输入分类层在这三次测量中较快。
GPU 共享带来的波动明显，不宜据此设定普遍加速比。

从 bool 输入开始，卷积 → Sigmoid 发放 → 线性分类的前向和反向合计，不含优化器。
在目标发放率 10% 时，FP32 中位数 1279 μs，打包路径 1310 μs，差距在测量波动范围内。
PyTorch 峰值分配增量从 1,769,984 降至 1,651,712 字节，约降 6.7%。
这个指标不含缓存分配器预留和非 PyTorch 分配，未测功耗。

后续优先在低干扰条件下分离卷积前向、dWeight、dInput 与调度成本，分析每个块的占用率、
访存和分支，再比较不同通道分块、共享内存及隐式 GEMM 实现。保留直接按位与浮点基线。
