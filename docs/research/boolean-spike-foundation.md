# 布尔脉冲研究：首轮实现与接续任务

状态：实验性、仅完成所列 CPU 测试；没有 GPU 性能或功耗结论。
检查日期：2026-12-26。

## 1. 基线与覆盖范围

上游主分支基线：`329ccefd086291a6b66ad0cb8e256a582eb97d5d`。
个人 fork 原主分支：`73991196794aaec49502d610044b5050179927ed`，
相对上述主分支落后 3 个提交、没有独有提交。研究分支从上游基线创建，
没有改动个人 main 或上游任何分支。

已检索组织仓库、主仓库顶层/递归目录与分支；主代码在 `snngrow/snngrow`，
另有组织配置仓库 `.github`。上游另有 `gaolanyu`、`leiyunlin`、`zhangyu`
分支，本轮只枚举，未对这些分支做逐行审查或合并。

重点阅读了 `setup.py`、`base/spiketensor.py`、`base/nn/functional/linear.py`、
`base/surrogate/{BaseFunction,Sigmoid}.py`、
`snngrow_backend/torch_gemm/{spike_gemm_cuda,cutlass_spike_gemm}.cu` 和
`snngrow_backend/spikegemm/arch/mma_spike.h`。
检索目录不等于逐行审计整个 vendored CUTLASS。未完成全库构建或全部示例测试。
本地直接克隆受网络限制；CPU 验证使用经 Git blob SHA 核对的最小上游 Python
文件集与本补丁，而不是完整克隆。GPU 主机没有接入本次执行环境。

## 2. 现状与已复现的问题

| 层 | 当前代码 / 证据 | 本轮判断 |
|---|---|---|
| 脉冲表示 | `SpikeTensor.elem` 是 bool，公开 dtype 是 float32 | bool 字节存储，不是位打包 |
| 分派 | `mm`、`mul` 转 dense，其他返回张量统一重新阈值化 | 必须区分逻辑、计数、连续值和结构操作 |
| 神经元梯度 | Sigmoid 前向 Heaviside，反向 sigmoid 替代梯度 | 可作为第一版训练兼容边界 |
| 线性层 | 保存 `ctx.for_backwards`，调用独立扩展，偏置梯度 `sum(0).squeeze(0)` | 应改为 save_for_backward；需补齐多维及单输出梯度测试 |
| CUDA 包装 | bool/float 两种模板，检查设备和连续性 | dtype/形状/空输入、当前流与设备 guard 待专项验证 |
| CUTLASS 调用 | `OpClassSimt` / `Sm80`，`status = gemm_op(args)` | 不是 Tensor Core 内核；未见状态结果检查或显式当前流传递 |
| 标量计算 | `if (spike) out = weight + accumulator` | 已有门控加法，不应否认或重做已有思想 |
| 安装 | `setup.py` 的 CPU sources 包含 None，声明 Python `>=3.6,<=3.10` | CPU 安装与版本兼容需独立修复；源码测试不能代替安装测试 |

在原始 Python 文件上复现：
- `SpikeTensor.from_dense(torch.tensor([0., 1.])).elem` 为 `[True, True]`。
  原因是默认阈值 `>=0`，不是 0/1 二进制转换。阈值发放和已有脉冲导入应分开。
- 有梯度的 SpikeTensor 调用 `to_dense()` 后 `requires_grad=False`。
- 对 `[True, True, False]` 的 SpikeTensor 求和，结果是布尔 SpikeTensor(True)，
  不是数值计数 2。

这些旧接口本轮没有修改，避免未经兼容性审查改变既有行为。

## 3. 本轮交付

`snngrow.experimental.PackedSpikes` 明确保存 flattened row-major、LSB-first
的 uint8 位载荷。每 8 个脉冲占 1 字节；尾部填零；构造和 payload 导出均复制，
避免外部改写破坏载荷。支持 pack/unpack、设备迁移、同形状 AND/OR/XOR/NOT。
不隐式广播，也不把加法当作 OR；浮点输入必须由调用者先阈值化。

载荷字节数为 `ceil(N/8)`，不包括元数据、分配器及暂存内存。
当 N 是 8 的倍数时，相对 byte-bool 的载荷为 1/8；小张量存在尾字节开销。
这不是峰值显存、端到端带宽、速度或能耗提升的测量结果。

`linear_reference` 接收 PackedSpikes、bool Tensor 或旧 SpikeTensor，输出浮点电流。
前向逐列直接解码 packed bits，通过条件选择和累加计算；权重梯度同样按脉冲门控
求和，不先构造完整浮点脉冲矩阵。支持 `[..., K]`、偏置、非连续权重、空维度。
反向通过 save_for_backward 保存 packed uint8 载荷和权重，使用 once_differentiable
明确限制为一阶梯度。

旧 SpikeTensor 输入保留其 surrogate autograd 边，允许现有 Sigmoid 连成两层
脉冲训练计算链。这个兼容桥不改变旧 SpikeTensor 的 byte-bool 层间存储。
独立 PackedSpikes 也不是带梯度的 Tensor 子类：它本身不提供输入脉冲梯度，
但允许权重/偏置训练。**尚未实现端到端 1-bit 训练通信。**

参考实现只承诺 float32/float64 的有限权重与梯度；不承诺 NaN/Inf 时与
IEEE `0 * NaN/Inf` 的 dense GEMM 等价。AMP、compile、vmap、二阶梯度不在本轮范围。
Python 按列循环会产生大量操作，目的是正确性基准，不是高速实现。

```python
import torch
from snngrow.experimental import PackedSpikes, linear_reference
from snngrow.base.surrogate.Sigmoid import Sigmoid

payload = PackedSpikes.from_bool(torch.rand(2, 9) > 0.5)
assert payload.storage_nbytes == 3
weight = torch.randn(4, 9, requires_grad=True)
current = linear_reference(payload, weight)
current.square().mean().backward()  # 权重梯度

voltage = torch.randn(2, 9, requires_grad=True)
spikes = Sigmoid(spike_out=True)(voltage)
current = linear_reference(spikes, weight)
current.square().mean().backward()  # 通过既有 surrogate 回到 voltage
```

## 4. 验证记录

本次环境：Python 3.13.5、PyTorch 2.10.0+cpu、无 CUDA。
命令：`python -m pytest -q tests/test_bitspike.py`。
结果：**52 passed, 1 skipped**。跳过项是 CUDA 迁移与非默认流测试。

包含标量/空张量/非整字节尾部、LSB 布局、无外部存储别名、布尔真值、
非连续输入、全零/全一脉冲、多维前向和权重/偏置梯度、数值 gradcheck、
两层 Sigmoid 脉冲链的输入/权重/偏置梯度、保存载荷类型与权重版本检查。
没有把 GPU 条件测试的存在当作 GPU 测试通过。
Python 3.13 的源码测试也不表示旧安装声明已兼容该版本。

用于训练桥验证的原始文件 Git blob SHA：
- `base/spiketensor.py`: `d4ed1101c85bfe790a2592b8c53b920a873a4f9a`
- `base/surrogate/BaseFunction.py`: `851b9e343f75ef052a71c3ad759431bd97ba94bf`
- `base/surrogate/Sigmoid.py`: `f2dc5416231f7423138c5aba062911e754411d7c`

## 5. 下一轮：先接通真实 GPU，再优化

先运行 `python tools/snngrow_preflight.py`，确认真实硬件和工具链；不要依据机器
别名推断显卡型号。记录 CUDA 驱动、nvcc、PyTorch CUDA、计算能力，并在隔离环境
复现旧后端。预检脚本只读，不安装依赖、不读取密钥、不自动上传日志。

按 `AGENTS.md` 的队列推进：
1. 先验证旧算子正确性与流/设备安全、安装和 API 边界。
2. CUDA 位打包/解包与布尔算子，再实现 packed × float 的 GEMM。
3. 按 Device -> Threadblock -> Warp -> Thread/Instruction 分层；比较存储访问、
   共享内存布局、寄存器压力、负载、发放率与打包开销，不能只数乘加指令。
4. 真正 packed 的训练表示和神经元输出融合；再做 Conv2d 参考、自动微分和
   implicit GEMM，覆盖 stride/padding/dilation/groups。

本轮默认：只二值化脉冲；权重、膜电位和梯度继续浮点。若改为全布尔逻辑或
二值权重，那是新的数学模型，应由项目所有者决定，不能当作无损优化。

## 6. 后续代理运行边界

AGENTS.md 是接续开发规范，不是已运行的服务。没有启动持续后台开发、定时任务、
GPU 训练或自动合并。连接真实开发主机后，由该主机上的 Codex 执行测试和构建。
使用小步分支提交和 draft PR；涉及模型语义的设计向所有者确认。

## 原始资料

- 上游代码：https://github.com/snngrow/snngrow/tree/329ccefd086291a6b66ad0cb8e256a582eb97d5d
- PyTorch 自定义 autograd：https://docs.pytorch.org/docs/stable/notes/extending.html
- save_for_backward：https://docs.pytorch.org/docs/stable/generated/torch.autograd.function.FunctionCtx.save_for_backward.html
- CUTLASS 层级：https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html
- Codex SSH：https://learn.chatgpt.com/docs/remote-connections
