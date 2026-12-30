<div align="center">
  <img src="doc/images/xlite_logo.png" alt="xlite logo">
</div>

<h1 align="center">xlite轻量化推理运行时</h1>

## 介绍

xlite是面向昇腾的模型级推理执行后端。其向上目前主要[对接vllm-ascend](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/graph_mode.html#using-xlitegraph)，向下对接CANN昇腾基础软件栈，如下图所示：

![image](doc/images/xlite_external_arch.png)

xlite与vllm-ascend有稳定的[版本配套关系](doc/user_guide/vllm_ascend_version_matrix.md)，可通过pip install一键安装、[修改vllm serve启动参数](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/graph_mode.html#_11)快速启用。关于[模型](doc/user_guide/models.md)与[特性](doc/user_guide/feature_matrix.md)支持列表，详见链接文档。

xlite已在多个场景完成收益测试及落地，欢迎试用！

## xlite内部结构

![image](doc/images/xlite_internal_arch.png)

<br>

**xlite的内部结构如上图所示：**

- 核心结构是“C++ Host模型执行逻辑 + XRuntime运行时 + 仓内Ascend C/CCE算子”。
- 上层Serving框架（如vllm-ascend）负责请求调度和KVCache生命周期，xlite通过显式的XModel::Forward* 组织Embedding、Attention、MLP/MoE、通信及输出计算；
- XRuntime管理设备 Stream、Event/Notify、张量池、注意力元数据和 HCCL/XCCL 通信；
- csrc/kernels 则提供 Attention/MLA、Matmul、量化、MoE及集合通信等具体实现。

<br>

**每次前向执行时：**

- Host先根据Batch、Token 数、Query/KV 长度和Block Table等准备运行时元数据，再逐层调用 XliteOp*。这些调用既可以直接启动单个算子，也可以根据 Shape 和负载选择不同 Tiling、融合实现或通信路径。
- 整网主体仍是 Host 驱动的逐层、逐算子执行，而非整图捕获回放；AllGather、ReduceScatter、AllReduce 等局部通信则可使用 ACL 图捕获与回放。因此，**更准确的概括是“Host动态调度 + 单算子/融合算子 + 局部图化”的混合执行结构。**
- 设备侧通过 Stream 异步执行计算、通信和数据拷贝，并结合多流、事件同步和张量复用减少执行气泡与资源管理开销。

<br>

**xlite的突出特点是 Host调度策略 与 设备算子联合设计**：既能按运行时负载调整 Attention Tiling、Matmul 参数，也能按 Shape 切换 Quant-Matmul-Dequant 等算子的融合或串并行路径；相应地，这些模型执行与优化路径主要由代码显式表达，而不是依赖通用编译器自动生成。

## xlite收益来源

在结合C++及若干工程优化，将host调度开销显著降低的基础上，xlite的**性能优势主要来源于上述Host调度和算子的联合设计**，目前细分为以下两类：

- 第一类称为“动态执行参数优化”：例子包括根据kvLen等参数，动态修改attention算子的tiling配置，优化其在NPU侧的执行策略及性能（如下图所示）。这类优化需要算子实现符合一定模板规则、支持外部配置参数，不会改变算子或图结构。

![image](doc/images/dynamic_tiling_example.png)

- 第二类称为“动态执行结构优化”：以Quant（量化, Vector）- MatMul（矩阵乘, Cube） – Dequant（反量化, Vector）为例，该逻辑有至少两种执行结构：

    - A. 使用AIC/AIV融合算子，将卡内AIV/AIC做流水融合并行，即将待处理数据做小块切分，当AIV处理完其中一小块数据时，便立刻传到AIC做处理，同时AIV处理下一块数据，形成并行流水；
    - B. 直白的串行执行：AIV处理完所有数据后，再由AIC执行下一阶段。

    这个例子中的两种执行结构，涉及 AIV/AIC同步开销 和 融合并行收益之间的权衡。当负载较大（例如输入shape较大）时，融合并行收益大于同步开销，故该选择结构A；反之选择结构B。这会涉及在两个局部执行结构之间的动态切换。如下图所示：

![image](doc/images/dynamic_exec_example.png)

在xlite中，两类例子下均有多个具体案例，其性能优势也缘于这些案例的累积。

## 快速开始

### 安装

```bash
# 安装vllm_ascend, 可参考https://github.com/vllm-project/vllm-ascend/blob/main/README.md
# 安装xlite
pip install xlite --extra-index https://download.pytorch.org/whl/cpu/
```

### 离线推理示例

```python
import os
from vllm import LLM

# xlite默认支持decode-only模式, 可通过设置 "full_mode": True 使能full模式
model = LLM(
    model="path/to/Qwen3-32B",
    tensor_parallel_size=8,
    additional_config={"xlite_graph_config": {"enabled": True, "full_mode": True}},
)
outputs = model.generate("Hello, how are you?")
```

### 在线服务示例

```bash
vllm serve path/to/Qwen3-32B --tensor-parallel-size 8 --additional-config='{"xlite_graph_config": {"enabled": true, "full_mode": true}}'
```

## 开发指南

编译构建、容器镜像、源码安装、代码检查等开发相关内容，请参考 [开发指南](doc/developer_guide/contributing.md)

无 NPU 环境下在 CANN 模拟器上构建并运行 kernel 测试，请参考
[模拟器指南](doc/developer_guide/simulator.md) 和 `tests/run_sim.sh`。
在物理 NPU 上运行 pytest 并生成 AscendC 行覆盖率报告，请参考
[物理 NPU 内核覆盖率指南](doc/developer_guide/kernel_coverage.md) 和
`tests/kernel_coverage.py`。

## 环境变量

xlite使用的环境变量及其配置方法，请参考 [环境变量](doc/user_guide/ENVIRONMENT_VARIABLES.md)

## 目录结构

```text
.
├── csrc/    - 轻量化运行时的核心代码
├── xlite/   - python代码，包括tools等
├── doc/     - 相关文档介绍
├── docker/  - 容器镜像Dockerfile
└── tests/   - 测试用例
```

## 致谢

本项目的核心算子初始版本和思路来自于华为终端小艺AI Infra团队的贡献，相关优化实现可参考论文：

[《XY-Serve: End-to-End Versatile Production Serving for Dynamic LLM Workloads》 [ASPLOS 2026]](https://arxiv.org/abs/2412.18106)
