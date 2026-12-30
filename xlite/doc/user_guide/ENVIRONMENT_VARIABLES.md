# xlite 环境变量说明文档

本文档介绍 xlite 使用的环境变量及其配置方法。

> 运行期环境变量在 `XRuntime` 初始化时统一读取一次并固化，后续前向不再重复读取 `getenv`；因此须在创建 Runtime 前设置，运行期修改不会生效。`XLITE_INDEXER_TP_SHARD` 在 `PrepareAttn` 生成每步分片计划时消费，`XLITE_INDEXER_QB_BF16` 在 `Model.init` 绑定权重时消费；两者都使用 Runtime 初始化时捕获的进程级快照。

## 核心环境变量

| 环境变量 | 类型 | 默认值 | 说明 |
| --------- | ------ | -------- | ------ |
| `XLITE_DEVS_PER_NODE` | 整数 | 自动检测 | 每个节点的设备数量。未设置时自动通过 `aclrtGetDeviceCount` 获取。 |
| `XLITE_NODE_IPS` | 字符串 | `127.0.0.1` | 多节点推理时的节点 IP 地址列表，以逗号分隔。当 `rankSize > nDevPerNode` 时必须设置。 |
| `XLITE_PORT` | 整数 | `10266` | 通信基础端口号。TP 通信使用 `port + rankId/tpSize`，DP 通信使用 `port + 200 + rankId%tpSize`，XCCL 通信使用 `port + 400`。 |
| `XLITE_COMM_OPTIMIZE_LEN` | 整数 | `6144` | 通信优化阈值长度。用于优化prefill阶段长序列的通信性能。 |
| `XLITE_MHC_COMM_OPTIMIZE_LEN` | 整数 | `512` | MHC（`hcMult != 0`）模型 SP 主循环的独立 token 阈值。达到该阈值且 `UseMhcSp` 条件满足时走 `ForwardLayersMhcCommOptimize`，否则走 `ForwardLayersMhc`。与 `XLITE_COMM_OPTIMIZE_LEN` 独立。设为 `0` 表示 `UseMhcSp` 条件满足时所有 token 数均走 SP，仅建议测试时使用。 |
| `XLITE_DISABLE_XCCL` | 布尔 | `false` | 是否禁用 XCCL（XLite 自定义通信算子）。设置为 `true` 时禁用，回退到 HCCL。注意：外部环境变量 `HCCL_DETERMINISTIC` 被设为 `true` 时同样会禁用 XCCL（因 xccl 非确定性，与确定性模式冲突，见 `runtime.cpp` 的 `InitXcclComm`/`InitDummyXcclComm`）。 |
| `XLITE_ENABLE_GRAPH_COMM` | 布尔 | `false` | 是否启用 HCCL 通信算子入图（ACL Graph 捕获+重放，主流上 capture 与 replay）。开启时：DP 路径的 AllGather/ReduceScatter 入图（且此时 DP XCCL 不初始化，xccl self-kernel 不可被 ACL Graph 捕获）；TP 路径的 AllReduce 在 `tpSize>1` 时仍走 eager XCCL。如需让 TP AllReduce 也入图，另设 `XLITE_DISABLE_XCCL=true`（全局禁用 xccl，含 TP，则 ar 也入图）。设为 `true`/`1`/`yes`/`on`（不区分大小写）时启用。dummy runtime 评估 `get_tensor_pool_size` 时恒走 eager（不入图）。 |
| `XLITE_FORWARD_THREAD` | 布尔 | `true` | 是否将模型前向卸载到专用 forward 线程异步执行。异步路径仅在同时满足以下三条件时才走：① forward 线程已启用；② `multiTaskParallel` 为假；③ 调用方提供了非默认 stream（`currStream != 0`）；否则静默回退到同步路径。PyTorch stream 与 `rt.stream` 之间的同步顺序由调用方（Python 侧）负责，需在调用后插入相应的stream sync。 |
| `XLITE_MOE_ALLTOALL` | 布尔 | `false` | 是否启用 MoE AlltoAll 通信模式。启用后，MoE 的 dispatch/combine 阶段使用 AlltoAllV 集合通信替代默认的 AllGather + ReduceScatter 方式，跨 EP（Expert Parallel）rank 分发/收集 token，并消除 MoE 后的 TP AllReduce。DP>1 且 EP>1 时 TP>1 强制进入 commOptimize 行切片布局（每个 TP rank 持有不相交的 token 行）；DP=1 的 TP>1 仅在 token 数达到 `XLITE_COMM_OPTIMIZE_LEN` 阈值或 multiTaskParallel 时进入，小 batch 下 AllToAll 以 naive 全行布局运行（shared expert 由各 TP rank 用复制权重重复计算全行，结果正确、仅冗余计算）。无论何种布局，TP 切分的 shared expert 权重或 `hcMult != 0`（hyper-connection）模型与 AllToAll + TP>1 组合均不兼容，`ForwardMoE` 会直接抛错。 |
| `XLITE_ACTIVE_TOKENS_RATIO_PER_EP` | double | `1.0f` | 影响开启EP后单卡按专家排序后激活Tensor的内存占用。该环境变量有效配置范围为[1/ep_size ... 1.0f]。默认1.0f含义为单卡极端情况需要处理所有激活的Token，因此专家排序后激活Tensor的shape为[token个数 * num_experts_per_tok, hidden_size]; 配置为1/ep_size含义为单卡只需要处理所有激活的Token的1/ep_size，因此专家排序后激活Tensor的shape为[token个数 * num_experts_per_tok /ep_size, hidden_size]。该值越小代表EP负载越均衡，排序后激活Tensor预占内存越小，配置过小可能导致算子报错，建议按照实际负载均衡度评估合理值。注意：该配置仅当输入token个数（所有DP的batched token总和）>= 1024个时才生效，小于1024的情况使用默认1.0f进行计算。 |
| `XLITE_DISABLE_MOE_QUANT_HOIST` | 布尔 | `false` | 是否禁用 w8a8 MoE dispatch 的量化前置（quant-hoist）。默认关闭（即启用 hoist）：在 `XliteOpPermutation` 之前完成 per-token `QuantDyn`，使 permutation kernel 收集 INT8 行而非收集 BF16 行。收益：`expertsSorted` 缓冲 BF16→INT8 约减半；DP>1 时 AllGather 载荷也约减半（载 INT8+scale 而非 BF16）；量化 M 行而非 M×nActExperts 行。仅当没有开启XLITE_MOE_ALLTOALL、没有开启XLITE_ENABLE_GRAPH_COMM时生效。设为 `true`/`1`/`yes`/`on`（不区分大小写）时强制走 legacy BF16 路径。 |
| `XLITE_ENABLE_MOE_SWIGLU_FUSION` | 布尔 | `false` | 启用 W8A8 MoE 路由专家的 SwiGLU 后处理融合（单核完成逐行反量化、BF16 SwiGLU 与动态 INT8 量化）。默认关闭：融合门控仅按 dtype/维度判断，decode 小 m 场景无 shape 回避；26.12.22 daily 中 512/512 decode-only 场景较 rc7 回退 ~5-7% TPOT/吞吐（910B4 GLM-5.2-w8a8），910B4 同构建 A/B 关闭融合后 decode TPOT 回到 rc7 水位。待融合按 shape 回避后再评估恢复默认。该开关替代已移除的 `XLITE_DISABLE_MOE_SWIGLU_FUSION`。 |
| `XLITE_INDEXER_TP_SHARD` | 布尔 | `false` | 是否启用实验性 GLM 长 prefill Indexer TP query 分片。仅在纯 TP（DP=1、TP=2–8、未启用 DSA-CP）、非全 decode、pool 压缩且 `indexKpool=4/indexTopK=2048`，同时满足以下条件时生效：至少一个请求的 cached+query 总长超过 `indexTopK`；平均每 rank 至少 1024 个 query 行；按可见池数累计的候选访问代价不少于 `16×1024×1024`。不满足时保持复制路径。该变量在 `XRuntime` 初始化时读取并固化，由 `XRuntime::PrepareAttn` 每步生成一次分片计划，须在创建 Runtime 前设置。详见 [indexer_topk 文档](../developer_guide/kernels/indexer_topk.md)。 |
| `XLITE_INDEXER_QB_BF16` | 布尔 | `false` | 是否在 `Model.init` 绑定 Indexer 的 `wq_b` 权重时，将可无损还原的 FP32 权重恢复为 BF16。仅当权重为连续、ND、二维 FP32 张量，形状为 `[indexNHeads*indexHeadDim, qLoraRank]`，且 FP32→BF16→FP32 与原始值逐元素相等时替换当前绑定；量化权重、已经 NZ 的权重、非无损 FP32 或未启用时保持原路径。不会原地修改调用方 tensor；当前实现不按 SoC 名称额外门控。该变量在 `XRuntime` 初始化时读取并固化，由 `Model.init` 消费运行时快照，须在创建 Runtime 前设置。详见 [indexer_topk 文档](../developer_guide/kernels/indexer_topk.md)。 |

## RDMA 通信环境变量（跨机集合通信）

RDMA（RoCE/HCCP）路径为跨机通信组提供设备侧直驱的 AllGather/ReduceScatter/AllReduce 算子。默认关闭（`XLITE_RDMA_CCL` 未设置时逐位保持原有 IPC/HCCL 行为）；开启后不满足形状契约的调用自动逐次回退 HCCL。布尔开关 `XLITE_RDMA_CCL` / `XLITE_RDMA_FORCE_INTRA` 在 runtime 初始化时解析一次（`ParseRuntimeEnv`，早于 comm 创建，走下文 `isEnvironmentVariableTrue` 宽解析）；`XLITE_RDMA_PORT_BASE` / `XLITE_RDMA_SCRATCH_MB` / `XLITE_RDMA_DEV_IPS` 仍在传输层挂载（comm 创建）时读取一次。

| 环境变量 | 类型 | 默认值 | 说明 |
| --------- | ------ | -------- | ------ |
| `XLITE_RDMA_CCL` | 布尔 | `false` | RDMA 路径总开关。开启后：跨机通信组挂载 RoCE 传输并使用 RDMA 算子；机内组仍走 XCCL IPC 内核（除非 `XLITE_RDMA_FORCE_INTRA`）。注意：`HCCL_DETERMINISTIC` 开启时 XCCL 通信不创建，RDMA 亦不可用。 |
| `XLITE_RDMA_PORT_BASE` | 整数 | `31000` | RDMA 会合与 QP 建链的端口基（与其它占用 31xxx 段的服务冲突时改配）。上界守卫：`PORT_BASE + 4096 ≤ 65535`，越界初始化失败。 |
| `XLITE_RDMA_SCRATCH_MB` | 整数 | `96` | 每卡注册 scratch 大小（MB）。决定单分片容量上限 `chunkCap ≈ (scratch/5)/rankSize`：96MB 下 8-rank 组 chunkCap≈2.4MB、2-rank 组≈9.6MB。不满足容量的调用回退 HCCL。decode 高并发可提至 256。 |
| `XLITE_RDMA_DEV_IPS` | 字符串 | 自动发现 | rank→RoCE IP 表（`0=ip,1=ip,...`，key 为 rank id 且升序）。未设置时每卡经 `hccn_tool` 自发现并通过会合交换建表。 |
| `XLITE_RDMA_FORCE_INTRA` | 布尔 | `false` | 强制机内通信组也走 RDMA 算子（单机验证用；传输挂载条件之一）。未设置时机内组走 XCCL，不挂载传输（节省 96MB/卡 scratch）。 |

## 布尔值解析规则

xlite 用 `isEnvironmentVariableTrue` / `isEnvironmentVariableFalse`（`base.h`，不区分大小写）解析布尔环境变量。

以下值被视为 `true`：

- `true`
- `1`
- `yes`
- `on`

以下值被视为 `false`：

- `false`
- `0`
- `no`
- `off`

> 注意：规则按变量语义分两类。`XLITE_DISABLE_XCCL`、`XLITE_MOE_ALLTOALL`、`XLITE_ENABLE_GRAPH_COMM`、`XLITE_DISABLE_MOE_QUANT_HOIST`、`XLITE_RDMA_CCL`、`XLITE_RDMA_FORCE_INTRA` 等”启用型”变量用 `isEnvironmentVariableTrue`——未设置或任意非真值均视为 `false`，仅当值匹配 `true`/`1`/`yes`/`on` 时才置为 `true`。
>
> `XLITE_FORWARD_THREAD` 是相反方向的特例：它用 `isEnvironmentVariableFalse` 解析——未设置或任意非假值均视为 `true`，仅当值匹配 `false`/`0`/`no`/`off` 时才置为 `false`（即默认开启）。

## 端口分配说明

XLite 使用以下端口分配策略（基于 `XLITE_PORT`）：

| 通信类型 | 端口计算公式 | 说明 |
| --------- | ------------- | ------ |
| TP HCCL | `port + rankId/tpSize` | Tensor Parallel HCCL 通信 |
| DP HCCL | `port + 200 + rankId%tpSize` | Data Parallel HCCL 通信 |
| XCCL | `port + 400` | XLite 自定义通信层基础端口 |

**注意**：每次初始化会额外增加 500 的端口偏移，以支持多次运行实例。

## 调试环境变量

### `XLITE_DEBUG_ON`

控制 xlite 调试代码的**编译期**开关。这是一个**编译期**而非运行期变量：仅在 `cmake` 配置阶段被读取，改变取值后必须重新配置/编译才会生效（见 [开发指南](../developer_guide/contributing.md) 的"编译"小节）。

**取值**：逗号分隔的类别 token 列表（不区分大小写）。

| 取值 | 说明 |
| ------ | ------ |
| 未设置 / 空 / `0` / `false` / `no` / `off` | 不定义任何调试宏，为发布构建（默认）。 |
| `base` | 仅启用基础调试基础设施（颜色化、原子打印、`Runtime.debug` 等），不开启任何具体类别。 |
| `forward` | 编译前向传播中间张量打印（`model.cpp` 中每层前后的张量检查，含 NaN/Inf/大值检测）。 |
| `tuner` | 编译 `auto_tuner` 的 tile size 选择调试日志。 |
| `gettensor` | 编译动态张量池 `GetTensor` 的分配日志。 |
| `misc` | 编译其他零散调试日志。 |
| `all` | 等价于 `forward,tuner,gettensor`，编译全部调试类别。 |
| 任意组合 | 如 `forward,tuner`，按所选类别分别编译。 |

**示例**：

```bash
# 仅前向中间张量打印
XLITE_DEBUG_ON=forward cmake -B build && cmake --build build -j "${MAX_JOBS:-128}"

# 前向 + tuner 调试
XLITE_DEBUG_ON=forward,tuner cmake -B build && cmake --build build -j "${MAX_JOBS:-128}"

# 全部调试类别
XLITE_DEBUG_ON=all cmake -B build && cmake --build build -j "${MAX_JOBS:-128}"

# pip 可编辑安装时携带调试
XLITE_DEBUG_ON=forward,tuner pip install -v -e .[dev] --no-build-isolation
```

**机制说明**：CMake 将该变量解析为编译宏——任意非假值会定义基础宏 `XLITE_DEBUG_ON`，并为每个 token `TOK` 额外定义 `XLITE_DEBUG_ON_<TOK>`（大写）。具体哪个宏控制哪段代码由调试模块 `csrc/debug.h` 决定：

- `XLITE_DEBUG_ON`：基础调试基础设施。编译共享的 `XDebugStream`/`XDebugLog`（rank 感知、配色、单次 flush 的原子打印，避免多 rank/多线程输出交错）、`XDebug*` 实现（`csrc/debug.cpp`）、`Runtime.debug` 运行期门、`base.*` 中依赖 torch 的 `ToScalarType`/`Save` 等。所有类别都需要它。
- `XLITE_DEBUG_ON_FORWARD`：使前向传播中的 `XDEBUG_PRINT*` / `XDEBUG_SET_STATE` 宏生效（否则展开为空）。前向打印在运行期仍受 `Runtime.debug` 门控，可用 `XDEBUG_SET_STATE` 按 rank/层进一步收窄。
- `XLITE_DEBUG_ON_TUNER`：`auto_tuner.cpp` 中的 `#ifdef` 调试块。
- `XLITE_DEBUG_ON_GETTENSOR`：`base.cpp` 中动态张量池分配的 `#ifdef` 调试块。

> **关于 wheel/发布构建**：`setup.py` 在非可编辑（wheel）构建时会从 cmake 子进程环境中剥离 `XLITE_DEBUG_ON`，确保即便开发 shell 导出了该变量或 `cmake_build/` 存在残留缓存，发布包也不会带上调试代码。因此该变量仅在源码/可编辑安装的开发场景下有意义。
