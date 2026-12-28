# reduce_scatter

## 功能概述

ReduceScatter(SUM)集合通信算子:每个 rank 持有形状相同的完整输入张量(`[rankSize * N]`),通信完成后按 rank 顺序切分为 rankSize 块,rank r 的输出(第 r 块,`[N]`)等于所有 rank 输入第 r 块的逐元素和。即"先全量求和再散射"。实现与 all_reduce 的第一阶段同构:本 rank 先写出自己块,再通过 IPC 直通内存从其他 rank 读同一块并硬件原子加累加。语义等价于 `torch.distributed.reduce_scatter(op=SUM)`。

## 输入输出参数

Python 侧调用:`reduce_scatter(rt, z, y, comm_type, copy_size=...)`(`tests/kernels/test_reduce_scatter.py`;`copy_size` 关键字默认 32768,小值用于 stress 用例中确定性地模拟被抢占的慢设备),host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpReduceScatter`(末位 `copySize` 形参由 Python `copy_size` 透传,缺省 `COPY_SIZE`)。

kernel 签名(`csrc/kernels/reduce_scatter.cpp` 的 `reduce_scatter_##dtype` 入口,由宏 `REDUCE_SCATTER_FUNC_DEFINE` 定义):

```cpp
reduce_scatter_<dtype>(GM_ADDR input, GM_ADDR output, uint64_t count, uint32_t rankId,
                       uint32_t rankSize, uint64_t generation, GM_ADDR param,
                       uint32_t copySize, bool fetchOffset)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| input | 输入 | `[rankSize * N]`(逻辑上任意形状,N = count/rankSize) | FP16 / BF16 / INT8 / INT32 / FP32 | 本 rank 的完整输入。要求 `in.numel == out.numel * rankSize`(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中张量校验) |
| output | 输出 | `[N]` | 同 input | 全 rank 求和后的第 rankId 块 |
| count | 标量 | - | uint64 | 输入总元素数 `in.numel`;kernel 内 `countPerRank = DIV_ROUND_UP(count, rankSize)`(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Init` 中 `countPerRank` 计算) |
| rankId / rankSize | 标量 | - | uint32 | 通信域内编号与总 rank 数(TP 取 `rankId % tpSize`,DP 取 `rankId / tpSize`,`csrc/op.cpp` 的 `XliteOpReduceScatter` 中 TP/DP 分支) |
| generation | 标量 | - | uint64 | 通信代数,每次调用递增(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中 `launchKernel` 调用,关键字 `xcclComm->generation++`),用于 IPC flag 单调比较 |
| param | 输入 | - | `XcclParam` | 所有 rank 的 `ipcMems` / `ipcXTensorMems` 基址(`csrc/kernels/kernel_param.h` 的 `struct XcclParam`) |
| copySize | 标量 | - | uint32 | 每次 UB 搬运的目标字节数,默认 `COPY_SIZE`(32768);Python 侧经 `copy_size` 关键字可显式传入(HCCL 回退路径忽略),host 侧再按核数钳制(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中 `copySize` 调整段;测试 stress 用例故意用小 `copy_size` 拉长对端搬运窗口制造竞争) |
| fetchOffset | 标量 | - | bool | true 时通过 IPC 内存发布/获取各 rank 张量偏移;DP 域恒为 true(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中 `launchKernel` 调用,关键字 `fetchOffset \|\| type == DP`) |

测试 shape 约定(`tests/kernels/test_reduce_scatter.py` 的 `SHAPES = [(1, 1), (1, 37), (2, 4), (4, 16), (8, 16), (32, 32), (512, 7168)]` 逐对循环):每 rank 输入 `y = cat(x_list, dim=0)` 形状 `[dim1*world_size, dim2]`,输出 `[dim1, dim2]`,`count = dim1*world_size*dim2`。注意 kernel 把 `count` 向上取整分块,故 `count` 最好能被 rankSize 整除;否则最后一块较短(`countCurrRank` 钳位,`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Init` 中 `countCurrRank` 钳位段)。测试尾部的 consecutive-collective stress 段(`CCL_STRESS_ITERS` 轮,每轮 payload 取不同值)以非 0 rank 传 `copy_size=32` 慢速搬运复现池化地址跨调用复用的竞争——无尾部退出 barrier 时每轮必错,有则必过(见下文)。

## 支持的数据类型

单一模板实现 `csrc/kernels/reduce_scatter.cpp`,统一实例化 6 个变体(`csrc/kernels/reduce_scatter.cpp` 末尾的 `REDUCE_SCATTER_FUNC_DEFINE` 实例化列表):

| dtype 变体 | kernel 符号 |
| --- | --- |
| int8_t | `reduce_scatter_int8_t` |
| int16_t | `reduce_scatter_int16_t` |
| int32_t | `reduce_scatter_int32_t` |
| float16_t | `reduce_scatter_float16_t` |
| bfloat16_t | `reduce_scatter_bfloat16_t` |
| float | `reduce_scatter_float` |

host 侧 dispatch FP16/BF16/INT8/INT32/FP32(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中 dtype dispatch `switch (in.dtype)`);INT16 有实例化但未启用,INT64 走 HCCL 回退。

## 实现原理

### IPC 直通通信机制

与 all_gather / all_reduce 共用同一套 IPC 基础设施(详见 [all_gather.md](all_gather.md)):

- host 侧 `XcclComm::Init`(`csrc/ccl.cpp` 的 `XcclComm::Init`)通过 socket 交换 IPC key 并互相导入两组内存:大块张量池 `ipcXTensorMems` 与 2MB 同步/偏移区 `ipcMems`,基址打包进 `XcclParam` 传给 kernel。
- `Init`(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Init`)中 block 0 在 `fetchOffset` 时把本 rank input/output 相对 `ipcXTensorMems[myRankId]` 的偏移写入 `ipcMems[myRankId]` 头部 `XcclIpcMemData`(`csrc/kernels/kernel_param.h` 的 `struct XcclIpcMemData`)并刷 cache,随后置起始 flag 0;各核 `WorkSplit` 均摊等待其余 rank 的 flag 0(`ReduceScatter::Init` 中 `WorkSplit` 等待 flag 0 段)。
- 就绪后每核为每个远端 rank 构造 GlobalTensor:远端地址 = `ipcXTensorMems[r] + {inputOffset 或 outputOffset}`(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Init` 中重建远端 GlobalTensor 的循环)。`skipMyRank`(`input + myRankId*countPerRank*sizeof(Dtype) == output`,即输出正好是输入中间一段,in-place 切分)时跳过自身块的预写(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Init`,关键字 `this->skipMyRank = (input + offsetCurrRank * sizeof(Dtype)) == output`)。
- `SetIpcFlag` / `WaitIpcFlag`(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::SetIpcFlag` / `ReduceScatter::WaitIpcFlag`)用 `DataCopyPad` 搬 4 字节 flag 做 GM 信号量,`flagValue >= generation` 判完成;generation 单调递增防止跨调用误判。自旋读为 `flagBuf.GetPhyAddr()` 裸解引用——每轮 `DataCopyPad` 回 UB 后以环内 `SetFlag/WaitFlag<HardEvent::MTE2_S>(EVENT_ID3)` 配对定序再读,不走 `GetValue`(其隐式 S 管线处理在环内事件配对下冗余,裸读经双 rank A/B 实测持平或更快)。

### 数据搬运:自身块预写 + 原子累加

`Run`(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Run`)与 all_reduce 阶段 1 几乎相同:

1. **自身块预写**(非 skipMyRank):本 rank 输出的第 `myRankId` 块对应本地 input 的 `[offsetCurrRank, offsetCurrRank + countCurrRank)`,每核取 `countCurrRank / coreNum` 的一片,经 UB ping-pong(`CopyGMtoUbuf` → `CopyUbufToGM`,非 32B 对齐尾巴走 `DataCopyPad` 分支,`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::CopyGMtoUbuf` / `ReduceScatter::CopyUbufToGM`)从本地 input 搬到本地 output,完成后 `CrossCoreSetFlag/CrossCoreWaitFlag` 全核汇合(`ReduceScatter::Run` 中 `if (!skipMyRank)` 自身块预写段)。
2. **原子累加**:`SetAtomicAdd<Dtype>()` 开启 GM 原子加(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Run` 中 `SetAtomicAdd<Dtype>()` 段),各核按 `(processRankIdx, taskIdx)` 分工——rankSize > coreNum 时一核串多个 rank,否则 `corePerRank = coreNum / rankSize` 个核分摊一个对端 rank(`ReduceScatter::Run` 中 `rankPerCore` / `corePerRank` 分工段)。对每个对端,从其 `inputBuf[processRankIdx]` 的第 `myRankId*countCurrRank + taskOffset` 起、按 `copyCount`(= `ROUND_DOWN(copySize,32)/sizeof(Dtype)`)一块读入 UB,原子加写到本地 output 的 `[taskOffset, ...)`(`ReduceScatter::Run` 中对端 rank 原子加搬运循环)。所有 rank 对同一块的原子加在本 rank output 上汇总出全量和。

与 all_reduce 不同,reduce_scatter 没有第二阶段,也不使用 flag 1;但 kernel 末尾同样有**尾部 consumers-done barrier**(flag 2):先 `WaitFlag` 排空 ping-pong 缓冲、`SetAtomicNone()` 关闭原子,再全核 `CrossCoreSetFlag/CrossCoreWaitFlag` 汇合,block 0 置 flag 2 = generation,各核经 `WorkSplit` 分摊(`rankIdxMapping`)等待所有对端 rank 的 flag 2(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Run` 末尾 trailing consumers-done barrier 段,关键字 `SetIpcFlag(2, generation)`),最后 `PipeBarrier<PIPE_ALL>()` 结束。这一步镜像 all_gather 的退出握手:张量池在本 kernel 退役后立即回收 input 地址,下一个算子可能覆写,故任何 rank 都必须等所有对端读完自己的 input 后才能退出——没有该 barrier 时,快 rank 退役→地址复用→慢 rank 仍在本 rank 的 input 上搬运,即出现跨调用数据串扰(stress 用例复现的正是这一竞争)。flag 0/1/2 的槽语义集中注释于 `csrc/kernels/kernel_param.h` 的 per-rank IPC flag 段(flag 1 专用于 all_reduce 的阶段间同步,本算子不使用)。

host 侧核数选择:launch 核数上限 `rank`(每 rank 数据 ≥ `DOUBLE_AIVNUM_SIZE_BOUND` 327680 字节时翻倍为 `2*rank`),并 `ROUND_DOWN(coreNum, rank)` 对齐(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中核数选择段);与 kernel 内 `corePerRank = coreNum / rankSize` 的整除假设匹配。

### 回退路径

单卡退化为 `aclrtMemcpyAsync`(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中 `rankSize <= 1` 分支);无 XcclComm 或 dtype 为 INT64 时走 HCCL `HcclReduceScatter`(`csrc/op.cpp` 的 `XliteOpReduceScatter` 末尾 HCCL 回退,关键字 `HcclReduceScatter`);张量不在共享池时 XCCL 路径先经池内临时张量 D2D 中转(`needCopy` 段)再跑 kernel,不回退 HCCL。

### 片上缓冲分配与占用汇总(AIV UB)

`Init`(`csrc/kernels/reduce_scatter.cpp` 的 `ReduceScatter::Init`)手动排布全部片上缓冲:UB 上自偏移 0 起顺序累进,先给 `flagBuf` 一个 `UB_BUF_ALIGN_SIZE`(32B)对齐槽(实际只用 4 字节信号值),随后 `ubBuf[PINGPONG_BUF_NUM]` 两槽连续排布、每槽固定 `COPY_SIZE`(32768B);`inputBuf` / `outputBuf` / `ipcFlagBuf` 是 GM 侧 GlobalTensor,不占片上。硬件容量基准(910B/dav C220,NpuArch 2201):AIV UB 取 `UB_SIZE=192KB`(定义于 `csrc/kernels/kernel_param.h` 的 `UB_SIZE`:非 3510 架构 192KB,`__NPU_ARCH__ == 3510`(C310)为 248KB 可用(256KB bank 总量中保留 8KB);C220 下 4KB×48 bank 见 `csrc/kernels/kernel_macro.h` 的 `UB_BANK_SIZE`/`UB_BANK_NUM`),kernel 为 `KERNEL_TYPE_MIX_AIV_1_0`(一核一 block),每个 AIV block 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `Dtype`,见 `REDUCE_SCATTER_FUNC_DEFINE` 实例化列表):`int8_t`/`int16_t`/`int32_t`/`float16_t`/`bfloat16_t`/`float`。UB 槽位大小是字节常量(`COPY_SIZE`、`UB_BUF_ALIGN_SIZE`),与 `Dtype` 无关,故单占用列;运行期入参 `copySize` 只决定每块搬运元素数 `copyCount = ROUND_DOWN(copySize, 32)/sizeof(Dtype)`,不改变槽位——host 侧默认即上限 `COPY_SIZE`,仅在 `corePerRank > 1` 且 `copySize*corePerRank > MAX_TOTAL_COPY_SIZE` 时向下钳到 `MAX_TOTAL_COPY_SIZE/corePerRank`(`csrc/op.cpp` 的 `XliteOpReduceScatter` 中 `copySize` 调整段)。下表占用按典型配置代入:TP=8(rankSize=8)、BF16、本 rank 输入 `[65536, 4096]`(count=268435456,输出块 `[8192, 4096]`,DeepSeek-V4 TP 域 hidden 求和散射规模)——占用与 rankSize/count/copySize 均无关,数值恒定。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `flagBuf` | 1 个 uint32(`SetIpcFlag`/`WaitIpcFlag` 的 4B 信号中转) | uint32 | 1(无乒乓,`PipeBarrier<PIPE_ALL>` 串行复用) | `UB_BUF_ALIGN_SIZE` = 32 B | 32 |
| `ubBuf` | `COPY_SIZE/sizeof(Dtype)` 个元素(BF16 时 16384) | Dtype | 2(事件 EVENT_ID0/1,MTE3_MTE2↔MTE2_MTE3) | `COPY_SIZE` = 32768 B | 65536 |
| **合计** | | | | | **65568** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(每 AIV block) | 192 KB | 65568 | 33.3% |

要点:

- UB 是唯一使用的片上存储级,占用恒 65568 B(33.3%,余量 131040 B),与 dtype、rankSize、count、运行期 `copySize` 均无关——本算子的压力全部落在 GM 间 IPC 直通读取与原子加上,片上缓冲极其宽松;
- `ubBuf` 两份 32KB 乒乓(自身块预写与对端原子累加两段搬运循环共用同一对槽)是绝对大头,占 UB 占用的 99.95%;
- `flagBuf` 实际只用 4 字节信号值,却按 `UB_BUF_ALIGN_SIZE`(32B)对齐占一整槽;
- kernel 侧无容量断言;host 对 `copySize` 的钳制(`MAX_TOTAL_COPY_SIZE=12800`,`csrc/kernels/kernel_param.h` 的 `MAX_TOTAL_COPY_SIZE`)约束的是 `copySize*corePerRank` 的搬运粒度预算而非 UB 容量,且 host 从不调大 `copySize`(默认即 `COPY_SIZE` 上限),UB 槽位恒不被写溢。
