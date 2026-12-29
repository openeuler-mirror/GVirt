# indexer_expand_pool_topk

## 功能概述

GLM TP query 分片 Indexer 的本地池索引展开算子。分片 `indexer_topk` 各 rank 只选出本 rank 负责 query 行的 512 个池索引，经 AllGather 后得到按 rank 等长容量填充的紧凑池索引矩阵；本算子在每个 rank 本地完成去 padding、池到 token 展开和因果尾部恢复，写出与原生 GLM packed top-k 一致的 `[rows, 2176]` 行布局。

```text
rank = 满足 row < ends[r] 的首个 r，若不存在则取最后一个 rank
begin = 0 if rank == 0 else ends[rank - 1]
pools[0..511] = input[rank * capacity + (row - begin), 0..511]
expanded[4*p + q] = 4 * pools[p] + q          # p=0..511, q=0..3
tailStart = ((position[row] + 1) / 4) * 4
expanded[col + t] = tailStart + t 或 -1        # col=min(tailStart,2048), t=0..2
expanded[2051..2175] = -1
```

## 输入输出参数

Kernel 入口签名为 `indexer_expand_pool_topk(input, positions, output, identity, rows, capacity, end0, ..., end6)`。Host 侧封装 `XliteOpIndexerExpandPoolTopk` 从 `bounds` 生成 `end0..end6` 并校验形状。

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| input | 输入 | `[capacity * ranks, 512]` | uint32（int32 位模式） | AllGather 后的紧凑池索引矩阵；每个 rank 占 `capacity` 行，有效行位于本 rank 块的前部，padding 行不参与读取 |
| positions | 输入 | `[rows]` | int64 | 每行 query 的绝对 token 位置，用于计算池内因果尾部；host 校验 1-D 或首维为 1 的 2-D |
| output | 输出 | `[rows, 2176]` | int32（uint32 位模式） | 独立的 packed top-k 输出；前 2048 列为 4×pool+q 的 token id，随后为因果 tail，其余至 2176 为 `-1` |
| identity | 输入 | `[2048]` | uint32 | 递增恒等序列 `0..2047`，用于一次性推导每 4 列的池偏移与 lane 余数 |
| rows | 标量 | — | uint32 | 全局 query 行数，等于 `bounds.back()` |
| capacity | 标量 | — | uint32 | 各 rank AllGather 发送块的最大行数，等于 `max_r(bounds[r+1]-bounds[r])` |
| end0..end6 | 标量 | — | uint32 | 最多 8 个 rank（2–8）的行边界；不足 8 个时 host 用 `rows` 补齐尾部项 |

Host wrapper 要求 `bounds.size()` 在 `[3,9]`、`bounds.front()==0`、`bounds.back()==rows`，`gathered` 为 INT32、形状 `[capacity*ranks,512]`，输出为 INT32、形状 `[rows,2176]`。

## 支持的数据类型

本算子不是按激活 dtype 实例化的模板，仅有一个纯 AIV 入口 `csrc/kernels/indexer_expand_pool_topk.cpp`：

| 数据 | 类型 |
|---|---|
| AllGather 池索引、identity | uint32 / int32 同宽位模式 |
| token 位置 | int64 |
| packed 输出 | int32 / uint32 同址写 |

实现位于 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 守卫内，仅运行于 AIV；不使用 Cube、L1/L0 或 Fixpipe。

## 实现原理

### 网格与任务分配

Host 以 `min(aivNum, rows)` 个 block（`PickMinBlockNum`）启动纯 AIV 网格。每个 block 采用 grid-stride 循环处理全局行：

```cpp
for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum())
```

同一行从 AllGather 池索引定位、向量展开到整行写回均由该 block 独立完成，行间无数据依赖。输出每行 `2176 × 4B = 8704B` 适配 `DataCopy` 的 32B 块对齐，整行一次搬出。

### UB 布局与增量模板

算子启动时只从 GM 搬入一次 `identity[2048]` 到 `rem`，随后：

1. `offsets = identity >> 2`，再乘 4，得到每 4 个输出槽重复的池索引选择偏移；
2. `rem = identity - offsets`，得到每槽的 `0,1,2,3` 余数；
3. 每行按 `Gather(expanded, pools, offsets, ..., 2048)` 把 512 个池值扩展到前 2048 槽，再执行 `expanded = expanded*4 + rem`，得到 `4*pool+q` token id。

`offsets` 与 `rem` 的模板计算每个 AIV 只做一次，逐行只复用。

### 行定位与 ragged padding 去除

每个 rank 在 AllGather 输入中固定占 `capacity` 行，但有效行数可不同。每行扫描 `end0..end6`：

```cpp
if (row >= ends[r]) { rank = r + 1; begin = ends[r]; }
```

从而得到该全局行所属 rank 及本 rank 的首全局行 `begin`，源行地址为 `(rank * capacity + row - begin) * 512`。因此 AllGather 各 rank 块尾部的 padding 行永远不会被读入，模型只在发送前将无效尾行置为 -1。

### 因果尾、padding 与同步

1. 前 2048 列由 Gather 完整覆盖，`Duplicate(expanded[2048], -1, 128)` 仅初始化尾部和对齐区；
2. 搬入该行 512 个池值前等待上一次对 `pools` 的向量消费完成（`V_MTE2`），搬入后以 `MTE2_V` 同步；
3. `Gather`、乘 4、加余数写满前 2048 token 槽之后，通过 `V_S` 让标量读取绝对位置：
   - `tailStart = ((pos + 1) / 4) * 4` 为当前未满池的 token 起始位置；
   - `col = MIN(tailStart, 2048)`，`count = pos + 1 - tailStart`；
   - 在 `expanded[col + t]`（`t=0..2`）写入 `tailStart+t`（当 `t<count`），否则 `-1`。这会覆盖该池展开区中未满池的部分；`2051..2175` 的 125 个对齐槽位保持 `-1`；
4. 标量 tail 写经 `S_MTE3` 对 MTE3 可见后，整行 `DataCopy` 写回 `output[row*2176]`；以 `MTE3_V` 保护 `expanded` 复用，以 `MTE3_V`/`MTE2_V` 配对覆盖下一行搬运与计算。

调用方提供有效的请求内位置，合法行始终写出完整 2176 列。对于完整池数不超过 512 的稠密行，其池索引 由上游 `indexer_topk` 输出为默认模板，展开后前段为恒等 token 序列，再由本算子恢复当前因果尾部。

### 片上缓冲分配与占用汇总

每个 AIV 在 UB 中按字节偏移分配以下缓冲。每块只分配一份，逐行复用。

| 缓冲 | 起始偏移（B） | 元素数 × 类型 | 占用（B） | 用途 |
|---|---:|---|---:|---|
| `pools` | 0 | 512 × uint32 | 2048 | 当前行的池索引 |
| `offsets` | 2048 | 2048 × uint32 | 8192 | Gather 的字节偏移 |
| `rem` | 10240 | 2048 × int32 | 8192 | 池内序号 |
| `expanded` | 18432 | 2176 × int32 | 8704 | 含尾部及对齐槽位的输出行 |
| 合计 | | | 27136 | |

| 存储 | 占用（B） | 910B 容量（B） | 占比 |
|---|---:|---:|---:|
| UB | 27136 | 196608 | 13.8% |

本算子只使用 AIV，不分配 L1 或 L0。最大单块为 `expanded`。UB 容量取自 `kernel_macro.h` 的 `UB_SIZE`，Host 校验输入宽度为 512、输出行跨度为 2176。
