# indexer_expand_pool_topk

## 功能概述

GLM TP query 分片 Indexer 的本地池索引展开算子。分片 `indexer_topk` 各 rank 只选出本 rank 负责 query 行的 512 个池索引，经 AllGather 后得到按 rank 等长容量填充的紧凑池索引矩阵；本算子在每个 rank 本地完成去 padding、池到 token 展开和因果尾部恢复，写出与原生 GLM packed top-k 一致的 `[rows, 2176]` 行布局。

```text
rank,begin = 满足 row >= ends[r] 的最大 r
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
| output | 输出 | `[rows, 2176]` | int32（uint32 位模式） | 原地写出的 packed top-k；前 2048 列为 4×pool+q 的 token id，随后为因果 tail，其余至 2176 为 `-1` |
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

`Init` 之外算子直接在 UB 中排布四块缓冲：

| 缓冲 | 元素数 | 用途 |
|---|---:|---|
| `pools` | 512 × uint32 | 当前行从 `input` 搬入的池索引 |
| `offsets` | 2048 × uint32 | 展开时 `Gather` 使用的池选择偏移 |
| `rem` | 2048 × int32 | lane 余数（0..3）；加载 identity 后原位计算 |
| `expanded` | 2176 × int32 | 当前行 packed 输出工作区 |

算子启动时只从 GM 搬入一次 `identity[2048]` 到 `rem`，随后：

1. `offsets = identity >> 2`，再乘 4，得到每 4 个输出槽重复的池索引选择偏移；
2. `rem = identity - offsets`，得到每槽的 `0,1,2,3` 余数；
3. 每行按 `Gather(expanded, pools, offsets, ..., 2048)` 把 512 个池值扩展到前 2048 槽，再执行 `expanded = expanded*4 + rem`，得到 `4*pool+q` token id。

`offsets` 与 `rem` 的模板计算每 kernel 只做一次，逐行只复用。

### 行定位与 ragged padding 去除

每个 rank 在 AllGather 输入中固定占 `capacity` 行，但有效行数可不同。每行扫描 `end0..end6`：

```cpp
if (row >= ends[r]) { rank = r + 1; begin = ends[r]; }
```

从而得到该全局行所属 rank 及本 rank 的首全局行 `begin`，源行地址为 `(rank * capacity + row - begin) * 512`。因此 AllGather 各 rank 块尾部的 padding 行永远不会被读入，padding 内容无需预先初始化。

### 因果尾、padding 与同步

1. 每行先用 `Duplicate(expanded, -1, 2176)` 将整行清成 `-1`；
2. 搬入该行 512 个池值前等待上一次对 `pools` 的向量消费完成（`V_MTE2`），搬入后以 `MTE2_V` 同步；
3. `Gather`、乘 4、加余数写满前 2048 token 槽之后，通过 `V_S` 让标量读取绝对位置：
   - `tailStart = ((pos + 1) / 4) * 4` 为当前未满池的 token 起始位置；
   - `col = MIN(tailStart, 2048)`，`count = pos + 1 - tailStart`；
   - 在 `expanded[col + t]`（`t=0..2`）写入 `tailStart+t`（当 `t<count`），否则 `-1`。这会覆盖该池展开区中未满池的部分；`2051..2175` 的 128 槽对齐 padding 保持 `-1`；
4. 标量 tail 写经 `S_MTE3` 对 MTE3 可见后，整行 `DataCopy` 写回 `output[row*2176]`；以 `MTE3_V` 保护 `expanded` 复用，以 `MTE3_V`/`MTE2_V` 配对覆盖下一行搬运与计算。

边界上，`position` 为 null/越界页在调用本算子前已被清零或跳过；合法行始终写出完整 2176 列。对于 `pos < 2048` 的稠密行，其池 ids 由上游 `indexer_topk` 输出为默认模板，展开后前段为恒等 token 序列，再由本算子恢复当前因果尾部。
