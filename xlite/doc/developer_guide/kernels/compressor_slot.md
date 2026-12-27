# compressor_slot

## 功能概述

FLAT 压缩槽位派生算子(核内函数 `csrc/kernels/compressor_slot.h` 的 `compressor_slot_impl`):对每个请求的**本步新增压缩行**现算其在 paged 压缩 cache 平面内的平坦写槽位(slot)。DeepSeek-V4/V4.1 CXA 模型路径(`XMODEL_ATTN_CXA`)中,`XRuntime::PrepareAttn` 用它对 python 未喂入 slot 的派生源行设备侧现算(替代阻塞 host 的 python `aclnnCompressorMetadata` 喂入;V4 的行仍由 python 喂入、被门控跳过,见「生产侧集成」);输出作为下游压缩 cache 写入算子(如 [compressor](compressor.md) 的 `compressSlotMapping`)的 slot 查找表。

对请求 `b`(记 `cl = cachedLens[b]`、`q = qLens[b]`):

```text
nB  = (cl + q) / ratio - cl / ratio          # 本步新增压缩行数(整数除法,只计完整组)
for j in [0, nB):
    cpos     = cl / ratio + j                # 压缩行全局序号(compressedPos)
    blockId  = kvBlockTable[b * btStride + cpos / storageBs]
    slot     = (blockId <= 0) ? -1
             : blockId * storageBs + cpos % storageBs
    outSlots[rowStart_b + j] = slot
total = Σ_b nB                               # outSlots[0, total) 被写
```

`slot` 是压缩 cache 内的 FLAT 元素偏移(物理块 id × 每块行数 + 块内偏移);`blockId <= 0 → -1` 沿用 aclnnCompressorMetadata 的哨兵语义(块 0 是 null 块)。无模式分支:单一标量路径,`total == 0` 时零写,尾部 slack(`total` 非 16 倍数的余量)不写、由调用方预留 headroom。

## 输入输出参数

Python 侧签名(`xlite/_C.pyi` 的 `compressor_slot` docstring;binding `csrc/_C.cpp` 的 `CompressorSlot`,为对拍 torch 参考的单测入口——生产消费者在 `PrepareAttn` 内获得派生结果,不走该 binding)。kernel 签名(`csrc/kernels/compressor_slot.h` 的 `COMPRESSOR_SLOT_FUNC_DEFINE`,启动见 `csrc/op.cpp` 的 `XliteOpCompressorSlot`,以 `rt.aivNum` 个 block 启动):

```cpp
compressor_slot_int32(GM_ADDR kvBlockTable, uint32_t btStride, GM_ADDR cachedLens,
                      GM_ADDR qLens, GM_ADDR outSlots, uint32_t batch,
                      uint32_t ratio, uint32_t storageBs)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| kvBlockTable | 输入 | `[>= batch, maxBlocks]`,行距 `btStride` | int32 | 压缩 cache 的 paged 块表;`btStride` 为 dim-0 元素步长(host 取 `kvBlockTable.stride[0]`,SliceView 垫行 `> shape[1]` 时 kernel 只读有效列、不读垫区) |
| cachedLens | 输入 | `[batch]`(可 `>= batch`) | int32 | 每请求已缓存 token 数 |
| qLens | 输入 | `[batch]`(可 `>= batch`) | int32 | 每请求本步 query token 数 |
| outSlots | 输出 | `[total + headroom]`(调用方预留,`>= total`) | int32 | FLAT 写槽位;`[0, total)` 被写,其余未触碰(纯输出,非 in-place,无 workspace 参数)。单测以 `OUT_FILL=-999` 哨兵断言之外行为不动 |
| batch | — | 标量 | uint32 | 请求数 |
| ratio | — | 标量 | uint32 | 压缩比,必须 `> 0`(binding 校验);模型路径取 compressor 组的 ratio ∈ {2, 4, 128},单测另含 ratio=1 |
| storageBs | — | 标量 | uint32 | 每物理块容纳的压缩行数(生产取 `blockSizes[plane] / ratio`),必须 `> 0`(binding 校验) |

binding 侧校验(`csrc/_C.cpp` 的 `CompressorSlot`):`ratio/storage_bs > 0`、`kvBlockTable.dim()==2 且 size(0) >= batch`、`cachedLens/qLens numel >= batch`、`outSlots.numel() > 0`——kernel 设备侧对除法与块表索引不做防护,退化形状必须在 launch 前拒绝。

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
| --- | --- | --- |
| `compressor_slot_int32` | `csrc/kernels/compressor_slot_int32.cpp` | 唯一实例化;kvBlockTable / cachedLens / qLens / outSlots 全 int32 |

仅单 dtype 的原因:该核的全部操作数都是**元数据整数**(物理块 id、token 计数、FLAT slot id),数值契约由 aclnnCompressorMetadata 的 FLAT 语义定死(slot 为 int32),下游 [compressor](compressor.md) 的 host 校验同样要求 `compressSlotMapping.dtype == INT32`;计算是纯整数索引算术,无浮点转换参与,不存在其它 dtype 变体。`COMPRESSOR_SLOT_FUNC_DEFINE(dtype)` 的形参仅用于生成函数名后缀,函数体一律将指针 reinterpret 为 int32 访问。

## 实现原理

### 数据流与总体流程

数据流为 **GM → 标量计算 → GM**,全程不经过 UB/L1/L0,无 MTE2/MTE3 搬运、无向量指令。标量 GM 访问走 dcache,而元数据可能刚被 DMA 更新(!908 起):读 cachedLens/qLens 前对涉及行逐 64B 行 `DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>`(入口按 LINE 步长扫 [0, batch)),读块表条目前 dcci 对应 `kvBlockTableGm[b*btStride + bIdx]` 行,每条 owned 行写毕后 dcci `slotsGm[lineStart]` 发布(program 独占整行,一行一次 flush 即可):

1. 每 program 先扫全 batch 累加 `total = Σ_b ((cl + q)/ratio - cl/ratio)`(launch 参数不传 total,host 侧的 `nTotalBlocks` 用于派生 buffer 尺寸与 launch 门控(`nTotalBlocks > 0` 才发);每 program 现算,`batch <= 1024` 的 O(batch) 标量读,头部注释给出的性能说明、host 未强制);
2. `nLines = ceil(total / 16)`,grid-stride:`for (L = block_idx; L < nLines; L += block_num)`;
3. 每个 program 对自己拥有的每条 64B 行执行「行首定位 → 行内逐 slot 标量写」(见下)。

所有输入(`kvBlockTable[b*btStride + bIdx]`、`cachedLens[b]`、`qLens[b]`)与输出(`slots[pos] = ...`)都是 `__gm__` 裸指针标量读写;块表索引乘法用 `uint64_t` 防大表溢出。

### 任务分解:64B 行所有权

`constexpr uint32_t LINE = 16`——一条 64B cache line 恰好容纳 16 个 int32 slot,**一个 program 独占完整 64B 行,从不与其它 program 共享一行**。这是正确性前提而非性能妥协:若 program 各自按行散写 GM,两个请求的行同栖一条 line 时,并发标量写会丢更新(lost updates),丢掉的 slot 到达 compressor op 即垃圾地址。按整行分派后,program 之间既无共享数据也无写冲突,尾部 slack 的不写约定(缓冲由调用方带 headroom)使整行所有权不越 `total` 边界。

### 行内处理:定位与推进

每条行的处理(`compressor_slot_impl` 的行循环体):

1. **行首定位**:从请求 0 重走请求表,现算每请求独占前缀 `rowStart`(各请求行数前缀和),找到覆盖 `lineStart` 的请求 `b` 与行内偏移 `j`;零计数请求(`nB == 0`)在定位循环中自然跳过(`rowStart + nB > lineStart` 不成立);
2. **行内逐 slot**:对 `k ∈ [0, LINE)`,写 `slots[lineStart + k] = slot_of(b, cl/ratio + j)`;`pos >= total` 即停(尾部 slack 留空);
3. **推进**:行内 `j` 走到 `nB` 时进入下一请求——**do-while 跳过所有 `nB == 0` 的请求**(零计数请求不拥有行,若进入会从错误请求的块表派生 slot),`b >= batch` 则终止(行尾恰为 `total` 边界)。

### 流水线同步

**无核间事件同步**。无 SetFlag/WaitFlag、无 CrossCore、无 PipeBarrier——program 间无共享数据的行所有权不变量(见上)取代了常规核间同步;唯一的特殊指令是标量 GM 访问前后的 `DataCacheCleanAndInvalid` dcache 行维护(!908 起,见「数据流」, Metadata DMA 更新与标量 dcache 读之间的一致性由 dcci 保证,而非核间旗标)。任务类型声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)`(compressor_slot.h,!908 起)。

### 边界处理

- **null 块哨兵**:块表条目 `<= 0` 写 `-1`(块 0 是 null 块,aclnn 语义;负 id 同样映射 `-1`);
- **尾部 slack**:`total` 不是 16 的倍数时,尾行 `pos >= total` 的槽位不写——单测 out cap = `total + 8`、生产派生 buffer cap = `DIV_ROUND_UP(maxBatchedTokens, r) + maxBatch + 2`,均由调用方预留 headroom(`csrc/runtime.cpp` 的 `XRuntime::PrepareAttn` 的 `_compressorSlotBufs` 分配段);
- **零写**:`total == 0` 时 `nLines == 0`,grid-stride 无迭代,out 完全不动(单测 `test_zero_total`);
- **垫行块表**:`btStride` 按元素计,`stride[0] > shape[1]` 的 pitched 视图只读有效列(单测 `test_padded_block_table_stride`);
- **哨兵外行为**:`outSlots[total:]` 未定义,调用方不得依赖。

### 生产侧集成

`csrc/runtime.cpp` 的 `XRuntime::PrepareAttn`(`XMODEL_ATTN_CXA` 分支):门控为数据驱动——compress/indexer 行的 python slot 条目为空而块表在场即派生源(V4 的行由 python 喂入、非空,被跳过);plane 取 `CXA_INDEXER_K` / `CXA_COMPRESS_KV`,`storageBs = blockSizes[plane] / r`;按 `(bt ptr, ratio, storageBs)` 去重,同源 layer 只发一次 kernel、共享同一 buffer(buffer 按 `(row, plane)` 行主序编号 `row*2 + planeIdx`,容量按该行 ratio 上界预留);host 以 `cachedLensCpu`/`lensCpu` 现算 `nTotalBlocks` 供 buffer `View` 与 launch 门控(`nTotalBlocks > 0` 才发)。

### 片上缓冲分配与占用汇总(AIV UB)

该核是**零片上缓冲**的标量核:无 `Init`/`InitBuffer`、无任何 TPosition 缓冲变量,全部访存为 `__gm__` 裸指针标量读写直达 GM(`csrc/kernels/compressor_slot.h` 的 `compressor_slot_impl`),不涉及乒乓与事件族。因此 UB 表无缓冲变量行,占用为 0。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| (无缓冲变量) | — | — | —(无事件族) | — | 0 |
| **合计** | | | | | **0** |

**占用汇总**(各表占用列之和 vs 硬件容量;`UB_SIZE` 定义见 `csrc/kernels/kernel_param.h`):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(910B/dav C220,`UB_SIZE` = 196608 B) | 192 KB | 0 | 0% |
| UB(3510/C310,`UB_SIZE` = 253952 B) | 248 KB | 0 | 0% |

要点:

- **零占用是设计使然**:64B 行所有权模型要求按行标量直写 GM——若先搬入 UB 再批量写回,跨 program 共享 64B 行的并发写即丢更新(见「任务分解」),标量 GM 直写是正确性前提;
- **无容量断言**:片上无峰值,总足迹 = `total * 4B` 的 GM 读写;`batch <= 1024` 只影响每 program 的 O(batch) 前缀重扫(标量读次数),不产生片上存储压力;
- **无流水线/事件开销**:任何 SetFlag/WaitFlag/CrossCore 均不存在,launch floor 即该核的主要成本来源。
