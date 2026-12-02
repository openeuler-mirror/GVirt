# gather_sparse_kv_cache

## 功能概述

以下先说明 BF16 路径；SFA-C8 的缓存展开见下文。

DSA(Dual Sparse Attention)长序列路径的 KV 收集算子,支持 **decode(query 长度 1)与 small prefill(query 长度 > 1,非仅 decode)**:按 indexer 给出的每 query token top-k token 下标(`topkIndices`),把 paged(分页)cache 中的 `kCache`(kvLoraRank)与 `peCache`(ropeHeadDim)收集到每 query token 连续的 dense cache 中,供 mla_v2 / cxa 的 dense 模式连续读取。每个 query token 拥有独立的 dense cache 行(`indexTopK` 槽位),总输出行数 = `sum(queryLens)`(`total_query_len`)。本质上是一次 `dense[q, i] = paged[blockTable[b][tok/bs]*stride + (tok%bs)*dim]` 的双通道 gather(stride 为 paged cache 的 dim-0 跨度,dim 为该通道的向量宽),host 侧要求 `kvHeads == 1`(`XliteOpGatherSparseKVCache`,`csrc/op.cpp`)。

每 query token 行按候选 token 数 `numCandidates = (cachedLens[b] + q_idx + 1) / compressRatio` 分两类(+1 即该 query token 自身的 KV,`q_idx` 为该 token 在 batch 内的位置):

- **dense 行**(`numCandidates <= topK`):top-k 结果必然是 `[0, pos]` 全前缀接无效槽位,因此 slot `i` 直接映射 token `i`(恒等模板),**不读 `topkIndices`**(该行的 topk_indices 为 dummy 值);有效前缀之外的输出槽位不写。
- **sparse 行**(`numCandidates > topK`):读 `topkIndices`,**下标顺序任意**(升序 = `indexer_topk` 契约、降序 = 旧契约、乱序均可),kernel 运行时检测连续段。

`compressRatio` 控制候选 token 的统计粒度(`>= 1`,kernel 前置条件,见下):`numCandidates = (cachedLens[b] + q_idx + 1) / compressRatio`。默认 1,即按原始 token 收集(MLA 场景);cxa 的 dense 模式以实际压缩比调用本算子收集压缩 KV(`CXA`,`csrc/_C.cpp`)。旧实现中 `compressRatio == 0` 表示按原始 token 统计的特殊取值已移除(cxa 传 0 表示不压缩,走 sparse 路径,此时不会调用本算子;若强行传 0 到本算子,设备侧除零,release 构建的断言被 `-DNDEBUG` 编译掉、无保护)。

同族变体:`csrc/kernels/gather_sparse_kv_cache_per_query.h` 的 `gather_sparse_kv_cache_per_query` 为 DSA-CP 每 query Top-K 收集的内循环(一个 query 的全部 heads 共享一行 dense cache,任务按 query×topK chunk 分核,稠密行同样走恒等模板短路);由 [dsa_cp](dsa_cp.md) 的 `dsa_cp_gather_mla` host 组装调用,无独立 Python 入口。主内核 `gather_sparse_kv_cache`(BF16/nope/C8 各入口)与其内的 `dequant_c8_rows` 已完成 CCE→AscendC 迁移(路线 A,见文末「AscendC 迁移说明(主内核)」);per_query 变体于上一轮迁移(见文末「AscendC 迁移说明(per_query 变体)」)。

## 输入输出参数

Python 侧调用(`tests/kernels/gather_sparse_kv_cache.py`):

```python
gather_sparse_kv_cache(
    rt,
    k_cache,
    pe_cache,
    block_tables,
    topk_indices,
    query_start_loc,
    query_lens,
    cached_lens,
    k_dense,
    pe_dense,
    batch,
    index_topk,
    BLOCK_SIZE,
    kv_lora_rank,
    rope_head_dim,
    kv_heads=1,
    compress_ratio=1,
    burst_copy_size=16 * 1024,
)
```

Python 绑定 `gather_sparse_kv_cache`(`csrc/_C.cpp`)→ `GatherSparseKVCache`(`csrc/_C.cpp`)→ `XliteOpGatherSparseKVCache`(`csrc/op.cpp`)。kernel 签名(`csrc/kernels/gather_sparse_kv_cache.h` 的 `GATHER_SPARSE_KV_CACHE_FUNC_DEFINE`):

```cpp
gather_sparse_kv_cache_<dtype>(kCache, peCache, blockTables, topkIndices, queryStartLoc,
                               queryLens, cachedLens, kDenseCache, peDenseCache, batch,
                               topK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim,
                               kCacheStride = 0, peCacheStride = 0, compressRatio = 1,
                               burstCopySize = GM_UB_BURST_SIZE)
```

`queryStartLoc`/`queryLens` 让 kernel 支持变长 query(decode + small prefill):`queryStart = queryStartLoc[b]` 为该 batch 在扁平 query-token 轴的起点,`queryLen = queryLens[b]` 为该 batch 的 query token 数,kernel 对该 batch 的 `queryLen * ceil(topK/32)` 个 32-槽 chunk 逐个处理。

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| kCache | 输入 | `[numBlocks, blockSize, kvHeads, kvLoraRank]` | BF16 | paged K cache(MLA 为 latent K,压缩 KV 为压缩 K);单 PE 通道时可传空 |
| peCache | 输入 | `[numBlocks, blockSize, kvHeads, ropeHeadDim]` | BF16 | paged PE / RoPE K cache;cxa dense 模式内部调用时传空 |
| blockTables | 输入 | `[rows >= batch, blockTableStride]` | INT32 | 2-D 逻辑块 → 物理块映射表(1-D 表视作单行);持久化缓冲,行跨度为分配跨度 `blockTables.stride[0]`,仅每行 lens/topk 推导的有效前缀被读取 |
| topkIndices | 输入 | `[total_query_len, indexTopK]` | INT32 | 每 query token 的 top-k token 下标(token 级);**顺序任意**(升序/降序/乱序均可),dense 行不被读取(dummy 值) |
| queryStartLoc | 输入 | `[batch]` | INT32 | 每 batch 在扁平 query-token 轴的起点(`lens` 的前缀和) |
| queryLens | 输入 | `[batch]` | INT32 | 每 batch 的 query token 数;decode 全 1,small prefill > 1。dense cache 共 `sum(queryLens) = total_query_len` 行 |
| cachedLens | 输入 | `[batch]` | INT32 | 每 batch 已缓存长度;`numCandidates = (cachedLens[b]+q_idx+1)/compressRatio` 决定该 query token 的有效槽位数 |
| kDenseCache | 输出 | `[total_query_len, indexTopK, kvHeads, kvLoraRank]` | BF16 | 收集后的连续 K(零初始化,槽位 ≥ min(numCandidates, topK) 不写) |
| peDenseCache | 输出 | `[total_query_len, indexTopK, kvHeads, ropeHeadDim]` | BF16 | 收集后的连续 PE / RoPE K;cxa dense 模式内部调用时传空 |
| seqNum(batch) | 标量 | - | uint32 | batch 数 |
| indexTopK | 标量 | - | uint32 | 每 query token 收集的 token 数上限,`> 0`(kernel 前置条件;kernel 内形参名为 `topK`,host/Python 侧称 `indexTopK`/`index_topk`);kernel 按 32 槽位分 chunk,任意正值均可。`2048`(`MAX_TOPK_NUM`,`csrc/kernels/kernel_param.h`)是上游 `indexer_topk` 的约定上限,本算子不作限制;测试覆盖 1/16/100/512/2048 |
| blockSize | 标量 | - | uint32 | KV cache 块大小(128);须为 `CNT_ONE_LOOP=32` 的倍数(kernel 前置条件) |
| blockTableStride | 标量 | - | uint32 | blockTables 的行跨度(元素数),host 取 `blockTables.stride[0]`,仅用于行寻址;gather 范围由 topkIndices/topK 约束 |
| kvLoraRank / ropeHeadDim | 标量 | - | uint32 | 两通道向量宽,均须为 16 的倍数(每 token 字节 32B 对齐)且不超出 kernel 的 UB 容量(kernel 前置条件);kernel 要求第一通道不小于第二,host 保证:两通道都在且 `kvLoraRank < ropeHeadDim` 时换位传入,单通道时活动通道作第一通道 |
| kvHeads | 标量 | - | uint32 | KV 头数;host 限制 `kvHeads == 1`(`XliteOpGatherSparseKVCache`)。cache 的 dim-2 即 kvHeads |
| kCacheStride / peCacheStride | 标量 | - | uint32 | 两通道 paged cache 的 dim-0 跨度(元素数),块基址 = 物理块号 × 跨度;连续时等于 blockSize×kvLoraRank / blockSize×ropeHeadDim,非连续时由宿主传入真实跨距。跨距随通道一同换位;nope 变体仅第一跨距有效,第二跨距传 0 |
| compressRatio | 标量 | - | uint32 | 压缩比,`>= 1`(kernel 前置条件);默认 1。cxa dense 模式内部传入实际压缩比 |
| burstCopySize | 标量 | - | uint32 | burst 拷入大小上限(字节),`GM_UB_BURST_SIZE` 的运行时替代,只能收紧、不能放大;详见下文 |

任务粒度:每个 batch 的任务数 = `queryLens[b] * ceil(indexTopK / CNT_ONE_LOOP=32)`(decode 时 queryLen=1,退化为旧的 `seqNum * ceil(indexTopK/32)`),每任务处理一个 query token 的 32 个连续 top-k 槽位;launch grid 为 `min(aivNum, batch * ceil(indexTopK/32))`,kernel 内 `validIdx % GetBlockNum() != GetBlockIdx()` grid-stride 分配(变长 query 时总任务可能超过 grid 大小,grid-stride 循环覆盖)。

## 支持的数据类型

SFA-C8 输入为分别连续存放的 INT8 `kCache[numBlocks, blockSize, 1, kvLoraRank]`、BF16 `peCache[numBlocks, blockSize, 1, ropeHeadDim]` 和 FP32 `kScaleCache[numBlocks, blockSize, 1, kvLoraRank/128]`，输出仍为连续的 BF16 latent 和 PE。`kvLoraRank` 为正且是 128 的整数倍，`ropeHeadDim` 为正且 BF16 字节数按 32 字节对齐。实例化入口为 `gather_sparse_kv_and_dequant_int8_t.cpp`；仅支持 `compressRatio=1`。

| dtype | 实例化文件 | kernel 符号 |
|---|---|---|
| bfloat16_t | `csrc/kernels/gather_sparse_kv_cache_bfloat16_t.cpp` | `gather_sparse_kv_cache_bfloat16_t`(双通道) |
| bfloat16_t | `csrc/kernels/gather_sparse_kv_cache_nope_bfloat16_t.cpp` | `gather_sparse_kv_cache_nope_bfloat16_t`(单通道,nope 变体) |

BF16 分支的 kernel 在 `#ifdef __DAV_C220_VEC__` 下,非向量核平台为空实现。仅在向量核上 launch。通道选择(host,`XliteOpGatherSparseKVCache`):两通道指针均为空时直接返回;任一通道为空时 launch nope 变体(`XLITE_GATHER_SPARSE_KV_CACHE_NOPE` 编译期裁掉 PE 通道,活动通道作第一通道);两通道都在时若 `kvLoraRank < ropeHeadDim` 则换位调用双通道 kernel。

**前置条件**:kernel 的设备端断言在 debug 构建中覆盖 `compressRatio >= 1`、`indexTopK > 0`、`blockSize % 32 == 0`、通道宽为 16 的倍数、2 份轮转缓冲加 cachedLens 窗口不超 192KB UB(C220;3510 的 UB 更宽但 kernel 为空实现,该界保守);release 构建中断言被 `-DNDEBUG` 编译掉,前置条件由调用方保证。host 侧仅检查 `kvHeads == 1`、BF16,以及通道输入 cache 与输出 dense cache 的空置状态一致(否则会在设备上写空指针或留下从未写入却被消费的输出)。`CNT_ONE_LOOP` 与 `GATHER_SPARSE_KV_CACHE_BUF_NUM` 定义于 `csrc/kernels/kernel_param.h`。

## 实现原理

### SFA-C8

`csrc/kernels/gather_sparse_kv_and_dequant_int8_t.cpp` 实例化 C8 内核入口，调用 `csrc/kernels/gather_sparse_kv_cache.h` 中的 `gather_sparse_kv_cache<int8_t, bfloat16_t>`，与 BF16 共用请求遍历、索引到物理页的映射和输出写回；反量化和同步仍按类型区分。C8 每个 AIV 任务最多处理 16 个 token，批量读取索引后，共用 BF16 的升降序连续段识别，分别搬入 INT8 K、BF16 PE 和 FP32 scale；降序段按升序落位。scale 由末尾可选参数 `k_scale_cache` 传入，GM 中每行 `kvLoraRank/128` 个 FP32 值，在 UB 中按 32 字节补齐行距。按组恢复 `BF16(INT8 × scale)`，合并整组的类型转换和 latent、PE 写回。两套 UB 缓冲交替使用，重叠相邻组的搬运与计算。MTE2→V/S 后计算，V→MTE3 后写出，同一套缓冲写回结束才复用。K/PE 使用连续 DMA，scale 使用多行 DMA；每次 burst 的 token 数按 INT8 K 每 token 的字节数计算。分组大小保持 16，维度还须满足 UB 容量和向量 repeat 上限，不自动缩小分组。

Decode 根据 `topkIndices` 收集所选 token，query 长度默认为 1。稀疏行要求索引位于当前 query 的可见范围内；超过有效长度的输出尾部不写。对普通/Flash MLA 的完整展开路径，host 通过内部可选参数传入 `queryLens` 和空索引，按逻辑 token 顺序恢复当前各请求的连续缓存；MLA 连续读取并保留 Top-K 选择，不生成新页表。临时缓存由 Runtime 内存池管理，不作为跨层、跨步的 BF16 副本保留。

### BF16

纯 AIV kernel,grid-stride 分配。每任务(32 个槽位)流水四步,`GATHER_SPARSE_KV_CACHE_BUF_NUM=2` 份轮转缓冲(`kBufs/peBufs/topks` 各 2 份)重叠相邻 chunk 之间的 GM 访问:

1. **载入下标**:sparse 行把 32 个 `topkIndices` 拷入 UB 当前轮转槽,MTE2 完成后通知标量核(EVENT_ID0..1 按缓冲编号);dense 行跳过(恒等模板无需下标)。
2. **地址计算(标量核)**:对每个 token 求 `physBlock[i] = blockTable[tok/blockSize]`、`physInBlockOffset[i] = tok % blockSize`(blockTable 为 GM 指针,逐元素标量读,DCache 摊薄重复块);dense 行直接 `blk = blockTable[offsetInBatch/blockSize]`、`base = offsetInBatch % blockSize`、`physInBlockOffset[i] = base + i`(`blockSize % CNT_ONE_LOOP == 0` 保证整个 chunk 落在同一物理块)。
3. **burst 拷入(GM→UB,组段)**:在 slot `i` 处比较 slot `i+1` 判定方向(`+1` 升序段、`-1` 降序段、否则单 token),向后延伸:同物理块、同方向等差、且段长 < `burstCopyCnt`。一次 burst 只取该段的 token 区间(升序内存序),源地址 = `blk × 该通道 cache 的 dim-0 跨度 + srcTok × 通道宽`(blk 为物理块号,srcTok 为块内 token 偏移),降序段取 `[blkOffset+1-iBurst, blkOffset]`,落位后自然为升序——**消费方(mla_v2/cxa dense)对收集结果按集合语义做注意力,槽位成员正确即可,次序无关**。段内约束:不跨物理块(构造保证)、不跨 chunk(`i+iBurst < cnt`)、不超 `burstCopyCnt`(超长逻辑段拆成多次 burst);无 UB→UB 搬运,未选中的 cache 不读 GM。burst 计数按第一通道(K,per-token 更大)推导,K 与 PE 的 burst 覆盖同一 token 段。
4. **整段拷出(UB→GM)**:整个 chunk 一次连续写出 `cnt * perKBytes`(PE 同理;迁移后经共享 `CopyUbufToGmAligned` 分派,32B 整倍走 `DataCopy` count 形态、否则 `DataCopyPad` 字节粒度,字节语义与迁移前一致)——随机访存收敛为"读侧多段 burst、写侧整段连续"。

**burst 计数推导**:`burstSize = MIN(MIN(burstCopySize, GM_UB_BURST_SIZE=16KB), GM_UB_BURST_SIZE_TILING=8KB)`,`burstCopyCnt = CLAMP(burstSize / perKBytes, 1, MIN(CNT_ONE_LOOP, blockSize))`。`GM_UB_BURST_SIZE_TILING`(定义于 `csrc/kernels/gather_sparse_kv_cache.h`)是拷入的编译期最优值:每次 burst 只取被选中的 token,burst 也要足够小,以便与其它轮转缓冲上正在进行的拷出交错(单次过大拷入会独占 GM 带宽、阻塞拷出)。运行时 `burstCopySize` 只能收紧:glm5(kvLoraRank=512,BF16,perKBytes=1024)默认 16KB 被 TILING 压到 8KB,即每 burst 8 token;`burstCopySize <= perKBytes`(如 512)时 `burstCopyCnt == 1`,退化为逐 token 拷入——dense 行亦然,与移除 burst 窗口前的实现完全一致。

**有效长度裁剪**:`cnt = min(32, min(numCandidates, topK) - offsetInTopk)`(`offsetInTopk` 为该 query token 在 dense cache 行内的 32-槽 chunk 偏移),`cnt <= 0` 的整 chunk(纯 dummy 槽位)直接跳过,输出尾部保持零初始化(测试按"槽位 ≥ 有效数不写"整张断言);批切换时从 GM 重新读该 batch 的 `queryStartLoc`/`queryLens`/`cachedLens` 并重算 `numCandidates`。三批元数据(queryStartLoc/queryLens/cachedLens)分窗 staging:窗口装满当前处理批次的长度(`maxBatchSize = (UB_SIZE - off) / 4`,按 UB 余量自适应),窗口耗尽才回 GM 续载(EVENT_ID4 同步)。

**UB 布局**:2 份 `kBufs`(每份 `ROUND_UP(32*perKBytes, 32B)`)+ 2 份 `peBufs` + 2 份 `topks`(32×uint32)+ queryStartLoc/queryLens/cachedLens 三批元数据窗口,总占用须在 192KB UB 内(kernel 断言仅 debug 构建生效);glm5 形状下数据及索引缓冲约 74KB(不含元数据窗口)。

**流水同步**:事件按缓冲编号配对——`(S, MTE2)`/`(MTE2, S)` EVENT_ID0..1 管理 `topks[b]` 的可用/释放,`(MTE2, MTE3)`/`(MTE3, MTE2)` EVENT_ID0..1 管理数据缓冲 `kBufs[b]/peBufs[b]` 的写完/复用,queryStartLoc/queryLens/cachedLens 三批元数据 staging 共用 EVENT_ID4(同批一次拷入);行间 `curr = (curr + 1) % GATHER_SPARSE_KV_CACHE_BUF_NUM` 轮转,chunk `i` 的拷入与 chunk `i-1` 的拷出重叠。kernel 结束前 drain 全部 2 个缓冲的 MTE2 事件。

**在模型中的位置**:decode + DSA 且序列较长时(阈值 `XLITE_MLA_DENSE_THRESHOLD`,`csrc/model.cpp`),先本算子收集 dense cache,再以 `dense=True` 调 mla_v2;短序列或无 DSA 时直接走 paged mla_v2,不需要本算子。本算子自身支持 decode 与 small prefill(变长 query,每 query token 独占一行 dense cache)。cxa 的 dense 模式亦在 binding 层(`CXA`,`csrc/_C.cpp`)内部调用本算子(仅 K 通道,peCache 传空,走 nope 变体),把压缩 KV 的 top-k token 收集成连续 dense cache 后再进 cxa kernel。

### 片上缓冲分配与占用汇总(AIV UB)

`csrc/kernels/gather_sparse_kv_cache.h` 的 `gather_sparse_kv_cache` 在 kernel 主体内以 `off` 偏移累进排布:先 `GATHER_SPARSE_KV_CACHE_BUF_NUM=2` 份轮转的数据/下标缓冲(C8 路径每组前含反量化暂存并按 `UB_BANKGROUP_ROW_SIZE=512B` 对齐),再把剩余空间三等分给 queryStartLoc/queryLens/cachedLens 三批元数据窗口,窗口耗尽才回 GM 续载。本算子为纯向量核,仅使用 UB,硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`)。dtype 记法:`Dtype` 为 paged cache 的 GM 元素类型(BF16 路径为 `bfloat16_t`,C8 路径为 `int8_t`),`OutDtype` 为 UB 数据缓冲与输出类型(C8 路径实例化为 `bfloat16_t`);`tokensPerTask` 为每任务槽位数,BF16 取 `GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP=32`、C8 取 `GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP=16`(均定义于 `csrc/kernels/kernel_param.h`)。典型配置取 glm5:kvLoraRank=512、ropeHeadDim=64、blockSize=128(`tests/kernels/gather_sparse_kv_cache.py`),两条 dtype 路径同取该形状,占用差异仅来自路径。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | BF16 双通道占用(B) | C8 占用(B) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputBuf`(仅 C8) | (16, 512) int8 + 每 token scale 行(groupNum=4 个 fp32,行距 32B) | int8/fp32 | 2(事件4/5) | `ROUND_UP(16*kvLoraRank + 16*scaleStride,256B)` = 8704 B | — | 17408 |
| `halfBufs`(仅 C8) | (16, 512) | half | 2(事件4/5) | `16*kvLoraRank*sizeof(half)` = 16384 B | — | 32768 |
| `xBufs`(仅 C8) | (16, 512) | float | 2(事件4/5) | `16*kvLoraRank*sizeof(float)` = 32768 B | — | 65536 |
| `kBufs` | (tokensPerTask, kvLoraRank) = (32, 512)/(16, 512) | OutDtype(bf16) | 2(BF16 事件0/1;C8 与整组共用事件4/5) | `ROUND_UP(tokensPerTask*perKBytes,32B)` = 32768/16384 B | 65536 | 32768 |
| `peBufs` | (32, 64)/(16, 64) | OutDtype(bf16) | 2(同上) | `ROUND_UP(tokensPerTask*perPeBytes,32B)` = 4096/2048 B | 8192 | 4096 |
| `topks` | 32/16 个 uint32 | uint32 | 2(事件0/1;C8 经 V/S 链定序) | `ROUND_UP(tokensPerTask*4,32B)` = 128/64 B | 256 | 128 |
| 第二组 512B 对齐垫片(仅 C8,`UB_BANKGROUP_ROW_SIZE`) | — | — | — | 448 B | — | 448 |
| queryStartLoc/queryLens/cachedLens 三批元数据窗口 | 各 windowBytes/4 = 10216/3616 个 int32 | int32 | 各 1(共用事件4) | `ROUND_DOWN((UB_SIZE-off)/3,32B)` = 40864/14464 B | 122592 | 43392 |
| **合计** | | | | | **196576** | **196544** |

**占用汇总**(vs 硬件容量;字节数):

| 存储级 | 硬件容量 | BF16 双通道占用 | 占比 | C8 占用 | 占比 |
| --- | --- | --- | --- | --- | --- |
| UB(每 AIV) | 192 KB | 196576 B | 99.98% | 196544 B | 99.97% |

要点:

- **UB 被设计成吃满**:BF16 双通道的数据/下标缓冲仅 73984 B(即上文「UB 布局」段的约 74KB)、C8 缓冲组 153152 B,剩余空间被三批元数据窗口三等分吃干,总占用 196576/196544 B(99.98%/99.97%),余量仅 32/64 B——BF16 路径窗口排布后的断言 `off + BLOCK_SIZE <= UB_SIZE` 恰好压线通过;
- BF16 路径的大头是 `kBufs`(2×32768 = 65536 B,占 33%):每任务 32 槽 × perKBytes=1024 B 的 K 通道暂存;C8 路径的大头是反量化暂存(`xBufs` 2×32768 + `halfBufs` 2×16384 + `inputBuf` 2×8704);
- **容量来源是 kernel 断言(仅 debug 构建,release 由调用方保证)**:BF16 `assert(off + BLOCK_SIZE <= UB_SIZE && perKBytes % BLOCK_SIZE == 0 && ...)`、C8 `assert(off + 3 * BLOCK_SIZE <= UB_SIZE)`(在窗口分配前,保证剩余空间够三窗各 ≥1 块);「通道宽为 16 的倍数」的前置条件即 perKBytes/perPeBytes 32B 对齐的来源;
- nope 变体编译期裁掉 PE 通道(`XLITE_GATHER_SPARSE_KV_CACHE_NOPE`),数据/下标缓冲降至 65792 B,窗口相应扩大到 43584 B/窗,总占用同为 196544 B。

## AscendC 迁移说明(主内核;路线 A:保结构换 API)

主内核 `gather_sparse_kv_cache`(BF16 双通道、nope 单通道、C8 三入口共用同一模板)与其文件内 helper `dequant_c8_rows` 已由 CCE 内联 API 迁移到 AscendC 官方 API。迁移保留原函数骨架、UB 字节偏移布局(`off` 自 0 累进、C8 组 512B 对齐、三窗元数据三等分,占用与上文「片上缓冲分配与占用汇总」逐字节一致)、手工流水事件编排(全部 `set_flag`/`wait_flag` 平移为 `SetFlag`/`WaitFlag<HardEvent::A_B>`,事件 ID 与配对不变,S↔MTE2/MTE2↔S/MTE2↔MTE3/MTE3↔MTE2/MTE2↔V/V↔MTE3 全事件面按 int8/非 int8 分支逐一对应)、`__DAV_C220_VEC__` 守卫与 `XXX_FUNC_DEFINE` 入口宏(`#else` 空桩逐字节未动,launch stub 签名不变)。迁移点:

| 迁移点 | AscendC 处理 |
|---|---|
| 10 个 `__gm__` 裸指针形参 | 入口 `GlobalTensor::SetGlobalBuffer` 各绑一次(含 queryStartLoc/queryLens/cachedLens 三窗源与 C8 的 scaleCache;非 C8 实例化下 scaleCache 为空基址绑定、从不解引用),行/段寻址走 `operator[]` 视图;`topkIndices` 按 kernel 内消费语义绑 `uint32_t`(GM 侧为 int32,字节不变) |
| GM/UB 标量读(`blkTbGm[...]`、`queryStartLocUb[...]`、`topks[curr][i]`、dequant 的逐组 scale 标量读) | `GlobalTensor/LocalTensor::GetValue`(`__inout_pipe__(S)` 解引用,与保留的 S↔MTE2 事件编排天然配套;`blockTables` 行视图逐元素读、DCache 摊薄重复块的行为不变) |
| 三窗元数据续载与 K/PE burst 拷入(`CopyGmToUbufAligned`) | r11 起直调共享 helper:字节数 32B 整倍走 count 形态 `DataCopy`(单 burst 块计数,字节等价),否则字节粒度 `DataCopyPad`(..., `DataCopyExtParams`(blockLen 为 uint32 字节,防 `DataCopyParams.blockLen` uint16 截断), `DataCopyPadExtParams<T>()`)——非 32B 分支由 sizeof(T) 编译期选原语(与原 b16/b8 按偶性选原语字节一致,既有备案) |
| `topkIndices` 拷入(原直调 `copy_gm_to_ubuf_align_b16`) | `DataCopyPad(topks[curr], topkIndicesGm[outputOffset], DataCopyExtParams(1, cnt*4, 0,0,0), DataCopyPadExtParams<uint32_t>())`:精确 `cnt * 4` 字节;uint32 绑定落 b32 原语,恰接受 4B 对齐的 GM 源,与原 b16 同字节(对齐原语可表达长度下字节等价) |
| C8 scale 拷入(原直调 `copy_gm_to_ubuf_align_b32` 多 burst) | `DataCopyPad(LocalTensor<float>(scale 行首), scaleCacheGm[slot*groupNum], DataCopyExtParams(iBurst, groupNum*4, 0,0,0), DataCopyPadExtParams<float>())`:字段(blockCount=nBurst、blockLen=lenBurst 字节、gap 全 0)与原实参逐位一致,float 绑定编译期落同一条 b32 原语 |
| 整段拷出(`CopyUbufToGmAligned`) | 同拷入直调共享 helper:count 形态 `DataCopy`(K 为 `cnt*kvLoraRank`、PE 为 `cnt*ropeHeadDim`),非 32B 走 `DataCopyPad` 字节粒度 |
| dequant 的 `vconv_s82f16`(2D 行跨步,src/dstRepStride 为行距、repeat=count) | **Level-0 Cast**(非规范 stride 不得用 Level-2 自动步长):`Cast(halfValues[...], input[...], CAST_NONE, 全掩码, (uint8_t)count, UnaryRepeatParams{1, 1, dstRep, srcRep})`,dav_c220 impl 落回同一条 `vconv_s82f16`,stride 逐参平移 |
| dequant 的 `vmuls(x+off, x+off, s, 2, 1, 1, 8, 8)` | `Muls(x[off], x[off], s, groupSize)`:原 repeat=2 恰覆盖一组 128 个连续 fp32 lane(2×64,规范 stride),count 取 128 的 lane 集合与原指令完全一致,dst==src 原地合法 |
| `pipe_barrier(PIPE_V)` | `PipeBarrier<PIPE_V>()`(dequant 内 4 处,位置不变) |
| `set_atomic_none` | `SetAtomicNone()` |
| `set_mask_norm` + `set_vector_mask` 初始化 | **保留原样**(quant_q_c8 同款保守保留):dequant 内的 `ConvertInput`/`ConvertOutput` 是 kernel_macro.h 共享 helper,发裸 `vconv` 且依赖调用方全局 mask;其余向量计算均为自管 mask 的 Level-2/Level-0 API |
| `block_idx` / `block_num` | `GetBlockIdx()` / `GetBlockNum()` |
| 轮转缓冲裸 `__ubuf__` 指针数组(自 0 累进偏移) | `LocalTensor` 数组三参构造同址绑定(裸整数偏移直接作 addr 实参,不引入 TPipe),每份容量 = 补齐字节数 / 元素大小 |
| `dequant_c8_rows` 的 `__ubuf__` 形参签名 | r11 起入参张量化为 `LocalTensor` 引用(dst/input/halfValues/x 直收调用方的张量视图);其内的 `ConvertInput`/`ConvertOutput` 共享 helper 张量签名直调,Cast/Muls/GetValue 消费同一批视图;迁移期的 CCE 签名壳(`reinterpret_cast` 同址重绑)与调用侧 `kBufsRaw/inputRaw` 裸指针数组均已删除 |

预存在特性(迁移前后行为一致,未顺手修):

- 原 `CopyGmToUbufAligned`/`CopyUbufToGmAligned` 按字节数奇偶在 b16/b8 间选原语、不校验地址对齐;迁移后的非 32B 分支按 sizeof(T) 编译期选原语(int8 恒落 b8、int32 落 b32),偶数字节下字节一致(既有备案)。现网可达形状(kvLoraRank/ropeHeadDim 为 16/128 倍数、C8 host 强制 kvLoraRank%128==0)恒走 32B 整倍分支,该差异不可达;
- C8 scale 多行 `align_b32` 的 dstGap=0 连续 burst 语义不做解释、按原语原样平移(同一原语、同一字段值,行为逐位由构造保证;groupNum*4 非 32B 倍数时逐 token 槽距为 scaleStride 而拷入 burst 连续,该写读布局不自洽的疑点为预存在性质,现网 kvLoraRank∈{128..512} 测试通过基线一致);
- `ConvertInput`/`ConvertOutput` 为 kernel_macro.h 共享 helper（张量签名，模式按 dtype 分派；入口两行 mask 保证其裸 vconv 读到全掩码寄存器）;
- `assert(...)` 仅 debug 构建生效,release 由 host 形参契约保证(与迁移前一致)。

验证:`tests/kernels/gather_sparse_kv_cache.py`(主内核 512+ 场景矩阵:双通道/nope 单通道/换位、变长 query、ratio 1/2、burst 512..16384、topK 1/16/100/512/2048、乱序/恒等块表、pitched cache、44929 行窗口重载、host 拒绝通道空置错配)与 `tests/kernels/gather_sparse_kv_cache_c8.py`(C8 入口:blockSize 16/128、latent_dim 128..512、sequential 模式、变长 query)迁移前基线与迁移后均 PASS、逐场景一致(NPU 实测)。日志:`agent_log_scripts/ascendc_migration/gather_sparse_kv_cache/`。

## AscendC 迁移说明(per_query 变体;路线 A:保结构换 API)

`csrc/kernels/gather_sparse_kv_cache_per_query.h` 的 `gather_sparse_kv_cache_per_query` 已由 CCE 内联 API 迁移到 AscendC 官方 API。**本节仅覆盖该变体**;主内核的 AscendC 迁移说明见上文「AscendC 迁移说明(主内核)」节。迁移保留原函数骨架、UB 字节偏移布局(0 基窗口,两份轮转缓冲 + cachedLens 窗口,占用与上文「UB 布局」一致)、手工流水事件编排(全部 `set_flag`/`wait_flag` 平移为 `SetFlag`/`WaitFlag<HardEvent::A_B>`,事件 ID 与配对不变)、`__DAV_C220_VEC__` 守卫与内核签名(本文件无 `#else` 空桩与入口宏,launch stub 在 `gather_sparse_kv_cache_per_query_bfloat16_t.cpp`,未改动)。本变体特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| 8 个 `__gm__` 裸指针形参 | 入口 `GlobalTensor::SetGlobalBuffer` 各绑一次,行/段寻址走 `operator[]` 视图;`topkIndices` 按 kernel 内消费语义绑 `uint32_t`(GM 侧为 int32,字节不变) |
| GM/UB 标量读(`blkTbGm[...]`、`groupRequestIds[query]`、`topkIndicesUb[curr][i]` 等) | `GlobalTensor/LocalTensor::GetValue`(`__inout_pipe__(S)` 解引用,与保留的 S↔MTE2 事件编排天然配套;`blockTables` 行视图逐元素读、DCache 摊薄重复块的行为不变) |
| `DataCacheCleanAndInvalid` wrapper(kernel_macro.h 裸 2 参 dcci) | 官方 `DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(groupRequestIdsGm[i])`(dav_c220 落同一条 2 参 dcci,地址与模式逐位不变) |
| K/PE burst 拷入(`CopyGmToUbufAligned`) | r11 起直调共享 helper(张量签名,字节参 `iBurst*perKBytes`):`perKBytes/perPeBytes % 32B == 0`(kernel 断言),分派恒走 32B 块计数路径,元素数即同一单 burst,逐字节等价(PE 同理) |
| 整段拷出(`CopyUbufToGmAligned`) | r11 起直调共享 helper(字节参 `outCnt*perKBytes`,恒 32B 整倍走 count 形态),同一条 `copy_ubuf_to_gm` 单 burst(PE 同理) |
| `topkIndices` 拷入(原直调 `copy_gm_to_ubuf_align_b16`) | `DataCopyPad(topkIndicesUb[curr], topkIndicesGm[...], DataCopyExtParams(1, chunkLen*4, 0, 0, 0), DataCopyPadExtParams<uint32_t>())`:blockLen 字节语义、精确 `chunkLen * 4` 字节;uint32 绑定选 b32 原语,恰接受 4B 对齐的 GM 源(`topK*query+offsetInTopk` 为 int32 元素偏移),与原 b16 原语同字节(对齐原语在可表达长度下字节等价,C8 轮 int32 结论的设备实证) |
| cachedLens 窗口续载(`CopyGmToUbufAligned`,字节数运行时可变) | r11 起直调共享 helper:窗口字节数 32B 整倍走 count 形态 `DataCopy`,否则 `DataCopyPad`(Ext 形态 blockLen 为 uint32,防 >65535 B 窗口的 `DataCopyParams.blockLen` uint16 截断) |
| padding 清零(`vector_dup(dst, Dtype(0), rep, 1, 1, 8, 0)`) | `Duplicate(dst, Dtype(0), kHeadBytesPad/sizeof(Dtype))`:count = 原 repeat 包络(rep × 256B;`perKBytes % 32B` 使 `kHeadBytesPad % 256B == 0`,包络恒精确、无尾残留 lane) |
| `set_atomic_none` + `set_mask_norm` + `set_vector_mask` 初始化 | `SetAtomicNone()`;mask 两行 r11 起恢复保留(前序内核可能把共享 mask 寄存器留在 count-mode/部分掩码状态且不自恢复;本变体向量计算虽仅 Level-2 `Duplicate` 自管 mask,与主内核同款保守保留) |
| `block_idx` / `block_num` | `GetBlockIdx()` / `GetBlockNum()` |
| 轮转缓冲裸 `__ubuf__` 指针数组(自 0 累进偏移) | `LocalTensor` 数组三参构造同址绑定(裸整数偏移直接作 addr 实参,不引入 TPipe),每份容量 = 补齐字节数 / 元素大小 |

预存在特性(迁移前后行为一致或差异已备案,未顺手修):

- 稀疏行在 host 强制 `topK % 128 == 0` 下 `chunkLen` 恒为 32,`topkIndices` 拷入与整块拷出恒走对齐分支;`topK % 32 != 0` 的部分尾 chunk 分支为 kernel 通用性保留,当前 dsa_cp host 契约下不可达;
- `vector_dup` 的 repeat 实参为 uint8:`kvLoraRank >= 1024`(BF16 下 repeat >= 256)时清零量截断的预存在缺陷随 Level-2 迁移消除(`Duplicate` count 为 int32 不截断);现网唯一调用方 dsa_cp 为 GLM5 形状(kvLoraRank=512,repeat=128,PE 侧 16),不受影响,测试覆盖形状迁移前后逐位一致;
- cachedLens 窗口续载分支(EVENT_ID4)需 `groupLen` 超过窗口容量(glm5 形状下 30656 行)才可达,而 `groupLen <= 2 * aicNum`,现网不可达,仅作 UB 余量自适应的防御路径平移保留;
- `assert(off + BLOCK_SIZE <= UB_SIZE && ...)` 仅 debug 构建生效,release 由 host 形参契约保证(与主内核一致)。

验证:`tests/kernels/test_mla.py` 的 `test_dsa_cp_gather_mla` 是唯一直接触达本变体的测试(`dsa_cp_gather_mla` 12 场景:dense 恒等模板短行、sparse 升/降序/乱序 burst 合段、`chunkLen < 32` 的 padding 清零、topK 128/2048 分块、多组轮转与请求边界、pitched cache 步距与 pitched blockTables),迁移前基线与迁移后均 PASS(NPU 实测,两份日志除时间戳告警外逐行一致);`tests/kernels/gather_sparse_kv_cache.py`(主内核家族 512 场景,本变体不触达)迁移前后均 PASS 作回归对照。日志:`agent_log_scripts/ascendc_migration/gather_sparse_kv_cache_per_query/`。
