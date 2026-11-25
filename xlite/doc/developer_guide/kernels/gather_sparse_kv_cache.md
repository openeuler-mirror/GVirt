# gather_sparse_kv_cache

## 功能概述

以下先说明 BF16 路径；SFA-C8 的缓存展开见下文。

DSA(Dual Sparse Attention)长序列路径的 KV 收集算子,支持 **decode(query 长度 1)与 small prefill(query 长度 > 1,非仅 decode)**:按 indexer 给出的每 query token top-k token 下标(`topkIndices`),把 paged(分页)cache 中的 `kCache`(kvLoraRank)与 `peCache`(ropeHeadDim)收集到每 query token 连续的 dense cache 中,供 mla_v2 / cxa 的 dense 模式连续读取。每个 query token 拥有独立的 dense cache 行(`indexTopK` 槽位),总输出行数 = `sum(queryLens)`(`total_query_len`)。本质上是一次 `dense[q, i] = paged[blockTable[b][tok/bs]*stride + (tok%bs)*dim]` 的双通道 gather(stride 为 paged cache 的 dim-0 跨度,dim 为该通道的向量宽),host 侧要求 `kvHeads == 1`(`XliteOpGatherSparseKVCache`,`csrc/op.cpp`)。

每 query token 行按候选 token 数 `numCandidates = (cachedLens[b] + q_idx + 1) / compressRatio` 分两类(+1 即该 query token 自身的 KV,`q_idx` 为该 token 在 batch 内的位置):

- **dense 行**(`numCandidates <= topK`):top-k 结果必然是 `[0, pos]` 全前缀接无效槽位,因此 slot `i` 直接映射 token `i`(恒等模板),**不读 `topkIndices`**(该行的 topk_indices 为 dummy 值);有效前缀之外的输出槽位不写。
- **sparse 行**(`numCandidates > topK`):读 `topkIndices`,**下标顺序任意**(升序 = `indexer_topk` 契约、降序 = 旧契约、乱序均可),kernel 运行时检测连续段。

`compressRatio` 控制候选 token 的统计粒度(`>= 1`,kernel 前置条件,见下):`numCandidates = (cachedLens[b] + q_idx + 1) / compressRatio`。默认 1,即按原始 token 收集(MLA 场景);cxa 的 dense 模式以实际压缩比调用本算子收集压缩 KV(`CXA`,`csrc/_C.cpp`)。旧实现中 `compressRatio == 0` 表示按原始 token 统计的特殊取值已移除(cxa 传 0 表示不压缩,走 sparse 路径,此时不会调用本算子;若强行传 0 到本算子,设备侧除零,release 构建的断言被 `-DNDEBUG` 编译掉、无保护)。

同族变体:`csrc/kernels/gather_sparse_kv_cache_per_query.h` 的 `gather_sparse_kv_cache_per_query` 为 DSA-CP 每 query Top-K 收集的内循环(一个 query 的全部 heads 共享一行 dense cache,任务按 query×topK chunk 分核,稠密行同样走恒等模板短路);由 [dsa_cp](dsa_cp.md) 的 `dsa_cp_gather_mla` host 组装调用,无独立 Python 入口。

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
| kvLoraRank / ropeHeadDim | 标量 | - | uint32 | 两通道向量宽,均须为 16 的倍数(每 token 字节 32B 对齐)且不超出 kernel 的 UB 容量(kernel 前置条件);kernel 要求第一通道不小于第二,host 保证:两通道都在且 `kvLoraRank < ropeHeadDim` 时换位传入,单通道时活动通道作第一通道;融合 gather_mla_v2 路径不换位,`XliteOpGatherMLAV2` 以 host 校验直接拒绝 `kvLoraRank < ropeHeadDim`(设备 assert 在 release 构建会被裁剪) |
| kvHeads | 标量 | - | uint32 | KV 头数;host 限制 `kvHeads == 1`(`XliteOpGatherSparseKVCache`)。cache 的 dim-2 即 kvHeads |
| kCacheStride / peCacheStride | 标量 | - | uint32 | 两通道 paged cache 的 dim-0 跨度(元素数),块基址 = 物理块号 × 跨度;连续时等于 blockSize×kvLoraRank / blockSize×ropeHeadDim,非连续时由宿主传入真实跨距。跨距随通道一同换位;nope 变体仅第一跨距有效,第二跨距传 0 |
| compressRatio | 标量 | - | uint32 | 压缩比,`>= 1`(kernel 前置条件);默认 1。cxa dense 模式内部传入实际压缩比 |
| burstCopySize | 标量 | - | uint32 | burst 拷入大小上限(字节),`GM_UB_BURST_SIZE` 的运行时替代,只能收紧、不能放大;详见下文 |

任务粒度:每个 batch 的 tile 数 = `queryLens[b] * ceil(indexTopK / CNT_ONE_LOOP=32)`(decode 时 queryLen=1,退化为旧的 `seqNum * ceil(indexTopK/32)`),每 tile 处理一个 query token 的 32 个连续 top-k 槽位;launch grid 为 `min(aivNum, batch * ceil(indexTopK/32))`(host 侧)。kernel 内为 dequant.h 式 grid-stride 分发:总 tile 数由 `TaskTilesInit` 扫 GM lens 求和,`Run` 以 `for (idx = GetBlockIdx(); idx < tiles; idx += GetBlockNum())` 逐 tile 调 `RunTileByIdx`,后者用单调 cursor 把线性 idx 定位到 (batch, query token, chunk) 三元组。tile 写不相交(每 tile 独占 distinct (query token, topk offset) 输出区间),核间划分方式不影响输出。

## 支持的数据类型

SFA-C8 输入为分别连续存放的 INT8 `kCache[numBlocks, blockSize, 1, kvLoraRank]`、BF16 `peCache[numBlocks, blockSize, 1, ropeHeadDim]` 和 FP32 `kScaleCache[numBlocks, blockSize, 1, kvLoraRank/128]`，输出仍为连续的 BF16 latent 和 PE。`kvLoraRank` 为正且是 128 的整数倍，`ropeHeadDim` 为正且 BF16 字节数按 32 字节对齐。实例化入口为 `gather_sparse_kv_and_dequant_int8_t.cpp`；仅支持 `compressRatio=1`。

| dtype | 实例化文件 | kernel 符号 |
|---|---|---|
| bfloat16_t | `csrc/kernels/gather_sparse_kv_cache_bfloat16_t.cpp` | `gather_sparse_kv_cache_bfloat16_t`(双通道) |
| bfloat16_t | `csrc/kernels/gather_sparse_kv_cache_nope_bfloat16_t.cpp` | `gather_sparse_kv_cache_nope_bfloat16_t`(单通道,nope 变体) |

BF16 分支的 kernel 在 `#ifdef __DAV_C220_VEC__` 下,非向量核平台为空实现。仅在向量核上 launch。通道选择(host,`XliteOpGatherSparseKVCache`):两通道指针均为空时直接返回;任一通道为空时 launch nope 变体(`XLITE_GATHER_SPARSE_KV_CACHE_NOPE` 编译期裁掉 PE 通道,活动通道作第一通道);两通道都在时若 `kvLoraRank < ropeHeadDim` 则换位调用双通道 kernel。

**前置条件**:kernel 的设备端断言在 debug 构建中覆盖 `compressRatio >= 1`、`indexTopK > 0`、`blockSize % 32 == 0`、通道宽为 16 的倍数、2 份轮转缓冲加 cachedLens 窗口不超 192KB UB(C220;3510 的 UB 更宽但 kernel 为空实现,该界保守);release 构建中断言被 `-DNDEBUG` 编译掉,前置条件由调用方保证。host 侧仅检查 `kvHeads == 1`、BF16,以及通道输入 cache 与输出 dense cache 的空置状态一致(否则会在设备上写空指针或留下从未写入却被消费的输出)。`CNT_ONE_LOOP` 与 `GATHER_SPARSE_KV_CACHE_BUF_NUM` 定义于 `csrc/kernels/kernel_param.h`。

## 实现原理

纯 AIV kernel。kernel 为 dequant.h 式类结构(`GatherSparseKVCache`):`Init` 做纯形状 setup(set_* 模式 + UB 布局 + burst 常量,尾参 `isFused` 选择融合模式),`SetFlags`/`WaitFlags` 按模式预 arm/drain 管道 flag(standalone:EVENT_ID0 × 2 缓冲;融合:EVENT_ID6/7 × 2 槽),`TaskTilesInit`(单签名,按 `Init` 置位的 `isFused` 分支)绑定 GM 指针:standalone 分支另绑 lens 并扫 GM lens 数 tile,fused 分支只绑收集源/宿、跳过计数(lens/batch 形参传入但不用,见下文融合路径)。`RunTileByIdx` 解码线性 tile 索引(空 tile 早退),`Run` 串起 grid-stride 主循环。chunk 原子统一为私有 `RunChunk`(standalone `RunTile` 与融合 `RunRow` 共用,路径差异——槽位缓冲 + flag 通道、rowBase——全部参数化)。BF16 路径的每 tile 流水四步与轮转缓冲见下文 `### BF16`;C8(INT8 K + FP32 scale 反量化)变体见 `### SFA-C8`。

### SFA-C8

`csrc/kernels/gather_sparse_kv_and_dequant_int8_t.cpp` 实例化 C8 内核入口，调用 `csrc/kernels/gather_sparse_kv_cache.h` 中的 `gather_sparse_kv_cache<int8_t, bfloat16_t>`，与 BF16 共用请求遍历、索引到物理页的映射和输出写回；反量化和同步仍按类型区分。C8 每个 AIV 任务最多处理 16 个 token，批量读取索引后，共用 BF16 的升降序连续段识别，分别搬入 INT8 K、BF16 PE 和 FP32 scale；降序段按升序落位。scale 由末尾可选参数 `k_scale_cache` 传入，GM 中每行 `kvLoraRank/128` 个 FP32 值，在 UB 中按 32 字节补齐行距。按组恢复 `BF16(INT8 × scale)`，合并整组的类型转换和 latent、PE 写回。两套 UB 缓冲交替使用，重叠相邻组的搬运与计算。MTE2→V/S 后计算，V→MTE3 后写出，同一套缓冲写回结束才复用。K/PE 使用连续 DMA，scale 使用多行 DMA；每次 burst 的 token 数按 INT8 K 每 token 的字节数计算。分组大小保持 16，维度还须满足 UB 容量和向量 repeat 上限，不自动缩小分组。

Decode 根据 `topkIndices` 收集所选 token，query 长度默认为 1。稀疏行要求索引位于当前 query 的可见范围内；超过有效长度的输出尾部不写。对普通/Flash MLA 的完整展开路径，host 通过内部可选参数传入 `queryLens` 和空索引，按逻辑 token 顺序恢复当前各请求的连续缓存；MLA 连续读取并保留 Top-K 选择，不生成新页表。临时缓存由 Runtime 内存池管理，不作为跨层、跨步的 BF16 副本保留。

### BF16

纯 AIV kernel,grid-stride 分配。每任务(32 个槽位)流水四步,`GATHER_SPARSE_KV_CACHE_BUF_NUM=2` 份轮转缓冲(`kBufs/peBufs/topks` 各 2 份)重叠相邻 chunk 之间的 GM 访问:

1. **载入下标**:sparse 行把 32 个 `topkIndices` 拷入 UB 当前轮转槽,MTE2 完成后通知标量核(EVENT_ID0..1 按缓冲编号);dense 行跳过(恒等模板无需下标)。
2. **地址计算(标量核)**:对每个 token 求 `physBlock[i] = blockTable[tok/blockSize]`、`physInBlockOffset[i] = tok % blockSize`(blockTable 为 GM 指针,逐元素标量读,DCache 摊薄重复块);dense 行直接 `blk = blockTable[offsetInBatch/blockSize]`、`base = offsetInBatch % blockSize`、`physInBlockOffset[i] = base + i`(`blockSize % CNT_ONE_LOOP == 0` 保证整个 chunk 落在同一物理块)。
3. **burst 拷入(GM→UB,组段)**:在 slot `i` 处比较 slot `i+1` 判定方向(`+1` 升序段、`-1` 降序段、否则单 token),向后延伸:同物理块、同方向等差、且段长 < `burstCopyCnt`。一次 burst 只取该段的 token 区间(升序内存序),源地址 = `blk × 该通道 cache 的 dim-0 跨度 + srcTok × 通道宽`(blk 为物理块号,srcTok 为块内 token 偏移),降序段取 `[blkOffset+1-iBurst, blkOffset]`,落位后自然为升序——**消费方(mla_v2/cxa dense)对收集结果按集合语义做注意力,槽位成员正确即可,次序无关**。段内约束:不跨物理块(构造保证)、不跨 chunk(`i+iBurst < cnt`)、不超 `burstCopyCnt`(超长逻辑段拆成多次 burst);无 UB→UB 搬运,未选中的 cache 不读 GM。burst 计数按第一通道(K,per-token 更大)推导,K 与 PE 的 burst 覆盖同一 token 段。
4. **整段拷出(UB→GM)**:整个 chunk 一次 `CopyUbufToGmAligned` 连续写出 `cnt * perKBytes`(PE 同理)——随机访存收敛为"读侧多段 burst、写侧整段连续"。

**burst 计数推导**:`burstSize = MIN(MIN(burstCopySize, GM_UB_BURST_SIZE=16KB), GM_UB_BURST_SIZE_TILING=8KB)`,`burstCopyCnt = CLAMP(burstSize / perKBytes, 1, MIN(CNT_ONE_LOOP, blockSize))`。`GM_UB_BURST_SIZE_TILING`(定义于 `csrc/kernels/gather_sparse_kv_cache.h`)是拷入的编译期最优值:每次 burst 只取被选中的 token,burst 也要足够小,以便与其它轮转缓冲上正在进行的拷出交错(单次过大拷入会独占 GM 带宽、阻塞拷出)。运行时 `burstCopySize` 只能收紧:glm5(kvLoraRank=512,BF16,perKBytes=1024)默认 16KB 被 TILING 压到 8KB,即每 burst 8 token;`burstCopySize <= perKBytes`(如 512)时 `burstCopyCnt == 1`,退化为逐 token 拷入——dense 行亦然,与移除 burst 窗口前的实现完全一致。

**有效长度裁剪**:`cnt = min(32, min(numCandidates, topK) - offsetInTopk)`(`offsetInTopk` 为该 query token 在 dense cache 行内的 32-槽 chunk 偏移),`cnt <= 0` 的整 chunk(纯 dummy 槽位)是空 tile:`RunTileByIdx` 解码后早退,仍占 tile 序号以保证索引空间规整,输出尾部保持零初始化(测试按"槽位 ≥ 有效数不写"整张断言)。三批元数据(queryStartLoc/queryLens/cachedLens)经滚动窗口读取:窗口装满当前处理批次的长度(`maxBatchSize = (UB_SIZE - off) / 4`,按 UB 余量自适应),窗口耗尽才回 GM 续载(EVENT_ID4 同步);`TaskTilesInit` 数 tile 与 `RunTileByIdx` 定位共用同一 `LensAt(b, windowUb)` 单一访问器(调用方以窗口 UB 指针点名通道),计数遍历结束后窗口保持驻留——单窗口 launch 首次 `LensAt` 免重载,多窗口 launch 自动回滚重载。

**融合路径(被 gather_mla_v2 嵌入)**:融合壳以 `Init(..., isFused=true)` 嵌入本类,不走 tile 索引空间,而是逐 query 行调 `RunRow(curBatch, offsetInQuery, queryStart, cachedLen, rowBase, kBuf, peBuf, topkBuf, slot)`——行的 chunk 按子核分裂(`sub % 2 == get_subblockid()`)、槽位缓冲来自 MLAV2 的融合 UB、rowBase 为共享的 `MlaTileWsRowBase` 公式(tile 局部三缓冲工作区);融合走单签名 `TaskTilesInit` 的 fused 分支(`isFused`),只绑收集源/宿指针(壳传入的 lens/batch 形参在该分支不使用,融合壳自己直读 lens 分行)、绝不触碰 standalone 的 UB(offset 0 起的 chunk 缓冲 + lens 窗口在融合核上属于 MLAV2 的 softmax 区)。flag 通道:融合模式 EVENT_ID6/7 × 2 槽(避开 standalone 的 ID0-3 与 MLA softmax 的 ID0-5)。完整约束见 `GatherSparseKVCache` 类注释的 "fused gather_mla_v2 shell contract" 一节。

**UB 布局**:2 份 `kBufs`(每份 `ROUND_UP(32*perKBytes, 32B)`)+ 2 份 `peBufs` + 2 份 `topks`(32×uint32)+ queryStartLoc/queryLens/cachedLens 三批元数据窗口,总占用须在 192KB UB 内(kernel 断言仅 debug 构建生效);glm5 形状下数据及索引缓冲约 74KB(不含元数据窗口)。

**流水同步**:事件按缓冲编号配对——`(S, MTE2)`/`(MTE2, S)` EVENT_ID0..1 管理 `topks[b]` 的可用/释放,`(MTE2, MTE3)`/`(MTE3, MTE2)` EVENT_ID0..1 管理数据缓冲 `kBufs[b]/peBufs[b]` 的写完/复用,queryStartLoc/queryLens/cachedLens 三批元数据 staging 共用 EVENT_ID4(同批一次拷入);行间 `curr = (curr + 1) % GATHER_SPARSE_KV_CACHE_BUF_NUM` 轮转,chunk `i` 的拷入与 chunk `i-1` 的拷出重叠。kernel 结束前 drain 全部 2 个缓冲的 MTE2 事件。

**在模型中的位置**:decode + DSA 且序列较长时(阈值 `XLITE_MLA_DENSE_THRESHOLD`,`csrc/model.cpp`),先本算子收集 dense cache,再以 `dense=True` 调 mla_v2;短序列或无 DSA 时直接走 paged mla_v2,不需要本算子。本算子自身支持 decode 与 small prefill(变长 query,每 query token 独占一行 dense cache)。cxa 的 dense 模式亦在 binding 层(`CXA`,`csrc/_C.cpp`)内部调用本算子(仅 K 通道,peCache 传空,走 nope 变体),把压缩 KV 的 top-k token 收集成连续 dense cache 后再进 cxa kernel。

### 片上缓冲分配与占用汇总(AIV UB)

`csrc/kernels/gather_sparse_kv_cache.h` 的 `gather_sparse_kv_cache` 在 kernel 主体内以 `off` 偏移累进排布:先 `GATHER_SPARSE_KV_CACHE_BUF_NUM=2` 份轮转的数据/下标缓冲(C8 路径每组前含反量化暂存并按 `UB_BANKGROUP_ROW_SIZE=512B` 对齐),再把剩余空间三等分给 queryStartLoc/queryLens/cachedLens 三批元数据窗口,窗口耗尽才回 GM 续载。本算子为纯向量核,仅使用 UB,硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`)。dtype 记法:`Dtype` 为 paged cache 的 GM 元素类型(BF16 路径为 `bfloat16_t`,C8 路径为 `int8_t`),`OutDtype` 为 UB 数据缓冲与输出类型(C8 路径实例化为 `bfloat16_t`);`tokensPerTask` 为每任务槽位数,BF16 取 `GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP=32`、C8 取 `GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP=16`(均定义于 `csrc/kernels/kernel_param.h`)。典型配置取 glm5:kvLoraRank=512、ropeHeadDim=64、blockSize=128(`tests/kernels/gather_sparse_kv_cache.py`),两条 dtype 路径同取该形状,占用差异仅来自路径。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | BF16 双通道占用(B) | C8 占用(B) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputBuf`(仅 C8) | (16, 512) int8 + 每 token scale 行(groupNum=4 个 fp32,行距 32B) | int8/fp32 | 2(事件4/5) | `ROUND_UP(16*kvLoraRank + 16*scaleStride,256B)` = 8704 B | — | 17408 |
| `halfBuf`(仅 C8) | (16, 512) | half | 2(事件4/5) | `16*kvLoraRank*sizeof(half)` = 16384 B | — | 32768 |
| `xBuf`(仅 C8) | (16, 512) | float | 2(事件4/5) | `16*kvLoraRank*sizeof(float)` = 32768 B | — | 65536 |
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
- BF16 路径的大头是 `kBufs`(2×32768 = 65536 B,占 33%):每任务 32 槽 × perKBytes=1024 B 的 K 通道暂存;C8 路径的大头是反量化暂存(`xBuf` 2×32768 + `halfBuf` 2×16384 + `inputBuf` 2×8704);
- **容量来源是 kernel 断言(仅 debug 构建,release 由调用方保证)**:BF16 `assert(off + BLOCK_SIZE <= UB_SIZE && perKBytes % BLOCK_SIZE == 0 && ...)`、C8 `assert(off + 3 * BLOCK_SIZE <= UB_SIZE)`(在窗口分配前,保证剩余空间够三窗各 ≥1 块);「通道宽为 16 的倍数」的前置条件即 perKBytes/perPeBytes 32B 对齐的来源;
- nope 变体编译期裁掉 PE 通道(`XLITE_GATHER_SPARSE_KV_CACHE_NOPE`),数据/下标缓冲降至 65792 B,窗口相应扩大到 43584 B/窗,总占用同为 196544 B。
