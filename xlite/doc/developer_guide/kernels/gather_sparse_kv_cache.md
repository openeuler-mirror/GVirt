# gather_sparse_kv_cache

## 功能概述

以下先说明 BF16 路径；SFA-C8 的缓存展开见下文。

DSA(Dual Sparse Attention)长序列路径的 KV 收集算子,支持 **decode(query 长度 1)与 small prefill(query 长度 > 1,非仅 decode)**:按 indexer 给出的每 query token top-k token 下标(`topkIndices`),把 paged(分页)cache 中的 `kCache`(kvLoraRank)与 `peCache`(ropeHeadDim)收集到每 query token 连续的 dense cache 中,供 mla_v2 / cxa 的 dense 模式连续读取。每个 query token 拥有独立的 dense cache 行(`indexTopK` 槽位),总输出行数 = `sum(queryLens)`(`total_query_len`)。本质上是一次 `dense[q, i] = paged[blockTable[b][tok/bs]*stride + (tok%bs)*dim]` 的双通道 gather(stride 为 paged cache 的 dim-0 跨度,dim 为该通道的向量宽),host 侧要求 `kvHeads == 1`(`XliteOpGatherSparseKVCache`,`csrc/op.cpp`)。

每 query token 行按候选 token 数 `numCandidates = (cachedLens[b] + q_idx + 1) / compressRatio` 分两类(+1 即该 query token 自身的 KV,`q_idx` 为该 token 在 batch 内的位置):

- **dense 行**(`numCandidates <= topK`):top-k 结果必然是 `[0, pos]` 全前缀接无效槽位,因此 slot `i` 直接映射 token `i`(恒等模板),**不读 `topkIndices`**(该行的 topk_indices 为 dummy 值);有效前缀之外的输出槽位不写。
- **sparse 行**(`numCandidates > topK`):读 `topkIndices`,**下标顺序任意**(升序 = `indexer_topk` 契约、降序 = 旧契约、乱序均可),kernel 运行时检测连续段。

`compressRatio` 控制候选 token 的统计粒度(`>= 1`,kernel 前置条件,见下):`numCandidates = (cachedLens[b] + q_idx + 1) / compressRatio`。默认 1,即按原始 token 收集(MLA 场景);cxa 的 dense 模式以实际压缩比调用本算子收集压缩 KV(`CXA`,`csrc/_C.cpp`)。旧实现中 `compressRatio == 0` 表示按原始 token 统计的特殊取值已移除(cxa 传 0 表示不压缩,走 sparse 路径,此时不会调用本算子;若强行传 0 到本算子,host 直接 fail-loud throw,`XliteOpGatherSparseKVCache`,`csrc/op.cpp`)。

同族变体:`csrc/kernels/gather_sparse_kv_cache_per_query.h` 的 `gather_sparse_kv_cache_per_query` 为 DSA-CP 每 query Top-K 收集的内循环(一个 query 的全部 heads 共享一行 dense cache,任务按 query×topK chunk 分核,稠密行同样走恒等模板短路);由 [dsa_cp](dsa_cp.md) 的 `dsa_cp_gather_mla` host 组装调用,无独立 Python 入口。主内核 `gather_sparse_kv_cache`(BF16/nope/C8 各入口)为类实现(`GatherSparseKVCache` 五阶段:Init/SetFlags/TaskTilesInit/RunTileByIdx/WaitFlags),直接以 AscendC 官方 API 书写(见文末「AscendC 实现说明(主内核)」);per_query 变体已完成 CCE→AscendC 迁移(见文末「AscendC 迁移说明(per_query 变体)」)。

## 输入输出参数

Python 侧调用(`tests/kernels/test_gather_sparse_kv_cache.py`):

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
    k_scale_cache=scale,  # SFA-C8 only: per-token FP32 scales [*, kv_lora_rank // 128]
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

`queryStartLoc`/`queryLens` 让 kernel 支持变长 query(decode + small prefill):`queryStart = queryStartLoc[b]` 为该 batch 在扁平 query-token 轴的起点,`queryLen = queryLens[b]` 为该 batch 的 query token 数,kernel 对该 batch 的 `queryLen * ceil(topK/tokensPerTask)` 个 chunk 逐个处理(tokensPerTask 为每任务槽位数:BF16 取 32、C8 取 16,定义于 `csrc/kernels/kernel_param.h`)。

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| kCache | 输入 | `[numBlocks, blockSize, kvHeads, kvLoraRank]` | BF16 | paged K cache(MLA 为 latent K,压缩 KV 为压缩 K);单 PE 通道时可传空 |
| peCache | 输入 | `[numBlocks, blockSize, kvHeads, ropeHeadDim]` | BF16 | paged PE / RoPE K cache;cxa dense 模式内部调用时传空 |
| blockTables | 输入 | `[rows >= batch, blockTableStride]` | INT32 | 2-D 逻辑块 → 物理块映射表(1-D 表视作单行);持久化缓冲,行跨度为分配跨度 `blockTables.stride[0]`,仅每行 lens/topk 推导的有效前缀被读取 |
| topkIndices | 输入 | `[total_query_len, indexTopK]` | INT32 | 每 query token 的 top-k token 下标(token 级);**顺序任意**(升序/降序/乱序均可),dense 行不被读取(dummy 值);sequential 模式(C8,空/null 张量)下不读取,host 对非 C8 传空 throw |
| queryStartLoc | 输入 | `[batch]` | INT32 | 每 batch 在扁平 query-token 轴的起点(`lens` 的前缀和) |
| queryLens | 输入 | `[batch]` | INT32 | 每 batch 的 query token 数;decode 全 1,small prefill > 1。dense cache 共 `sum(queryLens) = total_query_len` 行 |
| cachedLens | 输入 | `[batch]` | INT32 | 每 batch 已缓存长度;`numCandidates = (cachedLens[b]+q_idx+1)/compressRatio` 决定该 query token 的有效槽位数 |
| kDenseCache | 输出 | `[total_query_len, indexTopK, kvHeads, kvLoraRank]` | BF16 | 收集后的连续 K(零初始化,槽位 ≥ min(numCandidates, topK) 不写) |
| peDenseCache | 输出 | `[total_query_len, indexTopK, kvHeads, ropeHeadDim]` | BF16 | 收集后的连续 PE / RoPE K;cxa dense 模式内部调用时传空 |
| seqNum(batch) | 标量 | - | uint32 | batch 数 |
| indexTopK | 标量 | - | uint32 | 每 query token 收集的 token 数上限,`> 0`(host fail-loud 检查;kernel 内形参名为 `topK`,host/Python 侧称 `indexTopK`/`index_topk`);kernel 按 tokensPerTask 槽位分 chunk(BF16 32、C8 16),任意正值均可。`2048`(`MAX_TOPK_NUM`,`csrc/kernels/kernel_param.h`)是上游 `indexer_topk` 的约定上限,本算子不作限制;测试覆盖 1/16/100/512/2048 |
| blockSize | 标量 | - | uint32 | KV cache 块大小(128);host 检查为 chunk 宽度的倍数(BF16 取 `CNT_ONE_LOOP=32`、C8 取 `C8_CNT_ONE_LOOP=16` 取模),非倍数 throw |
| blockTableStride | 标量 | - | uint32 | blockTables 的行跨度(元素数),host 取 `blockTables.stride[0]`,仅用于行寻址;gather 范围由 topkIndices/topK 约束 |
| kvLoraRank / ropeHeadDim | 标量 | - | uint32 | 两通道向量宽,均须为 16 的倍数(每 token 字节 32B 对齐,host fail-loud 检查)且不超出 kernel 的 UB 容量(Init 布局断言,仅 debug 构建);kernel 要求第一通道不小于第二,host 保证:两通道都在且 `kvLoraRank < ropeHeadDim` 时换位传入,单通道时活动通道作第一通道;融合 gather_mla_v2 路径不换位,`XliteOpGatherMLAV2` 以 host 校验直接拒绝 `kvLoraRank < ropeHeadDim`(设备 assert 在 release 构建会被裁剪) |
| kvHeads | 标量 | - | uint32 | KV 头数;host 限制 `kvHeads == 1`(`XliteOpGatherSparseKVCache`)。cache 的 dim-2 即 kvHeads |
| kCacheStride / peCacheStride | 标量 | - | uint32 | 两通道 paged cache 的 dim-0 跨度(元素数),块基址 = 物理块号 × 跨度;连续时等于 blockSize×kvLoraRank / blockSize×ropeHeadDim,非连续时由宿主传入真实跨距。跨距随通道一同换位;nope 变体仅第一跨距有效,第二跨距传 0 |
| compressRatio | 标量 | - | uint32 | 压缩比,`>= 1`(host fail-loud 检查);默认 1。cxa dense 模式内部传入实际压缩比;C8 仅支持 1 |
| burstCopySize | 标量 | - | uint32 | burst 拷入大小上限(字节),`GM_UB_BURST_SIZE` 的运行时替代,只能收紧、不能放大;详见下文 |
| kScaleCache | 输入(可选;C8 必填) | `[numBlocks, blockSize, 1, kvLoraRank/128]` | FP32 | SFA-C8 每 token 每 128 维组的反量化 scale(动态量化产物,须连续;host 校验 FP32/非空/连续);仅 C8 路径消费,BF16 路径不传 |

任务粒度:总任务数 = `sum(queryLens) * ceil(indexTopK / CNT_ONE_LOOP=32)`(decode 时退化为 `batch * ceil(indexTopK/32)`),每任务处理一个 query token 的 32 个连续 top-k 槽位;launch grid 为 `min(aivNum, batch * ceil(indexTopK/32))`(变长 query 时仅为 grid 提示,总任务可更多),kernel 内 `Run` 以 `block_idx` 为起点、`block_num` 为步进做纯 grid-stride tile 遍历(grid 小于任务数时循环覆盖;线性 idx 经单调 cursor 定位到 (batch, query token, chunk) 三元组,tile 写不相交,核间划分方式不影响输出)。C8 的 grid 同式取 `C8_CNT_ONE_LOOP=16`。

## 支持的数据类型

SFA-C8 输入为分别连续存放的 INT8 `kCache[numBlocks, blockSize, 1, kvLoraRank]`、BF16 `peCache[numBlocks, blockSize, 1, ropeHeadDim]` 和 FP32 `kScaleCache[numBlocks, blockSize, 1, kvLoraRank/128]`，输出仍为连续的 BF16 latent 和 PE。`kvLoraRank` 为正且是 128 的整数倍，`ropeHeadDim` 为正且 BF16 字节数按 32 字节对齐。实例化入口为 `gather_sparse_kv_and_dequant_int8_t.cpp`；仅支持 `compressRatio=1`。

| dtype | 实例化文件 | kernel 符号 |
|---|---|---|
| bfloat16_t | `csrc/kernels/gather_sparse_kv_cache_bfloat16_t.cpp` | `gather_sparse_kv_cache_bfloat16_t`(双通道) |
| bfloat16_t | `csrc/kernels/gather_sparse_kv_cache_nope_bfloat16_t.cpp` | `gather_sparse_kv_cache_nope_bfloat16_t`(单通道,nope 变体) |
| int8_t(输出 bfloat16_t) | `csrc/kernels/gather_sparse_kv_and_dequant_int8_t.cpp` | `gather_sparse_kv_and_dequant_int8_t`(SFA-C8 反量化) |

BF16 分支的 kernel 在 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)`(CANN 双架构向量核守卫)下,非向量核平台为空实现。仅在向量核上 launch。通道选择(host,`XliteOpGatherSparseKVCache`,缺席按 numel 口径判定——指针为空或 `numel == 0` 均算缺席):两通道均缺席时直接返回;任一通道缺席时 launch nope 变体(`XLITE_GATHER_SPARSE_KV_CACHE_NOPE` 编译期裁掉 PE 通道,活动通道作第一通道);两通道都在时若 `kvLoraRank < ropeHeadDim` 则换位调用双通道 kernel;`kCache` 为 INT8 时走 C8 分支 launch `gather_sparse_kv_and_dequant_int8_t`。

**前置条件**:纯参数检查全部在 host(`XliteOpGatherSparseKVCache`,`csrc/op.cpp`)fail-loud:`indexTopK == 0` / `compressRatio == 0`、`blockSize % chunkTokens != 0`(BF16 取 32、C8 取 16)、通道宽非 32B 对齐(按 BF16 元素数 `elemsPer32B = 16` 取模)、非 C8 传空 `topkIndices`(sequential 模式为 C8-only)、`kvHeads != 1`、通道输入/输出空置状态不一致、以及 C8 布局类条件(`unsupported SFA-C8 layout`,`invalid_argument`)。设备侧 `Init` 仅剩布局断言(仅 debug 构建生效,release 由 host 检查 + 调用方保证):`off + BLOCK_SIZE <= UB_SIZE`(窗口公式先扣一个 32B 余量使其对任何形状成立——朴素三等分在 glm5 双通道恰好 `off == UB_SIZE`)与 C8 的 Cast repeatTimes 断言(`tokensPerTask * (kvLoraRank/128) <= VECTOR_MAX_REPEAT`,防 repeatTimes 字段 uint8 静默截断)。`CNT_ONE_LOOP` 与 `GATHER_SPARSE_KV_CACHE_BUF_NUM` 定义于 `csrc/kernels/kernel_param.h`。

## 实现原理

纯 AIV kernel。kernel 为 dequant.h 式类结构(`GatherSparseKVCache`):`Init` 做纯形状 setup(`SetAtomicNone` + mask 入口 pin(norm 模式 + 全窗,防同核上一 kernel 的掩码残留)+ UB 布局 + burst 常量,尾参 `isFused` 选择融合模式),`SetFlags`/`WaitFlags` 按模式预 arm/drain 管道 flag(standalone:EVENT_ID0 × 2 缓冲;融合:EVENT_ID6/7 × 2 槽),`TaskTilesInit`(单签名,按 `Init` 置位的 `isFused` 分支)绑定 GM 指针:standalone 分支另绑 lens 并扫 GM lens 数 tile,fused 分支只绑收集源/宿、跳过计数(lens/batch 形参传入但不用,见下文融合路径)。`RunTileByIdx` 解码线性 tile 索引(空 tile 早退),`Run` 串起 grid-stride 主循环。standalone 的 chunk 原子为私有 `RunChunk`(逐 tile 由 `RunTileByIdx` 调用);融合侧是独立孪生 `RunChunkRow`(`RunRow` 调用,公式与 `RunChunk` 逐项一致,但槽位缓冲/flag 通道/rowBase 相位偏移按融合路径参数化,且不支持 C8 反量化)。BF16 路径的每 tile 流水四步与轮转缓冲见下文 `### BF16`;C8(INT8 K + FP32 scale 反量化)变体见 `### SFA-C8`。

### SFA-C8

`csrc/kernels/gather_sparse_kv_and_dequant_int8_t.cpp` 实例化 C8 内核入口，调用 `csrc/kernels/gather_sparse_kv_cache.h` 中的 `gather_sparse_kv_cache<int8_t, bfloat16_t>`，与 BF16 共用请求遍历、索引到物理页的映射和输出写回；反量化和同步仍按类型区分。C8 每个 AIV 任务最多处理 16 个 token，top-k 索引与 BF16 同款逐槽 GM 标量直读后，共用 BF16 的升降序连续段识别，分别搬入 INT8 K、BF16 PE 和 FP32 scale；降序段按升序落位。scale 由末尾可选参数 `k_scale_cache` 传入，GM 中每行 `kvLoraRank/128` 个 FP32 值，在 UB 中按 32 字节补齐行距。按组恢复 `BF16(INT8 × scale)`，合并整组的类型转换和 latent、PE 写回。两套 UB 缓冲交替使用，重叠相邻组的搬运与计算。MTE2→V 后计算，V→MTE3 后写出，同一套缓冲写回结束才复用。K/PE 使用连续 DMA;scale 每次随同一 burst 段取:一次 `DataCopyPad` 多 burst 调用,每 token 一行(groupNum 个 FP32,GM 源行紧排、gap 0)各落一个 32B UB 槽(scaleStride 节距),`KCacheDequant` 按同节距回读——不可退化为单段连续拷贝(GM 行紧排 16B 与 UB 槽 32B 不同距,连续打包会与读端脱节)。每次 burst 的 token 数按 INT8 K 每 token 的字节数(`kvLoraRank`)计算。分组大小保持 16，维度还须满足 UB 容量和向量 repeat 上限，不自动缩小分组。

Decode 根据 `topkIndices` 收集所选 token，query 长度默认为 1。稀疏行要求索引位于当前 query 的可见范围内；超过有效长度的输出尾部不写。对普通/Flash MLA 的完整展开路径，host 通过内部可选参数传入 `queryLens` 和空索引，按逻辑 token 顺序恢复当前各请求的连续缓存；MLA 连续读取并保留 Top-K 选择，不生成新页表。临时缓存由 Runtime 内存池管理，不作为跨层、跨步的 BF16 副本保留。

### BF16

纯 AIV kernel,grid-stride 分配。每任务(32 个槽位)流水三步,`GATHER_SPARSE_KV_CACHE_BUF_NUM=2` 份轮转数据缓冲(`kBufs/peBufs` 各 2 份)重叠相邻 chunk 之间的 GM 访问:

1. **解析源 token(标量核,GM 直读)**:sparse 行逐槽 GM 标量直读 `topkIndices[outputOffset + i]`(与下述 blockTable 逐元素读同款访问模式,DCache 摊薄重复块),对每 token 求 `physBlock[i] = blockTable[tok/blockSize]`、`physInBlockOffset[i] = tok % blockSize`;dense 行跳过索引读取,直接 `blk = blockTable[offsetInTopk/blockSize]`、`base = offsetInTopk % blockSize`、`physInBlockOffset[i] = base + i`(host 检查 `blockSize % chunkTokens == 0` 保证整个 chunk 落在同一物理块)。
2. **burst 拷入(GM→UB,组段)**:在 slot `i` 处比较 slot `i+1` 判定方向(`+1` 升序段、`-1` 降序段、否则单 token),向后延伸:同物理块、同方向等差、且段长 < `burstCopyCnt`。一次 burst 只取该段的 token 区间(升序内存序),源地址 = `blk × 该通道 cache 的 dim-0 跨度 + srcTok × 通道宽`(blk 为物理块号,srcTok 为块内 token 偏移),降序段取 `[blkOffset+1-iBurst, blkOffset]`,落位后自然为升序——**消费方(mla_v2/cxa dense)对收集结果按集合语义做注意力,槽位成员正确即可,次序无关**。段内约束:不跨物理块(构造保证)、不跨 chunk(`i+iBurst < cnt`)、不超 `burstCopyCnt`(超长逻辑段拆成多次 burst);无 UB→UB 搬运,未选中的 cache 不读 GM。burst 计数按第一通道(K,per-token 更大)推导,K 与 PE 的 burst 覆盖同一 token 段。
3. **整段拷出(UB→GM)**:整个 chunk 一次 `CopyUbufToGmAligned` 连续写出 `cnt * perKBytes`(PE 同理;经共享 helper 分派,32B 整倍走 `DataCopy` 块计数形态、否则 `DataCopyPad` 字节粒度)——随机访存收敛为"读侧多段 burst、写侧整段连续"。(C8 在拷入与拷出之间插入 V 管线反量化,见上文 SFA-C8。)

**burst 计数推导**:`burstSize = MIN(MIN(burstCopySize, GM_UB_BURST_SIZE=16KB), GM_UB_BURST_SIZE_TILING=8KB)`,`burstCopyCnt = CLAMP(burstSize / perKBytes, 1, MIN(tokensPerTask, blockSize))`(`perKBytes = kvLoraRank * sizeof(Dtype)`:BF16 按 2 字节、C8 的 K 源按 INT8 1 字节计,tokensPerTask 即 BF16 32 / C8 16)。`GM_UB_BURST_SIZE_TILING`(定义于 `csrc/kernels/gather_sparse_kv_cache.h`)是拷入的编译期最优值:每次 burst 只取被选中的 token,burst 也要足够小,以便与其它轮转缓冲上正在进行的拷出交错(单次过大拷入会独占 GM 带宽、阻塞拷出)。运行时 `burstCopySize` 只能收紧:glm5(kvLoraRank=512,BF16,perKBytes=1024)默认 16KB 被 TILING 压到 8KB,即每 burst 8 token;`burstCopySize <= perKBytes`(如 512)时 `burstCopyCnt == 1`,退化为逐 token 拷入——dense 行亦然。

**有效长度裁剪**:`cnt = min(32, min(numCandidates, topK) - offsetInTopk)`(`offsetInTopk` 为该 query token 在 dense cache 行内的 32-槽 chunk 偏移),`cnt <= 0` 的整 chunk(纯 dummy 槽位)是空 tile:`RunTileByIdx` 解码后早退,仍占 tile 序号以保证索引空间规整,输出尾部保持零初始化(测试按"槽位 ≥ 有效数不写"整张断言)。三批元数据(queryStartLoc/queryLens/cachedLens)经滚动窗口读取:每窗 `windowBytes = ROUND_DOWN((UB_SIZE - off - 32B) / 3, 32B)` 字节、容量 `maxBatchSize = windowBytes / 4` 个 batch(按 UB 余量自适应),窗口装满当前处理批次的长度,窗口耗尽才回 GM 续载(EVENT_ID4 同步);`TaskTilesInit` 数 tile 与 `RunTileByIdx` 定位共用 `PrefetchLensWindow` 的窗口续载,计数遍历结束后窗口停留在末段、`RunTileByIdx` 从头重扫时经 `b < batchStart` 回滚分支重载(否则 `b - batchStart` 无符号下溢会静默越界)。窗口三处 UB 标量读(`queryLensUb`/`queryStartLocUb`/`cachedLensUb`)已转裸 `__ubuf__` 下标直读(排序由 `PrefetchLensWindow` 内的 MTE2_S 事件对显式保证,去掉 `GetValue` 隐式的逐读管线处理);C8 的逐组 scale 读(`scalesUb.GetValue`)是本文件仅存的 UB 标量 `GetValue` 站点(源码注释 `R3 experiment` 保留,msprof 归因显示回退该站点 gather 平均 +26%);GM 侧 blockTables 行视图逐元素读仍走 `GlobalTensor::GetValue`,topkIndices 逐槽读为裸 `__gm__` 下标直读。

**UB 布局**:下标不再 UB 暂存(topk 索引 GM 标量直读),仅 2 份 `kBufs`(每份 `ROUND_UP(32*perKBytes, 32B)`)+ 2 份 `peBufs` + queryStartLoc/queryLens/cachedLens 三批元数据窗口(剩余空间三等分);glm5 双通道数据缓冲 2×(32768+4096) = 73728 B,窗口各 `ROUND_DOWN((196608 − 73728 − 32)/3, 32B) = 40928 B`(10232 个 int32;先扣 32B 头部余量再三等分)。

**流水同步**:chunk 缓冲按 `EVENT_ID0+curr` 配对——MTE3 写完 set、下次拷入前 MTE2 wait(复用定界,`SetFlags` 预置、`WaitFlags` 收尾,C8 的共享 in/out bank 与 BF16 的 chunk 缓冲同角色);queryStartLoc/queryLens/cachedLens 窗口续载共用 EVENT_ID4 的两对手续(S→MTE2 拷入前、MTE2→S 拷入后);行间 `curr = (curr + 1) % GATHER_SPARSE_KV_CACHE_BUF_NUM` 轮转,chunk `i` 的拷入与 chunk `i-1` 的拷出重叠。kernel 结束前 `WaitFlags` 排空 2 个缓冲的 MTE3→MTE2 事件。

**在模型中的位置**:decode + DSA 且序列较长时(阈值 `XLITE_MLA_DENSE_THRESHOLD`,`csrc/model.cpp`),先本算子收集 dense cache,再以 `dense=True` 调 mla_v2;短序列或无 DSA 时直接走 paged mla_v2,不需要本算子。本算子自身支持 decode 与 small prefill(变长 query,每 query token 独占一行 dense cache)。cxa 的 dense 模式亦在 binding 层(`CXA`,`csrc/_C.cpp`)内部调用本算子(仅 K 通道,peCache 传空,走 nope 变体),把压缩 KV 的 top-k token 收集成连续 dense cache 后再进 cxa kernel。

### 片上缓冲分配与占用汇总(AIV UB)

`csrc/kernels/gather_sparse_kv_cache.h` 的 `GatherSparseKVCache::Init` 以 `off` 偏移累进排布:先 `GATHER_SPARSE_KV_CACHE_BUF_NUM=2` 份轮转的数据缓冲(C8 路径每组前含反量化暂存并按 `UB_BANKGROUP_ROW_SIZE=512B` 对齐),再把剩余空间三等分给 queryStartLoc/queryLens/cachedLens 三批元数据窗口,窗口耗尽才回 GM 续载。本算子为纯向量核,仅使用 UB,硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`)。dtype 记法:`Dtype` 为 paged cache 的 GM 元素类型(BF16 路径为 `bfloat16_t`,C8 路径为 `int8_t`),`OutDtype` 为 UB 数据缓冲与输出类型(C8 路径实例化为 `bfloat16_t`);`tokensPerTask` 为每任务槽位数,BF16 取 `GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP=32`、C8 取 `GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP=16`(均定义于 `csrc/kernels/kernel_param.h`)。典型配置取 glm5:kvLoraRank=512、ropeHeadDim=64、blockSize=128(`tests/kernels/test_gather_sparse_kv_cache.py`),两条 dtype 路径同取该形状,占用差异仅来自路径。top-k 下标已改 GM 标量直读,无 UB 索引缓冲。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | BF16 双通道占用(B) | C8 占用(B) |
| --- | --- | --- | --- | --- | --- | --- |
| `kInt8Bufs`(仅 C8) | (16, 512) int8 + 每 token scale 行(groupNum=4 个 fp32,行距 32B) | int8/fp32 | 2(`EVENT_ID0+curr` 握手) | `ROUND_UP(16*kvLoraRank + 16*scaleStride,256B)` = 8704 B | — | 17408 |
| `halfBufs`(仅 C8) | (16, 512) | half | 2(同上) | `16*kvLoraRank*sizeof(half)` = 16384 B | — | 32768 |
| `xBufs`(仅 C8) | (16, 512) | float | 2(同上) | `16*kvLoraRank*sizeof(float)` = 32768 B | — | 65536 |
| `kBufs` | (tokensPerTask, kvLoraRank) = (32, 512)/(16, 512) | OutDtype(bf16) | 2(`EVENT_ID0+curr` 握手) | `ROUND_UP(tokensPerTask*perKBytes,32B)` = 32768/16384 B | 65536 | 32768 |
| `peBufs` | (32, 64)/(16, 64) | OutDtype(bf16) | 2(同上) | `ROUND_UP(tokensPerTask*perPeBytes,32B)` = 4096/2048 B | 8192 | 4096 |
| queryStartLoc/queryLens/cachedLens 三批元数据窗口 | 各 windowBytes/4 = 10232/3664 个 int32 | int32 | 各 1(EVENT_ID4 两对手续) | `ROUND_DOWN((UB_SIZE-off-32B)/3,32B)` = 40928/14656 B | 122784 | 43968 |
| **合计** | | | | | **196512** | **196544** |

**占用汇总**(vs 硬件容量;字节数):

| 存储级 | 硬件容量 | BF16 双通道占用 | 占比 | C8 占用 | 占比 |
| --- | --- | --- | --- | --- | --- |
| UB(每 AIV) | 192 KB | 196512 B | 99.95% | 196544 B | 99.97% |

要点:

- **UB 被设计成吃满**:BF16 双通道数据缓冲 73728 B、C8 缓冲组 152576 B,剩余空间先扣一个 32B 余量再被三批元数据窗口三等分吃干,总占用 196512/196544 B(99.95%/99.97%),余量 96/64 B——该余量使布局断言对任何形状成立(朴素三等分在 glm5 双通道恰好占满 UB,断言将失败);
- BF16 路径的大头是 `kBufs`(2×32768 = 65536 B,占 33%):每任务 32 槽 × perKBytes=1024 B 的 K 通道暂存;C8 路径的大头是反量化暂存(`xBufs` 2×32768 + `halfBufs` 2×16384 + `kInt8Bufs` 2×8704 = 115712 B);
- **容量与参数来源是 host fail-loud 检查 + `Init` 布局断言(仅 debug 构建)**:窗口分配公式自带 `− BLOCK_SIZE` 余量,使 `off + BLOCK_SIZE <= UB_SIZE` 对任何形状成立(朴素三等分在 glm5 双通道恰好 off == UB_SIZE;窗口字节数恒 32B 对齐,未对齐长度的续载 DMA 尾部按粒度补齐后仍落在本窗内,不会越界)——断言因此退化为纯不变量,兼防 `(UB_SIZE - off)` 下溢;C8 另断言 Cast repeatTimes 不超 uint8 上限;「通道宽为 16 的倍数」(BF16,`elemsPer32B`)即 perKBytes/perPeBytes 32B 对齐的来源,由 host throw 保证;
- nope 变体编译期裁掉 PE 通道(`XLITE_GATHER_SPARSE_KV_CACHE_NOPE`),数据缓冲降至 65536 B,窗口扩大到 43680 B/窗,总占用 196576 B(余量 32 B,断言恰压线通过)。

## 关键代码位置

- 主内核类与五阶段协议:`csrc/kernels/gather_sparse_kv_cache.h` 的 `GatherSparseKVCache`(`Init` 形状 setup/UB 布局、`SetFlags`/`WaitFlags` 管道 flag 预 arm/drain、`TaskTilesInit` GM 绑定与 tile 计数、`RunTileByIdx` tile 解码、`Run` grid-stride 主循环)
- chunk 双原子:`GatherSparseKVCache::RunChunk`(standalone 逐 tile:解析→burst 拷入→拷出)与 `GatherSparseKVCache::RunChunkRow`(融合孪生,槽位缓冲/flag 通道/rowBase 相位偏移参数化)
- 源 token 解析与 burst 合段:`GatherSparseKVCache::ResolveSourceTokens`(dense 恒等模板 / sparse 逐槽读)与 `GatherSparseKVCache::DetectSequantialBurst`(同块升降序游程检测,段长 ≤ burstCopyCnt)
- lens 滚动窗口:`GatherSparseKVCache::PrefetchLensWindow`(EVENT_ID4 续载、`b < batchStart` 回滚分支,计数与定位共用)
- per_query 变体:`csrc/kernels/gather_sparse_kv_cache_per_query.h` 的 `gather_sparse_kv_cache_per_query`(单函数实现,DSA-CP 每 query Top-K 内循环)

## AscendC 实现说明(主内核)

主内核 `gather_sparse_kv_cache`(BF16 双通道、nope 单通道、C8 三入口共用同一模板)在 upstream 的 CCE→AscendC 迁移(!736,单块实现)基础上,与本分支的类重构(`GatherSparseKVCache` 五阶段拆分)合流:类结构、UB 字节偏移布局(`off` 自 0 累进、C8 组 512B 对齐、三窗元数据三等分,占用与上文「片上缓冲分配与占用汇总」逐字节一致)、手工流水事件编排(事件 ID 与配对不变:缓冲组 `EVENT_ID0+curr`、lens 窗口 `EVENT_ID4`)与 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构向量核守卫、`XXX_FUNC_DEFINE` 入口宏全部保留,设备侧 API 为 AscendC 官方形式:

| 实现点 | AscendC 形式 |
|---|---|
| GM 绑定与标量读 | GM 基址绑定为裸 `__gm__` 指针成员(`kCacheGm`/`blockTablesGm`/`topkIndicesGm`/`kDenseGm`/`scaleCacheGm` 等;非 C8 实例化下 scaleCache 为空基址、从不解引用),搬运源/宿在使用处以 `GmView` 包装;标量读分三种——topkIndices 逐槽裸 `__gm__` 下标直读(`topkIndicesGm[...]`,按 kernel 内消费语义绑 `uint32_t`,GM 侧 int32 字节不变)、blockTables 行视图(`GlobalTensor` + `GetValue`)逐元素读(DCache 摊薄重复块不变)、lens 窗口裸 `__ubuf__` 下标直读(见上文「有效长度裁剪」) |
| GM↔UB 拷贝 | 共享 `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(张量签名):字节数 32B 整倍走 count 形态 `DataCopy`(块计数),否则字节粒度 `DataCopyPad`(`DataCopyExtParams.blockLen` 为 uint32 字节) |
| C8 scale 搬入 | `DataCopyPad`(scale 行首 float 视图, `DataCopyExtParams(iBurst, groupNum*4, 0, 0, 0)`, `DataCopyPadExtParams<float>()`):一次调用落成每 token 一 burst、各占一个 32B 槽(scaleStride 节距,`KCacheDequant` 按同节距回读;GM 源行紧排、gap 0)。blockCount/blockLen/gap 与迁移前 `copy_gm_to_ubuf_align_b32` 多 burst 实参逐位一致——**不可改写为单段连续拷贝**(GM 行紧排 16B 与 UB 槽 32B 不同距,连续打包会与读端脱节) |
| dequant 的 s8→f16(`vconv_s82f16` 单次合并) | 单次 Level-0 `Cast<half, int8_t, false>`(`isSetMask=false` 读取 Init 入口 pin 的全窗掩码,`(uint8_t)(count*groupNum)`,均匀 repeat 步长 `UnaryRepeatParams{1, 1, groupSize*sizeof(half)/32B, groupSize/32B}`;repeatTimes 为 uint8 硬件字段,Init 断言上限) |
| dequant 的逐组乘 scale(`vmuls`) | `Muls<float, false>(x[valueOffset], x[valueOffset], s, fullMask, groupSize / VECTOR_MAX_NUM_OF_FP32, UnaryRepeatParams(1, 1, 8, 8))`:Level-0 `isSetMask=false` 形式,读取 Init 入口 pin 的全窗掩码(每组 128 连续 fp32 lane = 2 个全 repeat,不再逐组发 count-mode 掩码指令);scale 行经 `input[...].ReinterpretCast<float>()` + `GetValue` 标量读(刻意保留 `GetValue` 的 UB 站点,见上文;前置 `MTE2→S` 手续保证 DMA 可见) |
| 事件/屏障 | `SetFlag`/`WaitFlag<HardEvent::A_B>`(S↔MTE2、MTE2↔MTE3、MTE3↔MTE2、MTE2↔V、V↔MTE3,配对与迁移前一致);`PipeBarrier<PIPE_V>`(dequant 内各步间,防同管线 RAW);`SetAtomicNone()`,`set_mask_norm`/`set_vector_mask` 为入口 pin(norm 模式 + 全窗掩码),同时服务两处消费者:共享 `ConvertInput`/`ConvertOutput` 发裸向量转换依赖调用方掩码寄存器,且 dequant 的 Level-0 `isSetMask=false` Cast/Muls 直接读该 pin(前序内核可能残留 count-mode/部分掩码且不自恢复) |
| 轮转缓冲 | 轮转 chunk 缓冲与 lens 窗口为裸 `__ubuf__` 指针数组(Init 自偏移 0 累进),使用处以 `UbView(指针, 元素包络)` 绑定常量位置视图(包络由 `kBufElems`/`peBufElems`/`windowElems` 等成员记录),不引入 TPipe——auto-sync 修复把迁移期的 `LocalTensor` 成员换回裸指针:成员张量的 position 是运行期加载,DataCopy 包装器的 constexpr 位置分派无法折叠,`--cce-auto-sync` 会为每条搬运插入同步/控制字(实测 aiv_mte2 +27%) |
| `block_idx` / `block_num` | 已回归裸内建 `block_idx` / `block_num`(grid-stride 主循环 `for (idx = block_idx; idx < tiles; idx += block_num)` 直接使用) |

`assert(...)` 仅 debug 构建生效,release 由 host 检查 + 调用方保证。验证:`tests/kernels/test_gather_sparse_kv_cache.py`(主内核场景矩阵:双通道/nope 单通道/换位、变长 query、ratio 1/2、burst 512..16384、topK 1/16/100/512/2048、乱序/恒等块表、pitched cache、15697 行窗口重载、host 拒绝通道空置错配)与 `tests/kernels/test_gather_sparse_kv_cache_c8.py`(C8 入口:blockSize 16/128、latent_dim 128..512、sequential 模式、变长 query)迁移前基线与迁移后均 PASS、逐场景一致(NPU 实测)。日志:`agent_log_scripts/ascendc_migration/gather_sparse_kv_cache/`。

## AscendC 迁移说明(per_query 变体;路线 A:保结构换 API)

`csrc/kernels/gather_sparse_kv_cache_per_query.h` 的 `gather_sparse_kv_cache_per_query` 已由 CCE 内联 API 迁移到 AscendC 官方 API。**本节仅覆盖该变体**;主内核的 AscendC 实现说明见上文「AscendC 实现说明(主内核)」节。迁移保留原函数骨架、UB 字节偏移布局(0 基窗口,两份轮转缓冲 + cachedLens 窗口,占用与上文「UB 布局」一致)、手工流水事件编排(全部 `set_flag`/`wait_flag` 平移为 `SetFlag`/`WaitFlag<HardEvent::A_B>`,事件 ID 与配对不变)、`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫与内核签名(本文件无 `#else` 空桩与入口宏,launch stub 在 `gather_sparse_kv_cache_per_query_bfloat16_t.cpp`,未改动)。本变体特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| 8 个 `__gm__` 裸指针形参 | GM 形参入口一次绑定为裸 `__gm__` 指针(`kCacheGm`/`blockTablesGm`/`topkIndicesGm`/`kDenseGm`/`groupCachedLensGm`/`groupRequestIdsGm`/`peCacheGm`/`peDenseGm`),搬运源/宿与 `DataCacheCleanAndInvalid` 在使用处以 `GmView` 包装;`topkIndices` 按 kernel 内消费语义绑 `uint32_t`(GM 侧为 int32,字节不变) |
| GM/UB 标量读(`blkTbGm[...]`、`groupRequestIds[query]`、`topkIndicesUb[curr][i]`、`groupCachedLensUb` 等) | GM 侧 `blockTables` 行视图仍 `GlobalTensor::GetValue`(DCache 摊薄重复块的行为不变),`groupRequestIdsGm[query]` 为裸 `__gm__` 下标直读;UB 侧两处同族站点(`groupCachedLensUb` 的 cachedLen 读、`topkIndicesUb[curr][i]`)为裸 `__ubuf__` 下标解引用(载荷与 `GetValue` 逐位一致,仅去掉 `__inout_pipe__(S)` 的隐式逐读管线处理),排序由各自邻接的 MTE2_S 事件对显式保证 |
| `DataCacheCleanAndInvalid` wrapper(kernel_macro.h 裸 2 参 dcci) | 官方 `DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(GmView(groupRequestIdsGm + i))`(dav_c220 落同一条 2 参 dcci,地址与模式逐位不变) |
| K/PE burst 拷入(`CopyGmToUbufAligned`) | r11 起直调共享 helper(张量签名,字节参 `iBurst*perKBytes`):`perKBytes/perPeBytes % 32B == 0`(kernel 断言),分派恒走 32B 块计数路径,元素数即同一单 burst,逐字节等价(PE 同理) |
| 整段拷出(`CopyUbufToGmAligned`) | r11 起直调共享 helper(字节参 `outCnt*perKBytes`,恒 32B 整倍走 count 形态),同一条 `copy_ubuf_to_gm` 单 burst(PE 同理) |
| `topkIndices` 拷入(原直调 `copy_gm_to_ubuf_align_b16`) | `DataCopyPad(topkIndicesUb[curr], topkIndicesGm[...], DataCopyExtParams(1, chunkLen*4, 0, 0, 0), DataCopyPadExtParams<uint32_t>())`:blockLen 字节语义、精确 `chunkLen * 4` 字节;uint32 绑定选 b32 原语,恰接受 4B 对齐的 GM 源(`topK*query+offsetInTopk` 为 int32 元素偏移),与原 b16 原语同字节(对齐原语在可表达长度下字节等价,C8 轮 int32 结论的设备实证) |
| cachedLens 窗口续载(`CopyGmToUbufAligned`,字节数运行时可变) | r11 起直调共享 helper:窗口字节数 32B 整倍走 count 形态 `DataCopy`,否则 `DataCopyPad`(Ext 形态 blockLen 为 uint32,防 >65535 B 窗口的 `DataCopyParams.blockLen` uint16 截断) |
| padding 清零(`vector_dup(dst, Dtype(0), rep, 1, 1, 8, 0)`) | Level-0 `Duplicate<Dtype, false>(kBufs[curr], Dtype(0), fullMask, kElems/lanePad, 1, 8)`(`isSetMask=false` 读取入口 pin 的全窗;`lanePad = VECTOR_MAX_BYTESIZE/sizeof(Dtype)`,repeat = 元素数/lanePad):每缓冲单次 repeat 有界调用,kernel `assert(repeat <= VECTOR_MAX_REPEAT)` 防 uint8 repeatTimes 静默截断,host 侧 `XliteOpDsaCpGatherMLA` 同步拒绝 `max(kvLoraRank, ropeHeadDim) > MAX_GATHER_PER_QUERY_RANK=1020`(`csrc/kernels/kernel_param.h`);`perKBytes/perPeBytes % 32B` 使元素数恰为整数个全 repeat,覆盖 lane 与旧 count 形式逐位一致 |
| `set_atomic_none` + `set_mask_norm` + `set_vector_mask` 初始化 | `SetAtomicNone()`;mask 两行为入口 pin(norm 模式 + 全窗掩码)——本变体唯一的向量计算(padding 清零的 Level-0 `Duplicate<..., false>`)直接读该 pin,前序内核可能把共享 mask 寄存器留在 count-mode/部分掩码状态且不自恢复 |
| `block_idx` / `block_num` | 已回归裸内建 `block_idx` / `block_num`(grid-stride 主循环直接使用) |
| 轮转缓冲裸 `__ubuf__` 指针数组(自 0 累进偏移) | 保持裸 `__ubuf__` 指针数组(自 0 累进偏移;auto-sync 修复把迁移期的 `LocalTensor` 数组成员换回裸指针,数组下标取值会让 `GetPosition()` 变成运行期加载),使用处以 `UbView(kBufs[curr], kBufElems)` 等绑定常量位置视图(元素包络 `kBufElems`/`peBufElems`/`topkIndicesElems` 单独记录),不引入 TPipe |

预存在特性(迁移前后行为一致或差异已备案,未顺手修):

- 稀疏行在 host 强制 `topK % 128 == 0` 下 `chunkLen` 恒为 32,`topkIndices` 拷入与整块拷出恒走对齐分支;`topK % 32 != 0` 的部分尾 chunk 分支为 kernel 通用性保留,当前 dsa_cp host 契约下不可达;
- padding 清零的 repeat 截断风险已闭环:清零改为单次 repeat 有界的 Level-0 `Duplicate` 后,repeatTimes 重新成为 uint8 硬约束(repeat = 32×rank/lanePad),由 kernel `assert` 与 host `MAX_GATHER_PER_QUERY_RANK=1020` 拒绝双保险;现网唯一调用方 dsa_cp 为 GLM5 形状(kvLoraRank=512,K 侧 repeat=128、PE 侧 16),余量充足;
- cachedLens 窗口续载分支(EVENT_ID4)需 `groupLen` 超过窗口容量(glm5 形状下 30656 行)才可达,而 `groupLen <= 2 * aicNum`,现网不可达,仅作 UB 余量自适应的防御路径平移保留;
- `assert(off + BLOCK_SIZE <= UB_SIZE && ...)` 仅 debug 构建生效,release 由 host 形参契约保证(与主内核一致)。

验证:`tests/kernels/test_mla.py` 的 `test_dsa_cp_gather_mla` 是唯一直接触达本变体的测试(`dsa_cp_gather_mla` 12 场景:dense 恒等模板短行、sparse 升/降序/乱序 burst 合段、`chunkLen < 32` 的 padding 清零、topK 128/2048 分块、多组轮转与请求边界、pitched cache 步距与 pitched blockTables),迁移前基线与迁移后均 PASS(NPU 实测,两份日志除时间戳告警外逐行一致);`tests/kernels/test_gather_sparse_kv_cache.py`(主内核家族 512 场景,本变体不触达)迁移前后均 PASS 作回归对照。日志:`agent_log_scripts/ascendc_migration/gather_sparse_kv_cache_per_query/`。
