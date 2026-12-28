# indexer_topk

## GLM short contexts and TP query rows

`ForwardAttnIndexerKpool` checks the maximum actual request KV length before
projecting queries. When every request fits `indexTopK`, it skips Q_B and
head-weight projection/scaling. WK, key norm, gate and pooled KV/tail writes
still process all input rows, preserving the history needed by later steps.
This optimization is automatic and does not change the query dtype.

`XLITE_INDEXER_TP_SHARD=1` enables the experimental long-prefill route for pure
TP2–TP8, DP1, GLM pool4/top2048, with DSA-CP disabled. `PrepareAttn` computes a
contiguous cost-balanced row split once per step from host lengths/history.
It requires at least 1024 rows per rank on average and 16M pooled candidates
in total. Decode, captured graphs and small steps retain the replicated route.

Each rank projects/scans only its query rows; full WK/gate/cache writes remain
replicated. AllGather exchanges 512 INT32 pool ids per padded row, rather than
the expanded 2176 columns. `indexer_expand_pool_topk` removes rank padding,
expands each pool to four token ids, and restores the original causal tail and
`-1` padding locally. The attention-facing output remains `[T,2176]`.

The maximum exchange row capacity is capped at twice an equal-row split;
highly skewed histories use uniform row boundaries if the cost split exceeds
this cap. Dummy memory planning reserves send/receive storage separately from
projection/scoring scratch, which is released before the exchange. This route
is opt-in until TP8 full-model timing is checked; two-card gains are not an
end-to-end TTFT prediction.

## GLM indexer query projection dtype

Native GLM `wq_b` projects BF16 `[T,1536]` through BF16 `[4096,1536]` to BF16
queries. Older adapters promote this weight to FP32 along with the three
key/gate/head-weight projections. During GLM model initialization on 910B /
910_93, an FP32 ND query weight is restored to BF16 only if it roundtrips
through BF16 exactly and `XLITE_INDEXER_QB_BF16=1` is set before model loading.
This precision-changing candidate is disabled by default pending real-model
activation/generation acceptance. The model binding owns the replacement; the original
caller tensor is unchanged. Non-lossless FP32 and quantized weights keep their
existing path. No new kernel or per-forward conversion is introduced.

This removes the query input/output FP32 casts and selects the existing BF16
MatMul, which accumulates in FP32. Reduction order may change, so query outputs
and downstream top-k must be checked rather than assuming bitwise equality.
The WK, kpool gate and head-weight FP32 contracts remain unchanged.

## GLM kpool 的投影输入复用

模型的 `ForwardAttnIndexerKpool` 在 BF16 hidden 输入、WK/gate/weights 三组权重均为
FP32 ND 时，只转换一次 hidden，并由三个原有 FP32 MatMul 共享该输入。
WK 输出仍先舍入到 BF16，再执行 LayerNorm；weights 输出仍先舍入到 BF16，再进行
head scaling；gate 保留 FP32。query 投影、cache 压缩和 top-k 的计算语义保持不变。
其他输入和权重配置继续使用原有投影路径，无需新增环境变量或 kernel。

共享输入在三个投影完成后归还运行时 tensor pool。T=8192、hidden=4096 时，这个
FP32 buffer 为 128 MiB；它延长了单次转换结果的生命周期，内存规划必须按完整
Indexer 准备链测量，不能仅凭转换次数减少就推断峰值内存下降。

## 功能概述

DSA indexer 的核心融合算子:在单个 kernel 内完成"indexer 得分计算 + topk 选取"(AIC 算分数、AIV 做 topk)。分核采用**混合策略,由 host 在算子下发前决策**(`csrc/auto_tuner.cpp` 的 `PickIndexerKvSplit`,模型路径在 `XRuntime::PrepareAttn` 每个 forward 执行一次,结果存 `rt._indexerKvSplit`,经 `uint8_t kvSplit` launch 参数传入 kernel):稀疏 query tile 数达到 block 数一半时(`kvSplit=0`),一个 (batch, query tile) 任务整体归属一个 block,该 block 串行走完该 tile 的所有 KV tile,AIC 每算完一个 KV tile 的 scores 通知本 block 的 AIV,各 block 之间完全解耦;tile 数不足 block 数一半时(`kvSplit=1`,典型如少 batch 长 cache 的 decode),退回 (tile, chunk) 粒度平铺分核 + 跨核接力,让空闲 block 也参与并把 chunk 间的 AIC/AIV 流水摊到多核。数学语义(见 `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init` 注释块 `scores = k * q` 与测试 `tests/kernels/test_indexer_topk.py` 的 `run_case` 参考实现,关键字 `torch.einsum("chd,td->cht"` / `scores.clamp(min=0)`):

```plaintext
scores[s,h,t]    = ReLU(sum_d q[s,h,d] * kCache[t,d])    # AIC 第一级 mmad + fixpipe ReLU
index_score[s,t] = sum_h scores[s,h,t] * weight[s,h]     # AIC 第二级 mmad
topkIndices[s,:] = TopK(index_score[s, :p0+1], topK)     # AIV,因果限定候选 [0, p0]
```

其中 `p0` 为该 query token 的**因果边界**(KV 空间下的含自身末位索引)。两个关键语义:

- **因果掩码**:每个 query token 只在先验及自身位置 `[0, p0]` 中选 topK(不含未来),通过按位置截断 `validKvLen` + 尾部 `FLOAT_MIN` 补齐实现(见下文)。`p0` 由 `MapPosToKv(pos)` 给出(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::MapPosToKv`):`compressRatio==1`(token 级 KV)时 `p0 = pos`(含自身);`compressRatio>1`(压缩块级 KV)时 `p0 = (pos+1)/ratio - 1`,即最后一个**已完成**压缩块的末 KV 索引,**排除 token 自身所在未完成块**(首块、`clen==0` 时为 `-1`,表示无有效 KV)。
- **稀疏/稠密分流**:`p0 < topK` 的 token 走稠密注意力(全部先验位置都参加注意力,无需选路),kernel 不为其排序,直接输出**默认模板** `0...topK-1`(升序,覆盖 `[0, topK)`);下游消费时必须过滤掉 `> p0` 的索引——模板头部的前 `min(p0+1, topK)` 项恒为 `[0, p0]` 内的有效位置(`gather_sparse_kv_cache` 依赖此约定)。

与 `indexer_scores` + `topk` 两算子组合相比,本算子把两步融合进同一 launch,并通过 `lastTopk`(KV tile 间的逐位置中转)避免中间大矩阵落盘。可选的 V4.1 candidate 两级 top-k(组粒度预筛)以 `candidate_mode=1/2` 叠加在本算子上(见下文专节)。

**packTail 契约**(`packTail=1`,GLM-5.3 HYBRID_KDA kpool 压缩路径,复刻 native `glm5_next_lightning_indexer` 行布局):此时 `topK` 参数以**池数**传入(indexTopK/indexKpool 整除下取整,`csrc/model.cpp` 的 `ForwardAttnIndexerKpool`),kernel 把每个选中压缩块索引展开为 `kpool` 个连续 token 槽索引,并追加当前池未满部分的 PKI 因果尾部(`kpool-1` 列),行宽 = `topK*kpool + kpool-1`;每行按 `outStride`(行宽向上对齐到 `TOPK_RUN_ALIGN=128` 个 uint32 槽,即 512B)定距写入 `topkIndices`,`topkIndices.shape[1]` 必须等于 `outStride`(host 校验,`csrc/op.cpp` 的 `XliteOpIndexerTopK`)。逻辑行宽之后的 padding 列由 kernel 写 `0xFFFFFFFF`(读作 -1),被下游 attention softmax 的 range mask 过滤;GLM-5.3 典型为 `outWidth=2051`、`outStride=2176`。稠密默认行不再是纯模板 `0...topK-1`:每行尾部 `kpool-1` 列需 patch 当前池 tail token 位置(单模板 UB 整行复制 + `RestorePrevTail`/`BuildTail` 恢复被覆写的模板 lane,见 `csrc/kernels/indexer_topk.h` 的 `StoreDefaultTopkRows`/`BuildTail`)。`reluQk=0` 跳过 per-head ReLU——GLM-5.3 indexer scores 是线性 qbar 聚合,无 DSA 的 ReLU 截断。用例 `tests/kernels/test_indexer_topk_pack_tail.py`。

## 输入输出参数

### GLM prefill score 批量搬出

BF16、32 heads、head_dim=128、compress_ratio=4、packTail开启、candidateMode=0且当前query task多于1行时，score使用4行一组的批量NZ→ND搬出。每个query仍按原来的顺序完成QK、BF16转换和head加权GEMM；每行的有效score保存在一个独立的物理`16×128` FP32 L0C槽位中，只有首行有效。凑满4行或到达query task尾部后，一次Fixpipe按原GM行距写出这些独立矩阵，不合并不同请求或task。

两组score bank交替使用，占64 KiB L0C；QK双缓冲占32 KiB，合计96 KiB。`FIX_M`事件4/5保护score bank从搬出到复用，既有QK/score事件0..3继续用于原路径。最后一个不足4行的组仅搬出有效矩阵；批量搬出后恢复单矩阵NZ2ND配置，所有score完成后才发出原有AIC→AIV通知。GM score布局、workspace和公开参数保持不变。

单query task（包括decode）、其他dtype/head维度以及candidate路径使用原逐行搬出。没有新增服务环境变量。默认索引模板输出不经过score计算，因此短上下文高并发的这部分开销不会由本优化解决。

blueMc 910B4-1 实测（基线官方 master `c4ee939`，修改后本 PR head `ec0ee8c9`；同输入、同页表，`msprof kernel_details.csv` 中 `indexer_topk_bfloat16_t_7` 的设备 kernel Duration，每 shape 7 次取中位数）：GLM-5.3-Flash prefill 形状（B1、32 heads、head_dim=128、kpool=4、pool top-k=512、out_stride=2176、compress_ratio=4、relu_qk=0、pack_tail=1、kv_split=0，q_tile 按模型 `PickIndexerQTile` 取 22/17/24）下，B1/Q8192/prefix57344/block_size=128 由 17.362 ms 降到 9.329 ms（-8.033 ms，-46.3%，1.861×）；Q1024/2048/4096/8192（prefix 57344）分别降 47.6%/47.2%/47.6%/46.3%；prefix 32768/57344/131072（Q8192）分别降 52.2%/46.3%/29.2%；Q4096/prefix8192 降 82.6%（5.757×）；block_size=32 的 B1/Q8192/prefix57344 由 33.797 ms 降到 9.302 ms（-72.5%，3.633×）。公开绑定 `xlite._C.indexer_topk` 端到端（含 host 同步、workspace 获取与 seqPositions 缓存）趋势一致，B1/Q8192/prefix57344 由 17.786 ms 降到 9.582 ms（-46.1%，1.856×）；该端到端收益中的 seqPositions 缓存部分不计入设备 kernel 数据。上述数字只覆盖 `indexer_topk` 算子，不是模型 TTFT；XLite GLM 的 `relu_qk=0` 与原生固定 ReLU 存在计分语义差异。模型级 BF16->FP32 共享 cast、`XLITE_INDEXER_TP_SHARD` 的 TP query 分片、`indexer_expand_pool_topk` 与 `XLITE_INDEXER_QB_BF16` 的收益未计入本表。

正确性回归见`test_indexer_topk_score_batch.py`：覆盖分组尾部、KV分块、混合请求及kv_split，利用单query原路径逐位验证多query结果，并以CPU参考检查选中池质量、因果尾部和padding。

Python 侧调用(`tests/kernels/test_indexer_topk.py`,两种 `kv_split` 全用例覆盖;模型路径由 PrepareAttn 自动决策,standalone 由调用方显式选择):

```python
indexer_topk(
    rt,
    q,
    k_cache,
    weight,
    topk_indices,
    query_start_loc,
    query_lens,
    cached_lens,
    block_tables,
    n_heads,
    head_dim,
    block_size,
    batch,
    topK,
    kv_split=0,  # 0 = serial query-tile mode, 1 = (tile, chunk) relay mode
    k_scale_cache=None,  # C8 必填
    compress_ratio=1,
    q_tile=0,
    pack_tail=0,
    relu_qk=1,  # HYBRID_KDA packTail 契约, 见概述
    out_stride=0,
    candidates=None,  # candidate 两级 top-k(V4.1):mode 1 输出 / mode 2 输入
    candidate_relay=None,  # mode 1 接力 workspace
    candidate_mode=0,  # 0=off, 1=source, 2=consumer
    candidate_topk_blocks=0,  # W = 候选组预算(V4.1: 2048)
    candidate_block_size=0,  # bs = 每组 KV 行数(V4.1: 8)
)
```

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpIndexerTopK`:`topK >= maxNumBlocks*blockSize` 且非 `skipDenseTopk` 且非 `packTail` 时全部行都是稠密,kernel 不必启动,host 侧直接把 `seqPositions` 模板前 `topK` 项 D2D 广播进 `topkIndices` 后返回(`csrc/op.cpp` 的 `XliteOpIndexerTopK`,关键字 `topK >= maxNumBlocks * blockSize` dense-skip D2D 广播段;`packTail` 行尾部列有 tail patch,不能走该捷径);`packTail=1` 时校验 `topkIndices.shape[1] == outStride`(关键字 `topkIndices.shape[1] must be` throw)、展开行宽 `outWidth = topK*kpool + kpool - 1 <= MAX_TOPK_RUN_NUM=2176`(关键字 `packTail output width must be <=`),并按 `outStride = ROUND_UP(outWidth, TOPK_RUN_ALIGN=128)` 计算行距;所有路径都校验 `topK <= MAX_TOPK_NUM=2048`(`csrc/op.cpp` 的 `XliteOpIndexerTopK`,关键字 `if (topK > MAX_TOPK_NUM)` throw)。`maxSeqLen` 不再是 launch 参数:`maxNumBlock`(运行期块数)由 host 取 `blockTables.shape[1]` 传入(V2 表已由 PrepareAttn 收窄到运行期宽度,模型层 `ForwardAttnIndexer` 关键字 `rt._attnBlockTables[0].shape[1]`;standalone/测试入口由 `SliceBlockTableToLens` 从 lens 推导收窄),`blockTableStride = blockTables.stride[0]` 一并传入;`maxSeqLen = MAX(blockSize*maxNumBlock, INIT_MIN_SEQ_POS=102400)` 由 kernel 侧(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init`,关键字 `maxSeqLen = MAX((uint64_t)blockSize * maxNumBlock, INIT_MIN_SEQ_POS)`)推导。host 不校验 `seqPositions` 长度,覆盖范围由 `XModel::Init` 预生成保证(见下)。kernel 签名(`csrc/kernels/indexer_topk.h` 的 `INDEXER_TOPK_FUNC_DEFINE`):

```cpp
indexer_topk_<dtype>(GM_ADDR q, GM_ADDR kCache, GM_ADDR weight, GM_ADDR queryStartLoc,
                     GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR blockTables,
                     GM_ADDR scores, GM_ADDR lastTopk, GM_ADDR seqPositions,
                     GM_ADDR topkIndices, GM_ADDR sync, uint32_t kCacheStride,
                     uint32_t nHeads, uint32_t headDim, uint32_t blockSize, uint32_t batch,
                     uint32_t blockTableStride, uint32_t maxNumBlock, uint32_t topK, uint8_t skipDenseTopk,
                     uint32_t compressRatio, uint32_t weightCols, uint8_t kvSplit,
                     uint8_t qTileOverride, uint8_t packTail, uint8_t reluQk, uint32_t outStride,
                     GM_ADDR candidates, GM_ADDR candidateRelay, uint32_t candidateMode,
                     uint32_t candidateTopkBlocks, uint32_t candidateBlockSize)
```

`packTail=1` 时 `compressRatio` 参数兼作 kpool,host 要求 `compressRatio >= 2`(`csrc/op.cpp` 的 `XliteOpIndexerTopK`);kernel 侧再取 `kpool = MAX(compressRatio, 2)`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init`,关键字 `this->kpool = this->packTail ? MAX(this->compressRatio, 2u) : 0`)。

C8(`int8_t`)入口 `INDEXER_TOPK_C8_FUNC_DEFINE`(`csrc/kernels/indexer_topk.h` 的 `INDEXER_TOPK_C8_FUNC_DEFINE`)签名同构:同样在 `sync` 后接收 `uint32_t k_cache_stride`,在 `uint8_t kvSplit` 之前插入 `GM_ADDR k_scale_cache` 与 `uint32_t k_scale_cache_stride` 两个 C8 专属参,`kvSplit` 之后的 `q_tile_override`/`pack_tail`/`relu_qk`/`out_stride` 及 candidates 尾参(`candidates`/`candidateRelay`/`candidate_mode`/`candidate_topk_blocks`/`candidate_block_size`)与浮点入口完全一致(因果边界语义与浮点路径相同,C8 同样支持压缩块级 KV 与 packTail/candidate 两类可选路径)。

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| q | 输入 | `[total_query_len, nHeads*headDim]` | fp16 / bf16 / int8 | 拼接的 flatten query;C8 为 `[total_query_len, nHeads*128]` |
| kCache | 输入 | `[kvcache_block_num, blockSize, headDim]` | fp16 / bf16 / int8 | paged indexer K cache;C8 为 `[kvcache_block_num,blockSize,1,128]` |
| weight | 输入 | `[total_query_len, nHeads]` 或 `[total_query_len, headDim + nHeads]` | fp16 / bf16 | 头权重,行距由 `weightCols = shape[1]` 决定(op.cpp 派生并校验):稠密 `[T, nHeads]` 从每行第 0 列起(C8 的 scaledWeights 已乘 Q scale;CXA bf16 的独立 head weights);DSA 融合 kw `[T, headDim+nHeads]` 尾对齐于每行第 headDim 列起。内核按 `wOffset = qto*weightCols + (weightCols-nHeads)` 寻址 |
| queryStartLoc | 输入 | `[batch]` | int32 | 各 batch query 起始偏移 |
| queryLens / cachedLens | 输入 | `[batch]` | int32 | 各 batch query / 已缓存长度;token 绝对位置 `pos = cachedLens[i] + 段内偏移`,经 `MapPosToKv` 映射为 KV 空间因果边界 `p0` |
| blockTables | 输入 | `[rows >= batch, blockTableStride]` | int32 | 逻辑块 → 物理块映射;持久化缓冲,行跨度为分配跨度,仅每行 lens 推导的有效前缀被读取;行跨度 `blockTableStride` 仅用于行寻址 |
| scores | workspace | `[2 * block_num * MAX_INDEXER_Q_TILE_LEN, MAX_INDEXER_KV_TILE_LEN]` 视作 `[block_num][2][MAX_INDEXER_Q_TILE_LEN * 4096]` | fp16 / bf16 / fp32 | C8 使用 fp32;AIC→AIV 的得分中转缓冲,乒乓两份,每 block 一段(见下文布局) |
| lastTopk | workspace | `[total_query_len, 2*topK]`(uint32 对) | uint32 | KV tile 间的 topk 中转缓冲:处理非末 KV tile 时,把该 query token 当前累积的全局 topK 候选(值+索引对)写出,下一个 KV tile 读回融合——`kvSplit=0` 时下一个 tile 属同一核(行独占,无竞争),`kvSplit=1` 时属于接办该 chunk 的下一个 block(经 `sync` 接力同步) |
| sync | workspace | `[AIV_TO_AIC*block_num]` | int32 | 核间接力同步 flag 数组(每核 `AIV_TO_AIC=2` 个,对应 2 个 subblock),仅 `kvSplit=1` 模式使用;`kvSplit=0` 模式下分配与清零照常但 kernel 不触碰 |
| kvSplit | — | 标量 | uint8 | 分核模式,host 下发前由 `PickIndexerKvSplit` 决策(模型路径:PrepareAttn 存 `rt._indexerKvSplit`;standalone 入口:外部显式传入 `kv_split`):`0` = 串行 tile 模式(稀疏 query tile 数 ≥ block_num/2),`1` = chunk 平铺 + 跨核接力模式(稀疏 query tile 数 < block_num/2) |
| seqPositions | 输入 | `[max(max(blockSize*maxNumBlock, INIT_MIN_SEQ_POS), topK)]` | int32(uint32 语义) | `arange(...)` 恒等索引表,由 host 侧(`csrc/_C.cpp` `IndexerTopK` / `csrc/model.cpp` `XModel::Init`)预先生成;长度必须覆盖 kernel 侧推导的 `maxSeqLen = MAX(blockSize*maxNumBlock, INIT_MIN_SEQ_POS=102400)`(host 侧 `XliteOpIndexerTopK` 不校验长度,由 `XModel::Init` 预生成保证覆盖)。`XModel::Init` 按 `MAX(INIT_MIN_SEQ_POS, ROUND_UP(max_seq_len, blockSize))` 一次性预生成。AIV 每个 subblock 搬入属于自己的一段,之后按 `kvOffset` 增量推进;同时它也是稠密行模板的来源——首个 `outStride` 项(非 packTail 时等于 `topK`)即 `0...outStride-1`,packTail 的尾部列再由 kernel 补 -1(模板 writer 核整体搬入 UB `defaultTopkIndices`,见下文) |
| topkIndices | 输出 | 非 packTail `[total_query_len, topK]`;packTail `[total_query_len, outStride]` | int32(uint32 语义) | 每 query token 的 topK 索引,**按索引升序**(最小 id 在前)排列,所有行有效。`p0 >= topK` 的稀疏行是真实 topK(候选满 `topK` 个,全部落在 `[0, p0]`);`p0 < topK` 的稠密行是默认模板 `0...topK-1`,其中 `> p0` 的表项无效,下游必须过滤——模板头部的前 `min(p0+1, topK)` 项恒为有效位置(`gather_sparse_kv_cache` 依赖此约定做头部有效收集)。`packTail=1` 时 `topK` 为池数,行内前 `topK*kpool` 项为展开后的 token 槽、末尾 `kpool-1` 列为当前池 tail,之后到 `outStride` 的 128 槽 padding 为 -1,见概述 packTail 契约 |
| kScaleCache | 输入(C8) | `[kvcache_block_num,blockSize,1,1]` | fp16 | 与 K cache 同分页布局;Python 参数为 `k_scale_cache`。DSV4 的原生池把 K 与 scale 按页打包进同一分配(scale 视图带 storage_offset、stride[0] = 每 block 字节数/2),允许 pitch |
| kCacheStride | — | 标量 | uint32 | kCache 的 dim-0 跨度(元素数);连续时等于 blockSize×headDim(C8 为 blockSize×128),非连续时由宿主传入真实跨距 |
| kScaleCacheStride | — | 标量(C8) | uint32 | kScaleCache 的 dim-0 跨度(fp16 元素数);dense 池传 0,内核以 `MAX(kScaleCacheStride, blockSize)` 守护后退化为 block 内连续寻址。核内 scale 读取为 `kScaleCache + block*kScaleCacheStride`(块内连续),打包页的 storage_offset 常量偏移由基指针吸收 |
| nHeads / headDim / blockSize / batch / topK / skipDenseTopk | — | 标量 | uint32 / uint8 | 测试配置:nHeads=64, headDim=128, blockSize=128, topK ∈ {512, 2048};host 校验 `nHeads` 为 16 的倍数且 ≤64、`headDim` 为 16 的倍数且 ≤128(C8 额外 `%32`,见下节)、`blockSize` 为 16 的倍数且 ≤128 并整除 `MAX_INDEXER_KV_TILE_LEN=4096`(`csrc/op.cpp` 的 `XliteOpIndexerTopK`,关键字 `nHeads == 0`、`nHeads % 16 != 0`、`nHeads > 64` 共通校验段);约束 `topK <= MAX_TOPK_NUM=2048`、`kvLen <= MAX_INDEXER_KV_TILE_LEN=4096`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `assert(kvLen <= MAX_INDEXER_KV_TILE_LEN && topK <= MAX_TOPK_NUM)`)。`skipDenseTopk=1` 时不写稠密模板(旧行为,稠密行内容不定),默认 0 |
| compressRatio | — | 标量 | uint32 | KV 压缩比:`1`=token 级 KV(因果含自身);`>1`=压缩块级 KV,`MapPosToKv` 把 token 位置映射到已完成压缩块边界(因果排除自身未完成块)。host 由模型层传入(`csrc/op.cpp` 的 `XliteOpIndexerTopK`,浮点路径 `launchKernel(rt.aicNum, ...)` 与 C8 路径 `aclrtlaunch_indexer_topk_int8_t` 末尾均传 `compressRatio` 实参)。`packTail=1` 时兼作 kpool(需 ≥2) |
| packTail | — | 标量 | uint8(0/1) | 1 = 展开选中压缩块为 `kpool` 个 token 槽索引并追加 PKI 因果尾,输出行宽 `topK*kpool+kpool-1`(见概述 packTail 契约);默认 0 = 行宽 `topK` 的旧语义 |
| outStride | — | 标量 | uint32 | `topkIndices` 的行距(uint32 词数);`packTail=1` 时必须为行宽向上对齐到 `TOPK_RUN_ALIGN=128` 槽(512B)的 pitch,`topkIndices.shape[1] == outStride` 由 host 校验;`packTail=0` 时省缺 0,op 内解析为 `topK`(旧行为) |
| reluQk | — | 标量 | uint8(0/1) | AIC 得分融合是否施加 per-head ReLU;默认 1(兼容 DSA 语义);GLM-5.3 indexer scores 为线性 qbar 聚合,`reluQk=0` 跳过(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAicIndexerScores`,关键字 `reluEn=`) |
| candidates | 输出(mode 1)/ 输入(mode 2) | `[total_query_len, candidateTopkBlocks]` | int32 | candidate 两级 top-k 的候选组 id 行:mode 1 输出(升序 + `-1` 补尾;`p0 < topK` 的稠密行为 `[0, gTotal)` 升序 + `-1` 补尾,`gTotal = (p0+bs)/bs`,压缩路径 `p0=-1` 无有效 KV 时全 `-1`),mode 2 读入做非候选降级;`candidate_mode=0` 时忽略 |
| candidateRelay | workspace | `[batchedTokens, 2*candidateTopkBlocks]` | int32(uint32 对) | mode 1 专用:KV chunk 间候选(组最大值+组 id 对)的接力缓冲,同核 GM ping(见下文专节);mode 1 下 `kvSplit` 恒被 op 级强制为 0 |
| candidateMode | — | 标量 | uint32 | `0`=关闭(默认);`1`=source(输出候选行);`2`=consumer(按候选行降级非候选得分) |
| candidateTopkBlocks | — | 标量 | uint32 | W:每行候选组预算(V4.1: 2048);mode 1 要求 `W <= MAX_TOPK_NUM=2048` **且为 8 的倍数**(emit 在 `mrgSortBuf1Ub`/`totalSortUb` 内置的 VEC 暂存基址 `+W`/`+2W`/`+3W` 浮点偏移须保持 32B 对齐,等价于 `4W` 字节被 32 整除),host 校验 |
| candidateBlockSize | — | 标量 | uint32 | bs:每组 KV 行数(V4.1: 8);两模式公共门要求 `bs == 8`——mode 2 的掩码广播 `vbrcb` 把位置 p 映到组 p/8(硬编码 8 行/组),mode 1 的组布局/D1 借用按 `G=512` 组/`bs=8` 排布,且组不跨 KV chunk 边界 |

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
|---|---|---|
| `indexer_topk_bfloat16_t` | `csrc/kernels/indexer_topk_bfloat16_t.cpp` | q/kCache/weight/scores 全 bf16 |
| `indexer_topk_float16_t` | `csrc/kernels/indexer_topk_float16_t.cpp` | 全 fp16 |
| `indexer_topk_int8_t` | `csrc/kernels/indexer_topk_int8_t.cpp` | Q/K 为 int8,weight/K scale 为 fp16,scores 为 fp32 |

dtype 分派见 `csrc/op.cpp` 的 `XliteOpIndexerTopK`(`csrc/op.cpp` 的 `XliteOpIndexerTopK`,关键字 浮点 dtype 分派段 `EachXDtype(FP16, q, kCache, weight, scores)` / `EachXDtype(BF16, ...)`;C8 路径段关键字 `if (kCache.dtype == INT8)`)。浮点路径要求 q/kCache/weight/scores 同 dtype。

host 对**所有 dtype** 共通校验 `nHeads` 为 16 的倍数且 ≤64、`blockSize` 为 16 的倍数、≤128 且整除 `MAX_INDEXER_KV_TILE_LEN=4096`、`headDim` 为 16 的倍数且 ≤128(`csrc/op.cpp` 的 `XliteOpIndexerTopK`,关键字 `nHeads == 0 || nHeads % 16 != 0 || nHeads > 64` 共通校验段;kernel 侧另有 L0C 容量断言 `assert(nHeads <= 64 && blockSize <= 128)`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init`,关键字 `m0/n0 caps come from L0C capacity`);C8 路径(`if (kCache.dtype == INT8)`)额外要求 `headDim % 32 == 0`(关键字 `INT8 K cache requires headDim % 32 == 0`)及 `kScaleCache` 非空、`q` 为 INT8、`weight`/`kScaleCache` 为 FP16、`scores` 为 FP32;`topK` 仅约束 `≤ MAX_TOPK_NUM=2048`(不再要求 32 倍数)。C8 典型配置为 32 个 head、headDim=128;内核入口额外接收 `k_scale_cache`。QK 用 int32 累加,经 `FP16(relu(dot)/1024)` 后与 weight 相乘,得到 fp32 scores;AIV 乘 K scale 后使用相同的因果遮罩和 Top-K。

## 实现原理

本算子是混合核(`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init`,关键字 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`):每个 block 配 1 个 AIC(Cube,算得分)+ 2 个 AIV(Vector,topk,`AIV_TO_AIC=2`,`csrc/kernels/indexer_topk.h` 的 `AIV_TO_AIC` 宏,关键字 `#define AIV_TO_AIC 2u`)。AIC 与 AIV 通过 AscendC `CrossCoreSetFlag<2, PIPE_FIX/PIPE_MTE2>` / `CrossCoreWaitFlag` 组内同步(原 `ffts_cross_core_sync`/`wait_flag_dev`,R15-2 换出、指令逐位等价;`mode=2` 编码进模板实参,flag 定义 `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `a2vSyncFlag` / `v2aSyncFlag` flag 定义段(两侧统一为裸 flag id);置位点关键字 `CrossCoreSetFlag<2, PIPE_MTE2>` 与 `CrossCoreSetFlag<2, PIPE_FIX>`):flag 0/1 由 AIC 置位表示某乒乓 scores 缓冲就绪,flag 2/3 由 AIV 置位表示缓冲已消费完毕。

### 混合分核策略、稠密/未来 chunk 跳过与 scores workspace 布局

**模式自判**(host 下发前,每个 forward 一次):`PrepareAttn` 先用 `PickIndexerQTile`(`csrc/auto_tuner.cpp`)选定本 forward 的 query tile 长度(见下),再由 `PickIndexerKvSplit`(`csrc/auto_tuner.cpp` 的 `PickIndexerKvSplit`)以同一 tile 统计**稀疏 query tile 数** `sparseTiles`——对每个 query tile,若其末 token 因果边界 `p0End >= topK`(稀疏,`p0End` 复刻 kernel 的 `MapPosToKv`:ratio≤1 为 token 位置、否则为已完成压缩块边界)则计数加一;`kvSplit = sparseTiles < blockNum / 2`。**不能按 (tile, chunk) 任务数判**——少 tile 多 chunk 的长 cache decode(如 batch=1 cachedLen≥10 万)任务数足以过关,但串行模式只会用 1 个核;阈值取**半满**(blockNum/2)而非满 block 是 910B 同窗交替 A/B 的实测结论:sparseTiles 超过 block 数一半后,各 tile 的 chunk 接力链会在同一批 block 上排队(每 chunk q/w L1 重载 + 跨核 topK 接力),而串行模式此时已满宽度且对 batch 平坦(decode 并发翻转点 ≈ block_num/2:8 并发 64k-KV 时 split 快 24%,12/16 并发反慢 16%/34%,16 并发 64k 下 split 492.4us vs 串行 366.1us),故 [blockNum/2, blockNum) 区间应留在串行模式。调用点:模型路径在 `XRuntime::PrepareAttn`(host 镜像 `rt._hostLens`/`rt._cachedLensHost` 上计算,无 D2H,结果存 `rt._indexerKvSplit`,DSA 取 ratio=1、CXA 取 indexer 层的 ratio=4),`csrc/op.cpp` 的 `XliteOpIndexerTopK` 只透传 launch(launch 用的 block 数即决策比较的 `rt.aicNum`);standalone 入口(`csrc/_C.cpp` 的 `IndexerTopK`)没有 PrepareAttn,由外部通过 `kv_split`/`q_tile` 参数显式传入(测试 `tests/kernels/test_indexer_topk.py` 双模式×tile 全用例覆盖;perf 脚本 `tests/perf/indexer_topk.py` 用 `-S 0/1`/`-Q` 选择)。CP 路径(`ForwardAttnMLAV2DsaCp`)同样消费 `rt._indexerKvSplit`(按全局 lens 决策)。**有意不按 rank 重判**:CP 跑的是 prefill 宽 tile,窗口内(全局 ≥blockNum/2 串行而本 rank 切片后 <blockNum/2)的实测(910B, tile=22, S0/S1 交替中位数)表明宽 tile 下 S0/S1 优劣由 KV chunk 链长主导、与本 rank tile 数无关——cl=65536(8 chunk)split 劣 16~43%,cl=16384(2 chunk)split 优 8~12%,cl=4096(1 chunk)持平;`blockNum/2` 翻转点是 decode 薄 tile(ql=1)的实测结论,不能外推到宽 tile(曾按 rank 重判的 99fdcf83 已实测证伪并回退)。**CXA(ratio=4)同样消费该半满阈值,但实测网格未覆盖 ratio=4**(A/B 网格全部按 ratio=1/DSA 标定——41 例可测负载,10 例同噪声 tie、31 例分出胜负,其中旧阈值判错 3、新阈值 0 错;standalone 绑定的 `compress_ratio` 参数 perf 脚本从未透传):ratio=4 下 kCache 行为压缩块,同 token 位置的 KV 链长约为 DSA 的 1/4,`MapPosToKv` 使稀疏判定移动到 `cl ≳ 4·topK` token——半满翻转点在 CXA 的链长坐标下未标定,已知链长会移动翻转点(见上 CP 段实测),故窗口 [blockNum/2, blockNum) 内的 CXA 负载(长 cache CXA decode、≥12 稀疏 tile 的 CXA prefill)的翻转点可能不在半满;调 CXA 前须先按 ratio=4 补标定(`tests/perf/indexer_topk.py` 加 `compress_ratio` 透传即可,绑定已支持)。两种模式:

- **`kvSplit=0`(串行 tile 模式,稀疏 query tile 数 ≥ block_num/2,prefill/大 batch)**:`Run`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`)按 batch 枚举任务,一个任务 = 一个 (batch, query tile),`totalIdx` 只对非稠密 tile 递增,再按 `totalIdx % block_num == block_idx` 静态分配(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `totalIdx++; if (totalIdx % block_num != block_idx) { continue; }`);分到任务的 block 在内层循环串行走完该 tile 的所有 KV tile(`for (int kvOffset = 0; kvOffset <= queryPosEndKvBound; kvOffset += tileSizeOfCachedKV)`),核间无任何同步与数据依赖;
- **`kvSplit=1`(chunk 平铺模式,稀疏 query tile 数 < block_num/2,典型为少 batch 长 cache 的 decode)**:退回 `(query tile, KV tile)` 平铺任务,`kvNumMax = DIV_ROUND_UP(nKv, tileSizeOfCachedKV)`(`nKv = MapPosToKv(cachedLen + queryLen - 1) + 1`),任务按 `totalIdx % block_num` 轮转分核让空闲 block 参与,相邻 chunk 靠跨核接力传递 topK(见下文),chunk 间的 AIC/AIV 流水摊到多个 block 上;**跳过的 chunk 不消耗全局任务号**(`totalIdx` 只在任务有效时递增),核间不留"空任务"空洞;
- `queryTileSize`(编译期默认 `MAX_INDEXER_Q_TILE_LEN = 24`,与 nHeads 无关;`csrc/kernels/kernel_param.h` 的 `MAX_INDEXER_Q_TILE_LEN`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init` 由 `qTileOverride` 覆写、`IndexerTopK::Run` 读 `this->queryTileSize`)——query 维按 tile 长度切 tile,`queryNum = DIV_ROUND_UP(queryLen, queryTileSize)`,AIC 的 q/weight L1 缓冲亦按 `MAX_INDEXER_Q_TILE_LEN` token 上限分配。tile 长度由 host 每 forward 一次的 `PickIndexerQTile`(`csrc/auto_tuner.cpp`)按批内最大稀疏 prefill qlen 分档:≤2048 → 22、≤4096 → 17、decode-only 与 >4096 → 编译期默认 24(910B 实测 chunked prefill/混合批快 3.2%/6.9%;tile 25 较 24 回退 1.6-2.8%,故上限档维持 24);模型路径决策结果存 `rt._indexerQTile` 透传 launch,standalone 入口用 `q_tile` 参数显式指定(0 = 默认,> `MAX_INDEXER_Q_TILE_LEN` 抛错拒绝);KV tile 大小 `tileSizeOfCachedKV = ROUND_UP(INDEXER_KV_TILE_LEN=4096, SORT_BLOCK_SIZE=32)`(`csrc/kernels/indexer_topk.h` 的 `INDEXER_KV_TILE_LEN` 宏 与 `IndexerTopK::Init` 中 `tileSizeOfCachedKV = ROUND_UP(INDEXER_KV_TILE_LEN, SORT_BLOCK_SIZE)`),受两条编译期 `static_assert` 约束:`INDEXER_KV_TILE_LEN ≤ MAX_INDEXER_KV_TILE_LEN` 与 `INDEXER_KV_TILE_LEN > MAX_TOPK_NUM`(`csrc/kernels/indexer_topk.h` 的 `INDEXER_KV_TILE_LEN` 编译期断言,关键字 `static_assert(INDEXER_KV_TILE_LEN`——后者保证非 final 位置恒为稀疏行,是下文 EVENT_ID5 fence 1:1 配对证明的前提)。`compressRatio>1` 时 kCache 每行对应一个压缩块,`MapPosToKv` 把 token 末位映射到压缩块空间。

每个 (batch, query tile) 任务的**稠密模板写出与跳过**(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `assignedDefaultTopk` 模板写出 + `queryPosEndKvBound` 跳过段),`queryPosBase = cachedLen + queryOffset` 为该 tile 首 token 的绝对位置,`queryPosEnd`(含)为末 token 位置,`queryPosEndKvBound = MapPosToKv(queryPosEnd)` 为其 KV 空间因果边界:

1. **稠密行模板写出**:每个 AIV subblock 都会枚举到所有任务,但只有指定的模板 writer(`assignedDefaultTopk = !skipDenseTopk && blockIdx == block_num-1 && subBlockIdx == AIV_TO_AIC-1`,即最后一个核的 subblock 1,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `bool assignedDefaultTopk = !skipDenseTopk && blockIdx == block_num - 1 && subBlockIdx == AIV_TO_AIC - 1`)在 `MapPosToKv(queryPosBase) < topK` 时,把默认模板 `0...topK-1` 逐行复制到该 tile **稠密前缀**的各行(行内 `MapPosToKv(queryPosBase + i) >= topK` 即 `break`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `if (MapPosToKv(queryPosBase + i) >= (int32_t)topK) { break; }`)——只写 `p0 < topK` 的行,混合 tile 的稀疏行(后续做真实 topk)不被覆盖。此检查在跳过判断**之前**进行,保证整块稠密的 tile 也被覆盖;`kvSplit=1` 的平铺展开下额外带 `kvOffset == 0` 守卫(tile 的 chunk0 任务时写,tile 级一次),`kvSplit=0` 的 tile 循环天然每 tile 一次;
2. **稠密/未来 chunk 跳过**:`kvSplit=0` 时 `queryPosEndKvBound < topK`(整 tile 稠密,每个 token 的因果边界都 `< topK`)直接 `continue`,不消耗全局任务号(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `if (queryPosEndKvBound < (int32_t)topK) { continue; }`);`kvSplit=1` 时沿用平铺跳过 `queryPosEndKvBound < topK || queryPosEndKvBound < kvOffset` → `idx = NEXT_MULTIPLE(idx, kvNumMax)` 跳到下一个 query tile(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `idx = NEXT_MULTIPLE(idx, kvNumMax)`),稠密/未来 chunk 不消耗任务号,核间不留空任务空洞;
3. `kvLen = MIN(tileSizeOfCachedKV, queryPosEndKvBound - kvOffset + 1)`:KV tile 只需覆盖到 tile 末 token 的因果边界为止(最后一个 KV tile 通常不满)。混合 tile(稠密行与稀疏行并存)的稠密行在 `RunAivTopk` 内直接跳过(模板已由 writer 写出,见下文)。

两种模式共用同一个 `(query tile, KV tile)` 执行体 `RunTaskChunk`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunTaskChunk`):AIC 侧 `kvSplit=1` 时每个工作项都重载 q/w 进 L1(chunk 散在不同 block,无法复用),`kvSplit=0` 时每 tile 只在其首个 chunk 加载一次(守卫 `if (kvSplit || kvOffset == 0)`,q/w 的 `CopyGmToL1Nd2Nz` 内联于此,见下节);AIV 侧两 subblock 均分 query 行。

`scores` workspace 布局(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init`,关键字 `scores[0]`/`scores[1]` SetGlobalBuffer 段 `block_idx * MAX_INDEXER_Q_TILE_LEN * tileSizeOfCachedKV`):大小为 `[block_num][2][MAX_INDEXER_Q_TILE_LEN * 4096]` 的 dtype 数组,第 `b` 个核的第 `p` 份乒乓缓冲位于偏移 `(b + p*block_num) * MAX_INDEXER_Q_TILE_LEN * 4096`。每份缓冲按 `[queryTileSize 行, 4096 列]` 行主序存放(行距 `tileSizeOfCachedKV`),即一个 query tile × KV tile 的 index_score 矩阵。AIV 持续经 `lastTopk` 在相邻 KV tile 间逐 token 传递累积 topK(见下文),这是本算子区别于 `indexer_scores` 的关键。

### AIC 侧:RunAicIndexerScores(逐 token 两级 mmad + MTE2/MTE1/FIX 乒乓流水)

`RunAicIndexerScores`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAicIndexerScores`)仍是 `indexer_scores` 的两级 mmad 结构(QK → 加权求和),但第一级改为**逐 query token** 发起(mmad 分形 `m0=blockSize, n0=nHeads, k0=headDim`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init` 注释块),并以 MTE2/MTE1/FIX 事件链的块级、token 级双层乒乓把拷贝与计算重叠起来:

- **q 与 weight 的 GM→L1 加载由 `RunTaskChunk` 统一发起**(至多 24 token:`queryTaskLen*nHeads*headDim` 与 `queryTaskLen*nHeads` 一次性 `CopyGmToL1Nd2Nz` 进单份 `ql1Buf`/`wl1Buf`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunTaskChunk`,关键字 `copy q (queryTaskLen, nHeads, headDim) to L1`,守卫 `if (kvSplit || kvOffset == 0)`):`kvSplit=0` 时同一 tile 的所有 KV tile 串行处理且共享同一 query tile,仅首个 chunk 加载一次;`kvSplit=1` 时 tile 的 chunk 散在不同 block,每个工作项都需重载;
- **块级乒乓(MTE2)**:KV 粒度是 blockSize 的物理 cache 块,一个 tile 内按 `mLoop = DIV_ROUND_UP(kvLen, blockSize)` 循环,通过 `blockTable[mIdx + mIdxStart]`(`mIdxStart = kvOffset/blockSize`)逐块取 K 进乒乓 `kl1Buf[kPingpong]`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAicIndexerScores`,关键字 `int mIdxStart = kvOffset / blockSize` / `uint32_t block = blockTable.GetValue((uint32_t)(mIdx + mIdxStart))`)——下一块的 GM→L1 与本块的逐 token 计算重叠;
- **token 级乒乓(MTE1/M/FIX 双事件族)**:块内逐 token 处理,两组事件族交替——族 0/1(q 行 L0B `l0bBuf`、QK 结果 L0C `qkl0cBuf`)与族 2/3(weight 行 L0A `wl0aBuf`、QK 结果 L1 `kql1Buf`、scores L0B `kql0bBuf`、scores L0C `l0cBuf`)。先行段(`if (queryLen != 0)`)发出 token 0 的整条 QK 链(L0B/L0A 拷贝 → mmad → FIX→`kql1Buf`);此后循环内迭代 q 先经 `if (q + 1 < queryLen)` 把 token q+1 的 QK 链预取进 `next = 1 - curr` 组,再消费 `curr` 组做第二级 scores mmad(`m0=MBLOCKSIZE=16, n0=blockSize, k0=nHeads`)并 `CopyToGm` 输出 `(1, mSize)` 行到 `scores[q * tileSizeOfCachedKV + mOffset]`——token q 的 scores 相与 token q+1 的 QK 相重叠(关键字 `int next = 1 - curr` 预取段 / 第二级 `CalMmad(l0cBuf[curr], wl0aBuf[curr], kql0bBuf[curr], MBLOCKSIZE, wnBlockPad, nHeads, true)` 消费段);
- K 进 L0A 的 `l0aBuf` 为单份缓冲(事件 4):QK mmad 以它为 A 操作数,按块串行,M 与 MTE1 通过 EVENT_ID4 互斥(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAicIndexerScores`,关键字 `CopyToL0ACol(l0aBuf, kl1Buf[kPingpong]`);
- **从 Nd2Nz 布局的 L1 读 q/weight 须带列块步距**:`CopyToL0ACol`/`CopyToL0BCol`(`csrc/kernels/kernel_macro.h`)新增可选参 `srcNzC0Stride`,q 搬运传 `nTotalBlockPad`、weight 搬运传 `wmBlockPad` 按 NZ 列块步距寻址(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAicIndexerScores`,关键字 `CopyToL0BCol(l0bBuf[curr], ql1Buf, nBlockNum, 0, kBlockNum, nTotalBlockPad)`);省缺 0 保持旧的连续布局语义,`indexer_scores` 等既有调用不受影响;
- **ReLU 融合进 L0C→L1 搬运**:per-head QK 得分在 `CopyL0CToL1` 下 L0C 时以 `reluEn` 过滤(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAicIndexerScores`,关键字 `CopyL0CToL1(..., 1.0f / 1024.0f, this->reluQk)` C8 路径 / `CopyL0CToL1(..., /*reluEn=*/this->reluQk)` 浮点路径;C8 路径以 `1/1024` 缩放取整),即每头得分先过 `max(x, 0)` 再进第二级加权求和——DSA indexer 定义中的负得分截断,不占额外向量指令;`reluQk=0` 时该过滤整体关闭(GLM-5.3 线性聚合);
- L1/L0 布局:ql1/wl1 任务级单份(事件 4,24 token 上限);kl1 乒乓(事件 0/1,与 `indexer_scores` 一致),kql1 乒乓(事件 2/3,indexer_scores 为 0/1);l0aBuf 单份(事件 4),l0bBuf 乒乓(事件 0/1),wl0aBuf/kql0bBuf/l0cBuf 乒乓(事件 2/3),qkl0cBuf 乒乓(事件 0/1)——L0C 不再是 QK 与 scores 共享的单份 CO1,两相各有独立乒乓。AIC 完成后 `CrossCoreSetFlag<2, PIPE_FIX>((uint16_t)a2vSyncFlag[curr])` 通知 AIV(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunTaskChunk`,关键字 `CrossCoreSetFlag<2, PIPE_FIX>`)。

### AIV 侧:RunAivTopk —— 逐位置因果 topk + 分块排序 + 归并 + 跨 KV tile 融合

`RunAivTopk`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`)参数 `queryPosBase` 为该 subblock 分到的首 query token 的绝对位置;`lastTopk`/`topkIndices` 两个 GM 形参以**按行偏移的子视图**传入(`RunTaskChunk` 侧 `GmView(lastTopkGm + lastTopkRow*2*topK)` / `GmView(topkIndicesGm + lastTopkRow*outStride)`,行基址由调用方承担),函数体内行号相对该基址寻址——曾改为成员直连 `GmView` 导致 candidate mode 1 对 `lastTopkRow > 0` 的任务块读写整体错位,后恢复参数视图形态。对 tile 内每个 query token(`nWorkPerCore = DIV_ROUND_UP(nWork, 2)`,2 个 subblock 均分 query 行,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `int nWorkPerCore = DIV_ROUND_UP(nWork, 2)`):

**逐位置因果截断**(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `int p0 = MapPosToKv(queryPosBase + idx)` / `int validKvLen = MIN(p0 - kvOffset + 1, kvLen)` 因果截断段):

- `p0 = MapPosToKv(queryPosBase + idx)`,候选只含 `[kvOffset, kvOffset + validKvLen)`,其中 `validKvLen = MIN(p0 - kvOffset + 1, kvLen)`——同一 KV tile 内不同 query token 的有效长度随位置递增,"未来"位置(`> p0`)不进入排序,等价于因果掩码;`compressRatio>1` 时 `p0` 取已完成压缩块边界,故一个压缩块内所有 token 共享同一 `p0`(块内因果等价);
- **稠密行跳过**:`p0 < topK` 的稠密行(混合 chunk 内)不进入排序,直接 `continue`——其默认模板已由模板 writer 在任务枚举阶段写出(见上文);`skipDenseTopk=1` 时旧有稠密行同样被跳过,内容不定(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `if (p0 < (int32_t)topK || validKvLen <= 0) { continue; }` 稠密行跳过);
- `validKvLen <= 0`(该 token 的全部先验位置已在更早的 KV chunk 覆盖)同样直接 `continue`;
- `isFirst = kvOffset <= 0`(tile 的首 KV tile,无需融合上一 tile 结果);`isFinal = kvOffset + validKvLen > p0`(该 tile 覆盖到 token 自身位置,是末 tile,负责写出最终 topk)。

**UB 布局**(Init 中一次性排布为成员缓冲,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init`(`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫的 UB 布局段,关键字 `totalSort`/`mrgSortBuf1`/`sortIndices`/`defaultTopkIndices`/`in[2]`/`lastSort[2]`/`out[2]`/`mrgSortBuf0`),总大小受 `assert(off <= invoff)` 约束)。排序/得分 UB 槽位全部持有**裸 `__ubuf__` 指针成员**(`in`/`lastSort`/`out`/`mrgSortBuf0`/`mrgSortBuf1`/`totalSort`/`sortIndices`/`defaultTopkIndices`),每个使用点经 `UbView` 就地重绑常量位置视图(auto-sync 修复:LocalTensor 成员/数组会把位置洗成运行期 load,武装 `--cce-auto-sync`);`outElems` 等元素计数随成员保存;`mrgSortBuf0` 的 float+uint32 双 dtype 面、`sortIndices` 的 uint32+int32 面、`lastSort`/`totalSort` 的 u32 面(供与 GM 的同 dtype `DataCopyPad`)都在调用点经 `ReinterpretCast`/`UbView` 现场派生:

| 缓冲 | 大小 | 用途 |
|---|---|---|
| `totalSort` | `MAX_TOPK_NUM*4*float` | 融合后的全局 topK 候选(值+索引交错对,故 4 倍) |
| `mrgSortBuf1` | `MAX_INDEXER_KV_TILE_LEN*2*float` | vbitsort 归并工作区(与 `mrgSortBuf0` 分置两端避免 bank conflict) |
| `sortIndices` | `MAX_INDEXER_KV_TILE_LEN` 个 u32 | 全局索引表(单份,非乒乓;见下) |
| `defaultTopkIndices` | `outStride` 个 u32 | 稠密行默认模板,`outStride = ROUND_UP(topK*kpool + kpool - 1, 128)`(非 packTail 时等于 `topK`);packTail 行在模板末尾补 tail,padding 为 -1 |
| `in[2]` | 各 `MAX_INDEXER_KV_TILE_LEN` 个 WeightDtype | 乒乓:浮点路径搬入得分,C8 搬入 K scale |
| `lastSort[2]` | 各 `MAX_TOPK_NUM*2*float` | 乒乓:上一 KV tile 传来的 topK 候选 |
| `out[2]` | 各 `max(outStride, MAX_TOPK_NUM)` 个 u32 | 乒乓:最终结果按完整 `outStride` 搬出(packTail 行宽扩展到 128 槽对齐) |
| `mrgSortBuf0` | `MAX_INDEXER_KV_TILE_LEN*2*float` | 计算区,置于 `UB_SIZE` 向下(高地址) |

C8 的 fp32 scores 直接搬入 `mrgSortBuf0`,`in[0]/in[1]` 交替暂存 fp16 K scale。先搬入当前 query 可见的 K scale,再等待排序工作区并搬入 scores,通过 MTE2→V `EVENT_ID0 + curr` 等待搬运完成。缩放后重新填充排序尾部。

`MAX_TOPK_NUM=2048`、`MAX_TOPK_RUN_NUM=2176` 与 `MAX_INDEXER_KV_TILE_LEN=4096`(均定义于 `csrc/kernels/kernel_param.h` 的 `MAX_INDEXER_KV_TILE_LEN` / `MAX_TOPK_NUM` / `MAX_TOPK_RUN_NUM`)正是这套 UB 布局的容量上限来源,因此 host 侧强制 `topK <= 2048`,并在 packTail 时额外强制 `outWidth <= MAX_TOPK_RUN_NUM`(`csrc/op.cpp` 的 `XliteOpIndexerTopK`,关键字 `if (topK > MAX_TOPK_NUM)` / `packTail output width must be <=` throw)。

**索引表分段搬入 + 增量推进**:`Run` 启动时,每个 subblock 依据 `(blockIdx*2 + subBlockIdx) % max(1, maxSeqLen/4096)` 从 `seqPositions` 搬入**属于自己的** `MIN(4096, maxSeqLen)` 项(`sortIndicesStart`/`sortIndicesBytes`;`maxSeqLen < 4096` 时所有核共享首段),其中 `maxSeqLen = MAX(blockSize*maxNumBlock, INIT_MIN_SEQ_POS)` 由核内从 launch 参数 `maxNumBlock`(运行期块数,由 lens 推导)计算,再通过 EVENT_ID4 搬入同步;之后每个任务若 `kvOffset` 相对 `sortIndicesStart` 推进了 `idxDiff`,用一条 `Adds`(int32 视图,`sortIndicesRepeats`×64 全宽 count 包络的 Level-0 `isSetMask=false` 形态——掩码寄存器在 `Run` 入口被 `set_mask_norm`+`set_vector_mask(-1,-1)` 钉满,中间无重编程,故 false 形态读同一窗口而免去逐调用的 count-mask 发射)给整个表加上 `idxDiff`(起点窗口落在恒等表内任意位置都正确,`Adds` 会把它重定位到 `kvOffset`),不再逐任务从 GM 重复拷贝索引表。同时,模板 writer 把 `seqPositions` 的首个 `outStride` 项搬入 `defaultTopkIndices` 一次(packTail 时把 tail 之后到 `outStride` 的 lane 补 -1),用 MTE2→MTE3 EVENT_ID0 自等待确保 MTE3 读模板时已就绪。

**topk 算法**(基于硬件排序指令,非堆、非位图):

1. **搬入 + 转 fp32**:tile 得分(`scores + idx*4096`,前 `validKvLen` 个)搬入并 `ConvertInput`(`csrc/kernels/kernel_macro.h` 的 `ConvertInput`)成 float;尾部 `[validKvLen, sortRepeat*SORT_BLOCK_SIZE)` 用 `Duplicate(FLOAT_MIN)` 补齐(`repeatNum`×64 全宽 count 包络的 Level-0 `isSetMask=false` 形态,读入口钉满的掩码窗口;C8 缩放后的尾残段仍用 Level-0 `mask[]` 位窗形态精确写 `[remain, 64)` lanes——元素粒度基址非 32B 对齐不能折叠 count——并补一条 `set_vector_mask(-1,-1)` 全掩码恢复行,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `Duplicate(mrgSortBuf0Ub[(uint32_t)(fullRepeat * calcPad)]` 尾部补齐段)——无效位置以 `FLOAT_MIN` 参与排序,天然不会胜出;
2. **块内排序**:`vbitsort(mrgSortBuf1Ub, mrgSortBuf0Ub, sortIndicesUb, sortRepeat)` 按 `SORT_BLOCK_SIZE=32` 一组做位排序(值+原始索引成对输出,`sortRepeat = DIV_ROUND_UP(validKvLen, 32)`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `int sortRepeat = DIV_ROUND_UP(validKvLen, SORT_BLOCK_SIZE)`);
3. **归并**:`MrgSort`(`csrc/kernels/kernel_macro.h` 的 `MrgSort`,裸指针签名)用 `vmrgsort4` 四路归并循环把所有 32 元素组归并成单个降序序列;多 repeat 层使用四队列等长全宽归并,仅在 `fullRepeat==1` 的末层与 remain 尾路径按 `topLen` 剪枝到 topK,避免中间层提前剪枝丢候选。首 tile 时以 `preferredDst = this->totalSort` 直接把结果写进 `totalSort`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `MrgSort(this->mrgSortBuf1, this->mrgSortBuf0, sortRepeat, &localSort, topK, this->totalSort)` 首 tile preferredDst 裸指针),省去一次中间缓冲拷贝;
4. **与上一 KV tile 候选融合**(读序按模式二选一,每 chunk 调用一次,`lastChunkFenceWaited` 守护):
   - 非 `isFirst` 且 `kvSplit=0`:首个非首位置读前 `WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5)` 等待上一 chunk 调用(同核)里 `lastTopk` 的 MTE3 写完成;非 `isFirst` 且 `kvSplit=1`:首个非首位置前 `WaitPrevCore()` 自旋等待接办上一 chunk 的 block 完成并发布候选(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `if (kvSplit) { WaitPrevCore(); ... } else { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); }`);随后搬入 `lastSortUb[curr]`(`lastSortLen = MIN(topK, kvOffset)` 对),`MrgSort(totalSortUb, {localSort, lastSortUb}, ...)` 二路归并(AscendC 6 参公共重载,`validBit=0b11`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `MrgSort(totalSortUb, srcList, elementLengths, sortedNum, 0b11, 1)` 二路归并段);
   - `isFirst`:`totalSortUb` 已由步骤 3 直接得到;
5. **中间结果传递**(`!isFinal`):把 `totalSortUb` 的前 `MIN(topK, totalSortLen)` 对(值,索引)写入 `lastTopk + idx*topK*2`,供下一个 KV tile 读回融合(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `DataCopyPad(lastTopk[(uint32_t)(idx * topK * 2)], totalSortUb.ReinterpretCast<uint32_t>()`)。`kvSplit=0` 时本次调用处理到 tile 内最后一个 query 位置(`idx == queryLen - 1`)且该位置非 final 时,同分支内 `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5)` 完成与下一调用 wait 的配对(见下文 fence 小节);`kvSplit=1` 时最后一个 query(`idx == queryLen - 1`)处理完后 `SetNextCore()` 唤醒接办下一 chunk 的 block(内置 `PipeBarrier<PIPE_ALL>()` 保证写完成),kernel 尾部按 `resetPrevCore` 标志 `ResetPrevCore()` 清零上一 block 的 flag 供下次 launch 复用。MTE3 异步读 `totalSortUb` 的释放等待用 `totalSortOnHold` 标记**推迟到下次真正要写它之前**(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `totalSortOnHold` 标记多处 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID2)` / `SetFlag<HardEvent::MTE3_V>(EVENT_ID2)`),避免空等;
6. **末 tile 收尾**(`isFinal`,`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `isFinal` 末 tile 收尾段 `GatherMask(mrgSortBuf0U32` / `Muls(totalSortUb, mrgSortBuf0Ub, -1.0f` / `Sort32 + MrgSort` 按索引升序):奇 lane 抽取(分叉同上)从 `totalSort` 抽出索引载荷;由于 `vbitsort`(`Sort32` 落同一原语)按 **float** 键比较(位 cast 的 int 仅在符号位为 0 时保序),而 topK id 可为任意 `[0, p0]` 值,这里将非负索引按位视作 float,乘 `-1` 作为排序键(其降序即 id 升序),对 topK 个候选走 `Sort32 + MrgSort` **按索引从小到大**排列,再按奇 lane 抽取(分叉同上)取出原始索引,经 `outUb[curr]` 的 `DataCopyPad` 按 `outStride` 行距写到 `topkIndices + idx*outStride`(非 packTail 时 `outStride == topK`)。最终输出为**按索引升序**的 topK 位置列表(测试按集合比较稀疏行、稠密行按模板精确比较,`tests/kernels/test_indexer_topk.py`;`gather_sparse_kv_cache` 顺序无关地消费稀疏行——升序/降序/乱序均可,运行时检测连续段组 burst——稠密行则依赖模板头部 `[0, p0]` 有效这一约定)。

### KV tile 间候选传递与定序(按模式)

`lastTopk` 的每一行(tile 内第 `idx` 个 query token)在 KV tile 间逐级融合,读写的定序按模式各走一条路径(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `kvSplit` 分支段):

**`kvSplit=0`(同核 + MTE3→MTE2 fence,EVENT_ID5)**:任务的 KV tile 串行处理全部发生在同一个 block 内,行只被所属核读写——核间完全解耦,无环形链/GM flag/generation。唯一需要显式保证的是**同核跨调用**的存储序:chunk `i` 调用经 MTE3 写 `lastTopk`,chunk `i+1` 调用经 MTE2 读回——MTE2 与 MTE3 是独立队列,必须由事件 fence 定序:

- **set**(写方,每 chunk 调用至多一次):处理到 tile 内最后一个 query 位置(`idx == queryLen - 1`)且该位置非 final 时,在该 `!isFinal` 分支内 `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5)`,断言 MTE3 队列中此前所有写(含本次 `lastTopk` 拷贝)完成——非末 chunk 调用中 tile 末 token 恒非 final(其因果边界 `p0 = queryPosEndKvBound ≥ kvOffset + tileSizeOfCachedKV`),故 set 恰好每调用一次;
- **wait**(读方,每 chunk 调用至多一次):下一 chunk 调用在首个非 `isFirst` 位置读 `lastTopk` 前 `WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5)`,插入 MTE2 队列,阻塞后续读直到上一调用的 set;
- **1:1 配对证明**:chunk `i` 存在非 final 位置 ⟺ 存在 `p0 >= kvOffset_i + tileSizeOfCachedKV` 的位置 ⟺ chunk `i+1` 存在活跃且非 isFirst 的位置,谓词严格对偶;set/wait 逐 chunk 消费;tile 首 chunk 无 wait、末 chunk 无 set,跨任务也不残留。又因 `tileSizeOfCachedKV=4096 > MAX_TOPK_NUM=2048`(编译期 `static_assert`),非 final 位置恒为稀疏行(`p0 ≥ 4096 > topK`),不会出现"set 了但下一 chunk 走稠密跳过不 wait"的失配。两个 AIV subblock 各自独立走这套 fence(各自枚举自己的位置半区,谓词在半区内同样对偶)。

**`kvSplit=1`(跨核接力,software ring)**:KV tile 顺序分布在多个 block 上,用 **GM flag 数组 + generation 计数**实现单向环形链(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::SetNextCore` / `IndexerTopK::WaitPrevCore` / `IndexerTopK::ResetPrevCore`):`sync` 数组每核 `AIV_TO_AIC=2` 个 u32(`sync[blockIdx*AIV_TO_AIC + subBlockIdx]`),核 `i` 的 set 槽即核 `(i+1)%block_num` 的 wait 槽;`SetNextCore()` 把递增的 generation 写入下一核的 flag(内置 `PipeBarrier<PIPE_ALL>` 保证此前 `lastTopk` 的 MTE3 写全部完成);**调用点必须先 `SetFlag/WaitFlag<HardEvent::MTE3_S>(EVENT_ID0)` 等 MTE3 队列排空**——`SetNextCore` 的标量 `val.SetValue(0, ...)` 写在 UB 偏移 0,与 `totalSortUb` 起始地址别名,不等排空会污染尚未完成的 `lastTopk` 拷贝源;`WaitPrevCore()` 自旋轮询上一核 flag——每轮 `DataCopyPad` 重载到 UB 后以环内 `SetFlag/WaitFlag<HardEvent::MTE2_S>(EVENT_ID0)` 配对定序,再对 `val.GetPhyAddr()` 裸解引用(与 ring_sync 同款形态,不走 `GetValue`)比较 `>= waitPrevGeneration`——轮询成功即链上全部前驱写完成,天然涵盖"同核前序 chunk"的可见性,因此不需要 EVENT_ID5 fence;`ResetPrevCore()` 在 kernel 尾部把上一核的 flag 清零供下次 launch 复用。由此 chunk 间的 AIC/AIV 流水摊到多个 block:block `i` 的 AIC 算 chunk `j+1` 时,block `i+1` 的 AIV 融合 chunk `j`,只在融合点同步。

`kvSplit=0` 下各 block 完全并行、互不等待:AIC 算 chunk `i+1` 的 scores 时,本 block 的 AIV 经 scores 乒乓并行融合 chunk `i` 的 topk。

### V4.1 candidate 两级 top-k(mode 1 源 / mode 2 消费,可选)

> 本节代码随 !731 合入后按本文件既有路线 A 约定完成 CCE→AscendC 移植(与上表同款映射:组池化 `vcgmax` → `BlockReduceMax<float, false>`(AscendC reduce 家族的 MAX 直达重载,dav_c220 impl 落同一条 vcgmax 原语)、掩码广播 `vbrcb` → `Brcb`、ramp `vconv_s322f32` → `Cast(CAST_NONE)`、接力合并 `vmrgsort4` → 6 参 `MrgSort`、emit 两处 `vreducev2` → `GatherMask` 双架构分叉;`SetMask` 窗口尾段 → Level-0 形态——全宽 count 包络按入口钉满掩码读(`isSetMask=false`),remain 尾残段保持 `mask[]` 位窗 + 显式恢复行;`candidates`/`candidateRelay` 的 `Copy*Aligned` → `DataCopyPad`,前者 int32 视图、后者 u32 视图)。下文原语名按算法语义保留 CCE 称呼。

V4.1 在位置级 top-k 之前叠加一层**组粒度预筛**:KV 行按 `candidateBlockSize=bs=8` 分组,源层(V4.1 config 项 `candidateSourceLayer`,`csrc/model.h` 的 `XModelConfig::candidateSourceLayer`)的 indexer_topk 调用以 `candidate_mode=1` 输出每行 top-`W=candidateTopkBlocks` 个候选组 id;后续消费层以 `candidate_mode=2` 在排序前把非候选组的得分降级为 `NEG_HUGE=-1e30`——降级值仍高于 `FLOAT_MIN` 垫,故当候选不足时会以填充身份漏进 top-k(参考实现的 `where(...)` 行为,候选优先、其后接漏入的非候选填充)。与参考实现(`deepseek_v4_1.py` / `dsa_v41.py`)语义一致。candidate 关闭时(`candidate_mode=0`)与既有行为完全一致。

**mode 1(source,`IndexerTopK::RunCandidateSource` / `IndexerTopK::CandidateEmit` / `IndexerTopK::EmitDenseCandidates`)**:

- 稀疏行(`RunCandidateSource`):把该 chunk 已暂存的 fp32 得分按 8 行一组 `vcgmax` 池化 → 因果边界组(`pinLocal = p0/bs - kvOffset/bs`)钉 `FLT_MAX` 保证入选 → 池外组 id 置 `-1`(`id' = id - (id+1)*isPad` 全向量算术,纯 UB 标量写不与 V 管读定序)→ 组内 top-W(`vbitsort` + `MrgSort`,`pairRepeat` 按 32 对块补齐池尾)→ 跨 chunk 接力:非首 chunk 与 `candidateRelay` 行(`lastSortUb[1-curr]` 暂存,镜像位置路径的 EVENT_ID2 协议)`vmrgsort4` 合并;每 chunk 都把合并对写回 GM relay 行(**GM 是唯一跨"位置路径复用"存活 的累加器**)。末 chunk 把 `[totalLen, W)` 补 `-1`,`CandidateEmit` 回读 relay 行、以 `-f32(id)` 为键重排序(pad 的 `+1.0` 排最前、real id 升序)输出 candidates 行。mode 1 下 op 级强制 `kvSplit=0`(同核串行接力,免跨核第二载荷的环形链);
- 稠密行(`EmitDenseCandidates`,任务枚举侧):被稠密跳过的行不进 `RunAivTopk`,由 writer 侧直接构造 `[0, gTotal)` 升序 + `-1` 补尾的候选行(三步全宽对齐算术:`row[j] = max(j-(W-gTotal), -1)`,避免 `W-gTotal` 非 32 倍数时的 VEC 32B 非对齐);混合 tile 的稠密前缀同样由该循环一次性覆盖(`RunAivTopk` 对稠密行整体跳过,无逐 chunk 重发);
- **UB 借用布局(无专用槽位,复用位置路径死区)**:mode 1 工作向量/本地排序对/合并输出全部落在 `mrgSortBuf1Ub` 的"得分暂存之后、位置 vbitsort 之前"死区;接力暂存借用 `lastSortUb[1-curr]`(位置合并当行加载的是 `lastSortUb[curr]`);emit 回读/键/输出行借用 `totalSortUb` 槽(位置 final 自身读后已死,布局 pairs `[0,2W)` / keys `[2W,3W)` / row `[3W,4W)`,4W ≤ 4*MAX_TOPK_NUM)。op 级容量门:候选缓冲 int32 `[T, W]`(秩 2、行数 ≥ T、宽度 ≥ W)与 `bs == 8` 为两模式公共门(mode 2 的掩码广播 `vbrcb` 硬编码 8 行/组);mode 1 另有 relay int32 `[T, 2W]`(秩 2、行数 ≥ T)、`W <= MAX_TOPK_NUM` 且为 8 的倍数;整 cache 全稠密(`topK >= 容量`)时 mode 1 拒绝(host 模板路径不含 per-row gTotal 信息);
- **两条管线契约(NPU 调试实锤,违反即数据损坏)**:
  1. **relay 的 GM 写必须立即 drain**(`SetFlag<HardEvent::MTE3_V>(EVENT_ID7)` + `WaitFlag` 后才算完成):同一行的位置路径在 source 返回后立刻以 `Sort32(mrgSortBuf1Ub, ...)` 复用该缓冲,挂起的 MTE3 读会与它竞态,DMA 快照读到新旧混合数据——表现为 relay 行混入位置排序中间态对、且逐次运行不同。emit 的尾读(totalSortUb 高段)只与下一个 emit 争议、其入口 drain 足够,故仍可用 hold 模式;
  2. **sort 对(含 id 半区)只能原始字节搬运**(MrgSort 同款 `DataCopy(Local,Local, DataCopyParams)`):pad id 的位模式 `0xFFFFFFFF` 是 NaN,任何浮点算术(如 `Adds(+0.0f)` 拷贝)都会把它规范化为 canonical NaN `0x7FFFFFFF`,污染全部 pad id;real id 是小整数(denormal 位模式),`+0.0f` 下保位。`vbitsort`/`vmrgsort4`/`vreducev2` 均按原始 payload 透传 id,`vconv_s322f32` 是整数语义转换(同宽必须 (8,8) stride),都不受影响。

**mode 2(consumer,`IndexerTopK::RunCandidateMask`)**:候选行直接从 GM 标量读(`CandLowerBound` 二分下界),对每个在区间内的候选做 min-距离累加(`vbrcb` 广播到位置)得 isOut 掩码,`score += (NEG_HUGE - score) * isOut` 原地降级 `mrgSortBuf0Ub`;`gTotal <= W` 时(源层保下全部因果组)整体为 no-op 快速路径。降级发生在得分暂存之后、位置排序之前,chunk 内局部,两种 `kvSplit` 与 host tiling 下语义一致。

**mode 2 打分侧(cube)**:消费层走**未改的 score-all 路径**(cube 对 candidate 无感知,`RunAicIndexerScores` 全量 Q·K 打分):每个 `[0, kvLen)` 行都拿到真实得分,AIV 的 `RunCandidateMask` 再在排序前把非候选降级为 `NEG_HUGE`。无需 host `scores.Memset(0)`——score-all 覆盖 VEC 要读的每一行(`[0, validKvLen) ⊆ [0, kvLen)`),位置排序尾垫在 UB 内就地生成(`FLOAT_MIN`)。mode 0/1 路径不变。

### AIC/AIV 乒乓同步

`Run` 主循环内(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 batch/task 主循环段 `for (int batchIdx = 0; batchIdx < batch; batchIdx++)`):AIC 消费 `v2aSyncFlag[curr]`(AIV 置位的"缓冲空闲"),写完 scores 后置 `a2vSyncFlag[curr]`;AIV 反之。两份 scores 乒乓使 AIC 算下一个 KV tile 的 scores 与 AIV 融合当前 KV tile 的 topk 重叠。AIV 侧事件:MTE2 搬入用 EVENT_ID0/1(in)、2/3(lastSort),MTE3 搬出用 EVENT_ID0/1(out)、EVENT_ID2(lastTopk 写出/`totalSortUb` 释放);跨 chunk `lastTopk` 读写序按模式走 MTE3→MTE2 的 EVENT_ID5 fence(`kvSplit=0`)或 `sync` 接力链(`kvSplit=1`,见上节);`sortIndices` 搬入用 EVENT_ID4、模板 writer 的 `defaultTopkIndices` 搬入用 EVENT_ID0(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `DataCopyPad(UbView(defaultTopkIndices, outStride), GmView(seqPositions)` / `DataCopyPad(UbView(sortIndices, MAX_INDEXER_KV_TILE_LEN), GmView(seqPositions + this->sortIndicesStart)` 模板/索引表搬入段)。循环末尾清空所有挂起 flag(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`,关键字 `RunAivTopk` 末尾 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID3)` 起的清算段)并 `PipeBarrier<PIPE_ALL>()`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`,关键字 `Run` 末尾 `PipeBarrier<PIPE_ALL>()`)。

### CCE→AscendC 迁移面与保留面

本内核已完成**路线 A**迁移(`csrc/kernels/indexer_topk.h`):函数骨架、UB 布局、事件编排与迁移前逐位一致。迁移前该文件为"半迁移"状态——AIC 侧(`RunAicIndexerScores` 的两级 mmad 流水、`CopyGmToL1Nd2Nz`/`CopyToL0ACol`/`CopyToL0BCol`/`CalMmad`/`CopyL0CToL1`/`CopyToGm`、`SetFlag`/`WaitFlag`/`PipeBarrier` 全套)与 VEC 侧的 `GlobalTensor` 绑定、`GetPhyAddr` 视图、`PipeBarrier<PIPE_ALL>` 已是 AscendC;本轮把 **AIV 侧(`RunAivTopk`/跨核中继三函数/模板 writer)与 `Run` 入口**剩余的 CCE 内联全部补齐:

| 原 CCE 调用 | AscendC 替换 | 备注 |
|---|---|---|
| `vadds(sortIndices, sortIndices, idxDiff, repeats, 1,1,8,8)` | `Adds` Level-0(count = repeats×64 包络,`isSetMask=false` 读入口钉满掩码,int32 视图) | 规范连续 stride;原地 dst==src 合法;写区与 repeat 形态一致 |
| `vector_dup(mrgSortBuf0+fullRepeat*calcPad, min, repeatNum, 1,1,8,1)` | `Duplicate` Level-0(count = repeatNum×64 包络,`isSetMask=false` 读入口钉满掩码) | dst 步长规范连续,第 7 位 srcRepeatStride 硬件不使用;基址 256B 对齐 |
| `SetMaskFromHighBit(64, 64-remain)` + `vector_dup(..., 1,1,1,8,0)` + 恢复 | `Duplicate` Level-0 `mask[]` 形态 + 保留 `set_vector_mask(-1,-1)` 恢复 | mask[0]=低 64 位 bits[remain,64)、mask[1]=0;不能折叠 count(元素粒度基址非 32B 对齐会 507015,topk 轮同款判据) |
| `vconv_f162f32(mrgSortBuf1, in[curr], repeat, 1,1,8,4)` | `Cast(CAST_NONE, count 包络)` 的 Level-0 `isSetMask=false` 形态 | 升精度仅 CAST_NONE;保留 count 形态的不对称 repeat stride(每 64-lane repeat 8 个 fp32 dst / 4 个 half src) |
| `vmul(mrgSortBuf0, mrgSortBuf0, mrgSortBuf1, repeat, …)` | `Mul` Level-0(包络,`isSetMask=false` 读入口钉满掩码) | 原地 dst==src0 合法 |
| `vbitsort(...)` ×2 | `Sort32`(proposal API) | repeat 原样传递,src1 走 u32 视图 |
| `vmrgsort4(totalSort, addrs, len\|len<<16, 1\|0x3<<8)`(二路有效) | `MrgSort` 6 参公共重载(`MrgSortSrcList`+`elementCountList`+`validBit=0b11`+repeat=1) | 未用路绑 src0 同址视图(与原 addrs[2]/[3] 空指针等价);config 打包逐位一致 |
| `vmuls(totalSort, index0_f32view, -1.0f, topKCalcRepeat, 1,1,8,8)` | `Muls` Level-0(包络,`isSetMask=false` 读入口钉满掩码) | src 即 mrgSortBuf0 的 float 同址视图 |
| `copy_ubuf_to_ubuf`(两处:totalSort←localSort、out←index0) | `DataCopy(Local,Local, DataCopyParams)` | 同字段替换(nBurst/lenBurst[32B 块]/gap);out 处保留原调用的 `topK*4` 块 32× 过拷(预存在、分支内无害,见下) |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(scores/in/lastSort/lastTopk/topkIndices/seqPositions/sortIndices/defaultTopkIndices/val) | `DataCopyPad` + `DataCopyExtParams`(GM→UB 另传 `DataCopyPadExtParams<T>()`) | helper 允许 float*↔uint32_t* 跨类型,DataCopyPad 要求 dst/src 同 dtype——`lastSortUb`/`totalSortUb` 在调用点以 `ReinterpretCast<uint32_t>` 派生 u32 同址视图承载与 `lastTopk` 的搬运;原 int32/float 走 b16 的窗口现按 sizeof 落 b32(同字节不同原语) |
| `copy_{gm,ubuf}_*_align_b16`(跨核中继 4B sync 窗口) | `DataCopyPad`(b32 原语,同字节) | 4B scratch 仍钉在 UB 偏移 0(与 `totalSort[0]` 别名,靠调用点 MTE3→S fence 保护),行为不变 |
| `set_flag`/`wait_flag`(S/MTE3、MTE2/S、V/MTE2、MTE2/V、MTE3/V、V/MTE3、MTE3/MTE2、MTE2/MTE3、MTE3/S、V/S、S/V 全部方向) | `SetFlag`/`WaitFlag<HardEvent::…>` | 逐条平移,事件编排(含 EVENT_ID0+curr 动态 ID)不变 |
| `pipe_barrier(PIPE_V)` | `PipeBarrier<PIPE_V>()` | 逐条平移 |
| `set_atomic_none`(CUBE/VEC 两处) | `SetAtomicNone()` | 逐条平移 |
| `get_subblockid()` | `GetSubBlockIdx()` | 1:1 直落同一 intrinsic |
| `__gm__` 标量读(queryLens/cachedLens/queryStartLoc/blockTable 逐块页号) | 裸 `__gm__` 成员指针解 `blockTable` 的 `GetValue` | 同一条 GM 解引用:queryLens 等标量数组改持 `__gm__ int32_t*` 裸成员(a6d 形态);blockTable 经 `GlobalTensor::SetGlobalBuffer(blockTables + batchIdx*blockTableStride)` 行子视图直传消费函数,不再逐调用重绑 |
| `__ubuf__` 标量读写(插入排序/packTail 展开/BuildTail/模板 padding) | 写侧 `LocalTensor::SetValue`;读侧(插入排序比较与搬移、packTail 槽位读)为 `GetPhyAddr` 裸解引用 | 同一条 S 管线解引用;裸读省掉 `GetValue` 隐式的 S 管线逐读处理,数据序由调用点显式的 `V_S`/`S_V` 事件对覆盖 |
| `vcgmax(groupMax, mrgSortBuf0, groupMaxRepeat, 1, 1, 8)`(candidate 组池化,!731 增量) | `BlockReduceMax<float, false>`(AscendC reduce 家族 MAX 的直达张量重载,repeatTime 先于 mask) | dav_c220 impl 落 `BlockReduceMaxImpl` → 同一条 vcgmax 原语,位置实参逐个平移;isSetMask=false 读调用前 `SetMask(calcPad)` 钉置的窗口(树归并 helper 同款判据),mask 实参为占位,调用后 `set_vector_mask(-1,-1)` 恢复 |
| `vbrcb(isOut, acc, 1, 8, groupsPerChunk/8)`(mode 2 掩码广播,!731 增量) | `Brcb`(u32 同址视图 + `BrcbRepeatParams(1, 8)`) | 落同一条 vbrcb 原语,dstBlk/dstRep 原值传递;impl 入口 ResetMask 在全掩码状态下为 no-op |
| `vconv_s322f32(rampF, rampI, gRep, 1,1,8,8)`(candidate ramp,!731 增量) | `Cast(CAST_NONE, count 包络)` 的 Level-0 `isSetMask=false` 形态 | 同宽 s32→f32 整数语义转换,impl 直落 vconv_s322f32 |
| `vmrgsort4(mergeOut, {candLocal, relayStage}, len\|len<<16, …)`(candidate 接力合并,!731 增量) | `MrgSort` 6 参公共重载 | 同 topK 主路径判据;src1 走 `lastSortUb[1-curr]`(接力暂存借用位) |
| `vreducev2` ×2(CandidateEmit 抽 id/输出行,!731 增量) | `GatherMask` 双架构分叉(pattern 2) | 同末 tile 收尾两处的判据与形态;c220 deprecated 1:1 零掩码副作用、C310 count-mode squeeze 留 (0,count) 残留但 helper 尾部恢复全掩码 + norm(两条分叉都以全掩码退出) |
| `SetMask(N)` + `vector_dup(…, 1,1,1,8,0)` + 恢复(candidate gap 垫/尾段,!731 增量) | `Duplicate` Level-0 `mask[]` 形态 + 保留 `set_vector_mask(-1,-1)` 恢复行 | mask[0]=低 N 位(`SetMask` 语义)、mask[1]=0;元素粒度基址非 32B 对齐,不能折叠 count |
| `SetMask(remain)` + 尾段 `vsub/vmul/vadd(…, 1, 1,1,1,8,8,8)`(mode 2 尾段,!731 增量) | `Sub/Mul/Add` Level-0 `isSetMask=false` + `BinaryRepeatParams(1,1,1,8,8,8)` | 四个尾段调用共享同一 remain 窗口:调用前显式 `set_vector_mask(remainMask[1], remainMask[0])` 钉一次(参数序为 (high, low),与 mask 数组 (low, high) 相反),尾部 `set_vector_mask(-1,-1)` 全掩码恢复行保留 |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(candidateRelay/candidates 行,!731 增量) | `DataCopyPad`(b32 原语,同字节) | `candidatesGm` 为 int32(有符号 -1 pad 比较)、`candidateRelayGm` 为 u32(匹配 `lastSortUb`/`totalSortUb` 调用点派生的 u32 同址视图同 dtype 面) |
| `copy_ubuf_to_ubuf(mergeOut, candLocal, …)`(candidate 首 chunk 摆位,!731 增量) | `DataCopy(Local,Local, DataCopyParams)` | 同字段平移;保留原始字节搬运语义(NaN pad 位模式,见管线契约 2) |

UB 侧为"裸指针成员 + 使用点视图"模式:全部槽位(in/lastSort/out/mrgSortBuf0/mrgSortBuf1/totalSort/sortIndices/defaultTopkIndices)持 raw `__ubuf__` 指针成员(排序/得分缓冲下标按运行期 `curr` 访问会把 LocalTensor 位置洗成运行期 load、武装 `--cce-auto-sync`,auto-sync 修复回退到 a6d 裸指针形态),使用点经 `UbView` 重绑常量位置视图;`mrgSortBuf0` 的 float+uint32 双 dtype 面、`sortIndices` 的 uint32+int32 双 dtype 面、`lastSort`/`totalSort` 的 float+uint32 面(后者专用于 lastTopk GM 方向的同 dtype DataCopyPad)都在调用点经 `ReinterpretCast`/`UbView` 按需派生;candidate 子缓冲族与裸签名 `MrgSort` 直接吃 `mrgSortBuf1` 等裸指针。GM 侧地址簿(queryStartLoc/queryLens/cachedLens/blockTables/lastTopkGm/seqPositions/topkIndicesGm/candidates/candidateRelay/sync/kScaleCache)改持 raw `__gm__` 指针成员,使用点经 `GmView` 重绑;q/kCache/weight/scores 保留 `GlobalTensor` 成员(位置是类型级,无 auto-sync 通道)。

**有意保留的 CCE 表面**(与树归约同类;`ffts` 于 R15-2 核验 impl 逐位等价后换出、`vreducev2` 于 R16 经用户指令换 GatherMask 后换出):

- `vreducev2` ×2(末 tile 收尾抽索引载荷)与 CandidateEmit 两处:双架构分叉——dav_c220 走 kernel_macro.h **`GatherMask`**(GatherMask deprecated 1:1 形态:impl 直发裸 vreducev2、零掩码副作用,窗口取钉住的全掩码 ambient;src1 由 wrapper 同址绑定,勿用 4 参形态的 +4KB 派生哑指针(507035 越界实证));dav_c310 无 1:1 `GatherMaskImpl`,走 **`GatherMask`**——原 `vlds DIST_DINTLV_B32` 路径在 dav-c310-vec 后端无降级(A5 编译失败),现按非弃用 GatherMask pattern 形态的 count-mode squeeze 软件挤压实现(几何为分叉前调用点几何),留 (0,count) 残留并借用 `UB_SIZE` 上方 8KB VF 栈保留区起始的 32B 库 scratch(u32 squeeze 不访问它——pattern 经 `MoveMask` 取自掩码寄存器),helper 尾部恢复全掩码 + norm 模式(该恢复 load-bearing),稠密输出包络 32×repeat 元素不变;
- `kernel_macro.h` 的 `MrgSort` 树归并 helper ×3:保留原样且为**裸指针签名**(`__ubuf__ float*` 双 sort 槽实参 + `__ubuf__ float**` 出参 + `preferredDst` 裸指针;helper 内部以 `UbView` 就地派生张量视图喂 AscendC 原语;`mrgSortBuf0/1`、`totalSort`、`localSort`/`indexSorted` 出参裸指针直接传递);
- 跨核同步 `ffts_cross_core_sync` / `wait_flag_dev`(AIC↔AIV 组内同步):R15-2 已换 AscendC `CrossCoreSetFlag<2, PIPE_FIX/PIPE_MTE3/PIPE_MTE2>` / `CrossCoreWaitFlag`(dav_c220 impl 即同两条原语:NotifyEventImpl=ffts_cross_core_sync(pipe, 1|mode<<4|flag<<8)、WaitEventImpl=wait_flag_dev(flag),逐位等价;先前"无 1:1 等价"判断系未核 impl,已更正);flag 数组 `a2vSyncFlag`/`v2aSyncFlag` 相应统一为裸 flag id({0,1}/{2,3}),config 编码由 `CrossCoreSetFlag<2, PIPE_*>` 模板实参内部完成。
- `block_idx`/`block_num`:**MIX_AIC_1_2 内核必须保留裸内建**——AscendC `GetBlockIdx()` 在 AIV 返回 subblock 展平值、AIC 返回裸值,两侧不一致会打断任务切分与 ffts 握手(indexer_prepare_c8 实证死锁);`GetSubBlockIdx` 为 1:1 可安全替换;
- `set_padding`/`set_nd_para`(CUBE 侧 matmul 配置):CANN 9.1.0 无 AscendC 等价(未迁移的 attention/cxa/mla_v2 同款保留);
- `set_mask_norm()`+`set_vector_mask(-1,-1)` 全局初始化:MrgSort helper、ConvertInput(Level-0 Cast)两类调用面不自管掩码,c220 分叉的 deprecated 1:1 形态按 ambient 取全掩码窗口(判据);dav_c310 的 count-mode squeeze 留 (0,count) 残留,但其 helper 尾部的全掩码 + norm 恢复行即刻清除——两条分叉都以全掩码状态退出,Level-0 `isSetMask=false` 消费者恒读全掩码。

**迁移注意事项(备案)**:

- 末 tile `topKSortRepeat<=1` 分支的 `copy_ubuf_to_ubuf(out[curr], index0, 0, 1, topK*4, 0, 0)` 以 **32B 块**计的 lenBurst=`topK*4` 是预存在的 32× 过拷(topK≤32 分支内,topK*128B ≤ 4KB,`out` 缓冲 ≥2048 槽 = 8KB,越界垃圾仍落在缓冲内、写出 GM 的部分只取 `outStride` 窗口,无害);迁移按 `DataCopyParams{1, topK*4, 0, 0}` 原字段平移,该行为逐位保留,不修;
- 跨核中继的 4B sync scratch 与 `totalSort[0]`(UB 偏移 0)别名是原设计:`SetNextCore` 调用点先 `SetFlag/WaitFlag<HardEvent::MTE3_S>` 排空 MTE3 队列再写,下一任务使用 totalSort 前必被重写;迁移保持同址同宽,不重排。

### 关键代码位置

- `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Run`:batch/task 主循环,`kvSplit` 两模式分派、稠密模板写出与任务静态分配;
- `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunTaskChunk`:(query tile, KV chunk) 执行体,AIC/AIV 组内 CrossCore 握手与 q/w L1 装载守卫;
- `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAicIndexerScores`:AIC 侧逐 token 两级 mmad + MTE2/MTE1/FIX 双层乒乓流水;
- `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunAivTopk`:AIV 侧逐位置因果截断、分块排序/归并/跨 tile 融合与末 tile 收尾;
- `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::RunCandidateSource` / `IndexerTopK::RunCandidateMask` / `IndexerTopK::CandidateEmit`:V4.1 candidate 两级 top-k 的源/消费/输出三入口。

### 片上缓冲分配与占用汇总(AIC L1/L0A/L0B/L0C、AIV UB)

`Init`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init`)手动排布全部片上缓冲:AIC 侧(`__DAV_C220_CUBE__`/`__DAV_C310_CUBE__` 双架构守卫)依次在 L1(`TPosition::A1`)/L0A(`A2`)/L0B(`B2`)/L0C(`CO1`)上累进 `bufferAddr` 偏移,L1 四个缓冲连续排布,L0A/L0B/L0C 三级物理独立、各自从偏移 0 重新起排;AIV 侧(`__DAV_C220_VEC__`/`__DAV_C310_VEC__` 双架构守卫)在 UB 上排布,低地址区自 0 顺序累进、`mrgSortBuf0` 钉在顶端,`assert(off <= invoff)` 保证低区不越界。硬件容量(910B/dav C220,NpuArch 2201,CANN 平台配置 `l0_a_size`/`l0_b_size`/`l0_c_size`/`l1_size`):L0A 64KB、L0B 64KB、L1 512KB,L0C 总容量 128KB（`l0_c_size=131072`，16 bank × 8KB），Mmad 累加缓冲即 `TPosition::CO1` 且占满整个 L0C;AIV UB 预算取 `UB_SIZE=192KB`(定义于 `csrc/kernels/kernel_param.h` 的 `UB_SIZE`:非 3510 架构 192KB,`__NPU_ARCH__ == 3510`(C310)为 248KB——253952B,256KB bank 总量保留 8KB 后的可用额度;C220 下 4KB×48 bank 见 `csrc/kernels/kernel_macro.h` 的 `UB_BANK_SIZE`/`UB_BANK_NUM`),每个 AIV subblock 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `IndexerTopK<Dtype, MatDtype, WeightDtype, ScoreDtype>`,见 `INDEXER_TOPK_FUNC_DEFINE` / `INDEXER_TOPK_C8_FUNC_DEFINE` 的实例化行):`Dtype` 为 q/KCache 元素类型,`MatDtype` 为 QK mmad 累加器类型,`WeightDtype` 为 weight 与转换后 per-head QK 得分类型(`csrc/kernels/indexer_topk.h` 类声明上方注释 "WeightDtype is shared by head weights and converted QK values"),`ScoreDtype` 为 scores workspace 的 GM 元素类型——浮点路径为 `<fp16|bf16, float, fp16|bf16, fp16|bf16>`(2B/4B/2B/2B),C8 路径为 `<int8_t, int32_t, half, float>`(1B/4B/2B/4B);`WeightDtype` 在所有路径恒为 2B,故 UB 布局与 dtype 无关。下表 shape 为逻辑形状(L1/L0 内实际按 Nd2Nz/NZ 分形排布),单份大小列为与代码一致的字节数公式;占用列为典型模型配置下该变量的实际字节数(含乒乓份数)——两条路径同取 nHeads=64、headDim=128、blockSize=128,占用差异仅来自 dtype。

**AIC L1(A1,容量 512KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 浮点占用(B) | C8 占用(B) |
|---|---|---|---|---|---|---|
| `kl1Buf` | `(blockSize, headDim)` | Dtype | 2(事件0/1) | `blockSize*headDim*sizeof(Dtype)` | 65536 | 32768 |
| `kql1Buf` | `(blockSize, nHeads)` | WeightDtype | 2(事件2/3) | `blockSize*nHeads*sizeof(WeightDtype)` | 32768 | 32768 |
| `ql1Buf` | `(24, nHeads, headDim)` | Dtype | 1(事件4) | `MAX_INDEXER_Q_TILE_LEN*nHeads*headDim*sizeof(Dtype)` | 393216 | 196608 |
| `wl1Buf` | `(32, nHeads)` | WeightDtype | 1(事件4) | `ROUND_UP(MAX_INDEXER_Q_TILE_LEN,MBLOCKSIZE)*nHeads*sizeof(WeightDtype)` | 4096 | 4096 |
| **合计** | | | | | **495616** | **266240** |

**AIC L0A(A2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 浮点占用(B) | C8 占用(B) |
|---|---|---|---|---|---|---|
| `l0aBuf` | `(blockSize, headDim)` | Dtype | 1(事件4) | `blockSize*headDim*sizeof(Dtype)` | 32768 | 16384 |
| `wl0aBuf` | `(16, nHeads)` | WeightDtype | 2(事件2/3) | `MBLOCKSIZE*nHeads*sizeof(WeightDtype)` | 4096 | 4096 |
| **合计** | | | | | **36864** | **20480** |

**AIC L0B(B2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 浮点占用(B) | C8 占用(B) |
|---|---|---|---|---|---|---|
| `l0bBuf` | `(nHeads, headDim)` | Dtype | 2(事件0/1) | `nHeads*headDim*sizeof(Dtype)` | 32768 | 16384 |
| `kql0bBuf` | `(blockSize, nHeads)` | WeightDtype | 2(事件2/3) | `blockSize*nHeads*sizeof(WeightDtype)` | 32768 | 32768 |
| **合计** | | | | | **65536** | **49152** |

**AIC L0C(CO1 区,容量 128KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 浮点占用(B) | C8 占用(B) |
|---|---|---|---|---|---|---|
| `qkl0cBuf` | `(blockSize, nHeads)` | MatDtype | 2(事件0/1) | `blockSize*nHeads*sizeof(MatDtype)` | 65536 | 65536 |
| `l0cBuf` | `(16, blockSize)` | float | 2(事件2/3) | `MBLOCKSIZE*blockSize*sizeof(float)` | 16384 | 16384 |
| **合计** | | | | | **81920** | **81920** |

**AIV UB(预算 `UB_SIZE=192KB`,每 subblock 一份)**

低地址区各槽位按 `VECTOR_MAX_BYTESIZE=256B` 向上对齐推进;`totalSort` 槽位额外加 `UB_BANK_CONFLICT_OFFSET=256B` 垫片,使其后缓冲相对 512B bank group 行错开半行,与钉在 UB 顶端的 `mrgSortBuf0`(512B 对齐)错开以避免 bank conflict;`mrgSortBuf0` 起点 `invoff = UB_SIZE - ROUND_UP(MAX_INDEXER_KV_TILE_LEN*2*sizeof(float), UB_BANKGROUP_ROW_SIZE=512)` = 163840——`UB_SIZE` 顶端以上为库保留区(dav_c310 为 8KB VF 栈保留、dav_c220 为 8KB 库 scratch 带),无用户布局,`mrgSortBuf0` 顶界为 `UB_SIZE` = 196608,该区不计入下表占用。占用与 dtype 无关(`WeightDtype` 恒 2B);非 packTail 列按 `topK=2048`,packTail 列按 GLM-5.3 模型路径 `poolTopK=512, kpool=4, outWidth=2051, outStride=2176` 计。

| 变量 | shape(每份) | dtype | 乒乓个数 | 大小(每份) | 非 packTail 占用(B, topK=2048) | packTail 占用(B, outStride=2176) |
|---|---|---|---|---|---|---|
| `totalSort` | 8192 float(`MAX_TOPK_NUM*4`,值+索引交错对) | float | 1 | 32768 B | 33024(槽位,含垫片) | 33024 |
| `mrgSortBuf1` | 8192 float(`MAX_INDEXER_KV_TILE_LEN*2`) | float | 1 | 32768 B | 32768 | 32768 |
| `sortIndices` | 4096 uint32(`MAX_INDEXER_KV_TILE_LEN`) | uint32 | 1 | 16384 B | 16384 | 16384 |
| `defaultTopkIndices` | `outStride` uint32 | uint32 | 1 | `ROUND_UP(outStride*4,256)` B | 8192 | 8704 |
| `in` | 4096 WeightDtype(`MAX_INDEXER_KV_TILE_LEN`) | WeightDtype | 2(事件0/1) | 8192 B | 16384 | 16384 |
| `lastSort` | 4096 float(`MAX_TOPK_NUM*2`,值+索引对) | float | 2(事件2/3) | 16384 B | 32768 | 32768 |
| `out` | `max(outStride, MAX_TOPK_NUM)` uint32 | uint32 | 2(事件0/1) | `ROUND_UP(max(outStride,MAX_TOPK_NUM)*4,256)` B | 16384 | 17408 |
| `mrgSortBuf0` | 8192 float(`MAX_INDEXER_KV_TILE_LEN*2`) | float | 1 | 32768 B | 32768 | 32768 |
| **合计** | | | | | **188672** | **190208** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 浮点路径占用 | 占比 | C8 路径占用 | 占比 |
|---|---|---|---|---|---|
| L1 | 512 KB | 495616 B | 94.5% | 266240 B | 50.8% |
| L0A | 64 KB | 36864 B | 56.3% | 20480 B | 31.3% |
| L0B | 64 KB | 65536 B | 100% | 49152 B | 75% |
| L0C(CO1) | 128 KB | 81920 B | 62.5% | 81920 B | 62.5% |
| UB(每 AIV subblock,非 packTail) | 192 KB | 188672 B | 96.0% | 188672 B | 96.0% |
| UB(每 AIV subblock,packTail) | 192 KB | 190208 B | 96.7% | 190208 B | 96.7% |

要点:

- **L0B 与 L1 是上限配置的实际卡点**:浮点路径 nHeads=64、blockSize=128 时 L0B 恰好占满 64KB(100%)、L1 达 94.5%、CO1 达 62.5%——断言注释 `m0/n0 caps come from L0C capacity` 按 CO1=128KB 成立(blockSize 翻倍到 256 时 `qkl0cBuf+l0cBuf` 共 163840 B 溢出 CO1),但最先被卡住的仍是 L0B;
- `ql1Buf`(query tile 全量 q)按 `MAX_INDEXER_Q_TILE_LEN=24` 编译期上限分配(浮点 393216 B),独占 L1 的 79.3%,是绝对大头;运行期 tile 由 host 按负载经 `qTileOverride` launch 参数传入(kernel 钳到 ≤24),L1 分配不随运行期 tile 缩小;C8 路径 q/K 为 1B,L1/L0A/L0B 占用更低,L0C 两路径相同(`MatDtype` 均 4B);
- UB 布局与 dtype 无关(`WeightDtype` 恒 2B):非 packTail 低地址区 155904 B(topK=2048)+ 顶端 `mrgSortBuf0` 32768 B = 188672 B;packTail 低地址区 157440 B(outStride=2176)+ 32768 B = 190208 B,`[off, invoff)` 分别仍余 7936 B / 6400 B(`UB_SIZE` 顶界以上的库保留区不计入占用,见本节引言)。`defaultTopkIndices` 随 `outStride = ROUND_UP(topK*kpool + kpool - 1, 128)` 缩放,两份 `out` 按 `max(outStride, MAX_TOPK_NUM)` 保留旧输出缓冲契约;host 除 `topK <= MAX_TOPK_NUM=2048` 外还校验 packTail 的 `outWidth <= MAX_TOPK_RUN_NUM=2176`,二者共同构成该表的容量来源;
- 跨核接力(`kvSplit=1`)的标量 `val`(`SetNextCore`/`WaitPrevCore`/`ResetPrevCore`)固定借用 UB 偏移 0 的 4 字节,与 `totalSort` 首元素别名(见上文 `kvSplit=1` 段),不占独立槽位。
