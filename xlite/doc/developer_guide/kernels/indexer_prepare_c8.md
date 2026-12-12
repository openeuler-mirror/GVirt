# indexer_prepare_c8

## 功能概述

GLM-5.1 Lightning Indexer(LI)的 **C8(INT8 量化)** K/Q 预处理算子。Host 的 `RunIndexerPrepareC8` 启动一个 AIC/AIV 融合核,完成 LN/RoPE、BF16 Hadamard 矩阵乘和量化写回,处理 K 与(长序列时)Q:

- **K**:LayerNorm(使用传入 `norm_eps`)→ 前 64 维交错 RoPE → Hadamard 矩阵乘 → 动态量化,按 `slot_mapping` 写入 paged **INT8** `index_k_cache` 与 **FP16** `k_scale_cache`;`slot = -1`(padding)跳过。
- **Q**(`is_long`):每 head 做 RoPE → Hadamard → 量化(**不做 LayerNorm**),稠密写入 INT8 `q8`、FP16 `q_scale`,并把 Q scale 折叠进头权重 `scaled_weights`。
- **独立 K 测试入口**(`indexer_k_cache_c8`):同一 kernel、Q 阶段禁用,用于单测 K 路径。

固定配置:`dim = 128`、`rope_dim = 64`(`csrc/kernels/indexer_prepare_c8.h` 的 `IndexerC8Buffers`),量化上限为 127。`XRuntime::InitIndexerHadamard` 生成并复用归一化 Sylvester 矩阵 `H`,元素为 `±BF16(1/√128) = ±0.08837890625`。Indexer 用 head dim 128、RoPE dim 64、**任意 16 的倍数且 ≤ `XLITE_MAX_M0`(128)个头**(如 32 或 64),局部 `tpSize = 1`;head 数超过 32 时 Q 阶段按每 32 个 head 一块分多任务处理(见下文"总体结构与并行")。

数学语义:

1. K:`ln = LayerNorm(kw[:, :128], kNorm, kNormBias, eps)`;`ln[:, :64] = InterleavedRoPE(ln[:, :64], freqs[position])`;`h = BF16(ln @ H)`;动态量化 `q8, scale = dyn_quant(h, 127)`,按 slot 写 cache。
2. Q(每 head):前 64 维做交错 RoPE、后 64 维保持原值,随后 `h = BF16(q_rope @ H)`;量化得 `q8`、`q_scale`;`scaled_weights = FP16(原始头权重 × FP16(q_scale))`(不使用传入的 `scale`)。

动态量化(以变换后每行 128 元素 `x` 为单位,见 `csrc/kernels/indexer_prepare_c8.h` 的 `IndexerC8Buffers::Quantize`,商公式按 `__NPU_ARCH__` 分叉):`amax = max(|x|)`,scale 存 `FP16(amax × 1/127)`;非 3510 架构走乘法取整——`amax != 0` 时 `factor = 127 / amax`,对 `x*factor` 取整转 INT8(`amax==0` 的行 factor 为零,量化值与 scale 均写零);dav_c310(arch35)走真除法——对 `rint(x/scale)` 整块 `Div` 真除(与 `npu_dynamic_quant` 逐位一致),`amax==0` 的行把除数广播为 1.0 避免 0/0(量化值仍为零)。两式在恰为 `.5` 的商上舍向相反。

## 输入输出参数

Python 侧调用(`xlite/_C.pyi`):

```python
# 独立 K 测试入口
indexer_k_cache_c8(rt, k, k_norm, k_norm_bias, freqs, position, slot_mapping,
                   k_cache, scale_cache, norm_eps=1e-6)

# 完整 K+Q 路径(经 indexer_prepare,当 index_k_cache 为 INT8 时走 C8)
indexer_prepare(rt, kw, k_norm, k_norm_bias, freqs, position, index_head_dim,
               index_n_heads, rope_head_dim, block_size, index_k_cache, slot_mapping,
               norm_eps, q, scale, top_k, is_long, k_scale_cache=, q8=, q_scale=,
               scaled_weights=)   # k_scale_cache/q8/q_scale/scaled_weights 仅 C8 必填
```

host 侧有两个算子入口:

- `XliteOpIndexerPrepare`(`csrc/op.cpp` 的 `XliteOpIndexerPrepare`,关键字 `if (indexKCache.dtype == INT8)` LI-C8 分支)在 `indexKCache.dtype == INT8` 时走 LI-C8:约束 `indexHeadDim==128 && ropeHeadDim==64 && indexNHeads 为 16 的倍数且 1≤indexNHeads≤XLITE_MAX_M0(128) && kw 为 BF16 && kNorm/kNormBias 为 FP32 && q 为 BF16 && tpSize==1`,长序列时 `q/q8/qScale/scaledWeights` 必须非空;
- `XliteOpIndexerKCacheC8`(`csrc/op.cpp` 的 `XliteOpIndexerKCacheC8`)为独立 K 测试接口,禁用 Q 阶段。两者共用 `RunIndexerPrepareC8`。融合 kernel 的签名(`csrc/kernels/indexer_prepare_c8.h` 的 `INDEXER_PREPARE_C8_FUNC_DEFINE` 宏):

```cpp
indexer_prepare_c8_<dtype>(GM_ADDR kw, GM_ADDR weight, GM_ADDR bias, GM_ADDR freqs,
                           GM_ADDR positions, GM_ADDR slots, GM_ADDR k_cache,
                           GM_ADDR k_scale_cache, GM_ADDR q, GM_ADDR q8, GM_ADDR q_scale,
                           GM_ADDR scaled_weights, GM_ADDR hadamard, GM_ADDR workspace,
                           uint32_t k_cache_stride, uint32_t k_scale_cache_stride,
                           uint32_t block_size, uint32_t tokens, uint32_t row_stride,
                           uint32_t heads, uint32_t max_position, uint32_t capacity,
                           bool freqs_fp32, bool is_long, float norm_eps)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| kw / k | 输入(只读) | `[tokens, 128 + heads]` | bf16 | Indexer K 投影;前 128 列为 K,尾部 `heads` 列为头权重(heads=32 时即 `[tokens, 160]`) |
| weight(kNorm) | 输入 | `[128]` | fp32 | LayerNorm weight |
| bias(kNormBias) | 输入 | `[128]` | fp32 | LayerNorm bias |
| freqs | 输入 | `[max_position, 64]`(bf16/fp32 交错 cos/sin)或等价的 `[max_position, 32, 2]`(fp32)/`[max_position, 32]`(complex64) | bf16 / fp32 / complex64 | 预计算 RoPE 频率表;host 按 dtype 推断 `freqs_fp32`(`dtype != BF16` 即真,fp32 与 complex64 同走 fp32 路径) |
| positions | 输入 | `[tokens]` | int64 | 每个 token 的绝对序列位置 |
| slots(slot_mapping) | 输入 | `[tokens]` | int32 | token → cache 平坦槽位;`-1` 跳过(padding) |
| k_cache(index_k_cache) | 输出 | `[num_blocks, block_size, 1, 128]` | int8 | paged INT8 K cache;`capacity = num_blocks*block_size` |
| k_scale_cache | 输出 | `[num_blocks, block_size, 1, 1]` | fp16 | 每 token 一个 FP16 scale;短序列也写 |
| q | 输入(只读) | `[tokens, heads*128]` | bf16 | Indexer Q;仅 `is_long` 有效,否则传空(heads=32 时即 `[tokens, 4096]`) |
| q8 | 输出 | `[tokens, heads*128]` | int8 | 量化 Q;仅 `is_long` |
| q_scale | 输出 | `[tokens, heads]` | fp16 | 每 Q head 一个 scale;仅 `is_long` |
| scaled_weights | 输出 | `[tokens, heads]` | fp16 | `FP16(原始头权重 × FP16(q_scale))`;仅 `is_long` |
| hadamard | 输入 | `[128,128]` | bf16 | Runtime 复用的归一化 Sylvester 矩阵 |
| workspace | 临时空间 | `[4,cores,32,128]` | bf16 | 每个 AIC 的 Matmul 输入/输出各两份;`cores=min(rt.aicNum,tasks)` |
| k_cache_stride / k_scale_cache_stride | — | 标量 | uint32 | k_cache/k_scale_cache 的 dim-0 跨度(元素数);连续时分别等于 `block_size×128` 与 `block_size`,非连续时宿主传入真实跨距 |
| block_size | — | 标量 | uint32 | cache 块大小;K 的平坦槽位按 `dest/block_size` 分解为 (block, offset) 寻址,Q 行稠密写入不受影响 |
| tokens / row_stride / heads / max_position / capacity | — | 标量 | uint32 | `heads` 为 16 的倍数且 ≤ `XLITE_MAX_M0`;`max_position = freqs.shape[0]`;`capacity = k_scale_cache.numel` |
| freqs_fp32 | — | 标量 | bool | freqs 是否为 fp32(host 推断) |
| is_long | — | 标量 | bool | 长序列开关,启用 Q 阶段 |
| norm_eps | — | 标量 | float | LayerNorm epsilon |

`dest < 0 || dest >= capacity || pos < 0 || pos >= max_position` 的 K 行不读取 RoPE 频率表、不写 cache。前处理将其临时行置零,量化写回阶段跳过。

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
|---|---|---|
| `indexer_prepare_c8_bfloat16_t` | `csrc/kernels/indexer_prepare_c8_bfloat16_t.cpp` | kw/q 为 bf16;kNorm/kNormBias 为 fp32;k_cache 为 int8、scale 为 fp16 |

仅 BF16 一种实例化(head dim 128 / RoPE dim 64 固定;head 数为 16 的倍数且 ≤ `XLITE_MAX_M0`,见下文"多 head 支持")。dtype 分派见 `csrc/op.cpp` 的 `XliteOpIndexerPrepare` / `XliteOpIndexerKCacheC8`。kernel 使用 `KERNEL_TYPE_MIX_AIC_1_2`,每个 AIC 配对两个 AIV;Cube 部分复用 `Matmul<bfloat16_t,float,bfloat16_t>`。

## 实现原理

### 总体结构与并行

`RunIndexerPrepareC8` 从 Runtime 内存池分配 `[4,cores,32,128]` BF16 工作区,四个平面分别为 `prepared[0/1]`、`rotated[0/1]`。每个 AIC 在每个平面中独占一个 32 行 tile,两个 AIV 各最多处理 16 行。工作区大小由启动核数决定,24 个 AIC 时共 768 KiB。临时空间计入 DummyRun;固定矩阵独立占 32 KiB,首次使用时分配,在 Runtime 析构时释放。

顶层 `indexer_prepare_c8` 按 tile 分配任务。前 `ceil(tokens/32)` 个任务处理 K,长序列时再为每个 token 分配 `ceil(heads/32)` 个 Q 任务、每任务处理该 token 的一段(至多 32 个)head。任务按 `block_idx + i*block_num`(裸 CCE 内建,见下文 AscendC 迁移说明的 MIX 例外)轮询分配给 AIC/AIV 组合;K 尾块与 head 数非 32 倍数的 Q 尾块只处理有效行,没有有效行的 AIV 仍参与跨核同步。K、Q 复用同一份 UB,GM 双缓冲允许下一 tile 的前处理与上一 tile 的矩阵乘重叠。

### 多 head(>32)支持(chunked q-task)

heads=64 需要改动 Q 侧任务分解:旧实现假设 Q **每 token 恰好一个任务**——任务序号直接当 token 序号,Q 行寻址硬编码 32(`first * 32 + rowOffset`),mm 片高直接取 `heads`(=32)。heads=64 时单个任务无法承载,物理约束有三:

1. 任务片高固定 `INDEXER_C8_TILE_ROWS = 32`:AIC `TaskTilesInit` 的片形是 32×128×128,`Matmul` 分块按此设置;
2. UB ping-pong 按 32 行分配(`IndexerC8Buffers` 的 `rows = 32/2`,两个 AIV subblock 各 16 行,`rowOffset = get_subblockid() * rows`);
3. 一个 Q 任务还要随行携带 head weight 与 position 元数据,均为 32 行规格。

改法是把"每 token 一个 Q 任务"泛化为**按 head 分块**:`qChunks = ceil(heads/32)`,每 token 展开为 `qChunks` 个任务,每任务至多 32 个 head 行(`indexer_c8_prepare_tile` / `indexer_c8_store_tile` 的 query 分支):

- 任务解码:`token = (task - keyTiles) / qChunks`,`first = (task - keyTiles) % qChunks * 32 + rowOffset`;K 任务不变(一个 tile 覆盖 32 个 token);
- Q 行寻址去掉硬编码 32:`row = token * heads + first`,head weight 改为 `token * rowStride + first`(每 token 携带 `heads` 个权重,chunk 任务只取自己的切片);
- mm 片高改 `MIN(32, heads - chunkOffset)`,尾块只算有效行;position 每任务只搬 1 个(token 级)。

`heads` 本就是 kernel 参数(host 一直传,仅用于旧校验 `indexNHeads == 32`),现在参与 kernel 内任务分解。head 数约束由 **Top-K 消费侧的 cube 分形粒度**决定。prepare 自身的下限更松:K 路径逐行 scatter + slot 哨兵,count 可为任意值(token 数运行时可变,必须如此);Q 路径任务切分同样任意,但 head weight 的搬运用 `DataCopyPad` 对齐 2 字节粒度(`count * 2` 字节,等价原 `copy_gm_to_ubuf_align_b16` 形态),要求 count 为 8 的倍数,即 `heads % 8 == 0`。host 侧对 prepare 也检查 `%16`,是因为其输出(q8/qScale/scaledWeights)与 Top-K 同属一条流水线,在最早入口拒掉非法 head 数比留到 Top-K 截断/错位要好:

- `%16 == 0`:Top-K 把 head 权重矩阵按 `weightBlockSize = 32/sizeof(WeightDtype)`(fp16 即 16)列一块做 Nd2Nz 转置搬入 L1,`wkBlockNum = nHeads / weightBlockSize` 为整除运算;其 QK mmad 逐 query token 发起,n 维为 `nHeads`(N0 分形 16 列)——heads 非 16 倍数时前者截断、后者落在非整数个分形上;
- `≤ XLITE_MAX_M0(128)`:沿用历史 M0 维上限作为入口宽上界;现行 Top-K 因 L0C 容量把有效上限收紧到 **nHeads ≤ 64**(`csrc/op.cpp` 的 `XliteOpIndexerTopK` 共通校验 `nHeads > 64` + `csrc/kernels/indexer_topk.h` 的 `IndexerTopK::Init` 断言 `nHeads <= 64 && blockSize <= 128`),head 数 > 64 的配置会在 Top-K 处被直接拒绝。

Top-K kernel 本体逐 head 行独立打分(head-generic),heads=64 只需 host 侧放宽检查,无需改动。

### IndexerC8Buffers 与 Init

`IndexerC8Buffers`(`csrc/kernels/indexer_prepare_c8.h` 的 `IndexerC8Buffers`)持有全部 UB 缓冲(`ub_weight`/`ub_bias`/`x`/`tmp`/`other`/`trig`/`cos`/`sin`/`bf`/`trig_bf`/`rounded`/`half_values`/`quant`/`stats`/`scale`/`factor`/`numerator`/`scale_half`/`scale_scatter`/`scaled_weights`/`position`/`slot`/`head_weight` 及 RoPE 的 gather 索引表),K、Q 阶段复用。全部槽位持有**裸 `__ubuf__` 指针成员**,各使用点经 `UbView` 就地重绑常量位置视图(`tmp` 直通 norm.h `reduce_sum` 的裸指针签名);u32/u8/u64/u16 等 dtype 孪生视图(浮点窗的 u32 位型 `Gather` 面、`rounded` 的 u8 位图 + u64 读回、`scale_half`/`scale_scatter` 的 u16 `Brcb` 面)也在调用点现场派生(auto-sync 修复:LocalTensor 成员会把位置洗成运行期 load)。每个 AIV 占 69,568 字节;position、slot、head weight 随 GM 双缓冲保留两份。

`Init`(`csrc/kernels/indexer_prepare_c8.h` 的 `IndexerC8Buffers::Init`)在进入循环前**预计算全部 gather 索引与符号表**,使逐行变换用 `Gather` 替代标量寻址:

- `cos_indices`/`sin_indices`/`swap_indices`:RoPE 相邻对(cos 取偶位、sin 取奇位、swap 取配对元素)的 UB 字节偏移,用 `Adds`(Level-0 位掩码形态)+ `sign_masks`(`csrc/kernels/indexer_prepare_c8.h` 的 `IndexerC8Buffers::Init`,关键字 `sign_masks` / `Adds(rounded, rounded, int32_t((1u << bit) * sizeof(float))`)在 `rounded` 上生成,再为每行加上对应的基址偏移;
- `rope_sign` 初始化为全 1,再用 0x5555 位掩码 `Duplicate`(Level-0)在对应位写 -1。

`row_indices` 用于把各行的均值、方差和 amax 汇集成连续向量,批量计算倒数与 scale。

### RoPE、矩阵乘与量化

1. **RoPE**(前 64 维相邻对,尾部不变):`IndexerC8Buffers::RoPE` 用 `Gather`(Level-0 全位掩码形态,repeat=行数、dstRepStride=8)按 `cos_indices`/`sin_indices`/`swap_indices` 取出 cos/sin/配对元素,`Mul`×2(Level-0,行距/广播步长原值)+ `Mul`(符号) + `Add` 得旋转结果,转 BF16 后由 `indexer_c8_prepare_tile` 写入 GM。同一 token 的 Q head 共享同一行 trig。
2. **Hadamard**:AIC 用 `Matmul` 对当前 tile 与 BF16 归一化矩阵做乘法,FP32 累加、BF16 输出。分块和 L1/L0 搬运复用现有 BF16 Matmul。
3. **动态量化**:`indexer_c8_store_tile` 从 GM 读取 BF16 结果、转为 FP32,调用 `IndexerC8Buffers::Quantize`(`#if __NPU_ARCH__` 分叉):`Abs` → `ReduceMax`(每行 amax,kernel_macro.h 树归约 helper) → `Muls`(scale = amax/127)→ FP16 scale 转换;商公式按架构二选一(`csrc/kernels/indexer_prepare_c8.h` 的 `IndexerC8Buffers::Quantize`,关键字 `arch35 npu_dynamic_quant`):非 dav_c310(发布版参考)`Duplicate` factor=0/numerator=127 → `CompareScalar`(CMPMODE::NE)选出非零行位图(Level-0 运行期位掩码)→ 非零行 `Div(127, amax)` 得 factor → `Muls`(x*factor),`amax==0` 的行 factor 为零;dav_c310(arch35 公式,与 `npu_dynamic_quant` 逐位一致)把每行 scale 广播为除数(`amax==0` 的行广播 1.0,避免 0/0)后对整块 `Div` 真除 `rint(x/scale)`——两式在恰为 `.5` 的商上舍向相反。取整链公共:`Cast(CAST_RINT)` 直接 FP32→INT32 取整(避免 FP16→INT8 二次舍入) → `Cast(CAST_NONE)` → `Cast(CAST_NONE)` → `Cast(CAST_NONE)` 得 INT8。转换指令使用 Level-0 调用(`isSetMask=false`,读入口钉住的全位掩码,repeat 包络)批量处理各行,`[0, count)` 窗口段钉位窗处理。

`indexer_c8_prepare_tile` 成组搬入 BF16 行与元数据(`DataCopy`/`DataCopyPad`),K 的 trig 按 position 逐行搬运,每个 Q tile 中,每个 AIV 只读一行 trig;freqs 为 fp32 时先舍入 BF16。`indexer_c8_store_tile` 对 K 按 slot 散列写 INT8 行与精确 2 字节 FP16 scale——平坦槽位分解 `block = dest/block_size`、`offset = dest%block_size`,INT8 写 `k_cache + block*MAX(k_cache_stride, block_size*dim) + offset*dim`(`DataCopyPad`,b8 等价原语),scale 写 `k_scale_cache + block*MAX(k_scale_cache_stride, block_size) + offset`(`Brcb` 散射后 2 字节 `DataCopyPad`);对 Q,每个 AIV 连续写出 16 个 head 的 Q8、scale 和 scaled weights。

### K 前处理

每个 AIV 在 `Init` 中将 weight/bias 搬入 UB(`DataCopyPad`,b32 等价原语)。K tile 搬入后调用 `IndexerC8Buffers::LayerNorm`:FP32 `Muls`(x/n) → `reduce_sum`(均值) → `Gather` 汇集 → `Adds`(减均值) → `Mul` → `Muls`(除以 dim) → `reduce_sum`(方差) → `Gather` 汇集 → `Adds`(eps) → `Sqrt` → `Div`(求倒数,`[0, count)` 窗口段由 `SetMask(count)` 钉位窗、其余读全位掩码) → `Muls`(归一化) → weight/bias 仿射(Level-0,src1 行广播),再 `ConvertOutput/Input` 经 BF16 舍入。归约沿用 `norm.h` 的 128 维路径,随后做 RoPE 并写入当前 prepared tile。

### Q 前处理与权重

每个 Q tile 对应一个 token 的一段(≤32 个 head;heads>32 时每 token 占 `ceil(heads/32)` 个 tile),两个 AIV 各处理 16 个 head。**无 LayerNorm**,共享 position/trig,RoPE 后写入 prepared tile。对应的 BF16 head weight 切片一次搬入并保留到计算 `scaled_weights` 时使用;量化后将已舍入为 FP16 的 Q scale 和 BF16 头权重转为 FP32 相乘,最后舍入 FP16 写 `scaled_weights`。

### 流水线同步

核内 MTE2(搬入)↔ V(计算)↔ MTE3(写回)用 `SetFlag`/`WaitFlag<HardEvent::…>` 同步;LN/量化归约结果由 S 管线读取前使用 V→S 事件。跨核沿用 Indexer 的 mode 2 握手:两个 AIV 完成 prepared 写入后,由 MTE3 发出事件 2/3;AIC 等待后做 Matmul,由 FIX 发出事件 0/1;AIV 等待后量化、写回。每组 AIC/AIV 初始最多准备两个 tile,消费当前 rotated tile 后才复用同一槽位,避免 Cube 覆盖尚未读取的数据。结束时排空本核流水。

### 片上缓冲分配与占用汇总(AIV UB + AIC L1/L0A/L0B/L0C)

本算子为混合核(`KERNEL_TYPE_MIX_AIC_1_2`,1 AIC : 2 AIV)。AIV 侧 `IndexerC8Buffers::Init`(`csrc/kernels/indexer_prepare_c8.h` 的 `IndexerC8Buffers::Init`)自偏移 0 顺序排布全部 UB 槽位,`assert(off <= UB_SIZE)` 收尾,每 AIV(向量 subblock)一份,K、Q 两阶段复用同一布局;AIC 侧复用 `Matmul<bfloat16_t, float, bfloat16_t>`(`csrc/kernels/matmul.h` 的 `Matmul::Init`,调用见 `csrc/kernels/indexer_prepare_c8.h` 的 `indexer_prepare_c8` cube 分支,固定 tile `(m0,n0,k0)=(INDEXER_C8_TILE_ROWS,128,128/4)=(32,128,32)`（k0 为单次 Mmad 的 K 量程，K=128 的 Hadamard 规约分 4 次 Mmad）,`hasBias=hasDeqScale=false`):L1 上 `l1aBuf`(`TPosition::A1`)与 `l1bBuf`(`TPosition::B1`)同处 512KB 物理存储、`bufferAddr` 连续累进,各持两份乒乓,L0A(`A2`)/L0B(`B2`)/L0C(`CO1`)三级物理独立、各自从偏移 0 重新起排。硬件容量(910B/dav C220,NpuArch 2201,CANN 平台配置 `l0_a_size`/`l0_b_size`/`l0_c_size`/`l1_size`):L0A 64KB、L0B 64KB、L1 512KB,L0C 总容量 128KB（`l0_c_size=131072`，16 bank × 8KB），Mmad 累加缓冲即 `TPosition::CO1` 且占满整个 L0C;AIV UB 预算取 `UB_SIZE`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,C220 为 192KB/4KB×48 bank,C310/3510 为 248KB——256KB bank 总量保留 8KB 后的可用额度;下表按约束侧 C220 的 192KB 计)。dtype 记法:仅 BF16 一种实例化;UB 槽位横跨 float/bfloat16_t/half/int32_t/int8_t/int64_t/uint32_t 多种类型,尺寸全部由 `dim=128`、`rope_dim=64`、`rows=INDEXER_C8_TILE_ROWS/2=16`(`csrc/kernels/kernel_param.h` 的 `INDEXER_C8_TILE_ROWS`)三个编译期常量决定,与 token 数、head 数、is_long、freqs 路径、block_size 均无关,单占用列即对全部配置成立。典型配置取 GLM-5.1 LI:heads=32、is_long=1(heads 只改变任务数与 `head_weight` 双缓冲的内容宽度,不改变任何槽位尺寸)。

**AIV UB(IndexerC8Buffers,每 AIV 一份,预算 192KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `ub_weight` | (dim=128) | float | 1(常驻,LN 仿射) | `dim*sizeof(float)` | 512 |
| `ub_bias` | (128) | float | 1(常驻,LN 仿射) | 同上 | 512 |
| `x` | (rows=16, 128) | float | 1 | `rows*dim*sizeof(float)` | 8192 |
| `tmp` | (16, 128) | float | 1(LN/RoPE/量化复用;norm.h `reduce_sum` 直吃裸指针) | 同上 | 8192 |
| `other` | (16, rope_dim=64) | float | 1(RoPE swap 载体) | `rows*rope_dim*sizeof(float)` | 4096 |
| `trig` | (16, 64) | float | 1(freqs,fp32 路径) | 同上 | 4096 |
| `cos` | (16, 64) | float | 1(RoPE) | 同上 | 4096 |
| `sin` | (16, 64) | float | 1(RoPE) | 同上 | 4096 |
| `bf` | (16, 128) | bfloat16_t | 1(MTE2 搬入/V↔MTE3 中转) | `rows*dim*sizeof(bfloat16_t)` | 4096 |
| `trig_bf` | (16, 64) | bfloat16_t | 1(freqs bf16 路径与 BF16 舍入中转) | `rows*rope_dim*sizeof(bfloat16_t)` | 2048 |
| `rounded` | (16, 128) | int32_t | 1(gather 偏移表底/量化取整) | `rows*dim*sizeof(int32_t)` | 8192 |
| `half_values` | (16, 128) | half | 1 | `rows*dim*sizeof(half)` | 4096 |
| `quant` | (16, 128) | int8_t | 1(量化输出) | `rows*dim*sizeof(int8_t)` | 2048 |
| `stats` | 64 float(256B 槽) | float | 1(每行均值/方差/amax) | `VECTOR_MAX_BYTESIZE` | 256 |
| `scale` | 64 float(256B 槽) | float | 1 | 同上 | 256 |
| `factor` | 64 float(256B 槽) | float | 1(非 3510 路径) | 同上 | 256 |
| `numerator` | 64 float(256B 槽) | float | 1(非 3510 路径) | 同上 | 256 |
| `scale_half` | 128 half(256B 槽) | half | 1(scale FP16 中转) | 同上 | 256 |
| `scale_scatter` | 16 个 32B 对齐散射槽 | half | 1(`Brcb` 逐行 2B scale 散射) | `rows*UB_BUF_ALIGN_SIZE` | 512 |
| `scaled_weights` | 128 half(256B 槽) | half | 1(Q 阶段) | `VECTOR_MAX_BYTESIZE` | 256 |
| `position` | (rows=16) int64 | int64_t | 2(GM 双缓冲) | `rows*sizeof(int64_t)` | 256 |
| `slot` | (16) int32 | int32_t | 2(GM 双缓冲) | `rows*sizeof(int32_t)` | 128 |
| `head_weight` | (16) bfloat16_t | bfloat16_t | 2(GM 双缓冲) | `rows*sizeof(bfloat16_t)` | 64 |
| `cos_indices` | (16, 64) uint32 | uint32 | 1(常驻,Init 期预计算) | `rows*rope_dim*sizeof(uint32_t)` | 4096 |
| `sin_indices` | (16, 64) uint32 | uint32 | 1(常驻) | 同上 | 4096 |
| `swap_indices` | (16, 64) uint32 | uint32 | 1(常驻) | 同上 | 4096 |
| `row_indices` | 64 uint32(256B 槽) | uint32 | 1(常驻,行间归约汇集) | `VECTOR_MAX_BYTESIZE` | 256 |
| `rope_sign` | 64 float(256B 槽) | float | 1(常驻 ±1 符号) | 同上 | 256 |
| **合计** | | | | | **69568** |

**AIC L1(A1/B1,容量 512KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l1aBuf` | `(m0=32, k8TileSize=8*k0=256)`(K 方向预取窗) | bfloat16_t | 2(事件0/1) | `m0*k8TileSize*sizeof(bfloat16_t)` | 32768 |
| `l1bBuf` | `(n0=128, k4TileSize=4*k0=128)`(Hadamard 矩阵 tile) | bfloat16_t | 2(事件2/3) | `n0*k4TileSize*sizeof(bfloat16_t)` | 65536 |
| **合计** | | | | | **98304** |

**AIC L0A(A2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l0aBuf` | `(m0=32, k0=32)` | bfloat16_t | 2(事件0/1) | `m0*k0*sizeof(bfloat16_t)` | 4096 |
| **合计** | | | | | **4096** |

**AIC L0B(B2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l0bBuf` | `(n0=128, k0=32)` | bfloat16_t | 2(事件0/1) | `n0*k0*sizeof(bfloat16_t)` | 16384 |
| **合计** | | | | | **16384** |

**AIC L0C(CO1 区,容量 128KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l0cBuf` | `(m0=32, n0=128)` | float | 1(事件0) | `m0*n0*sizeof(float)` | 16384 |
| **合计** | | | | | **16384** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| AIV UB(每 AIV) | 192 KB | 69568 B | 35.4% |
| AIC L1 | 512 KB | 98304 B | 18.8% |
| AIC L0A | 64 KB | 4096 B | 6.3% |
| AIC L0B | 64 KB | 16384 B | 25% |
| AIC L0C(CO1) | 128 KB | 16384 B | 12.5% |

要点:

- **UB 布局是编译期定值**:`dim=128`、`rope_dim=64`、`rows=16` 三个常量决定全部 28 个槽位共 69568 B,与 token 数、head 数、is_long、freqs 的 fp32/bf16 路径、block_size 均无关——K、Q 阶段与两条 freqs 路径(`trig`/`trig_bf` 槽都已预留)复用同一布局;
- AIC 侧 Hadamard 片形固定 `(m0,n0,K)=(32,128,128)`(单次 Mmad 的 K 量程 k0=32):L1 98304 B(18.8%)、L0C 16384 B(12.5%)均宽裕,片高上限来自 `INDEXER_C8_TILE_ROWS=32`;heads>32 由 chunked q-task 按 32 个 head 一块分解任务(见上文「多 head 支持」),不放大任何片上缓冲;
- UB 大头是三个 `rows*dim*4=8192B` 的 fp32 槽(`x`/`tmp`/`rounded`)与九个 4096B 槽(`other`/`trig`/`cos`/`sin`/`bf`/`half_values` 及三个 gather 索引表),合计 61440 B(88%);常驻的 weight/bias 行(`ub_weight`/`ub_bias`)与 8 个 256B 标量槽共约 3KB;
- `position`/`slot`/`head_weight` 三个元数据槽随 GM 双缓冲保留两份(共 448B),是仅有的乒乓槽位;跨核交接(事件 2/3 由 AIV、0/1 由 AIC)与 `[4,cores,32,128]` GM 工作区不占 UB。

## AscendC 迁移说明(路线 A:保结构换 API)

`csrc/kernels/indexer_prepare_c8.h` 的 AIV 侧已由 CCE 内联 API 迁移到 AscendC 官方 API:保留 `IndexerC8Buffers` 类骨架与 UB 字节偏移布局(占用表不变)、`set_flag`/`wait_flag` 手工流水编排、`INDEXER_PREPARE_C8_FUNC_DEFINE` 入口宏(launch stub `aclrtlaunch_indexer_prepare_c8_<dtype>` 签名不变)与 Cube 分支整体,只逐条替换 AIV 侧 CCE 调用;迁移时守卫为 `__DAV_C220_VEC__`,现已扩展为 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构形式(CUBE 分支的 `__DAV_C220_CUBE__` 守卫同步扩展为 `|| __DAV_C310_CUBE__`)。本算子特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| **`block_idx`/`block_num`(MIX 内核例外)** | **保留裸 CCE 内建(同 `get_imm` 保留面,勿换 `GetBlockIdx()`)**:本算子是 `KERNEL_TYPE_MIX_AIC_1_2`,dav_c220 的 `GetBlockIdxImpl()` 在 AIV 侧返回 `get_block_idx()*get_subblockdim()+get_subblockid()`(subblock 展平索引),AIC 侧返回裸 `get_block_idx()`——两侧不一致会让 task 分解/工作区寻址/跨核握手(当时为 `ffts_cross_core_sync`,R15-2 起为等价的 `CrossCoreSetFlag`)失配死锁(设备实证:507014 aicore timeout,AIC 卡在 `wait_flag_dev`)。二者仅在 `subblockdim==1`(纯 AIV launch)时等价——先前轮次迁移的内核均属此类,坑从未暴露。`get_subblockid()` → `GetSubBlockIdx()` 核实 1:1(impl 直落 `get_subblockid`) |
| Init 的 `sign_masks` 位掩码 `vadds`(0xAAAA…逐位分解生成 gather 偏移表)与 0x5555 掩码 `vector_dup`(rope_sign 符号翻转) | Level-0 `Adds`/`Duplicate` 各自带 `uint64_t mask[2]` 位掩码(非连续窗口不可折叠 count);mask 数组 = 原 `set_vector_mask(0, mask)` 的 (lo, hi);全宽段间的 `ResetMask` 恢复全位掩码供后续 `isSetMask=false` 调用读取 |
| `SetMask(count)` + `vgather`(stats 行均值/方差/amax 汇集) | `Gather` Level-2 count 形态:count 掩码窗口折叠进元素计数 mask,尾段路径 repeat=1、dstRepStride=8 与原调用一致;src 绑 `tmp` 原址 u32 视图 |
| RoPE 的全掩码多 repeat `vgather`×3(cos/sin/swap) | `Gather` Level-0 `mask[]` 形态传全位掩码 {-1,-1}(精确复刻原 `set_vector_mask(-1,-1)` 寄存器状态,避免单掩码形态 hi=0 对 repeat>1 的窗口截断) |
| RoPE/LayerNorm 仿射的行距/广播步长 `vmul`/`vadd`(dstRep 8 vs 16、src1RepStride=0) | Level-0 `Mul`/`Add` 逐参平移(广播与 gap 步长不可折叠 count) |
| `SetMask(count)` 窗口内的 repeat-1 标量链(`vadds`/`vsqrt`/`vdiv`/`vector_dup`/`vmuls`/`vconv`) | `SetMask(count)` 钉一次 `[0, count)` 位窗(count ≤ 64,单低位寄存器),`Adds`/`Sqrt`/`Div`/`Duplicate`/`Muls`/`Cast` 以 Level-0 `isSetMask=false` 读窗口,组尾 `ResetMask` 恢复全位掩码 |
| `set_vector_mask(0, nonzero)` + `vdiv`(非零行求 factor) | Level-0 `Div` 位掩码形态(运行期位图不可折叠) |
| `vcmpvs_ne`(非零行位图,非 3510 路径) | `CompareScalar(dst_u8, src, scalar, CMPMODE::NE, …)`(本仓首次使用):dav_c220 impl 直落同一条 `vcmpvs_ne`(mask 形参被 impl 丢弃,与原指令掩码无关性一致);位图读回用 `rounded` 的 u64 面裸 `__ubuf__` 解引用(Raw UB deref) |
| Quantize 转换链 `vconv_f322s32r`/`vconv_s322f32`/`vconv_f322f16`/`vconv_f162s8` | `Cast(CAST_RINT)`/`Cast(CAST_NONE)`×3,Level-0 `isSetMask=false`(读钉住的全位掩码),repeat 包络保持原值(repeat×64/×128,quant_q_c8 同款实证) |
| `vabs` / `vector_dup(ub.trig, 0, trigRows)` | Level-0 `Abs`/`Duplicate`(`isSetMask=false`,读钉住的全位掩码),repeat 包络 |
| `copy_gm_to_ubuf_align_b32`(weight/bias 常驻加载) | `DataCopyPad` + `DataCopyExtParams(1, bytes, 0,0,0)` + `DataCopyPadExtParams<T>()`(字段 1:1,b32 直调形态) |
| `copy_gm_to_ubuf_align_b16`(K 行多 burst gather、Q head weight 字节粒度) | `DataCopyPad` + `DataCopyExtParams`(nBurst/lenBurst 字节/srcGap 逐字段平移;blockLen=字节) |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(position/slot/trig/prepared/rotated/q8/scale) | 运行时分支复刻 helper 分派:32B 整倍数走 `DataCopy`(params/count 形态),否则 `DataCopyPad`(GM→UB 显式第 4 参,UB→GM 无第 4 参;R10 同款) |
| `copy_ubuf_to_gm_align_b8`(K 行 INT8 scatter)/ 2 字节 scale scatter | `DataCopyPad`(`DataCopyExtParams(1, dim, 0,0,0)` b8 1:1 / `DataCopyParams(1, 2, 0, 0)` b16 1:1) |
| `vbrcb`(scale 散射) | `Brcb`(u16 视图,repeat=ceil(count/8)、`BrcbRepeatParams{1,8}`) |
| UB/GM 标量读(`position[curr][r]`/`slot[curr][r]`/`stats[r]`/`factor[r]`/位图 u64) | 裸 `__ubuf__` 成员指针解引用(Raw UB deref:`GetValue` 的 `__inout_pipe__(S)` 附加每次读取的隐式管线处理,prepare_tile 的 MTE2_S 配对已定序),每处先取 `__ubuf__` 指针再按行下标直读 |
| `set_flag`/`wait_flag`(V↔MTE2/MTE3、MTE2↔S/V、V↔S、MTE3↔MTE2、MTE3→V EVENT_ID1)/`pipe_barrier`/`set_atomic_none` | `SetFlag`/`WaitFlag<HardEvent::…>`/`PipeBarrier`/`SetAtomicNone`(事件对逐条平移,含 AIC/AIV 两侧 EVENT_ID1 计数) |
| 掩码寄存器状态管理 | 入口 `set_mask_norm`+`set_vector_mask(-1,-1)` 保留为裸调用并升级为 Level-0 `isSetMask=false` 调用的**入口钉住全位掩码**;窗口类调用以 `SetMask(count)` 钉位窗、组尾 `ResetMask` 复位(count-form Gather 留下的窗口也由其后的 `ResetMask` 清除);保留面(`ConvertInput`/`ConvertOutput`、kernel_macro.h `SetMask`+`ConvertInput` 组合、norm.h `reduce_sum`)仍按寄存器状态取掩码 |
| 保留面 | `ConvertInput`/`ConvertOutput`(kernel_macro.h 共享张量签名;内部 Level-0 Cast,环境掩码行为不变)、norm.h `reduce_sum`、kernel_macro.h `SetMask`(同)、Cube 分支(`Matmul` 等)整体、`block_idx`/`block_num`(上文 MIX 例外)。跨核同步 `wait_flag_dev`/`ffts_cross_core_sync` 已于 R15-2 换 AscendC `CrossCoreSetFlag<2, PIPE_FIX/PIPE_MTE3>`/`CrossCoreWaitFlag`(dav_c220 impl 即同两条原语,config 位段 `1\|mode<<4\|flag<<8` 由模板实参内部编码,flag 0/1=AIC→AIV、2/3=AIV→AIC,编排不变),不再属保留面 |
| UB 槽位与 AscendC 视图 | 全部槽位改持裸 `__ubuf__` 指针成员(auto-sync 修复:LocalTensor 成员会把位置洗成运行期 load、武装 `--cce-auto-sync`),各使用点经 `UbView` 就地重绑常量位置视图;norm.h `reduce_sum` 的 raw 签名直接吃 `tmp` 裸指针;`x`/`tmp`/`other`/`trig`/`cos`/`sin`/`stats` 的 u32 视图(`xU32` 等)在调用点现场派生供 `Gather`;`rounded` 的 u8/u64 视图(CompareScalar 位图 + 读回)、`scale_half`/`scale_scatter` 的 u16 视图(`Brcb`)同为此法;GM 地址簿(kw/q/freqs/positions/slots/prepared/rotated/kCache/kScaleCache 等)亦为裸 `__gm__` 指针,`GmView` 使用点重绑 |

计数语义:向量化调用现为 Level-0 `isSetMask=false`(全宽段读入口钉住的全位掩码,repeat 包络保持原值——包络≥精确值,尾部 lane 的 UB 残留行为与迁移前一致,GM 写回恒为字节精确);`SetMask(count)` 钉位窗供 `[0, count)` 窗口段读取(count-form `Gather` 仍为精确 count);RoPE/LayerNorm 的行距/广播步长指令保持 Level-0 原步长。迁移前后 GM 字节逐位一致。

验证:`tests/kernels/test_indexer_c8.py` 全量(prepare 52 场景 + Top-K 260 场景)与 `tests/kernels/test_indexer_k_cache_c8.py`(26 场景)迁移前基线与迁移后均 PASS(NPU 实测,另有一次全量复跑防 flakiness;日志 `agent_log_scripts/ascendc_migration/indexer_prepare_c8/`,含单场景 probe 复现死锁与修复的完整过程)。

### 预存在特性(迁移前后行为一致,未顺手修,备案)

- `rounded` 同窗三用(int32 取整槽 + `CompareScalar` u8 位图(仅 8 字节)+ u64 读回):位图先写、随后被取整链覆盖,与迁移前的 `vcmpvs_ne` 复用一致;
- `vcmpvs_ne`/`CompareScalar` 均不读向量掩码寄存器(dav_c220 impl 丢弃 mask 形参),legacy 在任意掩码状态下调用,行为一致;
- Level-2 `Gather` 的 count 掩码在 count==64(u32 的 typeLen)时取全位掩码(陷阱):本核 count ≤ 16(rows=16),不可达;
- `Init` 无条件加载 weight/bias(host 保证 C8 路径两张量必填),与原 `copy_gm_to_ubuf_align_b32` 一致;
- store_tile Q 路径 `SetMask(count)`+`ConvertInput` 依赖掩码寄存器跨调用传递(`ConvertInput` 的 Level-0 Cast 读掩码寄存器),保留为裸调用组合。
