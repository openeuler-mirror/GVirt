# indexer_prepare

## 功能概述

DSA(DeepSeek Sparse Attention)indexer 的 K/Q 预处理融合算子(核内函数 `norm_ropex_cache_muls`,见 `csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`)。对 indexer 的 K 投影 `kw` 执行:LayerNorm → 前缀 GPT-J 交错式 RoPE → 写入 paged `index_k_cache`;当 `is_long` 为真(序列长度超过 topK 走长序列路径)时,额外对 Q 做 per-head RoPE(原地,仅稀疏注意力 token),并对 `kw` 尾部的 `index_n_heads` 个头权重列按 `scale` 缩放(仅对 position ≥ top_k 的 token)。该算子是 `indexer_scores`/`indexer_topk` 的前置步骤,为其准备好归一化、加旋转位置编码后的 K cache 与 Q。

数学语义(见测试 `tests/kernels/test_indexer_prepare.py` 的 `run_case` 参考实现,关键字 `F.layer_norm(kw_ref[:, :index_head_dim]` / `apply_rotary_emb`):

1. `ln = LayerNorm(kw[:, :index_head_dim], kNorm, kNormBias, eps)`;
2. `ln[:, :rope_head_dim] = InterleavedRoPE(ln[:, :rope_head_dim], freqs_cis[position])`,并把结果按 `slot_mapping` scatter 到 `index_k_cache`;
3. 长序列路径(`is_long`):`q` 每个 head 的 `rope_head_dim` 前缀原地 RoPE,**仅 position ≥ top_k 的 token**(position < top_k 的 token 走稠密注意力,见下);`kw[:, index_head_dim : index_head_dim+index_n_heads] *= scale`(仅 `position ≥ top_k` 的 token)。

### 稠密注意力 token 的跳过

`p0 < topK` 的 token 走稠密注意力(`indexer_topk` 对这些位置不算 topk,见 [indexer_topk.md](indexer_topk.md)),它们的 Q 不参与稀疏选路,因此 Q-RoPE 是可省的。长序列路径把 `minPosition = top_k` 传给 `rope_complex_and_cache`(`csrc/kernels/indexer_prepare.h` 的 `indexer_prepare`,关键字 `rope_complex_and_cache<Dtype>(token_num, index_n_heads` 长序列调用,`top_k` 作为 `minPosition` 实参):每行先读位置,`pos_per_row < minPosition` 的行直接 `continue`(`csrc/kernels/rope_complex_and_cache.h` 的 `rope_complex_and_cache`,关键字 `if (pos_per_row < minPosition)` skip)——跳过该行 Q 的 RoPE 载入、旋转与写回。注意该跳过仅在**非 cache 模式**生效(`need_v_cache` 时 `minPosition` 归零,`csrc/kernels/rope_complex_and_cache.h` 的 `rope_complex_and_cache`,关键字 `minPosition = need_v_cache ? 0 : minPosition`;K 写 cache 不能跳,否则 cache 出洞),而 indexer 的 Q-RoPE 调用恰好不传 cache 参数。同理,步骤 3 的 muls 尾列缩放由 `need_muls = scale_repeat > 0 && ipos >= top_k` 门控(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `bool need_muls = scale_repeat > 0 && ipos >= top_k`),稠密 token 的头权重列保持原值——因为它们直接走 dense 路径,不会被 `indexer_topk` 的加权求和消费。

## 输入输出参数

Python 侧调用(`tests/kernels/test_indexer_prepare.py` 的 `run_case`,关键字 `indexer_prepare(` 调用段):

```python
indexer_prepare(
    rt,
    kw,
    k_norm,
    k_norm_bias,
    freqs_cis,
    position,
    index_head_dim,
    index_n_heads,
    rope_head_dim,
    block_size,
    index_k_cache,
    slot_mapping,
    norm_eps,
    q,
    scale,
    topK,
    is_long,
)
```

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpIndexerPrepare`。kernel 签名(`csrc/kernels/indexer_prepare.h` 的 `INDEXER_PREPARE_FUNC_DEFINE`):

```cpp
indexer_prepare_<dtype>(GM_ADDR kw, GM_ADDR kNorm, GM_ADDR kNormBias, GM_ADDR freqs,
                        GM_ADDR position, uint32_t token_num, uint32_t index_head_dim,
                        uint32_t index_n_heads, uint32_t rope_head_dim, uint32_t block_size,
                        float norm_eps, bool norm_in_fp32, GM_ADDR index_k_cache,
                        GM_ADDR slot_mapping, uint32_t index_k_cache_stride, GM_ADDR q,
                        float scale, uint32_t top_k, bool is_long)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| kw | 输入/输出 | `[token_num, index_head_dim + index_n_heads]` | fp16 / bf16 | indexer K 投影。前 `index_head_dim` 列为 LN 输入;启用 cache 时 kw 只读,尾列在长序列路径下被原地缩放;行宽须为 16 元素(32B)倍数(见"行宽对齐约束") |
| kNorm | 输入 | `[index_head_dim]` | fp32(或与 kw 同 dtype) | LayerNorm weight |
| kNormBias | 输入 | `[index_head_dim]` | fp32(或与 kw 同 dtype) | LayerNorm bias |
| freqs | 输入 | `[max_seq_len, rope_head_dim/2]` complex(即 `[max_seq_len, rope_head_dim]` float 交错 cos/sin) | fp32 | 预计算的 RoPE 频率表,按 token 绝对位置索引 |
| position | 输入 | `[token_num]` | int64 | 每个 token 的绝对序列位置(= 各 batch 的 `cached_lens[i]` 起始偏移累加) |
| index_k_cache | 输出 | `[num_blocks, block_size, 1, index_head_dim]` | fp16 / bf16 | paged indexer K cache(末维前的 `1` 为单 head 维);`block_size=0` 时禁用缓存 |
| slot_mapping | 输入 | `[token_num]` | int32 | token → cache 平坦槽位映射 |
| index_k_cache_stride | — | 标量 | uint32 | index_k_cache 的 dim-0 跨度(元素数);连续时等于 block_size×index_head_dim,非连续时由宿主传入真实跨距 |
| q | 输入/输出 | `[token_num, index_n_heads * index_head_dim]` | fp16 / bf16 | indexer Q;仅 `is_long` 时被原地 RoPE,且只对 position ≥ top_k 的 token(稠密 token 跳过) |
| index_head_dim / index_n_heads / rope_head_dim / block_size / token_num | — | 标量 | uint32 | 维度参数,`total_dim = index_head_dim + index_n_heads`;所有维度要求为 64 的倍数(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls` 注释,关键字 `all dims are expected to be multiples of 64`) |
| norm_eps | — | 标量 | float | LN epsilon |
| norm_in_fp32 | — | 标量 | bool | kNorm/kNormBias 是否为 fp32(host 侧由 dtype 推断) |
| scale | — | 标量 | float | 长序列路径的头权重缩放系数(测试中为 `1/sqrt(n_heads*head_dim)`) |
| top_k / is_long | — | 标量 | uint32 / bool | muls 门控阈值与长序列开关 |

### 行宽对齐约束

kw 行以 `n_cols = index_head_dim + index_n_heads` 定址,行装载为块对齐 `DataCopy`。行宽非 16 元素(32B)倍数时,行 GM 地址非 32B 对齐且按 32B 取整的装载越出行尾——设备以 507035 拒绝;host 侧 `XliteOpIndexerPrepare` 以 `%16` 校验 fail fast(见 `tests/kernels/test_indexer_prepare.py` 的 `test_indexer_prepare_unaligned_rows_rejected`)。C8 路径行装载为 `DataCopyPad`,支持 padded 行宽,无此约束。

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
|---|---|---|
| `indexer_prepare_bfloat16_t` | `csrc/kernels/indexer_prepare_bfloat16_t.cpp` | kw 为 bf16;kNorm/kNormBias 可为 bf16 或 fp32 |
| `indexer_prepare_float16_t` | `csrc/kernels/indexer_prepare_float16_t.cpp` | kw 为 fp16;kNorm/kNormBias 可为 fp16 或 fp32 |

dtype 分派逻辑见 `csrc/op.cpp` 的 `XliteOpIndexerPrepare`(关键字 `EachXDtype(FP16, kNorm, kNormBias)` / `EachXDtype(FP32, kNorm, kNormBias)` 分派段)。kernel 为纯向量核(`#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫,`KERNEL_TASK_TYPE_DEFAULT` 未设,由 `XliteOpIndexerPrepare` 以 `rt.aivNum` 个 block launch)。

## 实现原理

### 数据流与行级并行

核心实现是模板函数 `norm_ropex_cache_muls`(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`)。token 行按块间切分:每行独立处理(LayerNorm 是行内归约),无块间依赖:

```cpp
uint32_t n_rows_per_core = DIV_ROUND_UP(n_rows, block_num);
uint32_t rel_block_idx = (block_idx + block_num - core_offset) % block_num;
```

`core_offset` 机制(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `rel_block_idx = (block_idx + block_num - core_offset) % block_num` / `*next_core_offset = (core_offset + n_rows) % block_num`)允许同一 launch 中多个阶段串联:当前阶段的行分布相对上一个阶段的结束位置旋转,避免所有行恰好落在同一批 core 上(下游 `rope_complex_and_cache` 复用该偏移,见 `csrc/kernels/indexer_prepare.h` 的 `indexer_prepare`,关键字 `rope_complex_and_cache<Dtype>(token_num, index_n_heads` 长序列调用复用 `core_offset`)。

每行的处理流水(单行内的指令序列,双缓冲乒乓):

1. **搬入**:`kw[irow]` 的前 `calc_dim = norm_dim + scale_dim` 列 GM→UB,`ConvertInput` 转 fp32(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `DataCopy(UbView(in[curr], col_elems), GmView(inputGm)` / `ConvertInput(inFloatUb, UbView(in[curr], col_elems), calc_repeat)` 行加载段);
2. **位置/槽位预取**:`position`、`slot_mapping` 分批(每批 `ub_pos_num` 个,S 管线标量读取)搬入 UB(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `ub_pos_start` / `CopyGmToUbufAligned(ubPosUb` 位置/槽位预取段);
3. **freqs 拆分**:`KmGatherMask` 偶/奇分离(dav_c220 deprecated 1:1 形态 / dav_c310 `KmGatherMaskDintlv` count-mode squeeze)从交错表中抽偶数位(cos)与奇数位(sin)(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `KmGatherMask(cosFloatU32` / `KmGatherMaskDintlv` freqs 拆分段);
4. **muls**(长序列):`position ≥ top_k` 时对尾列 `Muls` 缩放(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `bool need_muls = scale_repeat > 0 && ipos >= top_k` / `Muls(outFloatUb[norm_dim], inFloatUb[norm_dim], scale`);
5. **LayerNorm**(fp32 计算):`Muls`(x/n)→ `reduce_sum`(均值)→ `duplicate_item` → `Sub` → `Mul` → `reduce_sum`(方差)→ `Adds`(eps)→ `Sqrt` → `Div` → weight/bias 仿射(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `// BEGIN: norm` ... `// END: norm` LayerNorm 段);
6. **RoPE**(GPT-J 交错):`KmGatherMask` 偶/奇分离(dav_c220 deprecated 1:1 形态 / dav_c310 `KmGatherMaskDintlv`)按步长抽偶/奇元素为 `inEvenUb`/`inOddUb`,`Mul`×4 + `Sub`/`Add` 得到 `out[0::2] = x_even*cos - x_odd*sin`、`out[1::2] = x_even*sin + x_odd*cos`(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `// BEGIN: rope` / `KmGatherMask(inEvenU32` / `Gather(outFloatU32, ropeScratchU32, vgatherIndicesUb` RoPE 段);
7. **搬出**:`ConvertOutput` 转回 Dtype;启用 cache 时写 `index_k_cache + (slot/block_size)*MAX(index_k_cache_stride, block_size*norm_dim) + (slot%block_size)*norm_dim`(平坦槽位按 block_size 分解:块间以 MAX 钳制 ≥ 自然步长的 dim-0 有效跨距寻址,块内连续;LN+RoPE 后的 `index_head_dim` 列)+ 长序列时尾列写回 `kw` 原地(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `ConvertOutput(UbView(out[curr], col_elems), outFloatUb` / `CopyUbufToGmAligned(GmView(outputNormGm), UbView(out[curr], col_elems)` 搬出段)。

### UB 内存布局

UB 布局针对 220 架构 bank group 手工排布(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 UB 布局段 `weightUb`/`biasUb`/`invoff`):常驻区(低地址)依次为 weight/bias 行(`weightUb`/`biasUb`,带 `UB_BANK_CONFLICT_OFFSET` 错位)、`ub_pos`、`ub_slot_mapping`、乒乓 `in0/in1`、`out0/out1`、`ub_freqs0/1`(与 RoPE 的 cos/sin 中间缓冲);其中 in/out/freqs 三个乒乓窗口持有**裸 `__ubuf__` 指针成员**(`in[2]`/`out[2]`/`ub_freqs[2]`),每个使用点经 `UbView` 就地重绑常量位置视图——LocalTensor 数组按下标访问会把位置洗成运行期 load、武装 `--cce-auto-sync`(auto-sync 修复要点);freqs 窗口的 u32 视图也在 `KmGatherMask` 调用点现场派生(`UbView((__ubuf__ uint32_t *)ub_freqs[curr], ...)`)。计算区(高地址,自 `UB_SIZE - UB_GATHERMASK_GUARD` 向下——`outFloatUb` 窗口是 GatherMask 分离的 src0,守卫带现为保守布局余量、不再有 dummy src1 派生指针,见 kernel_macro.h 的 `UB_GATHERMASK_GUARD`)依次为 `inFloatUb`/`outFloatUb`/`calcFloatUb`(fp32 计算;`in_float`/`calc_float` 保留裸指针供 norm.h 保留面)与 RoPE 的 even/odd/cos/sin(各带 u32 视图)。行大小按 `UB_BANKGROUP_ROW_SIZE` 对齐并交错 bank 起点以缓解 bank conflict(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `UB_BANKGROUP_ROW_SIZE` / `UB_BANK_CONFLICT_OFFSET` 对齐段),最后 `assert(off <= invoff)` 保证两区不重叠。

### 流水线同步

搬运(MTE2/MTE3)与计算(V/S)通过计数事件 ID 交叉同步:`in` 缓冲用 `EVENT_ID0/1` 乒乓,`ub_freqs` 用 `EVENT_ID2/3`,`out` 缓冲用 MTE3 的 `EVENT_ID0/1`。归约结果被 S 管线标量消费前有 `SetFlag<HardEvent::V_S>`/`WaitFlag` 配对(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字 `SetFlag<HardEvent::V_S>(EVENT_ID0)` / `WaitFlag<HardEvent::V_S>(EVENT_ID0)` 归约后 V→S 配对)。循环结束后清空所有挂起 flag 并 `PipeBarrier<PIPE_ALL>`(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`,关键字函数末尾 `WaitFlag<HardEvent::V_MTE2>` 清算 + `PipeBarrier<PIPE_ALL>`)。

### 长序列路径(is_long)

`indexer_prepare`(`csrc/kernels/indexer_prepare.h` 的 `indexer_prepare` 模板函数,关键字 `if (is_long) { rope_complex_and_cache<Dtype>(` 长序列段)先调 `norm_ropex_cache_muls` 处理 K(此时 `scale_dim = is_long ? index_n_heads : 0`),再调 `rope_complex_and_cache`(复用 `csrc/kernels/rope_complex_and_cache.h`,传入更新后的 `core_offset` 与 `minPosition = top_k`)对 Q 的 `index_n_heads` 个 head 各自做 RoPE——`minPosition` 门控使 position < top_k 的稠密 token 整行跳过(见上文"稠密注意力 token 的跳过")。`is_long` 的判定在模型层:当 paged 序列长度(`max_num_blocks * block_size`)超过 topK 时为真(测试 `tests/kernels/test_indexer_prepare.py` 的 `run_case`,关键字 `is_long = (max_num_blocks * BLOCK_SIZE) > topK`)。

### C8 分支

`index_k_cache` 为 INT8 时，`XliteOpIndexerPrepare` 调用 Lightning Indexer 的 C8 kernel，不包含 Sparse Attention C8。

`kw[T,160]` 为 BF16，K 的 LayerNorm 参数为 FP32。Indexer 使用 32 个头，head dim 为 128，RoPE dim 为 64，局部 `tpSize=1`。`T` 是 token 数。

- K 先做 LayerNorm（使用传入的 `norm_eps`），再对前 64 维做交错 RoPE，随后做 Hadamard 和动态量化。结果按 `slot_mapping` 写入缓存，`slot=-1` 跳过。
- `is_long` 为真时还处理 BF16 `q[T,4096]`：每个 head 做 RoPE、Hadamard 和动态量化，不做 LayerNorm。`kw`、`q` 都只读。

LayerNorm、RoPE 和 Hadamard 的输出分别舍入到 BF16。LayerNorm 用 `vsqrt` 和 `vdiv` 计算 `1/√(variance + norm_eps)`。Hadamard 复用 BF16 Matmul，矩阵元素为 `±BF16(1/√128)`。

量化以变换后的每行 128 个元素 `x` 为单位，计算 `amax=max(abs(x))`；scale 保存为 `FP16(amax × (1/127))`。取整转 INT8 的商公式按架构分叉：非 dav_c310 沿用发布版参考的 `factor=127/amax` 乘法取整（`amax==0` 时 factor 为零，量化值与 scale 均写零）；dav_c310（arch35）对 `rint(x/scale)` 用真除法（与 `npu_dynamic_quant` 逐位一致），`amax==0` 的行把除数广播为 1.0 避免 0/0（量化值仍为零）。详见 [indexer_prepare_c8.md](indexer_prepare_c8.md)。

K 写入 INT8 `index_k_cache[B,BS,1,128]` 和 FP16 `k_scale_cache[B,BS,1,1]`，每个 token 一个 scale，短序列也写入两者。`B`、`BS` 分别是 cache block 数和大小。
长序列还输出 INT8 `q8[T,4096]`、FP16 `q_scale[T,32]` 和 `scaled_weights[T,32]`。每个 Q head 一个 scale，`scaled_weights=FP16(原始头权重 × 已舍入到 FP16 的 Q scale)`，不使用传入的 `scale`。

Host 的 `RunIndexerPrepareC8` 启动一个 AIC/AIV 融合核：AIV 做 LN/RoPE，AIC 复用 BF16 Matmul 做 Hadamard，AIV 量化并写回。每个 tile 最多处理 32 条 K，或一个 token 的 32 个 Q head；独立 K 入口使用相同流程。

每个 AIV 处理半个 tile，K、Q 共用 69,568 字节 UB。AIC/AIV 通过跨核事件交接 GM 双缓冲。Runtime 复用一份 32 KiB Hadamard 矩阵；`[4,cores,32,128]` BF16 临时空间由内存池分配、归还，并计入 DummyRun，24 个 AIC 时为 768 KiB，不随 token 数继续增长。

Python 接口见 `xlite/_C.pyi`；测试见 `tests/kernels/test_indexer_k_cache_c8.py` 和 `tests/kernels/test_indexer_c8.py`。

### 片上缓冲分配与占用汇总(AIV UB)

本算子为纯向量核(`#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫,host 以 `rt.aivNum` 个 block launch,见 `csrc/op.cpp` 的 `XliteOpIndexerPrepare`),无 L1/L0 分配,片上缓冲全部位于 UB,每 AIV block 一份。两个核内函数在各自入口手工排布 UB 局部布局、顺序执行、互不重叠,峰值取两者较大:K 阶段 `norm_ropex_cache_muls`(`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls`)低地址区自 0 顺序累进、fp32 计算区自 `UB_SIZE - UB_GATHERMASK_GUARD = 192512` 向下排布(守卫带替代原 512B bank-group 顶部保留;现为保守布局余量——GatherMask 分叉后无 dummy src1 派生指针,见 kernel_macro.h),`assert(off <= invoff)` 保证两区不重叠;Q 阶段 `rope_complex_and_cache`(`csrc/kernels/rope_complex_and_cache.h` 的 `rope_complex_and_cache`,is_long 时执行)单区自 0 排布,`assert(off <= UB_SIZE - UB_GATHERMASK_GUARD)` 收尾。K 阶段槽位按 `UB_BANKGROUP_ROW_SIZE=512` 对齐并带 `UB_BANK_CONFLICT_OFFSET=256` 错位垫片(垫片计入槽位字节数),Q 阶段槽位按 `VECTOR_MAX_BYTESIZE=256` 对齐。硬件容量:AIV UB 预算取 `UB_SIZE`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,C220 为 192KB/4KB×48 bank,C310/3510 为 248KB——256KB bank 总量保留 8KB 后的可用额度;本表按约束侧 C220 的 192KB 计)。dtype 记法:`Dtype` 为 kw/q 元素类型(bf16/fp16 实例化,同为 2B,占用一致,下表单占用列),weight/bias/中间计算恒为 fp32。典型配置取测试模型 `indexer_128_64`(`tests/kernels/test_indexer_prepare.py`):index_head_dim(norm_dim)=128、index_n_heads=64、rope_head_dim(rope_dim)=64、block_size=128、topK=2048、is_long=1(scale_dim=index_n_heads=64,n_cols=calc_dim=192)、norm_in_fp32=1(kNorm/kNormBias 为 fp32)、启用 cache(needs_cache=1);运行期槽位按 n_rows=8192、48 个 AIV(n_rows_per_core=171、ub_pos_num=171)代入。C8 分支走独立融合核,其缓冲布局见 [indexer_prepare_c8.md](indexer_prepare_c8.md)。

**K 阶段(norm_ropex_cache_muls)UB**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小(槽位) | 占用(B) |
|---|---|---|---|---|---|
| `weightUb` | 128 float(norm_dim) | float | 1(常驻,LN 仿射) | `ROUND_UP(norm_dim*4+256, 512)` | 1024 |
| `biasUb` | 128 float(norm_dim) | float | 1(常驻,LN 仿射) | 同上 | 1024 |
| `ub_pos` | ub_pos_num 个 uint64 | uint64 | 1(分批预取,S↔MTE2 事件0) | `ROUND_UP(ub_pos_num*8, 512)` | 1536 |
| `ub_slot_mapping` | ub_pos_num 个 uint32 | uint32 | 1(分批预取) | `ROUND_UP(ub_pos_num*4, 512)` | 1024 |
| `in`(in0/in1,裸指针) | 192 个 Dtype(n_cols=calc_dim) | Dtype | 2(事件0/1) | `ROUND_UP(n_cols*sizeof(Dtype)+256, 512)` | 2048 |
| `out`(out0/out1,裸指针) | 192 个 Dtype(n_cols=calc_dim) | Dtype | 2(事件0/1,MTE3) | 同上 | 2048 |
| `ub_freqs`(ub_freqs0/1,裸指针) | 64 float(rope_dim) | float | 2(事件2/3) | `ROUND_UP(rope_dim*4+256, 512)` | 1024 |
| `calc_even_cos` | 64 float(rope_dim) | float | 1(RoPE 中间) | 同上 | 512 |
| `calc_even_sin` | 64 float(rope_dim) | float | 1(RoPE 中间) | 同上 | 512 |
| `calc_odd_cos` | 64 float(rope_dim) | float | 1(RoPE 中间) | 同上 | 512 |
| `calc_odd_sin` | 64 float(rope_dim) | float | 1(RoPE 中间) | 同上 | 512 |
| `rope_scratch` | 64 float(rope_dim) | float | 1(RoPE 交错中转) | 同上 | 512 |
| `vgather_indices` | 64 uint32(rope_dim) | uint32 | 1(常驻,Init 期填充) | 同上 | 512 |
| `inFloatUb`(in_float 裸指针保留) | 192 float(calc_dim) | float | 1 | `ROUND_UP(calc_dim*4+256, 512)` | 1024 |
| `outFloatUb` | 192 float(calc_dim) | float | 1 | 同上 | 1024 |
| `calcFloatUb`(calc_float 裸指针保留) | 128 float(norm_dim) | float | 1 | `ROUND_UP(norm_dim*4+256, 512)` | 1024 |
| `inEvenUb` | 64 float(rope_dim) | float | 1 | `ROUND_UP(rope_dim*4+256, 512)` | 512 |
| `inOddUb` | 64 float(rope_dim) | float | 1 | 同上 | 512 |
| `cosFloatUb` | 64 float(rope_dim) | float | 1 | 同上 | 512 |
| `sinFloatUb` | 64 float(rope_dim) | float | 1 | 同上 | 512 |
| **合计** | | | | | **17920** |

**Q 阶段(is_long,rope_complex_and_cache)UB**(nLocalHeads=index_n_heads=64,ropeDim=rope_head_dim=64;cache/rotate 相关槽位 `vRemain`/`slotMappingUB`/`rotateFP32` 在本调用形态下 need_v_cache=false、doRotate=false,不分配)

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `inputs`(input0/input1) | (index_n_heads=64, ropeDim=64) | Dtype | 2(事件0/1) | `ROUND_UP(ropeDim*nLocalHeads*sizeof(Dtype), 256)` | 16384 |
| `freqs`(freqs0/1) | 64 float(ropeDim) | float | 2(事件2/3) | `ROUND_UP(ropeDim*4, 256)` | 512 |
| `outs`(out0/out1) | (64, 64) | Dtype | 2(事件0/1,MTE3) | 同 `inputs` | 16384 |
| `inOutFP32` | (64, 64) fp32 | float | 1 | `ROUND_UP(ropeDim*4*nLocalHeads, 256)` | 16384 |
| `x_even` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `x_odd` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `cos` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `sin` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `x_even_cos` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `x_odd_sin` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `x_even_sin` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `x_odd_cos` | (64, 64) fp32 | float | 1(RoPE 中间) | 同上 | 16384 |
| `positionUB` | 256 个 uint64(maxCnt 固定) | uint64 | 1(分批预取,S↔MTE2 事件0) | `ROUND_UP(maxCnt*8, 256)` | 2048 |
| 交错暂存 `interleavedFP32` | (64, 64) fp32(别名 `x_odd_cos`,rope 数学死区) | float | - | 别名复用,不占新槽 | 0 |
| `vgatherIndicesUB` | flatGather 时 64×64、否则 64 个 uint32 | uint32 | 1(flatGather:第 0 行模板 + 每 head 一条 `vadds`;否则 Init 期填相对偏移表) | `ROUND_UP(ropeDim*nLocalHeads*4, 256)`(flatGather)/`ROUND_UP(ropeDim*4, 256)`(逐头) | 256 |
| **合计** | | | | | **183040** |

**占用汇总**(两阶段顺序执行、互不共存,取峰值 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | K 阶段占用 | Q 阶段占用(is_long) | 峰值占比 |
|---|---|---|---|---|
| UB(每 AIV block) | 192 KB | 17920 B | 183040 B | 93.1% |

要点:

- **Q 阶段(is_long)是 UB 峰值**:`inOutFP32` 与 8 个 RoPE fp32 中间缓冲(`x_even`/`x_odd`/`cos`/`sin`/`x_even_cos`/`x_odd_sin`/`x_even_sin`/`x_odd_cos`)共 9 份 `totalRopeFPBytes = ropeDim*4*index_n_heads = 16KB`(147456 B,占 80%),加上 `inputs`/`outs` 四个 8192B 乒乓槽,合计 183040 B、占 93.1%——占用随 index_n_heads 线性放大,是 head 数上的隐性 UB 约束;交错输出的暂存别名 `x_odd_cos` 不额外占 UB,`vgatherIndicesUB` 在 64 头上界配置下扁平表(64×64×4=16KB)超出剩余 UB(13824 B)而回退为 ropeDim 项相对偏移表(256 B),head 数较少、扁平表装得下时才走多 repeat `vgather` 单趟交错;
- K 阶段仅 17920 B(9.1%):单行 192 列 Dtype 的行级流水,大头是 4 个 1024B 的 `in`/`out` 乒乓槽位与 3 个 1024B 的 fp32 行缓冲;短序列(is_long=0,scale_dim=0、calc_dim=128)时 `in`/`out` 槽收窄到 512B,K 阶段合计 15872 B,且无 Q 阶段,峰值即 K 阶段;
- `ub_pos`/`ub_slot_mapping` 是 K 阶段仅有的随运行期变化的槽位:`ub_pos_num = MIN(n_rows_per_core, GM_UB_BURST_SIZE/8 = 2048)`,两槽上界 16384B/8192B;典型 8192 token、48 AIV 下仅 1536B/1024B;
- 两阶段均为函数入口局部布局、函数返回即释放;`UB_BANK_CONFLICT_OFFSET=256` 垫片把 norm/calc 行槽顶到 1024B 槽位(bank group 错半行缓解 bank conflict),RoPE 中间槽按 512B 排布。

## AscendC 迁移说明(路线 A:保结构换 API)

`csrc/kernels/indexer_prepare.h` 的 `norm_ropex_cache_muls` 已由 CCE 内联 API 迁移到 AscendC 官方 API:保留原函数骨架、UB 字节偏移布局(占用表不变)、`SetFlag`/`WaitFlag` 手工流水编排、`INDEXER_PREPARE_FUNC_DEFINE` 入口宏(`#else` 空桩与 launch stub `aclrtlaunch_indexer_prepare_<dtype>` 签名不变),只逐条替换 CCE 调用;迁移时守卫为 `__DAV_C220_VEC__`,现扩展为 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构形式。本算子特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| `vreducev2`(freqs cos/sin 拆分与 RoPE even/odd 拆分,共 4 处) | 双架构分叉:dav_c220 走 kernel_macro.h **`KmGatherMask`**(GatherMask deprecated 1:1 形态:impl 直发裸 vreducev2、零掩码副作用,窗口取调用方 ambient——freqs 段 `SetMask(rope_dim)` 窗口保留、尾部全掩码恢复行兼做窗口复位;src1 由 wrapper 同址绑定,勿用 4 参形态的 +4KB 派生哑指针(507035 越界实证));dav_c310 无 1:1 `GatherMaskImpl`,走 **`KmGatherMaskDintlv`**——原 `vlds DIST_DINTLV_B32` 路径在 dav-c310-vec 后端无降级,现按非弃用 GatherMask pattern 形态的 count-mode squeeze 软件挤压实现(几何为分叉前的调用点几何:src0BlockStride=1、repeat=repeatRegs、src0RepeatStride=8、count=64),留 (0,count) 残留并借用 UB 顶 32B tempBuf(`UB_GATHERMASK_GUARD` 警戒带即为其预留的活余量),helper 尾部恢复全掩码 + norm 模式(该恢复是 load-bearing) |
| `set_mask_count` + `set_vector_mask(0x0, rope_dim)` + `vgather(dst, idx, base, 0, 1)` | `Gather(outFloatU32, ropeScratchU32, vgatherIndicesUb, 0, rope_dim, 1, 0)`(Level-0 元素计数 mask 形态):count 掩码窗口折叠进 mask 形参;src 绑 rope_scratch 原址的 u32 视图、`srcBaseOffset=0` 等价原裸地址实参,`dstRepStride=0`/`repeat=1` 原值保留 |
| `SetMask(rope_dim / 2)` 包裹的 repeat-1 `vmul`×4 + `vsub`/`vadd` | `SetMask(rope_dim / 2)` 钉住 [0, rope_dim/2) lane 窗口,`Mul`/`Sub`/`Add` 以 Level-0 `isSetMask=false` 读窗口(`rope_mask` 位掩码为其文档值;mla_prepare_c8 同款);`half_rope_blocks`/`rope_blocks` 行距/半行距步长实参生效(BinaryRepeatParams) |
| `SetMask(1)` + repeat-1 `vadds`/`vsqrt` + 末尾掩码恢复 | `SetMask(1)` 钉一次 lane-0 窗口,`Adds`/`Sqrt` 以 Level-0 `isSetMask=false` 读窗口(单 lane 标量链),`ResetMask` 恢复全位掩码 |
| norm/muls 段全掩码 repeat 型 `vmuls`/`vsub`/`vmul`/`vdiv`/`vadd` | Level-0 `Muls`/`Sub`/`Mul`/`Div`/`Add`(`isSetMask=false`,读入口钉住的全位掩码),repeat 包络保持原值(包络原则——块取整写回与后续读取依赖尾部 lane 刷新);原 `calc_count`/`norm_count`/`scale_count` 计数变量随 Level-2 count 形态移除而删除 |
| `copy_gm_to_ubuf`/`copy_ubuf_to_gm`(kw 行/权重/freqs/无 cache 写回,单 burst 无 gap) | 元素计数 `DataCopy`(count = lenBurst×32B/sizeof,字节等价) |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(position/slot_mapping 预取、cache 写回) | 张量签名直调(C0 后入参为 `LocalTensor`/`GlobalTensor` + 字节大小),内部分派不变:字节串 32B 整倍数走块计数 `DataCopy`,否则 `DataCopyPad` |
| UB/GM 标量读写(`ub_pos[i]`/`ub_slot_mapping[i]`/`vgather_indices[i]=v`) | UB 读改为 `GetPhyAddr` 裸 `__ubuf__` 解引用(Raw UB deref:`GetValue` 的 `__inout_pipe__(S)` 附加每次读取的隐式管线处理,MTE2_S 配对已定序);`vgatherIndicesUb.SetValue` 写保留 |
| `block_idx`/`block_num` | 现仍为裸内建 `block_idx`/`block_num`(先前的 AscendC 轮曾换 `GetBlockIdx()`/`GetBlockNum()`,后随跨核 raw block geometry 恢复统一回裸内建;语义不变,行分布推导逐值一致) |
| `set_flag`/`wait_flag`/`pipe_barrier`/`set_atomic_none` | `SetFlag`/`WaitFlag<HardEvent::…>`(含 S↔MTE2、V↔S 全部 6 个方向)/`PipeBarrier`/`SetAtomicNone` |
| 掩码寄存器状态管理 | 入口/出口/循环内的 `set_mask_norm`+`set_vector_mask(-1,-1)` 保留为裸调用并成为 Level-0 `isSetMask=false` 调用的**入口钉住全位掩码**;`SetMask` 作为窗口 pin(c220 GatherMask 前钉 `SetMask(rope_dim)`、RoPE 乘加前钉 `SetMask(rope_dim/2)`、标量链钉 `SetMask(1)`),pin 后由 `ResetMask`/`set_vector_mask(-1,-1)` 复位;共享 helper `ConvertInput`/`ConvertOutput`/norm.h 的 `reduce_sum`/`duplicate_item` 仍按当前 mask 状态取掩码;c220 deprecated 1:1 形态不触掩码寄存器;dav_c310 的 count-mode squeeze 会留 (0, count) 残留,但 helper 尾部的全掩码 + norm 恢复行会即刻清掉它——两条分叉都以全掩码状态退出 |
| 共享 helper `ConvertInput`/`ConvertOutput`/`reduce_sum`/`duplicate_item` | `ConvertInput`/`ConvertOutput` 走 kernel_macro.h 张量签名(Level-0 Cast,不自管掩码,由上文保留的恢复行供给全掩码);norm.h `reduce_sum`/`duplicate_item` 裸指针续用(共享 raw 签名,`in_float`/`calc_float` 因此保留裸指针) |
| UB 窗口与 AscendC 视图 | in/out/freqs 三个乒乓窗口与 GM 地址簿改持**裸指针成员**(in/out/freqs 为 `__ubuf__` 裸指针、kw/weight/bias/freqs/position/slot_mapping/kcache 为 `__gm__` 裸指针),每个使用点经 `UbView`/`GmView` 就地重绑常量位置视图(auto-sync 修复:LocalTensor 成员/数组会把位置洗成运行期 load);`in_float`/`calc_float` 也保留裸指针(norm.h `reduce_sum`/`duplicate_item` 保留面);`outFloatUb`/`rope_scratch` 另绑 u32 视图(`outFloatU32` 兼作 `Gather` 目的与 GatherMask 分离的 src0),even/odd/cos/sin 的 u32 视图(`inEvenU32`/`inOddU32`/`cosFloatU32`/`sinFloatU32`)在布局期一次构造、供 `KmGatherMask`/`KmGatherMaskDintlv` 循环外引用;freqs 的 u32 视图(`freqsU32Ub`)已删除,改为在 GatherMask 调用点从 `ub_freqs[curr]` 现场派生 |
| 长序列分支 `rope_complex_and_cache` 调用 | 原样保留(callee 已迁移,GM_ADDR 实参与 core_offset 传递不变) |

计数语义:向量化调用现为 Level-0 `isSetMask=false`(全宽段读入口钉住的全位掩码,repeat 包络保持原值——包络≥精确 dim,尾部 lane 的 UB 残留行为与迁移前一致,GM 写回恒为字节精确);RoPE 乘加段读 `SetMask(rope_dim/2)` 钉住的窗口,`Gather` 取精确 count(`rope_dim`,对应原掩码窗口)。迁移前后 GM 字节逐位一致。

验证:`tests/kernels/test_indexer_prepare.py` 全量 104 场景(4 模型 × 13 work × 2 topK,bf16/fp16 × 32/64 头 × 短/长序列 × topK 门控)迁移前基线与迁移后均 PASS(NPU 实测;日志 `agent_log_scripts/ascendc_migration/indexer_prepare/test_baseline.log` / `test_after.log`,场景行与判定逐行一致,另有一次复跑防 flakiness)。

### 预存在特性(迁移前后行为一致,未顺手修,备案)

- `needs_position` 变量声明后未使用(原代码即如此),随骨架保留;
- `rope_dim > 64` 时原 `vgather` 的 count 掩码会跨 repeat 迭代且 `dstRepStride=0`(两 repeat 写同一目的窗),`Gather` Level-0 在 `mask≥128` 时取全位掩码、`repeat=1` 只处理 64 个元素——两种形态在 rope_dim>64 下语义都不完整(实际配置 rope_dim=64,注释要求维度为 64 倍数,测试仅覆盖 64),差异仅存在于不可达配置;
- norm_in_fp32 分支在 weight/bias 为空时仍 `WaitFlag` 未置位的 EVENT_ID0/1(原 `wait_flag` 行为一致,事件状态跨核残留语义未变);
- 非对齐 `n_cols`(非 16 元素倍数)时 kw 行 GM 地址非 32B 对齐,`DataCopy` 与原 `copy_gm_to_ubuf` 同样依赖硬件容错(507035 预存在缺陷面,行为一致)。
