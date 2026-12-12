# quant_cache_c8

## 功能概述

C8 缓存写入算子(compressor 路径):把连续 BF16 行——即 compressor 归一化 + rope 之后的 `weightedSum`——按行量化后散写到分页 INT8 key cache,并同步写每 slot 一个 fp16 scale。slot 寻址为 block 分层(`slot = block * blockSize + offset`,行落在 `block * kCacheStride + offset * dim`,scale 落在 `block * kScaleCacheStride + offset`)——DSV4 的 vllm 池把 K 与 scale 按页打包进同一分配(stride[0] = blockSize * (dim + 2)),dense 自建池则退化回 flat 寻址;量化语义与 [indexer_prepare_c8](indexer_prepare_c8.md) 的 K 路径逐字节一致,两个算子写出的 C8 缓存对 [indexer_topk](indexer_topk.md) 的 C8 reader 可互换:

```text
scale_row  = abs_max(x_row) / 127        (fp16, 写 kScaleCache[block*kScaleCacheStride + offset])
factor     = abs_max == 0 ? 0 : 127 / abs_max
out        = round_nearest(x_row * factor)   (int8, 写 kCache[block*kCacheStride + offset*dim : +dim])
```

round_nearest 由 `Cast(CAST_RINT) → Cast(CAST_NONE) → ConvertOutput → Cast(CAST_NONE)` 的 int32 round-trip 链保证(先取整到最近整数再打包,见 `csrc/kernels/quant_cache_c8.h` 的 `quant_cache_c8`,关键字 `RoundMode::CAST_RINT`);零行量化为全零 int8 + 零 scale。slot 为负或 ≥ capacity 的行整行跳过,两个 cache 均不写。

它是 DSV4 Path B 第二阶段("compressor int8 写变体")的落点:compressor 以 `compress_kv=None` 运行时原地 rope `weightedSum`([compressor](compressor.md) 的 C8 模式),本算子随后把行量化入池,替代 bf16 substitute 池,对齐 vllm-ascend 原生 int8 indexer cache 格式(第四阶段起直接写 vllm 原生池,kv tuple 第 1/5 槽)。

## 输入输出参数

Python 入口 `quant_cache_c8(rt, x, slot_mapping, k_cache, k_scale_cache, block_size)`(`csrc/_C.cpp` 的 `QuantCacheC8`,关键字 `m.def("quant_cache_c8"`)。kernel 签名见 `csrc/kernels/quant_cache_c8.h` 的 `quant_cache_c8`:

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| x | 输入 | `[rows, dim]` | bfloat16 | 待量化行(compressor 的 weightedSum);dim 为 64 的倍数且 ≤ `QUANT_CACHE_C8_MAX_DIM`(4096) |
| slot_mapping | 输入 | `[rows]` | int32 | flat cache slot = block * blockSize + offset;负值或 ≥ capacity 跳过两 cache 写入 |
| k_cache | 输出 | `[num_blocks, blockSize, (1,) dim]` 或 flat `[capacity, dim]` / `[capacity*dim]` | int8 | 分页 key cache(paged 池允许 pitch,stride[0] 为 KCacheStride;flat 池连续即可) |
| k_scale_cache | 输出 | `[num_blocks, blockSize, (1,) 1]` 或 flat `[capacity]` | float16 | 每 slot 一个 scale = absmax/127(paged 池允许 pitch;flat 池连续即可) |
| rows | 标量 | - | uint32_t | host 传 `x.shape[0]` |
| dim | 标量 | - | uint32_t | host 传 `x.shape[1]` |
| capacity | 标量 | - | uint32_t | host 传 `k_scale_cache.numel` |
| blockSize | 标量 | - | uint32_t | 每 block 的 slot 数;必须整除 capacity |
| kCacheStride | 标量 | - | uint32_t | int8 元素计的每 block 跨距;dense 池 = blockSize * dim |
| kScaleCacheStride | 标量 | - | uint32_t | fp16 元素计的每 block 跨距;dense 池 = blockSize |

host 侧检查(`csrc/op.cpp` 的 `XliteOpQuantCacheC8`):x 必须 BF16 二维、dim 为非零 64 倍数且 ≤ `QUANT_CACHE_C8_MAX_DIM`、slot_mapping 与行数一致、`k_cache.numel == capacity * dim`、`blockSize != 0` 且整除 capacity;跨距按 shape 维度分派——rank > 2 的 paged 池取 `stride[0]` 并校验 `k_cache.stride[1] == dim`、`k_scale_cache.stride[1] == 1`(block 内行连续),2-D/1-D flat 池校验连续后按 blockSize 推导(`blockSize * dim` / `blockSize`,整池合成单块)。`rows == 0` 直接返回。launch 用 `PickMinBlockNum(rt.aivNum, rows)`。

测试参考:[tests/kernels/test_quant_cache_c8.py](../../../tests/kernels/test_quant_cache_c8.py)(dim 64/128/192 × 行数 0/1/17/129/257,零行/常量行/outlier、越界 slot 跳过、非对齐 cache view 双端 guard,以及 `packed-vllm-pool`:as_strided 把 K/scale 按页交错打包进一个分配的 DSV4 布局);[tests/kernels/test_compressor.py](../../../tests/kernels/test_compressor.py) 的 `c8_quant` 项验证 compressor C8 模式 + 本算子的端到端等价性(原地 rope 行与 paged 行 bit-exact,量化 cache 对齐参考)。

## 支持的数据类型

- 输入 `bfloat16_t` → 输出 `int8_t` + `half` scale([quant_cache_c8_bfloat16_t.cpp](../../../csrc/kernels/quant_cache_c8_bfloat16_t.cpp))

host 仅接受 `x.dtype == BF16`,kernel 入口符号为 `quant_cache_c8_bfloat16_t`(host 经 `aclrtlaunch_quant_cache_c8_bfloat16_t` 启动)。

## 实现原理

实现位于 [csrc/kernels/quant_cache_c8.h](../../../csrc/kernels/quant_cache_c8.h),函数 `quant_cache_c8<dtype>`(模板;BF16 实例化由 `QUANT_CACHE_C8_FUNC_DEFINE` 宏展开为入口符号 `quant_cache_c8_bfloat16_t`)。

### 分块策略

- **行间多 Block 轮转 + ping-pong 流水**:`for (row = block_idx; row < rows; row += block_num)`,槽号 `curr` 每行翻转(`curr = 1 - curr`),GM→UB 载入位于循环顶部且仅此一处(见下文"流水线同步"):当前行的 MTE3 写出与下一行的 MTE2 载入重叠。dim 小(V4 为 128),每行 V 工作仅数条向量指令,故不做 quant_dyn 式的行组批化(如后续 profiling 需要,可按其 fast path 的 rows-group 模式扩展)。
- **slot 读取**:slot 随行数据同乘循环顶部的 MTE2 载入,S 管线经 `MTE2→S` 同 ID set/wait 对从 UB 标量读——避免每行一次的 GM 标量读(发射器独占停顿,任何其它管线都盖不住);标量读完 slot 才发 `MTE2→V` 对放行 convert,覆写指令更晚发射,复用安全。越界(负或 ≥ capacity)行走纯 flag 中继:不计算、不写出,但仍归还两个缓冲槽,使每个槽无论行有效性都恰好一 set/wait 对;行数据无条件载入,slot 无效时丢弃。
- **对齐**:UB 各段按 `ROUND_UP(bytes, VECTOR_MAX_BYTESIZE)`(256B)排布,偏移与迁移前的 `__ubuf__` 裸指针算术逐字节一致;乒乓槽(xRow/slotBuf/quant/scaleF16)为 `__ubuf__` 裸指针数组,使用点经 `UbView`(kernel_macro.h)重绑——运行期下标的 LocalTensor 数组会把 tensor position 洗成运行期值(e0609dfd auto-sync 修复);V 内部单份缓冲(xRowF32/absValues/rounded/halfValues/scaleF32)仍以 `LocalTensor(TPosition::VECCALC, 偏移, 段容量)` 三参构造绑定(常量 position)。int8 行写出用字节粒度 `DataCopyPad`(int8 绑定编译期直落 `align_b8` 原语,容忍非 32B 对齐的 cache view,与 indexer_prepare_c8 的 store 搬同样字节),2B scale 走 half 绑定的 b16 原语(源 scaleF16 256B 对齐)。

### UB 内存布局(`csrc/kernels/quant_cache_c8.h` 的 `quant_cache_c8`)

跨管线缓冲双缓冲(MTE2 写的 xRow/slotBuf、MTE3 读的 quant/scaleF16 各两份),V 内部缓冲单份(V 管线自身串行化行),总容量以 `QUANT_CACHE_C8_MAX_DIM` 为上限(20B/元素 + 5 个 256B 暂存,运行时 `assert(off <= UB_SIZE)` 守护):

| 缓冲 | dtype | 用途 |
|---|---|---|
| xRow[2] | bfloat16 | 行输入(ping-pong) |
| slotBuf[2] | int32(64) | slot 载入(ping-pong,lane 0 有效) |
| xRowF32 | float | BF16→FP32(`ConvertInput` 共享 helper);复用为 round-trip 的 fp32 中转 |
| absValues | float | `Abs` 中转,`ReduceMax`(kernel_macro.h 树归约 helper,调用点以 `absValues.GetPhyAddr()` 走裸指针重载)结果落点(absmax 在 absValues[0]) |
| rounded | int32 | `Cast(CAST_RINT)` 最近整数中转 |
| halfValues | half | FP32→FP16(`ConvertOutput` 共享 helper)中转 |
| quant[2] | int8 | `Cast(CAST_NONE)` f16→s8 结果(ping-pong) |
| scaleF32 | float(64) | `Muls(absValues, 1/127)` 的 scale 暂存(仅 lane 0 有意义) |
| scaleF16[2] | half(64) | fp16 scale,256B 对齐供 2B MTE3 写出(ping-pong) |

### 流水线同步

[muls](muls.md) 式 ping-pong:**per-slot 事件 ID**(`EVENT_ID0 + curr`)保证归还等待与对应缓冲槽的归还配对——相邻两行用不同槽,两行后才复用,单 ID 会让下一行的等待错配两行前的归还。循环前预置四个归还 flag(`V→MTE2` × 2、`MTE3→V` × 2),`curr` 每行翻转,末尾 drain 四路 + `PipeBarrier<PIPE_ALL>()`——空 launch 时循环不执行,四个预置 flag 恰好被 drain 配平,无需特判:

- **载入链**(循环顶部,GM→UB 仅此一处):等 `V→MTE2[curr]`(该槽上一位使用者两行前归还;首两行由预置 flag 满足)后把行数据 + slot 经 `CopyGmToUbufAligned`(共享 helper 直调,乒乓槽实参经 `UbView` 重绑)载入槽 curr;`MTE2→S` 同 ID set/wait 对让标量(`slotBuf[curr][0]` 裸指针下标读)读 slot 判有效性,`MTE2→V` 同 ID set/wait 对放行升精度 `ConvertInput`,`V→MTE2[curr]` 归还 xRow[curr](供两行后的载入复用);
- **scale/factor 链**:`ReduceMax` 后 `V→S`,S 管线以 `GetPhyAddr` 裸解引用读 `absValues` 段首(次序由前置 `V_S` 事件对保证)得 absmax,标量算 `factor = 127/absmax`(零行为 0)作为后续 `Muls` 的立即数——参照 indexer_prepare_c8 的 `rowFactor` 模式,标量只进指令操作数,不经 UB 回流 V;scale 本体在 V 管线算(`Muls` + `ConvertOutput` f32→f16);
- **写出链**:写 scaleF16[curr]/quant[curr] 前等 `MTE3→V[curr]`(两行前的写出已归还);量化链完成后 `V→MTE3` 同 ID set/wait 对,两笔写出(int8 行 + 2B scale)后 `MTE3→V[curr]` 归还——当前行的 MTE3 写出与下一行的 MTE2 载入重叠;
- **无效行中继**:slot 越界的行不计算不写出;load-done 已被循环顶部的 `MTE2→V` 对消费,中继只需归还 `V→MTE2[curr]`、消费并重置 `MTE3→V[curr]`,保持每槽每行恰好一 set/wait 对(漏归还会让两行后的等待错配更早的 flag,产生覆写竞态)。

### 关键计算步骤(`csrc/kernels/quant_cache_c8.h` 的 `quant_cache_c8`)

1. 行 BF16 经 `CopyGmToUbufAligned`(kernel_macro.h 共享 helper 直调,内置 32B 对齐/字节粒度分派)搬入,`ConvertInput`(fullRepeat = `dim/64`,共享 helper 直调)转 FP32;
2. `Abs` + `ReduceMax(absValues, absValues, dim)` 归约整行 absmax 到 absValues[0](`ReduceMax` 为 kernel_macro.h 树归约 helper,调用点以 `absValues.GetPhyAddr()` 走裸指针重载;关键字 `Abs(absValues`);
3. S 管线读 absmax 算 factor(零行 → 0);V 管线 `Muls(scaleF32, absValues, 1/127)` + `ConvertOutput`(f32→f16,fullRepeat=1)产出 fp16 scale(关键字 `float factor`);
4. `Muls(xRowF32, xRowF32, factor)` 原地缩放,`Cast(CAST_RINT) → Cast(CAST_NONE) → ConvertOutput → Cast(CAST_NONE)` 四连转 INT8(关键字 `RoundMode::CAST_RINT`,与 indexer_prepare_c8 的 K 量化链语义逐条一致);
5. int8 行写经字节粒度 `DataCopyPad`(b8 原语,容忍 paged cache 的非对齐视图)到 `kCache + block*kCacheStride + offset*dim`,2B scale 经 `CopyUbufToGmAligned`(half 绑定 b16 原语)写 `kScaleCache + block*kScaleCacheStride + offset`(关键字 `DataCopyPad`)。

### 边界处理

- slot < 0 或 ≥ capacity:整行跳过,两 cache 不写(`csrc/kernels/quant_cache_c8.h` 的 `quant_cache_c8`,关键字 `slot < 0`);
- 零行:factor=0 → int8 全零,scale = 0/127 = 0(与 indexer_prepare_c8 的 nonzero 守卫等价);
- dim 必须 64 的倍数(op 检查;升精度 `ConvertInput` 的 fullRepeat 取 repeat 包络,dim 为 64 倍数时包络恰为 dim,无 tail)且 ≤ `QUANT_CACHE_C8_MAX_DIM`(`csrc/kernels/kernel_param.h`,UB 布局上限,op 检查);
- host 侧 `x.shape[0] == 0` 直接返回(`csrc/op.cpp` 的 `XliteOpQuantCacheC8`)。

### 片上缓冲分配与占用汇总(AIV UB)

本算子为纯向量(AIV)算子,只使用 UB 一级片上缓冲,无 L1/L0A/L0B/L0C 占用。`csrc/kernels/quant_cache_c8.h` 的 `quant_cache_c8` 在函数入口手工排布:偏移 0 起按 `xRow[0] → xRow[1] → slotBuf[0] → slotBuf[1] → xRowF32 → absValues → rounded → halfValues → quant[0] → quant[1] → scaleF32 → scaleF16[0] → scaleF16[1]` 顺序累进,各段按 `ROUND_UP(段字节, VECTOR_MAX_BYTESIZE=256B)` 对齐;跨管线缓冲双缓冲(MTE2 写的 xRow/slotBuf、MTE3 读的 quant/scaleF16 各两份),V 内部缓冲单份。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `kernel_param.h` 的 `UB_SIZE=192KB`(4KB×48 bank),每个 AIV subblock 各持一份独立 UB。dtype 记法:模板实参 `dtype` 唯一实例化为 `bfloat16_t`(2B),中转 float 4B、int32 4B、half 2B、int8 1B,单条 dtype 路径无需分列。

容量核算取上界配置 dim=4096(`QUANT_CACHE_C8_MAX_DIM`,host 允许的最大行宽;V4 实配 dim=128——compressor 输出行宽——时合计仅 4096 B,见下表合计行注)。占用 = 各段 ROUND_UP 后槽位字节数之和。

**AIV UB(预算 `UB_SIZE=192KB`)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B,dim=4096) |
|---|---|---|---|---|---|
| `xRow` | `(dim,)` | bfloat16 | 2(事件0/1,curr) | `ROUND_UP(dim*sizeof(dtype), 256B)` | 16384 |
| `slotBuf` | `(64,)` | int32 | 2(事件0/1,curr) | `VECTOR_MAX_BYTESIZE` | 512 |
| `xRowF32` | `(dim,)` | float | 1 | `ROUND_UP(dim*sizeof(float), 256B)` | 16384 |
| `absValues` | `(dim,)` | float | 1 | `ROUND_UP(dim*sizeof(float), 256B)` | 16384 |
| `rounded` | `(dim,)` | int32 | 1 | `ROUND_UP(dim*sizeof(int32_t), 256B)` | 16384 |
| `halfValues` | `(dim,)` | half | 1 | `ROUND_UP(dim*sizeof(half), 256B)` | 8192 |
| `quant` | `(dim,)` | int8 | 2(事件0/1,curr) | `ROUND_UP(dim*sizeof(int8_t), 256B)` | 8192 |
| `scaleF32` | `(64,)` | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 |
| `scaleF16` | `(64,)` | half | 2(事件0/1,curr) | `VECTOR_MAX_BYTESIZE` | 512 |
| **合计** | | | | `20*dim + 5*256B`(dim ≥ 256 时精确) | **83200** |

合计式 `20*dim + 5*256B` 在 dim ≥ 256 时各 ROUND_UP 无垫片、逐段精确;V4 实配 dim=128 时 `quant` 两槽各由 128B 垫至 256B,合计 4096 B(占 UB 2.1%)。

**占用汇总**:

| 存储级 | 硬件容量 | dim=4096(上界)占用 | 占比 | dim=128(V4 实配)占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 83200 B | 42.3% | 4096 B | 2.1% |

要点:

- **UB 是唯一使用的片上级,上界配置也仅占 42.3%**,布局远未触顶:绑定约束不是 UB 容量,而是 `csrc/kernels/kernel_param.h` 的 `QUANT_CACHE_C8_MAX_DIM=4096` 上界(host 侧 `XliteOpQuantCacheC8` 检查 dim 为非零 64 倍数且 ≤ 4096,kernel 内 `assert(off <= UB_SIZE)` 兜底);
- 该常量的注释按「17B/elem UB footprint + scale staging」口径记录量级来源——17B/元素是 xRow/quant 各计一份的单槽口径(2+4+4+4+2+1 B/元素),当前乒乓化布局实际 20B/元素 + 5 个 256B 暂存(与上文「UB 内存布局」的 20B/元素一致);两种口径下 dim=4096 均远低于 192KB,故上界留有充分余量;
- 占用大头是四个 `dim` 宽的 fp32/int32 中转(xRowF32/absValues/rounded 各 16384 B + xRow 双槽 16384 B,合计约 79%),64-lane 标量暂存(slotBuf/scaleF32/scaleF16)合计 1280 B,占比可忽略;
- V4 实配 dim=128 时全表仅 4096 B(2.1%),UB 布局对行宽几乎不设实际限制。

## AscendC 迁移说明(路线 A)

内核已从 CCE 内联 API 迁移到 AscendC 官方 API(路线 A:保结构换 API)。函数骨架、ping-pong UB 字节布局、per-slot 事件编排、`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫(CANN dual-arch 形态)、`QUANT_CACHE_C8_FUNC_DEFINE` 入口宏(launch stub 签名不变,`#else` 空桩保留)全部不动,只逐条替换 CCE 调用。本算子特有的处理:

| 迁移点 | AscendC 处理 | 说明 |
|---|---|---|
| `__ubuf__` 裸指针 + `reinterpret_cast` | 乒乓槽(xRow/slotBuf/quant/scaleF16)保持 `__ubuf__` 裸指针数组,使用点经 `UbView(ptr, numel)` 重绑常量 position 视图;V 内部单份缓冲以 `LocalTensor(TPosition::VECCALC, addr, numel)` 三参构造绑定 | 布局逐字节一致;运行期下标的 LocalTensor 数组会把 position 洗成运行期值、激活 auto-sync,故乒乓槽必须走裸指针 + `UbView`(e0609dfd) |
| `ReduceMax` helper(kernel_macro.h) | 双签名:裸指针重载 + `LocalTensor` 视图重载;本算子调用点以 `absValues.GetPhyAddr()` 走裸指针重载 | 共享头 helper(内部张量化:逐层 `WholeReduceMax` + 尾段 min 垫 `Duplicate`);helper 入口自调 `SetMaskNorm()`、出口恢复 `ResetMask()`(公开 API,掩码状态行为不变);kernel 全局 mask 初始化已恢复 |
| `convert_input<dtype>` | `ConvertInput(dst, src, calcRepeat)` 共享 helper 直调 | f16/bf16 分支内置于 helper;fullRepeat 取原 repeat 包络 |
| `vabs` / `vmuls` | Level-0 `Abs` / `Muls<..., false>`(`fullMask` 实参、repeat 取原包络;scale 路径 repeat=1 → 64 lane 包络;读入口 pin 的全窗) | 原地 `Muls(xRowF32, xRowF32, factor)` 合法 |
| `vconv_f322s32r / s322f32 / f322f16 / f162s8` | Level-0 `Cast<..., false>(CAST_RINT)` + `Cast<..., false>(CAST_NONE)` + `ConvertOutput`(f322f16) + `Cast<..., false>(CAST_NONE)` | 后缀 `r`=RINT、无后缀=NONE,与原指令一一对应(逐条核对 dav_c220 impl);f322f16 经 ConvertOutput 走共享 helper(fp16 分支 CAST_NONE 同值),int32 对与 f162s8 保留内联;`isSetMask=false` 读入口 pin 的全窗,repeat/fullRepeat 均取原 repeat 包络 |
| `CopyGmToUbufAligned`(行/slot 载入) | 恢复共享 helper 直调(分派内置于 helper:32B 整倍数 → 计数 `DataCopy`,否则 `DataCopyPad`) | host 校验 dim%64==0,行载入恒走对齐分支;4B slot 载入走 pad 分支(int32 绑定选 b32 原语) |
| `copy_ubuf_to_gm_align_b8` / `CopyUbufToGmAligned`(2B scale) | int8 行:字节粒度 `DataCopyPad` 保留内联(paged cache 视图可能非对齐,b8 原语容忍,对齐 Copy* helper 表达不了);2B scale:`CopyUbufToGmAligned` 共享 helper 直调 | int8 绑定直落同一条 `align_b8` 原语;half 绑定落 b16,与 helper 偶数字节路径同原语 |
| `set_flag/wait_flag`(含 `PIPE_S` 参与) | `SetFlag/WaitFlag<HardEvent::V_MTE2 / MTE3_V / MTE2_S / MTE2_V / V_S / V_MTE3>` | `MTE2→S` slot 标量读、`V→S` absmax 标量读的编排逐对平移,事件 ID 含 `+ curr` 动态量 |
| `set_atomic_none` + `set_mask_norm` + `set_vector_mask` | `SetAtomicNone()` + legacy 内建 mask 两行**恢复** | `ConvertInput`/`ConvertOutput` 为 isSetMask=false 的裸 vconv,其余 Level-0 `isSetMask=false` 向量调用(Abs/Muls/Cast)读同一入口 pin 的全窗寄存器 |
| `GetBlockIdx()` / `GetBlockNum()` | CANN 内建 `block_idx` / `block_num`(int64_t) | 行间 grid-stride 轮转不变;CANN 重命名,语义不变 |

验证:`tests/kernels/test_quant_cache_c8.py` 迁移前后全部场景(15 组 random + edge-rows + slot-out-of-range + offset-cache-views + packed-vllm-pool)日志逐行一致;`tests/kernels/test_compressor.py`(`c8_quant` 端到端)前后均 exit 0、0 FAIL,全量日志逐行一致。GM 可见行为(每行 quant dim 字节 + scale 2 字节)逐位不变。
