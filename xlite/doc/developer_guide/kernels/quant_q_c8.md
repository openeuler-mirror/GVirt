# quant_q_c8

## 功能概述

C8 查询量化算子(V4 indexer 路径):把连续 BF16 行——rope 之后但**未**做 rotate_activation 的 indexer Q——量化为稠密 INT8 `q8`,并把逐行去量化因子与逐 (token, head) 投影权重融合成 fp16 `scaledWeights`,二者正是 [indexer_topk](indexer_topk.md) C8(int8)分支消费的 `q` 与 `weight` 输入。行号 `r` 对应 `(token, head) = (r / heads, r % heads)`,`q`、`headWeight`、`q8`、`scaledWeights` 全部使用同一扁平行序,无需 slot mapping。

```text
absmax      = abs_max(q_row)                     (不施加 rotate)
q8_row      = round_nearest(q_row * 127/absmax)  (与 indexer_prepare_c8 / quant_cache_c8 逐字节一致;零行 → 全零)
scaledWeights[r] = fp16(headWeight[r] * absmax * rotateScale / 127)
```

`rotateScale` 是 rotate_activation 因子(V4 为 1/√head_dim)。浮点路径把它整行施加(rope 区在 `rope_complex_and_cache` 的 cache/doRotate 路径内、nope 区由调用方 Muls——两条路径合起来是**整行均匀**缩放);由于均匀行缩放不改变任何 int8 值,本算子把它折叠进去量化因子:调用方以 doRotate=false rope 并跳过 nope Muls,topk 分数与浮点路径只差每查询常数(排序与 ReLU 不受影响)。

它是 DSV4 Path B 第三阶段("V4 Q 量化")的落点:与 [quant_cache_c8](quant_cache_c8.md)(第二阶段,K 侧)配对,凑齐 topk int8 分支的全部输入。

## 输入输出参数

Python 入口 `quant_q_c8(rt, q, head_weight, q8, scaled_weights, rotate_scale)`(`csrc/_C.cpp` 的 `QuantQC8`,关键字 `m.def("quant_q_c8"`)。kernel 签名见 `csrc/kernels/quant_q_c8.h` 的 `quant_q_c8`:

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| q | 输入 | `[rows, dim]` | bfloat16 | rope 后未缩放的 Q;dim 为 64 的倍数且 ≤ `QUANT_Q_C8_MAX_DIM`(4096) |
| headWeight | 输入 | `[rows]` | bfloat16 | 逐 (token, head) 投影权重(weights_proj 输出,已乘 indexer score scale) |
| q8 | 输出 | `[rows, dim]`(任意同 numel 形状) | int8 | 量化 Q,行写在 `row * dim` |
| scaledWeights | 输出 | `[rows]` | float16 | 融合权重 = headWeight × absmax × rotateScale/127,直接作 topk 的 weight 输入 |
| rotateScale | 标量 | - | float | rotate_activation 因子(V4:1/√128;1.0 = 纯量化) |
| rows | 标量 | - | uint32_t | host 传 `q.shape[0]`(= tokens × heads) |
| dim | 标量 | - | uint32_t | host 传 `q.shape[1]` |

host 侧检查(`csrc/op.cpp` 的 `XliteOpQuantQC8`):q 必须 BF16 二维、dim 为非零 64 倍数且 ≤ `QUANT_Q_C8_MAX_DIM`、headWeight 与行数一致、`q8.numel == rows * dim`、scaledWeights 与行数一致;`rows == 0` 直接返回。launch 用 `PickMinBlockNum(rt.aivNum, rows)`。

测试参考:[tests/kernels/test_quant_q_c8.py](../../../tests/kernels/test_quant_q_c8.py)(dim 64/128/192 × 行数 0/1/17/129/257 × rotateScale {1, 1/√128},零/常量/outlier 行,零/负/大 head_weight,输出 view 双端 guard)。

## 支持的数据类型

- 输入 `bfloat16_t` → 输出 `int8_t` + fp16 融合权重([quant_q_c8_bfloat16_t.cpp](../../../csrc/kernels/quant_q_c8_bfloat16_t.cpp))

host 仅接受 `q.dtype == BF16`,kernel 入口符号为 `quant_q_c8_bfloat16_t`(host 经 `aclrtlaunch_quant_q_c8_bfloat16_t` 启动)。

## 实现原理

实现位于 [csrc/kernels/quant_q_c8.h](../../../csrc/kernels/quant_q_c8.h),函数 `quant_q_c8<dtype>`(模板;BF16 实例化由 `QUANT_Q_C8_FUNC_DEFINE` 宏展开为入口符号 `quant_q_c8_bfloat16_t`)。向量计算与搬运已从 CCE 内联接口迁移到 AscendC 官方 API(路线 A:保结构换 API,数值与迁移前逐位一致),`ConvertInput`/`ConvertOutput`/`CopyGmToUbufAligned`/`CopyUbufToGmAligned` 走 kernel_macro.h 共享 helper 张量化直调,`ReduceMax` 亦走 kernel_macro.h 共享 helper——调用点以 `absValuesUb.GetPhyAddr()` 走其裸指针重载。

### 分块策略

- **行间多 Block 轮转 + ping-pong 流水**:`for (row = block_idx; row < rows; row += block_num)`,槽号 `curr` 每行翻转(`curr = 1 - curr`),GM→UB 载入位于循环顶部且仅此一处(见下文"流水线同步"):当前行的 MTE3 写出与下一行的 MTE2 载入重叠;行稠密(无 slot),无越界跳过分支。
- **行载入**:q 行与 headWeight 标量均经 `CopyGmToUbufAligned` 共享 helper 直调(q 行 `dim * sizeof(dtype)` 恒为 32B 整倍数走对齐分支;2B headWeight 走字节粒度分支)。
- **headWeight 标量**:每行随 q 行一起 MTE2 载入,**紧跟一次 `ConvertInput` 转 fp32**——放在 `V→MTE2` 释放 flag 之前,使该 flag 同时覆盖 qRow 与 headWeightHalf 的生命周期。

### UB 内存布局(`csrc/kernels/quant_q_c8.h` 的 `quant_q_c8`)

跨管线缓冲双缓冲(MTE2 写的 qRow/headWeightHalf、MTE3 读的 quant/scaledWeightsF16 各两份),V 内部缓冲单份(V 管线自身串行化行),总容量以 `QUANT_Q_C8_MAX_DIM` 为上限(20B/元素 + 7 个 256B 暂存,运行时 `assert(off <= UB_SIZE)` 守护)。乒乓槽为 `__ubuf__` 裸指针数组、使用点经 `UbView`(kernel_macro.h)重绑常量 position 视图——运行期下标的 LocalTensor 数组会把 tensor position 洗成运行期值(0d1d6447 auto-sync 修复);V 内部单份段仍以 `LocalTensor(TPosition, addr, size)` 三参构造绑定:

| 缓冲 | dtype | 用途 |
|---|---|---|
| qRow[2] | bfloat16 | 行输入(ping-pong) |
| headWeightHalf[2] | bfloat16 | headWeight 标量载入(2B,lane 0 有效;ping-pong) |
| qRowF32 | float | BF16→FP32;复用为 round-trip 的 fp32 中转 |
| absValues | float | `Abs` 中间,`ReduceMax` 结果落点(absmax 在 absValues[0]) |
| rounded | int32 | `Cast(CAST_RINT)` 最近整数中转 |
| halfValues | half | FP32→FP16 中转 |
| quant[2] | int8 | `Cast`(f16→s8)结果(ping-pong) |
| headWeightF32 | float | headWeight 的 fp32 形式(lane 0 有效) |
| scaleF32 | float | `Muls(absValues, rotateScale/127)` 的折叠去量化因子(lane 0 有效) |
| scaledWeightsF32 | float | `Mul(scaleF32, headWeightF32)` 中转(lane 0 有效) |
| scaledWeightsF16[2] | half | fp16 融合权重,256B 对齐供 2B MTE3 写出(ping-pong) |

### 流水线同步

[muls](muls.md) 式 ping-pong,**per-slot 事件 ID**(`EVENT_ID0 + curr`)守护跨管线缓冲的归还:循环前预置四个归还 flag(`V→MTE2` × 2、`MTE3→V` × 2),`curr` 每行翻转,末尾 drain 四路 + `PipeBarrier<PIPE_ALL>()`——空 launch 时循环不执行,四个预置 flag 恰好被 drain 配平,无需特判。事件用 `SetFlag/WaitFlag<HardEvent::A_B>`(A=设置侧、B=等待侧,与 CCE 参数顺序一致)平移,管内栅栏用 `PipeBarrier<PIPE_V>()`:

- **载入链**(循环顶部,GM→UB 仅此一处):等 `V→MTE2[curr]`(该槽上一位使用者两行前归还;首两行由预置 flag 满足)后经 `CopyGmToUbufAligned` 把 q 行 + headWeight 标量载入槽 curr,`MTE2→V` 同 ID set/wait 对确认载入完成后两次 `ConvertInput`(qRowF32Ub、headWeightF32Ub,张量直传),`V→MTE2[curr]` 归还槽 curr(供两行后的载入复用);
- **scale/factor 链**:`ReduceMax` 后 `V→S`,S 管线以 `GetPhyAddr` 裸解引用读 `absValuesUb` 段首(载荷与 `GetValue` 逐位一致、仅去掉其隐式 pipe 处理,次序由前置 `V_S` 事件对保证)得 absmax,标量算 `factor = 127/absmax`(零行为 0)作为量化 `Muls` 的立即数;折叠去量化因子在 V 管线(`Muls(scaleF32, absValues, rotateScale/127)`);
- **写出链**:写 scaledWeightsF16[curr]/quant[curr] 前等 `MTE3→V[curr]`(两行前的写出已归还);量化链完成后 `V→MTE3` 同 ID set/wait 对,两笔写出(int8 行 + 2B 融合权重)后 `MTE3→V[curr]` 归还——当前行的 MTE3 写出与下一行的 MTE2 载入重叠。

### 关键计算步骤(`csrc/kernels/quant_q_c8.h` 的 `quant_q_c8`)

1. 行 BF16 经 `CopyGmToUbufAligned` 搬入并 `ConvertInput` 转 FP32;headWeight 2B 搬入并 `ConvertInput` 转 FP32(共享 helper 张量化直调,关键字 `ConvertInput(headWeightF32Ub`);
2. `Abs` + `ReduceMax` 得**未缩放**行 absmax(关键字 `Abs(absValuesUb`;
3. S 管线读 absmax 算 factor(零行 → 0);V 管线 `Muls(scaleF32, absValues, rotateScale/127)` → `Mul(scaledWeightsF32, scaleF32, headWeightF32)` → `ConvertOutput(scaledWeightsF16, fullRepeat=1)` 产出融合权重(关键字 `float descale`);
4. `Muls(qRowF32, qRowF32, factor)` 缩放,`Cast(CAST_RINT, f32→s32) → Cast(CAST_NONE, s32→f32) → ConvertOutput(f32→f16) → Cast(CAST_NONE, f16→s8)` 四连转 INT8(与 indexer_prepare_c8 的 Q/K 量化链逐条一致;`f162s8` 的 repeat 取包络 `quantRepeat`、每 repeat 128 lane,覆盖的 lane 集合与原全掩码 repeat 相同,尾部越界 lane 从不写出 GM);
5. int8 行经 `CopyUbufToGmAligned` 写 `q8 + row*dim`(dim 为 64 倍数 → 32B 整倍数恒成立,与 prepare_c8 的 q8 写出同款),2B 融合权重经 `CopyUbufToGmAligned`(b16 分支)写 `scaledWeights + row`(关键字 `CopyUbufToGmAligned(q8Gm`)。

### AscendC 迁移注记

- 路线 A(保结构换 API):函数骨架、UB 偏移布局、事件编排、`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫(CANN dual-arch 形态)、`QUANT_Q_C8_FUNC_DEFINE` 入口宏与内核签名全部保持不变,逐条 CCE 调用换成 AscendC 对应 API(`vabs→Abs`、`vmuls→Muls`、`vmul→Mul`、`vconv×4→Cast/ConvertOutput`、`copy 系→CopyGmToUbufAligned/CopyUbufToGmAligned 直调`、`set/wait_flag→SetFlag/WaitFlag`、`pipe_barrier→PipeBarrier`、`GetBlockIdx/GetBlockNum→CANN 内建 block_idx/block_num(int64_t,语义不变)`、`set_atomic_none→SetAtomicNone`);
- `set_mask_norm + set_vector_mask(-1,-1)` 初始化**保留**:共享 helper `ConvertInput` 发 isSetMask=false 的裸 vconv、依赖调用方的全局 mask 状态(`ReduceMax` 内部自管并恢复全掩码);其余向量计算亦为 Level-0 `isSetMask=false` 调用(`Abs`/`Muls`/`Mul`/`Cast`),读同一入口 pin 的全窗寄存器,无这两行时首个 `ConvertInput` 将继承未定义 mask;
- 单 lane 标量段(`vmuls/vmul/vconv` repeat=1 的 scaleF32/headWeightF32/scaledWeightsF32/F16)为 Level-0 `isSetMask=false` 单 repeat(= 1 repeat × 64 lane 包络),与原 repeat=1 全掩码覆盖的 lane 集合一致;
- GM 标量 2B 载入/写出经 `CopyGmToUbufAligned`/`CopyUbufToGmAligned` 直调用(pad 分支落 b16 原语、全 0 pad 实参),字节语义与原 helper 的 b16 分支逐位一致。

### 边界处理

- 零行:factor=0 → int8 全零,融合权重 = headWeight × 0 = 0;
- 负 head_weight:融合权重为负(fp16 原生支持),量化不受影响;
- dim 必须 64 的倍数(op 检查;`ConvertInput` 无 tail)且 ≤ `QUANT_Q_C8_MAX_DIM`(op 检查);
- host 侧 `q.shape[0] == 0` 直接返回(`csrc/op.cpp` 的 `XliteOpQuantQC8`)。

### 片上缓冲分配与占用汇总(AIV UB)

本算子为纯向量(AIV)算子,只使用 UB 一级片上缓冲,无 L1/L0A/L0B/L0C 占用。`csrc/kernels/quant_q_c8.h` 的 `quant_q_c8` 在函数入口手工排布:偏移 0 起按 `qRow[0] → qRow[1] → headWeightHalf[0] → headWeightHalf[1] → qRowF32 → absValues → rounded → halfValues → quant[0] → quant[1] → headWeightF32 → scaleF32 → scaledWeightsF32 → scaledWeightsF16[0] → scaledWeightsF16[1]` 顺序累进,各段按 `ROUND_UP(段字节, VECTOR_MAX_BYTESIZE=256B)` 对齐;跨管线缓冲双缓冲(MTE2 写的 qRow/headWeightHalf、MTE3 读的 quant/scaledWeightsF16 各两份),V 内部缓冲单份。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `kernel_param.h` 的 `UB_SIZE=192KB`(4KB×48 bank),每个 AIV subblock 各持一份独立 UB。dtype 记法:模板实参 `dtype` 唯一实例化为 `bfloat16_t`(2B),中转 float 4B、int32 4B、half 2B、int8 1B,单条 dtype 路径无需分列。

容量核算取上界配置 dim=4096(`QUANT_Q_C8_MAX_DIM`,host 允许的最大行宽;V4 实配 dim=128——indexer Q 行宽,rotateScale=1/√128——时合计仅 4608 B,见下表合计行注)。占用 = 各段 ROUND_UP 后槽位字节数之和。

**AIV UB(预算 `UB_SIZE=192KB`)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B,dim=4096) |
|---|---|---|---|---|---|
| `qRow` | `(dim,)` | bfloat16 | 2(事件0/1,curr) | `ROUND_UP(dim*sizeof(dtype), 256B)` | 16384 |
| `headWeightHalf` | `(64,)` | bfloat16 | 2(事件0/1,curr) | `VECTOR_MAX_BYTESIZE` | 512 |
| `qRowF32` | `(dim,)` | float | 1 | `ROUND_UP(dim*sizeof(float), 256B)` | 16384 |
| `absValues` | `(dim,)` | float | 1 | `ROUND_UP(dim*sizeof(float), 256B)` | 16384 |
| `rounded` | `(dim,)` | int32 | 1 | `ROUND_UP(dim*sizeof(int32_t), 256B)` | 16384 |
| `halfValues` | `(dim,)` | half | 1 | `ROUND_UP(dim*sizeof(half), 256B)` | 8192 |
| `quant` | `(dim,)` | int8 | 2(事件0/1,curr) | `ROUND_UP(dim*sizeof(int8_t), 256B)` | 8192 |
| `headWeightF32` | `(64,)` | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 |
| `scaleF32` | `(64,)` | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 |
| `scaledWeightsF32` | `(64,)` | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 |
| `scaledWeightsF16` | `(64,)` | half | 2(事件0/1,curr) | `VECTOR_MAX_BYTESIZE` | 512 |
| **合计** | | | | `20*dim + 7*256B`(dim ≥ 256 时精确) | **83712** |

合计式 `20*dim + 7*256B` 在 dim ≥ 256 时各 ROUND_UP 无垫片、逐段精确;V4 实配 dim=128 时 `quant` 两槽各由 128B 垫至 256B,合计 4608 B(占 UB 2.3%)。

**占用汇总**:

| 存储级 | 硬件容量 | dim=4096(上界)占用 | 占比 | dim=128(V4 实配)占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 83712 B | 42.6% | 4608 B | 2.3% |

要点:

- **UB 是唯一使用的片上级,上界配置也仅占 42.6%**,布局远未触顶:绑定约束不是 UB 容量,而是 `csrc/kernels/kernel_param.h` 的 `QUANT_Q_C8_MAX_DIM=4096` 上界(host 侧 `XliteOpQuantQC8` 检查 dim 为非零 64 倍数且 ≤ 4096,kernel 内 `assert(off <= UB_SIZE)` 兜底);
- 该常量的注释按「17B/elem UB footprint + five 64-lane staging bufs」口径记录量级来源——17B/元素是 qRow/quant 各计一份的单槽口径(2+4+4+4+2+1 B/元素),「五段 64-lane staging」即 headWeightHalf/headWeightF32/scaleF32/scaledWeightsF32/scaledWeightsF16 五段标量缓冲(其中 headWeightHalf/scaledWeightsF16 双缓冲),共 7 个 256B 槽位、合计 1792 B——与上文「UB 内存布局」的「20B/元素 + 7 个 256B 暂存」一致(20B/元素为乒乓化后的实际口径);
- 占用大头是四个 `dim` 宽的 fp32/int32 中转(qRowF32/absValues/rounded 各 16384 B + qRow 双槽 16384 B,合计约 78%),标量暂存合计 1792 B,占比可忽略;
- V4 实配 dim=128 时全表仅 4608 B(2.3%),UB 布局对行宽几乎不设实际限制。

## 与浮点路径的等价性

浮点路径(model.cpp 的 `ForwardAttnCXAIndexer`)对 Q 施加 rope(doRotate=true,rope 区 × 1/√dim)+ Muls(nope 区 × 1/√dim)——**整行均匀** × 1/√dim。本算子接收 doRotate=false 的 rope 结果(未缩放),`q8` 的 int8 值与"先整行缩放再量化"完全相同(逐行 scale 不变性),`rotateScale` 折叠进 `scaledWeights` 后,topk 的 int8 分数 = 浮点分数 × 每查询常数(√dim 相关)——排序与 ReLU 均不变。K 侧([quant_cache_c8](quant_cache_c8.md))同理(cache 路径 rotate 为整行均匀缩放,被 k_scale 吸收)。
