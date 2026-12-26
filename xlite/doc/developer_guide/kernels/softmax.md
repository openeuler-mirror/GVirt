# softmax

## 功能概述

按行（last dim）做数值稳定的 softmax：`y[i, :] = exp(x[i, :] - max) / Σ exp(x[i, :] - max)`，只对每行前 `calcLen`（可含 causal mask 偏移）个元素计算，其余位置清零，原地写回。提供两个入口：常规 `softmax`（整行一次性放入 UB，乒乓流水）与 `softmax_long`（行长超出 UB 时按子块分段 + GM expBuf 中间缓存，支持最长约 2M 元素的行）。该 kernel 亦被 attention（flash attention 的行内 softmax、稀疏 top-k gather/scatter）复用（`RunAivSoftmaxPingPong` 带 topK/topkIndices 扩展参数），本算子的入口只用到基础路径。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| x | 输入/输出（原地） | [m, n] | float16 / bfloat16 | 每行 n 个元素，m 为行数；host 侧传 `x.shape[0]`=m、`x.shape[1]`=n（`csrc/op.cpp` 的 `XliteOpSoftmax` / `XliteOpSoftmaxLong`，关键字 `launchKernel(1,`） |
| expBuf | 中间缓冲（仅 long） | [1, n] | float32 | 分段子块 exp(x-max) 的 GM 暂存；Python 侧由 runtime tensor pool 分配（`csrc/_C.cpp` 的 `Softmax` wrapper，关键字 `rt.GetTensor({1, _x.shape[1]}, FP32`） |
| calcLen (contextLen) | 标量 | - | uint32_t | 每行实际参与 softmax 的基础长度；行 i 的有效长度为 calcLen（+可选 mask 偏移），超出部分写 0 |
| isLong | 标量（Python 参数） | - | bool | 选择 `softmax`（False）或 `softmax_long`（True）入口（`tests/kernels/test_softmax.py` 的 `softmax(rt, y, size, ...)` 调用段） |

Python 调用方式（`tests/kernels/test_softmax.py` 的 `softmax(rt, y, size, ...)` 调用段）：`softmax(rt, y, size, False)` / `softmax(rt, y, size, True)`。测试中行尾用 `-inf` 填充并与 `torch.nn.functional.softmax` 对比。

注意：入口固定单 block launch（`launchKernel(1, ...)`，`csrc/op.cpp` 的 `XliteOpSoftmax` / `XliteOpSoftmaxLong`），行间串行；行内由向量指令并行。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|-------|-----------|-------------|
| float16_t | `csrc/kernels/softmax.cpp` | `softmax_float16_t` / `softmax_long_float16_t` |
| bfloat16_t | `csrc/kernels/softmax.cpp` | `softmax_bfloat16_t` / `softmax_long_bfloat16_t` |

核心实现为模板头文件 `csrc/kernels/softmax_attn_aiv.h`（`RunAivSoftmaxPingPong` / `RunAivSoftmaxLong`），`softmax.cpp` 用宏实例化 fp16/bf16 两个变体；双架构守卫 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)`（`#else` 空桩），头文件内有 UB 容量 static_assert（`csrc/kernels/softmax_attn_aiv.h` 的 `static_assert` 块，关键字 `MAX_SOFTMAX_PINGPONG_LEN or MAX_TOPK_NUM too large`）。

## 实现原理

### 常规路径：RunAivSoftmaxPingPong（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`）

对每行 idx（0..m）：

1. **有效长度**：`actualCalcLen = calcLen + seqIdx`（seqIdx 由 maskOff/maskStride/seqHead 推出，本入口均为默认值 0/1/true，故 = calcLen；函数签名另含为 cxa 算子引入的 winSize/winCalcLen/compressRatio/attnSink/swaSegWidth 等 SWA/compress/attn_sink 扩展参数，本入口取默认值时行为不变——仅当 `swaSegWidth > 0 || compressRatio > 1` 时 actualCalcLen 改按 `swaSegWidth + (calcLen+seqIdx)/compressRatio` 计算，compressRatio>1 的非 SWA 路径同样按压缩 token 折算），钳到 [0, outN]（outN=n）（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `actualCalcLen = calcLen + seqIdx`）；`actualCalcLen <= 0` 时整行写 0 直接返回；
2. **MTE2**：搬入行前 actualCalcLen 个元素到 `in[curr]`（乒乓双缓冲；直调共享 helper `CopyGmToUbufAligned`，其内 32B 整倍数走块计数 `DataCopy`、否则字节粒度 `DataCopyPad`，`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `CopyGmToUbufAligned(UbView<Dtype>(in[curr]` 行搬入段）；
3. **V 计算**（全部在 FP32 进行）：
   - `ConvertInput`：升精度到 `cal`（共享 helper，fp16/bf16 同为无舍入升转换 CAST_NONE，`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `ConvertInput(calLt` 升精度段）；
   - `ReduceMaxV2`：行最大值（保留的 kernel_macro.h 树归约 helper）；`Brcb` 把标量广播成一个 block 的向量避免标量运算（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `ReduceMaxV2` / `Brcb(tempU32`）；
   - `Sub`（x−max，广播操作数 Level-0）→ `Exp` → `ReduceSumV2`（和，保留 helper）→ `Brcb` 广播 → `Div`（归一化）（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `Sub<float, false>(calLt` / `Exp<float, false>(calLt` / `ReduceSumV2` / `Div<float, false>(calLt`）；
   - `ConvertOutput` 舍回原 dtype 存 `out[curr]`（共享 helper：fp16 走 CAST_NONE、bf16 走 CAST_RINT，dav_c220 上同为 round-to-nearest-even，`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `ConvertOutput(UbView<Dtype>(softmaxOut` 舍回段）；
4. **尾零**：outN > actualCalcLen 时两段补 0——未对齐尾段用 Level-0 位掩码 `Duplicate`（内联自原 `SetMaskFromHighBit`，dst 保持在 repeat 对齐基址、lane 由 `mask[2]` 选择）置零后 `set_vector_mask(-1,-1)` 恢复全窗，其余整段用 Level-0 `isSetMask=false` 全窗 `Duplicate` 按 repeat 计数补 0（读入口 pin 的全窗 mask，不逐调用发 count 掩码）（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `fillMaskArr` 尾零段）；
5. **MTE3**：整行 outN 个元素写回 `buf + idx*n`（直调共享 helper `CopyUbufToGmAligned`，分派同步骤 2，`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `CopyUbufToGmAligned(GmView(buf` 写回段）。

UB 布局：`in[2]`/`out[2]`（乒乓）+ FP32 计算缓冲 `cal`/`temp` + 可选 max/sum/topk 缓冲（本入口 saveMaxSum=false、topK=0，均不分配），长度上界由 `MAX_SOFTMAX_PINGPONG_LEN`（`csrc/kernels/kernel_param.h` 的 `MAX_SOFTMAX_PINGPONG_LEN` 宏，C220 192KB 为 10496 / C310 248KB 为 14592，issue #47）约束。该值按最坏特性组合（saveMaxSum + topK + attnSink 同时启用）校准，且以 **SWA + topK 场景为绑定约束**（行宽缓冲之外再叠加 `topK + swaSegWidth` 宽的 `inTopK`）：`MAX_TOPK_NUM=2048`、`MAX_SWA_SEG_WIDTH=4096` 时 SWA 全开布局 195072B ≤ UB_SIZE(196608B)（无 SWA 全开 186880B），static_assert 见 `csrc/kernels/softmax_attn_aiv.h` 的 UB 预算注释块。SWA 场景的行宽 `outN = swaSegWidth + 压缩段宽` 由 host（flash_cxa：`swaSegWidth + tileSizeOfCachedKV`）或 Python 层（cxa：`tests/kernels/test_cxa.py` 的 max_row）保证 ≤ 该 arch 值，`swaSegWidth ≤ MAX_SWA_SEG_WIDTH` 由 `XliteOpCXA`/`XliteOpFlashCXA` 保证（此前断言以 topK+swaSegWidth=6144 为基准，未覆盖 outN 主导的常态，11776/11136 旧值在 SWA+topK 组合下越界）。

流水线：`PIPE_V ↔ PIPE_MTE2` 的 EVENT_ID2/3 管输入乒乓，`PIPE_V → PIPE_MTE3 → PIPE_V` 的 EVENT_ID0 管输出写回与缓冲归还，使第 idx+1 行的 MTE2 搬入与第 idx 行的 MTE3 写回、V 计算重叠（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `EVENT_ID2` / `EVENT_ID3` / `EVENT_ID0` 同步段）。

### 长行路径：RunAivSoftmaxLong（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`）

当行长大到单次放不下 UB（单子块上限 `MAX_SUB_CONTEXT_SIZE = (VECTOR_MAX_REPEAT-1) * 64` 个 fp32，即 254×64=16256；子块数 `subBlockNum = DIV_ROUND_UP(outN, MAX_SUB_CONTEXT_SIZE)`）时启用，两趟处理。块内归约链按 arch 与 `useV2` 层分派：`totalSubBlockNum <= 65` 置位 `useV2`（`calcDst` 随 V2 树形态加宽为 127 个 256B 块；>65 则收窄为 `DIV_ROUND_UP(254,64)*256`=4 块并回退普通树归约，66 子块起加宽槽位即越出 C220 无 sink 的 UB 预算）：

- **stage 1（max & 部分和）公共结构**（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`，关键字 `ReduceMaxV2` / `totalMaxLt` / `totalSumLt` 的 stage1 段）：逐子块搬入→升精度求块内 max→求块内 `exp(x-max)` 部分和；多子块时维护 `maxLt[]`/`sumLt[]` 数组与全局 `totalMaxLt`/`totalSumLt`，新块 max 超过历史 max 时置 `maxFlag[]` 并用 `exp(lastMax-totalMax)` 修正历史部分和（在线 softmax 合并），每块的 `exp(x-max)` 写入 GM `expBuf` 暂存（`CopyUbufToGmAligned`，关键字 `expBuf` 写入段）；
- **dav_c220（membase Level-0 链）**：`ConvertInput` 升精度→（块 0 SWA/causal 掩码）→（hasScale 时 `Muls`）→`ReduceMaxV2`/`ReduceMax`（useV2/普通树）求块内 max→`Brcb` 广播→`Sub`→`Exp`→`ReduceSumV2`/`ReduceSum`→`Brcb` 求部分和（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`，关键字 `ConvertInput(calcLt` / `ReduceMaxV2(calcDstLt` 的非 3510 分支段）；
- **dav_c310/A5 向量化 reduce 链（`__NPU_ARCH__ == 3510`，useV2 层）**（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`，关键字 `SmxWidenMaxVF` / `SmxSubExpSumVF` / `SmxSubExpVF` / `SmxNormPackVF` / `asc_vf_call`）：每个 stage 一个 `__simd_vf__` Vector Function，经 `asc_vf_call` 同步在 V 管线 in-order 调用（CANN simt_api，beta_decay/silu VF 先例同范），取代 membase Level-0 op 链的逐 op 往返与 UB 归约树；各 VF 按 repeat 分块（每 repeat 64 个 fp32 lane，共 `curRepeat` 次），尾 repeat 由 `Reg::UpdateMask<float>(remain)` count 掩码截断、`MaskMergeMode::ZEROING` 清零尾 lane：
    - **升精度+行 max 一趟**：`SmxWidenMaxVF<Dtype, kHasScale>` 逐 repeat `Reg::LoadAlign`（`DIST_UNPACK_B16` 展开 16-bit 行）→`Reg::Cast` 升精度 fp32（`SMX_VF_WIDEN_TO_F32`，加宽精确无舍入）→（hasScale 时 `Reg::Muls` 折入 scale）→`Reg::StoreAlign` 写回 `calc`→`Reg::Max` 逐元素折叠进行累加器，循环外一次 `Reg::Reduce<ReduceType::MAX, float>` 跨 lane 归约 + `Reg::Duplicate` 广播写 `calcDst`——取代 `ConvertInput`+`Muls`+`ReduceMaxV2`+`Brcb` 四步（ZEROING 清零的尾 lane 只把折叠下限钳在 0，任取 max 基准会被 softmax 归一化吸收）；块 0 的 SWA/causal 掩码在 VF 折叠之后才执行——VF 求 max 时被掩列仍是 workspace 残留值，故掩码后该块改用 membase `ReduceMaxV2`+`Brcb` 重算 max（关键字 `ReduceMaxV2(calcDstLt` 的 3510 块 0 重算段）；
    - **exp+部分和一趟**：`SmxSubExpSumVF` 以 `DIST_BRC_B32` 读预广播 max（`calcDst` 槽），`Reg::Sub`→`Reg::Exp`（`EXP_FAST_MODE` 快速 Exp trait，`csrc/kernels/kernel_macro.h`，次正规数冲零）→`Reg::StoreAlign` 原地写回 `calc`，同循环 `Reg::Add` 折叠 exp 运行和，循环外 `Reg::Reduce<ReduceType::SUM, float>`+`Reg::Duplicate` 把和以广播形态直写 `sumLt[block]` 槽（免 `Brcb`）；尾行块例外（`kTailSum`：末块 `curLen % 64 != 0`）：Reg 折叠求和与 membase V2 树差 1-2 ULP 而 gate 场景要求位精确，改用 `SmxSubExpVF` 只写 exp，部分和交 `ReduceSumV2`+`Brcb` 求出（关键字 `kTailSum` 段）；
    - **多子块合并**：运行和按归属槽折入——非 tail useV2 块在 `sumLt[block]`（VF 直写）、V2 树/tail 块在 `calcDstLt`（`blkSumLt` 选择归属槽），`exp(lastMax-totalMax)*lastSum` 修正折入归属槽；非 tail useV2 块因此免掉一次 `sumLt[block]` 发布 `DataCopy`，`totalSumLt` 亦直取归属槽（关键字 `blkSumLt` 段）；
    - **>65 子块回退**：useV2 不成立时与 dav_c220 同构走 membase plain-reduce 链（`ConvertInput`/`ReduceMax`/`ReduceSum`，无 V2 树）；
- **stage 2（归一化）**（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`，关键字 `maxFlag` / stage2 归一化段的 `__NPU_ARCH__ == 3510` 分支）：逐子块从 expBuf 读回 fp32，`maxFlag[block]` 标记的块乘 `exp(curMax-totalMax)` 修正，再归一化转回 dtype 写回原行；末尾子块的尾零与未覆盖子块的整块清零处理（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`，关键字 `Duplicate(outLt` 尾零/整块清零段）。归一化按 arch 分支（dav_c310/`__NPU_ARCH__ == 3510`，issue #57）：该 arch 的 vdiv intrinsic 有精度缺陷（exp 经 A/B 排除，缺陷只在 vdiv），改为先以 `totalSumLt.GetValue(0)` 标量读出总和取倒数（GetValue 的 `__inout_pipe__(S)` 隐式同步为 S 读与 V 写建立顺序）；useV2 层由 `SmxNormPackVF` 一趟完成 `Reg::Muls`（标量倒数）归一 + `Reg::Cast` 窄化（`SMX_VF_NARROW_TO_DT`：SAT+CAST_RINT，与 membase `ConvertOutput` 出口舍入行为对齐）+ `DIST_PACK_B32` 打包写回，取代 `Muls`+`ConvertOutput` 两步，>65 子块仍用 `Muls`+`ConvertOutput`；dav_c220 上 vdiv 无此问题，保留 vbrcb 广播操作数的 `Div`，并省去 S 管线标量读的隐式同步开销；

UB 布局只保留单份 `in`/`out`（各 MAX_SUB_CONTEXT_SIZE）+ FP32 `calc`/`calcDst` + 每子块 max/sum 槽 + 可选 sink 槽（attnSink 非空时才分配，见 `csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`，关键字 `sink`）；stage1/stage2 内部各用 EVENT_ID0/1/2/3/4/5 做握手——0 管块间 MTE2 搬入与 calc 的 MTE3 归还、1 管 stage2 的 expBuf 读回/calc 归还/out 写出、2 管多子块 `curMaxVal`/`totalMaxVal` 标量读的 V_S/S_V 对、3 管 MTE2_V 到达、4 管 expBuf/out 的 UB→GM 写出、5 管 stage1→stage2 的 MTE3_MTE2 交接（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`，关键字 `EVENT_ID0` / `EVENT_ID1` / `EVENT_ID2` / `EVENT_ID3` / `EVENT_ID4` / `EVENT_ID5` 握手段）。测试覆盖至行长 2064512（`tests/kernels/test_softmax.py` 的 2064512 长行测试用例），与头文件注释的上限一致（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong` 上方注释，关键字 `subBlockNum = 127` / `n <= 2064512`；启用 attnSink 的 cxa 路径少一个 sink 槽的余量，上界收紧为 126 / 2048256，由 `csrc/op.cpp` 的 `XliteOpCXA` 的 host guard（运行期 `SoftmaxLongSinkMaxN(rt.hw.ubSize)`，`csrc/kernels/kernel_param.h`）与 kernel 侧 `assert(off <= UB_SIZE)` 强制，越界 fail fast；子块数另受跨 arch 的 `SOFTMAX_LONG_MAX_SUB_BLOCK_NUM`（128）钳制——stage1/stage2 合并标志 `maxFlag[]` 每子块一槽，C310（248KB UB）的推导值 238 会被钳到 128，C220 的 126 不受影响——并由 kernel 侧 `assert(totalSubBlockNum <= SOFTMAX_LONG_MAX_SUB_BLOCK_NUM)` 强制）。融合 gather_mla_v2 路径走的是本头文件的私有 capped 副本 `RunAivSoftmaxLongCapped`（`csrc/kernels/gather_mla_v2.h` 的 `RunAivSoftmaxLongCapped`；签名带 `maxSubContextSize` 上限参：默认 0 不设限，非零时钳到 `(VECTOR_MAX_REPEAT - 1) * calcPad` 并要求每行单子块，kernel 侧 `assert(maxSubContextSize == 0 || totalSubBlockNum == 1)` 兜底——唯一非零调用方是融合 gather 的分段 softmax，host 已门控到单子块行），其 UB 布局由同文件 `PlanSoftmaxLongUb`（返回 `SoftmaxLongUbPlan` 结构）单源计算，与融合 gather（`FusionGatherMLAV2::LayoutAivFusedUb`）的 softmax 区水位共用同一 `total`；`RunAivSoftmaxLong` 本体不经该 plan、保持手工排布——共享头被 mla_v2/attention/cxa 热内核 TU 内联，任何文本改动（哪怕语义中性的加参/抽 helper）都会 re-roll 这些内核的 codegen（曾致共享路径 3-4% 回退，见 `csrc/kernels/gather_mla_v2.h` 顶部注释）。带 attnSink 的长行正确性与越界拒绝由 `tests/kernels/test_cxa.py` 的 sink 行容量用例覆盖。

### 复用扩展（本入口未启用）

`RunAivSoftmaxPingPong` 的模板参数还支持 hasScale/scale（先乘缩放）、saveMaxSum/maxBuf/sumBuf（输出行 max/sum 供 online softmax 合并）、topK/topkIndices（稀疏 attention：按命中位图 `CompareScalar` 生成 + `vand`→`And` 合并的 64 槽位图，用 AscendC `Gather` Level-0（mask[] 携带逐块命中位）收集分数、softmax 后 scatter 回原位置——dav_c310/A5 为 `Scatter` 位图散射，逐 128-slot topLoop 一次发射，复用扫描期缓存的 `maskCache` 命中位图与 ×2 字节偏移 index 张量，bit-mode 会改写向量 mask 寄存器、循环后恢复全窗；dav_c220 保留裸 `__ubuf__` 标量读写 scatter 循环，其 16-bit 对读在奇 `swaSegWidth` 时位于 2 mod 4 字节偏移，无法表达为元素偏移视图，且为 S 管线标量代码，`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`，关键字 `inTopKU16[swaSegWidth` / `Scatter(UbView<Dtype>(out[curr]` / `topkIndices` 扩展段）；另为 cxa 算子新增 winSize/winCalcLen/compressRatio/attnSink/swaSegWidth 等 SWA/compress/attn_sink 扩展参数；同头文件的 `RunAivSoftmaxUpdate`（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxUpdate`）实现 flash attention 的跨 KV 块在线 softmax 合并。这些路径由 attention/mla 相关 kernel 使用。

### 片上缓冲分配与占用汇总（AIV UB）

两个入口均无常驻 `Init` 排布——`RunAivSoftmaxPingPong` 与 `RunAivSoftmaxLong`（`csrc/kernels/softmax_attn_aiv.h`）在函数入口按运行期行长现场构建一次性 UB 布局（常规路径 `len = outN`；长行路径输入/输出/计算槽按 `MAX_SUB_CONTEXT_SIZE` 定宽，`max`/`sum` 随子块数缩放），launch 内所有行共用。硬件容量基准（910B/dav C220，NpuArch 2201）：UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`，4KB×48 bank），单 block launch，每个 AIV subblock 各持一份独立 UB、布局相同。dtype 记法：`Dtype` 为 x 元素类型（fp16/bf16，均 2B），UB 布局与 dtype 无关，单占用列。本算子入口仅走基础路径（`saveMaxSum=false`、`topK=0`、`attnSink=nullptr`），maxOut/sumOut/indices/inTopK/cmp/topkMask/sink 等扩展槽全部为 0 尺寸、不占槽位。典型配置：常规路径取 n=13952（m=1，测试常规路径最大 128 对齐行）；长行路径取 n=2064512（m=1，头注释行长上界，`totalSubBlockNum=127`）。

**AIV UB——常规路径 `RunAivSoftmaxPingPong`（预算 `UB_SIZE=192KB`，n=13952）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `in[2]` | 13952 Dtype | Dtype | 2（V↔MTE2 事件 ID2+curr） | `ROUND_UP(len*sizeof(Dtype), VECTOR_MAX_BYTESIZE)` | 55808 |
| `out[2]` | 13952 Dtype | Dtype | 2（事件 ID0 写出、ID2+curr 归还） | `ROUND_UP(len*sizeof(Dtype), VECTOR_MAX_BYTESIZE)` | 55808 |
| `cal` | 13952 float | float | 1 | `ROUND_UP(len*sizeof(float), VECTOR_MAX_BYTESIZE)` | 55808 |
| `temp` | 6976 float（109 个 256B 块） | float | 1 | `(DIV_ROUND_UP(len*4, 256)/2)*256` | 27904 |
| **合计** | | | | | **195328** |

**AIV UB——长行路径 `RunAivSoftmaxLong`（预算 `UB_SIZE=192KB`，n=2064512，`MAX_SUB_CONTEXT_SIZE=16256`，子块数 127，attnSink=null 基础配置）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `in` | 16256 Dtype | Dtype | 1 | `MAX_SUB_CONTEXT_SIZE*sizeof(Dtype)` | 32512 |
| `out` | 16256 Dtype | Dtype | 1 | `MAX_SUB_CONTEXT_SIZE*sizeof(Dtype)` | 32512 |
| `calc` | 16256 float | float | 1 | `MAX_SUB_CONTEXT_SIZE*sizeof(float)` | 65024 |
| `calcDst` | 256 float（4 个 256B 块） | float | 1 | 子块数>65：`DIV_ROUND_UP(254,64)*256`；≤65：`127*256` | 1024 |
| `max` | 128 个 256B 块（每子块 max 槽 + totalMax） | float | 1 | `(totalSubBlockNum+1)*VECTOR_MAX_BYTESIZE` | 32768 |
| `sum` | 128 个 256B 块（每子块 sum 槽 + totalSum） | float | 1 | `(totalSubBlockNum+1)*VECTOR_MAX_BYTESIZE` | 32768 |
| `sink` | 64 float（attnSink 非空时才条件预留，仅 attnSink 复用方写入；本配置 null 不占位） | float | 1 | `VECTOR_MAX_BYTESIZE` | 0 |
| **合计** | | | | | **196608** |

attnSink 非空的复用方（cxa）在 127 子块处布局达 196864B，越出 UB 上界，故带 sink 的行宽上界收紧为 126 子块（n ≤ 2048256 = 126 × `SOFTMAX_LONG_SUB_CONTEXT_SIZE`）：`max`/`sum` 各 127 槽（32512B）+ `sink` 256B，布局 196352B ≤ 196608B。

**占用汇总**（各表占用列之和 vs 硬件容量；字节数）：

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB（常规路径，n=13952） | 192 KB | 195328 B | 99.3% |
| UB（长行路径，n=2064512，无 sink） | 192 KB | 196608 B | 100.0% |
| UB（长行路径带 sink 上界，n=2048256，126 子块） | 192 KB | 196352 B | 99.9% |

要点：

- **常规路径贴满 UB**：`in/out` 四个 Dtype 行缓冲合计 111616 B 是大头；本入口无扩展槽时布局的行长极限为 n=14016（恰 196608 B 顶满 192KB；C310 248KB 为 n=18112，恰 253952 B 顶满），典型配置 n=13952 已达 99.3%，更长行必须切 `softmax_long`；
- **容量来源是头文件 `static_assert`**：`csrc/kernels/softmax_attn_aiv.h` 的 `static_assert` 块按 `MAX_SOFTMAX_PINGPONG_LEN`（10496/14592 随 arch）且计入全部 topK/saveMaxSum/sink 扩展槽验算（SWA+topK 绑定场景 C220 195072 B / C310 252416 B，均 ≤ `UB_SIZE` 且各余 1536 B；无 SWA 满配 C220 186880 B / C310 244224 B）作保；本入口扩展槽全空，故实际行长可放宽到 14016（恰占满 196608 B；C310 18112）；
- **长行路径带 sink 的行宽上界已收紧并强制（issue #36）**：`RunAivSoftmaxLong` 的 `sink` 槽按 attnSink 非空**条件分配**（并非无条件预留）；无 sink 时 127 子块恰 196608 B 顶满，带 sink 则 127 子块达 196864 B 越出 UB 上界，故带 sink 的行宽上界收紧为 126 子块 / n ≤ 2048256（`csrc/kernels/kernel_param.h` 的 `SoftmaxLongSinkMaxN`，运行期按 hwCap.ubSize 取值），由 host guard（`csrc/op.cpp` 的 `XliteOpCXA`，scores workspace 分配之后、kernel launch 之前）与 kernel 侧 `assert(off <= UB_SIZE)`（`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxLong`）越界 fail fast；子块数另受跨 arch 的 `SOFTMAX_LONG_MAX_SUB_BLOCK_NUM`（128）钳制——stage1/stage2 合并标志 `maxFlag[]` 每子块一槽，C310（248KB UB）按 UB 推导的 238 子块会被钳到 128（n ≤ 2080768），C220 的 126 不受影响——由 kernel 侧 `assert(totalSubBlockNum <= SOFTMAX_LONG_MAX_SUB_BLOCK_NUM)` 强制（C220 上该界被 UB 界 127 隐含，C310 上同时覆盖无 sink 长行的同款缺口）；本算子入口 `attnSink=null` 不受影响，行长上界仍为 127 子块 / 2064512；
- **attnSink 的 numel 契约在 host 侧强制（issue #52）**：sink 张量契约为一维 `[nHeads]` fp32（每头一个偏置，`csrc/kernels/cxa.h` 顶部注释）；kernel 侧仅以 `attnSink != nullptr` 判定 sink 存在与否并按 `*(attnSink + headIdx)` 裸 GM 解引用（headIdx ∈ [0, nHeads)，`__inout_pipe__(S)` 隐式同步由相邻显式 V_S/S_V 事件对取代）逐头读取，host 侧 `XliteOpCXA` / `XliteOpFlashCXA`（`csrc/op.cpp` 的 `NormalizeAttnSink`）在 launch 前统一校验——numel == 0 归一化为空张量（kernel 走无 sink 路径）、0 < numel < nHeads 抛 RuntimeError（报错含期望/实际 numel），杜绝"指针非空但长度不足"的 GM 越界读被静默折进 softmax 分母；契约用例（短 sink 拒绝 + 空 sink 归一化）见 `tests/kernels/test_cxa.py` 的 sink numel 契约段；
- `temp`（常规）/`calcDst`（长行）是 `ReduceMaxV2`/`ReduceSumV2` 的部分和暂存，按 repeat 数约减半定宽。

## AscendC 迁移说明（路线 A）

`softmax_attn_aiv.h` 三个实现函数（`RunAivSoftmaxPingPong` / `RunAivSoftmaxUpdate` / `RunAivSoftmaxLong`）已从 CCE 内联 API 迁移到 AscendC 官方 API（**路线 A：保结构换 API**），与 add/hc_act/quant_cache_c8/compressor 等同族样板。函数骨架、UB 字节布局、ping-pong/事件编排、`#else` 空桩与全部公开签名逐字节不动（守卫当时为 `__DAV_C220_VEC__`，后随 DAV 双架构化扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__`）；本文件无 `KERNEL_TASK_TYPE_DEFAULT`/`block_idx` 使用，纯 AIV（被 flash_attention/cxa/mla_v2/flash_cxa/flash_mla_v2 五个 `MIX_AIC_1_2` TU 以 VEC 通道内联复用时无核索引语义差异）。

### 迁移方式（`csrc/kernels/softmax_attn_aiv.h`）

- **UB 绑定**：保留全部 `__ubuf__` 裸指针与指针算术，经共享 helper `KmUbView`（后继的 raw-pointer 迁移已把该 helper 定型为 `UbView`/`GmView`，`csrc/kernels/kernel_macro.h` 的 `UbView`/`GmView`，旧名 KmUbView 已废）按需生成同址视图：`UbView(__ubuf__ T*, numel)` 以 `(TPosition::VECCALC, 地址, 段容量)` 构造同址 LocalTensor，`GmView(__gm__ T*)` 对称地把裸 GM 指针包成 GlobalTensor；ping-pong 对与多 dtype 同址视图（`temp` float/u32、`inTopK` Dtype/u16、`indices` int32/u32、`topkMask` u8/u16/u64）沿用 embed/quant_cache_c8 先例；计划内视图（plan-bound views）每次调用构建一次，乒乓窗口（in/out/maxOut/sumOut/indices）保持裸 `__ubuf__` 指针数组、在使用点重新建视图——存进运行期索引数组的 LocalTensor 会把位置变成运行期加载，重新激活 --cce-auto-sync 围绕每次索引调用（后续 auto-sync 修复的处置）；
- **保留面**：`ReduceMaxV2`/`ReduceSumV2`/`ReduceMax`/`ReduceSum`（kernel_macro.h 树归约，LocalTensor 签名、不自管掩码）按原样保留（dav_c310 长内核 useV2 层的升精度/归约/归一化其后改由 VF 链承担，见上文长行路径；helper 仍在 C220 链与 3510 的回退/块 0 重算/尾行和路径使用）；topK scatter 循环的裸 `__ubuf__` 标量读写保留在 dav_c220 分支（其 16-bit 对读在奇 `swaSegWidth` 时位于 2 mod 4 字节偏移，无法表达为任何 dtype 的元素偏移视图；且整块为 S 管线标量代码非向量 API），dav_c310/A5 分支其后已替换为 `Scatter` 位图散射（见上文复用扩展）；
- **掩码处理**：三个 kernel 入口的 `set_mask_norm(); set_vector_mask(-1,-1);` 按判据保守保留（Level-0/Gather 只写掩码值不切模式，保留的 CEE 归约 helper 依赖全掩码态）；`SetMask`/`SetMaskFromHighBit`/`SetMaskRange` + `vector_dup` + 恢复行的 SWA 窗口掩码与尾零序列逐点内联为 Level-0 位掩码 `Duplicate`（dst 保持在 repeat 对齐基址、lane 由 `mask[2]` 位样选择——折叠成 count 形态会把 dst 移到非 32B 对齐地址，topk 实证会 507015），掩码后的 `set_vector_mask(-1,-1)` 恢复行全部保留；vgather 循环内 `set_vector_mask(mask1, mask0)` + `vgather` 整体替换为 `Gather` Level-0 `mask[]` 形态（元素序 `{lo, hi}` = `{mask0, mask1}`），循环后恢复行保留；
- **count 包络**：全掩码 repeat 型指令（`vconv`/`vmuls`/`vexp`/`vadd`/`vector_dup` 等）现为 Level-0 `isSetMask=false` 调用——入口 `set_mask_norm(); set_vector_mask(-1,-1);` 一次性 pin 全窗 mask 寄存器，各调用直接读 pin 值，不再逐调用发射 set_mask_count/动态 `set_vector_mask`/全窗恢复序列（count 形态的掩码发射已消除）；repeat 计数语义不变（count = repeat × 每 repeat 元素数，fp32/int32=64、fp16/bf16/int16=128），尾部 lane 的 UB 残留刷新行为与迁移前一致；
- **广播操作数**：`src1BlkStride=0`/`src1RepStride=0` 的 `vsub`/`vadd`/`vmul`/`vdiv`（vbrcb 广播块做除数/被减数）逐参平移为 Level-0 `BinaryRepeatParams(1, 1, 0, 8, 8, 0)`，不可折叠 Level-2；
- **搬运**：GM↔UB 搬运直调共享 helper `CopyGmToUbufAligned`/`CopyUbufToGmAligned`（r11 收口；helper 内 32B 整倍数走元素计数 `DataCopy`、否则字节粒度 `DataCopyPad(DataCopyExtParams(1, bytes, 0, 0, 0))`，GM→UB 方向显式传 `DataCopyPadExtParams<T>()`，默认全 0 等价原 align 原语的零填充实参）；4 字节 fp32 标量存取 float 绑定编译期落 b32 原语（原 helper 按 4B 偶数字节走 b16）——同字节不同原语，quant_cache_c8 备案先例；`copy_ubuf_to_ubuf` 多 burst 字段直接填 `DataCopyParams`；
- **标量读写**：UB 标量读（minIdx/maxIdx/newSumScalar/curMaxVal/totalMaxVal/topkMask 位图字）现为 `*(reinterpret_cast<__ubuf__ T*>(tensor.GetPhyAddr()))` 裸读（代码注释 "Raw UB deref"）——`GetValue` 的 `__inout_pipe__(S)` 隐式逐读同步被相邻的显式 `V_S`/`S_V` 事件配对取代（顺序由此保证）；GM 读（`sinkLt.SetValue(0, *(attnSink + headIdx))`）同为裸 GM 解引用——GetValue 的隐式同步由相邻显式 `V_S`/`S_V` 事件对取代；
- **dtype 转换**：升/降精度直调共享 helper `ConvertInput`/`ConvertOutput`（r11 收口；升精度统一 CAST_NONE，降精度 helper 内按 dtype 分派 fp16:CAST_NONE / bf16:CAST_RINT，dav_c220 上同为 round-to-nearest-even）；dav_c310 长内核 useV2 层的升/降精度其后改由 VF 链的 `Reg::Cast`（`SMX_VF_WIDEN_TO_F32`/`SMX_VF_NARROW_TO_DT`）承担，见上文长行路径。

### 验证（迁移时点，NPU 7，CANN 9.1.0）

- `tests/kernels/test_softmax.py`（fp16/bf16 × pingpong 5 行长 + long 12 行长至 2064512，共 34 场景）：迁移前后逐行一致，全部通过；
- 组合冒烟（已迁 softmax_attn_aiv + CCE wrapper）：`tests/kernels/test_attention.py` 156 场景、`tests/kernels/test_cxa.py` 236 场景（覆盖 attnSink/SWA 掩码窗/topK gather-scatter/compressRatio 及 MIX_AIC_1_2 VEC 通道内联复用）迁移前后日志逐行一致，全部通过。
