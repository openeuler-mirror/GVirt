# rms_norm_sigmoid_gate

## 功能概述

单个 AIV kernel 一次完成 per-head RMSNorm 与逐元素 sigmoid 输出门控(KDA 输出后处理):

```text
out[t,h,d] = input[t,h,d]
             / sqrt(mean_d(input[t,h,d]^2) + eps)
             * weight[d] * sigmoid(gate[t,h,d])
```

一行(logical row)对应一个 (token, head) 对,行间(头间)无归约依赖;head 维内做 RMS 均值归一并乘共享 weight,再逐元素乘 sigmoid(gate)。无模式分支:按 `head_dim` 模板实例化(64/128/256),批大小分档只影响 tile 行数(见「分块与多 AIV 并行」)。它等价于 `norm`(RMSNorm)+ `sigmoid_gate_mul` 两次 launch 的融合,并消除整幅 normed 中间张量的 GM 往返;gate 广播、bias 与残差加不属于本算子(那是 `sigmoid_gate_mul` 的能力)。

## 输入输出参数

Python:`rms_norm_sigmoid_gate(rt, in_, gate, weight, out, head_dim, norm_eps=1e-6)`(`xlite/_C.pyi`,经 `csrc/_C.cpp` 的 `RmsNormSigmoidGate` 适配注册)。C++ host 封装:`csrc/op.cpp` 的 `XliteOpRmsNormSigmoidGate`。设备入口:`rms_norm_sigmoid_gate_<dtype>(input, gate, weight, output, rows, headDim, eps)`,其中 `rows = T*H`(uint64_t)。

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| in_ | 输入 | [T, H*D] | bfloat16_t / float16_t | 待归一化激活,稠密 ND |
| gate | 输入 | [T, H*D] | 同 in_ | 门控 logits,逐元素(无广播) |
| weight | 输入 | [D] | 同 in_ | RMSNorm 仿射权重,所有 (token, head) 行共享 |
| out | 输出 | [T, H*D] | 同 in_ | 结果;可与 in_ 精确别名(原位写入) |
| head_dim | 标量 | - | uint32_t | 每头维度,仅 64/128/256 |
| norm_eps | 标量 | - | float | RMSNorm eps,有限正数,缺省 1e-6 |

无 workspace 类参数,无需 GM workspace。host 侧约束(`csrc/op.cpp` 的 `XliteOpRmsNormSigmoidGate` 与 `csrc/_C.cpp` 的 `RmsNormSigmoidGate`):四个张量必须位于 runtime 的 NPU 且 contiguous、dtype 一致且同为 BF16/FP16;shape 校验 in/gate/out 同为 [T, H*D] 且 H*D 整除 head_dim、weight 恰为 [D];`head_dim` 非法、`norm_eps` 非有限或非正均抛异常;空批次(`rows == 0`)直接返回、不 launch kernel。输出可与输入精确别名(tile 输入先全部进 UB 再写回该 tile 输出),任意部分重叠视图不支持(host 不校验,属调用契约)。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|-------|-----------|-------------|
| bfloat16_t | `csrc/kernels/rms_norm_sigmoid_gate_bfloat16_t.cpp` | `rms_norm_sigmoid_gate_bfloat16_t` |
| float16_t | `csrc/kernels/rms_norm_sigmoid_gate_float16_t.cpp` | `rms_norm_sigmoid_gate_float16_t` |

模板形态 `<Dtype, HeadDim>`,由 `RMS_NORM_SIGMOID_GATE_FUNC_DEFINE` 按 `HeadDim ∈ {64, 128, 256}` 展开为每 dtype 三个设备入口,host 按 `headDim` 三路分发。架构守卫 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)`,其余架构由 `#else` 分支导出空桩。

## 实现原理

### 数据流与 UB 布局

入口 `rms_norm_sigmoid_gate<Dtype, HeadDim>`(`csrc/kernels/rms_norm_sigmoid_gate.h`)是纯 AIV 单 kernel、无 GM workspace。启动段:`SetAtomicNone`/`SetMaskNorm`/`SetVectorMask<uint8_t>(-1, -1)` 建立全窗掩码;`DataCopy` 一次载入 weight 到 `wIn` 并经 `MTE2_V` 事件对交接后 `Cast` 成 fp32 常驻 `w`(全 tile 复用);`Duplicate` 把分母缓冲 `stats` 整段清零;随后预释放两个输入槽(`V_MTE2` 事件 0/1)与两个输出槽(`MTE3_V` 事件 0/1)。

每个 tile 的数据流(全程 fp32 计算,仅出口降精度一次):

```text
GM(x tile)  --MTE2--> UB(xIn[slot])  --V: Cast(CAST_NONE)--> UB(x: fp32) \
GM(gate tile) --MTE2--> UB(gIn[slot]) --V: Cast(CAST_NONE)--> UB(g: fp32) /
--V: 平方折叠 + WholeReduceSum + Muls/Adds/Sqrt + Brcb + Div/Mul(归一化加权)
   + Muls/Exp/Adds/Div/Mul(sigmoid 门控)--> UB(x: fp32 结果)
--V: Cast(CAST_RINT)--> UB(out[slot]) --MTE3--> GM(out tile)
```

UB 全部缓冲由函数体首部的 constexpr 偏移链手工排布(不使用 TPipe/InitBuffer,各 `LocalTensor` 以 `TPosition::VECCALC` 直接按偏移构造):低地址区按槽交错排布六个 DMA 槽——slot0 为 `xIn0|gIn0|out0`(偏移 0/1/2 ×`dtypeBytes`)、slot1 为 `xIn1|gIn1|out1`(3/4/5 ×`dtypeBytes`);其后依次为三个 fp32 tile `x`/`g`/`tmp`(`x` 起点 `6*dtypeBytes`,`g`/`tmp` 之间各插入 `UB_BANK_CONFLICT_OFFSET` 垫片错开 bank group),以及尾部小缓冲 `w`/`stats`/`broadcast`/`wIn`;`static_assert(weightInOffset + HeadDim*sizeof(Dtype) <= UB_SIZE)` 编译期封顶。`x`/`g`/`tmp`/`w`/`stats`/`broadcast` 跨 tile 复用(`tmp` 先存平方和、后存 sigmoid 倒数分母的分子 1.0),只有六个 DMA 槽乒乓。

### 分块与多 AIV 并行

编译期 tile 行数 `tileRows = MIN(RMS_NORM_SIGMOID_GATE_TILE_ROWS, 4096 / HeadDim)`(`csrc/kernels/kernel_param.h` 的 `RMS_NORM_SIGMOID_GATE_TILE_ROWS=32`):D=64→32 行(2048 元素)、D=128→32 行(4096 元素)、D=256→16 行(4096 元素)。运行期按批大小分档选 `rowsPerTile`(host 与 kernel 两侧同一判定):`rows <= 256` 取 1 行(小 decode 批尽量铺满向量核)、`rows <= 768` 取 8 行、否则取 `tileRows`(长 prefill 批摊薄 DMA 与指令发射开销)。

grid 侧由 host(`csrc/op.cpp` 的 `XliteOpRmsNormSigmoidGate`)计算 `blocks = min(rt.aivNum, DIV_ROUND_UP(rows, rowsPerTile))` 后 launch;kernel 内循环为 grid-stride 认领:`first = block_idx * rowsPerTile` 起、按 `block_num * rowsPerTile` 步进,尾 tile 取 `countRows = MIN(rows - first, rowsPerTile)`。一行即一个 (token, head),tile 可跨 token 边界而不引入依赖;AIV 之间无共享状态,无 CrossCore/HCCL 跨核同步。

### 流水线同步

输入/输出各用两个 DMA 槽(slot = 迭代序号奇偶),形成 MTE2(tile i+1 装载)∥ V(tile i 计算)∥ MTE3(tile i-1 写回)的三级软件流水:

- `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + slot)`:MTE2 等该输入槽上一次的升精度读完成,防止覆写未读槽;启动段对两槽预 `SetFlag`。
- 装入后 `SetFlag`/`WaitFlag<HardEvent::MTE2_V>(EVENT_ID0)` 交接给 V(两 tile 共用 ID0,各管线流内有序,成对握手)。
- 升精度完成 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + slot)` 归还输入槽。
- `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + slot)`:V 等该输出槽上一次的写回完成,防止降精度覆写未存槽;启动段对两槽预 `SetFlag`。
- 降精度完成 `SetFlag<HardEvent::V_MTE3>(EVENT_ID0)` → `WaitFlag` 后 `DataCopy` 写回(两槽共用 ID0)→ `SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + slot)` 归还输出槽。
- 退出前 `WaitFlag<V_MTE2>(EVENT_ID0/1)`(MTE2 侧)与 `WaitFlag<MTE3_V>(EVENT_ID0/1)`(V 侧)收尾,保证两槽事件全部归位后 kernel 退出。

V 管线内部的依赖链(折叠、归约、广播、除法、门控)逐级显式 `PipeBarrier<PIPE_V>()`(共享缓冲跨指令读写,编译器不做依赖分析)。

### 关键指令与计算步骤

记 `rowStride = HeadDim / 8`(行距,32B 块单位)、`count = countRows * HeadDim`;`BinaryRepeatParams` 六字段序为 (dstBlkStride, src0BlkStride, src1BlkStride, dstRepStride, src0RepStride, src1RepStride):

1. 升精度:`Cast(x, xIn[slot], RoundMode::CAST_NONE, count)`、`Cast(g, gIn[slot], CAST_NONE, count)`——CAST_NONE 无舍入加宽。
2. 平方:`Mul(tmp, x, x, count)`。
3. **64-lane 折叠**:`for (col = 64; col < HeadDim; col += 64)` 逐段 `Add(tmp, tmp, tmp[col], fullMask, countRows, BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride))`——每 repeat 处理一行的前 64 lane,列段 `tmp[col]` 折入首段;D=64 时循环体为空。折叠后每行首 64 lane 即该行平方和。
4. **行归约**:`WholeReduceSum(stats, tmp, fullMask, countRows, 1, 1, rowStride)`——每 repeat 归约一行的 64 lane,结果逐行连续落 `stats[r]`。
5. 分母:`Muls(stats, stats, 1.0f/HeadDim, VECTOR_MAX_NUM_OF_FP32)` → `Adds(stats, stats, eps, ...)` → `Sqrt(stats, stats, ...)`(固定 64 元素包络,仅前 `countRows` 个有效)。
6. **分母广播**:`Brcb(broadcast, stats, DIV_ROUND_UP(countRows, 8), BrcbRepeatParams(1, 8))`——每 repeat 取 `stats` 的 8 行标量、各复制 8 份写入 `broadcast` 的 64 float 广播窗(`dstRepStride=8` 段间不重叠),每行分母占连续 8 个 float;避免逐行向量→标量 `GetValue` 往返。
7. **归一化**:`for (col = 0; col < HeadDim; col += 64)` 逐段 `Div(x[col], x[col], broadcast, fullMask, countRows, BinaryRepeatParams(1, 1, 0, rowStride, rowStride, 1))`——`src1BlkStride=0` 使每 32B 块都读 `broadcast` 该行的块 0(块内广播),`src1RepStride=1` 使逐行推进到该行自己的 8 份分母。
8. **仿射加权**:逐段 `Mul(x[col], x[col], w[col], fullMask, countRows, BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0))`——`src1RepStride=0` 使所有行复用同一段权重。
9. **sigmoid 门控**(全程 fp32,无 sigmoid 专用指令):`Muls(g, g, -1.0f, count)` → `Exp(g, g, count)` → `Adds(g, g, 1.0f, count)` 得 `1 + e^(-gate)`;`Duplicate(tmp, 1.0f, count)` 后 `Div(g, tmp, g, count)` 得 `sigmoid(gate) = 1/(1+e^(-gate))`;`Mul(x, x, g, count)` 融入归一化结果。
10. 出口:`WaitFlag<MTE3_V>` 后 `Cast(out[slot], x, RoundMode::CAST_RINT, count)` 一次降精度(C220 无 f32→bf16 CAST_NONE 实现,CAST_RINT 即就近舍入,f16/bf16 通用),写回 GM。

### 边界处理

- 尾 tile:`countRows` 取实际剩余行,所有搬运/计算按精确 `count`/`countRows` 执行。`HeadDim ∈ {64, 128, 256}` 恒为向量宽度 64 lane(fp32)的整数倍,行内无部分掩码需求(全窗 `fullMask` 即可);`count` 恒为 128B 的整数倍(每行 ≥128B),GM↔UB `DataCopy` 天然 32B 对齐,无需 `DataCopyPad`。
- 空批次:host 侧 `rows == 0` 直接返回,不 launch;dummy runtime 同样短路。
- 参数守卫:head_dim 非 64/128/256、shape 不匹配、weight 长度不符、dtype 混用、非 contiguous、CPU 张量、`norm_eps` 为 0/负/NaN 均在 host 侧抛异常(测试逐类覆盖);kernel 侧 `static_assert(HeadDim <= RMS_NORM_SIGMOID_GATE_MAX_HEAD_DIM)` 与 UB 容量断言在编译期封顶。
- 输出别名:仅支持与 input 精确同别名(tile 输入先全部进 UB 再写回);部分重叠视图未定义,host 不校验。

### 片上缓冲分配与占用汇总

本算子为纯 AIV 向量算子,仅占用 UB(不使用 L1/L0A/L0B/L0C,无 GM workspace)。全部缓冲在 `rms_norm_sigmoid_gate<Dtype, HeadDim>`(`csrc/kernels/rms_norm_sigmoid_gate.h` 函数体首部)以 constexpr 偏移链手工排布,自偏移 0 起按 `[xIn|gIn|out] × 2 槽`交错排布,其后为 `x`/垫片/`g`/垫片/`tmp` 三个 fp32 tile 与 `w`/`stats`/`broadcast`/`wIn` 小缓冲,`static_assert(weightInOffset + HeadDim*sizeof(Dtype) <= UB_SIZE)` 编译期封顶。硬件容量基准(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`):C220(NpuArch 2201)192KB=196608B;`__NPU_ARCH__ == 3510`(C310)248KB=253952B(256KB bank 总量保留 8KB 后的可用额度)。`UB_BANK_CONFLICT_OFFSET`(`csrc/kernels/kernel_macro.h`)在 C220 为 256B、3510 为 0(其 bank group 行宽已等于 `VECTOR_REPEAT_BYTESIZE`),即表中两段 256B 垫片仅在 C220 存在。

dtype 记法:模板实参 `Dtype` 为 in/gate/weight/out 元素类型,fp16/bf16 两个实例均为 2B——UB 布局与 dtype 无关,两 dtype 实例占用完全相同;布局差异仅来自模板参数 `HeadDim`。下表按 C220(垫片 256B)计,`tileRows`/`elements` 随 `HeadDim` 取值:D=64→tileRows=32(elements=2048)、D=128→32(4096)、D=256→16(4096)。

**AIV UB(预算 `UB_SIZE=192KB`;每 AIV 一份;两 dtype 实例占用相同)**

| 变量 | shape(每份) | dtype | 乒乓个数(事件族) | 单份大小 | D=64 占用(B) | D=128 占用(B) | D=256 占用(B) |
|---|---|---|---|---|---|---|---|
| `xIn[2]` | `(tileRows, HeadDim)` | Dtype | 2(V_MTE2 事件0/1) | `tileRows*HeadDim*2` | 8192 | 16384 | 16384 |
| `gIn[2]` | `(tileRows, HeadDim)` | Dtype | 2(V_MTE2 事件0/1) | 同上 | 8192 | 16384 | 16384 |
| `out[2]` | `(tileRows, HeadDim)` | Dtype | 2(MTE3_V 事件0/1) | 同上 | 8192 | 16384 | 16384 |
| `x` | `(tileRows, HeadDim)` | float | 1(跨 tile 复用) | `tileRows*HeadDim*4` | 8192 | 16384 | 16384 |
| 垫片 | - | - | - | `UB_BANK_CONFLICT_OFFSET` | 256 | 256 | 256 |
| `g` | `(tileRows, HeadDim)` | float | 1(跨 tile 复用) | 同 `x` | 8192 | 16384 | 16384 |
| 垫片 | - | - | - | 同上 | 256 | 256 | 256 |
| `tmp` | `(tileRows, HeadDim)` | float | 1(跨 tile 复用) | 同 `x` | 8192 | 16384 | 16384 |
| `w` | `(HeadDim,)` | float | 1(启动段一次载入) | `HeadDim*4` | 256 | 512 | 1024 |
| `stats` | `(64,)`(`VECTOR_MAX_NUM_OF_FP32`) | float | 1(启动段清零) | `VECTOR_REPEAT_BYTESIZE`(256B 槽) | 256 | 256 | 256 |
| `broadcast` | `(tileRows*8,)` | float | 1(每 tile 重写) | `tileRows*BLOCK_SIZE` | 1024 | 1024 | 512 |
| `wIn` | `(HeadDim,)` | Dtype | 1(启动段一次载入) | `HeadDim*2` | 128 | 256 | 512 |
| **合计** | | | | | **51328** | **100864** | **101120** |

3510/C310 上垫片为 0,三档合计相应各减 512B:50816 / 100352 / 100608 B。

**占用汇总**(各配置占用 vs 硬件容量;字节数):

| 存储级/配置 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB,C220,D=64 | 192 KB(196608 B) | 51328 | 26.1% |
| UB,C220,D=128(实测记录采用的配置) | 192 KB | 100864 | 51.3% |
| UB,C220,D=256 | 192 KB | 101120 | 51.4% |
| UB,C310(3510),D=64 | 248 KB(253952 B) | 50816 | 20.0% |
| UB,C310(3510),D=128 | 248 KB | 100352 | 39.5% |
| UB,C310(3510),D=256 | 248 KB | 100608 | 39.6% |

要点:

- **六个 DMA 槽与三个 fp32 tile 是绝对大头**:D=128 时各 49152 B、合计 98304 B(占合计的 97.5%),小缓冲(`w`/`stats`/`broadcast`/`wIn`)与两段垫片合计仅 2560 B——「原始 dtype 装载 + fp32 全程计算」双份 tile 的直接代价。
- **容量守卫是编译期断言**:`static_assert(weightInOffset + HeadDim*sizeof(Dtype) <= UB_SIZE)` 按 `HeadDim` 模板逐一封顶;host 另校验 `headDim ∈ {64, 128, 256}`(`RMS_NORM_SIGMOID_GATE_MAX_HEAD_DIM=256`,见 `csrc/kernels/kernel_param.h`),二者共同构成该表的容量来源。
- C220 的两段 256B 垫片使 `g`/`tmp` 相对 `x` 错开 bank group 行(`UB_BANK_CONFLICT_OFFSET`),3510 上该常量为 0、无垫片。
- UB 布局与 dtype 无关(fp16/bf16 元素均 2B),两 dtype 实例占用完全相同;占用与 `rows` 无关——缓冲按 `tileRows` 上限预留,运行期 tile 只使用前 `countRows` 行。

## KDA 集成与计时边界

`XModel::ForwardAttnLinearKda`(`csrc/model.cpp`)在 KDA prefill 或 decode 核心(`XliteOpRecurrentGatedDeltaRuleKdaPrefillPaged`/`XliteOpRecurrentGatedDeltaRuleKdaPaged`)之后、输出投影(`ForwardLinear`)之前调用本算子。它替代独立的 RMSNorm 与 SigmoidGateMul 两次 launch,并消除整幅 `normed` 中间张量;既有通用算子保留原 API 与其余调用方。

激活尺寸为 S 字节时,输出后处理的逻辑 GM 流量从 5S 降为 3S(不含少量共享 weight);实际 HBM 流量取决于缓存。该后处理不在 ChunkKDA 算子基准范围内,其收益不得作为实测 TTFT 改进上报。旧二 kernel 路径会把 norm 中间输出降精度到 BF16/FP16,融合路径仅降精度一次,故对拍采用 FP32 oracle,不要求与旧结果逐位一致。

## 验证

正确性测试:`tests/kernels/test_rms_norm_sigmoid_gate.py`。覆盖两种 dtype、全部支持的 head_dim、空批次、decode/prefill 小批次、tile 尾部、输出前后 guard(哨兵值 -33333 的隔离存储切片)、原位输出、零输入、饱和门控(±30)与八类非法 host 参数(head_dim/shape/weight/dtype/stride/cpu 张量/eps/nan eps)。

性能工具:`tests/performance/benchmark_rms_norm_sigmoid_gate.py`。需提供同时包含 `norm`、`sigmoid_gate_mul` 与 `rms_norm_sigmoid_gate` 两种 dtype 变体的独立 AscendC 库。它以 FP32 CPU 计算对拍 96 组配置(2 dtype × 3 head_dim × 8 种 token/heads 形状 × 原位/非原位),并以同流 graph replay 计时对比新旧路径(正/反序各跑一轮);每个 graph 含 128 次调用以摊薄 host 提交与事件间隙,上报时间已除以 128。可选 `--native-source` 与 vLLM-Ascend 的融合输出后处理对拍。

```bash
python -m pytest -q tests/kernels/test_rms_norm_sigmoid_gate.py
python tests/performance/benchmark_rms_norm_sigmoid_gate.py \
  --library /path/to/librmsgate.so --vector-cores 40 --heads 8
```

## 实测记录(2026-12-04)

独立六 kernel 库在两卡 Ascend 910B4-1(CANN 9.2.1、torch/torch_npu 2.10)上编译。每卡通过 96 组 CPU FP32 参考配置与 6 组 graph replay 配置;变更的 host 算子与绑定函数另以 syntax-only 编译对照真实 XLite 声明、Torch/CANN 头文件与生成的 launcher 验证。定稿源码在全新目录重建并在两卡复检。完整 XLite 库、公开绑定 pytest 与模型 TTFT 未测试。

BF16、8 local heads、D=128;两卡 × 两种 graph 规模取中位数:

| Tokens | 旧二 kernel 路径(us) | 融合 kernel(us) | 加速比 |
| --- | --- | --- | --- |
| 4,096 | 126.29 | 31.86 | 3.96x |
| 8,192 | 241.07 | 60.57 | 3.98x |
| 16,384 | 515.28 | 118.31 | 4.36x |
| 65,536 | 2189.82 | 464.25 | 4.72x |

每轮计时 20 个样本、正/反路径序交替。每 graph 128 对比 256 次调用,融合路径耗时变化 ≤0.39%、旧路径 ≤1.00%。以上数字仅描述输出后处理。除消除中间 GM 往返外,融合 kernel 还把逐 head 的标量往返归约合并为批量归约。
