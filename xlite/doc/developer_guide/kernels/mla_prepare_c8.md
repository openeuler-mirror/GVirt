# mla_prepare_c8

## 功能概述

SFA-C8 模式下 MLA 前置准备的融合算子（单 AIV kernel，`csrc/kernels/mla_prepare_c8.h` 的 `mla_prepare_c8` 模板函数）。对 `attnQkvc = [q_lora | kv_lora | pe]` 逐 token 完成四件事：

1. **q_lora 段 RMSNorm**：复用 `norm<Dtype>` 子函数（仍在 `csrc/kernels/norm.h`，输出 `attnNormQc`，并通过 `nextCoreOffset` 返回核偏移接力值）；
2. **kv_lora 段 RMSNorm(+bias)**：在 kernel 主体内按 fp32 精度计算（`Mul` 平方 → `Muls` 缩放 → `reduce_sum` → `Adds`/`Sqrt` → `duplicate_item` → `Div`），可选乘加 `kvNorm`/`kvNormBias`，结果经 `Cast` 落回 BF16 存 `normalized` 缓冲；`attnNormKvc` 非空时按行写出；
3. **pe 段 complex RoPE**：fp32 精度偶/奇分量分离（按架构分叉：dav_c220 走 `KmGatherMask`（裸 `vreducev2`）、dav_c310 走 `KmGatherMaskDintlv`（DINTLV 解交织），见迁移说明）、乘 `cos`/`sin` 重组，结果 `Cast` 成 BF16 存入打包行 pe 槽位；
4. **kv_lora 段分组量化写缓存**：逐 128 维组调用共享 helper `mla_cache_c8_quant`（见 [mla_cache_c8](mla_cache_c8.md)），INT8 K、BF16 PE、FP32 scale 按 slot 一次性写出。

`attnQkvc` 整体只读；`slot=-1` 的 token 跳过 cache 写入与 RoPE，但 `attnNormKvc` 非空时仍写出 norm 结果。浮点（非 C8）路径见 [mla_prepare](mla_prepare.md)。

## 输入输出参数

host 入口 `XliteOpMlaPrepare`（`csrc/op.cpp`）在 `kCache.dtype == INT8` 时启动 `aclrtlaunch_mla_prepare_c8_bfloat16_t`；Python 侧经 `MlaPrepare` 绑定（`csrc/_C.cpp`），可选末参 `k_scale_cache`。kernel 签名：

```cpp
mla_prepare_c8_bfloat16_t(attnQkvc, qNorm, qNormBias, attnNormQc, kvNorm, kvNormBias,
                          attnNormKvc, freqs, position, cache, peCache, scaleCache, slots,
                          tokens, qLoraRank, latentDim, ropeDim, normEps, tpSize)
```

记 `totalDim = qLoraRank + latentDim + ropeDim`，`groupNum = latentDim / 128`：

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| attnQkvc | 输入 | `[tokens, totalDim]` | BF16 | mlaQKVA 输出；只读不写回 |
| qNorm / qNormBias | 输入 | `[qLoraRank]` | BF16 | q_lora 段 RMSNorm 权重/偏置（norm 子函数消费） |
| attnNormQc | 输出 | `[tokens, qLoraRank]` | BF16 | q_lora 段 norm 结果（norm 子函数写出） |
| kvNorm / kvNormBias | 输入 | `[latentDim]` | BF16 | kv_lora 段权重/偏置；空张量跳过对应乘加 |
| attnNormKvc | 输出 | `[tokens, latentDim]` | BF16 | 可选（numel=0 时 host 传 nullptr，仅 UB 内量化不再写出） |
| freqs | 输入 | `[maxSeqLen, ropeDim]`（interleaved cos/sin 视图） | FP32 | 预计算旋转相位，按 `position` 行取 |
| position | 输入 | `[tokens]` | INT64 | 每 token 的旋转位置；二维(mrope)布局仅消费第一行（host 打印一次性警告） |
| cache | 输出 | `[numBlocks, blockSize, 1, latentDim]` | INT8 | 分组量化后的 latent K |
| peCache | 输出 | `[numBlocks, blockSize, 1, ropeDim]` | BF16 | RoPE 后的 PE |
| scaleCache | 输出 | `[numBlocks, blockSize, 1, groupNum]` | FP32 | 分组量化 scale |
| slots | 输入 | `[tokens]` | INT32 | 目标 cache slot（物理块×blockSize+块内偏移）；`-1` 跳过 |
| tokens / qLoraRank / latentDim / ropeDim | 标量 | — | uint32 | token 数与三段宽度 |
| normEps / tpSize | 标量 | — | float / uint32 | RMSNorm epsilon / 张量并行度（tpSize 透传给 norm 子函数） |

host 侧 SFA-C8 校验（`csrc/op.cpp` 的 `XliteOpMlaPrepare`，关键字 `unsupported SFA-C8 configuration`）：`attnQkvc` 为 BF16、`kvLoraRank % 128 == 0`、`ropeHeadDim * 2` 按 32B 对齐（即 `ropeDim` 为正的 16 倍数）、`slots` INT32、三路缓存连续且容量匹配；`tokens == 0` 直接返回。launch 前另按钉死的容量包络（`MLA_PREPARE_C8_MAX_LATENT_DIM` / `MLA_C8_MAX_ROPE_DIM`，见下文容量契约）对 `(latentDim, ropeDim)` 做越界 fail fast（issue #46）。

## 支持的数据类型

输入/norm/量化前结果 BF16，cache INT8，scale FP32。仅实例化 `csrc/kernels/mla_prepare_c8_bfloat16_t.cpp`（kernel 符号 `mla_prepare_c8_bfloat16_t`）。kernel 整体在 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫下（C220/C310 向量核），其余平台为空实现（`MLA_PREPARE_C8_FUNC_DEFINE` 宏 `#else` 分支）。

## 实现原理

Q 阶段直接调用 `norm<Dtype>`（与浮点路径共用，norm_dim=qLoraRank、inStep=totalDim）；其 `nextCoreOffset` 回填 `coreOffset`，后续任务分配自 `first = (block_idx + block_num - coreOffset) % block_num` 起按 grid-stride 错开（核偏移接力，见 [mla_prepare](mla_prepare.md)）。

KV/RoPE/量化主体为双缓冲流水：每核循环 `row = first + task * block_num`，计算当前 token 时预取下一 token 的输入行与 freqs 行（事件 `EVENT_ID2 + next`），MTE3 写回完成后才允许 MTE2 复用对应缓冲（事件 `EVENT_ID4 + curr`，入口先对各缓冲预置 MTE3 完成旗标）。单 token 计算流程：

- **KV RMSNorm**（`slot >= 0 || attnNormKvc` 时）：行升 fp32（`Cast`，repeat 包络 = latentDim）→ 平方/均值/求和/加 eps/开方（`Mul`/`Muls` + norm.h 的 `reduce_sum` + `SetMask(1)` 钉住 lane-0 窗口的 `Adds`/`Sqrt`）→ `duplicate_item` 广播 → `Div` 除回 → 可选 `Mul`/`Add` 权重偏置 → `Cast` 落 BF16（bf16 用 `CAST_RINT`，与 norm.h 的 BF16 边界一致）。
- **RoPE**（`slot >= 0` 时）：pe 段升 fp32（`Cast`，包络 = `ropeRepeat * 64`——`ropeDim` 可不为 64 的倍数，如 144/32，包络覆盖余数 lane）→ 偶/奇分量与 cos/sin 分离（`KmGatherMask`/`KmGatherMaskDintlv` 按架构分叉）→ 4 组乘法与减/加（`ropeDim/2 ≤ 64` 时以 `SetMask(ropeDim/2)` 钉住 lane 窗口的 Level-0 调用完成，更宽窗口保留 Level-2 count 形态）→ `Cast` 落 BF16 写打包行 pe 槽（`ropeDim ≤ 64` 或 `ropeDim % 64 == 0` 时钉 `[0, ropeDim)` 位窗，否则保留 count 形态）。
- **分组量化**：逐组升 fp32 → `mla_cache_c8_quant`（共享 helper，`LocalTensor` 签名）→ `vconv_f322f16o`/`vconv_f162s8r` 对应的 `Cast(ODD)`/`Cast(RINT)` 两段落量化，写入打包行 latent 槽。

写回阶段：`attnNormKvc` 非空时 `DataCopy` 写 norm 行；`slot >= 0` 时 INT8 K（`DataCopy`，latentDim 恒 32B 整倍）、BF16 PE（`DataCopy`，host 保证 32B 整倍）、FP32 scale（`DataCopyPad` 字节粒度，`groupNum * 4` 可能不足 32B）按同一 slot 写出，随后置 MTE3→MTE2 旗标放行缓冲复用；循环尾部等待两套缓冲的写回旗标。

UB 使用双缓冲 + 标量暂存（见下表），`512/64` 配置下每核共 17.25 KiB；`assert(off <= UB_SIZE - UB_GATHERMASK_GUARD)` 收口（GatherMask src0 窗口的顶部保护带，见 `csrc/kernels/kernel_macro.h`）。`x` 缓冲复用为 KV norm 的 fp32 行与 RoPE 的 fp32 行，取两者包络的最大值。

### 片上缓冲分配与占用汇总(AIV UB)

Q 阶段复用 `norm` 布局（见 [mla_prepare](mla_prepare.md) 的阶段 1 表，qLoraRank=2048 时 48 KiB 为峰值）；下表为 KV/RoPE/量化阶段布局（与 Q 阶段串行复用同一 UB）。dtype 记法：`Dtype=bfloat16_t`(2B)，典型配置 `latentDim=512、ropeDim=64`（`tests/kernels/test_mla_cache_c8.py` 的 `check_prepare` 默认），`groupSize=128、groupNum=4`，打包行 `cacheBytes = latentDim + 2*ropeDim + 4*groupNum = 656` B。乒乓段（inputs/normalized/packed/trig）与 rope/amax/factor/half 段按 256B（`VECTOR_REPEAT_BYTESIZE`）取整；`x`/`tmp`/`weightUb`/`biasUb` 取 latentDim×4（host 强制 `latentDim%128==0`，天然 512B 对齐）。

| 变量 | shape(每套) | dtype | 乒乓套数 | 单套大小 | 占用(B) |
|---|---|---|---|---|---|
| `inputs` | `(latentDim+ropeDim,)`=(576,) | Dtype | 2(事件2/3) | `ROUND_UP((latentDim+ropeDim)*2,256)` | 2560 |
| `normalized` | `(latentDim,)`=(512,) | Dtype | 2 | `ROUND_UP(latentDim*2,256)` | 2048 |
| `packed` | 656 B 混合行(INT8 latent\|BF16 PE\|FP32 scale;`pe`/`scale` 绑行内槽) | int8 视图 | 2(事件4/5) | `ROUND_UP(cacheBytes,256)` | 1536 |
| `trig` | `(ropeDim,)` | float | 2(事件2/3) | `ROUND_UP(ropeDim*4,256)` | 512 |
| `x`(视图 `xUb`) | `(latentDim,)`(兼 RoPE fp32 行) | float | 1 | `MAX(latentDim*4, ROUND_UP(ropeDim*4,256))` | 2048 |
| `tmp`(视图 `tmpUb`) / `weightUb` / `biasUb` | `(latentDim,)` | float | 各 1 | `latentDim*4` | 6144 |
| `rope[8]` | `(ropeDim,)` | float | 8 | `ROUND_UP(ropeDim*4,256)` | 2048 |
| `amaxUb` / `factorUb` | 1 个 256B repeat | float | 各 1 | `VECTOR_REPEAT_BYTESIZE` | 512 |
| `halfUb` | `(groupSize,)`=(128,) | half | 1 | `groupSize*2` | 256 |
| **合计** | | | | | **17664** |

要点：`tmp`/`weightUb`/`biasUb` 三条 fp32 行随 latentDim 线性（12 B/维），是 C8 Prepare「受 UB 容量限制」的主要来源；`weightUb`/`biasUb` 载入缓冲与 token 输入缓冲 `inputs[0]/[1]` 复用（KV 权重先搬入再升精度，V→MTE2 旗标放行后转作 token 行）。乒乓段（inputs/normalized/packed/trig）与 `rope[8]`、`x`、`tmp` 均为 `__ubuf__` 裸指针（运行期下标的 tensor 数组会洗掉编译期 position、激活 auto-sync，27c112ff），使用点经 `UbView` 钉常量 position 视图；`weightUb`/`biasUb`/`amaxUb`/`factorUb`/`halfUb` 仍为 `LocalTensor` 三参构造绑定。

- **UB 容量契约改为编译期钉死的矩形包络（issue #46）**：kernel 侧 `assert(off <= UB_SIZE - UB_GATHERMASK_GUARD)` 在 release（NDEBUG）构建下为空操作，超大 `(latentDim, ropeDim)` 的 UB 溢出原本只能落硬件报错兜底。现支持面钉死为 `csrc/kernels/kernel_param.h` 的 `MLA_PREPARE_C8_MAX_LATENT_DIM`（6784）/ `MLA_C8_MAX_ROPE_DIM`（256，与 `mla_cache_c8` 共用）：`csrc/kernels/mla_prepare_c8.h` 的 static_assert 在编译期按上表逐段复算包络角落 `(6784, 256)` 的布局（190208B ≤ 192512B = `UB_SIZE - UB_GATHERMASK_GUARD`，随架构各验一次、C220 的 192KB UB 为约束侧），host 侧 `XliteOpMlaPrepare`（`csrc/op.cpp`）只对两常量做简单的逐维越界判断、与算子布局零耦合，报错含钉住的上限与 issue #46 指引。两维独立设界（矩形）而非联合字节预算是解耦的代价：`ropeDim=32` 下逐字节布局最宽可到 7168（191232B），包络改按 `ropeDim≤256` 的角落取 6784。契约用例见 `tests/kernels/test_mla_cache_c8.py` 的 UB 容量段。

## AscendC 迁移说明（路线 A：保结构换 API）

`csrc/kernels/mla_prepare_c8.h` 已由 CCE 内联 API 迁移到 AscendC 官方 API：保留原函数骨架、UB 字节偏移布局（占用表不变）、`SetFlag`/`WaitFlag` 手工流水编排、`MLA_PREPARE_C8_FUNC_DEFINE` 入口宏（`#else` 空桩不变，launch stub `aclrtlaunch_mla_prepare_c8_bfloat16_t` 签名不变），只逐条替换 CCE 调用；迁移时守卫为 `__DAV_C220_VEC__`，现扩展为 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构形式。本算子特有的处理：

| 迁移点 | AscendC 处理 |
|---|---|
| `norm<Dtype>` 子函数调用与 `coreOffset` 接力 | 原样保留（norm.h 归后续轮次；其入口/出口自管 mask 与 atomic 状态；norm 返回后 kernel 主体另钉一次入口全位掩码，供后续 Level-0 `isSetMask=false` 调用读取） |
| `vreducev2`（偶/奇分离原语） | 双架构分叉（`__DAV_C220_VEC__` / `__DAV_C310_VEC__`，掩码舞蹈与 (0, mask) 残留一并不再存在）：dav_c220 走 kernel_macro.h **`KmGatherMask`**（GatherMask deprecated 1:1 形态：wrapper 把 src1 显式同址绑定 src0——impl 直发裸 vreducev2、零掩码副作用，窗口取调用方 ambient（本组为入口钉住的全位掩码）；勿用 4 参形态的 +4KB 派生哑指针（507035 越界实证））；dav_c310 无 1:1 `GatherMaskImpl`、非弃用立即数形态会改写掩码寄存器并借用 UB 顶 32B tempBuf（自管 UB 布局的隐性预留），改走 Reg 层 **`vlds DIST_DINTLV_B32` 解交织**（kernel_macro.h 的 `KmGatherMaskDintlv`：一条 load 出偶/奇两流、零掩码指令/零 tempBuf/零残留，产出稠密前缀与 vreducev2 一致，下游乘加只读前 ropeDim/2） |
| norm.h 的 `reduce_sum` / `duplicate_item` | 原样保留裸指针调用（共享 helper 归 norm 轮次；两者在全位掩码下工作，`ReduceSum` 树归约自管掩码） |
| 共享 helper `mla_cache_c8_quant` | `LocalTensor` 形参（R6 AscendC 化、现已张量化签名；全宽段读调用方钉住的全位掩码，1-lane 标量链内部 `SetMask(1)`/`ResetMask` 自管窗口；量化公式按架构分叉——dav_c220 乘倒数形态、dav_c310 arch35 真除法形态，见 [mla_cache_c8](mla_cache_c8.md) 的量化公式小节） |
| `ConvertInput`（升精度 vconv） | `Cast(..., RoundMode::CAST_NONE, 包络)`；KV 行与权重用 `repeat*64`（host 强制 `latentDim%128==0`，包络=精确），RoPE 行用 `ropeRepeat*64`（`ropeDim` 可非 64 倍数，如 144/32，包络覆盖余数 lane——块取整写回依赖包络刷新的原则）；现为 Level-0 `isSetMask=false` 形态，读入口钉住的全位掩码 |
| `ConvertOutput`（降精度 vconv） | `Cast` 保留 `if constexpr` 分派：f16 用 `CAST_NONE`（dav_c220 的 f32→fp16 即 `vconv_f322f16`，可用）、bf16 用 `CAST_RINT`（`vconv_f322bf16r`）；分派非数值差异——`CAST_NONE`≡`CAST_RINT` 语义（有精度损失按 RINT，见 CANN RoundMode 文档），而是 dav_c220 无 f32→bf16 `CAST_NONE` 实现的实现缺口（设备实测：统一 CAST_NONE 失败、恢复分派通过）；norm 输出用全位掩码 repeat 包络，PE 输出在 `ropeDim ≤ 64` 或 `ropeDim % 64 == 0` 时钉 `[0, ropeDim)` 位窗、否则保留 count=`ropeDim` 形态 |
| `SetMask(1)` + repeat-1 `vadds`/`vsqrt` + 末尾掩码恢复 | `SetMask(1)` 钉一次 lane-0 窗口，`Adds`/`Sqrt` 以 Level-0 `isSetMask=false` 读窗口（单 lane 标量链），`ResetMask` 恢复全位掩码供 `duplicate_item` 读取 |
| `set_mask_count` + `set_vector_mask(0, ropeDim/2)` 包裹的 repeat-1 `vmul`/`vsub`/`vadd` | `ropeDim/2 ≤ 64`（单个低位寄存器可表达）时 `SetMask(ropeDim/2)` 钉位窗 + Level-0 `isSetMask=false` 的 `Mul`/`Sub`/`Add`（仅 [0, ropeDim/2) lane 参与）；更宽窗口位掩码无法表达，保留 Level-2 count 形态 |
| `vmul`/`vdiv`/`vadds`/`vsqrt`/`vconv_f322f16o`/`vconv_f162s8r` | `Mul`/`Div`/`Adds`/`Sqrt`/`Cast(ODD)`/`Cast(RINT)` 改 Level-0 `isSetMask=false`（读入口钉住的全位掩码），repeat 包络不变（f162s8 用 `groupSize`，包络=精确） |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned` | count 形态 `DataCopy`（latentDim/ropeDim*2/trig 恒 32B 整倍，原分派恒走块计数路径）；scale 写回字节粒度 → `DataCopyPad(..., DataCopyExtParams(1, groupNum*sizeof(float), 0, 0, 0))`（blockLen 字节语义，同 mla_cache_c8） |
| GM 标量读 `((__gm__ int32_t *)slots)[i]` / `((__gm__ int64_t *)position)[i]` | 保持 `__gm__` 裸指针成员 + 下标直读 `slotsGm[i]` / `positionGm[i]`（免 `GetValue` 的隐式 pipe 处理；空指针 GM 仅绑定不解引用，读取受 `if` 守卫） |
| UB 裸指针与 AscendC 视图双绑定 | 乒乓段 `inputs`/`normalized`/`packed`/`pe`/`scale`/`trig` 及 `rope[8]`、`x`、`tmp` 全部为 `__ubuf__` 裸指针成员（供 dav_c220 GatherMask 的 `UbView` 同址绑定、dav_c310 DINTLV 解交织的裸指针实参与 norm.h 裸指针 helper），使用点经 `UbView` 钉常量 position 视图（27c112ff auto-sync 修复；KmUbView 已更名 UbView）；`weightUb`/`biasUb`/`amaxUb`/`factorUb`/`halfUb` 仍为 `LocalTensor` 三参构造；GatherMask 的 4 个目的视图与 `x` 源视图在任务循环外一次构造（UbView 不进热循环）；打包行内部 `pe`（+latentDim）与 `scale`（+scaleOffset）按槽位偏移绑定 |
| `GetBlockIdx()` / `GetBlockNum()` | CANN 内建 `block_idx` / `block_num`（int64_t，语义不变） |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::...>`（MTE2_V/V_MTE2/MTE3_MTE2/V_MTE3/V_S，设置侧-等待侧与 CCE 参数序一致）/ `PipeBarrier<PIPE_V>()`，编排逐条平移 |

计数语义：全位掩码 repeat 包络保持原值（KV 侧包络=精确，RoPE 升精度侧包络可能大于 ropeDim——与迁移前的 repeat 取整行为一致，超出部分被后续 lane 窗口截断，不产生可见差异）；窗口类调用（标量链、RoPE 乘加、PE 落 BF16）在位掩码可表达时改为 pin 一次窗口的 Level-0 `isSetMask=false` 形态，其余保留 Level-2 count 形态；写回路径恒为字节精确。迁移前后 GM 字节逐位一致。

验证：`tests/kernels/test_mla_cache_c8.py` 的 `check_prepare` 10 个场景（tokens∈{1,17,129}×dims{512/64、128/32、256/64、384/64、512/128、128/144}、eps/bias 变体 + UB 包络角落 `(6784, 256)` 契约用例；rope_dim=64 时以非 C8 `mla_prepare` 作参考（1 次浮点调用）、其余 dims 用 rmsnorm_with_bias + 手工 RoPE 作参考（2 次 `rmsnorm_with_bias`），每场景 2 次 C8 launch（q/k 对照与清零 cache 复写各一次，两次均传 int8 的 `cache[0]` 走 C8 分支），q/k norm 输出逐位对照）+ `tests/kernels/test_mla_prepare.py` 6 个场景（浮点路径回归，验证共享 norm 子函数无扰动）迁移前基线与迁移后均 PASS（NPU 实测；cache 断言 `rtol=0, atol=0` 逐位比对；日志 `agent_log_scripts/ascendc_migration/mla_prepare_c8/test_baseline_*.log` / `test_after_*.log`，测试结果行逐行一致）；d93a39cf arch35 公式对齐后 A5（dav_c310）与 910B 均全场景 PASS。

### 预存在特性（迁移前后行为一致，未顺手修，备案）

- `ropeDim` 非 64 倍数时（如 32/144），RoPE 升精度包络会转换 `[ropeDim, ropeRepeat*64)` 的输入余数 lane，偶/奇解交织（`vreducev2`/DINTLV）也按包络读取；超出 `ropeDim` 的部分不进入输出（后续 lane 窗口截断），UB 内残留包络垃圾与迁移前一致；
- `attnNormKvc` 为空且 `slot=-1` 的 token 既不计算也不写回（仅消耗一个任务槽），与迁移前一致；
- `first` 任务分配依赖 `norm` 子函数回填的 `coreOffset`（token 数不足整轮时部分核空转 `first >= tokens` 提前返回），行为不变。
