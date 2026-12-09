# recurrent_gated_delta_rule_paged

## 功能概述

grouped-head gated delta rule(线性注意力 / GDN)直接在 vLLM 原生 `[P, Hv, V, K]` 分页状态页上递推,无状态转置、私有 cache、workspace 分配或 host 同步:

- `recurrent_gated_delta_rule_paged`:每请求单 token(decode);
- `recurrent_gated_delta_rule_prefill_paged`:packed 变长请求(prefill),对 tile 内 token 顺序递推——**不是** FLA 的 chunk WY/矩阵乘算法,移除状态转换不意味着长 prompt prefill 更快。

旧 `recurrent_gated_delta_rule` 及其 dense/packed kernel 已删除。每个 token 对 value head `h`(读取 key head `h // (Hv/Hk)`)执行:

```text
S = exp(g) * S                  # log-space decay
Delta = beta * (v - S @ k)
S = S + Delta[:, None] * k[None, :]
out = S @ (q / sqrt(K))
```

Q/K 由调用者预先 L2 归一化,kernel 对 Q 施加 `1/sqrt(K)`。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| query / key | 输入 | `[T, Hk*K]` | FP32/FP16/BF16 | 连续;T=decode 的 batch 或 prefill 的总 token 数 |
| value / out | 输入 / 输出 | `[T, Hv*V]` | 同 query | 连续;out 原位写出 |
| beta | 输入 | `[T, Hv]` | 同 query | 连续 |
| g | 输入 | `[T, Hv]` | 同 query 或 **FP32** | log-space decay;FP32 时置 `gateFp32` |
| state | 输入输出 | `[P, Hv, V, K]` | 同 query 或 **FP32** | 内层连续,dim-0 可有页间 padding,支持 storage offset;FP32 时置 `stateFp32` |
| indices | 输入 | decode: `int32[B]` 或 2D 表;prefill: `int32[B]` 或 2D `[B,C]` | int32 | prefill 2D 只接受 `C == 1` 或 `C >= 5`,且行连续 stride `{C,1}`;`C >= 5` 时 col 0 是 SSM read/live page,cols `1..C-4` 是 snapshot target,token t 写 `1+(t-start)`,最终 token 在目标为 null 或越界时回写 col 0,col `C-3/C-2/C-1` 属 Conv。decode 1D 为解析页号;2D raw 表须配 `cached_lens` + `state_block_size` 且仅 `C <= 4`,`C >= 5` 禁止 `cached_lens` 并由 col 0 读取 SSM 页 |
| cached_lens(decode raw 表) | 输入 | `[B]` | int32 | 各请求已缓存长度 |
| starts / initial(prefill) | 输入 | 连续 `int32[B+1]` / `int32[B]` | int32 | 段边界 / 初态标志(initial=0 忽略原页从零状态开始,非零从当前页继续) |

decode 的 `cached_lens` raw-table 模式仅接受 `C <= 4`。`C >= 5` 按 hybrid MTP
widened-table 契约保留，decode binding 会拒绝它与 `cached_lens` 的组合；non-spec
SSM decode 省略 `cached_lens` 并读取已解析的第 0 列，不会从 cached length 推断
snapshot 列。MTP verify span 使用 Prefill 入口。

基础与 KDA widened prefill 的最终 token 在快照目标为空页 **或目标列超出
snapshot columns** 时回退写第 0 列；非 spec 行（仅第 1 列别名 live page）因此
对任意 span 长度都持久化最终状态。

约束(host `csrc/op.cpp` 的 `XliteOpRecurrentGatedDeltaRulePaged` 与 `RecurrentPrefillImpl`):Hk/Hv 为正且 Hk 整除 Hv;K 是 16 的倍数且不超过 128;V 是 64 的倍数且不超过 128(即 64 或 128);**prefill 另要求 `Hv <= XLITE_GDN_GATE_CAP = 4096`**(`csrc/gdn_metadata.h` 的 `XLITE_GDN_GATE_CAP`,门控行 UB 缓冲 `decayRow`/`betaRow` 各容纳 4096 个 FP32 元素)。state 页描述符要求 `shape[1..3] == (Hv, V, K)` 且 dim-0 步长不小于 `Hv*V*K`。

## 支持的数据类型

decode 与 prefill 各有 FP32/FP16/BF16 activation 实例:

| 入口 | 实例文件 |
|---|---|
| decode | `csrc/kernels/recurrent_gated_delta_rule_paged_{float,float16_t,bfloat16_t}.cpp` |
| prefill | `csrc/kernels/recurrent_gated_delta_rule_prefill_paged_{float,float16_t,bfloat16_t}.cpp` |

state 与 g 可独立为 FP32(由 `stateFp32` / `gateFp32` launch 标志选择);host 校验 `g.dtype ∈ {query.dtype, FP32}`、`state.dtype ∈ {query.dtype, FP32}`。

## 实现原理

实现在 `csrc/kernels/recurrent_gated_delta_rule_paged.h` 的 `RecurrentGatedDeltaRulePaged`(模板类,decode 入口 `Process` → `ProcessHead`,prefill 入口 `ProcessPrefill`)。全程 FP32 计算:FP16/BF16 输入经 `LoadVector`/`LoadState`(MTE2 + 类内 `ConvertInput`,即 `Cast` 升精度)进 UB,写出经 `ConvertOutput`(`Cast` 降精度;两 dtype 的舍入拼写语义同为就近偶——CANN RoundMode 文档,但 dav_c220 仅为 f32→f16 实现 CAST_NONE 拼写,f32→bf16 须用 CAST_RINT)降回原 dtype(`ioTmp`/`stateTmp` 中转)。

### 任务划分与 UB 状态驻留

- **decode**(`ProcessHead`):任务 = `batch × Hv`,AIV 按 `idx = GetBlockIdx(); idx < batch*vHeads; idx += GetBlockNum()` 轮转。每个任务顺序处理该 head 的 `vDim/64` 个 64 行 V tile。
- **prefill**(`ProcessPrefill`):任务 = `batch × Hv × (V/64)`,`task = GetBlockIdx(); task < batch*vHeads*tiles; task += GetBlockNum()` 三维展平(请求 / head / V tile)。state 的一个 64 行 tile 全程驻留 UB,token 递推完成后一次 `StoreState` 提交——Q/K 无需 repeat-interleave,SSM 无需 VK/KV 转置或全局临时状态。

每 64 行 tile 的 FP32 state 缓冲(`stateF`/`stateF2` 各 `64×128×4B`)按 K=128 上限分配;`K=128` 与 UB 容量校验由 `assert(off <= UB_SIZE)` 保证。

### DMA / 计算重叠

- **decode**:state tile 双缓冲乒乓(`EVENT_ID3/4`):计算第 `t` 个 tile 前 `LoadStateIssue` 预取第 `t+1` 块(`LoadStateFinish` 等待并按需转 FP32),当前块计算完立即 `StoreStateIssue` 异步写回 GM——写回入队后以同号 `SetFlag<HardEvent::MTE3_MTE2>` 报告缓冲空闲,下一次 `LoadStateIssue` 以 `WaitFlag<HardEvent::MTE3_MTE2>` 等 DMA 写完(循环前对两个 eid 预置该方向 `SetFlag`,循环后两条 `WaitFlag` 等末次写回;`FinishStore` 的 `EVENT_ID0` 排空只用于 `StoreVector`/`StoreState` 串行路径,不参与此乒乓)。
- **prefill**:
    - **门控批量预取**(`LoadGates`):每 `gateChunk = MIN(256, GATE_CAP/Hv)` 个 token 的 `exp(g)` 与 beta 一次成批搬入 UB 行 `decayRow`/`betaRow`(FP32,元素数 `n*Hv <= GATE_CAP`),避免逐 token 标量读 GM;
    - **q/k/v 乒乓预取**(`PrefetchIssue`/`PrefetchFinish`):FP16/BF16 经 `qStage/kStage/vStage` 中转,计算 token `i` 时预取 `i+1` 的三组输入,GM 加载与 V 计算重叠;每 token 的 64 行输出经 `StoreVector` 逐 token 写回;
    - state 单份驻留(`stateF`),仅段末一次提交。

### 核心向量步骤(单 token,`ProcessHead` / `ProcessPrefill` 内联)

1. `Muls` state 衰减 `S *= exp(g)`(整 tile 64×K 一次包络);
2. `MatVec`(Level-0 `Mul` + `ReduceRepeat<SUM>` 行归约,K=128 时折半 `Add` 再归约)得 `S@k`;
3. `Sub`/`Muls` 计算 `Delta = beta*(v - S@k)`(64 行逐元素);
4. `Brcb` 把每个 Delta 标量广播为 32B 块,Level-0 `Mul`+`Add` 外积更新 `S += Delta ⊗ k`(分离规避 A2 vmadd 广播冒险);
5. `MatVec(state, q/sqrt(K))` 得 64 行输出。

### 页语义与边界处理

initial 为零时忽略原页内容,从零状态开始;非零时从当前页继续。空段不改变页面。零或负页号输出零且不更新 state(vLLM 的 0 页为 null block,不解引用);有效正页号必须在页范围内,各请求的有效写入页不能重叠。decode raw-table 行的 `cached_lens <= 0` 视为 padding,不访问 state。所有 tensors 位于 Runtime 的 NPU;Python binding 同步,模型层 C++ launch 使用 Runtime stream 不额外同步。

### 片上缓冲分配与占用汇总(AIV UB)

`RecurrentGatedDeltaRulePaged::Init`(`csrc/kernels/recurrent_gated_delta_rule_paged.h`)从 UB 偏移 0 顺序排布全部缓冲,decode 与 prefill 两个入口共用同一布局,`assert(off <= UB_SIZE)` 是容量断言。布局对维度定长:计算/中转缓冲按 host 上限 K=128、64 行 V tile(V≤128)分配,门控行按 `GATE_CAP = XLITE_GDN_GATE_CAP = 4096`(`csrc/gdn_metadata.h` 的 `XLITE_GDN_GATE_CAP`)个 FP32 元素分配——占用与头数/K/V 的具体取值无关,任意合法配置(如 Hk=16、Hv=32、K=128、V=128 的 GDN 模型)占用相同。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`)。dtype 记法:模板 `Dtype` 为激活类型,FP32 路径 `<float>`、FP16/BF16 路径 `<half|bfloat16_t>`(2B,另增 fp16/bf16 转换暂存区);两路径同取上述定长布局,占用差异仅来自 dtype——FP32 路径下五个转换暂存区(`stateTmp`/`stateTmp2`/`qStage`/`kStage`/`vStage`)分配量为 0(`Init` 的 `std::is_same<Dtype, float>` 条件分支,指针与后继缓冲别名但从不使用),下表以 0 计入合计。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | FP32 占用(B) | FP16/BF16 占用(B) |
|---|---|---|---|---|---|---|
| `ioTmp` | 定长 512B 中转区(≤128 元素) | Dtype | 1(串行,事件 EVENT_ID0) | `512` B | 512 | 512 |
| `stateTmp`/`stateTmp2` | (64, 128) | Dtype | 2(事件 EVENT_ID3/4,decode 状态乒乓;prefill 仅用 `stateTmp` 兼作门控 gather 暂存) | `64*128*sizeof(Dtype)` B | 0 | 32768 |
| `qF`/`qF2` | kDim(≤128) | float | 2(事件 EVENT_ID0,prefill token 乒乓;decode 仅用 `qF`) | `512` B | 1024 | 1024 |
| `kF`/`kF2` | kDim(≤128) | float | 2(同上) | `512` B | 1024 | 1024 |
| `vF`/`vF2` | vDim(≤128) | float | 2(同上) | `512` B | 1024 | 1024 |
| `stateF`/`stateF2` | (64, 128) | float | 2(事件 EVENT_ID3/4,decode 状态乒乓;prefill 单份驻留 `stateF`) | `64*128*4` B | 65536 | 65536 |
| `product` | (64, 128) | float | 1 | `64*128*4` B | 32768 | 32768 |
| `delta` | 64(每 V 行一个标量) | float | 1 | `256` B | 256 | 256 |
| `outF` | vDim(≤128) | float | 1 | `512` B | 512 | 512 |
| `reduceTail` | 64 | float | 1 | `256` B | 256 | 256 |
| `deltaBlocks` | (64, 8)(每标量广播为 32B 块) | float | 1 | `64*32` B | 2048 | 2048 |
| `qStage` | kDim(≤128) | Dtype | 1(事件 EVENT_ID0,prefill 预取中转) | `128*sizeof(Dtype)` B | 0 | 256 |
| `kStage` | kDim(≤128) | Dtype | 1(同上) | `128*sizeof(Dtype)` B | 0 | 256 |
| `vStage` | 64 | Dtype | 1(同上) | `64*sizeof(Dtype)` B | 0 | 128 |
| `decayRow` | GATE_CAP | float | 1(prefill 批量门控行;decode 仅用首元素) | `GATE_CAP*4` B | 16384 | 16384 |
| `betaRow` | GATE_CAP | float | 1(同上) | `GATE_CAP*4` B | 16384 | 16384 |
| **合计** | | | | | **137728** | **171136** |

**占用汇总**(字节数):

| 存储级 | 硬件容量 | FP32 占用 | 占比 | FP16/BF16 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 block) | 192 KB | 137728 B | 70.1% | 171136 B | 87.0% |

要点:

- **UB 是唯一使用的存储级**(纯向量递推,无 cube),FP16/BF16 路径 87.0% 最紧:双份 64×128 FP32 state(`stateF`/`stateF2`,65536 B)+ `product`(32768 B)+ 双份 fp16 状态转换暂存(`stateTmp`/`stateTmp2`,32768 B)合计约 77%,是占用大头——这是 64 行 V tile + K=128 上限定长分配的直接结果,`assert(off <= UB_SIZE)` 即容量来源(源码注释"64 V rows keep even K=128 well below the A2 192 KiB UB limit"的落点);
- `decayRow`/`betaRow` 各 16384 B(GATE_CAP=4096 个 FP32 元素)是第二大头,支撑 prefill 的批量门控预取;host 侧 prefill 约束 `Hv <= XLITE_GDN_GATE_CAP`(见上文约束段)正来自这对行缓冲;
- FP32 路径省去全部转换暂存(比 FP16/BF16 少 33408 B,占 70.1%);FP16/BF16 增加 `stateTmp`×2 与 `qStage`/`kStage`/`vStage` 三段;
- decode 的状态乒乓(EVENT_ID3/4)与 prefill 的 token 乒乓(EVENT_ID0)共用这一静态布局,占用不随执行阶段与请求规模变化。

## KDA safe-gate 变体

KDA safe-gate 用同一骨架的变体入口（当前 GLM-5.3-Flash 使用）,复用页寻址、MatVec 归约与 64 行 V tile(`csrc/kernels/recurrent_gated_delta_rule_kda_paged.h` 的 `RecurrentGatedDeltaRuleKdaPaged`),差异对应 native `run_recurrent_kda` 契约:

- **beta 原始输入**:kernel 内 fp32 `sigmoid(b)`(native `beta_is_preprocessed=False`),不再要求调用者预处理;
- **safe_gate 按 K 行衰减**:gate 输入为原始 `[T, Hk*K]`(逐 K head 逐维),kernel 内 fp32 计算 `gate = lowerBound * sigmoid(exp(A_log[h]) * (g1 + dt_bias))`,按 K 行施加 log-decay(state 每 K 行一个 `exp(gate[k])` 广播 `vmul`),而非基础变体的每 head 标量 `g`;
- **A_log / dt_bias 参数**:`a_log` 为 FP32 `[Hk]`、`dt_bias` 为 FP32 `[Hk*K]`(host 校验,`csrc/op.cpp` 的 `XliteOpRecurrentGatedDeltaRuleKdaPaged`);
- **L2 归一化核内完成**:q/k 在 kernel 内做 `rstd = rsqrt(sum(x^2) + norm_eps)` 归一化(基础变体要求调用者预归一化),q 额外乘 `scale` 标量;
- **实现面已迁移 AscendC(路线 A)**:函数骨架、UB 布局(字节偏移逐字节一致)与事件编排保持不变,仅逐条调用替换——对齐拷贝直调共享 `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(张量签名),`convert_input` 升精度在掩码安全点直调共享 `ConvertInput`,`convert_output` 降精度保留内联逐 dtype `Cast` 分派(f16 `CAST_NONE`、bf16 `CAST_RINT`;两拼写语义同为就近偶,dav_c220 仅为 f32→f16 实现 CAST_NONE 拼写),行广播/跨步 `vmul`/`vadd`(src0/src1 stride=0 广播、行跨步 repStride)→ Level-0 `Mul`/`Add` 携带 `mask[]`(逐调用写入同一掩码寄存器值,尾部 `set_vector_mask` 恢复随每调用自管而删除),repeat=1 连续型 `SetMask` 窗口 → Level-2 精确 lane 计数(count 掩码折叠,同 lane 集),全掩码连续 repeat 型指令 → Level-2 包络计数(repeat×64 lane,保持尾部 lane 越写行为),单条 `vcadd` → `ReduceRepeat<ReduceType::SUM>`(逐实参平移),`vbrcb` → `Brcb`(delta/deltaBlocks 同址 uint32 双视图),`vector_dup` → `Duplicate`;入口 `set_mask_norm`+`set_vector_mask(-1,-1)` 按保守保留判据保留,核信息沿用 `GetBlockIdx`/`GetBlockNum`(纯 AIV,subblockdim==1);共享的 `kernel_macro.h` 树归约 `ReduceSum` 为 `LocalTensor` 签名(KDA 变体的 L2Norm 直接以张量实参调用)。

入口与基础变体一一对应:`recurrent_gated_delta_rule_kda_paged`(decode,raw 块表同样支持 `cached_lens`/`state_block_size`/`aligned`)与 `recurrent_gated_delta_rule_kda_prefill_paged`(packed prefill,`starts`/`initial` 契约相同)。维度约束与基础变体一致(K 16 的倍数 ≤128,V 64 的倍数 ≤128,Hk 整除 Hv);dtype 实例同为 FP32/FP16/BF16 三套(`csrc/kernels/recurrent_gated_delta_rule_kda_paged_{float,float16_t,bfloat16_t}.cpp`、`recurrent_gated_delta_rule_kda_prefill_paged_{float,float16_t,bfloat16_t}.cpp`)。测试见 `tests/kernels/test_recurrent_gated_delta_rule_kda_paged.py`。

## 验证

`tests/kernels/test_recurrent_gated_delta_rule_paged.py` 验证 dtype、分组头、维度、raw-table 页选择和非法 descriptor;`tests/kernels/test_gdn_prefill_paged.py` 对独立 FP32 recurrence 校验 fresh/续算/ragged/空段、混合单/多 token、null 页、分组头、pitch 与跨阶段交接;`tests/models/gdn_paged.py` 验证小型混合模型的 V1/V2 metadata 和分段执行一致性。

## AscendC 迁移备注（路线 A，2026-11-26）

本内核已按路线 A 从 CCE 内联 API 迁移到 AscendC 官方 API：函数骨架、UB
布局（0 基累计偏移逐字节不变，含 FP32 路径五个转换暂存区 0 增量的 `std::is_same`
条件分支）、事件/栅栏编排（decode 状态乒乓 `EVENT_ID3/4`、prefill 门控与 token
乒乓 `EVENT_ID0`、标量读 V_S/S_V、float beta 直达 MTE2_S，顺序逐条不变）、
`__DAV_C220_VEC__` 守卫、`#else` 空桩与 `RECURRENT*_FUNC_DEFINE` 入口宏全部保留，
launch stub 签名不变；仅逐条替换调用面。本核为纯 AIV 向量核（两入口均以
`rt.aivNum` launch，无 KERNEL_TASK_TYPE/subblockdim 配置，subblockdim==1），
`GetBlockIdx()`/`GetBlockNum()` 原有 AscendC 形态保留（MIX 陷阱不适用）。
逐条映射如下：

| 迁移前(CCE) | 迁移后(AscendC) |
|---|---|
| `(__ubuf__ T *)off` 裸指针成员（Init 累计偏移） | `LocalTensor<T>(TPosition::VECCALC, off, 容量)` 三参构造拷贝赋值，UB 偏移逐字节不变 |
| `__gm__ Dtype *q/k/v/beta/g/out` 指针算术 | `GlobalTensor<Dtype>` 入口 `SetGlobalBuffer` 一次，`gm[elemOff]` 视图寻址 |
| `(__gm__ float *)gGm`（gateFp32 读法）/ `(__gm__ float*)stateGm`（stateFp32 读法）/ `(__gm__ Dtype*)stateGm` 双视 | 同址双绑定：`gGmF32`、`stateFloatGm`/`stateDtypeGm` 各按具体类型 `SetGlobalBuffer` 同一 GM 地址（dtype 各绑一个） |
| `__gm__ int32_t *indicesGm/cachedLens` | `GdnStatePage` 共享 helper 的 table 入参已张量化为 `GlobalTensor<int32_t>`，直接喂 `indicesView` 视图（prefill 标量读同走该视图）；`cachedLens` 仍为裸 `__gm__` 指针（无张量孪生，仅喂 `GdnStatePage`） |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`（kernel_macro.h helper） | 调用点直调共享 helper（张量签名）；迁移期临时内联的类内 `DmaGmIn`/`DmaUbOut` 分发已删除。**本核 pad 分支可达**（门控标量 2B/4B、`LoadGates` 的 `n*Hv*4` 任意偶数字节），`DataCopyPad` 按 sizeof(T) 选 b32/b16/b8，与原 helper 按 4B/2B 尺寸选 b16/b8 字节载荷逐位一致（同字节不同原语，设备实证） |
| `convert_input`/`convert_output`（共享 helper，tailLen=0 形态） | 类内 `ConvertInput`/`ConvertOutput` = `Cast` 取原 repeat 包络（`DIV_ROUND_UP(count,64)*64` lane）：升精度 CAST_NONE；降精度保留 dtype 舍入拼写分派（f16=CAST_NONE、bf16=CAST_RINT，两拼写语义同为就近偶，dav_c220 仅为 f32→f16 实现 CAST_NONE）；float 为 no-op，与旧模板 `if constexpr` 链一致。**保留为类成员而不改调共享 `ConvertInput`/`ConvertOutput`**：共享形态发裸 vconv 读调用方掩码寄存器，而本核 `StoreVector`/`StoreStateIssue` 调用点处于 Level-0 部分掩码残留之后；Level-2 count 形态自设自恢复掩码 |
| `SetMask(N)` + repeat 型 `vmul`/`vadd`（MatVec 列循环、状态更新外积；src1/块广播 repStride=0） | 逐调用 Level-0 `Mul`/`Add` + `VecMask` 位掩码对 `uint64_t mask[2]`（复刻 kernel_macro.h `SetMask` 寄存器语义：mask[0]=lane 0..63、mask[1]=lane 64..127）+ `BinaryRepeatParams` 逐位平移——repeat 维/块内广播与部分列尾掩码均不可折叠 Level-2（compressor 判据） |
| `vcadd(dst, src, rep, 1, 1, srcRep, 0)`（单条行归约） | `ReduceRepeat<ReduceType::SUM>(dst, src, mask, rep, 1, 1, srcRep)`——dav_c220 impl 直落同一条 `vcadd` 逐参 |
| K=128 折半 `vadd(product+64, product, product+64, 64, 1,1,1, 16,16,16)` | Level-0 `Add(..., mask{-1,0}, (uint8_t)64, BinaryRepeatParams(1,1,1,16,16,16))`（norm.h 同形实证） |
| MatVec else 尾 `vadd(dst, dst, reduceTail, 1, …, 8,8,8)`（全掩码连续 repeat=1） | Level-2 `Add(dst, dst, reduceTail, 64)` |
| `vmuls`/`vsub`/`vexp`（repeat 型全掩码） | `Muls`/`Sub`/`Exp` Level-2，count 取 repeat×64 包络：q 衰减 `DIV_ROUND_UP(K,64)*64`；整 tile 缩放/清零 `repeat=K` → `64*K`；`LoadGates` 门控行 `DIV_ROUND_UP(n*Hv,64)*64`；delta 64 行逐元素 = 64（`delta[0..63]` 全部是 `vcadd` 的逐行实结果，非 padding） |
| `vector_dup(outF/stateF, 0.0f, rep, …)` | `Duplicate(…, (int32_t)(rep*64))`（包络计数） |
| `vbrcb((__ubuf__ uint32_t*)deltaBlocks, (__ubuf__ uint32_t*)delta, 1, 8, 8)` | `Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8))`——`delta`/`deltaBlocks` 各加同址 `LocalTensor<uint32_t>` 双视图；vbrcb 参数序 (dstBlk, dstRep, rep) 原样平移，8 repeat × 每 repeat 8 块 = 64 行块 |
| `bounds[b]`/`hasInitial[b]`/`indicesGm[b]` GM 标量读、`decayRow[0]`/`betaRow[i*Hv+h]` UB 标量读 | `GlobalTensor::GetValue` / `LocalTensor::GetValue`（同一解引用） |
| `set_flag`/`wait_flag`（MTE2_V/V_MTE2/V_MTE3/MTE3_V/MTE3_MTE2/V_S/S_V/MTE2_S，含 `EVENT_ID3/4` 运行时 ID） | `SetFlag`/`WaitFlag<HardEvent::…>` 逐条平移，事件 ID 与编排不变（运行时 id 实参合法） |
| `pipe_barrier(PIPE_V)` | `PipeBarrier<PIPE_V>()` |
| `set_atomic_none()` | `SetAtomicNone()` |

**掩码初始化保守保留**：入口 `set_mask_norm(); set_vector_mask(-1,-1);` 按判据保留（本核含 Level-0 位掩码调用与 `Brcb`，只写掩码值、不设掩码
模式，入口把 mode 钉在 norm 防同核上一 kernel 残留 count 模式）；循环内逐点掩码
管理（`SetMask` 调用与各处 `set_vector_mask(-1,-1)` 恢复）全部删除，其余调用均
自设自恢复。

**包络计数**：原全掩码 repeat 型指令迁移后 count 统一取 repeat × 64 lane 包络。
本核多数调用点包络与精确元素数重合（K/V 均 64 对齐、tile 64 行）；不重合处为
有意保留的预存在行为——`ConvertInput`/`ConvertOutput` 的升/降精度对 staging 的
块取整越读越写（如 K=96 时 q/k 中转读到加载元素之外、`LoadDecayBetaStage` 的
count=1 64-lane 包络），传精确 count 会静默修掉尾部 lane 刷新＝行为变更（vconv 包络原则），迁移按包络计数逐位保持。

**验证结果（NPU 910B3，chip 5，迁移前后基线逐场景一致）**：

- `tests/kernels/test_recurrent_gated_delta_rule_paged.py`（decode 入口 × legacy/none/align
  三种 raw 表模式 × {bf16,fp16,fp32} × {激活 dtype, FP32 state} × K∈{16..128 步进
  16} 与 B=1/4/16 大 batch 组合，165 用例 495 递推步 + 8 descriptor 拒绝 + raw
  metadata 设备拒绝，168 条 PASS）：全部通过，PASS 行与迁移前基线逐字节一致；
- `tests/kernels/test_gdn_native_pages.py`（decode 入口与已迁 conv1d 组合页路径，12 条
  PASS）：全部通过，与基线一致；
- `tests/kernels/test_gdn_prefill_paged.py`（prefill 入口 + decode 同页交接 + layout2 +
  13 项拒绝校验，23 条 PASS）：全部通过，与基线一致；
- 迁移后再复跑两轮（decode/prefill 各一轮 + clang-format 后重建产物全量三测），
  结果稳定不变。

**预存在缺陷与行为备注**：

- 无迁移引入缺陷。FP32 激活 + `gateFp32=0` 的 `LoadGates`/`LoadDecayBetaStage`
  非 gateFp32 分支为不可达路径（host `g.dtype==FP32 → gateFp32=1` 恒成立），
  `ConvertInput` 对 float 保持 no-op，与旧 `convert_input` 的 `if constexpr` 链
  行为一致；
- FP32 路径 `stateTmp`/`stateTmp2` 与 `qF` 同址（原 0 增量布局），该 dtype 下
  两槽从不写入，别名无影响——UB 布局按原样保留；
- `delta`/`deltaBlocks` 的 u32 视图仅承载 `Brcb` 的原位类型需求，字节地址与
  读写集合不变；
- KDA 变体（`recurrent_gated_delta_rule_kda_paged.h`）已由后续提交迁移为
  AscendC 实现（骨架同本核；其 fp16/bf16 舍入拼写、helper 直调与成员去重的
  r11 修正见该内核源码，测试 `tests/kernels/test_recurrent_gated_delta_rule_kda_paged.py`）。
