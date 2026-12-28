# recurrent_gated_delta_rule_paged

## 功能概述

grouped-head gated delta rule(线性注意力 / GDN)直接在 vLLM 原生 `[P, Hv, V, K]` 分页状态页上递推,无状态转置、私有 cache、workspace 分配或 host 同步。同一文档覆盖基础变体与 KDA safe-gate 变体:

- `recurrent_gated_delta_rule_paged` / `recurrent_gated_delta_rule_prefill_paged`:基础变体的单 token decode 与 packed 变长 prefill;
- `recurrent_gated_delta_rule_kda_paged` / `recurrent_gated_delta_rule_kda_prefill_paged`:KDA safe-gate 变体的 decode 与 prefill,在核内完成原始 beta 的 sigmoid、逐 K 维 safe-gate 衰减以及 Q/K 的 L2 归一化。其 decode 的状态搬运使用 **state tile ping-pong buffer**,详见「KDA safe-gate 变体」。
- prefill 对 tile 内 token 顺序递推——**不是** FLA 的 chunk WY/矩阵乘算法,移除状态转换不意味着长 prompt prefill 更快。

基础变体中,每个 token 对 value head `h`(读取 key head `h // (Hv/Hk)`)执行:

```text
S = exp(g) * S                  # log-space decay
Delta = beta * (v - S @ k)
S = S + Delta[:, None] * k[None, :]
out = S @ (q / sqrt(K))
```

基础变体的 Q/K 由调用者预先 L2 归一化,kernel 对 Q 施加 `1/sqrt(K)`。KDA safe-gate 变体的输入、核内预处理和递推公式见后文。

## 输入输出参数

### 基础变体(`recurrent_gated_delta_rule_paged` / `recurrent_gated_delta_rule_prefill_paged`)

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| query / key | 输入 | `[T, Hk*K]` | FP32/FP16/BF16 | 连续;T=decode 的 batch 或 prefill 的总 token 数 |
| value / out | 输入 / 输出 | `[T, Hv*V]` | 同 query | 连续;out 原位写出 |
| beta | 输入 | `[T, Hv]` | 同 query | 连续;调用者已预处理 |
| g | 输入 | `[T, Hv]` | 同 query 或 **FP32** | log-space decay;FP32 时置 `gateFp32` |
| state | 输入输出 | `[P, Hv, V, K]` | 同 query 或 **FP32** | 内层连续,dim-0 可有页间 padding,支持 storage offset;FP32 时置 `stateFp32` |
| indices | 输入 | decode: `int32[B]` 或 2D 表;prefill: `int32[B]` 或 2D `[B,C]` | int32 | prefill 2D 只接受 `C == 1` 或 `C >= 5`,且行连续 stride `{C,1}`;`C >= 5` 时 col 0 是 SSM read/live page,cols `1..C-4` 是 snapshot target,token t 写 `1+(t-start)`,最终 token 在目标为 null 或越界时回写 col 0,col `C-3/C-2/C-1` 属 Conv。decode 1D 为解析页号;2D raw 表须配 `cached_lens` + `state_block_size` 且仅 `C <= 4`,`C >= 5` 禁止 `cached_lens` 并由 col 0 读取 SSM 页 |
| cached_lens(decode raw 表) | 输入 | `[B]` | int32 | 各请求已缓存长度 |
| starts / initial(prefill) | 输入 | 连续 `int32[B+1]` / `int32[B]` | int32 | 段边界 / 初态标志(initial=0 忽略原页从零状态开始,非零从当前页继续) |

decode 的 `cached_lens` raw-table 模式仅接受 `C <= 4`。`C >= 5` 按 hybrid MTP widened-table 契约保留，decode binding 会拒绝它与 `cached_lens` 的组合；non-spec SSM decode 省略 `cached_lens` 并读取已解析的第 0 列，不会从 cached length 推断 snapshot 列。MTP verify span 使用 Prefill 入口。

基础与 KDA widened prefill 的最终 token 在快照目标为空页 **或目标列超出 snapshot columns** 时回退写第 0 列；非 spec 行（仅第 1 列别名 live page）因此对任意 span 长度都持久化最终状态。

基础变体的约束(host `csrc/op.cpp` 的 `XliteOpRecurrentGatedDeltaRulePaged` 与 `RecurrentPrefillImpl`):Hk/Hv 为正且 Hk 整除 Hv;K 是 16 的倍数且不超过 128;V 是 64 的倍数且不超过 128(即 64 或 128);**基础 prefill 另要求 `Hv <= XLITE_GDN_GATE_CAP = 4096`**(`csrc/gdn_metadata.h` 的 `XLITE_GDN_GATE_CAP`,门控行 UB 缓冲 `decayRow`/`betaRow` 各容纳 4096 个 FP32 元素)。state 页描述符要求 `shape[1..3] == (Hv, V, K)` 且 dim-0 步长不小于 `Hv*V*K`。

### KDA safe-gate 变体(`recurrent_gated_delta_rule_kda_paged` / `recurrent_gated_delta_rule_kda_prefill_paged`)

decode 的 `T = B`;prefill 的 `T` 是 packed 输入的总 token 数。激活张量均连续。

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| query / key | 输入 | `[T, Hk*K]` | Dtype:FP32/FP16/BF16 | 原始 Q/K;核内 L2 归一化,Q 额外乘 `scale` |
| value | 输入 | `[T, Hv*V]` | Dtype | 连续 |
| out | 输出(原位写出) | `[T, Hv*V]` | Dtype | 连续;每个 token 的 Hv 个 value head 结果 |
| beta | 输入 | `[T, Hv]` | Dtype | **原始 beta logits**,核内计算 `sigmoid(beta)` |
| gate | 输入 | `[T, Hk*K]` | Dtype,须与激活 dtype 相同 | 逐 K head 的原始门控 `g1`,不是基础变体的 `[T,Hv]` log-decay |
| a_log | 输入 | `[Hk]` | **FP32** | safe-gate 参数 `A_log`,一维连续 |
| dt_bias | 输入 | `[Hk*K]` | **FP32** | 逐 K head、逐 K 维的 bias,一维连续 |
| state | 输入输出 | `[P, Hv, V, K]` | Dtype 或 **FP32** | 原生分页状态;内层连续,dim-0 允许页间 padding,支持 storage offset;FP32 时置 `stateFp32` |
| scale | 输入(标量) | 标量 | float | Q 归一化后额外乘的缩放系数(通常 `K**-0.5`) |
| lower_bound | 输入(标量) | 标量 | float | safe-gate 的下界系数(通常为负值,如 `-5.0`) |
| norm_eps | 输入(标量) | 标量 | float | 核内 Q/K L2 归一化的 `eps` |
| indices(state_indices) | 输入 | 同基础变体 | int32 | decode 支持 resolved 1D、raw 2D 表(配 `cached_lens`/`state_block_size`/`aligned`)与 widened 表;prefill 为 1D `[B]` 或 2D `[B,C]`(只接受 `C == 1` 或 `C >= 5`,行连续),页表与 snapshot 列契约同基础变体 |
| cached_lens | 输入(decode raw 表) | `[B]` | int32 | 各请求已缓存长度;非正行视为 padding,不解引用或更新 state |
| starts / initial | 输入(prefill) | 连续 `int32[B+1]` / `int32[B]` | int32 | packed 段边界 / 是否从页内已有状态继续 |

KDA 变体的约束(host `csrc/op.cpp` 的 `XliteOpRecurrentGatedDeltaRuleKdaPaged` 与 `XliteOpRecurrentGatedDeltaRuleKdaPrefillPaged`):`batch > 0`(prefill 由 `starts.numel() - 1` 得到且至少为 1)、Hk/Hv 为正且 `Hv % Hk == 0`;K 为 16 的倍数且不超过 128;V 为 64 的倍数且不超过 128(64 或 128);`gate.dtype == query.dtype`;`a_log`、`dt_bias` 必须是 FP32 且元素数分别为 `Hk`、`Hk*K`;state 页数至少为 2,`shape[1..3] == (Hv,V,K)` 且各维 stride 满足连续原生页布局。KDA 不分配基础变体的批量门控行 `decayRow`/`betaRow`,因此没有 `Hv <= 4096` 的 GATE_CAP 约束。

## 支持的数据类型

| 入口 | 实例化源文件 |
|---|---|
| 基础 decode | `csrc/kernels/recurrent_gated_delta_rule_paged_{float,float16_t,bfloat16_t}.cpp` |
| 基础 prefill | `csrc/kernels/recurrent_gated_delta_rule_prefill_paged_{float,float16_t,bfloat16_t}.cpp` |
| KDA decode | `csrc/kernels/recurrent_gated_delta_rule_kda_paged_{float,float16_t,bfloat16_t}.cpp` |
| KDA prefill | `csrc/kernels/recurrent_gated_delta_rule_kda_prefill_paged_{float,float16_t,bfloat16_t}.cpp` |

每条入口都有 FP32/FP16/BF16 三套向量核实例,模板参数 `Dtype` 是激活类型。基础变体的 state 与 g 可独立为 FP32(由 `stateFp32` / `gateFp32` launch 标志选择);host 校验 `g.dtype ∈ {query.dtype, FP32}`、`state.dtype ∈ {query.dtype, FP32}`。KDA 变体的 `query/key/value/beta/gate/out` 同为 `Dtype`(门控不再有独立的 FP32 输入路径),state 为 `Dtype` 或 FP32,`a_log`/`dt_bias` 固定 FP32。两条 KDA 入口的 FP16/BF16 实例均通过 `Cast` 升到 FP32 在 UB 中计算(FP16 降精度用 `CAST_NONE`,BF16 用 `CAST_RINT`,均为就近偶),FP32 state 路径直接以 float 搬运。

## 实现原理

基础变体与 KDA 变体各自使用一个模板类,均为纯 AIV 向量核(`rt.aivNum` launch,无 cube/workspace),全程以 FP32 维护片上状态,仅最终写回 GM 时降回目标 dtype。

### 基础变体(`RecurrentGatedDeltaRulePaged`)

实现在 `csrc/kernels/recurrent_gated_delta_rule_paged.h` 的 `RecurrentGatedDeltaRulePaged`(decode 入口 `Process` → `ProcessHead`,prefill 入口 `ProcessPrefill`)。FP16/BF16 输入经 `LoadVector`/`LoadState`(MTE2 + `ConvertInput`,即 `Cast` 升精度)进 UB,写出经 `ConvertOutput`(`Cast` 降精度;两 dtype 的舍入拼写语义同为就近偶——CANN RoundMode 文档,但 dav_c220 仅为 f32→f16 实现 CAST_NONE 拼写,f32→bf16 须用 CAST_RINT)降回原 dtype(`ioTmp`/`stateTmp` 中转)。类内 `ConvertInput`/`ConvertOutput` 是 `kernel_macro.h` 共享 helper 的薄适配:把元素数拆 `fullRepeat`/`tailLen`,精确写 count 个 lane(全 repeat 走 `isSetMask=false` 读环境掩码、尾段 `SetMask`/`ResetMask` 自恢复),环境全窗由 Init 入口 pin 与 `MatVec` 退出恢复契约保证。

#### 任务划分与 UB 状态驻留

- **decode**(`ProcessHead`):任务 = `batch × Hv`,AIV 按 `idx = block_idx; idx < batch*vHeads; idx += block_num` 轮转。每个任务顺序处理该 head 的 `vDim/64` 个 64 行 V tile。
- **prefill**(`ProcessPrefill`):任务 = `batch × Hv × (V/64)`,`task = block_idx; task < batch*vHeads*tiles; task += block_num` 三维展平(请求 / head / V tile)。state 的一个 64 行 tile 全程驻留 UB,按页表契约提交——legacy 单列表在段末一次 `StoreState`;widened MTP 表每 token 快照到 col `1+(t-start)`、最终 token 回退 col 0(见上文参数节)——Q/K 无需 repeat-interleave,SSM 无需 VK/KV 转置或全局临时状态。

每 64 行 tile 的 FP32 state 缓冲(`stateF`/`stateF2` 各 `64×128×4B`)按 K=128 上限分配;`K=128` 与 UB 容量校验由 `assert(off <= UB_SIZE)` 保证。

#### DMA / 计算重叠

- **decode**:state tile 双缓冲乒乓(`EVENT_ID3/4`):计算第 `t` 个 tile 前 `LoadStateIssue` 预取第 `t+1` 块(`LoadStateFinish` 等待并按需转 FP32),当前块计算完立即 `StoreStateIssue` 异步写回 GM——写回入队后以同号 `SetFlag<HardEvent::MTE3_MTE2>` 报告缓冲空闲,下一次 `LoadStateIssue` 以 `WaitFlag<HardEvent::MTE3_MTE2>` 等 DMA 写完(循环前对两个 eid 预置该方向 `SetFlag`,循环后两条 `WaitFlag` 等末次写回;`FinishStore` 的 `EVENT_ID0` 排空只用于 `StoreVector`/`StoreState` 串行路径,不参与此乒乓)。
- **prefill**:
    - **门控批量预取**(`LoadGates`):每 `gateChunk = MIN(256, GATE_CAP/Hv)` 个 token 的 `exp(g)` 与 beta 一次成批搬入 UB 行 `decayRow`/`betaRow`(FP32,元素数 `n*Hv <= GATE_CAP`),避免逐 token 标量读 GM;
    - **q/k/v 乒乓预取**(`PrefetchIssue`/`PrefetchFinish`):FP16/BF16 经 `qStage/kStage/vStage` 中转,计算 token `i` 时预取 `i+1` 的三组输入,GM 加载与 V 计算重叠;每 token 的 64 行输出经 `StoreVector` 逐 token 写回;
    - state 单份驻留(`stateF`),仅段末一次提交。

#### 核心向量步骤(单 token,`ProcessHead` / `ProcessPrefill` 内联)

1. `Muls` state 衰减 `S *= exp(g)`(整 tile 64×K 一次包络);
2. `MatVec`(Level-0 `Mul` + `WholeReduceSum` 行归约,K=128 时折半 `Add` 再归约)得 `S@k`;列循环采用"pin 一次掩码窗口 + `isSetMask=false` 读取"的发射策略(整 64 列循环入口一次 `set_vector_mask({full,0})`,奇数 kDim 尾块单独 pin 尾窗并随后恢复全窗),退出时统一恢复全窗——后续 Level-0 批量读者与共享 Convert 适配器依赖该退出契约;
3. `Sub`/`Muls` 计算 `Delta = beta*(v - S@k)`(64 行逐元素);
4. `Brcb` 把每个 Delta 标量广播为 32B 块,Level-0 `Mul`+`Add` 外积更新 `S += Delta ⊗ k`(分离规避 A2 vmadd 广播冒险);
5. `MatVec(state, q/sqrt(K))` 得 64 行输出。

以上 1–5 为 Level-0(membase)形态,即 910B/dav C220(2201)路径;dav_3510(C310)上热点段改写为寄存器驻留 VF 快速通道(`#if __NPU_ARCH__ == 3510` 守卫,2201 路径保留),分离 `Mul`/`Add` 保持 Level-0 操作序、活跃 lane 与之逐位一致:

- **`MatVec` → `MatVecRowReduceVF`**(`csrc/kernels/kernel_macro.h` 的 `MatVecRowReduceVF`,模板 `<T, FOLD, TAIL>`):64 行 × kDim 行点积全程寄存器驻留,不再逐 op 往返 UB;kDim==128 走 FOLD(寄存器内折半 `Add` 后单棵归约树)、kDim>64 走 TAIL(头/尾块各自归约再单 lane 相加)、kDim≤64 单块——与 Level-0 的三条归约形态一一对应。行和经 `Reg::Reduce<SUM>`,3510 上 membase `WholeReduceSum` 内部同为 `LoadAlign + Reg::Reduce + StoreUnAlign`,归约同一条 vcadd、同树形。调用点按 kDim 三态分派,退出统一恢复全窗并 `PipeBarrier` 排水 VF 标量存,维持上述退出契约;
- **delta 外积(步骤 4)→ `OuterProductAccVF`**(`csrc/kernels/kernel_macro.h` 的 `OuterProductAccVF`):delta 标量行经 `LoadDist::DIST_BRC_B32` 广播载入寄存器,`state[r] += delta[r]*k[c]` 分离 `Mul`/`Add` 后写回,64 列分块(full 段 64 列 + 尾块);
- KDA 变体的 per-k 衰减 `ApplyDecayAt(rowOff)` 在 3510 上另有文件内模板 `ApplyDecayVF`(见「KDA safe-gate 变体」)。

#### 页语义与边界处理

initial 为零时忽略原页内容,从零状态开始;非零时从当前页继续。空段不改变页面。零或负页号输出零且不更新 state(vLLM 的 0 页为 null block,不解引用);有效正页号必须在页范围内,各请求的有效写入页不能重叠。decode raw-table 行的 `cached_lens <= 0` 视为 padding,不访问 state。所有 tensors 位于 Runtime 的 NPU;Python binding 同步,模型层 C++ launch 使用 Runtime stream 不额外同步。

#### 片上缓冲分配与占用汇总(基础变体,AIV UB)

`RecurrentGatedDeltaRulePaged::Init`(`csrc/kernels/recurrent_gated_delta_rule_paged.h`)从 UB 偏移 0 顺序排布全部缓冲,基础变体的 decode 与 prefill 两个入口共用这一布局,`assert(off <= UB_SIZE)` 是容量断言。布局对维度定长:计算/中转缓冲按 host 上限 K=128、64 行 V tile(V≤128)分配,门控行按 `GATE_CAP = XLITE_GDN_GATE_CAP = 4096`(`csrc/gdn_metadata.h` 的 `XLITE_GDN_GATE_CAP`)个 FP32 元素分配——占用与头数/K/V 的具体取值无关(如 Hk=16、Hv=32、K=128、V=128 的 GDN 模型)占用相同。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`);`__NPU_ARCH__ == 3510`(C310)为 248KB 可用(256KB bank 总量保留 8KB),下表按约束侧 C220 的 192KB 计。dtype 记法:模板 `Dtype` 为激活类型,FP32 路径 `<float>`、FP16/BF16 路径 `<half|bfloat16_t>`(2B,另增 fp16/bf16 转换暂存区);两路径同取上述定长布局,占用差异仅来自 dtype——FP32 路径下五个转换暂存区(`stateTmp`/`stateTmp2`/`qStage`/`kStage`/`vStage`)分配量为 0(`Init` 的 `std::is_same<Dtype, float>` 条件分支,指针与后继缓冲别名但从不使用),下表以 0 计入合计。**KDA 变体不沿用本表**,其独立的紧凑布局见下一小节。

**AIV UB(基础变体,容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | FP32 占用(B) | FP16/BF16 占用(B) |
|---|---|---|---|---|---|---|
| `ioTmp` | 定长 512B 中转区(≤128 元素) | Dtype | 1(串行,事件 EVENT_ID0) | `512` B | 512 | 512 |
| `stateTmp`/`stateTmp2` | (64, 128) | Dtype | 2(事件 EVENT_ID3/4,decode 状态乒乓;prefill 仅用 `stateTmp` 兼作门控 gather 暂存) | `64*128*sizeof(Dtype)` B | 0 | 32768 |
| `qF` | kDim(≤128) | float | 1(prefill token 乒乓 EVENT_ID0 槽 0;decode 仅用 `qF`) | `512` B | 512 | 512 |
| `kF` | kDim(≤128) | float | 1(同上) | `512` B | 512 | 512 |
| `vF` | vDim(≤128) | float | 1(同上) | `512` B | 512 | 512 |
| `stateF`/`stateF2` | (64, 128) | float | 2(事件 EVENT_ID3/4,decode 状态乒乓;prefill 单份驻留 `stateF`) | `64*128*4` B | 65536 | 65536 |
| `product` | (64, 128) | float | 1 | `64*128*4` B | 32768 | 32768 |
| `delta` | 64(每 V 行一个标量) | float | 1 | `256` B | 256 | 256 |
| `outF` | vDim(≤128) | float | 1 | `512` B | 512 | 512 |
| `reduceTail` | 64 | float | 1 | `256` B | 256 | 256 |
| `deltaBlocks` | (64, 8)(每标量广播为 32B 块) | float | 1 | `64*32` B | 2048 | 2048 |
| `qF2` | kDim(≤128) | float | 1(上述 token 乒乓槽 1,仅 prefill) | `512` B | 512 | 512 |
| `kF2` | kDim(≤128) | float | 1(同上) | `512` B | 512 | 512 |
| `vF2` | vDim(≤128) | float | 1(同上) | `512` B | 512 | 512 |
| `qStage` | kDim(≤128) | Dtype | 1(事件 EVENT_ID0,prefill 预取中转) | `128*sizeof(Dtype)` B | 0 | 256 |
| `kStage` | kDim(≤128) | Dtype | 1(同上) | `128*sizeof(Dtype)` B | 0 | 256 |
| `vStage` | 64 | Dtype | 1(同上) | `64*sizeof(Dtype)` B | 0 | 128 |
| `decayRow` | GATE_CAP | float | 1(prefill 批量门控行;decode 仅用首元素) | `GATE_CAP*4` B | 16384 | 16384 |
| `betaRow` | GATE_CAP | float | 1(同上) | `GATE_CAP*4` B | 16384 | 16384 |
| **合计** | | | | | **137728** | **171136** |

**占用汇总(基础变体,字节数):**

| 存储级 | 硬件容量 | FP32 占用 | 占比 | FP16/BF16 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 block) | 192 KB(196608 B) | 137728 B | 70.1% | 171136 B | 87.0% |

要点:

- **UB 是唯一使用的存储级**(纯向量递推,无 cube),基础变体 FP16/BF16 路径 87.0% 最紧:双份 64×128 FP32 state(`stateF`/`stateF2`,65536 B)+ `product`(32768 B)+ 双份 fp16 状态转换暂存(`stateTmp`/`stateTmp2`,32768 B)合计约 77%(占 FP16/BF16 总占用;按 UB 容量计为 66.7%),是占用大头——这是 64 行 V tile + K=128 上限定长分配的直接结果,`assert(off <= UB_SIZE)` 即容量来源(源码注释"64 V rows keep even K=128 well below the A2 192 KiB UB limit"的落点);
- `decayRow`/`betaRow` 各 16384 B(GATE_CAP=4096 个 FP32 元素)是第二大头,支撑基础 prefill 的批量门控预取;host 侧基础 prefill 约束 `Hv <= XLITE_GDN_GATE_CAP` 正来自这对行缓冲;
- FP32 路径省去全部转换暂存(比 FP16/BF16 少 33408 B,占 70.1%);FP16/BF16 增加 `stateTmp`×2 与 `qStage`/`kStage`/`vStage` 三段;
- 基础 decode 的状态双缓冲(`EVENT_ID3/4`,独立变量 `stateF`/`stateF2`)与基础 prefill 的 token 乒乓(`EVENT_ID0`)共用这一静态布局,占用不随执行阶段与请求规模变化。

### KDA safe-gate 变体(`RecurrentGatedDeltaRuleKdaPaged`)

实现在 `csrc/kernels/recurrent_gated_delta_rule_kda_paged.h` 的 `RecurrentGatedDeltaRuleKdaPaged<Dtype>`。decode 入口为 `Process` → `ProcessHead`,prefill 入口为 `ProcessPrefill` → `ProcessPrefillTile`;两者共用同一 `Init` 和 UB 布局。KDA 的 decode 在最终实现中针对状态 tile 采用连续的 ping-pong buffer、按槽位的事件所有权以及独立的输出写回事件,不再使用基础变体的 `LoadStateIssue`/`LoadStateFinish`/`StoreStateIssue` 序列。

#### 数学语义与核内预处理

对 value head `h`,取 key head `kh = h / (Hv/Hk)`。kernel 内的 FP32 预处理与递推为:

```text
a[h]        = exp(A_log[kh])                                  # LoadHeadScalars
beta[h]     = sigmoid(beta_raw[t,h])                          # 逐 value head,核内 sigmoid
log_gate[k] = lower_bound * sigmoid(a[h] * (gate_raw[t,kh,k] + dt_bias[kh,k]))
gF[k]       = exp(log_gate[k])                                # 逐 K 维衰减,广播到该 K head 对应 Hv 组
rstd_q      = 1 / sqrt(sum_k q[t,kh,k]^2 + norm_eps)
rstd_k      = 1 / sqrt(sum_k k[t,kh,k]^2 + norm_eps)
q_hat       = q * (rstd_q * scale)       k_hat = k * rstd_k
S_h[r,k]   <- S_h[r,k] * gF[k]                                # r=0..V-1
delta[r]    = beta[h] * (v[t,h,r] - sum_k S_h[r,k] * k_hat[k])
S_h[r,k]   <- S_h[r,k] + delta[r] * k_hat[k]                  # 外积原地更新
out[t,h,r]  = sum_k S_h[r,k] * q_hat[k]                       # 降回 Dtype 写回
```

- `LoadHeadScalars` 把 `exp(A_log[kh])`(写入 `scalarF[0]`)与 `sigmoid(beta_raw)`(写入 `scalarF[64]`)融合成一次 MTE2→V→S 往返;`LoadDtBias` 取当前 key head 的 `dt_bias[kh,:]` 到 `dtBiasF`。
- safe-gate 向量 `gate` 经 `LoadVector` 进入 `gF`(非 float Dtype 先升精度),`ComputeDecayVec` 依次执行加 `dtBiasF`、乘 `exp(A_log)`、sigmoid、乘 `lowerBound`、`Exp`,得到逐 K 列的衰减乘子 `gF`。`ApplyDecayAt(rowOff)` 以 `gF` 为广播源,对指定 64 行 tile 做 `S[r,k] *= gF[k]`:2201 走 Level-0 广播 `Mul` 循环;3510 走文件内寄存器驻留模板 `ApplyDecayVF`,状态指针取 `stateF + rowOff + col`,保证第二个槽位只衰减本槽数据。
- Q/K 的 L2 归一化完全在核内以 FP32 完成,显式用精确的 `Sqrt` + `Div(1, sqrt)` 而非近似 `rsqrt`。`kDim == 128` 时走 `L2NormPair`,在一个 V 段内同时求 Q、K 平方和并用同一次 V→S 握手取回两个 rstd;其他 kDim 退回 `L2Norm(q, scale)` + `L2Norm(k, 1.0f)` 的逐缓冲路径。`kUb`/`qUb` 归一化后的结果留在 UB 供所有 value head 共享使用。

#### Decode 任务划分与数据流

- `Process` 设置 `decoupledMode = batch >= 8`,并把 `batch × Hv` 个 head 任务按**连续区间**分给各 AIV:`begin = floor(total*block_idx/block_num)`,`end = floor(total*(block_idx+1)/block_num)`,核内顺序遍历 `[begin,end)`(同一核连续处理相邻 head 以改善 HBM 行局部性)。host launch 的 block 数为 `min(rt.aivNum, batch*vHeads)`。
- `ProcessHead(b,h)` 先由 `GdnStatePage` 解析页号。`page <= 0`(vLLM null block)或越界时只写零输出、不读写 state;合法页的基址为 `page*pageStride + h*vDim*kDim`。
- 非空页先做标量/向量 prologue:`LoadHeadScalars`、`LoadDtBias`、三次 `LoadVector` 搬入 Q/K/V 至 `qF/kF/vF`;常规路径先 `L2NormPair(scale)`(或非 128 的 `L2Norm`)与 `LoadDecayVec(qo, decayHead)`。随后进入下述 state tile 流水线。

#### State tile 的 ping-pong buffer(核心)

KDA decode 将整个 head 的 `V×K` 状态按 64 行 V 维切成最多两个 tile,使用**两份连续的 ping-pong 槽位**让 MTE2 装载、V 计算和 MTE3 写回重叠:

| 槽位 | 逻辑 tile | FP32 工作缓冲 `stateF` 中的位置 | Dtype 暂存 `stateTmp` 中的位置 | 装载完成事件(MTE2→V) | 写回完成事件(MTE3→MTE2) |
|---|---|---|---|---|---|
| slot 0 | V 行 `[0,64)` | `stateF[0 .. 64*kDim)` | `stateTmp[0 .. 64*kDim)` | `EVENT_ID1` | `EVENT_ID5` |
| slot 1 | V 行 `[64,128)` | `stateF[64*kDim .. 128*kDim)` | `stateTmp[64*kDim .. 128*kDim)` | `EVENT_ID2` | `EVENT_ID6` |

- `stateF` 是一块按 K=128 上限预留的 `128×128×4B = 65536B` FP32 连续区域,被切成两个最大 `64×128` 的 tile 槽;它不是基础变体的两份独立变量 `stateF`/`stateF2`。非 float `Dtype` 的 `stateTmp` 同样按两块 `64×128` 预留(共 32768B),作为 Dtype state 与 FP32 `stateF` 之间的搬运/转换槽。
- `vDim == 64` 时只有一个 tile,只使用 slot 0;`vDim == 128` 时 `ProcessHead` 的循环 `row = 0, row += 64` 依次使用 slot 0、slot 1。`rowOff = row*kDim`,V 只原地读写当前槽的 `stateF[rowOff .. rowOff+64*kDim)`。

`ProcessHead` / `IssueTileLoad` / `WaitTileLoad` / `StoreTile` 的四个 ping-pong 动作与同步如下:

1. **生产者入队 `IssueTileLoad(tile, offset)`** — 在进入递推循环前连续发出所有有效 tile 的 GM→UB MTE2 装载:`IssueTileLoad(0, headOffset)`,若 `vDim > 64` 再 `IssueTileLoad(1, headOffset + 64*kDim)`。每次调用在 `decoupledMode && pendingStore[tile]` 时先 `WaitFlag<HardEvent::MTE3_MTE2>(SlotStoreEvt(tile))` 并清 `pendingStore[tile]`,保证同一槽上一次 MTE3 写回已经读完 UB 才允许 MTE2 覆写。随后 `stateFp32 || Dtype==float` 路径直接从 `stateF32Gm` 搬入 `stateF + slot`(FP32),否则从 `stateDtypeGm` 搬入 `stateTmp + slot`(Dtype);装载大小为 `64*kDim` 个元素。最后只执行 `SetFlag<HardEvent::MTE2_V>(SlotLoadEvt(tile))`、置 `pendingLoad[tile]=1` 并立即返回,**不在入队点等待**。
2. **消费者等待并原地更新 `WaitTileLoad(tile)` + V 计算** — 循环内先 `WaitFlag<HardEvent::MTE2_V>(SlotLoadEvt(tile))`,清 `pendingLoad[tile]`。仅当 `!stateFp32` 且 `Dtype` 为 FP16/BF16 时,执行 `ConvertInput(stateF+slot, stateTmp+slot, count/64)` 把本槽 Dtype 升成 FP32 到 `stateF` 并 `PipeBarrier<PIPE_V>()`;FP32 state 已在装载时直达 `stateF`,无需转换。随后 V 只触碰本槽的 `rowOff` 区间:`ApplyDecayAt(rowOff)` → `MatVecAt(kUb, deltaUb, rowOff)` 求 `S@k_hat` → `Sub`/`Muls` 得 `delta` → 外积更新 `stateF` 槽 → `MatVecAt(qUb, outUb[row], rowOff)` 写本次 `vDim` 输出中对应的 64 行区段 `outUb[row]`。其中 2201 的衰减、内积、外积分别走 Level-0 `Mul`、`Mul`+`WholeReduceSum`、`Brcb`+`Mul`+`Add`;3510 分别改走 `ApplyDecayVF`、`MatVecRowReduceVF`、`OuterProductAccVF`,三者的状态基址均为 `stateF + rowOff`(列分块再 `+ col`),因此 VF 快路径同样只更新当前槽位。tile 0 的 V 计算与 MTE2 装载 tile 1 并行。
3. **生产者/排空者写回 `StoreTile(tile, offset)`** — 每个 tile 的 V 更新和该段输出算完后调用。非 FP32 state 且非 float `Dtype` 时,先 `Cast` 把本槽 `stateF` 降回 `stateTmp + slot`(FP16 `CAST_NONE`、BF16 `CAST_RINT`,就近偶)并 `PipeBarrier<PIPE_V>()`;FP32 state 直接写 `stateF`。随后 `SetFlag<HardEvent::V_MTE3>(EVENT_ID0)` + `WaitFlag<HardEvent::V_MTE3>(EVENT_ID0)` 确保 V 侧转换完成后才发 MTE3 拷贝:FP32 路径 `CopyUbufToGmAligned(stateF32Gm+offset, stateF+slot, count*4)`,非 FP32 路径 `CopyUbufToGmAligned(stateDtypeGm+offset, stateTmp+slot, count*sizeof(Dtype))`。写回入队后若 `decoupledMode`,只执行 `SetFlag<HardEvent::MTE3_MTE2>(SlotStoreEvt(tile))`、置 `pendingStore[tile]=1` 即返回,**不在这里等 MTE3 完成**;下一 head 的 `IssueTileLoad(tile)` 才会以同号 MTE3→MTE2 事件消费它。若 `!decoupledMode`,这里不预置任何跨 head 事件,由本 head 结束时的 `FinishStore()` 统一排空 MTE3_MTE2/MTE3_V(EVENT_ID0)后复用槽位。
4. **跨 head 的缓冲所有权** — `pendingStore[0/1]` 与 `pendingLoad[0/1]` 就是槽位所有权状态,初始化时全为 0,**按需置位、消费后清零**(prime-per-use)。`decoupledMode`(`batch >= 8`)下,上一个 head 的 `StoreTile` 可让 MTE3 持续异步写回,下一个 head 的 MTE2 对同一槽先等 `EVENT_ID5/6` 再由 `IssueTileLoad` 覆写;不同槽互不阻塞。V 侧只等本槽的 `MTE2_V(EVENT_ID1/2)`。正确性依赖 MTE3→MTE2 同号握手而不是 MTE3→V;`vDim == 64` 时 slot 1 从未装载/写回,其标志从不置位,不会在收尾时错误等待。`batch < 8` 选择非解耦路径,避免小 batch 下每槽握手收益不足,但仍保留双槽布局与两 tile 的装载/计算交叠。

**与 prologue 的额外重叠(`earlyLoad`)**:当 `batch >= 16 && kDim == 128 && vDim == 128 && stateFp32 && Dtype == bfloat16_t` 时,`ProcessHead` 在发出状态 DMA 前先 `LoadVector(gUb, gateGm+qo, kDim)` 预装门控行,然后立即 `IssueTileLoad(0/1)`,再执行 `L2NormPair(scale)` 与 `ComputeDecayVec(decayHead)`;这样两块 state tile 的 MTE2 装载与 Q/K 归一化、safe-gate 衰减的 V 计算并行。其他 shape、精度或 batch 保留原顺序(先完成归一化/衰减 prologue,再入队状态 DMA),但仍通过双槽把 tile 1 的装载与 tile 0 的 V 计算、以及 tile 0 的 MTE3 写回与 tile 1 的 V 计算重叠。

#### 输出暂存与独立写回事件

`outF` 是当前 head 的 `vDim` 个 FP32 输出暂存;输出写回使用与状态槽完全独立的 `kOutStoreEvt = EVENT_ID7`。

- `decoupledMode` 下的正常 head 在两个 tile 的 `StoreTile` 之后调用 `StoreOutDecoupled(vo)`:非 float `Dtype` 先由 `OutStoreWait()` 消费上一个 head 的输出写回(若有),再把 `outF` 降精度到**独立的** `outTmp` 暂存并 `V_MTE3(EVENT_ID0)` 同步后从 `outTmp` DMA 写 GM;float 路径直接以 `outF` 为 DMA 源写出 FP32(此函数不取 `outTmp`)。DMA 入队后只 `SetFlag<HardEvent::MTE3_V>(EVENT_ID7)`、置 `pendingOut=1`,不等待,从而输出的小 DMA 不被挂在状态 tile 的大 DMA 上。
- **输出缓冲复用 guard**:非 float 路径的 `outTmp` 与 `outF` 解耦,`StoreOutDecoupled` 在覆写 `outTmp` 前用 `OutStoreWait()` 等 `EVENT_ID7`;float 路径的 MTE3 直接读 `outF`,所以下一个 head 在任何 V 写 `outF` 之前必须经 `WaitOutBufferBeforeWrite()` → `OutStoreWait()` 等上一次输出读完。该 guard 覆盖两条路径:null/无效页提前返回时在 `Duplicate(outF,0)` 之前调用;正常 head 在 `row == 0` 的 `MatVecAt(qUb,outUb[row],...)` 写首段输出之前调用。null/无效页分支不进入 tile 流水线,只把 `outF` 清零并用同步 `StoreVector` 写零输出,不更新 state。
- 非 `decoupledMode` 的正常 head 在循环后先 `FinishStore()` 排空全部状态写回,再用 `StoreVector` 同步写输出,不产生悬空的 `EVENT_ID7`。`Process` 末尾的 `DrainSlotFlags()` 对仍置位的 `pendingLoad`/`pendingStore`/`pendingOut` 分别等待对应的 `MTE2_V(EVENT_ID1/2)`、`MTE3_MTE2(EVENT_ID5/6)`、`MTE3_V(EVENT_ID7)` 并清零,确保 kernel 退出时硬件事件状态干净、下一次 launch 不继承残留标志。

#### KDA prefill 路径

`ProcessPrefill(starts, initial, tokens)` 仍以 `task = block_idx; task < batch*vHeads*(vDim/64); task += block_num` 轮转分配三元组(请求、value head、64 行 V tile),每个任务在 `ProcessPrefillTile` 内顺序处理该段 token。它不启用 decode 的 ping-pong 解耦流水:每个任务只用 `stateF` 的单份 64 行 FP32 tile(`LoadState`/`StoreState`,非 FP32 state 经 `stateTmp` 转换),对每个 token 依次 `LoadVector` 载入 Q/K/V → `L2Norm` 归一化 → `LoadBeta`(原始 beta 升 FP32 后 `SigmoidLane`) → `LoadDecayVec` → `ApplyDecay` → `MatVec`/`Sub`/`Muls` → 外积更新 state → `MatVec(qUb,outUb)` → `StoreVector` 同步写回该 token 的 64 行输出 → 按 widened 页表契约 `StoreState` 快照。2201 的衰减、内积与外积走 Level-0 路径;3510 的 `ApplyDecay`/`MatVec` 经包装调用 `ApplyDecayVF`/`MatVecRowReduceVF`,外积在 `ProcessPrefillTile` 内联走 `OuterProductAccVF`。prefill 的状态 tile 始终从 `stateF` 起始,不需要 decode 的 `rowOff`。KDA prefill 没有 q/k/v 预取乒乓,也不使用 `decayRow`/`betaRow` 或 per-slot 标志;其 UB 占用仍是同一 `Init` 的静态布局。

#### 片上缓冲分配与占用汇总(KDA 变体,AIV UB)

`RecurrentGatedDeltaRuleKdaPaged::Init`(`csrc/kernels/recurrent_gated_delta_rule_kda_paged.h`)从偏移 0 依次分配以下缓冲,decode 与 prefill 共用;末尾 `assert(off <= UB_SIZE)` 是唯一容量断言。布局按 `K <= 128`、`V <= 128`、64 行 tile 的固定包络分配,与运行时的实际 Hk/Hv/K/V 无关,因此任意合法 KDA 配置的占用相同。硬件容量基准(910B/dav C220):UB 192KB = 196608 B(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`);`__NPU_ARCH__ == 3510`(C310)为 248KB 可用,下表仍按更紧的 192KB 口径统计。模板 `Dtype` 的 FP32 路径 `<float>` 不分配 `stateTmp`,其 `outTmp` 为 512B;FP16/BF16 路径 `<float16_t|bfloat16_t>` 分配 `stateTmp=32768B`,`outTmp` 为 256B。

**AIV UB(KDA 变体,容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数与事件 | 单份大小 | FP32 路径占用(B) | FP16/BF16 路径占用(B) |
|---|---|---|---|---|---|---|
| `ioTmp` | 定长 512B 标量/向量中转区(≤128 元素) | Dtype | 1(串行，MTE2_V / V_MTE3 / MTE3_MTE2 用 EVENT_ID0) | `512` B | 512 | 512 |
| `stateTmp` | 连续 2 槽，每槽 (64, 128) | Dtype | 2(tile0/tile1 的 Dtype 暂存；非 float Dtype 始终分配，仅 `!stateFp32` 时用于装载/写回转换，槽级 MTE2_V/MTE3_MTE2 事件由 `stateF` 行统一说明) | `64*128*sizeof(Dtype)` B(每槽 16384 B) | 0 | 32768 |
| `qF` | kDim(≤128) | float | 1(归一化后的 Q，整 head 共享) | `512` B | 512 | 512 |
| `kF` | kDim(≤128) | float | 1(归一化后的 K，整 head 共享) | `512` B | 512 | 512 |
| `vF` | vDim(≤128) | float | 1(当前 head 的 V) | `512` B | 512 | 512 |
| `gF` | kDim(≤128) | float | 1(原始 gate → exp(log_gate) 衰减向量) | `512` B | 512 | 512 |
| `dtBiasF` | kDim(≤128) | float | 1(当前 key head 的 FP32 dt_bias 切片) | `512` B | 512 | 512 |
| `onesF` | kDim(≤128) | float | 1(FP32 常量 1，供 sigmoid/L2 的 Div) | `512` B | 512 | 512 |
| `stateF` | 连续 2 槽，每槽 (64, 128) | float | 2(decode tile ping-pong 的 FP32 工作区，V 原地更新；MTE2_V EVENT_ID1/2、MTE3_MTE2 EVENT_ID5/6；prefill 仅用单 tile) | `64*128*sizeof(float)` B(每槽 32768 B) | 65536 | 65536 |
| `product` | (64, 128) | float | 1(Level-0 `MatVecAt`/`MatVec` 乘积累加与外积中间量;3510 VF 路径寄存器驻留,不写本缓冲) | `64*128*4` B | 32768 | 32768 |
| `delta` | 64(每 V 行一个标量) | float | 1(同址的 u32 视图 `deltaU32` 不另占空间) | `4*64` B | 256 | 256 |
| `outF` | vDim(≤128) | float | 1(当前 head 的 FP32 输出暂存) | `512` B | 512 | 512 |
| `reduceTail` | 64 | float | 1(非 128 的 K 维归约尾块) | `4*64` B | 256 | 256 |
| `deltaBlocks` | (64, 8)(每标量广播为 32B 块) | float | 1(`Brcb` 展开，同址 u32 视图不另占空间) | `64*32` B | 2048 | 2048 |
| `scalarF` | 128 | float | 1(标量归约结果；`LoadHeadScalars` 槽 0=`exp(A_log)`、槽 64=`sigmoid(beta)`) | `4*128` B | 512 | 512 |
| `outTmp` | vDim(≤128) | Dtype | 1(decoupled 输出独立 MTE3 暂存，非 float 降精度目标，EVENT_ID7) | `128*sizeof(Dtype)` B | 512 | 256 |
| **合计** | | | | | **105984** | **138496** |

**占用汇总(KDA 变体,字节数):**

| 存储级 | 硬件容量 | FP32 占用 | 占比 | FP16/BF16 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 block) | 192 KB(196608 B) | 105984 B | 53.9% | 138496 B | 70.4% |

要点:

- **UB 是唯一使用的存储级**(纯 AIV,无 cube);KDA 变体最紧的是 FP16/BF16 路径 70.4%,仍比基础变体的 87.0% 更宽松。两路径最大的缓冲都是 `stateF` 的 65536 B(两块 64×128 FP32 槽,合计占整块 UB 的 1/3),其次是 `product` 的 32768 B;FP16/BF16 路径还有 `stateTmp` 的 32768 B,这三者合计 131072 B,占整块 UB 的 66.7%。
- FP32 路径占用 105984 B,比 FP16/BF16 路径少 32512 B:完全省去 `stateTmp` 的 32768 B,`outTmp` 则多 256 B。差异只来自 dtype 模板分支,不来自运行 shape。
- KDA 的 ping-pong 没有通过复制两份独立 `stateF`/`stateF2` 变量实现,而是把一块 `stateF` 按 tile 切成两个槽;`stateTmp` 同理。缓冲容量自检:上表各路径占用之和分别为 105984 B 与 138496 B,与汇总表逐字节一致,且均不超过 `UB_SIZE=196608 B`。
- 容量断言来自 `Init` 末尾的 `assert(off <= UB_SIZE)`;KDA 的 decode 与 prefill 共用该布局,占用不随 batch、实际 K/V 或阶段变化。

## 验证

- 基础变体:`tests/kernels/test_recurrent_gated_delta_rule_paged.py` 验证 dtype、分组头、维度、raw-table 页选择和非法 descriptor;`tests/kernels/test_gdn_prefill_paged.py` 校验 fresh/续算/ragged/空段、混合单/多 token、null 页、分组头、pitch 与跨阶段交接;`tests/kernels/test_gdn_native_pages.py` 覆盖 decode 与 conv1d 组合页路径。
- KDA 变体:`tests/kernels/test_recurrent_gated_delta_rule_kda_paged.py` 覆盖 decode/prefill 的数值、dtype/state 精度、页表与非法输入。`tests/kernels/test_recurrent_kda_slot_reuse.py` 是本 PR 新增的槽位复用回归:覆盖 `{bfloat16,float16,float32} × {state_fp32=False,True} × batch∈{8,16,32} × vDim∈{64,128}` 的解耦路径,每个配置先预热再复位 state 连续执行 5 次 eager launch,校验输出与更新后 state(且 page 0 保持原值),用于捕获 MTE2 提前覆写尚未写完的 state 槽、以及每槽事件标志跨 launch 泄漏;`test_early_load_fp32_state` 另以 BF16 激活、FP32 state、K=V=128 扫描 `batch∈{1,8,16,32,48,64}`(含 `earlyLoad` 阈值 `batch>=16` 两侧及非解耦 batch=1),验证提前装载门控行/state DMA 与 L2/decay prologue 重叠后的数值和事件收支。

## 关键代码位置(KDA 变体)

以下 KDA 头文件超过 1000 行,仅定位理解 ping-pong 与输出写回最关键的函数入口(均相对 `xlite/`,不使用行号):

- 主递推与 ping-pong 编排:`csrc/kernels/recurrent_gated_delta_rule_kda_paged.h` 的 `RecurrentGatedDeltaRuleKdaPaged::ProcessHead`(含 `earlyLoad`、每个 tile 的等待/衰减/外积更新/输出,以及首行输出前的 `WaitOutBufferBeforeWrite`)。
- MTE2 生产者:`RecurrentGatedDeltaRuleKdaPaged::IssueTileLoad`(按槽等待上一 MTE3 写回、搬入 `stateF`/`stateTmp` 对应槽、只 `SetFlag<MTE2_V>` 后返回)。
- 装载消费与升精度:`RecurrentGatedDeltaRuleKdaPaged::WaitTileLoad`(消费本槽 `MTE2_V`,非 FP32 state 时在 `stateTmp[slot]` → `stateF[slot]` 间转换)。
- MTE3 排空与槽位发布:`RecurrentGatedDeltaRuleKdaPaged::StoreTile`(按需降精度、发起 `stateF`/`stateTmp` 对应槽写回,并在 decoupled 模式置 `MTE3_MTE2(EVENT_ID5/6)` 与 `pendingStore`)。
- 输出独立写回:`RecurrentGatedDeltaRuleKdaPaged::StoreOutDecoupled`(非 float 经 `outTmp`、float 直接用 `outF`,只置 `MTE3_V(EVENT_ID7)` 后返回;与 `OutStoreWait`/`DrainSlotFlags` 配套保证输出缓冲复用和退出排空)。
- 3510 计算快路径:`ApplyDecayVF`(文件内模板)、`kernel_macro.h` 的 `MatVecRowReduceVF`/`OuterProductAccVF`;`ApplyDecayAt`/`MatVecAt` 以 `stateF + rowOff` 为 tile 基址,外积列分块以 `stateF + rowOff + col` 为状态地址。prefill 的 `ApplyDecay`/`MatVec` 包装仍以 `stateF` 为基址,内联外积也直接作用于单份 `stateF`。
