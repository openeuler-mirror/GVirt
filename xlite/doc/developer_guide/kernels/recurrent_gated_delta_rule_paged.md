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

实现在 `csrc/kernels/recurrent_gated_delta_rule_paged.h` 的 `RecurrentGatedDeltaRulePaged`(模板类,decode 入口 `Process` → `ProcessHead`,prefill 入口 `ProcessPrefill`)。全程 FP32 计算:FP16/BF16 输入经 `LoadVector`/`LoadState`(MTE2 + `ConvertInput`,即 `Cast` 升精度)进 UB,写出经 `ConvertOutput`(`Cast` 降精度;两 dtype 的舍入拼写语义同为就近偶——CANN RoundMode 文档,但 dav_c220 仅为 f32→f16 实现 CAST_NONE 拼写,f32→bf16 须用 CAST_RINT)降回原 dtype(`ioTmp`/`stateTmp` 中转)。类内 `ConvertInput`/`ConvertOutput` 是 `kernel_macro.h` 共享 helper 的薄适配:把元素数拆 `fullRepeat`/`tailLen`,精确写 count 个 lane(全 repeat 走 `isSetMask=false` 读环境掩码、尾段 `SetMask`/`ResetMask` 自恢复),环境全窗由 Init 入口 pin 与 `MatVec` 退出恢复契约保证。

### 任务划分与 UB 状态驻留

- **decode**(`ProcessHead`):任务 = `batch × Hv`,AIV 按 `idx = block_idx; idx < batch*vHeads; idx += block_num` 轮转。每个任务顺序处理该 head 的 `vDim/64` 个 64 行 V tile。
- **prefill**(`ProcessPrefill`):任务 = `batch × Hv × (V/64)`,`task = block_idx; task < batch*vHeads*tiles; task += block_num` 三维展平(请求 / head / V tile)。state 的一个 64 行 tile 全程驻留 UB,按页表契约提交——legacy 单列表在段末一次 `StoreState`;widened MTP 表每 token 快照到 col `1+(t-start)`、最终 token 回退 col 0(见上文参数节)——Q/K 无需 repeat-interleave,SSM 无需 VK/KV 转置或全局临时状态。

每 64 行 tile 的 FP32 state 缓冲(`stateF`/`stateF2` 各 `64×128×4B`)按 K=128 上限分配;`K=128` 与 UB 容量校验由 `assert(off <= UB_SIZE)` 保证。

### DMA / 计算重叠

- **decode**:state tile 双缓冲乒乓(`EVENT_ID3/4`):计算第 `t` 个 tile 前 `LoadStateIssue` 预取第 `t+1` 块(`LoadStateFinish` 等待并按需转 FP32),当前块计算完立即 `StoreStateIssue` 异步写回 GM——写回入队后以同号 `SetFlag<HardEvent::MTE3_MTE2>` 报告缓冲空闲,下一次 `LoadStateIssue` 以 `WaitFlag<HardEvent::MTE3_MTE2>` 等 DMA 写完(循环前对两个 eid 预置该方向 `SetFlag`,循环后两条 `WaitFlag` 等末次写回;`FinishStore` 的 `EVENT_ID0` 排空只用于 `StoreVector`/`StoreState` 串行路径,不参与此乒乓)。
- **prefill**:
    - **门控批量预取**(`LoadGates`):每 `gateChunk = MIN(256, GATE_CAP/Hv)` 个 token 的 `exp(g)` 与 beta 一次成批搬入 UB 行 `decayRow`/`betaRow`(FP32,元素数 `n*Hv <= GATE_CAP`),避免逐 token 标量读 GM;
    - **q/k/v 乒乓预取**(`PrefetchIssue`/`PrefetchFinish`):FP16/BF16 经 `qStage/kStage/vStage` 中转,计算 token `i` 时预取 `i+1` 的三组输入,GM 加载与 V 计算重叠;每 token 的 64 行输出经 `StoreVector` 逐 token 写回;
    - state 单份驻留(`stateF`),仅段末一次提交。

### 核心向量步骤(单 token,`ProcessHead` / `ProcessPrefill` 内联)

1. `Muls` state 衰减 `S *= exp(g)`(整 tile 64×K 一次包络);
2. `MatVec`(Level-0 `Mul` + `WholeReduceSum` 行归约,K=128 时折半 `Add` 再归约)得 `S@k`;列循环采用"pin 一次掩码窗口 + `isSetMask=false` 读取"的发射策略(整 64 列循环入口一次 `set_vector_mask({full,0})`,奇数 kDim 尾块单独 pin 尾窗并随后恢复全窗),退出时统一恢复全窗——后续 Level-0 批量读者与共享 Convert 适配器依赖该退出契约;
3. `Sub`/`Muls` 计算 `Delta = beta*(v - S@k)`(64 行逐元素);
4. `Brcb` 把每个 Delta 标量广播为 32B 块,Level-0 `Mul`+`Add` 外积更新 `S += Delta ⊗ k`(分离规避 A2 vmadd 广播冒险);
5. `MatVec(state, q/sqrt(K))` 得 64 行输出。

以上 1–5 为 Level-0(membase)形态,即 910B/dav C220(2201)路径;dav_3510(C310)上热点段改写为寄存器驻留 VF 快速通道(`#if __NPU_ARCH__ == 3510` 守卫,2201 路径逐字保留),分离 `Mul`/`Add` 保持 Level-0 操作序、活跃 lane 与之逐位一致:

- **`MatVec` → `MatVecRowReduceVF`**(`csrc/kernels/kernel_macro.h` 的 `MatVecRowReduceVF`,模板 `<T, FOLD, TAIL>`):64 行 × kDim 行点积全程寄存器驻留,不再逐 op 往返 UB;kDim==128 走 FOLD(寄存器内折半 `Add` 后单棵归约树)、kDim>64 走 TAIL(头/尾块各自归约再单 lane 相加)、kDim≤64 单块——与 Level-0 的三条归约形态一一对应。行和经 `Reg::Reduce<SUM>`,3510 上 membase `WholeReduceSum` 内部同为 `LoadAlign + Reg::Reduce + StoreUnAlign`,归约同一条 vcadd、同树形。调用点按 kDim 三态分派,退出统一恢复全窗并 `PipeBarrier` 排水 VF 标量存,维持上述退出契约;
- **delta 外积(步骤 4)→ `OuterProductAccVF`**(`csrc/kernels/kernel_macro.h` 的 `OuterProductAccVF`):delta 标量行经 `LoadDist::DIST_BRC_B32` 广播载入寄存器,`state[r] += delta[r]*k[c]` 分离 `Mul`/`Add` 后写回,64 列分块(full 段 64 列 + 尾块);
- KDA 变体的 per-k 衰减 `ApplyDecay` 在 3510 上另有文件内模板 `ApplyDecayVF`(见「KDA safe-gate 变体」)。

### 页语义与边界处理

initial 为零时忽略原页内容,从零状态开始;非零时从当前页继续。空段不改变页面。零或负页号输出零且不更新 state(vLLM 的 0 页为 null block,不解引用);有效正页号必须在页范围内,各请求的有效写入页不能重叠。decode raw-table 行的 `cached_lens <= 0` 视为 padding,不访问 state。所有 tensors 位于 Runtime 的 NPU;Python binding 同步,模型层 C++ launch 使用 Runtime stream 不额外同步。

### 片上缓冲分配与占用汇总(AIV UB)

`RecurrentGatedDeltaRulePaged::Init`(`csrc/kernels/recurrent_gated_delta_rule_paged.h`)从 UB 偏移 0 顺序排布全部缓冲,decode 与 prefill 两个入口共用同一布局,`assert(off <= UB_SIZE)` 是容量断言。布局对维度定长:计算/中转缓冲按 host 上限 K=128、64 行 V tile(V≤128)分配,门控行按 `GATE_CAP = XLITE_GDN_GATE_CAP = 4096`(`csrc/gdn_metadata.h` 的 `XLITE_GDN_GATE_CAP`)个 FP32 元素分配——占用与头数/K/V 的具体取值无关,任意合法配置(如 Hk=16、Hv=32、K=128、V=128 的 GDN 模型)占用相同。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`);`__NPU_ARCH__ == 3510`(C310)为 248KB 可用(256KB bank 总量保留 8KB),下表按约束侧 C220 的 192KB 计。dtype 记法:模板 `Dtype` 为激活类型,FP32 路径 `<float>`、FP16/BF16 路径 `<half|bfloat16_t>`(2B,另增 fp16/bf16 转换暂存区);两路径同取上述定长布局,占用差异仅来自 dtype——FP32 路径下五个转换暂存区(`stateTmp`/`stateTmp2`/`qStage`/`kStage`/`vStage`)分配量为 0(`Init` 的 `std::is_same<Dtype, float>` 条件分支,指针与后继缓冲别名但从不使用),下表以 0 计入合计。

**AIV UB(容量 192KB,每 block 一份)**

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

**占用汇总**(字节数):

| 存储级 | 硬件容量 | FP32 占用 | 占比 | FP16/BF16 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 block) | 192 KB | 137728 B | 70.1% | 171136 B | 87.0% |

要点:

- **UB 是唯一使用的存储级**(纯向量递推,无 cube),FP16/BF16 路径 87.0% 最紧:双份 64×128 FP32 state(`stateF`/`stateF2`,65536 B)+ `product`(32768 B)+ 双份 fp16 状态转换暂存(`stateTmp`/`stateTmp2`,32768 B)合计约 77%(占 FP16/BF16 总占用;按 UB 容量计为 66.7%),是占用大头——这是 64 行 V tile + K=128 上限定长分配的直接结果,`assert(off <= UB_SIZE)` 即容量来源(源码注释"64 V rows keep even K=128 well below the A2 192 KiB UB limit"的落点);
- `decayRow`/`betaRow` 各 16384 B(GATE_CAP=4096 个 FP32 元素)是第二大头,支撑 prefill 的批量门控预取;host 侧 prefill 约束 `Hv <= XLITE_GDN_GATE_CAP`(见上文约束段)正来自这对行缓冲;
- FP32 路径省去全部转换暂存(比 FP16/BF16 少 33408 B,占 70.1%);FP16/BF16 增加 `stateTmp`×2 与 `qStage`/`kStage`/`vStage` 三段;
- decode 的状态乒乓(EVENT_ID3/4)与 prefill 的 token 乒乓(EVENT_ID0)共用这一静态布局,占用不随执行阶段与请求规模变化。

## 关键代码位置

- 主递推入口(基础变体):`csrc/kernels/recurrent_gated_delta_rule_paged.h` 的 `RecurrentGatedDeltaRulePaged::ProcessHead`(decode 单 token 递推,按 64 行 V tile)与 `RecurrentGatedDeltaRulePaged::ProcessPrefill`(packed 变长 prefill 递推,快照列契约)
- DMA/计算重叠:`RecurrentGatedDeltaRulePaged::LoadStateIssue`/`LoadStateFinish`/`StoreStateIssue`(decode 状态双缓冲乒乓)与 `LoadGates`/`PrefetchIssue`/`PrefetchFinish`(prefill 门控批量预取 + q/k/v 逐 token 乒乓)
- 核心向量步骤:`RecurrentGatedDeltaRulePaged::MatVec`(2201 Level-0 行归约 + 掩码退出契约;3510 走 `csrc/kernels/kernel_macro.h` 的 `MatVecRowReduceVF`)与 delta 外积段(2201 `Brcb` 广播 + `Mul`/`Add`;3510 走 `OuterProductAccVF`,见上文「核心向量步骤」)
- KDA 变体:`csrc/kernels/recurrent_gated_delta_rule_kda_paged.h` 的 `RecurrentGatedDeltaRuleKdaPaged`(`ApplyDecay` 的 K 行衰减——2201 `KdaMask` 位掩码对 / 3510 文件内 `ApplyDecayVF`、`L2Norm`/`SigmoidLane`/`LoadScalarF32`)
- host 约束与 launch:`csrc/op.cpp` 的 `XliteOpRecurrentGatedDeltaRulePaged` 与 `RecurrentPrefillImpl`(K/V 维度校验、raw 块表/`stateFp32`/`gateFp32` 分派)

## KDA safe-gate 变体

KDA safe-gate 用同一骨架的变体入口（当前 GLM-5.3-Flash 使用）,复用页寻址、MatVec 归约与 64 行 V tile(`csrc/kernels/recurrent_gated_delta_rule_kda_paged.h` 的 `RecurrentGatedDeltaRuleKdaPaged`),差异对应 native `run_recurrent_kda` 契约:

- **beta 原始输入**:kernel 内 fp32 `sigmoid(b)`(native `beta_is_preprocessed=False`),不再要求调用者预处理;
- **safe_gate 按 K 行衰减**:gate 输入为原始 `[T, Hk*K]`(逐 K head 逐维,dtype 须与激活一致,host 拒绝 FP32 gate),kernel 内 fp32 计算 `gate = lowerBound * sigmoid(exp(A_log[h]) * (g1 + dt_bias))`,按 K 行施加 log-decay(state 每 K 行一个 `exp(gate[k])` 广播 `vmul`),而非基础变体的每 head 标量 `g`;
- **A_log / dt_bias 参数**:`a_log` 为 FP32 `[Hk]`、`dt_bias` 为 FP32 `[Hk*K]`(host 校验,`csrc/op.cpp` 的 `XliteOpRecurrentGatedDeltaRuleKdaPaged`);
- **L2 归一化核内完成**:q/k 在 kernel 内做 `rstd = rsqrt(sum(x^2) + norm_eps)` 归一化(基础变体要求调用者预归一化),q 额外乘 `scale` 标量;
- **实现面已迁移 AscendC(路线 A)**:函数骨架、UB 布局(字节偏移逐字节一致)与事件编排保持不变,仅逐条调用替换——对齐拷贝直调共享 `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(源/宿以 `UbView`/`GmView` 包装),`convert_input` 升精度直调共享 `ConvertInput`(repeat 取包络计数,`isSetMask=false` 读调用方 pin 的全窗),`convert_output` 降精度保留内联逐 dtype `Cast` 分派(f16 `CAST_NONE`、bf16 `CAST_RINT`;两拼写语义同为就近偶,dav_c220 仅为 f32→f16 实现 CAST_NONE 拼写;Level-0 false 读全窗,由 `MatVec` 退出恢复保证),`vbrcb` → `Brcb`(delta/deltaBlocks 同址 uint32 双视图),`vector_dup` → `Duplicate`;批量数学(`SigmoidLane` 的 sigmoid 链、`LoadScalarF32`、`L2Norm` 的 eps/sqrt/div 链、delta 的 `Sub`/`Muls`)、清零 `Duplicate` 与降精度 `Cast` 均为 Level-0 `isSetMask=false` 形式读取入口 pin 的全窗(repeat 仍取 repeat×64 包络);行广播/跨步 `Mul`(`ApplyDecay` 的 K 行衰减、`MatVec` 列循环;src1 repeat stride=0 广播、行跨步 repStride)逐 64 列以 `KdaMask` 位掩码对发射(`mask[0]`=lane 0..63、`mask[1]`=lane 64..127),`MatVec` 的 `WholeReduceSum` 以寄存器写形态归约、退出前统一恢复全窗(供后续 false 形读者,CCE 时期末端恢复的等价物);上述 `ApplyDecay`/`MatVec` 的 Level-0 形态适用 910B/dav C220,dav_3510 上 `ApplyDecay` 改为文件内寄存器驻留模板 `ApplyDecayVF`(逐 64 列分块,64 行 `state[r,k] *= gF[k]`,活跃 lane 与 KdaMask 形态逐位一致)、`MatVec` 改为共享 `MatVecRowReduceVF`(同「核心向量步骤」的 3510 快速通道),退出同样恢复全窗;单条 `vcadd` → `WholeReduceSum`(dav_c220 impl 直落同一条 `vcadd`);入口 `set_mask_norm`+`set_vector_mask(-1,-1)` 为承载 pin(大量 false 形读者直接读它),核信息用裸内建 `block_idx`/`block_num`(纯 AIV,subblockdim==1);共享的 `kernel_macro.h` 树归约 `ReduceSum` 有 `LocalTensor` 与裸指针两个并存重载,KDA 变体的 `L2Norm` 以裸 `__ubuf__` 指针实参调用裸指针重载(`ReduceSum<float>(scalarF, product, kDim)`,自管掩码并以 `ResetMask` 全窗退出);UB 标量读(`scalarF` 的 beta/rstd/A_log 结果)为裸 `__ubuf__` 下标解引用(`scalarF[0]`,排序由邻接 V_S/S_V 事件对保证);GM 侧 `starts`/`initial` 经入口局部 `GlobalTensor` + `GetValue`,页表(`indicesGm`)为裸 `__gm__` 下标直读,`a_log`/`dt_bias` 经 `GmView` DMA 进 `scalarF`/`dtBiasF` 后按 UB 裸读消费。

入口与基础变体一一对应:`recurrent_gated_delta_rule_kda_paged`(decode,raw 块表同样支持 `cached_lens`/`state_block_size`/`aligned`)与 `recurrent_gated_delta_rule_kda_prefill_paged`(packed prefill,`starts`/`initial` 契约相同)。维度约束与基础变体一致(K 16 的倍数 ≤128,V 64 的倍数 ≤128,Hk 整除 Hv);dtype 实例同为 FP32/FP16/BF16 三套(`csrc/kernels/recurrent_gated_delta_rule_kda_paged_{float,float16_t,bfloat16_t}.cpp`、`recurrent_gated_delta_rule_kda_prefill_paged_{float,float16_t,bfloat16_t}.cpp`)。测试见 `tests/kernels/test_recurrent_gated_delta_rule_kda_paged.py`。

## 验证

`tests/kernels/test_recurrent_gated_delta_rule_paged.py` 验证 dtype、分组头、维度、raw-table 页选择和非法 descriptor;`tests/kernels/test_gdn_prefill_paged.py` 对独立 FP32 recurrence 校验 fresh/续算/ragged/空段、混合单/多 token、null 页、分组头、pitch 与跨阶段交接;`tests/models/gdn_paged.py` 验证小型混合模型的 V1/V2 metadata 和分段执行一致性。

## AscendC 迁移备注（路线 A，2026-11-26）

> 注:本节记录迁移时点(2201 路径)的逐条映射;dav_3510 的 `MatVec`/delta 外积/KDA
> `ApplyDecay` VF 快速通道为后续提交,当前形态见上文「核心向量步骤」与 KDA 节。

本内核已按路线 A 从 CCE 内联 API 迁移到 AscendC 官方 API：函数骨架、UB
布局（0 基累计偏移逐字节不变，含 FP32 路径五个转换暂存区 0 增量的 `std::is_same`
条件分支）、事件/栅栏编排（decode 状态乒乓 `EVENT_ID3/4`、prefill 门控与 token
乒乓 `EVENT_ID0`、标量读 V_S/S_V、float beta 直达 MTE2_S，顺序逐条不变）、
`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构向量核守卫、`#else` 空桩与 `RECURRENT*_FUNC_DEFINE` 入口宏全部保留，
launch stub 签名不变；仅逐条替换调用面。本核为纯 AIV 向量核（两入口均以
`rt.aivNum` launch，无 KERNEL_TASK_TYPE/subblockdim 配置，subblockdim==1），
核几何用裸内建 `block_idx`/`block_num`（跨核回归后与迁移前同拼写，MIX 陷阱
不适用）。
逐条映射如下：

| 迁移前(CCE) | 迁移后(AscendC) |
|---|---|
| `(__ubuf__ T *)off` 裸指针成员（Init 累计偏移） | 迁移期曾为 `LocalTensor<T>(TPosition::VECCALC, off, 容量)` 三参构造拷贝赋值;auto-sync 修复后回归裸 `__ubuf__` 指针成员（UB 偏移逐字节不变），使用处以 `UbView(指针, 元素包络)` 绑定常量位置视图（成员张量的 position 是运行期加载,会让 DataCopy 包装器的 constexpr 位置分派失效,`--cce-auto-sync` 为每条搬运插入同步/控制字） |
| `__gm__ Dtype *q/k/v/beta/g/out` 指针算术 | 迁移期曾为 `GlobalTensor<Dtype>` 入口 `SetGlobalBuffer` 一次;auto-sync 修复后回归裸 `__gm__` 指针成员,搬运源/宿在使用处以 `GmView` 包装 |
| `(__gm__ float *)gGm`（gateFp32 读法）/ `(__gm__ float*)stateGm`（stateFp32 读法）/ `(__gm__ Dtype*)stateGm` 双视 | 同址双绑定保持裸指针形态：`gGm`/`gGmF32`、`stateFloatGm`/`stateDtypeGm` 各按具体类型指同一 GM 地址（dtype 各一个指针） |
| `__gm__ int32_t *indicesGm/cachedLens` | `indicesGm` 为裸 `__gm__` 指针成员，喂 `GdnStatePage` 时以 `GmView(indicesGm)` 包装（helper 的 table 形参为 `GlobalTensor<int32_t>`），prefill 标量读（快照列寻址）为裸 `__gm__` 下标直读；`cachedLens` 仍为裸 `__gm__` 指针（无张量孪生，仅喂 `GdnStatePage`） |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`（kernel_macro.h helper） | 调用点直调共享 helper（张量签名）；迁移期临时内联的类内 `DmaGmIn`/`DmaUbOut` 分发已删除。**本核 pad 分支可达**（门控标量 2B/4B、`LoadGates` 的 `n*Hv*4` 任意偶数字节），`DataCopyPad` 按 sizeof(T) 选 b32/b16/b8，与原 helper 按 4B/2B 尺寸选 b16/b8 字节载荷逐位一致（同字节不同原语，设备实证） |
| `convert_input`/`convert_output`（共享 helper，tailLen=0 形态） | 类内 `ConvertInput`/`ConvertOutput` 现为 `kernel_macro.h` 共享 helper 的薄适配：把元素数拆 `fullRepeat`/`tailLen`，精确写 count 个 lane（全 repeat 走 `Cast<..., false>` 读环境掩码、尾段 `SetMask`/`ResetMask` 自恢复），不再对 staging 取 repeat 包络越写；升精度 CAST_NONE、降精度 dtype 舍入拼写分派（f16=CAST_NONE、bf16=CAST_RINT，两拼写语义同为就近偶，dav_c220 仅为 f32→f16 实现 CAST_NONE）、float 为 no-op。此前"保留私有实现、防共享裸 vconv 读到 Level-0 部分掩码残留"的顾虑已随 mask 发射改造闭环：Init 入口 pin 全窗、`MatVec` 退出契约恢复全窗，共享 helper 的 false 全 repeat 在每个调用点都读到全窗 |
| `SetMask(N)` + repeat 型 `vmul`/`vadd`（MatVec 列循环、状态更新外积；src1/块广播 repStride=0） | Level-0 `Mul<float, false>`/`Add<float, false>` + `VecMask` 位掩码对 `uint64_t mask[2]`（复刻 kernel_macro.h `SetMask` 寄存器语义：mask[0]=lane 0..63、mask[1]=lane 64..127）+ `BinaryRepeatParams` 逐位平移；发射策略为"pin 一次掩码窗口 + `isSetMask=false` 读取"——整 64 列循环/外积循环入口一次 `set_vector_mask({full,0})`，奇数 kDim 尾块单独 pin 尾窗并随后恢复全窗（repeat 维/块内广播与部分列尾掩码均不可折叠 Level-2，compressor 判据） |
| `vcadd(dst, src, rep, 1, 1, srcRep, 0)`（单条行归约） | `WholeReduceSum<float, false>(dst, src, maskArr, rep, 1, 1, srcRep)`（`isSetMask=false` 读 pin 的窗口）——dav_c220 impl 直落同一条 `vcadd` 逐参 |
| K=128 折半 `vadd(product+64, product, product+64, 64, 1,1,1, 16,16,16)` | Level-0 `Add(..., mask{-1,0}, (uint8_t)64, BinaryRepeatParams(1,1,1,16,16,16))`（norm.h 同形实证） |
| MatVec else 尾 `vadd(dst, dst, reduceTail, 1, …, 8,8,8)`（全掩码连续 repeat=1） | Level-0 `Add<float, false>(dst, dst, reduceTail, fullMask, 1, BinaryRepeatParams(1,1,1,8,8,8))`——读取 `MatVec` 退出恢复的全窗（64 lane，count=1 repeat） |
| `vmuls`/`vsub`/`vexp`（repeat 型全掩码） | Level-0 `Muls`/`Sub`/`Exp` 携 `fullMask`（`isSetMask=false` 读环境全窗），repeat 仍取 repeat×64 包络：q 衰减 `DIV_ROUND_UP(K,64)`；整 tile 缩放 `repeat=K` → `64*K`；`LoadGates` 门控行 `DIV_ROUND_UP(n*Hv,64)`；delta 64 行逐元素 = 1 repeat（`delta[0..63]` 全部是归约的逐行实结果，非 padding） |
| `vector_dup(outF/stateF, 0.0f, rep, …)` | Level-0 `Duplicate<float, false>(…, fullMask, rep, 1, 8)`（`isSetMask=false` 读环境全窗，repeat 取包络） |
| `vbrcb((__ubuf__ uint32_t*)deltaBlocks, (__ubuf__ uint32_t*)delta, 1, 8, 8)` | `Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8))`——`delta`/`deltaBlocks` 各加同址 `LocalTensor<uint32_t>` 双视图；vbrcb 参数序 (dstBlk, dstRep, rep) 原样平移，8 repeat × 每 repeat 8 块 = 64 行块 |
| `bounds[b]`/`hasInitial[b]`/`indicesGm[b]` GM 标量读、`decayRow[0]`/`betaRow[i*Hv+h]` UB 标量读 | `bounds`/`hasInitial` 为入口局部 `GlobalTensor`（`SetGlobalBuffer` 一次）+ `GetValue`；`indicesGm`/`cachedLens` 为裸 `__gm__` 下标直读；UB 读为裸 `__ubuf__` 下标解引用（载荷与 `GetValue` 逐位一致，仅去掉 `__inout_pipe__(S)` 的隐式逐读管线处理，排序由邻接 V_S/S_V 事件对显式保证） |
| `set_flag`/`wait_flag`（MTE2_V/V_MTE2/V_MTE3/MTE3_V/MTE3_MTE2/V_S/S_V/MTE2_S，含 `EVENT_ID3/4` 运行时 ID） | `SetFlag`/`WaitFlag<HardEvent::…>` 逐条平移，事件 ID 与编排不变（运行时 id 实参合法） |
| `pipe_barrier(PIPE_V)` | `PipeBarrier<PIPE_V>()` |
| `set_atomic_none()` | `SetAtomicNone()` |

**掩码发射策略（Level-0 false 形态）**：入口 `set_mask_norm(); set_vector_mask(-1,-1);`
为承载 pin——本核的 `Muls`/`Sub`/`Exp`/`Add`/`Duplicate`/`WholeReduceSum` 等批量指令
均以 `isSetMask=false` 直接读掩码寄存器（不再逐调用发 count-mode 掩码指令），入口把
模式钉在 norm、值钉全窗，防同核上一 kernel 残留 count 模式/部分掩码（掩码态不自恢复）；
部分窗口消费者（`MatVec` 列循环、状态更新外积）先 `set_vector_mask` pin 各自窗口再以
false 形读取，奇数尾块读后恢复全窗。`MatVec` 满足退出契约：每条入口路径在首个读者前
重编寄存器、退出时统一恢复全窗——共享 `ConvertInput`/`ConvertOutput` 适配器与 MatVec
之后的 Level-0 读者都读到全窗（否则 {full,0} pin 泄漏出去会截断跨 128 mask lane 的
混合 dtype Cast）。

**包络计数**：Level-0 false 批量指令的 repeat 统一取 repeat × 64 lane 包络（q/k 缩放
`DIV_ROUND_UP(K,64)`、`LoadGates` 门控行 `DIV_ROUND_UP(n*Hv,64)`；整 tile 缩放/清零
`repeat = K` 恰为精确元素数 64×K，tile 64 行的 delta 逐元素 = 1 repeat 精确 64 lane）。
转换适配器经共享 helper 精确写 count 个 lane（尾段 `SetMask` 掩码自恢复），不再对
staging 取包络越写——消费端按精确 count 读取，尾部 lane 语义不变。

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
