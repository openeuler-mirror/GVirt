# engram_gate

## 功能概述

DeepSeek-V4.1 engram post-wkv 融合 gate + 残差 inject 算子(核内模板 `engram_gate`,见 `csrc/kernels/engram_gate.h`)。它是 `vllm_ascend/ops/triton/engram_gate.py` 的 AIV 对应版本。wkv(一个 matmul)在本算子之外运行;本算子消费其 `[T, (HC+1)*DIM]` 输出(`HC*DIM` 的 key 行 + `DIM` 的 value 行),并将结果写回残差流。

核心数学(每 token `t`、每 hc branch `b`,共 `HC` 个 branch):

```text
rstd   = rsqrt(Σh²/DIM+eps) * rsqrt(Σkey²/DIM+eps)
dot    = Σ(h * (qw*kw) * key) * rstd * DIM^-0.5
mag    = sqrt(max(|dot|, 1e-6))
gate   = sigmoid(copysign(mag, dot))   (dot≥0 → +mag,dot<0 → -mag)
gate   = mask[t] ? gate : 0
out[t, b] = hResid[t, b] + gate * value[t]
```

数学顺序严格镜像 `engram_gate.py`(`enable_fp_fusion=False`):残差 FMA `h + gate*value` 保持为独立的 `vmul`+`vadd`,不收缩为单条 FMA。

## 双基分离(rotate 路径的核心设计)

V4.1 的 engram gate 数学与残差 inject **作用在不同的基上**。这是 `engram_gate.h` 需要两个独立 hidden 输入(`hidden` 与 `hiddenResidual`)的根本原因。

gate 数学(rstd/dot)活在 **original(未旋转)基**,残差 inject 活在 **rotated 基**:

| 量 | 基 | kernel 里如何落地 |
|----|----|-------------------|
| hidden(gate math 的 rstd/dot) | original(未旋转) | `hidden` 参数 = gate-math 基 |
| key | original | kv 前半段,原样用 |
| qw, kw | original | 原样用 |
| gate 数学结果 | original | 在 original 基算完 |
| resid(inject 基) | rotated | `hiddenResidual` 参数 = residual(rotated 基) |
| value | rotated | kv 尾段,直接加到 rotated resid |

caller 负责在 kernel 之外把 hidden 派生到 original 基(对 rotated checkpoint 先 `@ R.T`)、把 residual 留在 rotated 基,再把两者喂给本 op。模型侧如何派生(rotate 总开关 `value_projection_rotated`、`engramRotation` 哨兵、HF config 的 `engram_rotation_config` 字段)属模型集成范畴,待对应 PR 落地时补充链路文档。

当调用方对两个 hidden 传同一张量(unrotated 路径,`hiddenResidual == nullptr`),kernel 退化为仅 AIV 的单 hidden 参考实现:`hiddenResidual` 置空 → `resid` 三目别名 `hidden`(见 `engram_gate` 内 `(hiddenResidual != nullptr) ? hiddenResidual : hidden`)→ `resIn` 槽从 `hidden` 搬运(内容 == `hIn`),FMA 注入基即 `hIn` 内容。

## 输入输出参数

Python 侧调用(`xlite/_C.pyi`,测试 `tests/kernels/test_engram_gate.py` 的 `engram_gate(...)` 调用(关键字 `engram_gate(rt, hidden, kv=`)):

```python
engram_gate(
    rt, hidden, kv, q_weight, k_weight, mask, out, hc_mult, dim, eps, hidden_residual=...
)  # 省略 → 空 → nullptr → alias hidden
```

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpEngramGate`(以 `PickMinBlockNum(rt.aivNum, totalWork)` 个 block 启动,`totalWork = numTokens * hcMult`)。kernel 签名(`csrc/kernels/engram_gate.h` 的 `ENGRAM_GATE_FUNC_DEFINE` 宏,关键字 `engram_gate_##dtype`):

```cpp
engram_gate_<dtype>(GM_ADDR hidden, GM_ADDR hiddenResidual, GM_ADDR kv, GM_ADDR qw, GM_ADDR kw,
                    GM_ADDR mask, GM_ADDR out, uint32_t numTokens, uint32_t hcMult, uint32_t dim,
                    float eps)
```

| GM 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| hidden | 输入 | `[T, HC, DIM]` | bf16 | gate-math basis(unrotated 路径下与 resid 同基);contiguous(stride-1 on DIM) |
| hiddenResidual | 输入 | `[T, HC, DIM]` / 空 | bf16 | residual-stream basis(may == hidden);nullptr ⇒ alias hidden(`resid` 裸指针三目别名 `hidden`,`resIn` 从 `hidden` 搬运) |
| kv | 输入 | `[T, (HC+1)*DIM]` | bf16 | **interleaved,非 `[T, HC, DIM]`**:见下文 |
| qw, kw | 输入 | `[HC, DIM]` | bf16 | per-branch 常量(依赖 branch,不依赖 token) |
| mask | 输入 | `[T]` | int32 | nonzero = active(bool/uint8 不受 XDtypeOf 支持) |
| out | 输出 | `[T, HC, DIM]` | bf16 | `hResid + gate[t,b]*value[t]`;caller 可原地写回 residual(`out == hiddenResidual`) |

**kv 的 interleaved 布局**(与 hidden 的 `[T, HC, DIM]` 不同):

```text
kv[t] = key[t,0:DIM] | key[t,1:DIM] | ... | key[t,HC-1:DIM] | value[t,:DIM]
        |<-------------- HC*DIM ------------>|  |<------ DIM ------>|
```

- key 是 per-branch(`[T, HC, DIM]`),按 branch 偏移取址。
- value 是 **shared across ALL branches**(逻辑 `[T, DIM]`,broadcast 到 `[T, HC, DIM]` 经 `gate[t,b]*value[t]`)。
- 指针算术:`gmKey = kv + t*(HC+1)*DIM + branch*DIM`(per-branch 偏移);`gmVal = kv + t*(HC+1)*DIM + HC*DIM`(固定尾部,所有 branch 共用同一行 value)。value 不随 branch 变是省带宽的关键。

对应 triton kernel(`vllm_ascend/ops/triton/engram_gate.py` kernel 主体的 `value = load(kv + token*stride + HC*DIM + col)`),以及测试 oracle(`tests/kernels/test_engram_gate.py` 的 `torch_engram_gate`)的 `kv[:, HC*DIM:]` 取 `[T, DIM]`。

## 每个 work item 的量

一个 work item = 一个 (token, branch) pair。kernel 内同时只活一个 work item。

**向量量**(全 DIM 宽,活于 UB ping-pong 槽):

| 量 | 逻辑 shape | UB buffer | dtype 流向 |
|----|-----------|-----------|-----------|
| h(hidden, gate-math basis) | `[DIM]` | `hIn[curr]` | bf16 → fp32(calcH) |
| key | `[DIM]` | `keyIn[curr]` | bf16 → fp32(calcKey) |
| value | `[DIM]` | `valIn[curr]` | bf16 → fp32(FMA 时转) |
| hResid(residual basis) | `[DIM]` | `resIn[curr]` | bf16 → fp32(resIn 恒用独立槽;nullptr 时 resIn 从 hidden 搬运) |
| qw, kw | `[DIM]`(本 branch) | `qwIn`,`kwIn`(两个独立 bf16 槽)→ `qwF`/`calcKey` | bf16 → fp32 |
| qw·kw | `[DIM]` | `qwF` | fp32(qw·kw 预乘;每个 work item 经 ID4 重新载入该 branch 的 qw/kw 并预乘,槽位复用) |
| out = hResid + gate·value | `[DIM]` | `outIn[curr]`(转回 bf16 后) | fp32 → bf16 |

**标量量**(单 fp32,从全 DIM 向量 reduce 出,每个 (t,b) 产生一个):

```text
hh=Σh²  kk=Σkey²  hk=Σ(h·(qw·kw)·key)  rstdH rstdK rstd dot mag gate
```

每个标量落到独立的 32B UB word(`scalarRstdH`/`scalarRstdK`/`scalarMag`/`scalarGate`),使 V 的下一次写不会与 S 的待读 race。sigmoid 用标量除法 `1.0f / *scalarGate`(UB 裸指针标量解引用,见 `engram_gate` 内 gate 推导段),无需 ones 向量缓存。

## UB 预算

C220(`__DAV_C220_VEC__`,2201/A3,`__NPU_ARCH__ != 3510`)下 `UB_SIZE = 196608`(192KB,`csrc/kernels/kernel_param.h`;NpuArch 3510 侧为 253952 = 248KB 可用,256KB bank 总量预留 8KB)。取 `Dtype=bf16`(2B)、`DIM=5120`(V4.1 hidden_size):`dtypeLen = ROUND_UP(5120×2, 32) = 10240` B (10KB);`f32Len = ROUND_UP(5120×4, 32) = 20480` B (20KB);标量槽 = `ROUND_UP(4, 32) = 32` B。

### 片上缓冲分配与占用汇总(AIV UB)

`engram_gate` 为纯 AIV 向量核 kernel,片上缓冲全部在 UB(不使用 L1/L0A/L0B/L0C):`csrc/kernels/engram_gate.h` 的 `engram_gate` 自偏移 0 顺序累进排布(各段按 `UB_BUF_ALIGN_SIZE=32B` 向上取整),末尾 `assert(off <= UB_SIZE)` 防溢出。dtype 记法:模板实参 `Dtype` 为行元素类型,唯一实例化 `engram_gate_bfloat16_t`(`csrc/kernels/engram_gate_bfloat16_t.cpp`)固定 bf16 2B,fp32 scratch/标量槽恒为 float,故单占用列。典型模型配置取 DeepSeek-V4.1:hidden_size `DIM=5120`、HC 分支按 `[T, HC, DIM]` 布局;kernel 内同时只活一个 work item(一个 (token, branch) pair),整行 `[DIM]` 不切块。

**AIV UB(容量 192KB,每 block 一份;DIM=5120、bf16)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 典型配置占用(B) |
|---|---|---|---|---|---|
| `hIn0/1` | `(DIM,)` hidden 行(gate-math 基) | Dtype(bf16) | 2(事件 ID0/1,V↔MTE2 h/key 载入族) | `ROUND_UP(dim*sizeof(Dtype),32)` = 10240 | 20480 |
| `keyIn0/1` | `(DIM,)` key 行 | Dtype(bf16) | 2(同 hIn 的 ID0/1 族) | 同上 = 10240 | 20480 |
| `valIn0/1` | `(DIM,)` value 行(共享尾段) | Dtype(bf16) | 2(事件 ID5/6,V↔MTE2 val/res 载入族) | 同上 = 10240 | 20480 |
| `resIn0/1` | `(DIM,)` residual 行(恒占位;nullptr 时从 hidden 搬运,内容 == hIn) | Dtype(bf16) | 2(同 valIn 的 ID5/6 族) | 同上 = 10240 | 20480 |
| `outIn0/1` | `(DIM,)` 输出暂存 | Dtype(bf16) | 2(事件 ID2/3,V↔MTE3 写出族) | 同上 = 10240 | 20480 |
| `qwIn` | `(DIM,)` qw 暂存 | Dtype(bf16) | 1(事件 ID4,qw/kw 共享槽计数信号量) | 同上 = 10240 | 10240 |
| `kwIn` | `(DIM,)` kw 暂存 | Dtype(bf16) | 1(同 ID4) | 同上 = 10240 | 10240 |
| `qwF` | `(DIM,)` qw·kw 预乘 | float | 1 | `ROUND_UP(dim*4,32)` = 20480 | 20480 |
| `calcH` | `(DIM,)` h 侧计算 scratch | float | 1 | 同上 = 20480 | 20480 |
| `calcKey` | `(DIM,)` key 侧计算 scratch(kw 先转入,再被 key/val 复用) | float | 1 | 同上 = 20480 | 20480 |
| `scalarRstdH`/`scalarRstdK` | `(1,)` rstd 落点 ×2 | float | 各 1(V↔S 事件 EVENT_ID0 落点) | `ROUND_UP(4,32)` = 32 | 64 |
| `scalarMag`/`scalarGate` | `(1,)` mag/gate 落点 ×2 | float | 各 1(同 EVENT_ID0) | 同上 = 32 | 64 |
| **合计** | | | | | **184448** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 典型配置占用 | 占比 |
|---|---|---|---|
| UB(每 AIV block) | 192 KB | 184448 B | 93.8% |

要点:

- **UB 是唯一使用的片上存储级,也是最紧的一级**:DIM=5120、bf16 下 `off` 终值 184448 B(180.125KB),余量 `UB_SIZE - off = 12160 B`(11.875KB);容量由 kernel 侧 `assert(off <= UB_SIZE)`(`csrc/kernels/engram_gate.h` 的 `engram_gate`)与 host 侧镜像校验双重把守——`EngramGateUbNeed`(`csrc/op.cpp`)按同一布局(12 个 bf16 行槽 + 3 个 fp32 scratch + 4 个标量槽)计算,`EngramGateUbNeed(dim, 2) + 512 > UB_SIZE` 即 fail-closed 抛错(含 512B 余量);
- bf16 行槽合计 122880 B(12 × 10240,占 66.6%)是绝对大头,其中 5 组 ping-pong(h/key/val/res/out)共 102400 B(55.5%);fp32 scratch(qwF/calcH/calcKey)合计 61440 B(33.3%);4 个标量槽仅 128 B;
- 两个浪费点(若后续要腾空间):4 个标量槽各占 32B 实际只用 4B(对齐必须,浪费 112B);`resIn0/1`(合计 20KB)在 nullptr 路径搬运的内容 == hIn(多一次 10KB GM→UB DMA,结果正确但冗余);
- `dim` 是唯一显著影响占用的运行期参数(各段大小均按 `dim` 线性取整);`dim % 64 == 0` 与 UB 预算均由 host(`csrc/op.cpp` 的 `XliteOpEngramGate`)fail-closed 校验。

## rotate / model-layer 集成链路

本 PR 只含 standalone op(kernel + host op + 绑定 + 测试),不含 `xlite.py`/`_C.cpp`/`model.cpp` 的模型侧集成。kernel 无 `rotated` 分支:`hiddenResidual == nullptr` 时 `resid` 裸指针三目别名 `hidden`、`resIn` 从 `hidden` 搬运(见上文 UB 预算与 kernel 注释),非空时按 `hiddenResidual` 取址。模型侧如何派生 un-rotated hidden / rotated residual 并调用本 op(rotate 总开关 `value_projection_rotated`、`engramRotation` 哨兵、`XliteOpEngramGate` 在 `model.cpp` 的调用点)属模型集成范畴,待对应 PR 落地时补充链路文档。

## 测试

`tests/kernels/test_engram_gate.py` 以纯 torch oracle(`torch_engram_gate` / `torch_engram_gate_rotated`,镜像 `vllm_ascend/ops/triton/engram_gate.py` kernel 主体的未融合 FP32 顺序)做验收,`rtol=1e-2, atol=1e-3`,覆盖:

- **unrotated 路径**(`hidden_residual` 省略 → nullptr → alias hidden,退化为仅 AIV 单 hidden 参考实现):`run_test`,case 覆盖 decode(T=1)、prefill(T=8, 41)、小 DIM=128 reduce sanity,bf16 only。
- **rotated 路径**(distinct hidden vs hidden_residual,mirrors `value_projection_rotated`):`run_test_rotated`,构造 un-rotated hidden(`hidden_rot @ rot`)与 rotated residual 两个独立张量喂给 kernel。
- 三种 mask 模式:`all` / `partial` / `none`。

## AscendC 迁移说明(路线 A)

内核已从 CCE 内联 API 迁移到 AscendC 官方 API(路线 A:保结构换 API)。函数骨架、ping-pong UB 字节布局、7 组事件编排(ID0-ID6)、`ENGRAM_GATE_FUNC_DEFINE` 入口宏(launch stub 签名不变,`#else` 空桩保留)全部不动,只逐条替换 CCE 调用;守卫初始为 `__DAV_C220_VEC__`,后续统一扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构。本算子特有的处理:

| 迁移点 | AscendC 处理 | 说明 |
|---|---|---|
| `__ubuf__` 裸指针 + `reinterpret_cast`(12 个 bf16 行槽 + 3 个 fp32 scratch + 4 个标量槽) | 现保持裸 `__ubuf__` 指针形态,`off` 累积布局逐字节一致;张量接口调用点以 `UbView`(`kernel_macro.h`)现取视图,元素包络由 `dtypeElems`/`f32Elems`/`scalarSlot` 常量给出 | h/key/val/res/out 五组 ping-pong 为裸指针数组;运行时索引的 LocalTensor 数组会把张量位置洗成运行期值、激活 `--cce-auto-sync`(d3a734ff 的回归修复即恢复裸指针形态);标量槽容量取 32B 对齐字 |
| `ReduceSum` helper(kernel_macro.h) | 双签名共存:`LocalTensor` 窗口版与裸 `__ubuf__` 指针版(入口即建 `UbView`);engram_gate 调裸指针版 `ReduceSum(calcH, calcH, dim)` | helper 已张量化(41d971b1):内部 `WholeReduceSum`/`Duplicate` 等为 `isSetMask=false` 的 AscendC 指令,显式窗口经 `SetMask`/`SetMaskFromHighBit` 编程寄存器;入口 `SetMaskNorm()`、出口 `ResetMask()`(全窗恢复),与 kernel 入口 mask pin 衔接:helper 出口恢复全窗,后续标量链再 pin lane-0 窗口 |
| `convert_input<dtype>`(共享 helper,现名 `ConvertInput`;8 处) | 单条 `Cast<float, Dtype, false>(UbView(...), UbView(...), fullMask, repeat, UnaryRepeatParams(1, 1, 8, dtypeRepStride))` | f16/bf16 两分支同为无舍入升精度,分支收敛;Level-0 `isSetMask=false` 读入口 pin 的全窗,repeat 包络(host 校验 dim%64==0,包络==dim 精确,无尾部垃圾 lane 语义差) |
| `convert_output`(共享 helper,现名 `ConvertOutput`;1 处) | 单条 `Cast<Dtype, float, false>` + `constexpr kRound` 按 dtype 选模式:f16 `CAST_NONE`、bf16 `CAST_RINT` | 两模式数值同义(均 round-to-nearest-even,CANN RoundMode 文档);按 dtype 分派的原因是 dav_c220 无 f32→bf16 的 `CAST_NONE` 指令实现(实现缺口,非数值分叉;见 kernel_macro.h `ConvertOutput` 注释),不可无条件合并 |
| `vmul` / `vadd` / `vmuls` | `Mul` / `Add` / `Muls`(Level-0 `isSetMask=false`,`fullMask` + repeat 包络,操作数均为 `UbView` 视图) | 原地 `Mul(x, x, y)` 合法;`Muls` 声明在 binary_scalar_intf |
| `SetMask(1)` + repeat-1 单 lane 标量链(`vector_dup`/`vsqrt`/`vexp`/`vadds`) | 每链头 `SetMask(1)` pin lane-0 窗口一次,链内 `Duplicate`/`Sqrt`/`Exp`/`Adds` 均 Level-0 `isSetMask=false`(`laneMask` 文档值)读该 pin;链尾恢复全窗(dim^-0.5 预计算链尾 `set_vector_mask(-1,-1)`、每 work item 的 gate 链尾 `ResetMask()`),FMA 向量段在全窗下运行 | lane-0-only 行为与原位掩码逐位一致(quant_cache_c8 单 lane 链先例);`vsqrt`→`Sqrt` 为迁移工程首个 vsqrt 样本 |
| `*scalarBuf` 标量读回(UB;invSqrtDim/hh/kk/hk/rstdH/rstdK/mag/gate 共 8 处) | 裸指针直接解引用(`*scalarRstdH`、`*calcH` 等) | 绕开 `GetValue` 的 `__inout_pipe__(S)` 隐式按读管道处理;读序由前置 V→S 事件对保证、读后 S→V ack,EVENT_ID0 编排逐对平移 |
| `mask[token]`(GM 标量读) | 裸 `__gm__ int32_t*` 解引用 `mask[token]` | GM 基址为裸指针(kernel 签名即 `__gm__ Dtype*`),张量接口使用点经 `GmView` 现取视图;nullptr `hiddenResidual` 时 `resid` 三目别名 `hidden`(dequant 空指针先例),该指针从不解引用 |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(行搬运 7 处) | 计数 `DataCopy(UbView(local, elems), GmView(gm + off), dim)` | host 校验 dim%64==0 → dBytes 恒 32B 整倍数,helper 的 b16/b8 字节分支结构上不可达,计数形态即同一单 burst(kpool_tail_compress 先例:死分支不保留) |
| `set_flag`/`wait_flag`(V↔MTE2/MTE3、V↔S) | `SetFlag`/`WaitFlag<HardEvent::V_MTE2 / MTE2_V / MTE3_V / V_MTE3 / V_S / S_V>` | `EVENT_ID0 + curr` 动态事件逐条平移;收尾 7 个 drain wait 顺序不变 |
| `set_atomic_none` + `set_mask_norm` + `set_vector_mask` | `SetAtomicNone()` + 恢复 `set_mask_norm`/`set_vector_mask` 入口两行(r11 补恢复,紧跟 `SetAtomicNone()`) | 入口两行升级为全窗 pin:向量段 `Cast`/`Mul`/`Muls`/`Add` 均以 Level-0 `isSetMask=false` 读 `fullMask` 文档值;标量链各自 pin lane-0 窗口并在链尾恢复全窗(`set_vector_mask(-1,-1)`/`ResetMask()`) |
| `block_idx` / `block_num` | 现为裸块几何 `block_idx` / `block_num`(`GetBlockIdx()` / `GetBlockNum()` 的等值原始形态,6e342119 恢复) | (token,branch) grid-stride 轮转不变 |

验证:`tests/kernels/test_engram_gate.py` 迁移前后 46 项(unrotated 30 + rotated 12 + negative 4)PASS 日志逐行一致。另做位级 A/B:同 seed 输入下基线(81de42ea CCE)与迁移后二进制在 9 个代表场景(unrotated alias/nullopt × T=1/8/41 × D=128/5120、rotated all/none/partial)输出 `torch.equal` 逐位一致,迁移后二进制两次独立构建的输出亦逐位一致。注意 A/B dump 脚本必须在 launch 前后 `torch.npu.synchronize()`(与测试文件一致):kernel 跑在 xlite `rt.stream` 上,漏掉同步会读到 torch 流上尚未落地的输入(如 mask 未清零),得到随会话时序漂移的假性"不一致",与内核无关。

## dav_c310（A5）Reg-base VF 计算路径

issue #47 T4 的第三个落地内核（先例:`silu_and_mul`，范式见 `doc/developer_guide/reg_vector_compute.md`）。C220(2201) 逐字保留，全部新代码 `#if __NPU_ARCH__ == 3510` 守卫。

### 站点宽度勘察（改写依据）

membase 链的计算站点按宽度分两带：

| 带 | 站点 | 宽度（repeat×lane） | 每工作项数据量（D=5120） |
|---|---|---|---|
| **宽向量带** | 8 处 bf16→f32 Cast-in、2 处 Squares、3 处链式 Mul、FMA 的 Muls+Add、1 处 f32→bf16 Cast-out | repeat×64 f32 lane（repeat=D/64=80） | 每行 10KB bf16 / 20KB f32，5 行 + 输出行 |
| **标量槽小窗** | Sqrt（invSqrtDim 预计算 + rstdH/rstdK + mag）、sigmoid 的 Duplicate/Exp/Adds、倒数 `1.0f/x` | 1 lane（SetMask(1) pin 窗口） | 每 (t,b) 单标量 |

宽向量带占比：membase 形态下每 op 一次 UB 往返（读 2 VL/写 1 VL）+ RAW 邻居间 PipeBarrier，D=5120 时 hh/kk/hk 三段共 8 次 Cast + 5 次 Mul + 2 次 ReduceSum + FMA 段 3 op，是 veccore 忙时的主体；标量槽的数据量可忽略但跨管线（V→S 读回 + S→V ack）成本固定。结论：**宽向量段占比可观 → VF 候选成立**，改写收益集中在减少 UB 往返；标量槽保持原样（理由见下）。

### 改写结构（3 个 `__simd_vf__` free 模板函数 + 调用点）

```text
EngramSquaresVF   : bf16 行 → UNPACK_B16 载入 → Reg::Cast 加宽 → Reg::Mul 平方
                    → Reg::Reduce（per-64-lane 寄存器归约）→ StoreUnAlign 每寄存器 1 个 f32 部分和
EngramTripleDotVF : h/key 双 bf16 行 + qwF(fp32) 行 → 加宽 → h*(qw·kw) → *key → Reduce → 部分和
EngramFmaVF       : res/val 双 bf16 行 → 加宽 → Muls(gate) + Add（独立 vmul+vadd,不收缩 FMA）
                    → Cast<RINT> 收窄 → DIST_PACK_B32 存出
```

- **归约形态**:dav_3510 的 memory 形态 `WholeReduceSum` 内部即 `LoadAlign + Reg::ReduceSum(vcadd) + StoreUnAlign`（CANN impl 头实证），所以 VF 的 per-64-lane 寄存器归约与 membase 的 per-repeat 归约**同条 vcadd 指令、同树形**；部分和落 `calcH[0..repeat)` 后由共用 `ReduceSum(calcH, calcH, repeat)` 尾折叠（repeat==1 时无需折叠——单部分和即行和）。**坑（本轮实证）**：混 dtype 行的 `AddrReg` 必须按各自元素类型建——`EngramTripleDotVF` 里 qwF 是 fp32,用 bf16 元素步进的 addr 会在 repeat≥2 时错位 32 个 f32 槽（D=128 时 camodel 指纹 failed=33/512、max_diff=0.015625;修后 0/512）。
- **数值 parity**：Reg::Mul/Reg::Muls/Reg::Add/Reg::Cast 与 membase 同条 VMUL/VMULS/VADD/VCVT;Sqrt/Sigmoid/倒数沿标量槽原路径（`Reg::Sqrt` 同 hw,倒数仍是宿主标量 `1.0f/x`,无 vdiv 引入）。
- **标量槽不改写**：每工作项 gate 数学只有 3 个标量经 V→S 读回，1-lane VF 省不掉这对 flag,收益为零、还引入 `__simd_vf__` 调用开销；lane-0 pin 窗口链保持 CCE 原形态（1-ulp 语义零变化）。
- **事件编排变化（仅 3510 路径）**:`EngramTripleDotVF` 的载入完成后才 `SetFlag<V_MTE2>(ID0+curr)` 释放 h/key 槽（membase 在 Cast-in 对后即可释放,copy-in 重叠窗口缩小,与 silu VF 的已知代价同型）;`EngramFmaVF` 之后才释放 val/res 槽（同型）。FMA 段的 reconvert 对（res/value → calcH/calcKey）在 3510 路径退役——VF 直接从 bf16 槽加宽。`SetFlag<V_MTE3>` 仍紧跟 VF 之后（asc_vf_call 同步直调,V 管线程序序保证 VF 存先于 copy-out）。
- **UB 布局不变**：所有槽位偏移逐字节保留（`off` 累积顺序未动），单变量 A/B 成立;布局收缩（calcH/calcKey 在 3510 下用量减半）待 A5 实测定案后另做。

### 验证

- 2201 零变化：同路径 A/B 构建两轮,318/318 设备符号 .text md5 全等（`agent_log_scripts/a5_vf_engram/manifest_off/on.tsv`）。
- 910B：`pytest tests/kernels/test_engram_gate.py` 31/31 全绿（C220 走原路径）。
- 950 交叉编译 exit 0;camodel（Ascend950PR_9599）:D128 全子集 + D5120 单例通过（`wrap_pytest.py` + 扩展版 `sim_cpu_compat.py`,本目录副本新增 `Tensor.matmul/__matmul__` 设备回迁与 `_arith` 设备回迁——测试的 `randn*0.1`/`@ rot` 构造链否则会把 CPU 张量喂给 kernel,在 camodel 上 SIGABRT 于 task 派发,两形态同指纹,属 shim 缺口非内核缺陷）。
- A5 实机（用户执行）：`pytest tests/kernels/test_engram_gate.py` 全量 + `tests/perf/engram_gate.py` msprof before/after。
