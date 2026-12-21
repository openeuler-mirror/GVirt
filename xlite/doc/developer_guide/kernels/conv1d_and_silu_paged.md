# conv1d_and_silu_paged

## 功能概述

直接在调用者管理的原生 Conv 页面上执行 causal Conv1d + SiLU，并原位更新历史。单 token 使用 `linear_att_conv_and_silu_paged`，packed 多 token 使用 `conv1d_and_silu_prefill_paged`。旧 dense 和 token Conv 入口已删除。

state 支持两种布局形态，由 `state_layout` 选择：

- **stateLayout=1（默认，split page）**：每页 `[S, K-1, C]`，行内步长 = C，每条流独立持有自己的页面。
- **stateLayout=2（GLM-5.3 KDA conv，vLLM SD merged page）**：每页 `[S, K-1, 3C]`，时间步行内按 q|k|v 三通道交错排列；调用者传入完整 interleaved page，并用 `chan_offset`（元素数）选择本条流的列切片——q/k/v 分别用 `chan_offset = 0 / localProj / 2*localProj`。kernel 内部把行步长取为 `channels * 3`，按 `r * stateRowStride + c` 寻址本流切片，写入也只落在该切片上，因此三条流可共享同一页面而不互相覆盖。decode 与 prefill 入口均支持 layout 2。

| 参数 | 方向 | Shape / dtype | 约束 |
| --- | --- | --- | --- |
| input / output | 输入 / 输出 | `[T,C]`，FP32/FP16/BF16 | 连续且 dtype 一致；decode 的 T=B |
| state | 输入输出 | layout1 `[P,W-1,C]`；layout2 `[P,W-1,3C]`，与 input 同 dtype | 内层连续，允许 dim-0 页间 padding 和 storage offset；layout2 时 dim-2 必须是 `3C` |
| weight | 输入 | `[C,W]` 或 `[C,1,W]` | 连续；W=2..4，C 是 64 的正倍数 |
| indices | 输入 | decode: `int32[B]` 或 2D 表;prefill: 2D `int32[B,C]` | 连续；prefill 行 stride 必须为 `{C,1}`：`C==1` 用 col 0 page、readRow 0、writeRows `W-1`；`C==3/4` 用 col 0 page、readRow `C-2`、writeRows `C-1`；`C>=5` 用 conv page `C-3`、readRow `C-2`、writeRows `C-1`。runtime hybrid family 表只接受 `C==1` 或 `C>=5`。decode 2D raw 表须配 `cached_lens` + `state_block_size` 且仅 `C<=4`；widened `C>=5` 省略 `cached_lens` |
| starts | Prefill 输入 | `int32[B+1]` | 从 0 到 T 的单调累计 token 边界 |
| initial | Prefill 输入 | `int32[B]` | 非零保留历史，零表示从零历史开始 |
| state_layout | kw-only 标量 | uint32_t，Python 默认 1 | 仅允许 1（split page）或 2（SD merged page） |
| chan_offset | kw-only 标量 | uint32_t，Python 默认 0 | 本流列切片的元素偏移，host 侧直接加到 state 基指针上；layout1 必须为 0，layout2 用 `0/C/2C` 区分 q/k/v |

Decode 还支持二维 legacy raw block table：列连续、行可有 padding，另传连续
`cached_lens`、正的 `state_block_size` 和 `aligned`。该 cached-length 模式仅接受
`C <= 4`；非 aligned 模式选择第零列，aligned 模式选择
`cached_lens // state_block_size`，且要求 cached_lens 为正，fresh 请求应调用带
initial flags 的 Prefill 入口。`C >= 5` 保留给 hybrid MTP widened table，decode
binding 会拒绝它与 `cached_lens` 的组合；MTP Conv verify 使用 Prefill 入口，decode
不会从 cached length 推断 `C-3`、`readRow` 或 `writeRows` 列语义。

`cached_lens=nullptr` 时，完整 `C >= 5` 表由 decode 直接读取 `C-3` 的 Conv
live page 和 `C-2` 的 `readRow`，预取 `[readRow, readRow+K-2]` 历史；单 token
计算后将移位后的 `K-1` 行写回页首。`C-1` 在该路径恒为 `K-1`，无需单独决定
写回范围。legacy/narrow 表仍使用第 0 列和第 0 行。

## 支持的数据类型

实现位于 `csrc/kernels/conv1d_and_silu_paged.h`。Decode 实例为
`conv1d_and_silu_paged_{float,float16_t,bfloat16_t}.cpp`，Prefill 实例为
`conv1d_and_silu_prefill_paged_{float,float16_t,bfloat16_t}.cpp`。
所有 Tensor 必须位于 Runtime 的 NPU。binding 显式允许 state 的页间 pitch，
通过主分支的 XTensor.stride 传入；不复制、不转置状态。host 侧
（`csrc/op.cpp` 的 `XliteOpConv1dAndSiLUPaged` 与 `Conv1dPrefillImpl`）校验
`stateLayout` 取值、layout1 下 `chan_offset` 必须为 0，layout2 下额外校验
state 的 dim-2 等于 `3C`、行步长等于 `3C`，并把 `chan_offset` 折算成字节偏移加到
state 基指针后传给 kernel。

## 实现原理

**实现原理** 一节提到的页面寻址中，kernel 统一用 `stateRowStride` 描述行步长：
`Init` 里按 `stateLayout == 2 ? channels * 3 : channels` 计算（见
`csrc/kernels/conv1d_and_silu_paged.h` 的 `XliteCausalConv1dSiLUDecode::Init`），
layout 1 与 layout 2 的所有历史读写、移位写回逻辑完全共用，无需分支。

**任务分配**。64 通道为一个 channel tile。Decode 以 tile 为任务粒度，各 Vector core
按 `block_idx` 起始、`block_num` 跨步认领，tile 内串行处理整个 batch；
Prefill 的任务是 (请求, tile) 二维展平后同样跨步分配，每个任务独占其页面行直到该段
token 全部算完，避免终态写回与 initial 历史读竞争。

**权重列聚集（外提复用）**。权重 tile `[64][K]`（`w_f[c*K+j]`）每个任务装载并升 FP32
一次，经 `Gather`（AscendC Level-2，`off_k` 偏移表；原 `vgather` 的绝对地址改由 src 基址 +
`srcBaseOffset` 在 impl 内相加同值）重排为 `[K][64]`（`win_f[j*64+c]`），tap 累加由此
变为每 tap 一次连续乘加；一次聚集在全 batch（decode）或整个 token 段（prefill）内复用。

**Decode 双缓冲流水**。两套 staging（`s_raw/s_f` 与 `s_raw2/s_f2`，FP32 直接 DMA 或
低精度先搬后转）以 EVENT_ID3/ID4 分别握手：`PrefetchWindow` 预取 b+1 的历史+输入
（MTE2）与 `ComputeWindow` 计算 b（V）并写回输出/历史（MTE3）重叠，b+2 的预取等待
MTE3→MTE2 释放标志后才复用缓冲。窗口 = `[row0..row(K-2), input]`，新状态 =
`[row1..row(K-2), input]`，updateState 时移位写回页面。

**Prefill 时间轴分块**。每 64 个 token（`kPrefillT`）为一个 block：输入 T 行 DMA 进
扩展窗口 `y_f = [history(K-1), T 行输入]`。输出只依赖输入（无移位依赖），按时间轴批量
计算——`win_f` 权重列跨 T 个 token 广播（repeat=T、源步长 0；AscendC Level-0 `Mul`/
`Add` 逐参平移，src1 repeat stride=0 不可折叠 Level-2），K 个 tap 逐次乘加。
尾部 `K-1` 行经 `Adds` 平移为下一 block 的历史；全部 block 处理完后一次性写回页面历史。

**数值路径**。历史与输入统一升 FP32（`Cast` Level-0 `isSetMask=false`、`CAST_NONE`；升精度仅支持该模式，
原 f162f32/bf162f32 的 dtype 分支收敛为单条张量类型化调用。`ConvUbToFloat` 的 4096-lane 分块循环已删，改为单次 repeat 受限调用：repeat = nElem / 64 ≤ `VECTOR_MAX_REPEAT`，`repeatTimes` 为 uint8_t 字段，断言在 nElem 非 64 倍数或 repeat 超限时即刻失败而非静默截断；调用点全部满足 64 倍数且 ≤ 4096 lane）。
Decode 保留 fused 的 FP32 SiLU 后舍入；Prefill 先将卷积结果
round-trip 到 activation dtype 再做 SiLU，与 native conv1d 后接 SiLU 的顺序一致
（降精度 `Cast` 的舍入按 dtype 分叉保留：f16 无后缀截尾=CAST_NONE、bf16 round-to-
nearest-even=CAST_RINT）。

**同步**。`XLITE_V_FENCE`（V↔S 双向 `SetFlag`/`WaitFlag`，原 `set_flag`/`wait_flag`
编排逐条平移）保证 vconv 的 UB 写回对后续 V 指令可见（`PipeBarrier` 不覆盖该写回的
errata）。MTE2→V 标志数据就绪，MTE3→MTE2/V
标志缓冲释放，V→MTE3 保证输出暂存写回就绪；prefill 的 y_f 由 V→MTE2（EVENT_ID5）
授权重用。

**边界**。零或负页号、超出 numPages 的页号输出零且不访问页面存储；prefill 空段
（start==end）不改页面。同一次 launch 的有效请求必须拥有互不重叠的写入页。页的分配、
清理和请求映射由调用者负责。

### 片上缓冲分配与占用汇总

`XliteCausalConv1dSiLUDecode::Init`(`csrc/kernels/conv1d_and_silu_paged.h` 的 `XliteCausalConv1dSiLUDecode::Init`)为 decode 与 prefill 两个入口一次性静态排布全部 UB 槽位:偏移按段间 32B 对齐累进(本布局各段尺寸天然 32B 对齐、无垫片),段大小全部由编译期常量决定(`kMaxWin=256`、`kRawLen=320`、`kBlock=64`、`kPrefillWin=4288`、`kPrefillTile=4096`),与 channels/kernelDim 的运行期取值无关。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE=196608`);本算子为纯 AIV 向量算子,不使用 L1/L0A/L0B/L0C。dtype 记法:模板实参 `Dtype` 为 state/input/weight/output 元素类型,fp16/bf16 实例均 2B 同列、float 实例 4B 单列。典型配置同取 GLM-5.2 短卷积(channels=8192、W=4,即 `tests/models/glm5_next.py` 的 `la_num_heads×la_head_dim=64×128`;Qwen3.5-MoE GDN 同为 2×16×128+32×128=8192),占用差异仅来自 sizeof(Dtype)。

**UB(静态布局,decode/prefill 共用,预算 `UB_SIZE=192KB`)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | fp16/bf16 占用(B) | float 占用(B) |
|---|---|---|---|---|---|---|
| `w_raw`(权重 tile 原始 dtype) | `(64,K)`,`kMaxWin=256` | Dtype | 1(事件2,每 tile 重装) | `256*sizeof(Dtype)` | 512 | 1024 |
| `s_raw`/`s_raw2`(decode 窗口暂存) | `(320,)`,`kRawLen` | Dtype | 2(事件3/4) | `320*sizeof(Dtype)` | 1280 | 2560 |
| `w_f`(权重 tile 升 fp32) | `(64,K)` | float | 1(事件2) | `kMaxWin*4` | 1024 | 1024 |
| `s_f`/`s_f2`(窗口升 fp32) | `(320,)` | float | 2(事件3/4) | `kRawLen*4` | 2560 | 2560 |
| `win_f`(权重列聚集 `[K][64]`) | `(256,)` | float | 1 | `kMaxWin*4` | 1024 | 1024 |
| `acc_f`(遗留槽位,未被引用) | `(256,)` | float | 1 | `kMaxWin*4` | 1024 | 1024 |
| `r_f`(遗留槽位,未被引用) | `(64,)` | float | 1 | `kBlock*4` | 256 | 256 |
| `calc_buf`(decode SiLU 中间量) | `(64,)` | float | 1 | `kBlock*4` | 256 | 256 |
| `out_f`(decode 卷积累加+SiLU 结果) | `(64,)` | float | 1 | `kBlock*4` | 256 | 256 |
| `out_buf`(decode 输出) | `(64,)` | Dtype | 1(事件0) | `kChanTile*sizeof(Dtype)` | 128 | 256 |
| `st_stage`(状态回写暂存) | `(256,)` | Dtype | 1(事件0) | `kMaxWin*sizeof(Dtype)` | 512 | 1024 |
| `off_win`(vgather 偏移表,遗留) | `(256,)` | uint32 | 1(BuildRamps 预留,未被调用) | `kMaxWin*4` | 1024 | 1024 |
| `off_k`(权重列聚集偏移表) | `(64,)` | uint32 | 1(事件1) | `kBlock*4` | 256 | 256 |
| `y_f`(prefill 扩展窗口) | `(4288,)`,`kPrefillWin` | float | 1(事件2/5) | `kPrefillWin*4` | 17152 | 17152 |
| `inp_raw`(prefill 输入/round-trip 暂存) | `(64,64)`,`kPrefillTile` | Dtype | 1(事件2) | `kPrefillTile*sizeof(Dtype)` | 8192 | 16384 |
| `pre_acc`(prefill 卷积累加) | `(64,64)` | float | 1(事件0) | `kPrefillTile*4` | 16384 | 16384 |
| `pre_calc`(prefill SiLU 中间量) | `(64,64)` | float | 1 | `kPrefillTile*4` | 16384 | 16384 |
| **合计** | | | | | **68224** | **78848** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | fp16/bf16 占用 | 占比 | float 占用 | 占比 |
|---|---|---|---|---|---|
| UB | 192 KB | 68224 B | 34.7% | 78848 B | 40.1% |

要点:

- **布局完全静态、与规模无关**:channels 只决定 tile 数(8192/64=128 个),kernelDim ≤ kMaxK=4 时槽位一律按上限预留——最小配置(C=64、W=2)与 8192 通道占用完全相同;`channels%64==0`、`K∈[2,4]` 由 kernel 入口守卫(`csrc/kernels/conv1d_and_silu_paged.h` 的 `XliteCausalConv1dSiLUDecode::ProcessPaged` 起始校验段)保证,容量本身无 host 校验、无 kernel 断言,布局常量即容量上限。
- **prefill 时间轴分块缓冲是大头**:`y_f`+`inp_raw`+`pre_acc`+`pre_calc` 在 fp16/bf16 路径合计 58112 B(占布局 85%);decode 专属的窗口双缓冲(`s_raw`/`s_raw2`+`s_f`/`s_f2`,prefill 借用 s_raw 暂存 initial 历史)仅 3840 B。
- **遗留槽位仍占 UB**:`off_win`(仅未被调用的 `BuildRamps` 写入)、`acc_f`/`r_f`(全文无引用)合计 2304 B,当前 decode/prefill 路径均不使用,回收可省同额 UB。

## 验证

`tests/kernels/test_gdn_native_pages.py` 覆盖 decode 的页重排、raw tables、padding、offset
和 guard 保护；`test_gdn_prefill_paged.py` 覆盖 fresh/continuation、空段、混合长度和
Prefill → Decode 的同页交接，并以 `check_case_layout2` 覆盖 stateLayout=2 的
q/k/v 三流共享 interleaved page（prefill 与 decode 各自独立对拍同一页面），
非法 `state_layout`/`chan_offset` 组合在 `test_descriptor_rejections` 中验证被拒绝。
旧 W>4、W=1 等配置不在新接口支持范围内。

## dav_c310（A5）Reg-base VF 计算路径（issue #47 T4）

3510（950PR/950DT）的 Vector Core 是 Regbase 架构：寄存器间运算不受"UB 每 cycle
只读 2 个 VL"带宽约束、基础算术指令可双发（范式总览见
`doc/developer_guide/reg_vector_compute.md`）。本内核在 dav_c310 上把 **prefill 入口
时间轴分块里的批式 SiLU 段**改写为一个 Reg-base Vector Function：

- **`ConvSiluVF<float>`**（`csrc/kernels/conv1d_and_silu_paged.h`，关键字
  `ConvSiluVF`）：`LoadAlign` 把 `pre_acc` 的一个 64-lane fp32 tile 载入寄存器，
  `Muls(-1) → Exp → Adds(1) → Div` 四步链式计算 silu = x / (1 + e^-x)，
  `StoreAlign` 写回原位。中间量（取负、exp、1+exp、商）全部寄存器驻留，替代
  membase 链的 4 次 UB 元素往返与逐 op `PipeBarrier`；非 float dtype 的
  `ConvertOutput`/`ConvertInput` 往返（数值 parity 契约）保持 membase 形态不动，
  挂在 VF 调用两侧。
- **调用点**（`csrc/kernels/conv1d_and_silu_paged.h` 的 `ProcessPrefill` 时间轴
  分块段，关键字 `asc_vf_call`）：`asc_vf_call` 为同步直调、指令按程序序进 V
  管线，既有 `WaitFlag<MTE2_V>`（输入就绪）与 `SetFlag<V_MTE3>`（输出搬运授权）
  编排不变；VF 的矢量写回（StoreAlign）在调用后补一条 `PipeBarrier<PIPE_V>()`
  排空——非 float dtype 的 round-trip `ConvertOutput` 在任何 HardEvent 之前就
  以 V 管线指令回读 `pre_acc`，`V_MTE3` 只覆盖搬运出口，该屏障即 membase 链
  尾部 `PipeBarrier` 所承担的 RAW 依赖。`count = T*64` 取精确元素数，
  `UpdateMask<float>(remain)` 让短块的尾 repeat 掩码关闭（T∈[1,64]、
  repeatTimes≤`VECTOR_MAX_REPEAT`）；满块 T=64 时全 lane 掩码与 membase repeat
  包络覆盖同一 lane 集。
- **decode 入口不 VF 化**：`SiLU64` 是 1-repeat 的 64-lane 小窗（单次迭代，
  HardwareLoop 无意义），且 decode 每 batch 行的 SiLU 只占 2 条 V 指令（float）/4
  条（非 float 含降精度 Cast），收益被 MTE 双缓冲流水封顶——与 silu_and_mul 先例
  中 fp16/fp32 短链模板 A5 实测持平的结论一致（见该内核文档的 VF 章节）。decode
  与 prefill 共享本头文件，decode 路径 2201/3510 均原文保留。
- **数值 parity**：链上每条 Reg API 与 membase 调用降低到同一批硬件指令
  （VMULS/VEXP/VADDS/VDIV），`Reg::Div` 与 membase `Div` 同侧共享 dav_c310 vdiv
  的输入相关误差（issue #57），逐位一致；无 Cast 出入口（本段恒为 fp32 出入口，
  dtype 转换仍走既有 `ConvertOutput`/`ConvertInput`），无位宽分布模式需求。
- **UB 布局不变**：`pre_calc` 仍是 K 循环 tap 乘加的暂存（两侧路径共用），VF
  中间量寄存器驻留不新增 UB 槽位，`Init` 的静态布局逐字节不变。
- **C220（2201）零变化**：全部 VF 代码 `#if __NPU_ARCH__ == 3510` 守卫，2201
  编译走原 membase 链（同路径 A/B 构建的设备符号 .text md5 清单 318/318 全等）。

性能对拍：`tests/perf/conv1d_and_silu_paged.py`（msprof application 模式，覆盖
decode 小 T 与 prefill 宽 T 两种 regime）；基线（membase 树）与 VF 树同参数各跑
一轮，导出 timeline 对比 `conv1d_and_silu_prefill_paged_*` kernel 时长与 veccore
busy（decode 入口两侧同码，可作为不变对照）。

## AscendC 迁移备注（路线 A，2026-11-26）

本内核已按路线 A 从 CCE 内联 API 迁移到 AscendC 官方 API：函数骨架、UB
布局（0 基累计偏移逐字节不变）、事件编排（EVENT_ID0..5 与 ping-pong 握手）、
`__DAV_C220_VEC__` 守卫、`#else` 空桩与 `CONV1D_AND_SILU*_FUNC_DEFINE` 入口宏
全部保留，launch stub 签名不变；仅逐条替换调用面。逐条映射如下：

| 迁移前(CCE) | 迁移后(AscendC) |
|---|---|
| `(__ubuf__ T *)off` 裸指针成员（Init 累计偏移） | 迁移期曾为 `LocalTensor<T>(TPosition::VECCALC, off, 容量)` 三参构造拷贝赋值；auto-sync 修复后回归裸 `__ubuf__` 指针成员（UB 偏移逐字节不变），使用处以 `UbView(指针, 元素包络)` 绑定常量位置视图（成员张量的 position 是运行期加载，`--cce-auto-sync` 会为每条搬运插入同步/控制字） |
| `__gm__ Dtype *state/input/weight/output` 指针算术 | 迁移期曾为 `GlobalTensor<Dtype>` 入口 `SetGlobalBuffer` 一次；auto-sync 修复后回归裸 `__gm__` 指针成员，搬运源/宿在使用处以 `GmView` 包装（页基址改存 `pageBase` 元素偏移） |
| `__gm__ int32_t *stateIndices/cachedLens` | `stateIndicesGm` 为裸 `__gm__` 指针成员，喂 `GdnStatePage` 时以 `GmView(stateIndicesGm)` 包装（helper 的 table 形参为 `GlobalTensor<int32_t>`），完整 widened decode 的 `C-3/C-2` 列读为裸 `__gm__` 下标直读；`cachedLens` 仍为裸 `__gm__` 指针（无张量孪生，仅喂 `GdnStatePage`） |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`（kernel_macro.h helper） | 调用点直调共享 helper（张量签名）；迁移期临时内联的类内 `DmaGmIn`/`DmaUbOut` 分发已删除 |
| `ConvUbToFloat` 的 `SetMask(take)`/`set_vector_mask` + `vconv_f162f32`/`bf162f32` 分块 | `Cast(dstF[done], src[done], CAST_NONE, take)`（Level-2，升精度 dtype 分支收敛）；本核全部 nElem 为 64 的倍数，全掩码 repeat 包络与精确 count 覆盖同一 lane 集；循环内逐点掩码管理与尾部恢复删除 |
| `convert_output`/`convert_input`（共享 helper，raw vconv） | prefill 往返/写回与 `SiLU64(roundConv)` 路径直调共享 `ConvertOutput`/`ConvertInput`（repeat 包络，逐参同迁移前）；迁移前即内联 `vconv` 分叉的四处（SiLU 尾转换、updateState、null-page、终态 history）保留逐 dtype `Cast` + `kRound` 分派：两拼写语义同为就近偶（CANN RoundMode 文档），dav_c220 仅为 f32→f16 实现 CAST_NONE 拼写，f32→bf16 须用 CAST_RINT |
| decode tap 循环 `vmul`/`vadd`（repeat=1 全掩码连续 stride） | `Mul`/`Add` Level-2（count=64） |
| prefill K 循环 `vmul`/`vadd`（repeat=T、src1RepStride=0 行广播） | Level-0 `Mul`/`Add(dst, s0, s1, uint64_t mask[2]{-1,-1}, (uint8_t)T, BinaryRepeatParams(1,1,1,8,8,0/8))` 逐参平移——repeat 维广播不可折叠 Level-2 |
| SiLU 链 `vmuls`/`vexp`/`vadds`/`vdiv`（decode repeat=1 / prefill repeat=T 全掩码） | `Muls`/`Exp`/`Adds`/`Div` Level-2，count 取 64 或 T*kChanTile 包络（与原 repeat×lane 集合逐位相同） |
| `vector_dup(out_f/y_f, 0.0f, rep, …)` | `Duplicate(…, (int32_t)(rep*64))`（包络计数） |
| `vgather(dst, off_k, w_f 基址+j*4B, 8, 1)`（全掩码 repeat=1） | `Gather(dst[j*64], w_f, off_k, j*4, 64)`（Level-2 全 repeat 路径落同一条 vgather，dstRepStride=DEFAULT_REPEAT_STRIDE=8；绝对地址=src 基址+srcBaseOffset） |
| `off_win[p]`/`off_k[c]` UB 标量写 | 裸 `__ubuf__` 下标写（`off_win[p] = ...`；SetValue on a tensor view 会为每个元素重排隐式的逐写管线处理），写毕 `SetFlag/WaitFlag<HardEvent::S_V>(EVENT_ID1)` 交给 V 管线；`bounds[b]`/`hasInitial[b]` GM 标量读为入口局部 `GlobalTensor` + `GetValue`，`stateIndices` 页/行列读为裸 `__gm__` 下标直读 |
| `set_flag`/`wait_flag`（MTE2_V/V_MTE3/MTE3_MTE2/MTE3_V/V_MTE2/S_V/V_S） | `SetFlag`/`WaitFlag<HardEvent::…>` 逐条平移，事件 ID 与编排不变（`XLITE_V_FENCE` 宏体同步 AscendC 化） |
| `pipe_barrier(PIPE_V/PIPE_MTE2)` | `PipeBarrier<PIPE_V/PIPE_MTE2>()` |
| `set_atomic_none()` | `SetAtomicNone()` |

**迁移后的后续变更**（不影响"保结构换 API"的迁移结论）：DAV 编译守卫已从单一
`__DAV_C220_VEC__` 扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构形态；掩码
发射随后按上文"数值路径"与"掩码初始化"两节所述完成 Level-0 化（含 `ConvUbToFloat`
4096-lane 分块循环删除、改为单次 repeat 受限调用 + 断言）。

**掩码初始化保守保留 → Level-0 满窗钉死**：入口 `set_mask_norm(); set_vector_mask(-1,-1);`
把掩码模式与寄存器窗口一次性钉死（防同核上一 kernel 残留 count 模式/部分掩码——掩码
状态不会自行恢复）。迁移期曾短暂保留的"其余调用均自设自恢复"已不复存在：迁移后的
掩码发射清理把全部向量调用（SiLU 链、tap 乘加、null-page/零历史 `Duplicate`、升降精度
`Cast`、prefill 行广播 `Mul`/`Add`）统一改为 Level-0 `isSetMask=false` 形态，直接读入口
钉住的满窗、无任何调用再改写掩码寄存器；`Gather` 仍为 Level-2 全 repeat 路径。

**包络计数**：原全掩码 repeat 型指令（SiLU 链、`vector_dup`、`vconv`、prefill K 循环
外的批量段）迁移后曾统一取 repeat × 64 lane 包络的 count 形态，现回到 Level-0 repeat
形态、覆盖同一 lane 集合；本核所有调用点的包络与精确
元素数重合（nElem 均为 64 的倍数），尾部 lane 行为与迁移前一致，GM 写回只写精确元素。

**验证结果（NPU 910B3，2026-11-26，迁移前后基线逐场景一致）**：

- `tests/kernels/test_gdn_prefill_paged.py`（prefill 入口 + decode 同页交接 + layout2 +
  13 项拒绝校验，23 条 PASS）：全部通过，PASS 行与迁移前基线逐字节一致；
- `tests/kernels/test_gdn_native_pages.py`（decode 入口 × legacy/none/align 三种 raw
  block table 元数据模式 × 3 dtype，12 条 PASS）：全部通过，与基线一致；
- 迁移后再各复跑两轮（含 clang-format 后重建产物），结果稳定不变。

**预存在缺陷与行为备注**：

- 无迁移引入缺陷。`SiLU64(roundConv=true)` 分支为死代码（两个调用点均默认 false），
  迁移时按编译面保留并同样 AscendC 化，行为不可达；
- `BuildRamps`/`off_win` 仍为未调用死代码（仅其写 `off_win`），`acc_f`/`r_f` 仍为
  无引用遗留槽位——均按原状保留（UB 布局不变）；
- 本核所有搬运字节数均为 32B 整倍数（kChanTile=64 lane × ≥2B），共享 helper 的
  b16/b8 字节粒度分支在本核不可达；
- host 侧强校验 `channels%64==0`、`W∈[2,4]`，非对齐 shape 无法到达内核，原 507035
  对齐类预存在缺陷在本核不可触发（未做额外非对齐探针，因入口不可达）。
