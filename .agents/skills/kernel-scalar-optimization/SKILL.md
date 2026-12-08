---
name: kernel-scalar-optimization
description: xlite 仓库 AscendC 内核开发性能纪律：减少 --cce-auto-sync 影响（DataCopy/DataCopyPad 的存储纪律——position 编译期可见的裸指针成员 + UbView/GmView 使用点视图；GetValue/SetValue 值访问的裸下标与 GM 读喂 MTE 地址的定序字；热路径 helper 的视图构造频度——caller-held view，防每次调用重建触发 scalar 管道成段膨胀）、块几何与掩码入口一次钉置（GetBlockIdx/Num 循环内重读、Level-2 count 形态 4-6 条掩码指令、isSetMask=false 读 caller mask 契约），附同步字增加的判定方法（on/off 差分普查 + msprof 管道签名；常数普查为 C220 架构备注，A5/dav-c310 上失效）。写新 AscendC 内核、检视算子性能或排查 aiv_scalar/aiv_mte2/.text 膨胀回归时使用。
---

# AscendC 内核开发性能纪律

AscendC 公开 API 自带注解、分派与掩码管理——发射的载荷指令与手写内在函数逐字相同，变重的是
wrapper 周围的隐式开销。以下坑最早在 CCE→AscendC 迁移的性能回归中被实测定位（迁移总账
prefill +16.4% 已全量修复），此处固化为后续 AscendC 开发纪律，防止新内核逐个重新引入。实测
数字沿用当时的修复战役，作量级参照。

**写作总则**：内核入口一次钉置运行环境（掩码/块几何），循环体只读；张量 position 保持编译期
可见；标量值访问用裸下标。

| 家族 | 机理 | 量级参照 | 修复实证 |
|---|---|---|---|
| auto-sync 影响（§一） | 注解/分派 → 同步字+死臂 | gather mte2 +34%、.text 4.3×、icache ×3.4 | !791、!773 |
| 块几何（§二） | API 求值重读寄存器 | norm aiv_scalar +67%（混杂归因） | !787 |
| 掩码形态（§三） | count 形态 4-6 条掩码指令 | rope_complex aiv_scalar +123% | !771 |

## 一、减少 --cce-auto-sync 的影响

**机理**：带注解的公开 API（`__inout_pipe__(MTE2/S)`）+ `GetPhyType(GetPosition())` constexpr
分派。只要编译器无法证明操作数 position，`--cce-auto-sync` 就在调用点插入 0x4002/0x4000 族
同步控制字，分派的永不执行死臂（L1/KFC 软件仿真）也编进 .text（一条不透明调用点约 230 词）；
多层轮转下 icache miss 倍增。**载荷本身逐字不变**——DMA 条数与宽度、load 语义都不受影响。
按 API 家族分两类防治：

### 1.1 DataCopy/DataCopyPad：存储纪律

position 不透明的两大来源：**类成员张量对象**（Init 绑定、Run 加载——position 成了运行期
加载值）与**局部数组按运行期下标取**（乒乓 `buf[curr]`）。成员只存裸指针 + 元素数，使用点
现造常量 position 视图：

```cpp
// 反：成员/局部数组存张量对象 → position 洗成运行期值
LocalTensor<T> kBufs[N];            // Init 存、Run 取；pingpong[curr] 同罪
// 正：裸指针成员 + 使用点视图（kernel_macro.h 的 UbView/GmView）
__ubuf__ T *kBufs[N];  uint32_t kBufElems;  __gm__ T *kCacheGm;
auto kUb = UbView(kBufs[curr], kBufElems);            // 常量 TPosition + 运行期地址
auto kGm = GmView(kCacheGm + (uint64_t)blk * stride); // GM position 类型级
```

要点：`.ReinterpretCast<T>()` 在依赖表达式要加 `template`；GM 指针算术用 `(uint64_t)` 防溢出；
TQue/TBuf 派生张量与函数内直接构造的局部张量本无此税；共享 helper 里的乒乓选择用**裸指针
数组或三元**，勿用 `LocalTensor[2]` 按下标取（MrgSort 共享头案例：indexer_topk 词数 -2416）。
只改存储形态不动逻辑。**调用点计量**：每个新加的带注解 copy 调用点都是一个潜在同步字站点
（给算子补 GM 标量读改 DMA 暂存之类改动，copy 形态不纪律化反而净增同步字，实测 4.17 vs
3.19µs）；多处联动改动同批落地，per-site 改动验收必须 e2e（隔离收益可能被流重叠吸收翻负）。

**实证**：!791：gather 试点 .text 2575→997 词、同步字 203→2（对内
gather dur -22%、mte2 回基线带）；全库 8003 严格同步字 → 674，低于手写内在函数时代的 745。

**反面教训（存储纪律的频度边界）**：!791 顺带把共享 reduce/sort helper 的参数从
LocalTensor 改成裸指针（helper 入口重建视图），构造点搬进 softmax 热循环后反而引入回归
（1def6bdb：prefill 8192 +3.5%，见 1.3）——使用点视图纪律只约束**低频使用点**，
热路径的构造频度见 1.3。

### 1.2 GetValue/SetValue：值访问纪律

`GetValue/SetValue`（`operator()(i)` 同族）声明带 `__inout_pipe__("S")`——auto-sync 为每次
标量读生成隐式管道依赖（探针实测每读约 +3.75 条同步指令，代价集中在 V→S 跨管读回点）。
**第三变体**：GM GetValue 的结果喂 MTE3 写地址（值→地址链）时，S 管注解让编译器插 S→MTE
定序字 0x40000005（基线裸读没有）。

```cpp
// 反：视图/张量包裹的值访问
float v = ub.GetValue(i);  float pos = GmView(gm).GetValue(b);  UbView(ub, n).SetValue(i, v);
// 正：裸下标读写
float v = ubPtr[i];        float pos = gmPtr[b];                 ubPtr[i] = v;
```

- **UB 侧**：一律裸下标/裸解引用（`*(reinterpret_cast<__ubuf__ T *>(ub.GetPhyAddr()) + i)`），
  保序靠相邻显式 flag 对；
- **AIC 侧**：禁裸读（GetValue 在 AIC 读 UB 短路返 0，裸读变成真访存）；
- **GM 侧**：读喂 MTE 地址的站点必裸读（消 0x40000005）；纯读且与 DataCopy 不同张量时
  GetValue 无插入风险（普查 73 站点 0 触发；插入条件 = 同一 GM 张量被 S 读 + MTE 搬运双访问），
  但统一裸下标最省心；自旋循环等小收益转换须 2-rank A/B 复测再定。

**实证**：!773（81 站点）恢复回归 95%；compressor 地址链裸读 4→3 同步字；!791 检视轮全库
清零视图包裹值访问（GmView+GetValue 31 处、UbView+SetValue 11 处）。

### 1.3 热路径的视图构造频度：caller-held view

**机理**：使用点视图纪律解决的是**存储形态**（position 编译期可见），但没有约束**构造
频度**。helper 参数裸指针化后，UbView/GmView 构造搬进 helper 入口——热循环（每 KV
chunk/每行/每次归约）里每次调用都重建一次视图，auto-sync 在重建点周围插同步字：构造在
SSA 层零成本，同步字插在调用点边界。累积图案与 1.1 的 MTE2 通道不同——**同步字全部落在
scalar 管道**，与 §三的掩码编程同管道（区分靠反汇编有无 `set_vector_mask` 对）。

```cpp
// 反：热路径 helper 收裸指针 + 入口每次重建视图
__inline__ void ReduceMaxV2(__ubuf__ T *dst, __ubuf__ T *src, uint32_t dim)
{
    const LocalTensor<T> srcV = UbView<T>(src, dim);  // 循环内高频重建 = 每次插字
    ...
}
// 正：热循环外构造一次 caller-held 视图，helper 收 LocalTensor
LocalTensor<float> calLt = UbView<float>(cal, calCap);  // 函数入口一次
ReduceMaxV2(tempLt, calLt, actualCalcLen);
```

**判定界限**：视图构造次数 ≈ 调用点执行次数的路径都是热路径（softmax 的 reduce/update
链：每 chunk 每行）；构造点每 kernel/每 tile 一次的常规使用点不受此限。共享 helper 被两种
频率的调用方共用时，LocalTensor 与裸指针**重载并存**：热路径调用点传 caller-held 视图走
重载，低频调用点维持裸指针。算法行为只由显式参数（dim/repeat/mask）驱动，视图长度仅是
元数据——实测 length 运行期化与常量化都不改变该回归（字在构造点，不在长度），误诊方向。

**检测**：msprof 管道签名 = aiv_scalar 成段上升而 vec/mte/aic 全平（1def6bdb 实例：
mla_v2 aiv_scalar +6.4%/+751µs·call，vec/mte/aic ±1% 内）；e2e 墙钟成比例（+3.5%）。

**实证**：1def6bdb（!791 组成部分）把 Reduce V1/V2/V3 与 RunAivSoftmax 系参数裸指针化
——daily-bench glm5_w8a8 prefill 8192 +3.5%（反序对稳定）；修复 7e0011a7 恢复 LocalTensor
重载 + 6 个热循环调用点传 tempLt/calLt/calcLt/calcDstLt，e2e 收回全部（提交二分 + c9
反证 + length 常量化反证）。

### 1.4 如何判断同步字增加

**on/off 差分普查（两架构通用，代码确定性证据）**：

- 同一 auto_gen TU 用构建原 flag 手工 ccec 复编两份：`--cce-auto-sync`（基线，.text 与构建
  .o 逐位一致，md5 可验）与 `--cce-auto-sync=off`，对 `.text*` 各节做字多重集差分；flags 与
  per-TU defines 从构建树 `<lib>_aiv_device-prefix/.../device_aiv_obj.dir/flags.make` 取；
- 差分显著（净字差或镜像对翻转达数十词级，rope 实例 ±70/±54）= 存在 auto-sync 站点；
  **镜像对翻转**（c220：0x40021000↔0x40023000；c310：1543↔1544_0000、02c6↔02c8_0202、
  350e↔468e）= 事件 ID 重指派，不是新增语义同步——按翻转对计数，勿按固定常数计数；
- 骨架两架构一致：aicore ELF 的 .o 用 readelf 解析（objcopy 不识别）；指令为 4 字节字；
  `.text*` 各节**全部求和**；跨 worktree 比对注意 .o 内嵌绝对路径（须全局替换）与路径不
  存在时的静默跳过；
- 混合归因时用 stub 二分（置空可疑 helper 看字消失）+ 消融单个 Set/Wait 对看字消失定位
  来源；定案门槛同"测量纪律"（差分同向至少两对）。

**C220（dav-c220/910B）环境备注——常数普查口径，仅此架构有效**：

- 同步字全字匹配 0x40020000（set）/0x40022000（wait）/0x40000005；计数器有**事件 ID
  半字节翻转假象**（0x40020000↔0x40021000 等），"同步字上升"结论须用 0x4002xxxx 家族口径
  复核——若家族口径反而下降、.text 词数也降，多为指令流重排的再编码而非新增语义同步；
- `.text` 偏移在窄格式 parts[5]；模板实例化弱符号在 `.text.<sym>` 节——全部求和（曾误读
  85 词 stub；当前两架构构建 .o 均为单节，多节是历史构建形态）；
- 插入点直查 `--cce-auto-sync-log`（配 -g，命令从 `ninja -t commands` 抓非 -E 的 aiv 行）。

**A5（dav-c310/950）环境备注——常数普查失效点（2026-12-08 实证）**：

- wait 编码挪位：0x40022000 全库恒 0，真 wait 在 **0x40220000**（top16 0x4022）；set
  0x40020000 与 0x40000005 同码但覆盖锐减（rope 严格口径 200→0 的假阴性；全库 set
  1967→428、05 4422→182）——三字与 0x4002xxxx 家族口径在 A5 都会把同步字增加漏报成 0；
- `--cce-auto-sync-log` 无输出（同 TU c220 有 37 条插入点）；auto-sync ON 可使 .text 反缩
  （flash_attention/attention 各 -192 词实例）——勿用 .text 膨胀判同步；
- 常数仍命中的唯一形态 = 真动态 event id + 运行期手写 position（all_gather：`EVENT_ID0+curr`
  与 `address_.logicPos` 成员赋值），勿据此判断回归；
- 编码锚点（差分/消融实证）：常量 event id 显式 Set/Wait 对两架构同族——c220 `0702_000X +
  40a2/40c2_1X04` → c310 `070a_000X + 40a2/40c2_1X14`（差 0x10 arch 位）；c310
  `SetFlag<MTE3_MTE2>(e0/1)`=070807d7/070807d9（伴随 070803f8/03fa），rope 热循环
  MTE2_V 对=02c2_0202 + 1541_0000。

**msprof 管道签名（运行时判定入口）**：

- `aiv_scalar_time` 成段上升且 vec/mte/aic 全平（1.3 的构造频度图案——同步字落 scalar）；
- `aiv_mte2_time` 上升但 DMA 条数/载荷不变（对照 op_summary 的 mte2/mte3 与指令指纹）；
- `.text` 词数异常膨胀（含死臂）、`aiv_icache_miss_rate` 倍增（0.0066→0.0226 实例；
  A5 上 .text 可反缩，此条仅 c220）；
- `aiv_time` 有不归属任何管道的段（取指停顿特征）；分布 min/p10/p50/p90 整体平移=结构性。

## 二、块几何：循环体只读变量

**机理**：`GetBlockNum()` 每次求值重读 block-count 系统寄存器；AIV 上 `GetBlockIdx()` 还要
重算 `get_block_idx()*subblockdim + get_subblockid()`（AIC 返回裸 id，语义不同，见
cross-core-sync skill）。把它们写进逐 token 循环 = 每次迭代额外系统寄存器读。

**纪律**（cast.h 的 kernel 入口几何行是现行正例）：

```cpp
// 反：循环条件/体内每次重读系统寄存器
for (uint32_t t = GetBlockIdx(); t < tasks; t += GetBlockNum()) { ... }
// 正：入口一次载入的裸内建（全库现行形态）
for (uint32_t t = block_idx; t < tasks; t += block_num) { ... }
```

必须用 API 形态时（MIX 扁平 id 依赖点）外提到循环外存局部变量。MIX 内核（attention/cxa/
mla_v2/flash）AIC↔AIV 走 ffts 握手，**两侧必须同一几何形态**——勿单侧换 API（扁平 id 可用
`block_idx*GetTaskRatio()+GetSubBlockIdx()` 组合式保语义）。

**检测**：msprof aiv_scalar 偏高且反汇编见循环内 `get_block_num/get_block_idx` 系统寄存器读。

**实证**：!787 恢复全库裸内建（227 站点/68 文件）；norm.h 双循环外提的 codegen 代价亦有记录。独立 A/B 数字缺失（与其它家族混杂归因，见"测量纪律"）。

## 三、掩码形态：Level-0 钉置与寄存器契约

### 3.1 Level-2 count 形态的掩码管理指令

**机理**：count 形态（`Op(dst, src..., count)`）内部 = `set_mask_count() + set_vector_mask(0,count)
+ 指令 + set_mask_norm() + set_vector_mask(-1,-1)`，短向量 op 上占 scalar pipe 主导。Level-0
形态（`Op(..., mask, repeat, RepeatParams)`）的 `isSetMask=false` 跳过掩码编程、直接读调用方
寄存器；count 对齐（N%lanes==0、repeat≤255）即可等价转换。API 面：`isSetMask=false` 仅在
Level-0 形态可用——binary_scalar 的 count 形态虽公开该模板参数，false 路径却忽略 count、
仅按默认步距做 1 次 repeat（不可用）；其 count 形态本身跨架构安全；Compare 族完全不编程掩码。

**纪律**（sigmoid_topk.h 的 Run 入口钉置与 CalcScores Level-0 链是现行正例）：

```cpp
// 反：循环内 Level-2 count——每次重编程+恢复掩码
Sub(calcUb, calcUb, scoresInUb, count);
// 正：入口钉置一次全掩码，链上成员 isSetMask=false 读寄存器
set_mask_norm();  set_vector_mask((uint64_t)-1, (uint64_t)-1);
Sub<float, false>(calcUb, calcUb, scoresInUb, (uint64_t)-1, (uint8_t)calcRepeat,
                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
```

转换纪律：链头 `isSetMask=true` 重钉全掩码（链自包含）；真实子窗口（低 N lane、count-1 op）
在循环外编程一次；`SetMask(N)` 窗口序列 → Level-0 `mask[]={低 N 位,0}` + 保留恢复行。

### 3.2 isSetMask=false 读调用方 mask（静默截断陷阱）

`kernel_macro.h` 的 ConvertInput/ConvertOutput 内部 Cast 以 isSetMask=false 运行，**读调用方
当时的掩码寄存器**（既定契约，SetMask 窗口序列依赖此行为，不能改成 helper 自置）。前序若有
partial 窗口残留（Level-0 mask[]/SetMask 窗口/GatherMask 形态），后续转换只转低位 lanes、
其余留 UB 陈旧字节写回 GM——曾致 75% 输出错位，无崩溃纯静默。调用点前补
`set_vector_mask((uint64_t)-1, (uint64_t)-1);` 或确保全掩码上下文；count 形态自清洁（ResetMask
即恢复全掩码），其后的转换无需处理。审计残留面用"注释剥离后的基线 vs 现树"全文件对比，勿按
注释关键词匹配。

**检测**：反汇编数 `set_mask_count/set_vector_mask` 对；msprof aiv_scalar。

**实证**：!771（596 站点 + 20 白名单）；同型分支 e2e 793.2→685.0 ms（mla_v2 aiv_scalar -21%，
31493→24845µs）；短 kernel -7%（大 launch 掩码占比小、带内）。

## 测量纪律：对级方差与判定标准

- **单对 per-op dur 有 ±20% 级对级方差**（同代码同二进制实测：未触碰算子可摆 -21.9%/+60%）；
  wall 级还受 DVFS/共享宿主负载影响 ±10~25%。**dur 百分比只作参考**。
- 判"真回归/真修复"的最小标准：**管道计数签名**（低于/高于全部对照样本带）或**二进制形态
  差异**（同步字/.text 词数），且至少两对同向；单对 dur 带外不足以定案。
- 相邻对（A/B）基准测量须反序复跑（宿主负载随时间漂移可伪装成代码收益）；对外叙述引用
  多口径收敛的保守数（区间而非单对极值），防复测翻车。
