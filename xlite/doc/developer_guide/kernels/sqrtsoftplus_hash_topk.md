# sqrtsoftplus_hash_topk

## 功能概述

V4 MoE 路由门控算子(DeepSeek V4 风格,`sqrtsoftplus` 激活 + 可选 hash 选路),见 kernel 头注释(`csrc/kernels/sqrtsoftplus_hash_topk.h` 顶部 `SqrtsoftplusHashTopK` 类注释,关键字 `bias steers topk only`)。数学语义(测试参考 `tests/kernels/test_sqrtsoftplus_hash_topk.py` 的 `ref_gate`):

```text
s0 = sqrt(softplus(scores))             # 原始得分(pre-bias)
if bias:  b = s0 + bias                 # biased 得分,仅用于选路
indices = hash ? tid2eid[input_ids] : topk(b, K)[1]   # hash 选路或 biased topk
w = s0.gather(indices)                  # 权重取 pre-bias 原值
w = w / sum(w) * scale                  # 归一化(总是执行)再乘 route_scale
```

输出两个 GM 结果:**稀疏 `[M,N]` 权重行**(topK 个非零槽位)+ **`[M, ceil(N/32)]` BIT1 路由位图**;dense topk 索引 `indicesTopK` 是核内中间量,不落盘(`csrc/kernels/sqrtsoftplus_hash_topk.h` 顶部注释,关键字 `indicesTopK is INTERNAL`)。与 `sigmoid_topk` 的区别:激活函数不同(sqrtsoftplus vs sigmoid)、无分组限制、支持 hash 查表选路(`tid2eid[input_ids]`)且归一化总是执行(`SqrtsoftplusHashTopK::NormalizeAndScale` 内 `Div` 无条件)。`numRoutedExperts` 低于 `vmrgsort4` 归并下限 `4*SORT_BLOCK_SIZE = 128`(如 GLM-4.7-Flash 的 64/96 专家)时,`SelectTopK` 的排序宽度补齐到 128——仅影响非 hash 路径,hash 路径不排序但仍按补齐宽度分配缓冲,机制见实现原理。

## 输入输出参数

Python 侧调用(`tests/kernels/test_sqrtsoftplus_hash_topk.py` 中 `sqrtsoftplus_hash_topk(rt, ...)` 调用):

```python
sqrtsoftplus_hash_topk(
    rt,
    scores,
    indices_helper,
    bias,
    input_ids,
    tid2eid,
    out_weights,
    routing_map,
    scale,
    top_k,
    use_hash,
    expert_replica_routing_table=None,
)
```

EPLB(上游 MRV2 `--enable-eplb`)下,门控把逻辑→物理专家重映射融合进本 kernel(与 `softmax_topk.md` 的融合重映射一节同机制):传入 `expert_replica_routing_table` 路由表(`[numRows, numRoutedExperts]` int32)时,token 行 `t` 的散列目标为 `phy = expert_replica_routing_table[t % numRows][idx]`——hash 模式下 `tid2eid` 查得的专家 id 同样是逻辑 id,照样查表重映射;输出宽度变为物理槽数。未绑定时行为与旧版完全一致(零额外开销)。测试见 `tests/kernels/test_eplb_gate_topk.py`。

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpSqrtsoftplusHashTopK`。kernel 签名(`csrc/kernels/sqrtsoftplus_hash_topk.h` 的 `SQRTSOFTPLUS_HASH_TOPK_FUNC_DEFINE` 宏 / `sqrtsoftplus_hash_topk_<dtype>` 入口):

```cpp
sqrtsoftplus_hash_topk_<dtype>(GM_ADDR scores, GM_ADDR indices, GM_ADDR bias,
                               GM_ADDR inputIds, GM_ADDR tid2eid, GM_ADDR outWeights,
                               GM_ADDR routingMap, GM_ADDR routingTable, float scale,
                               uint32_t numTokens, uint32_t numRoutedExperts,
                               uint32_t numPhysicalExperts, uint32_t numRows,
                               uint32_t topK, uint8_t hash)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| scores | 输入 | `[numTokens, numRoutedExperts]` | fp32 / bf16 | router logits |
| indices | 输入 | `[numRoutedExperts]` | int32 | `arange` 恒等索引表(host 传 `indices.shape[0]` 作为专家数) |
| bias | 输入 | `[numRoutedExperts]` 或空 | fp32 | 选路 bias;hash 模式下 host 传 nullptr(dead weight,`csrc/op.cpp` 的 `XliteOpSqrtsoftplusHashTopK`,关键字 `biasPtr = hash ? nullptr`) |
| inputIds | 输入 | `[numTokens]` 或空 | int32 | token 的 input id(词表索引);仅 hash 模式使用 |
| tid2eid | 输入 | `[vocab_size, topK]` 或空 | int32 | hash 表:input_id → topK 个专家 id;仅 hash 模式使用 |
| outWeights | 输出 | `[numTokens, numRoutedExperts]`(EPLB 时 `[numTokens, numPhysicalExperts]`) | 与 scores 同 dtype | 稀疏权重行:被选物理槽位为归一化×scale 权重,其余 0 |
| routingMap | 输出 | BIT1 打包,每行 `ceil(输出列数/8)` 字节 | BIT1 | 每个被选物理槽位置 1 bit |
| expert_replica_routing_table | 输入(可选) | `[numRows, numRoutedExperts]` | int32 | EPLB 逐 token 行逻辑→物理路由表;null = 不重映射 |
| scale | — | 标量 | float | route_scale(V4 默认 1.5) |
| numTokens / numRoutedExperts / numPhysicalExperts / numRows / topK / hash | — | 标量 | uint32 / u8 | 测试配置:M ∈ {9, 4096},N ∈ {64, 96, 256, 384}(64/96 覆盖 <128 的补齐路径),topK=6,hash ∈ {0,1};EPLB 用例见 `tests/kernels/test_eplb_gate_topk.py` |

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
|---|---|---|
| `sqrtsoftplus_hash_topk_float` | `csrc/kernels/sqrtsoftplus_hash_topk_float.cpp` | scores/outWeights 为 fp32 |
| `sqrtsoftplus_hash_topk_bfloat16_t` | `csrc/kernels/sqrtsoftplus_hash_topk_bfloat16_t.cpp` | scores/outWeights 为 bf16(核内 fp32 计算) |

dtype 分派见 `csrc/op.cpp` 的 `XliteOpSqrtsoftplusHashTopK`(dtype 分派分支,indices 须 INT32、routingMap 须 BIT1)。纯向量核。

## 实现原理

### 任务划分与 hash 输入预取

`Run`(`csrc/kernels/sqrtsoftplus_hash_topk.h` 的 `SqrtsoftplusHashTopK::Run`):token 维跨核交错(`tokenIdx = GetBlockIdx(); ... += GetBlockNum()`,`SqrtsoftplusHashTopK::Run` 内 token 循环)。恒等索引与 bias 在循环外一次性搬入(`SqrtsoftplusHashTopK::Run` 开头 `DataCopyPad(indicesInUb/biasInUb, ...)` 直调 b32 形态替换,GM→UB 另传 `DataCopyPadExtParams<T>()`)。

hash 模式的 `input_ids` 采用**窗口预取**:`PrefetchInputIds`(`SqrtsoftplusHashTopK::PrefetchInputIds`)把最多 `HASH_INPUT_IDS_BATCH = 256` 个 input_id 一次 DMA 到 UB(`inputIdsArrUb`,原 `CopyGmToUbufAligned` 替换为 `DataCopyPad`),S 管线标量直接从 UB 读(`inputIdsArrUb.GetValue`);窗口滑出后(`tokenIdx >= baseInputIdsIdx + 256`)再拉下一批,UB 占用恒定(常量定义 `csrc/kernels/sqrtsoftplus_hash_topk.h` 的 `HASH_INPUT_IDS_BATCH`)。

### 单 token 流水(7 阶段)

1. **`FetchInputs`**(`SqrtsoftplusHashTopK::FetchInputs`)= `PrefetchInputIds`(hash)+ `CopyIn`:
   - `CopyIn`(`SqrtsoftplusHashTopK::CopyIn`):得分行 DMA 到乒乓 `scoresInTmpUb[curr]`,V 管线接力转 fp32 到 `scoresInUb`(bf16 用共享 `ConvertInput`(升精度 `CAST_NONE`,原 `vconv_bf162f32`),fp32 用 `DataCopy`(UB→UB,原 `copy_ubuf_to_ubuf`),`SqrtsoftplusHashTopK::CopyIn` 内 scores relay 段);hash 模式下 S 管线读 `inputId = inputIdsArrUb.GetValue(tokenIdx - baseInputIdsIdx)`,计算 `tid2eidGm[inputId * topK]` 行视图,经 S→MTE2 EVENT_ID1 地址栅栏后 `DataCopyPad` DMA 该行(长度 topK×4B,不保证 32B 对齐;原 `CopyGmToUbufAligned` 按偶数字节选 b16 回退,现按 uint32 绑定编译期落 b32——同字节不同原语、设备逐位一致,`SqrtsoftplusHashTopK::CopyIn` 内 tid2eid DMA 段)到乒乓 `tid2eidRowUb[curr]`,再由 V 拷入 `indicesTopKUb` 作为"外部给定的选路索引";
   - 三条独立 flag 轨道:scores 用 MTE2↔V ID0+curr、tid2eid 用 MTE2↔V ID2+curr、地址就绪用 S→MTE2 ID1(`SqrtsoftplusHashTopK::CopyIn` 顶部注释,关键字 `Flag tracks`);
2. **`CalcScores`**(`SqrtsoftplusHashTopK::CalcScores`):数值稳定的 softplus —— `Abs`→`Muls(-1)`→`Exp`→`Adds(1)`→`Ln` 得 `log(1+exp(-|x|))`,`Relu` 得 `max(x,0)`,相加后 `Sqrt` 得原始得分 `calc_unbiased`;有 bias 时 `Add` 得选路得分 `calc`(全部 Level-2 count 形态,包络 = calcRepeat×64 lanes,原指令全为规范连续 stride);
3. **`SelectTopK`**(仅非 hash,`SqrtsoftplusHashTopK::SelectTopK`):与 `sigmoid_topk` 相同的"vbitsort 块排序 + vmrgsort4 四路归并 + 逐块二路归并"多块循环(AscendC 面:`Sort32` + `MrgSort` 6 参公共重载,2201 各落同一条原语),奇 lane 抽取 topK 索引(存 `indicesTopKUb`;dav_c220 `KmGatherMask` deprecated 1:1 形态 / dav_c310 `KmGatherMaskDintlv` DINTLV 分叉,src 传 `sortMrgTmpUb` 的 `ReinterpretCast<uint32_t>` 内联视图)。排序宽度 `nSortScores = max(numRoutedExperts, 4*SORT_BLOCK_SIZE)`(`SORT_BLOCK_SIZE=32`,定义于 `csrc/kernels/kernel_macro.h`):不足 4 块时 `tailLen = nBlocks - 4` 的 uint64 减法下溢、尾部归并循环走出边界,且归并会消费未初始化 lane 污染 topK,故补齐到 128。补齐段处理与 `softmax_topk` 同构:`InitSortTail`(`SqrtsoftplusHashTopK::InitSortTail`,每 Run 一次)把 `indicesIn` 补齐 lane 索引填 0(`indicesInUb.SetValue`)并以 `PIPE_ALL` 栅栏保序——索引 0 与真实专家重复但其得分恒为 FLOAT_MIN 排在最后,既抢不走 topK 名额,也不会把越界索引喂给 `GatherWeights` 的 `Gather`;`PadCalcTail`(`SqrtsoftplusHashTopK::PadCalcTail`,每 token)把 `calc` 补齐 lane 重钉为 `FLOAT_MIN`(`CalcScores` 按 `DIV_ROUND_UP(numRoutedExperts,64)` 个 repeat 重写 `calc`,专家数非 64 整数倍时写宽覆写补齐段,须逐 token 重钉;取有限的 `FLOAT_MIN` 而非 -inf 是为保持 vbitsort 位序良定义,sqrtsoftplus+bias 的值域远高于它;`SetValue` 前先落 `const float` 局部再传,aicore 禁 double 模板实例化),两侧 `PIPE_ALL` 栅栏将 S 标量写保序于在飞 V 读写。`numRoutedExperts >= 128` 时两函数早退、`tailLen` 与旧版完全一致(N=256 时为 4,N=384 时为 8);低于 128 时 `tailLen` 钳到 0、尾部循环整体跳过(4 路归并已覆盖全部补齐宽度);
4. **`GatherWeights`**(`SqrtsoftplusHashTopK::GatherWeights`):`Muls`(int32 视图,Level-0,原 `vmuls(idx*4)`;注意注释:此处标量必须传裸 int `4`,不能是 float)索引转字节偏移,`Gather`(Level-0)从 `calc_unbiased`(pre-bias)收集 topK 权重 —— hash 与非 hash 两条路径在此汇合(hash 的索引来自 tid2eid,权重同样查 pre-bias 值);
5. **`NormalizeAndScale`**(`SqrtsoftplusHashTopK::NormalizeAndScale`):`ReduceSum`(kernel_macro.h 保留 helper)+`Brcb`+`Div`(Level-0,src1 广播步长非规范)(无条件归一化)+ `Muls(scale)`;
6. **`FillRoutingMap`**(`SqrtsoftplusHashTopK::FillRoutingMap`):`Duplicate` 清零稀疏权重行 `weightsSparse[N]` 与位图 `routingMap[N/32]`,S 管线标量循环 topK 次 `bitmapSet`(保留 helper)+ 稀疏 scatter(`GetValue`/`SetValue`);
7. **`StageOut`/`CopyOut`**(`SqrtsoftplusHashTopK::StageOut` 与 `CopyOut`):V 管线把结果接力到乒乓输出槽 `weightsOutUb[curr]`(bf16 用共享 `ConvertOutput`(bf16 `CAST_RINT`)/ fp32 用 `DataCopy`)与 `routingMapOutUb[curr]`,MTE3 异步 `DataCopyPad` DMA 到 GM —— 计算与搬出乒乓重叠。

### CCE→AscendC 迁移面与保留面

本内核已完成路线 A 迁移(`csrc/kernels/sqrtsoftplus_hash_topk.h`),CCE 内联调用替换为 AscendC API,函数骨架、UB 布局、事件编排与数值逐位不变:

| 原 CCE 调用 | AscendC 替换 | 备注 |
|---|---|---|
| `copy_gm_to_ubuf_align_b32` 直调 / `CopyGmToUbufAligned`(kernel_macro.h helper) | `DataCopyPad` + `DataCopyExtParams`(GM→UB 另传 `DataCopyPadExtParams<T>()`) | 按首元素 `sizeof` 编译期选 b32/b16 原语(与原直调/偶数字节 helper 同字节),长度以字节计;GM 侧 `operator[]` 元素偏移视图定址;tid2eid 行(24B)/inputIds 预取/EPLB 表行原走 b16,现 uint32 绑定落 b32——同字节不同原语、设备逐位一致;EPLB 位图行(UB→GM)经 uint8 视图 `DataCopyPad`,行宽非 4B 倍数时 u32 元素索引无法逐行定址 |
| `copy_ubuf_to_ubuf` | `DataCopy`(UB→UB,`DataCopyParams`) | 同字段替换(nBurst=blockCount、lenBurst=blockLen[32B 块]、gap=0) |
| `vabs`/`vmuls`/`vexp`/`vadds`/`vln`/`vrelu`/`vadd`/`vsqrt`(CalcScores 链,规范连续 stride) | `Abs`/`Muls`/`Exp`/`Adds`/`Ln`/`Relu`/`Add`/`Sqrt`(Level-2 count) | count 包络 = calcRepeat×64 lanes;`vln`/`vrelu` 为本内核首次触达(→ `Ln`/`Relu`,dav_c220 impl 落同一 `vln`/`vrelu` 原语) |
| `vconv_bf162f32` / `vconv_f322bf16r`(`set_vector_1src_xt` 打包) | 共享 `ConvertInput`/`ConvertOutput`(Level-0 全掩码 repeat 形态) | 升精度仅 `NONE`(fp16/bf16 双向);bf16 出口 `RINT` 即 round-to-nearest-even;包络 = repeat×64 == 原 count 精确值 |
| `vbitsort` | `Sort32`(proposal API) | 经 `VbitsortCal` 落同一条原语,repeat 原样传递 |
| `vmrgsort4` | `MrgSort`(proposal API 6 参公共形态) | config(`repeat[7:0]\|validBit[11:8]\|suspension[12]`)与 lengths(每 16bit 一路)的打包和原手工位拼逐位一致;`isExhaustedSuspension=false`(默认)时无 S 管线副作用(`sortedNum` 不写出);尾部两路归并的未用路绑 src0 同址视图,validBit 硬件屏蔽不读取 |
| `vgather(dst, idx, (uint64_t)base, dstRep, rep)` | `Gather`(Level-0:`dst, src, srcOffset, srcBaseOffset, mask, repeatTime, dstRepStride`) | impl 内 `offsetAddr = (uint64_t)srcLocal + srcBaseOffset`——src 绑 `calc_unbiased` 原址的 u32 视图、`srcBaseOffset=0` 等价原裸地址实参;mask 形参按元素计(64 = 全掩码 repeat=1) |
| `vbrcb(dst, src, dstBlk, dstRep, rep)` | `Brcb`(`repeatTime` + `BrcbRepeatParams{dstBlk, dstRep}`) | 落同一条原语,步长原值传递;impl 入口 `ResetMask()` 在全掩码状态下为 no-op |
| `vmuls`(int32 索引 ×4,`srcBlk=0` 非规范 stride) | `Muls`(Level-0:`mask[]` + `UnaryRepeatParams`) | src 步长 0 = repeat 内 8 个源块复读同一 32B 块,Level-2 会改取规范 stride,必须 Level-0 显式传原值 |
| `vdiv`(src1 步长 `0,0` 广播读归一和) | `Div`(Level-0:`mask[]` + `BinaryRepeatParams`) | 同上理由;与 `Brcb` 输出的数据流按原指令组合逐位保持 |
| `vmuls`(规范 stride)/ `vector_dup`(repeat 粒度连续 dst) | `Muls`(Level-2,count=64)/ `Duplicate`(Level-2 count 包络) | 常规替换 |
| `set_flag`/`wait_flag`/`pipe_barrier`/`set_atomic_none`/`block_idx`/`block_num` | `SetFlag`/`WaitFlag<HardEvent::…>`/`PipeBarrier`/`SetAtomicNone`/`GetBlockIdx`/`GetBlockNum` | 逐条平移,事件编排不变(含 `S_MTE2`/`MTE2_S`、`V_S`/`S_V` 双向、EVENT_ID0+curr 动态 ID) |
| `__gm__`/`__ubuf__` 裸指针 | `GlobalTensor`(`SetGlobalBuffer`)+ `LocalTensor` 三参构造同址视图 | bias 空指针判据经 `biasGm.GetPhyAddr()` 完成(null `GM_ADDR` 绑定后即空指针),不保留裸 `__gm__`/`__ubuf__` 成员;`calc_unbiased`/`sortMrgTmp`/`reduceTmp`/`weightsTopK`/`indicesTopK` 因 `Gather`/`Brcb`/`Muls` 的 int32/uint32 语义在调用点内联 `ReinterpretCast` 同址视图;乒乓数组用三参构造临时拷贝赋值 |
| UB 标量读写 `*(p + i)` / `p[i]` | `LocalTensor::SetValue/GetValue` | S 管线同一条解引用 |

**迁移面注记**(`vreducev2` 已于 R16 换出;`bitmapSet` 仍属共享头裸指针保留面,树归约 helper 已张量化):

- `vreducev2` ×1(`SelectTopK` 抽 topK 索引):双架构分叉——dav_c220 走 kernel_macro.h **`KmGatherMask`**(GatherMask deprecated 1:1 形态:impl 直发裸 vreducev2、零掩码副作用,窗口取钉住的全掩码 ambient;src1 由 wrapper 同址绑定);dav_c310 走 Reg 层 **`KmGatherMaskDintlv`**(`vlds DIST_DINTLV_B32` 解交织,零掩码指令/零 tempBuf/零残留);
- kernel_macro.h 的 `ReduceSum`:`LocalTensor` 签名(直接吃 `reduceTmpUb`/`weightsTopKUb` 张量视图);`bitmapSet` 仍按 `__ubuf__` 裸指针交互,调用点以 `(__ubuf__ T *)tensor.GetPhyAddr()` 桥接(`routingMapUb` 等张量视图现场转换——CANN impl 层同款,不再保留任何 raw 指针地址簿成员);
- `set_mask_norm`/`set_vector_mask` 全局初始化:`ReduceSum` 内 `SetMask`/`SetMaskFromHighBit` 及 Level-0 `Muls`/`Div` 依赖全掩码状态、c220 分叉的 deprecated 1:1 形态按 ambient 取窗口(判据),不可删;(0, mask) 残留已不存在,原善后恢复行已随分叉删除。

### UB 内存布局

`Init`(`SqrtsoftplusHashTopK::Init`)精心划分了四类区域(头注释 `SqrtsoftplusHashTopK::Init` 内分区域注释):

- **输入 DMA 乒乓**:`scoresInTmp[2]`(Dtype)、`tid2eidRow[2]`(topK 个 u32)、`tableRow[2]`(EPLB:当前 token 的路由表行);
- **常驻**:`scoresIn`(V 私有 fp32)、`biasIn`、`indicesIn`、`inputIdsArr`(256×u32);
- **计算区(单份,V/S 私有)**:`calc`、`calc_unbiased`、`reduceTmp`、`sortTmp`(2 倍)、`sortMrgTmp`(2 倍)、`weightsTopK`、`indicesTopK`、`weightsSparse`/`routingMap`(物理槽宽 `padOut`)。其中被排序触碰的 `indicesIn`(常驻区)与 `calc`、`sortTmp`、`sortMrgTmp` 按补齐宽度定尺(`padSortN = max(padN, ROUND_UP(nSortScores,64)*4)`,`SqrtsoftplusHashTopK::Init` 内关键字 `padSortN`);`numRoutedExperts >= 128` 时 `padSortN == padN`,UB 布局与旧版逐字节一致;
- **输出 DMA 乒乓**:`weightsOut[2]`(Dtype,物理槽宽 `padNDtypeOut`)、`routingMapOut[2]`(物理槽宽 `padOut`)。

topK 相关缓冲按 256B 向量块对齐(`padK`,`SqrtsoftplusHashTopK::Init` 内 `padK` 注释:ReduceSum/vbrcb/vreducev2 假定块对齐)。输出侧宽度按物理槽数上界取(无 EPLB 时等于逻辑宽度,布局不变)。

### 流水线同步

全算子以计数事件构成多轨软件流水(头注释 `SqrtsoftplusHashTopK::Run` 内 flag 轨道注释):scores 轨道 V↔MTE2 ID0+curr、输出轨道 V↔MTE3 ID0+curr、tid2eid 轨道 V↔MTE2 ID2+curr、EPLB 表行轨道 S↔MTE2 ID4+curr(MTE2 搬入当前 token 的行、S 管线在 `FillRoutingMap` 查表消费,双槽使下一 token 的 DMA 与本 token 的标量查表重叠),`Run` 开头"预置"全部 slot-free flag 使首 token 不阻塞(`SqrtsoftplusHashTopK::Run` 内 `Pre-arm` 预置段),循环结束后 drain 最后一次 set,防止计数 flag 泄漏到下一次 launch(`SqrtsoftplusHashTopK::Run` 末尾 drain 段)。V→S 的 EVENT_ID0 用于 S 管线读 `indicesTopK` 前的栅栏(`NormalizeAndScale` 末尾 `SetFlag<HardEvent::V_S>(EVENT_ID0)` 与 `FillRoutingMap` 开头 `WaitFlag`);S→MTE2 的 EVENT_ID1 用于 tid2eid 行地址可见性(`SqrtsoftplusHashTopK::CopyIn` 内 `addr ready` 栅栏);hash 预取的 MTE2↔S ID0 见 `PrefetchInputIds`。

### 片上缓冲分配与占用汇总(AIV UB)

`Init`(`csrc/kernels/sqrtsoftplus_hash_topk.h` 的 `SqrtsoftplusHashTopK::Init`)自偏移 0 起在 UB 上按"输入 DMA 乒乓 → 常驻 → 计算区 → 输出 DMA 乒乓"四类区域顺序排布:行缓冲以 `padN = ROUND_UP(numRoutedExperts, VECTOR_MAX_NUM_OF_FP32)*4` 定尺,被排序触碰的 `indicesIn`/`calc` 及 `sortTmp`/`sortMrgTmp` 按补齐宽度 `padSortN = MAX(padN, ROUND_UP(nSortScores,64)*4)` 定尺,topK 相关槽位按 256B 向量块对齐(`padK = ROUND_UP(topK,64)*4`),hash 预取窗口 `inputIdsArr` 固定 `ROUND_UP(HASH_INPUT_IDS_BATCH*4, VECTOR_MAX_BYTESIZE)`;计算全程 fp32。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `UB_SIZE=192KB`(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV subblock 各持一份独立 UB、布局相同。dtype 记法:`Dtype` 为 scores/outWeights 元素类型(fp32/bf16),`padNDtype = ROUND_UP(numRoutedExperts, VECTOR_MAX_BYTESIZE/sizeof(Dtype))*sizeof(Dtype)`;hash 与非 hash 共用同一布局(排序缓冲在 hash 路径闲置),`numTokens` 不参与定尺。典型配置:numRoutedExperts=256、topK=6、scale=1.5(V4 门控,`nSortScores=256`、`padSortN == padN`);两条 dtype 路径同取该配置,占用差异仅来自 `padNDtype` 定尺的 4 个 Dtype 槽;下表为无 EPLB 基准,EPLB 时 `weightsSparse`/`routingMap` 与输出乒乓(`weightsOut`/`routingMapOut`)改按物理槽宽(`padOut`/`padNDtypeOut`)定尺并追加 `tableRow[2]`,占用增量约 +3KB。

**AIV UB(预算 `UB_SIZE=192KB`,每 subblock 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | fp32 占用(B) | bf16 占用(B) |
|---|---|---|---|---|---|---|
| `scoresInTmp[2]` | 256 Dtype(得分行 DMA) | Dtype | 2(scores 轨道,ID0+curr) | `padNDtype` | 2048 | 1024 |
| `scoresIn` | 256 float(V 私有 fp32) | float | 1 | `padN` | 1024 | 1024 |
| `biasIn` | 256 float | float | 1 | `padN` | 1024 | 1024 |
| `indicesIn` | 256 uint32 | uint32 | 1 | `padSortN` | 1024 | 1024 |
| `tid2eidRow[2]` | 6 uint32(按 padK 槽位) | uint32 | 2(tid2eid 轨道,ID2+curr) | `padK` | 512 | 512 |
| `inputIdsArr` | 256 uint32(hash 预取窗口) | uint32 | 1 | `ROUND_UP(HASH_INPUT_IDS_BATCH*4, VECTOR_MAX_BYTESIZE)` | 1024 | 1024 |
| `calc` | 256 float | float | 1 | `padSortN` | 1024 | 1024 |
| `calc_unbiased` | 256 float | float | 1 | `padN` | 1024 | 1024 |
| `reduceTmp` | 64 float 槽位 | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `sortTmp` | 512 float(排序工作区) | float | 1 | `2*padSortN` | 2048 | 2048 |
| `sortMrgTmp` | 512 float(排序工作区) | float | 1 | `2*padSortN` | 2048 | 2048 |
| `weightsTopK` | 64 float 槽位(topK=6 载荷) | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `indicesTopK` | 64 uint32 槽位(topK=6 载荷) | uint32 | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `weightsSparse` | 256 float | float | 1 | `padN`(EPLB 时 `padOut`) | 1024 | 1024 |
| `routingMap` | 8 uint32(位图,按 padN 定尺) | uint32 | 1 | `padN` | 1024 | 1024 |
| `weightsOut[2]` | 256 Dtype(输出乒乓) | Dtype | 2(输出轨道,ID0+curr) | `padNDtype`(EPLB 时 `padNDtypeOut`) | 2048 | 1024 |
| `routingMapOut[2]` | 8 uint32(输出乒乓,按 padN 定尺) | uint32 | 2(输出轨道,ID0+curr) | `padN` | 2048 | 2048 |
| `tableRow[2]`(EPLB) | 256 uint32(逻辑宽度行) | uint32 | 2(EPLB 轨道,ID4+curr) | `padN` | +2048 | +2048 |
| **合计** | | | | | **19712**(EPLB ~22.8KB) | **17664**(EPLB ~20.7KB) |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | fp32 路径占用 | 占比 | bf16 路径占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 19712 B | 10.0% | 17664 B | 9.0% |

要点:

- **fp32 路径占用反而高于 bf16**:`padNDtype` 定尺的 `scoresInTmp[2]`/`weightsOut[2]` 四个 Dtype 槽在 fp32 时各 1024 B、bf16 减半到 512 B,这是两条路径唯一的占用差异(其余槽位全为 fp32);
- 排序工作区 `sortTmp`/`sortMrgTmp`(各 `2*padSortN`,合计 4096 B)与 `padN`/`padSortN` 定尺的行缓冲共占主体;hash 路径不排序但共用同一布局,`inputIdsArr` 预取窗口恒为 1024 B(与 numTokens 无关);
- `numRoutedExperts >= 128` 时 `padSortN == padN`(N=256 即是);低于 128(GLM-4.7-Flash 的 64/96)时补齐宽度 `ROUND_UP(128,64)*4 = 512` 接管定尺;
- EPLB 增量:`weightsSparse`/`weightsOut[2]` 按 `padOut`/`padNDtypeOut` 增长(256+16=272 → `padOut`=1280B)+ `tableRow[2]` 2KB,EPLB 合计仍 <12%;
- 防线:kernel 侧查表后 `idx >= nOut` 跳过;host 侧 `ResolveEplbTable` 校验表形状与 %8/容量(Python 适配层另校验载体真实字节数);布局随 `numRoutedExperts` 线性缩放,测试最大 384 专家时 fp32 占用亦仅 28416 B(14.5%),容量风险不存在。
