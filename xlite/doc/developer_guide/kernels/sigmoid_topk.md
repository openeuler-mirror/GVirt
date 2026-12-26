# sigmoid_topk

## 功能概述

带分组限制(group-limited)的 MoE 路由门控算子(DeepSeek-V2/V3 风格):对 router 得分做 sigmoid,加上 bias 后先按专家分组选出 top `nTopkGroup` 个组,再在选中组的专家里选 topK,输出"稀疏权重行 + 路由位图"。数学语义(见测试 `tests/kernels/test_sigmoid_topk.py` 参考实现段,关键字 `scores_sigmoid`/`group_scores`):

```text
s = sigmoid(scores)                    # 未加 bias 的"原始"得分
b = s + bias                           # biased 得分,仅用于选路
groupScores[g] = sum(top2(b[g*nEpg : (g+1)*nEpg]))   # 组得分 = 组内 top2 之和
groupIdx = topk(groupScores, nTopkGroup)
b 去掉未选中组的专家(masked)
topkI = topk(b_masked, topK);  topkW = s.gather(topkI)   # 权重取未加 bias 的原值!
topkW = topkW / sum(topkW) * scale     # normTopKProb 时归一,再乘 scale
```

关键细节:**bias 只引导选路,权重取 pre-bias 的 sigmoid 值**(同一语义的 "bias steers topk only" 注释见 `csrc/kernels/sqrtsoftplus_hash_topk.h` 头部;本算子的 `Gather` 从 `calc_unbiased`(pre-bias)收集权重对应此语义,见 `csrc/kernels/sigmoid_topk.h` 的 `SigmoidTopK::SelectTopK`,关键字 `Gather(weightsTopK` 段))。

## 输入输出参数

Python 侧调用(`tests/kernels/test_sigmoid_topk.py` 中 `sigmoid_topk(rt, ...)` 调用):

```python
sigmoid_topk(
    rt,
    scores,
    indices,
    bias,
    scale,
    out_weights,
    out_routing,
    n_group,
    n_topk_group,
    top_k,
    norm_top_k_prob,
    expert_replica_routing_table=None,
)
```

EPLB(上游 MRV2 `--enable-eplb`)下,门控把逻辑→物理专家重映射融合进本 kernel(与 `softmax_topk.md` 的融合重映射一节同机制):传入 `expert_replica_routing_table` 路由表(`[numRows, nRoutedExperts]` int32)时,token 行 `t` 的散列目标为 `phy = expert_replica_routing_table[t % numRows][topkI[j]]`(含逐 token 行副本轮转),输出宽度变为物理槽数;未绑定时行为与旧版完全一致(零额外开销)。测试见 `tests/kernels/test_eplb_gate_topk.py`。

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpSigmoidTopK`。kernel 签名(`csrc/kernels/sigmoid_topk.h` 的 `SIGMOID_TOPK_FUNC_DEFINE` 宏 / `sigmoid_topk_<dtype>` 入口):

```cpp
sigmoid_topk_<dtype>(GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, float scale,
                     GM_ADDR weightsMap, GM_ADDR routingMap, GM_ADDR routingTable,
                     uint32_t numTokens, uint32_t numRoutedExperts,
                     uint32_t numPhysicalExperts, uint32_t numRows, uint32_t nGroup,
                     uint32_t nTopkGroup, uint32_t topK, bool normTopKProb)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| scores | 输入 | `[numTokens, numRoutedExperts]` | fp32 / bf16 | router logits |
| indices | 输入 | `[numRoutedExperts]` | int32 | `arange` 恒等索引表(host 传 `indices.shape[0]` 作为专家数) |
| bias | 输入(可选) | `[numRoutedExperts]` | fp32 | 专家 bias(加性校正,只影响选路)。**可传空 tensor**:host 侧 `TensorPtr()` 得到 `nullptr`,device 端跳过搬运并把 UB 的 `biasIn` 一次性清零,使 bias 加法成为精确 no-op。无 `e_score_correction_bias` 的模型(如 GLM-4.7-Flash 的 `noaux_tc`)走此路径 |
| scale | — | 标量 | float | 权重缩放(route_scale),归一化后相乘 |
| weightsMap | 输出 | `[numTokens, numRoutedExperts]`(EPLB 时 `[numTokens, numPhysicalExperts]`) | 与 scores 同 dtype | 稀疏权重行:被选(物理)槽位为归一化×scale 的权重,其余 0 |
| routingMap | 输出 | BIT1 打包,每行 `ceil(输出列数/8)` 字节 | BIT1 | 每个被选(物理)槽位置 1 bit |
| expert_replica_routing_table | 输入(可选) | `[numRows, numRoutedExperts]` | int32 | EPLB 逐 token 行逻辑→物理路由表;null = 不重映射 |
| numTokens / numRoutedExperts / numPhysicalExperts / numRows / nGroup / nTopkGroup / topK / normTopKProb | — | 标量 | uint32 / bool | 测试配置:(160,1,1,8)、(256,8,4,8)、(256,1,1,8)、(64,1,1,4)(GLM-4.7-Flash,含有 bias / 无 bias 两种)、(96,1,1,8)(非 64 倍数,覆盖 PadScoresTail 补齐重钉路径),即专家数 64/96/160/256、组数 1/8、组选数 1/4、topK=4/8;`nExpertsPerGroup = numRoutedExperts / nGroup`,候选得分长度 `nScores = nGroup==1 ? numRoutedExperts : nTopkGroup*nExpertsPerGroup`(`csrc/kernels/sigmoid_topk.h` 的 `SigmoidTopK::Init`,关键字 `nScores`),而**实际参与排序的宽度**是 `nSortScores = max(nScores, 4*SORT_BLOCK_SIZE)`(`csrc/kernels/sigmoid_topk.h` 的 `SigmoidTopK::Init`,关键字 `nSortScores`,详见下文 SelectTopK) |

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
|---|---|---|
| `sigmoid_topk_float` | `csrc/kernels/sigmoid_topk_float.cpp` | scores/weightsMap 为 fp32 |
| `sigmoid_topk_bfloat16_t` | `csrc/kernels/sigmoid_topk_bfloat16_t.cpp` | scores/weightsMap 为 bf16(核内 fp32 计算,输出经共享 `ConvertOutput`(bf16 `CAST_RINT`,即原 `vconv_f322bf16r`) 转回) |

dtype 分派见 `csrc/op.cpp` 的 `XliteOpSigmoidTopK`(dtype 分派分支,indices 须 INT32、routingMap 须 BIT1)。纯向量核。

## topK 上限契约(issue #70)

**`topK <= 8`(`csrc/kernels/kernel_param.h` 的 `MOE_GATE_MAX_TOPK`,host 侧 `XliteOpSigmoidTopK` 在 launch 前抛 RuntimeError)**。依据:`SelectTopK` 的权重收集习语用 `Muls<int32_t>(..., UnaryRepeatParams(1, 0, 0, 0))` 计算 Gather 字节偏移——`srcBlkStride=0` 使 repeat 的 8 个源 32B 块复读同一块,只有 `indicesTopK[0..7]` 参与偏移;随后 64 lane 的 `Gather` 按 `i % 8` 平铺源下标。`topK > 8` 时输出权重位置 `[8, topK)` 复读位置 `[0, 8)` 的下标——抽到的是前 8 个下标对应专家的权重、与输出 bitmap 的 expert id 错配,且 `ReduceSum(weightsTopK, topK)` 归一化分母吸收重复值后连前 8 个位置的权重也一并错(实测 910B master d4b3ef1b:topK=16 时 9/9 token 行呈"8 个值各出现 2 次"的重复对签名,与 fp32 参考链全量 mismatch;topK=8 对照组 PASS)。该非规范 stride 是迁移刻意保留的形态(Level-2 会将其规范化并改变行为),在役模型路由 topK 恰好全部 <= 8(DeepSeek V 系 6、GLM-4.7 4、V3 8),故修复选择 host fail-fast 把静默损坏变显式错误而非改 kernel 习语;未来 topK > 8 需求要求把 gather 改为逐 lane 偏移(canonical Muls stride + Gather 掩码重整窗),属行为扩展、需单独评估 codegen 与同步字布局影响。负向回归见 `tests/kernels/test_sigmoid_topk.py` 的 `test_sigmoid_topk_rejects_topk_above_8`(默认 gate,topK ∈ {9, 16} 断言 fail-fast)。

## 实现原理

### 任务划分

`Run`(`csrc/kernels/sigmoid_topk.h` 的 `SigmoidTopK::Run`):token 维跨核交错(`tokenIdx = block_idx; tokenIdx += block_num`,`SigmoidTopK::Run` 内 token 循环),每 token 独立。恒等索引 `indicesIn` 在循环外预取一次(`SigmoidTopK::Run` 开头 `DataCopyPad(indicesInUb, ...)`),紧接 `SigmoidTopK::InitSortTail` 把排序补齐尾部的 lane 填成 `FLOAT_MIN`/索引 0;`biasIn` 同样在循环前一次性搬入(bias 是 fp32,`SigmoidTopK::Run` 开头的 has-bias 分支)——**当 bias 为空指针时跳过该次搬运**,改为在 `Run` 里用 `Duplicate` 把 `biasIn` 清零一次(`calcRepeat*64*4 == pad`,恰好覆盖整个缓冲区),使 `CalcGroupScores` 里两处无条件的 `Add(..., biasInUb, ...)` 成为加 0.0 的精确 no-op,无需为有/无 bias 复制两套分支。空指针判据直接读裸成员 `biasGm != nullptr`(null `GM_ADDR` 转型后即空指针,GM 搬运经使用点 `GmView(biasGm)` 视图)。

### 单 token 流水(6 阶段)

1. **`InitOutBuf`**(`SigmoidTopK::InitOutBuf`):清零输出位图与权重行;
2. **`CopyInScores`**(`SigmoidTopK::CopyInScores`):得分 + bias 搬入(bf16 经 `scoresInTmp` 中转);
3. **`CalcSigmoid`**(`SigmoidTopK::CalcSigmoid`):bf16 经共享 `ConvertInput`(升精度 `CAST_NONE`)转 fp32 后,`Duplicate(0)` + `Sub` 得 `-x`,`Exp`、`Add`(+1)、`Div` 得 `1/(1+exp(-x))`,存入 `calc_unbiased`。其中在 `Sub` 后即 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)` 提前释放搬入缓冲(`SigmoidTopK::CalcSigmoid` 内提前释放 MTE2 段),使**下一 token 的得分搬入与本 token 的 exp/div 计算重叠**;
4. **`CalcGroupScores`**(`SigmoidTopK::CalcGroupScores`):
   - `nGroup == 1`:直接 `scores = calc_unbiased + bias`(`SigmoidTopK::CalcGroupScores` 内 `nGroup == 1` 分支),无分组;
   - `nGroup > 1`:`calc = calc_unbiased + bias`;对每组做 `Sort32`(proposal API,2201 落 `vbitsort` 原语;组内按 `SORT_BLOCK_SIZE=32` 位排序),S 管线取 `sortTmp[0] + sortTmp[2]` 即**组内 top2 之和**作为组得分(降序排序的前两个值载荷位于偏移 0 和 2,`SigmoidTopK::CalcGroupScores` 内组循环对 `sortTmp` 裸成员指针解引用读偏移 0/2——GetValue 的 `__inout_pipe__(S)` 隐式同步由 `V_S` 配对取代);再对 `nTopkGroup` 个组得分 `Sort32` + 被选组号的奇 lane 抽取(双架构分叉)存入 `groupIndices` 槽(裸成员,两分支均经 `UbView` 视图入参);最后 S 管线把被选组的 `calc`(biased 得分)与 `indicesIn`(对应索引段)按组拷贝拼接成连续候选区 `scores`/`indices`(每组 `nExpertsPerGroup` 个,`SigmoidTopK::CalcGroupScores` 内 `DataCopy`(UB→UB) 拼接循环,组号经 `groupIndices` 裸成员指针解引用读),未选组专家即被剔除;
5. **`SelectTopK`**(`SigmoidTopK::SelectTopK`)—— **排序式 topk + 多块循环归并**(候选长度 `nScores` 超过 4 个 32 元素块时,如 256 专家/8 组×4 组=128 候选)。由于 `vmrgsort4` 是**无条件 4 路归并**(AscendC `MrgSort` 落同一条原语),排序宽度必须 ≥ `4*SORT_BLOCK_SIZE = 128`;当 `nScores < 128`(如 GLM-4.7-Flash 的 64 专家)时用 `nSortScores = max(nScores, 128)` 补齐,并把 `scores`/`indices`/`indicesIn`/`sortTmp`/`sortMrgTmp` 按补齐后的宽度定尺。补出的 lane 由 `SigmoidTopK::InitSortTail` 一次性填 `FLOAT_MIN`/索引 0——必然排在最后,既抢不到 topK 名额,也不会给 `Gather` 喂越界索引。注意 `nGroup == 1` 时 `CalcGroupScores` 的 `Add` 按 `calcRepeat` 整 repeat 写 `scores`,专家数非 64 整数倍(如 96)时写宽越过 `nRoutedExperts` 覆写补齐段:因此 `SelectTopK` 排序前先调 `SigmoidTopK::PadScoresTail` 每 token 重钉 `FLOAT_MIN`(S 标量写,两侧 `PIPE_ALL` 栅栏分别保序于 V 管线写入/读取);`nGroup > 1` 拼接循环恰好只写 `nScores` 个 lane,一次性填充仍然有效:
   - `Sort32(sortTmp, scores, ...)` 对全部候选按 32 一组位排序;
   - `MrgSort` 先归并前 4 块(`validBit=0xF`),结果经 `DataCopy` 拷回 `sortTmp`;
   - `for i in 4..4+tailLen`:`MrgSort` 二路归并("累计结果" + "下一块",`validBit=0b11`,长度编码 `32*i | 32<<16`)逐块并入(`SigmoidTopK::SelectTopK` 内 `for (i = 4; ...)` 归并循环)——tailLen = `nSortScores/32 - 4`,实现为 `nSortBlocks > 4 ? nSortBlocks - 4 : 0`,避免 `nScores < 128` 时 uint64 下溢;
   - 奇 lane 抽 topK 索引 `indicesTopK`(双架构分叉);`Muls`(int32 视图, Level-0)把索引 ×4 转字节偏移,`Gather` 从 `calc_unbiased`(pre-bias sigmoid)按索引收集权重 `weightsTopK`(`SigmoidTopK::SelectTopK` 内 `Gather`(src 取 `calcUnbiasedUb.ReinterpretCast<uint32_t>()`) 段);
   - `normTopKProb` 时 `ReduceSum`(helper)+`Brcb`+`Div`(Level-0) 归一;`Muls` 乘 `scale`;
6. **`FillOutMap` / `CopyOutMap`**(`SigmoidTopK::FillOutMap` 与 `CopyOutMap`):S 管线标量循环 `bitmapSet` + 稀疏权重 scatter —— EPLB 时索引先经 `tableRowUb.GetValue(idx)` 译为物理槽位(表行在 `CopyInScores` 经 S↔MTE2 EVENT_ID2 槽位环搬入,机制同 `softmax_topk.md`);bf16 转换后位图与权重行经 `DataCopyPad` 搬出到 GM——位图行宽 `DIV_ROUND_UP(nOut, 8)` 字节、经 uint8 视图 `routingMapBytesGm` 定址(行距非 4B 倍数时 u32 元素索引无法逐行定址),权重行经 `weightsMapGm` 元素索引(与上游原生拼写一致;无 EPLB 时 `nOut == nRoutedExperts`)。

### CCE→AscendC 迁移面与保留面

本内核已完成路线 A 迁移(`csrc/kernels/sigmoid_topk.h`),CCE 内联调用替换为 AscendC API,函数骨架、UB 布局、事件编排与数值逐位不变:

| 原 CCE 调用 | AscendC 替换 | 备注 |
|---|---|---|
| `copy_gm_to_ubuf_align_b32` / `copy_ubuf_to_gm_align_b32` | `DataCopyPad` + `DataCopyExtParams`(GM→UB 另传 `DataCopyPadExtParams<T>()`) | 按首元素 `sizeof` 编译期选 b32/b16 原语(与原直调同一条),字节长度不变;GM 侧 `operator[]` 元素偏移视图定址 |
| `copy_ubuf_to_ubuf` | `DataCopy`(UB→UB,`DataCopyParams`) | 同字段替换(nBurst=blockCount、lenBurst=blockLen[32B 块]、gap=0),impl(`DataCopyUB2UBImpl`)落同一条原语 |
| `vector_dup`(repeat 粒度、连续 dst) | `Duplicate`(Level-0 `isSetMask=false`) | 入口 pin 全窗 mask 后按 repeat 计数覆盖(包络 = repeat × 64 lanes,覆盖区间与原 repeat 写逐位一致,不逐调用发 count 掩码) |
| `vsub`/`vadd`/`vdiv`/`vexp`(连续 stride) | `Sub`/`Add`/`Div`/`Exp`(Level-0 `isSetMask=false`) | 同上包络;原地 `Sub(x, x, y)` 合法(向量单元先读后写) |
| `vconv_bf162f32` / `vconv_f322bf16r`(`set_vector_1src_xt` 打包) | 共享 `ConvertInput`/`ConvertOutput`(Level-0 全掩码 repeat 形态) | 升精度仅 `NONE`(fp16/bf16 双向);bf16 出口 `RINT` 即 round-to-nearest-even;包络 = repeat×64 == 原 count 精确值 |
| `vbitsort` | `Sort32`(proposal API) | 经 `VbitsortCal` 落同一条原语,repeat 原样传递 |
| `vmrgsort4` | `MrgSort`(proposal API 6 参公共形态) | config(`repeat[7:0]\|validBit[11:8]\|suspension[12]`)与 lengths(每 16bit 一路)的打包和原手工位拼逐位一致;`isExhaustedSuspension=false`(默认)时无 S 管线副作用(`sortedNum` 不写出);未用路绑同址视图,validBit 硬件屏蔽 |
| `vgather(dst, idx, (uint64_t)base, dstRep, rep)` | `Gather`(Level-0:`dst, src, srcOffset, srcBaseOffset, mask, repeatTime, dstRepStride`) | **vgather 首个迁移样本**:impl 内 `offsetAddr = (uint64_t)srcLocal + srcBaseOffset`,把 src 绑 base 原址的 u32 视图、`srcBaseOffset=0` 即等价原裸地址实参;**mask 形参按元素计**(64 = 全掩码 repeat=1,Level-2 count 形态内部即如此传),`dstRepStride` 原值保留(repeat=1 下不生效) |
| `vbrcb(dst, src, dstBlk, dstRep, rep)` | `Brcb`(`repeatTime` + `BrcbRepeatParams{dstBlk, dstRep}`) | **vbrcb 首个迁移样本**:落同一条原语,步长原值传递;impl 入口 `ResetMask()` 在全掩码状态下为 no-op |
| `vmuls`(int32 索引 ×4,`srcBlk=0` 非规范 stride) | `Muls`(Level-0:`mask[]` + `UnaryRepeatParams`) | src 步长 0 = repeat 内 8 个源块复读同一 32B 块(索引按 k%8 复读),Level-2 会改取规范 stride 改变行为,必须 Level-0 显式传原值 |
| `vdiv`(src1 步长 `0,0` 广播读归一和) | `Div`(Level-0:`mask[]` + `BinaryRepeatParams`) | 同上理由;与 `Brcb` 输出的数据流按原指令组合逐位保持 |
| `vmuls`(规范 stride) | `Muls`(Level-0 `isSetMask=false`,count=64) | 入口 pin 全窗 mask,re×64 包络不变 |
| `set_flag`/`wait_flag`/`pipe_barrier`/`set_atomic_none`/`block_idx`/`block_num` | `SetFlag`/`WaitFlag<HardEvent::…>`/`PipeBarrier`/`SetAtomicNone`/裸内建 `block_idx`/`block_num`(先前的 AscendC 轮曾换 `GetBlockIdx`/`GetBlockNum`,后随 raw block geometry 恢复统一回裸内建) | 逐条平移,事件编排不变(含 `S_MTE3`、`S_V`/`V_S` 双向) |
| `__gm__`/`__ubuf__` 裸指针 | 裸指针成员 + 使用点 `GmView`/`UbView` 重绑(auto-sync 修复的 baseline 形态) | bias 的空指针判据直接读裸成员 `biasGm != nullptr`;排序/归约缓冲的 int32/uint32 语义视图在调用点经 `ReinterpretCast` 即时派生(`Gather`/`Brcb`/`Muls` 调用面),`*Elems` 元素计数随成员保存 |
| UB 标量读写 `*(p + i)` / `p[i]` | 标量写 `LocalTensor::SetValue`;标量读 `GetPhyAddr` 裸读 | S 管线同一条解引用;读侧 GetValue 的 `__inout_pipe__(S)` 隐式同步由显式 `V_S`/`S_V` 配对取代(组 top2、组号、`FillOutMap` 的 indicesTopK/weightsTopK 读) |

**迁移面注记**(`vreducev2` 已于 R16 换出;`bitmapSet` 仍属共享头裸指针保留面,树归约 helper 已回退为裸指针签名、张量重载并存):

- `vreducev2` ×2(组选路抽组号、`SelectTopK` 抽 topK 索引):双架构分叉——dav_c220 走 kernel_macro.h **`GatherMask`**(GatherMask deprecated 1:1 形态:impl 直发裸 vreducev2、零掩码副作用,窗口取调用方 ambient——组选路 `SetMask(nTopkGroup)` 窗口 + 恢复全掩码、SelectTopK 钉住的全掩码;src1 由 wrapper 同址绑定,勿用 4 参形态的 +4KB 派生哑指针(507035 越界实证));dav_c310 无 1:1 `GatherMaskImpl`,走 **`GatherMask`**——原 `vlds DIST_DINTLV_B32` 路径在 dav-c310-vec 后端无降级(A5 编译失败),现按非弃用 GatherMask pattern 形态的 count-mode squeeze 软件挤压实现,留 (0,count) 残留并借用 `UB_SIZE` 上方 8KB VF 栈保留区起始的 32B 库 scratch(u32 squeeze 不访问它——pattern 经 `MoveMask` 取自掩码寄存器),helper 尾部恢复全掩码 + norm 模式(该恢复 load-bearing),产出稠密前缀;
- `kernel_macro.h` 的 `ReduceSum`/`SetMask`/`bitmapSet` helper:共享头;`ReduceSum` 现以裸指针重载被调用(`ReduceSum(reduceTmpUb, weightsTopKUb, topK)` 直吃 raw 成员,LocalTensor 重载并存);`SetMask` 为窗口 pin(长度入参,内部走 `SetVectorMask`);`bitmapSet` 仍按 `__ubuf__` 裸指针交互,调用点直接传 `(__ubuf__ uint64_t *)routingMapOutUb` 裸成员转换;
- `set_mask_norm`/`set_vector_mask` 全局初始化与恢复行:`SetMask`(组选路窗口)及 Level-0 `Muls`/`Div` 依赖全掩码状态、c220 分叉的 deprecated 1:1 形态按 ambient 取窗口(判据),不可删;dav_c310 的 count-mode squeeze 留 (0,count) 残留,但 helper 尾部的全掩码 + norm 恢复行即刻清除——两条分叉都以全掩码状态退出。

**迁移陷阱(本轮实证)**:`SetValue` 模板按实参类型实例化,直接传 `FLOAT_MIN`(`-3.4028235e+38`,double 字面量)会以 `S=double` 实例化,impl 内 `static_cast<float>(value)` 触发 aicore "cast to/from double precision floating variable is not allowed" 编译错;先 `const float tailFill = FLOAT_MIN;`(原实现 `float min = -3.4028235e+38` 同款常量初始化,编译期折叠)再传入。另注意成员名与 `GM_ADDR` 形参同名(如已删除的 raw 成员 `scores`)时必须 `this->` 限定,否则地址空间不匹配报错。

`Init`(`SigmoidTopK::Init`)按 `nRoutedExperts` 上界(`pad = ROUND_UP(N,64)*4` 字节)分配,全部槽位持裸 `__ubuf__` 指针成员、使用点经 `UbView` 重绑(`*Elems` 计数随成员保存):`scoresInUb`/`biasInUb`/`routingMapOutUb`/`weightsOutUb`/`calcUnbiasedUb`/`calcUb`/`reduceTmpUb` 各一份 pad;**被排序触碰的** `indicesInUb`/`scoresUb`/`indicesUb` 用 `idxPad = max(pad, ROUND_UP(nSortScores,64)*4)`(`SigmoidTopK::Init` 内关键字 `idxPad`),`sortTmpUb`/`sortMrgTmpUb` 用 `2*idxPad`(对应上文 SelectTopK 的 128 候选下限);`groupScoresUb`/`groupIndicesUb`/`weightsTopKUb`/`indicesTopKUb` 各一个 256B 向量块;bf16 额外 `scoresInTmpUb`/`weightsOutTmpUb`。输出侧缓冲(`routingMapOutUb`/`weightsOutUb`/`weightsOutTmpUb`)按物理槽数上界 `padOut` 分配、EPLB 表行 `tableRowUb` 按 `pad`(逻辑宽度)分配(无 EPLB 时均等于 `pad`,布局不变)。对 `nScores >= 128` 的所有配置 `idxPad == pad`,布局与历史版本逐字节一致。

同步轨道:V↔MTE2 EVENT_ID0(得分搬入)、MTE3↔V EVENT_ID0/1(位图/权重搬出)、V↔S EVENT_ID0(排序结果供标量读,如组 top2、被选组拼接)、S↔MTE2 EVENT_ID2(EPLB 表行槽位环,机制同 `softmax_topk.md`)。`CalcSigmoid` 中提前释放 MTE2 轨道实现 token 间搬入/计算重叠是本算子流水的一个特点(`SigmoidTopK::CalcSigmoid` 内 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)` 提前释放段)。

### 片上缓冲分配与占用汇总(AIV UB)

`Init`(`csrc/kernels/sigmoid_topk.h` 的 `SigmoidTopK::Init`)自偏移 0 起在 UB 上顺序累进排布:普通行缓冲以 `pad = ROUND_UP(numRoutedExperts, VECTOR_MAX_NUM_OF_FP32)*4` 定尺,被排序触碰的 `indicesInUb`/`scoresUb`/`indicesUb` 及 `sortTmpUb`/`sortMrgTmpUb` 按 `idxPad = MAX(pad, ROUND_UP(nSortScores,64)*4)` 定尺;计算与排序全程 fp32,bf16 仅多两个 Dtype 中转槽。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV subblock 各持一份独立 UB、布局相同。dtype 记法:`Dtype` 为 scores/weightsMap 元素类型(fp32/bf16),`padDtype = ROUND_UP(numRoutedExperts, VECTOR_MAX_BYTESIZE/sizeof(Dtype))*sizeof(Dtype)`;`bias` 恒为 fp32(`biasInUb` 与 dtype 路径无关),`numTokens` 不参与定尺。典型配置:numRoutedExperts=256、nGroup=8、nTopkGroup=4、topK=8、带 bias(DeepSeek-V3 门控)——`nScores = nTopkGroup*nExpertsPerGroup = 128` 恰触 vmrgsort4 下限、`idxPad == pad`;两条 dtype 路径同取该配置,占用差异仅来自 bf16 中转槽;下表为无 EPLB 基准,EPLB 时输出侧缓冲(`routingMapOutUb`/`weightsOutUb`/`weightsOutTmpUb`)改按 `padOut = ROUND_UP(numPhysicalExperts, 64)*4` 定尺并追加 `tableRowUb`(逻辑宽度 `pad`),占用增量 fp32 约 +1536 B(≈1.5KB:2 个输出缓冲 `routingMapOutUb`/`weightsOutUb` 各 `padOut−pad` 256 B + `tableRowUb` 1024 B),bf16 再加 `weightsOutTmpUb` 的 256 B。

**AIV UB(预算 `UB_SIZE=192KB`,每 subblock 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | fp32 占用(B) | bf16 占用(B) |
|---|---|---|---|---|---|---|
| `scoresInUb` | 256 float | float | 1 | `pad` | 1024 | 1024 |
| `biasInUb` | 256 float | float | 1 | `pad` | 1024 | 1024 |
| `indicesInUb` | 256 uint32 | uint32 | 1 | `idxPad` | 1024 | 1024 |
| `routingMapOutUb` | 8 uint32(位图,按 pad 定尺) | uint32 | 1 | `pad`(EPLB 时 `padOut`) | 1024 | 1024 |
| `weightsOutUb` | 256 float | float | 1 | `pad`(EPLB 时 `padOut`) | 1024 | 1024 |
| `calcUnbiasedUb` | 256 float | float | 1 | `pad` | 1024 | 1024 |
| `calcUb` | 256 float | float | 1 | `pad` | 1024 | 1024 |
| `scoresUb` | 128 float(nScores 候选区) | float | 1 | `idxPad` | 1024 | 1024 |
| `indicesUb` | 128 uint32(nScores 候选区) | uint32 | 1 | `idxPad` | 1024 | 1024 |
| `groupScoresUb` | 64 float 槽位(8 个组得分) | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `groupIndicesUb` | 64 uint32 槽位(4 个被选组号) | uint32 | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `reduceTmpUb` | 256 float | float | 1 | `pad` | 1024 | 1024 |
| `sortTmpUb` | 512 float(排序工作区) | float | 1 | `2*idxPad` | 2048 | 2048 |
| `sortMrgTmpUb` | 512 float(排序工作区) | float | 1 | `2*idxPad` | 2048 | 2048 |
| `weightsTopKUb` | 64 float 槽位(topK=8 载荷) | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `indicesTopKUb` | 64 uint32 槽位(topK=8 载荷;fp32 路径为末尾槽,仅 bf16 路径其后还有 `scoresInTmpUb`/`weightsOutTmpUb`) | uint32 | 1 | `pad` | 1024 | 1024 |
| `scoresInTmpUb` | 256 Dtype(仅 bf16) | Dtype | 1 | `padDtype` | — | 512 |
| `weightsOutTmpUb` | 256 Dtype(仅 bf16,末尾槽) | Dtype | 1 | `padDtype`(EPLB 时 `padDtypeOut`) | — | 512 |
| `tableRowUb`(EPLB) | 256 uint32(逻辑宽度行) | uint32 | 1 | `pad` | +1024 | +1024 |
| **合计** | | | | | **16128**(EPLB ~17.25KiB) | **17152**(EPLB ~18.5KiB) |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | fp32 路径占用 | 占比 | bf16 路径占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 16128 B | 8.2% | 17152 B | 8.7% |

要点:

- **8 个 `pad` 定尺的行缓冲是占用主体**(合计 8192 B,占 fp32 路径的 51%),`sortTmp`/`sortMrgTmp` 各 2048 B 次之(合计 25%);分组路径特有的 `groupScores`/`groupIndices` 与 `weightsTopK` 三个 256B 向量块占比极小;
- DeepSeek-V3 配置下 `nScores=128` 恰等于 vmrgsort4 归并下限,`idxPad == pad`;`nGroup==1` 且专家数 <128(如 GLM-4.7-Flash 的 64)时 `idxPad` 改由补齐宽度(512)接管定尺;
- EPLB 增量:输出侧缓冲按 `padOut` 增长(256+16=272 → `padOut`=1280B vs `pad`=1024B)+ `tableRow` 1KB,占用仍 <9.8%;
- 防线:kernel 侧查表后 `idx >= nOut` 跳过、`Init` 末尾 `assert(off <= UB_SIZE)` 守卫(布局可容纳 UB 的快速失败断言);host 侧 `ResolveEplbTable` 校验表形状与 %8/容量(Python 适配层另校验载体真实字节数);布局随 `numRoutedExperts` 线性缩放,现实专家数下占用 <9%,容量风险不存在。
