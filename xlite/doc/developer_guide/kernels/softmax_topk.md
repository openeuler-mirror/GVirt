# softmax_topk

## 功能概述

MoE(Mixture of Experts)路由门控算子:对每个 token 的 router 得分做 softmax,再选出 topK 个专家,输出"稀疏权重行 + 专家路由位图"两个结果(DeepSeek 系列模型 `norm_topk_prob=True` 的标准门控,`softmax → topk → 归一化` 全融合在单个向量 kernel 内)。排序宽度随专家数自适应:`numRoutedExperts` 低于 `vmrgsort4` 无条件 4 路归并的下限 `4*SORT_BLOCK_SIZE = 128`(如 GLM-4.7-Flash 的 64 专家)时补齐到 128;高于 128 时由 `MrgSort` 按 4 叉平衡树逐层归并(见实现原理 SelectTopK 段),因此 256 专家的 Qwen3.5-MoE / 512 专家的 Qwen3.8-Max 同样适用。数学语义(见测试 `tests/kernels/test_softmax_topk.py` 参考实现段,关键字 `standard_softmax`/`torch.topk`):

```text
p = softmax(scores)                       # [nRoutedExperts]
topkW, topkI = topk(p, topK)              # 取 topK
topkW = topkW / sum(topkW)                # normTopKProb 时
weightsMap[i, topkI[j]] = topkW[j]        # 稀疏权重(其余为 0)
routingMap[i] |= bit(topkI[j])            # 位图路由
```

EPLB(上游 MRV2 `--enable-eplb`)下,门控进一步把逻辑→物理专家重映射**融合进本 kernel**:传入 `expert_replica_routing_table` 路由表(`[numRows, nRoutedExperts]` int32)时,token 行 `t` 的散列目标为 `phy = expert_replica_routing_table[t % numRows][topkI[j]]`(与原生路径 `ascend_eplb_map_to_physical` 字节等价,含逐 token 行的副本轮转 —— 冗余专家的流量在两个副本间交替而非固定命中其一),输出宽度变为物理槽数:

```text
weightsMap[i, expert_replica_routing_table[i % numRows][topkI[j]]] = topkW[j]
routingMap[i] |= bit(expert_replica_routing_table[i % numRows][topkI[j]])
```

`expert_replica_routing_table` 未绑定时行为与旧版完全一致(逻辑 id 直写,零额外开销)。测试见 `tests/kernels/test_eplb_gate_topk.py`。

## 输入输出参数

Python 侧调用(`tests/kernels/test_softmax_topk.py` 中 `softmax_topk(rt, ...)` 调用):

```python
softmax_topk(rt, scores, indices, weights_out, indices_out, topK, normTopKProb, expert_replica_routing_table=None)
```

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpSoftmaxTopK`。kernel 签名(`csrc/kernels/softmax_topk.h` 的 `SOFTMAX_TOPK_FUNC_DEFINE` 宏 / `softmax_topk_<dtype>` 入口):

```cpp
softmax_topk_<dtype>(GM_ADDR scores, GM_ADDR indices, GM_ADDR weightsMap,
                     GM_ADDR routingMap, GM_ADDR routingTable, uint32_t numTokens,
                     uint32_t numRoutedExperts, uint32_t numPhysicalExperts,
                     uint32_t numRows, uint32_t topK, bool normTopKProb)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| scores(即 scores) | 输入 | `[numTokens, numRoutedExperts]` | fp32 / bf16 | router logits |
| indices | 输入 | `[numRoutedExperts]` | int32 | `arange` 恒等索引表(host 传 `indices.shape[0]` 作为专家数) |
| weightsMap | 输出 | `[numTokens, numRoutedExperts]`(EPLB 时 `[numTokens, numPhysicalExperts]`) | 与 scores 同 dtype | 稀疏权重行:被选物理槽位为归一化后的概率,其余为 0 |
| routingMap | 输出 | BIT1 打包,每行 `ceil(输出列数/8)` 字节 | BIT1 | 每个被选物理槽位置 1 bit。注意:BIT1 语义下每 32 个专家打包为 1 个 u32(测试 `tests/kernels/test_softmax_topk.py` BIT1 打包段,关键字 `elem / 64`、`1 << (elem % 64)` 是因为 BIT1 张量在 torch 侧被视作 int64 承载);kernel 每 token DMA 精确 `ceil(输出列数/8)` 字节,EPLB 物理槽数非 32 倍数时(如 256+16=272 → 34B/行)行距非 4B 倍数,经 uint8 字节视图以原生 `DataCopyPad` 按字节精确读写,测试侧载体须按字节承载(`tests/kernels/test_eplb_gate_topk.py` 的 int8 载体) |
| expert_replica_routing_table | 输入(可选) | `[numRows, numRoutedExperts]` | int32 | EPLB 逐 token 行逻辑→物理路由表;null = 不重映射 |
| numTokens / numRoutedExperts / numPhysicalExperts / numRows / topK / normTopKProb | — | 标量 | uint32 / bool | 测试配置:nRoutedExperts=64/128/192/256/512(64 覆盖 <128 的补齐路径,192/256/512 覆盖尾块累积归并),topK=8,normTopKProb=True。测试仅取 64 的倍数是测试侧 BIT1 位图以 int64 承载的约束:kernel 本身按 `nRoutedExperts/32` 个 u32 步进 GM、每 token DMA 精确 `nRoutedExperts/8` 字节,非 64 倍数时 int64 载体凑不成整字(`tests/kernels/test_sqrtsoftplus_hash_topk.py` 的 int32 载体与 `tests/kernels/test_eplb_gate_topk.py` 的 int8 字节载体即覆盖 96/80 专家) |

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
| --- | --- | --- |
| `softmax_topk_float` | `csrc/kernels/softmax_topk_float.cpp` | scores/weightsMap 为 fp32 |
| `softmax_topk_bfloat16_t` | `csrc/kernels/softmax_topk_bfloat16_t.cpp` | scores/weightsMap 为 bf16(核内转 fp32 计算,输出转回 bf16) |

dtype 分派见 `csrc/op.cpp` 的 `XliteOpSoftmaxTopK`(dtype 分派分支):要求 scores 与 weightsMap 同 dtype、indices 为 INT32、routingMap 为 BIT1。纯向量核。

## 实现原理

### 任务划分

`Run`(`csrc/kernels/softmax_topk.h` 的 `SoftmaxTopK::Run`):token 维循环跨核交错分配 `for (tokenIdx = block_idx; tokenIdx < nTokens; tokenIdx += block_num)`(`SoftmaxTopK::Run` 内 token 循环),每 token 独立,无核间同步。`indicesIn`(恒等索引表)在循环外一次性搬入 UB,所有 token 共享(`SoftmaxTopK::Run` 开头 `DataCopyPad(indicesInUb, ...)`,字节粒度 `DataCopyExtParams.blockLen`,uint32 编译期直落 b32 原语)。

### 单 token 流水

每个 token 依次经过 6 个阶段(`SoftmaxTopK::Run` 内阶段调用序列):

1. **`InitOutBuf`**(`SoftmaxTopK::InitOutBuf`):`Duplicate`(Level-0 `isSetMask=false` 全窗形态,包络 = 原全掩码 repeat 覆盖的 lane 数,读入口 pin 的全窗 mask)清零 `routingMapOut` 与 `weightsOut`,经 MTE3→V 事件确保上一轮 DMA 搬出已完成;
2. **`CopyInScores`**(`SoftmaxTopK::CopyInScores`):该 token 的得分行 GM→UB(`DataCopyPad` 字节粒度搬运;bf16 走 `socresInTmpUb` 中转、按 sizeof(Dtype)==2 落 b16 原语——与迁移前直调 b32 同字节不同原语,设备逐位一致;topk.h 同款备案;fp32 直入 `socresInUb`、落 b32 原语不变);EPLB 时再经 S↔MTE2 EVENT_ID2 槽位环把 `routingTable[t % numRows]` 行(≤1KB)搬入 `tableRowUb`;
3. **`CalcSoftmax`**(`SoftmaxTopK::CalcSoftmax`):bf16 先经共享 `ConvertInput`(升精度 `CAST_NONE`)升 fp32;`ReduceMax` + `Brcb`(标量广播到整 block,2201 上落同一条 vbrcb 原语)求 max;`Sub` 减 max(Level-0 形态保真原 `vsub` 的 `src1BlkStride=0` 块内广播)后 `Exp`;`ReduceSum` + `Brcb` 求和;`Div` 归一(同 Level-0 广播形态)—— 标准的数值稳定 softmax,全程 fp32;
4. **`SelectTopK`**(`SoftmaxTopK::SelectTopK`)—— **排序式 topk**(小专家数整行一次排完):
   - 排序宽度 `nSortScores = max(numRoutedExperts, 4*SORT_BLOCK_SIZE)`(`SORT_BLOCK_SIZE=32`,定义于 `csrc/kernels/kernel_macro.h`,即下限 128)。`vmrgsort4` 是无条件 4 路归并,候选不足 4 块时归并会消费未初始化 lane、静默污染 topK,故宽度补齐;
   - `Sort32(sortTmpUb, calcUb, indicesInUb, nSortScores/32)`(proposal API,2201 上落同一条 vbitsort 原语):`nSortScores/32` 组、每组 32 元素的位排序,输出值+索引成对的元素;
   - 补齐段处理:`InitSortTail`(`SoftmaxTopK::InitSortTail`,每 Run 一次)把 `indicesIn` 的补齐 lane 索引填 0(与真实专家 0 重复,但永远不会被选中,见下)并以 `PIPE_ALL` 栅栏保序;`PadCalcTail`(`SoftmaxTopK::PadCalcTail`,每 token)把 `calc` 的补齐 lane 重钉为 `FLOAT_MIN`——`CalcSoftmax` 按 `DIV_ROUND_UP(numRoutedExperts, 64)` 个 repeat 重写 `calc`,专家数非 64 整数倍(如 96→2 repeat→128 lane)时写宽会覆写补齐段,故须逐 token 重钉;softmax 输出恒正,必须用 `FLOAT_MIN` 而非 0 才能保证排在最后、抢不走 topK 名额。两侧 `PIPE_ALL` 栅栏分别将 S 管线标量写保序于在飞的 V 管线读写;`numRoutedExperts >= 128` 时两函数直接早退,零开销;
   - 归并(`SoftmaxTopK::SelectTopK`):`Sort32` 之后统一调用 `MrgSort`(`csrc/kernels/kernel_macro.h` 的 `MrgSort`)——它按 4 叉平衡树逐层归并 `nSortScores/SORT_BLOCK_SIZE` 个块;多 repeat 层为四队列等长全宽归并,仅在 `fullRepeat==1` 的末层与 remain 尾路径按 `topLen` 剪枝到 topK,因此候选数超过 128 时既不需要手写折叠循环,也不受 `vmrgsort4` 单次 4 队列的限制;函数通过出参返回结果所在缓冲(`sortTmpUb` 或 `sortMrgTmpUb`,取决于归并层数),后续奇/偶抽取从该张量(经 `ReinterpretCast<uint32_t>`)进行;
   - 奇/偶 lane 两次抽取(mode=2 隔 2 取索引、mode=1 取值)分别得到 topK 的**索引载荷** `indicesTopK` 与**值载荷** `weightsTopK`;双架构分叉:dav_c220 走 kernel_macro.h **`KmGatherMask`**(GatherMask deprecated 1:1 形态:impl 直发裸 vreducev2、零掩码副作用,窗口取钉住的全掩码 ambient;src1 由 wrapper 同址绑定),dav_c310 走 **`KmGatherMaskDintlv<true, true>`**——单次调用同时产出两路,但内部是**两次独立的 count-mode squeeze**(偶/奇流各一次 GatherMask pattern 形态软件挤压,非一条 load 出双流):各留 (0,count) 残留并借用 UB 顶 32B tempBuf(`UB_GATHERMASK_GUARD` 警戒带即活余量),helper 尾部恢复全掩码 + norm 模式,两次抽取的稠密输出包络不变;
   - `normTopKProb` 时 `ReduceSum` + `Brcb` + `Div`(Level-0 广播形态)对 topK 权重归一化;
5. **`FillOutMap`**(`SoftmaxTopK::FillOutMap`):S 管线标量循环 topK 次,`bitmapSet`(`csrc/kernels/kernel_macro.h` 的 `bitmapSet`,u64 字内置位)写路由位图,并按索引 scatter 权重到 `weightsOut` 稀疏槽位 —— EPLB 时索引先经 `tableRowUb.GetValue(idx)` 译为物理槽位(逐行查表是双射,散列无冲突);bf16 时再经共享 `ConvertOutput`(bf16 `CAST_RINT`,round-to-nearest-even,对应原 `vconv_f322bf16r`)转换输出;
6. **`CopyOutMap`**(`SoftmaxTopK::CopyOutMap`):位图与稀疏权重行经 `DataCopyPad` GM 搬出。位图行宽 `DIV_ROUND_UP(nOut, 8)` 字节,经 uint8 视图 `routingMapBytesGm` 定址——行距非 4B 倍数时(272 专家 → 34B)u32 元素索引无法逐行定址;权重行经 `weightsMapGm` 元素索引(与上游原生拼写一致;无 EPLB 时 `nOut == nRoutedExperts`)。

### UB 内存布局与同步

`Init`(`SoftmaxTopK::Init`)按 `nRoutedExperts` 上界分配,全部槽位持裸 `__ubuf__` 指针成员、使用点经 `UbView` 重绑(`*Elems` 计数随成员保存):`socresInUb`/`routingMapOutUb`/`weightsOutUb` 以 `pad = ROUND_UP(nRoutedExperts, 64) * 4` 字节定尺,bf16 额外有 `socresInTmpUb`/`weightsOutTmpUb`;`reduceTmpUb` 与 `weightsTopKUb` 各固定一个 `VECTOR_MAX_BYTESIZE`(256B),`indicesTopKUb` 在 fp32 路径赋值后仍有 `off += VECTOR_MAX_BYTESIZE`(bf16 路径经其后的 `pad` 步进隐式计入),其后接 EPLB 的 `tableRowUb` 分配。被排序触碰的 `indicesInUb`/`calcUb` 及 `sortTmpUb`/`sortMrgTmpUb`(各 2 倍)按补齐宽度定尺(`idxPad = max(pad, ROUND_UP(nSortScores,64)*4)`);`numRoutedExperts >= 128` 时 `idxPad == pad`,UB 布局与旧版逐字节一致。EPLB 时输出侧缓冲(`routingMapOutUb`/`weightsOutUb`/`weightsOutTmpUb`)与表行 `tableRowUb` 按物理槽数上界 `padOut = ROUND_UP(numPhysicalExperts, 64) * 4` 定尺(`tableRowUb` 为逻辑宽度 `pad`),无 EPLB 时 `numPhysicalExperts == numRoutedExperts`、`padOut == pad`,布局不变。

同步:MTE2 搬入用 V↔MTE2 的 EVENT_ID0;搬出用 MTE3↔V 的 EVENT_ID0(位图)/EVENT_ID1(权重);S 管线消费 V 产出的 `indicesTopK` 前有 `SetFlag<HardEvent::V_S>` / `WaitFlag` 配对(`SelectTopK` 末尾与 `FillOutMap` 开头),保证标量读到的位图/权重已完成。EPLB 表行槽位环:S 管线在 `FillOutMap` 消费 `tableRowUb` 后经 S→MTE2 EVENT_ID2 释放,`CopyInScores` 搬入下一个 token 的行前 `WaitFlag` 该释放,形成单槽环(`Run` 开头预置、末尾 drain 清算,计数旗标不跨 launch 泄漏)。循环结束统一 `WaitFlag` 清算 + `PipeBarrier<PIPE_ALL>`(`SoftmaxTopK::Run` 末尾 drain 段)。

### AscendC 迁移注记(路线 A)

内核已从 CCE 内联接口迁移到 AscendC 官方 API(路线 A:保结构换 API,UB 布局/事件编排/入口宏不变,数值逐位一致):

- **裸指针成员 + 使用点视图**:每个 UB 槽位持裸 `__ubuf__` 指针成员(12 个,`socresInUb`/`indicesInUb`/`routingMapOutUb`/`weightsOutUb`/`calcUb`/`reduceTmpUb`/`sortTmpUb`/`sortMrgTmpUb`/`weightsTopKUb`/`indicesTopKUb` 及 bf16 的 `socresInTmpUb`/`weightsOutTmpUb`;auto-sync 修复的 baseline 形态),`*Elems` 元素计数随成员保存,`DataCopyPad`/`Cast`/`Duplicate`/`Brcb`/`Sort32`/Level-0 `Sub`/`Div` 的调用点经 `UbView` 重绑常量位置视图;原 `vbrcb` 对 `reduceTmp` 的 `(__ubuf__ uint32_t *)` 重解释改在调用点 `ReinterpretCast<uint32_t>()` 派生(pattern-form GatherMask 的 `weightsTopK` u32 载荷同款);GM 地址簿(`socresGm`/`weightsMapGm`/`indicesGm`/`routingMapBytesGm`)亦为裸 `__gm__` 指针成员,使用点 `GmView` 重绑;
- **保留面(裸指针直连)**:kernel_macro.h 的树归约/归并 helper(`ReduceMax`/`ReduceSum`/`MrgSort`)以**裸指针签名**被调用(`ReduceMax(reduceTmpUb, socresInUb, nRoutedExperts)`、`MrgSort(sortTmpUb, sortMrgTmpUb, nSortScores/32, &topSort, topK)` 直吃 raw 成员,`topSort` 是 `__ubuf__ float*` 出参;LocalTensor 重载并存);`bitmapSet` 仍是 raw 指针签名,调用点直接传 `(__ubuf__ uint64_t *)routingMapOutUb` 裸成员转换;奇/偶 lane 抽取(dav_c220 `KmGatherMask`/dav_c310 `KmGatherMaskDintlv` 分叉)的 src0 `topSort` 裸指针在 c220 分支经 `UbView((__ubuf__ uint32_t *)topSort, sortTmpElems)` 入参、c310 分支直接传裸指针;S 管线标量读(`FillOutMap` 读 `indicesTopK`/`weightsTopK`)为裸成员指针解引用(GetValue 的 `__inout_pipe__(S)` 隐式同步由 `V_S` 配对取代);因此 `Run` 的全局 `set_mask_norm`/`set_vector_mask(-1,-1)` 初始化按判据保留(两条 GatherMask 分叉都以全掩码状态退出,c220 因零副作用、c310 因 helper 尾部恢复);
- **Level-0 广播保真**:`Sub`/`Div` 的原 `vsub`/`vdiv` 携带 `src1BlkStride=0`(每 32B 块读 `reduceTmp` 块 0)块内广播,Level-2 的连续 stride 会读出 `Brcb` 广播窗之外,故这两处用 Level-0 `BinaryRepeatParams{1,1,0,8,8,0}` 逐实参保真;
- **count 包络**:`Duplicate`/`Exp` 现为 Level-0 `isSetMask=false` 全窗形态——入口 `set_mask_norm()`/`set_vector_mask(-1,-1)` 一次 pin 全窗 mask 寄存器,各调用读 pin 值(repeat 计数仍取原全掩码 repeat 覆盖的 lane 包络 repeat×64,不做精确截断,尾部 lane 覆盖与迁移前一致,不逐调用发 count 掩码);dtype 转换经共享 `ConvertInput`/`ConvertOutput`(Level-0 全掩码 repeat 形态,包络同上);
- **`Brcb`(新映射)**:`vbrcb(dst, src, dstBlkStride, dstRepStride, repeat)` → `Brcb(dst, src, repeat, BrcbRepeatParams(dstBlkStride, dstRepStride))`,2201 上经 `BrcbImpl` 落同一条 vbrcb 原语,参数序一致。
- **EPLB 增量**:`tableRowUb`(逻辑宽表行)+ GM 字节视图成员 `routingMapBytesGm`(位图行字节粒度定址)驱动输出侧;输出侧缓冲以 `padOut = ROUND_UP(nOut, 64)*4` 定尺,无 EPLB 时 `nOut == nRoutedExperts`、`padOut == pad`,布局与迁移前一致;

### 片上缓冲分配与占用汇总(AIV UB)

`Init`(`csrc/kernels/softmax_topk.h` 的 `SoftmaxTopK::Init`)自偏移 0 起在 UB 上顺序累进排布:普通行缓冲以 `pad = ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32)*4` 定尺,被排序触碰的 `indicesIn`/`calc` 及 `sortTmp`/`sortMrgTmp` 按补齐宽度 `idxPad = MAX(pad, ROUND_UP(nSortScores,64)*4)` 定尺;计算与排序全程 fp32,bf16 仅多两个 Dtype 中转槽。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV subblock 各持一份独立 UB、布局相同。dtype 记法:`Dtype` 为 scores/weightsMap 元素类型(fp32/bf16),`padDtype = ROUND_UP(nRoutedExperts, VECTOR_MAX_BYTESIZE/sizeof(Dtype))*sizeof(Dtype)`;`numTokens` 不参与定尺(token 维跨核交错)。典型配置:numRoutedExperts=64、topK=8、normTopKProb=True(GLM-4.7-Flash 门控,触发 <128 的补齐路径:`nSortScores=128`,`idxPad=512 > pad=256`);两条 dtype 路径同取该配置,占用差异仅来自 bf16 中转槽;下表为无 EPLB 基准,EPLB 时输出侧缓冲(`routingMapOut`/`weightsOut`/`weightsOutTmp`)改按 `padOut = ROUND_UP(numPhysicalExperts, 64)*4` 定尺并追加 `tableRow`,占用增量约 +1KB,占比变化可忽略。

**AIV UB(预算 `UB_SIZE=192KB`,每 subblock 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | fp32 占用(B) | bf16 占用(B) |
|---|---|---|---|---|---|---|
| `socresInUb` | 64 float | float | 1 | `pad` | 256 | 256 |
| `indicesInUb` | 128 uint32(补齐到 nSortScores) | uint32 | 1 | `idxPad` | 512 | 512 |
| `routingMapOutUb` | 2 uint32 | uint32 | 1 | `pad`(EPLB 时 `padOut`) | 256 | 256 |
| `weightsOutUb` | 64 float | float | 1 | `pad`(EPLB 时 `padOut`) | 256 | 256 |
| `calcUb` | 128 float(补齐到 nSortScores) | float | 1 | `idxPad` | 512 | 512 |
| `reduceTmpUb` | 64 float 槽位 | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `sortTmpUb` | 256 float(128 值+索引交错对) | float | 1 | `2*idxPad` | 1024 | 1024 |
| `sortMrgTmpUb` | 256 float(128 值+索引交错对) | float | 1 | `2*idxPad` | 1024 | 1024 |
| `weightsTopKUb` | 64 float 槽位(topK=8 载荷) | float | 1 | `VECTOR_MAX_BYTESIZE` | 256 | 256 |
| `indicesTopKUb` | 64 uint32 槽位(topK=8 载荷) | uint32 | 1 | `pad`(fp32 路径为末尾槽) | 256 | 256 |
| `socresInTmpUb` | 64 Dtype(仅 bf16) | Dtype | 1 | `padDtype` | — | 256 |
| `weightsOutTmpUb` | 64 Dtype(仅 bf16,末尾槽) | Dtype | 1 | `padDtype`(EPLB 时 `padDtypeOut`) | — | 256 |
| `tableRowUb`(EPLB) | 64 uint32(逻辑宽行) | uint32 | 1 | `pad` | +256 | +256 |
| **合计** | | | | | **4608**(EPLB ~5.4KB) | **5120**(EPLB ~5.9KB) |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | fp32 路径占用 | 占比 | bf16 路径占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 4608 B | 2.3% | 5120 B | 2.6% |

要点:

- **UB 极其宽裕(≤2.6%),唯一算得上"大头"的是排序工作区**:`sortTmp`/`sortMrgTmp` 各 `2*idxPad`、合计 2048 B,占总占用的 40%(bf16 路径 5120 B 口径;fp32 路径 4608 B 下为 44%)——值+索引成对排序的暂存宽度;
- `idxPad > pad` 仅出现在 `numRoutedExperts < 128` 的补齐路径(64 专家时 512 vs 256);`numRoutedExperts >= 128` 时 `idxPad == pad`,布局回落到与历史版本逐字节一致;
- EPLB 增量:输出侧缓冲仅按 `padOut = ROUND_UP(numPhysicalExperts, 64)*4` 增长(256+16=272 → `padOut`=1280B vs `pad`=1024B),加 `tableRow` ≤1KB,占用仍 <3.1%;
- 防线:kernel 侧查表后 `idx >= nOut` 跳过、`Init` 末尾 `assert(off <= UB_SIZE - UB_GATHERMASK_GUARD)` 守卫(GatherMask pattern-form src0 须保持在警戒线之下,`csrc/kernels/kernel_macro.h` 的 `UB_GATHERMASK_GUARD`);host 侧 `ResolveEplbTable` 校验表形状与 %8/容量(Python 适配层另校验载体真实字节数);布局随 `numRoutedExperts` 线性缩放,现实专家数下远低于 192KB,容量风险不存在。
