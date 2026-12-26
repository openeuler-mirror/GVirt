# hc_act

## 功能概述

DeepSeek-V4 Hyper-Connection 的门控激活算子(per-token activation),一次 kernel 完成 Hyper-Connection 三组门控系数的计算与写出,并按 `preSum` 选择「融合 pre sum」或「拆分写 pre」两条路径:

1. 由 `mixes` 计算 `pre`(残差合并门)、`post`(注意力/FFN 之后的重展开系数)、`comb`(流间混合矩阵,经 softmax + Sinkhorn 归一化为近似双随机矩阵);
2. **`preSum=1`(融合,对应 `hc_act` op)**:kernel 内直接消费 `pre` 做 pre sum `y[m, hidden] = Σ_h pre[h] * xResid[m, h, hidden]`,只把 `post`、`comb` 写回 GM(`pre` 不落盘),输出 bf16;
3. **`preSum=0`(拆分,对应 `hc_split_sinkhorn` op)**:把 `pre` 也写回 GM(pre sum 由独立算子 [`hc_pre`](hc_pre.md) 完成),此时 `xResid`/`yOut`/`hidden` 不用(null/0),恒为非 head 模式。

数学定义(与 `tests/kernels/test_hc_act.py`、`tests/kernels/test_hc_split_sinkhorn.py` 参考实现一致):

```text
mixHc  = (2 + hcMult) * hcMult          # hcMult=4 时为 24
pre    = sigmoid(mixes[:, :K]           * scale[0] + base[:K])         + eps   # [K]
post   = 2 * sigmoid(mixes[:, K:2K]     * scale[1] + base[K:2K])               # [K]
comb   = sinkhorn(softmax(mixes[:, 2K:] * scale[2] + base[2K:]) + eps)         # [K*K]
y      = Σ_h pre[h] * xResid[:, h, :]            # 仅 preSum=1            # [hidden]
```

另有 head 模式(`headOnly`,对应 `hc_head`,模型最后的 Hyper-Connection 头,**仅 `preSum=1` 时出现**):`mixes` 只有 `[m, K]`、`hcScale` 只有 1 个标量、`hcBase` 只有 `[K]`,仅计算 `pre` 并做 pre sum,不算 post/comb/Sinkhorn;host 侧由 `hcBase.numel() == hcMult` 自动识别(`csrc/op.cpp` 的 `XliteOpHcAct`,关键字 `hcBase.numel == hcMult`)。上游调用链为 `rmsnorm → matmul → hc_act`(见 `tests/kernels/test_hc_pre.py`、`tests/kernels/test_hc_head.py`)。

## 输入输出参数

Python 侧:

- 融合:`hc_act(rt, mixes, hc_scale, hc_base, post, comb, HC_MULT, eps, sinkhorn_iters, x_resid=..., output=...)`,host 侧封装 `XliteOpHcAct`(`csrc/op.cpp`),以 `preSum=1`、`pre=nullptr` 启动(同函数内 `aclrtlaunch_hc_act_float` 调用,关键字 `1u /*preSum*/`、`nullptr /*pre*/`);
- 拆分:`hc_split_sinkhorn(rt, mixes, hc_scale, hc_base, pre, post, comb, HC_MULT, eps, sinkhorn_iters)`,host 侧封装 `XliteOpHcSplitSinkhorn`(`csrc/op.cpp`),以 `preSum=0`、`headOnly=0`、`xResid/yOut=nullptr`、`hidden=0` 启动(同函数内 `aclrtlaunch_hc_act_float` 调用,关键字 `0u /*preSum*/`、`nullptr /*xResid*/`、`nullptr /*yOut*/`、`0u`)。

kernel 签名(模板 `csrc/kernels/hc_act.h` 的 `hc_act`,入口宏 `HC_ACT_FUNC_DEFINE` 导出 `hc_act_float`):

```cpp
hc_act_float(GM_ADDR mixes, GM_ADDR hcBase, GM_ADDR post, GM_ADDR comb, GM_ADDR hcScale,
             uint32_t m, uint32_t hcMult, float eps, uint32_t sinkhornIters,
             uint32_t headOnly, uint32_t preSum, GM_ADDR pre, GM_ADDR xResid, GM_ADDR yOut,
             uint32_t hidden)
```

记 `K = hcMult`(要求 1 ≤ K ≤ 7,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `assert(hcMult >= 1 && hcMult <= 7)`;host 侧另显式拒绝 `hcMult == 8`,见「预存在缺陷与行为备注」)、`mixHc = (2+K)*K`(head 模式为 K):

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| mixes | 输入 | `[m, mixHc]` | FP32 | 门控混合系数(上游 matmul 输出),按 `[pre(K) \| post(K) \| comb(K*K)]` 分段 |
| hcScale | 输入 | `[3]`(head 模式 `[1]`) | FP32 | 每段缩放标量 `{scalePre, scalePost, scaleComb}` |
| hcBase | 输入 | `[mixHc]`(head 模式 `[K]`) | FP32 | 每段偏置;head 模式由 `numel == hcMult` 自动识别 |
| post | 输出 | `[m, K]` | FP32 | post 门(head 模式可为空 tensor,kernel 不写) |
| comb | 输出 | `[m, K*K]` | FP32 | Sinkhorn 归一化后的混合矩阵,行优先 `comb[h*K+k]`(head 模式不写) |
| preSum | 标量 | - | uint32 | 1 = 融合 pre sum(写 y,pre 不落盘);0 = 拆分(写 pre 到 GM,pre sum 由 hc_pre 完成) |
| pre | 输出 | `[m, K]` | FP32 | pre 门;仅 `preSum=0` 写回 GM,`preSum=1` 传 nullptr |
| xResid | 输入 | `[m, K, hidden]` | BF16 | 未归一化残差(pre-sum 输入);仅 `preSum=1` 使用,host 强制 BF16(`csrc/op.cpp` 的 `XliteOpHcAct`,关键字 `xResid.dtype != BF16`) |
| yOut | 输出 | `[m, hidden]` | BF16 | pre-sum 结果 `Σ_h pre[h]*xResid[:,h,:]`;仅 `preSum=1` 写出 |
| m | 标量 | - | uint32 | token 数(`mixes.shape[0]`) |
| hcMult | 标量 | - | uint32 | Hyper-Connection 流数 K ∈ [1,7] |
| eps | 标量 | - | float | 数值稳定项(pre 加 eps、softmax 加 eps、Sinkhorn 分母加 eps) |
| sinkhornIters | 标量 | - | uint32 | Sinkhorn 迭代轮数(测试与模型均用 20) |
| headOnly | 标量 | - | uint32 | 1 = head 模式(仅 pre + pre sum;仅 `preSum=1`) |
| hidden | 标量 | - | uint32 | 每流特征维 D(`yOut.shape[1]`);`preSum=0` 时传 0 |

测试 shape 约定:`tests/kernels/test_hc_act.py` 中 `mixes` 由 `[b, s, MIX_HC]` 展平为 `[n=b*s, 24]`,`x_resid` 为 `[n, 4, hidden]` bf16;head 模式 `mixes` 为 `[n, 4]`、`hc_scale` 为 `[1]`、`hc_base` 为 `[4]`。比较容差:post/comb 为 `(atol 1e-5, rtol 1e-3)`;y 按 bf16 输出粒度校准为 `(1e-2, 1e-2)`——kernel 与 torch NPU 是两条独立 fp32 链,1-ulp 摆动会翻转最终 bf16 舍入、近零抵偿进一步放大,`ulp/|y| <= 2^-8 < 1e-2` 被该容差覆盖。`tests/kernels/test_hc_split_sinkhorn.py` 覆盖 `preSum=0` 路径(`CASES = [(2,8,20,1e-6), (1,1,20,1e-6), (8,4096,20,1e-6)]`,pre/post/comb 均按 `(1e-5, 1e-3)` 比较)。

## 支持的数据类型

- 模板 `csrc/kernels/hc_act.h`(模板参数 Dtype 只影响 `preSum=1` 时 pre-sum I/O 的 `xResid`/`yOut`)。
- 实例化文件 `csrc/kernels/hc_act_float.cpp`,导出 `hc_act_float`,内部固定以 `Dtype = bfloat16_t` 调用模板(`csrc/kernels/hc_act.h` 的 `HC_ACT_FUNC_DEFINE`,关键字 `hc_act<bfloat16_t>`),即 **门控计算 FP32、pre-sum I/O BF16** 的单一组合;host 侧强制校验 mixes/hcScale/hcBase/post/comb/pre 为 FP32、xResid/output 为 BF16(`csrc/op.cpp` 的 `XliteOpHcAct` 与 `XliteOpHcSplitSinkhorn`,关键字 `EachXDtype(FP32, ...)`)。
- kernel 整体用 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫保护,C220 与 C310(A5)向量核均有实现,其余平台编译为空桩(`csrc/kernels/hc_act.h` 的 `#else` 分支 `HC_ACT_FUNC_DEFINE`)。

## 实现原理

单 AIV 向量核 kernel,`m` 个 token 按 `process = block_idx; process < m; process += uint32_t(block_num)` 网格切分(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `process = block_idx`),每 token 全流程在 UB 内完成,双缓冲(`curr = 0/1`)流水重叠 MTE2 载入与 V 计算。UB 各段为裸 `__ubuf__` 指针(0 基字节偏移布局),每个使用点经 `kernel_macro.h` 的 `UbView(ptr, elems)` 绑定 `LocalTensor` 视图(张量 position 保持编译期,避免存进数组的 `LocalTensor` 把 position 变成运行期加载而触发 `--cce-auto-sync`);GM 形参保持裸 `__gm__` 指针,行寻址经 `GmView(ptr + offset)` 使用点视图。

### UB 布局与向量位掩码

所有段(pre/post/comb)拼在一条 `mixHc` 长度的向量里处理,用 64 位向量掩码区分段(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `maskPre`/`maskPost`/`maskComb`):`maskPre` = 低 K 位,`maskPost` = 接着 K 位,`maskComb` = 其后 K*K 位(head 模式置 0)。这也是限制 K ≤ 7 的原因(`1ULL << (K*K)` 在 K ≥ 8 时溢出,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `(1ULL << (hcMult*hcMult))` 注释与 `assert(hcMult >= 1 && hcMult <= 7)`)。

UB 共享前缀(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `mixesUb0`/`calcUb`/`onesUb`/`offRamp` 的 UB 分配段):mixes 双缓冲、calc 计算区、postOut/combOut 双缓冲、combAlign(comb 的对齐副本,K 行每行 `hcMultAlign = ROUND_UP(K, 8)` 个元素,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `hcMultAlign`/`combAlign`)、baseUb、colBuf/scalarBuf/brcbBuf(Sinkhorn 归一化 scratch;D1 组批后 `brcbBuf` 扩为 G=8 token 的广播窗口,`scalarBuf`/`colBuf` 的既有 256B 分配恰覆盖批化窗口 `G*hcMult ≤ 56`、`G*hcMultAlign = 64` 个 float)、onesUb(常数 1.0,用 `Div` 实现 1/x)、scaleUb、offRamp(`Gather` 的字节偏移斜坡)。

尾部按 `preSum` 分配(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `if (preSum)` 尾部 UB 分支):

- `preSum=1`:`inDtype0/1`(`[K, hidden]` 残差 bf16 双缓冲)、`outDtype0/1`(y bf16 双缓冲)、`xFp32`(单行 hidden 残差 fp32,逐 h 原地复用)、`yCalc`(pre-sum 累加器);
- `preSum=0`:`preOut0/1`(pre 双缓冲)、`yCalc`(pre 的 Gather 暂存,ub2ub 中转到 preOut)。两路径不重叠。

`preSum=1` 尾部的 hidden 级槽按 64-lane 向量包络取整:`outDtype0/1` 对齐 `calcPad * sizeof(Dtype)`、`xFp32`/`yCalc` 对齐 `VECTOR_MAX_BYTESIZE`(fp32 256B),防 `hidden % 64 != 0` 时转换/Axpy 的包络 lane 溢出到相邻槽;`xFp32` 任意时刻只持有当前行 h(整块 `[K, hidden]` fp32 副本不再驻留 UB)。

### 门控计算步骤

每 token(`csrc/kernels/hc_act.h` 的 `hc_act` 的 token 循环体,关键字 `process = block_idx`):

1. MTE2 载入 `mixesUb[curr]`(mixHc 个 fp32);`preSum=1` 时同时载入 `inDtypeArr[curr]`(K×hidden bf16 残差,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `CopyGmToUbufAligned(UbView(inDtypeArr[curr], residElems)[h * hidden]`);
2. `Muls` 按掩码分别乘 `scalePre/scalePost/scaleComb`(Level-0 位掩码形态,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Muls(UbView(calcUb, baseElems), UbView(mixesUb[curr], baseElems), scalePre`);
3. `preSum=1` 时在全窗口 pin 下 `Duplicate(yCalc, 0)` 清零 pre-sum 累加器——残差的 fp32 升精度不再整块前置,`xFp32` 只暂存单行 h,逐 h 的 `ConvertInput` 推迟到 pre sum 的 merge 循环内、紧邻该行的 `Axpy` 执行(见「pre sum / pre 写回」段);
4. **`PipeBarrier<PIPE_V>()`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Muls(calcUb<-mixesUb) must drain` 注释处的 `PipeBarrier<PIPE_V>()`)在 `if(preSum)` 之外**:保证 `Muls(calcUb <- mixesUb[curr])` 排空后,MTE2 才能在下一轮同 `curr` 迭代重写 `mixesUb`。这条屏障对 `preSum=0` 的正确性至关重要(此前它误置于 `if(preSum)` 块内,导致拆分路径在多核、多 token 下 `mixesUb` 被提前覆盖,post/comb 出现非确定性误差);随后 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0+curr)`(紧随该 `PipeBarrier` 之后);
5. 掩码 `maskAll` 下 `Add baseUb` 一次性给三段加偏置(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Add(UbView(calcUb, baseElems), UbView(calcUb, baseElems), UbView(baseUb, baseElems)`);
6. 掩码 `maskPrePost` 下算 sigmoid 链:`×(-1) → Exp → +1 → Div(1/x)`,即 `sigmoid(x) = 1/(1+e^{-x})`;掩码窗口在链头 `set_vector_mask` pin 一次,链上 4 条调用(`Muls`/`Exp`/`Adds`/`Div`)均以 `isSetMask=false` 读 pin 值(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Muls<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), -1.0f` sigmoid 链);
7. `maskPre` 下 `+eps` 得 pre;`maskPost` 下 `×2` 得 post——各子窗口分别 pin 一次后以 `isSetMask=false` 调用(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Adds<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), eps` 与 `Muls<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), 2.0f`);
8. comb 段(`calcUb` 中偏移 `2K` 起,按行排布)用 `Gather` + offRamp 斜坡逐行搬运到 `combAlign` 对齐布局(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Gather(UbView(combAlign, combAlignElems)[r * hcMultAlign]`);post 段同理 gather 出 `postOut[curr]`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Gather(UbView(postOut[curr], prePostElems)`)。

### pre sum / pre 写回(按 preSum 分支)

`preSum=1`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Axpy<float, float, false>(UbView(yCalc, yCalcElems)` 分支):标量核从 `calcUb` 裸解引用逐个读出 `preH`(`calcUb[h]`,直接 `__ubuf__` 解引用,绕开 `GetValue` 的 `__inout_pipe__(S)` 隐式按读管道处理;读序由前置的 `SetFlag/WaitFlag<HardEvent::V_S>(EVENT_ID4)` 让 V→S 可见);merge 循环逐 h 先把行 h 的 bf16 残差切片升精度为 fp32 写入单行 `xFp32`(`ConvertInput` 直调用,升精度固定 CAST_NONE,按 `VECTOR_MAX_REPEAT`(255)次 repeat 分块,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `ConvertInput(UbView(xFp32, mergeF32Elems)[chunk * calcPad]`、`VECTOR_MAX_REPEAT`),再在 pin 好的全窗口下对单行 `xFp32` 做 `Axpy(yCalc, xFp32, preH, ...)`(Level-0 `isSetMask=false`)——`xFp32` 任意时刻只持有当前行 h,行间原地复用,转换与折叠保持原 h 序(与整块转换后折叠逐位一致);K 次累加得 `y = Σ_h pre[h]*x[:, h, :]`;结果经 `ConvertOutput` 转 bf16 后 MTE3 写 `yRow`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, yCalcElems)` 与 `CopyUbufToGmAligned(GmView(yOut + yRow)`)。

`preSum=0`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Gather(UbView(yCalc, yCalcElems), UbView(calcUb, baseElems)` pre gather 分支):用 `Gather` 把 `calcUb` 中的 pre 段 gather 到 `yCalc`,经 `DataCopy` 中转到 `preOut[curr]`,MTE3 写回 GM 的 `pre[process*K]`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `DataCopy(UbView(preOut[curr], prePostElems), UbView(yCalc, yCalcElems)` 与 `CopyUbufToGmAligned(GmView(pre + (uint64_t)process * hcMult`);pre sum 不在本算子内,由 [`hc_pre`](hc_pre.md) 消费这条 `pre`。`postOut[curr]` 同步写回 GM(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `CopyUbufToGmAligned(GmView(post + (uint64_t)process * hcMult)`)。因此融合路径下 `pre` 完全不经过 GM,省一次读写往返;拆分路径下 `pre` 显式落盘以解耦门控与 pre sum。

### Sinkhorn 归一化(comb)

head 模式跳过整段。普通模式两条路径:`fullGroups > 0` 的组(每 AIV 的连续 token 按 `HC_BATCH_GROUP = 8` 分组,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `HC_BATCH_GROUP`/`fullGroups`)相位 1 逐 token 跑门控链、comb 段 Gather 进 `[G, K, hcMultAlign]` 的 `combBatch`(事件 `EVENT_ID2` 门控组间 GM 写回与下一组 Gathers 的 WAR),相位 2 在 `combBatch` 上以组实参(`tokens=HC_BATCH_GROUP`)调用与逐行路径相同的三个辅助函数 `hc_softmax_rows` → `hc_col_normalize` → `(hc_row_normalize, hc_col_normalize) × (sinkhornIters-1)`(每 repeat 计数按组放大,整组原地迭代)后把组内各行写回 GM(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `HC_BATCH_GROUP`);head 模式与组尾不足一组的 token 在 `combAlign` 上依次调用三个 per-token UB 辅助函数(形参为裸 `__ubuf__ float*`,各使用点经 `UbView` 绑定视图,position 保持编译期):

- `hc_softmax_rows`(`csrc/kernels/hc_act.h` 的 `hc_softmax_rows`):逐行 softmax——`WholeReduceMax` 取行最大(带 `ReduceOrder::ORDER_ONLY_VALUE`)、`Brcb` 广播、减 max(`Sub`)、`Exp`、`WholeReduceSum` 行求和、广播、`Div`、最后 `+eps`(`Adds`);两次 whole-reduce 保留自发射的 hcMult-lane 掩码窗口(与全窗链互斥),count 形态的 `Sub`/`Exp`/`Div`/`Adds` 在每次 reduce/Brcb 之后 `set_vector_mask(-1,-1)` pin 全窗,再以 Level-0 `isSetMask=false` 调用;
- `hc_col_normalize`(`csrc/kernels/hc_act.h` 的 `hc_col_normalize`):列归一——helper 入口把 hcMult-lane 位掩码窗口 `set_vector_mask` pin 一次,其后跨行同列 `Add` 累加出 `colSum`、`Adds +eps` 作分母、`Div`(单 token 路径 src1RepStride=0 使分母块跨 repeat 固定为同一 `colSum` 窗口;组批路径 `BinaryRepeatParams(1,1,0,hcMult,hcMult,1)` 的 src1RepStride=1 使分母逐 repeat 前进到各 token 的 `colSum` 段)逐列除,全部 `isSetMask=false` 读该 pin 值;先执行一次;
- `hc_row_normalize`(`csrc/kernels/hc_act.h` 的 `hc_row_normalize`):行归一——`WholeReduceSum` 行求和(自发射 hcMult-lane 窗口)、`Adds +eps`/`Div` 在其后 pin 的全窗下 Level-0 执行、`Brcb` 广播。

迭代结构为:softmax → 1 次列归一 → `(行归一, 列归一) × (sinkhornIters-1)`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `hc_col_normalize(combAlign, colBuf` 与 `for (uint32_t it = 0; it + 1 < sinkhornIters`),与参考实现 `tests/kernels/test_hc_split_sinkhorn.py` 的 `hc_split_sinkhorn_ref` 逐步一致,使 comb 收敛到近似双随机矩阵。结果从 `combAlign` 经 `combOut[curr]` 双缓冲逐行写回 GM 的 `comb[process*K*K]`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `DataCopy(UbView(combOut[curr], baseElems), UbView(combAlign, combAlignElems)` 与 `CopyUbufToGmAligned(GmView(comb + (uint64_t)process * combElems`)。

### 流水线同步

MTE2(载入)/ V(计算)/ MTE3(写出)之间用事件对流水:`EVENT_ID0+curr` 管理 mixes(+残差)载入与 V 计算的交接(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 与 `SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr)`),`EVENT_ID6+curr` 管理 y/pre 的转换与写出(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `EVENT_ID6 + curr`),`EVENT_ID2/3+curr` 管理 comb 写出(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `DataCopy(UbView(combOut[curr], baseElems), UbView(combAlign, combAlignElems)` 与 `SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr)`)。启动时按需预置 `SetFlag`(comb 仅非 head 模式,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)` 启动预置段);`preSum=1` 的 pre sum 用 `EVENT_ID4` 做 V→S 事件往返,让标量核安全裸读 `calcUb` 的 pre 段标量(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `SetFlag<HardEvent::V_S>(EVENT_ID4)`/`WaitFlag<HardEvent::V_S>(EVENT_ID4)`);入口的 hcScale 标量读另有 MTE2→S 的 `SetFlag/WaitFlag<HardEvent::MTE2_S>(EVENT_ID0)` 往返。head 模式不使用 EVENT_ID2/3,收尾 wait 也相应裁剪(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `if (!headOnly)` 收尾 WaitFlag 段),避免等待永远不会被置位的事件。每轮 token 处理完 `curr = 1 - curr` 翻转缓冲。

### 片上缓冲分配与占用汇总(AIV UB)

`hc_act` 为单 AIV 向量核 kernel,片上缓冲全部在 UB 上:`csrc/kernels/hc_act.h` 的 `hc_act`(关键字 `mixesUb0` 起的 UB 分配段)自偏移 0 顺序累进排布——门控共享前缀(15 个槽,D1 组批后 `brcbBuf` 扩为 1024 B 批化窗口)之后按 `preSum` 分配两互不重叠的尾部,最末为组批 `combBatch`(仅非 head 模式),末尾 `assert(off <= UB_SIZE)` 防溢出。硬件容量基准(910B/dav C220,NpuArch 2201):UB 取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,C220 侧 196608B = 4KB×48 bank),每个 AIV block 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `Dtype`,仅影响 `preSum=1` 时 `xResid`/`yOut`):唯一实例化 `hc_act_float`(`csrc/kernels/hc_act_float.cpp`)内部固定 `Dtype = bfloat16_t`(2B),门控 mixes/hcScale/hcBase/post/comb/pre 恒为 FP32,故单占用列;两列对应 `preSum` 两条路径,同取一组配置使占用差异仅来自路径本身。典型模型配置取 DeepSeek-V4:hcMult K=4、hidden=4096(dim)、sinkhornIters=20(迭代次数不影响 UB;D1 组路径的 Sinkhorn 全在 `combBatch` 上批化迭代,head/组尾仍在 `combAlign` 原地迭代)、残差/输出 BF16、门控 FP32;模型侧经 `csrc/model.cpp` 的 `XModel::ForwardHcPre` 由融合算子 `XliteOpHcPreFused` 间接消费(其 act 段与 `hc_act` 的 D1 组循环同构,共用 `hc_act.h` 的组参数化 Sinkhorn 助手(`tokens` 尾参)与逐行 Sinkhorn 助手,head/组尾保留逐行循环体),`XliteOpHcAct` 直连入口由 `_C` pybind 的单测与性能对拍调用。K=4 时门控段各槽取整后均为 256B:mixes/calc/combOut/base 按 `ROUND_UP(mixHc*4, 256)`(mixHc=24),pre/post 段各缓冲按 `ROUND_UP(K*4, 256)`,`combAlign` 按 `ROUND_UP(K*hcMultAlign*4, 256)`(`hcMultAlign = ROUND_UP(K, 8) = 8`)。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 融合 preSum=1 占用(B) | 拆分 preSum=0 占用(B) |
|---|---|---|---|---|---|---|
| `mixesUb0/1` | mixHc=24 个 float | float | 2(事件 EVENT_ID0/1,MTE2 载入与 V 计算交接) | `ROUND_UP(mixHc*4,256)` = 256 B | 512 | 512 |
| `calcUb` | 24 个 float 门控计算区 | float | 1 | 256 B | 256 | 256 |
| `postOut0/1` | K 个 float(post gather 暂存) | float | 2(事件 EVENT_ID6/7,写出族) | `ROUND_UP(K*4,256)` = 256 B | 512 | 512 |
| `combOut0/1` | mixHc 个 float(comb 写出缓冲) | float | 2(事件 EVENT_ID2/3,comb 写出族) | 256 B | 512 | 512 |
| `combAlign` | `(K, hcMultAlign)` = (4, 8) 对齐 comb(Sinkhorn 原地迭代区) | float | 1 | `ROUND_UP(K*hcMultAlign*4,256)` = 256 B | 256 | 256 |
| `baseUb` | 24 个 float 偏置 | float | 1 | 256 B | 256 | 256 |
| `colBuf` | K 个 float 列和 scratch(列归一分母) | float | 1 | 256 B | 256 | 256 |
| `scalarBuf` | K 个 float 行统计 scratch(ReduceSum/ReduceMax 行归约) | float | 1 | 256 B | 256 | 256 |
| `brcbBuf` | (G, K, hcMultAlign) = (8, 4, 8) 的行广播展开(Brcb 广播;D1 组化窗口,per-token 窗口为其前缀) | float | 1 | 1024 B(非 head;head 仍 256 B) | 1024 | 1024 |
| `onesUb` | 1.0 常数(Div 实现 1/x) | float | 1 | 256 B | 256 | 256 |
| `scaleUb` | 3 个 float 缩放 | float | 1 | 256 B | 256 | 256 |
| `offRamp` | K 个 uint32(Gather 字节偏移斜坡) | uint32 | 1 | 256 B | 256 | 256 |
| `inDtype0/1` | `(K, hidden)` = (4, 4096) 残差 | Dtype(bf16) | 2(事件 EVENT_ID0/1) | `ROUND_UP(K*hidden*2,32)` = 32768 B | 65536 | — |
| `outDtype0/1` | `(hidden,)` = (4096,) y 行 | Dtype(bf16) | 2(事件 EVENT_ID6/7) | `ROUND_UP(hidden*2,128)` = 8192 B | 16384 | — |
| `xFp32` | `(hidden,)` 单行残差 fp32(逐 h 原地复用) | float | 1 | `ROUND_UP(hidden*4,256)` = 16384 B | 16384 | — |
| `yCalc` | 融合:`(hidden,)` 累加器;拆分:pre 的 Gather 暂存 | float | 1 | 融合 `ROUND_UP(hidden*4,256)` = 16384 B;拆分 256 B | 16384 | 256 |
| `preOut0/1` | K 个 float(pre 写出缓冲) | float | 2(事件 EVENT_ID6/7,写出族) | `ROUND_UP(K*4,256)` = 256 B | — | 512 |
| `combBatch` | (G, K, hcMultAlign) = (8, 4, 8) 组批 Sinkhorn 暂存(D1 组循环:Gathers 逐 token 落入、助手以 `tokens=HC_BATCH_GROUP` 实参整组原地迭代) | float | 1(事件 EVENT_ID2 管组间 GM 写回) | `ROUND_UP(G*K*hcMultAlign*4,256)` = 1024 B(非 head) | 1024 | 1024 |
| **合计** | | | | | **120320** | **6400** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 融合 preSum=1 占用 | 占比 | 拆分 preSum=0 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV block) | 192 KB | 120320 B | 61.2% | 6400 B | 3.3% |

要点:

- 融合路径(`hc_act` op)UB 占 61.2%(余量 76288 B),大头是 `inDtype0/1` 的 `[K, hidden]` 残差 bf16 双缓冲(合计 65536 B)与 `outDtype0/1`/`xFp32`/`yCalc` 三个 hidden 级槽(合计 49152 B)——残差以 bf16 整块双缓冲驻留,fp32 只驻留单行 hidden(`xFp32` 逐 h 转换原地复用;整块 `[K, hidden]` fp32 副本会把大 hidden 配置顶穿自管 UB 预算,如 K=4、hidden=5120 即 hcDim 20480),K=4、BF16 下总占用 ≈ `28*hidden + 5632`(B;固定项含 D1 组批的 `combBatch` 1024 B 与 `brcbBuf` 扩容 +768 B),`assert(off <= UB_SIZE)` 把 hidden 卡在约 6820 以内(hidden=4096 有余量);
- 拆分路径(`hc_split_sinkhorn` op)仅占 3.3%(6400 B)——pre sum 的整块残差槽不在此路径分配,门控段 14 个 256B 小槽 + `brcbBuf`/`combBatch` 各 1024 B(D1 组批)合计 5632 B,几乎不构成约束;
- head 模式(`hc_head`)走 `preSum=1` 布局,占用 118528 B(与 D1 组批前完全相同:D1 组批的 `brcbBuf` 扩容与 `combBatch` 仅非 head 分配,而 `combOut0/1` 与 `combAlign` 为无条件分配):门控段槽位照常分配、仅使用被 `headOnly` 裁剪(comb 段不算),收尾 wait 裁剪不影响占用;
- 容量来源是 kernel 内的 `assert(off <= UB_SIZE)`(`csrc/kernels/hc_act.h` 的 `hc_act`);`hcMult` 另受 `assert(hcMult >= 1 && hcMult <= 7)` 约束(K≥8 时 `1ULL << (hcMult*hcMult)` 位掩码溢出),host 侧对 hidden 无校验,靠模型配置(hidden=4096)保证。

## dav_c310(A5)Reg-base VF 计算路径(issue #47 T4)

3510(950PR/950DT)的 Vector Core 是 Regbase 架构:寄存器间运算不受"UB 每 cycle 只读 2 个 VL"的带宽约束,基础算术/逻辑指令可双发。hc_act 的两段宽向量链在 dav_c310 上改写为 `__simd_vf__` Vector Function(`asc_vf_call` 同步直调,指令按程序序进 V 管线),中间结果全部驻留寄存器:

- **门控 sigmoid 链**:`HcSigmoidVF<HC_HEAD>`(`csrc/kernels/hc_act.h`,关键字 `HcSigmoidVF`)——`LoadAlign` 一次性载入 mixes 段与 base 段,三段 scale `Muls`、`+base` 的 `Add`、`-1/Exp/+1/Div` 的 sigmoid 体、pre 的 `+eps` 与 post 的 `×2` 尾巴全部在寄存器内完成,`StoreAlign` 单次写回 calcUb。替代 membase 链的 3 条 scale Muls、1 条 Add、4 条 sigmoid 链调用、1 条 `+eps`、1 条 `×2`——共约 10 次 UB 元素往返与逐 op `PipeBarrier`。head 模式(仅 pre 段)与普通模式(pre+post+comb 段)分别对应 `HC_HEAD=true/false` 两个编译期模板臂,主侧调用点按运行期 `headOnly` 选实例。
- **Sinkhorn 归一 Div**:`HcNormalizeDivVF`(`csrc/kernels/hc_act.h`,关键字 `HcNormalizeDivVF`)——`hc_row_normalize` 与 `hc_softmax_rows` 中的宽向量 `Div`(行归一分母广播除、softmax 行和除)各融合为一次调用:`LoadAlign` 载入 comb 行与广播分母,`Div` 寄存器内计算,`StoreAlign` 写回。每次替代 1 读 + 1 读 + 1 写共 3 次 UB 往返与 1 条 `PipeBarrier`。

要点(VF 编码规范与语义,详细规范见 `doc/developer_guide/reg_vector_compute.md`):

- **数值 parity**:链上每条 Reg API 与 membase 调用降低到同一条硬件指令(`Muls/Add/Exp/Adds/Div` 分别对应 VMULS/VADD/VEXP/VADDS/VDIV),且源端同为默认 `INTRINSIC` algo 配置(dav_3510 上 membase `Exp`/`Div` Level-0 模板与 Reg 直调最终映射到同一分支),故 dav_c310 vdiv 的已知输入相关误差(issue #57)两条路径同侧共享,逐位一致。sigmoid Div 保留 `Div(ones, calc)` 的操作数形态(寄存器内 `Duplicate` 出 1.0 常数作被除数),不引入新的数值路径。
- **段位掩码的寄存器重建**:membase 形态的 64 位段位掩码(maskPre/maskPost/maskComb/maskPrePost/maskAll)在 VF 内用 `UpdateMask`(按段边界计数)与 `Xor`(段窗口差集)重建,逐位等价;段间"各写各的 lane"的 membase 语义改用 `Select`(vsel 按 mask 逐位选择,无算术动作)合并,被合并 lane 逐位不变。head 模式单窗(maskPre=maskPrePost=maskAll)单臂直通。
- **count 取段精确元素数**:非 head 为 `mixHc`(24,K=4),head 为 `hcMult`(4);入口 `assert(hcMult ∈ [1,7])` 保证 `mixHc ≤ 63 < 64` lane,整段落在一个 fp32 VF 寄存器内,repeat 循环为单次(membase repeat 同样为 1)。**循环形态是编译约束的一部分**:`CreateAddrReg` 降低到 VAG 寻址原语,编译器只接受它在循环体内——`HcSigmoidVF` 即使 trip count 恒 1 也保持 HardwareLoop 形态的 repeat 循环(run_sim 的 preprocess 配置实测无循环即报 `VAG intrinsic can only be used in loop!`)。尾 lane 被 `StoreAlign` 的掩码关闭,calcUb 尾部保持 membase 路径的 stale 内容,下游(Gather/Axpy/ConvertOutput/GM 写回)均只消费有效 lane。
- **Sinkhorn Div 的 count 取包络**:`HcNormalizeDivVF` 的 count 取调用方的 `combElems`(combRep×64 lane 包络,与 membase 全掩码 repeat 包络相同),**刻意不取精确元素数**——该段前后相邻的 WholeReduce/Brcb 仍是 membase 段,stale tail lane 的读写行为在两条路径间逐位一致,避免改变包络语义。
- **同步编排**:门控 VF 调用夹在既有 `WaitFlag<MTE2_V>`(mixes 载入完成)与下游消费之间;VF 后的 `PipeBarrier<PIPE_V>` 排空 StoreAlign 写回再进 Gather/preSum 标量读。mixesUb 的 WAR 释放(`SetFlag<V_MTE2>`)从 membase 的"scale Muls 排空后"移到整条 VF 之后——membase 能在链头就释放暂存,融合 VF 只能在整链完成后释放,copy-in 重叠窗口缩小链时长,换来约 10 次 UB 元素往返的消除。softmax 行内的 Div 被 VF 替代后,后随 Level-0 `isSetMask=false` 的 `Adds(+eps)` 前补一次 `set_vector_mask(-1,-1)` 重 pin(VF 自带 MaskReg 谓词,不读寄存器 pin 值)。
- **范围界定**:y 的 Σ_h 累加循环(Axpy 归约形态)、`hc_col_normalize` 的跨行同列 Add 累加(步进访存形态)、Gather/Brcb/WholeReduce/Convert 标量槽小窗均为归约/访存形态,不在本次 VF 改写范围,保持 membase 原样。
- **C220 零变化**:全部 VF 代码 `#if __NPU_ARCH__ == 3510` 守卫;membase 专用的 5 组位掩码标量/数组声明(maskPre/maskPost/maskPrePost/maskComb/maskAll 及对应 `mask*Arr[2]`)折入 `#if !(__NPU_ARCH__ == 3510)`(3510 上 VF 自建掩码,不再消费),2201 编译路径逐字保留原文,同路径 manifest 对拍 .text 全等(318 符号 md5 逐行一致)。

性能对拍:`tests/perf/hc_act.py`(msprof application 模式,覆盖 gate/merge/head 三入口 × 单 token/8-AIV 单遍/网格步进 ping-pong × hidden 256/4096 的 regime);基线(membase 树)与 VF 树同参数各跑一轮,导出 timeline 对比 `hc_act_float` kernel 时长与 veccore busy。

## AscendC 迁移说明

hc_act 内核已从 CCE 内联 API 迁移到 AscendC 官方 API,采用**路线 A(保结构换 API)**,与 `add`/`muls`/hc_pre/hc_post/hc_mean_collapse 同族样板。

### 迁移方式(`csrc/kernels/hc_act.h`)

保留原函数骨架(三个 Sinkhorn 辅助函数 + 模板主函数)、UB 全段布局(0 基字节偏移逐字节一致,preSum 尾部两互斥分支)、手工 set/wait flag 流水编排(含 `EVENT_ID0..3/6/7 + curr` 动态 ID、V→S `EVENT_ID4`、MTE2→S `EVENT_ID0` 往返)、`HC_ACT_FUNC_DEFINE` 入口宏(导出 stub 签名不变;守卫初始为 `__DAV_C220_VEC__`,后续统一扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构),仅做调用替换。下表「迁移后」列已按**裸指针/视图迁移后的现状**回写:迁移后的 `LocalTensor`/`GlobalTensor` 对象在后续重构中再度换回裸 `__ubuf__`/`__gm__` 指针(存进数组的张量对象会把 position 变成运行期加载、触发 `--cce-auto-sync` 回归),每个使用点经 `kernel_macro.h` 的 `UbView`/`GmView` 绑定视图:

| 迁移前(CCE) | 迁移后(AscendC,现况) |
|---|---|
| `(__ubuf__ float *)off` 裸指针 + ping-pong 指针数组 | 仍为裸 `__ubuf__` 指针(`reinterpret_cast<__ubuf__ T *>(off)`),每个使用点 `UbView(ptr, elems)` 绑定 `LocalTensor` 视图(position 编译期);两元素裸指针数组聚合;preSum 分支槽位在分支内绑址(nullptr 初始化,未走分支不解引用) |
| `__gm__ T *` 指针算术(`mixPtr`/`xBase`/`yRow`/`pre + process*hcMult`) | GM 形参保持裸 `__gm__` 指针,行寻址 `GmView(ptr + offset)` 使用点视图(nullptr 形参不解引用) |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(raw 指针形态) | 同名张量化共享 helper 直调用(入参 `LocalTensor`/`GlobalTensor`;helper 内部按 32B 对齐性分派块计数 `DataCopy` 与字节粒度 `DataCopyPad`) |
| `set_vector_mask(0x0, maskX)` + `vmuls`/`vadd`/`vexp`/`vadds`/`vdiv` | Level-0 位掩码形态:`Muls`/`Add`/`Exp`/`Adds`/`Div`(dst, src, …, `uint64_t mask[2]{lo, hi}`, repeat, RepeatParams)——`mask[0]=lo`、`mask[1]=hi`,repeat/步长位置实参逐参透传到底层同一条原语(maskPre/maskPost/maskComb/maskPrePost/maskAll 五个位掩码预先备好);后续掩码发射收敛为「链头 pin 一次 + 链上各调用 `isSetMask=false` 读 pin」:sigmoid 链 pin `maskPrePostArr`、pre/post 各 pin 子窗一次,Sinkhorn helper 在入口/reduce 后 pin;单发的 scale 3 条 `Muls` 与加 base 的 `Add`(各邻接不同窗口)保留逐调用自发射 |
| `SetMask(hcMult)` + `vcadd`/`vcmax`(repeat=hcMult, dstRep=1, srcBlk=1, srcRep=1) | `WholeReduceSum`/`WholeReduceMax`(Level-0 mask[] 形态,repeatTime=hcMult, dstRepStride=1, srcBlkStride=1, srcRepStride=1;MAX 带 `ReduceOrder::ORDER_ONLY_VALUE`)——同一条 `vcadd`/`vcmax`;3 处调用保留自发射的 hcMult-lane 窗口(与全窗链互斥) |
| `vbrcb(brcbBuf, scalarBuf, 1, 8, 1)` | `Brcb(brcbBuf, scalarBuf, 1, BrcbRepeatParams(1, 8))`(impl 内 `ResetMask` 全掩码,与原调用点前的 `set_vector_mask(-1,-1)` 等价) |
| `SetMask(hcMult)` + `vgather(dst, offRamp, rowBase, 8, 1)` | `Gather(dst, src 基址 LocalTensor, offRamp, srcBaseOffset 字节, hcMult)`(Level-2 count<64 经尾段路径落 Level-0 位掩码 + 同一条 `vgather`,dstRepStride=8/repeat=1/掩码逐位相同;原绝对地址 `rowBase` 改为 src 基址 + 字节偏移,impl 内相加同值) |
| `vgather(yCalc, …, preAddr)`/`vgather(postOut[curr], …)` 同上 | 同上(pre:srcBaseOffset=0;post:`hcMult*sizeof(float)`) |
| `convert_input`(升精度 vconv,chunk 分块) | `ConvertInput(UbView(xFp32, mergeF32Elems)[chunk*calcPad], UbView(inDtypeArr[curr], residElems)[h*hidden + chunk*calcPad], rep)` 直调用(升精度固定 CAST_NONE;repeat 计数为 8 位故保留 chunk 分块;单行 `xFp32` 逐 h 转换,hc_mean_collapse 同款) |
| `convert_output` | `ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, yCalcElems), vecRep)` 直调用(舍入模式由 helper 按 dtype 分派:fp16 `CAST_NONE`/bf16 `CAST_RINT`——数值同义均为就近舍入,分派仅因 dav_c220 无 f32→bf16 的 `CAST_NONE` 指令实现) |
| `vaxpy(yCalc, xFp32 + h*hidden, preH, vecRep, ...)`(全掩码) | `Axpy<float, float, false>(UbView(yCalc, yCalcElems), UbView(xFp32, mergeF32Elems), preH, fullMask, vecRep, UnaryRepeatParams(1, 1, 8, 8))`(Level-0 全窗口,lane 包络同 `vecRep*calcPad`;单行 `xFp32` 无 `h*hidden` 偏移,左列偏移是整块布局时代的码型) |
| `vector_dup(onesUb, 1.0f, repeat, ...)`/`vector_dup(yCalc, 0.0f, vecRep, ...)` | `Duplicate<float, false>(…, fullMask, repeat/vecRep, …)`(Level-0 全窗口,lane 包络同 `repeat/vecRep * calcPad`) |
| `copy_ubuf_to_ubuf(preOut[curr], yCalc, 0, 1, preBlocks, 0, 0)` | `DataCopy(UbView(preOut[curr], prePostElems), UbView(yCalc, yCalcElems), DataCopyParams(1, preBlocks, 0, 0))` |
| `copy_ubuf_to_ubuf(combOut[curr], combAlign, 0, hcMult, 1, 0, 0)` | `DataCopy(UbView(combOut[curr], baseElems), UbView(combAlign, combAlignElems), DataCopyParams(hcMult, 1, 0, 0))` |
| `scaleUb[0..2]`/`calcUb[h]` 标量读、`offRamp[p] = …` 标量写 | 裸 `__ubuf__` 指针直接解引用:`scaleUb[0]`/`calcUb[h]` 读、`offRamp[p] = …` 写(绕开 `GetValue`/`SetValue` 的 `__inout_pipe__(S)` 隐式按读管道处理;读序由前置的 `MTE2_S`/`V_S` 事件对保证) |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::V_MTE2/MTE2_V/V_S/MTE2_S/V_MTE3/MTE3_V>`、`PipeBarrier<PIPE_V>()`(逐条平移,事件 ID 与编排不变) |
| `set_atomic_none()` | `SetAtomicNone()` |
| `block_idx`/`block_num` | `block_idx`/`block_num`(CANN 现名;期间曾用 `GetBlockIdx()`/`GetBlockNum()`,后随裸指针迁移统一回退,int64 语义不变) |

**掩码发射策略**:kernel 入口 `set_mask_norm(); set_vector_mask(-1,-1);` 把掩码模式钉在 norm、全 1 窗口 pin 进寄存器(本内核含 Level-0 位掩码调用、`Gather`、`WholeReduceSum/WholeReduceMax`,它们只写掩码寄存器值、不设置掩码模式,入口钉 mode 防止同核上一个 kernel 残留 count 模式改变位掩码语义)。Level-0 调用已从「逐调用携带 mask[] 自发射」收敛为「pin 一次 + `isSetMask=false` 读 pin」:sigmoid 链(4 条)pin `maskPrePostArr` 一次、pre/post 的 `Adds`/`Muls` 各 pin 子窗一次、Sinkhorn helper 在入口(col)或每次 whole-reduce/Brcb 之后(row/softmax)pin;`Duplicate(ones/yCalc)` 与 `Axpy` 均在全窗 pin 下执行(ones 读入口 pin、yCalc 清零读其调用点前显式重 pin 的全窗、Axpy 读 merge 循环前的显式重 pin);`ConvertInput`/`ConvertOutput` 调用点先 `set_vector_mask(-1,-1)` 恢复全窗(helper 内 Cast 以 `isSetMask=false` 读寄存器,而前驱链留下部分窗口)。保留原形式的两类:3 处 `Gather` 仍为 Level-2 count 形式(Gather 无 `isSetMask=false` 重载);单发的 scale 3 条 `Muls`、加 base 的 `Add`、Sinkhorn 内 3 处 `WholeReduceSum/Max` 保留逐调用自发射(各自邻接不同/互斥的窗口,pin-per-call 与自发射等价)。

### 包络计数

原 repeat 型全掩码指令(`vaxpy`/`vector_dup`,repeat=vecRep、每 repeat 64 个 fp32 lane)覆盖到 repeat 取整包络;`vconv` 走 `ConvertInput`/`ConvertOutput` 的 repeat 形态(同一包络),`vaxpy`/`vector_dup` 现为 Level-0 全窗口 repeat 形态,覆盖同一 `vecRep * calcPad` 包络 lane,尾部 lane 的 UB 残留行为与迁移前一致。GM 写回只写精确字节(DataCopy 块计数或 DataCopyPad 字节粒度),尾部 lane 不外泄。Sinkhorn 段的全掩码 `vsub`/`vexp`/`vdiv`/`vadds`(repeat=combRep=1)同样取 `combRep * calcPad` 包络。

### 验证结果(NPU 实测,910B3,2026-11-26)

- `tests/kernels/test_hc_act.py`(直接 launch,preSum=1 × headOnly{0,1},gate/merge/head/head-merge 共 11 场景 23 项检查):**全部通过**,与迁移前基线逐场景一致;
- `tests/kernels/test_hc_pre.py`(`ForwardHcPre` 宿主链路,rmsnorm→matmul→hc_act 融合,4 场景 × 5 项):**20/20 全部通过**,与迁移前基线一致;
- `tests/kernels/test_hc_split_sinkhorn.py`(直接 launch,preSum=0 拆分路径,gate-only 3 场景):**全部通过**,与迁移前基线一致(迁移前后均各重跑一次确认)。

### 预存在缺陷与行为备注

- 无迁移引入的缺陷。`h*hidden` 定址 UB 槽的字节粒度搬运在 hidden 非 16 倍数时残差行 UB 目的地址仅 2B 对齐、非 32B 整倍数行载入走 `DataCopyPad` 字节粒度路径——与迁移前 `CopyGmToUbufAligned`/`align_b16` 行为一致(同 hc_pre;hidden 非 16 倍数时的 507035 预存在缺陷原样保留,当前测试 shape hidden∈{256,4096} 均为 16 倍数,不触发);
- `Gather` Level-2 的内部位掩码由 `AscendCUtils::SetMask<T>(count)` 生成,该工具在 `count == DEFAULT_BLOCK_SIZE/sizeof(T)`(fp32 为 8)或 `count ≥ 128` 时返回全 1 掩码,与 kernel_macro.h `SetMask` 的纯位掩码不同——本内核 `assert(hcMult ∈ [1,7])` 恒走位掩码路径,无行为差异;`hcMult == 8` 恰好命中该全 1 特例(gather 会收集 64 lane 而非 8),host 侧已显式拒绝(`csrc/op.cpp` 的 `XliteOpHcAct`,关键字 `hcMult == 8 hits the SetMask full-mask special case`),若未来放宽 K 上限需先核对这一点;
- `scalarBuf` 的 `hcMult..7` 残留 lane 与 `Brcb` 的 8 元素广播读取:与迁移前逐位一致(同一 stale 值集合,`vdiv` 只消费前 K 行 lane);
- hcScale(4/12B)与 pre/post/comb 段(16B@K=4)的 GM 侧 2B 对齐地址走 `DataCopyPad` fp32→b32 字节原语,与原 helper 的 b16 原语同字节不同原语(已实证等价,设备通过)。
