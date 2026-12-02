# hc_act

## 功能概述

DeepSeek-V4 Hyper-Connection 的门控激活算子(per-token activation),一次 kernel 完成 Hyper-Connection 三组门控系数的计算与写出,并按 `preSum` 选择「融合 pre sum」或「拆分写 pre」两条路径:

1. 由 `mixes` 计算 `pre`(残差合并门)、`post`(注意力/FFN 之后的重展开系数)、`comb`(流间混合矩阵,经 softmax + Sinkhorn 归一化为近似双随机矩阵);
2. **`preSum=1`(融合,对应 `hc_act` op)**:kernel 内直接消费 `pre` 做 pre sum `y[m, hidden] = Σ_h pre[h] * xResid[m, h, hidden]`,只把 `post`、`comb` 写回 GM(`pre` 不落盘),输出 bf16;
3. **`preSum=0`(拆分,对应 `hc_split_sinkhorn` op)**:把 `pre` 也写回 GM(pre sum 由独立算子 [`hc_pre`](hc_pre.md) 完成),此时 `xResid`/`yOut`/`hidden` 不用(null/0),恒为非 head 模式。

数学定义(与 `tests/kernels/hc_act.py`、`tests/kernels/hc_split_sinkhorn.py` 参考实现一致):

```text
mixHc  = (2 + hcMult) * hcMult          # hcMult=4 时为 24
pre    = sigmoid(mixes[:, :K]           * scale[0] + base[:K])         + eps   # [K]
post   = 2 * sigmoid(mixes[:, K:2K]     * scale[1] + base[K:2K])               # [K]
comb   = sinkhorn(softmax(mixes[:, 2K:] * scale[2] + base[2K:]) + eps)         # [K*K]
y      = Σ_h pre[h] * xResid[:, h, :]            # 仅 preSum=1            # [hidden]
```

另有 head 模式(`headOnly`,对应 `hc_head`,模型最后的 Hyper-Connection 头,**仅 `preSum=1` 时出现**):`mixes` 只有 `[m, K]`、`hcScale` 只有 1 个标量、`hcBase` 只有 `[K]`,仅计算 `pre` 并做 pre sum,不算 post/comb/Sinkhorn;host 侧由 `hcBase.numel() == hcMult` 自动识别(`csrc/op.cpp` 的 `XliteOpHcAct`,关键字 `hcBase.numel == hcMult`)。上游调用链为 `rmsnorm → matmul → hc_act`(见 `tests/kernels/hc_pre.py`、`tests/kernels/hc_head.py`)。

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

记 `K = hcMult`(要求 1 ≤ K ≤ 7,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `assert(hcMult >= 1 && hcMult <= 7)`)、`mixHc = (2+K)*K`(head 模式为 K):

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

测试 shape 约定:`tests/kernels/hc_act.py` 中 `mixes` 由 `[b, s, MIX_HC]` 展平为 `[n=b*s, 24]`,`x_resid` 为 `[n, 4, hidden]` bf16;head 模式 `mixes` 为 `[n, 4]`、`hc_scale` 为 `[1]`、`hc_base` 为 `[4]`。`tests/kernels/hc_split_sinkhorn.py` 覆盖 `preSum=0` 路径(`CASES = [(2,8,20,1e-6), (1,1,20,1e-6), (8,4096,20,1e-6)]`)。

## 支持的数据类型

- 模板 `csrc/kernels/hc_act.h`(模板参数 Dtype 只影响 `preSum=1` 时 pre-sum I/O 的 `xResid`/`yOut`)。
- 实例化文件 `csrc/kernels/hc_act_float.cpp`,导出 `hc_act_float`,内部固定以 `Dtype = bfloat16_t` 调用模板(`csrc/kernels/hc_act.h` 的 `HC_ACT_FUNC_DEFINE`,关键字 `hc_act<bfloat16_t>`),即 **门控计算 FP32、pre-sum I/O BF16** 的单一组合;host 侧强制校验 mixes/hcScale/hcBase/post/comb/pre 为 FP32、xResid/output 为 BF16(`csrc/op.cpp` 的 `XliteOpHcAct` 与 `XliteOpHcSplitSinkhorn`,关键字 `EachXDtype(FP32, ...)`)。
- kernel 整体用 `#ifdef __DAV_C220_VEC__` 保护,非 C220 向量核平台编译为空实现(`csrc/kernels/hc_act.h` 的 `#else` 分支 `HC_ACT_FUNC_DEFINE`)。

## 实现原理

单 AIV 向量核 kernel,`m` 个 token 按 `process = GetBlockIdx(); process < m; process += uint32_t(GetBlockNum())` 网格切分(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `process = GetBlockIdx()`),每 token 全流程在 UB 内完成,双缓冲(`curr = 0/1`)流水重叠 MTE2 载入与 V 计算。

### UB 布局与向量位掩码

所有段(pre/post/comb)拼在一条 `mixHc` 长度的向量里处理,用 64 位向量掩码区分段(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `maskPre`/`maskPost`/`maskComb`):`maskPre` = 低 K 位,`maskPost` = 接着 K 位,`maskComb` = 其后 K*K 位(head 模式置 0)。这也是限制 K ≤ 7 的原因(`1ULL << (K*K)` 在 K ≥ 8 时溢出,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `(1ULL << (hcMult*hcMult))` 注释与 `assert(hcMult >= 1 && hcMult <= 7)`)。

UB 共享前缀(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `mixesUb0`/`calcUb`/`onesUb`/`offRamp` 的 UB 分配段):mixes 双缓冲、calc 计算区、postOut/combOut 双缓冲、combAlign(comb 的对齐副本,K 行每行 `hcMultAlign = ROUND_UP(K, 8)` 个元素,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `hcMultAlign`/`combAlign`)、baseUb、colBuf/scalarBuf/brcbBuf(Sinkhorn 归一化 scratch)、onesUb(常数 1.0,用 `Div` 实现 1/x)、scaleUb、offRamp(`Gather` 的字节偏移斜坡)。

尾部按 `preSum` 分配(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `if (preSum)` 尾部 UB 分支):

- `preSum=1`:`inDtype0/1`(残差 bf16 双缓冲)、`outDtype0/1`(y bf16 双缓冲)、`xFp32`([K, hidden] 残差 fp32)、`yCalc`(pre-sum 累加器);
- `preSum=0`:`preOut0/1`(pre 双缓冲)、`yCalc`(pre 的 Gather 暂存,ub2ub 中转到 preOut)。两路径不重叠。

### 门控计算步骤

每 token(`csrc/kernels/hc_act.h` 的 `hc_act` 的 token 循环体,关键字 `process = GetBlockIdx()`):

1. MTE2 载入 `mixesUb[curr]`(mixHc 个 fp32);`preSum=1` 时同时载入 `inDtypeArr[curr]`(K×hidden bf16 残差,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `CopyGmToUbufAligned(inDtypeArr[curr][h * hidden]`);
2. `Muls` 按掩码分别乘 `scalePre/scalePost/scaleComb`(Level-0 位掩码形态,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Muls(calcUb, mixesUb[curr], scalePre`);
3. `preSum=1` 时 bf16 残差整块升精度转 fp32(`ConvertInput` 直调用,升精度固定 CAST_NONE,按 `VECTOR_MAX_REPEAT`(255)次 repeat 分块,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `ConvertInput(xFp32[chunk * calcPad]`、`VECTOR_MAX_REPEAT`),并 `Duplicate<float, false>(yCalc, 0.0f, fullMask, vecRep)` 清零累加器(读入口钉满窗);
4. **`PipeBarrier<PIPE_V>()`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Muls(calcUb<-mixesUb) must drain` 注释处的 `PipeBarrier<PIPE_V>()`)在 `if(preSum)` 之外**:保证 `Muls(calcUb <- mixesUb[curr])` 排空后,MTE2 才能在下一轮同 `curr` 迭代重写 `mixesUb`。这条屏障对 `preSum=0` 的正确性至关重要(此前它误置于 `if(preSum)` 块内,导致拆分路径在多核、多 token 下 `mixesUb` 被提前覆盖,post/comb 出现非确定性误差);随后 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0+curr)`(紧随该 `PipeBarrier` 之后);
5. 掩码 `maskAll` 下 `Add baseUb` 一次性给三段加偏置(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Add(calcUb, calcUb, baseUb`);
6. 掩码 `maskPrePost` 下算 sigmoid 链:`×(-1) → Exp → +1 → Div(1/x)`,即 `sigmoid(x) = 1/(1+e^{-x})`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Muls<float, false>(calcUb, calcUb, -1.0f)` sigmoid 链;四条调用共用该掩码,链前钉一次、调用全 `<float,false>`);
7. `maskPre` 下 `+eps` 得 pre;`maskPost` 下 `×2` 得 post(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Adds(calcUb, calcUb, eps` 与 `Muls(calcUb, calcUb, 2.0f`);
8. comb 段(`calcUb` 中偏移 `2K` 起,按行排布)用 `Gather` + offRamp 斜坡逐行搬运到 `combAlign` 对齐布局(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Gather(combAlign[r * hcMultAlign]`);post 段同理 gather 出 `postOut[curr]`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Gather(postOut[curr]`)。

### pre sum / pre 写回(按 preSum 分支)

`preSum=1`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `if (preSum)` 的 `Axpy(yCalc, xFp32[h * hidden], preH` 分支):标量核从 `calcUb` 的 `__ubuf__` 裸指针解引用逐个读出 `preH`(经 `SetFlag/WaitFlag<HardEvent::V_S>(EVENT_ID4)` 让 V→S 可见;先钉满窗),对 fp32 残差做 `Axpy<float, false>(yCalc, xFp32[h*hidden], preH, fullMask, vecRep)` 累加 K 次,得 `y = Σ_h pre[h]*x[:, h, :]`;结果经 `ConvertOutput` 转 bf16 后 MTE3 写 `yRow`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `ConvertOutput(outDtypeArr[curr], yCalc` 与 `CopyUbufToGmAligned(yOutGm[yRow]`)。

`preSum=0`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `Gather(yCalc, calcUb, offRamp, 0` pre gather 分支):用 `Gather` 把 `calcUb` 中的 pre 段 gather 到 `yCalc`,经 `DataCopy` 中转到 `preOut[curr]`,MTE3 写回 GM 的 `pre[process*K]`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `DataCopy(preOut[curr], yCalc` 与 `CopyUbufToGmAligned(preGm[process * hcMult`);pre sum 不在本算子内,由 [`hc_pre`](hc_pre.md) 消费这条 `pre`。`postOut[curr]` 同步写回 GM(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `CopyUbufToGmAligned(postGm[process * hcMult]`)。因此融合路径下 `pre` 完全不经过 GM,省一次读写往返;拆分路径下 `pre` 显式落盘以解耦门控与 pre sum。

### Sinkhorn 归一化(comb)

head 模式跳过整段。普通模式下(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `// for comb` 分支),在 `combAlign` 上依次调用三个 UB 辅助函数(形参均已 AscendC 化为 `LocalTensor<float>&`):

- `hc_softmax_rows`(`csrc/kernels/hc_act.h` 的 `hc_softmax_rows`):逐行 softmax——`ReduceRepeat<ReduceType::MAX>` 取行最大(ORDER_ONLY_VALUE)、`Brcb` 广播、减 max(`Sub`)、`Exp`、`ReduceRepeat<ReduceType::SUM>` 行求和、广播、`Div`、最后 `+eps`(`Adds`);两个 whole-reduce 保留自发射的 hcMult-lane 掩码,其余四条为 Level-0 `<float,false>` 全窗(reduce 后钉满窗);
- `hc_col_normalize`(`csrc/kernels/hc_act.h` 的 `hc_col_normalize`):列归一——跨行同列 `Add`(Level-0 位掩码形态)累加出 `colSum`,`Adds +eps` 作分母,`Div`(Level-0,src1BlkStride=0/src1RepStride=0 广播分母)逐列除;helper 内三条共用 hcMult-lane 掩码,入口钉一次、调用全 `<float,false>`;先执行一次;
- `hc_row_normalize`(`csrc/kernels/hc_act.h` 的 `hc_row_normalize`):行归一——`ReduceRepeat<ReduceType::SUM>` 行求和、`Adds +eps`、`Brcb` 广播、`Div` 逐行除;`Adds`/`Div` 为 Level-0 `<float,false>` 全窗(reduce 后钉满窗)。

迭代结构为:softmax → 1 次列归一 → `(行归一, 列归一) × (sinkhornIters-1)`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `hc_col_normalize(combAlign, colBuf` 与 `for (uint32_t it = 0; it + 1 < sinkhornIters`),与参考实现 `tests/kernels/hc_split_sinkhorn.py` 的 `hc_split_sinkhorn_ref` 逐步一致,使 comb 收敛到近似双随机矩阵。结果从 `combAlign` 经 `combOut[curr]` 双缓冲逐行写回 GM 的 `comb[process*K*K]`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `DataCopy(combOut[curr], combAlign` 与 `CopyUbufToGmAligned(combGm[process * combElems`)。

### 流水线同步

MTE2(载入)/ V(计算)/ MTE3(写出)之间用事件对流水:`EVENT_ID0+curr` 管理 mixes(+残差)载入与 V 计算的交接(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 与 `SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr)`),`EVENT_ID6+curr` 管理 y/pre 的转换与写出(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `EVENT_ID6 + curr`),`EVENT_ID2/3+curr` 管理 comb 写出(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `DataCopy(combOut[curr], combAlign` 与 `SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr)`)。启动时按需预置 `SetFlag`(comb 仅非 head 模式,`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)` 启动预置段);`preSum=1` 的 pre sum 用 `EVENT_ID4` 做 V→S 事件往返,让标量核安全读取 `calcUb.GetValue(h)`(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `SetFlag<HardEvent::V_S>(EVENT_ID4)`/`WaitFlag<HardEvent::V_S>(EVENT_ID4)`);入口的 hcScale 标量读另有 MTE2→S 的 `SetFlag/WaitFlag<HardEvent::MTE2_S>(EVENT_ID0)` 往返。head 模式不使用 EVENT_ID2/3,收尾 wait 也相应裁剪(`csrc/kernels/hc_act.h` 的 `hc_act`,关键字 `if (!headOnly)` 收尾 WaitFlag 段),避免等待永远不会被置位的事件。每轮 token 处理完 `curr = 1 - curr` 翻转缓冲。

### 片上缓冲分配与占用汇总(AIV UB)

`hc_act` 为单 AIV 向量核 kernel,片上缓冲全部在 UB 上:`csrc/kernels/hc_act.h` 的 `hc_act`(关键字 `mixesUb0` 起的 UB 分配段)自偏移 0 顺序累进排布——门控共享前缀(15 个槽)之后按 `preSum` 分配两互不重叠的尾部,末尾 `assert(off <= UB_SIZE)` 防溢出。硬件容量基准(910B/dav C220,NpuArch 2201):UB 取 `UB_SIZE=192KB`(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV block 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `Dtype`,仅影响 `preSum=1` 时 `xResid`/`yOut`):唯一实例化 `hc_act_float`(`csrc/kernels/hc_act_float.cpp`)内部固定 `Dtype = bfloat16_t`(2B),门控 mixes/hcScale/hcBase/post/comb/pre 恒为 FP32,故单占用列;两列对应 `preSum` 两条路径,同取一组配置使占用差异仅来自路径本身。典型模型配置取 DeepSeek-V4(`csrc/model.cpp` 的 `XModel::ForwardHcPre` 调用 `XliteOpHcAct`):hcMult K=4、hidden=4096(dim)、sinkhornIters=20(不影响 UB,Sinkhorn 全在 `combAlign` 上原地迭代)、残差/输出 BF16、门控 FP32。K=4 时门控段各槽取整后均为 256B:mixes/calc/combOut/base 按 `ROUND_UP(mixHc*4, 256)`(mixHc=24),pre/post 段各缓冲按 `ROUND_UP(K*4, 256)`,`combAlign` 按 `ROUND_UP(K*hcMultAlign*4, 256)`(`hcMultAlign = ROUND_UP(K, 8) = 8`)。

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
| `brcbBuf` | K 个 float 的行广播展开(Brcb 广播) | float | 1 | 256 B | 256 | 256 |
| `onesUb` | 1.0 常数(Div 实现 1/x) | float | 1 | 256 B | 256 | 256 |
| `scaleUb` | 3 个 float 缩放 | float | 1 | 256 B | 256 | 256 |
| `offRamp` | K 个 uint32(Gather 字节偏移斜坡) | uint32 | 1 | 256 B | 256 | 256 |
| `inDtype0/1` | `(K, hidden)` = (4, 4096) 残差 | Dtype(bf16) | 2(事件 EVENT_ID0/1) | `ROUND_UP(K*hidden*2,32)` = 32768 B | 65536 | — |
| `outDtype0/1` | `(hidden,)` = (4096,) y 行 | Dtype(bf16) | 2(事件 EVENT_ID6/7) | `ROUND_UP(hidden*2,32)` = 8192 B | 16384 | — |
| `xFp32` | `(K, hidden)` 残差 fp32 副本 | float | 1 | `ROUND_UP(K*hidden*4,32)` = 65536 B | 65536 | — |
| `yCalc` | 融合:`(hidden,)` 累加器;拆分:pre 的 Gather 暂存 | float | 1 | 融合 `ROUND_UP(hidden*4,32)` = 16384 B;拆分 256 B | 16384 | 256 |
| `preOut0/1` | K 个 float(pre 写出缓冲) | float | 2(事件 EVENT_ID6/7,写出族) | `ROUND_UP(K*4,256)` = 256 B | — | 512 |
| **合计** | | | | | **167680** | **4608** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 融合 preSum=1 占用 | 占比 | 拆分 preSum=0 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV block) | 192 KB | 167680 B | 85.3% | 4608 B | 2.3% |

要点:

- 融合路径(`hc_act` op)UB 占 85.3%(余量 28928 B),大头是 `xFp32` 与 `inDtype0/1` 双缓冲(各 65536 B,合计占 78%)——即 `[K, hidden]` 整块残差的 fp32/bf16 两种形态,K=4、BF16 下总占用 ≈ `40*hidden + 3840`(B),`assert(off <= UB_SIZE)` 把 hidden 卡在约 4819 以内(hidden=4096 已接近);
- 拆分路径(`hc_split_sinkhorn` op)仅占 2.3%(4608 B)——pre sum 的整块残差槽不在此路径分配,门控段 15 个 256B 小槽合计仅 3840 B,几乎不构成约束;
- head 模式(`hc_head`)走 `preSum=1` 布局,占用同 167680 B:门控段槽位照常分配、仅使用被 `headOnly` 裁剪(comb 段不算),收尾 wait 裁剪不影响占用;
- 容量来源是 kernel 内的 `assert(off <= UB_SIZE)`(`csrc/kernels/hc_act.h` 的 `hc_act`);`hcMult` 另受 `assert(hcMult >= 1 && hcMult <= 7)` 约束(K≥8 时 `1ULL << (hcMult*hcMult)` 位掩码溢出),host 侧对 hidden 无校验,靠模型配置(hidden=4096)保证。

## 关键代码位置

- 模板入口:`csrc/kernels/hc_act.h` 的 `hc_act` 模板函数
- `hc_act_float` 导出宏:`csrc/kernels/hc_act.h` 的 `HC_ACT_FUNC_DEFINE`
- token 循环:`csrc/kernels/hc_act.h` 的 `hc_act`(关键字 `process = GetBlockIdx()`)
- preSum 分支 UB 分配:`csrc/kernels/hc_act.h` 的 `hc_act`(关键字 `if (preSum)` 尾部 UB 分支)
- Muls→PipeBarrier(精度关键):`csrc/kernels/hc_act.h` 的 `hc_act`(关键字 `Muls(calcUb, mixesUb[curr], scalePre` 与紧随其后的 `PipeBarrier<PIPE_V>()` + `Muls(calcUb<-mixesUb) must drain` 注释)
- pre sum(Axpy)/pre gather 分支:`csrc/kernels/hc_act.h` 的 `hc_act`(关键字 `if (preSum)` Axpy 分支 与 `Gather(yCalc, calcUb, offRamp, 0` pre gather 分支)
- Sinkhorn 迭代:`csrc/kernels/hc_act.h` 的 `hc_act`(关键字 `hc_softmax_rows(combAlign`)
- host 封装 `XliteOpHcAct`:`csrc/op.cpp` 的 `XliteOpHcAct`;`XliteOpHcSplitSinkhorn`:`csrc/op.cpp` 的 `XliteOpHcSplitSinkhorn`

## AscendC 迁移说明

hc_act 内核已从 CCE 内联 API 迁移到 AscendC 官方 API,采用**路线 A(保结构换 API)**,与 `add`/`muls`/hc_pre/hc_post/hc_mean_collapse 同族样板。

### 迁移方式(`csrc/kernels/hc_act.h`)

保留原函数骨架(三个 Sinkhorn 辅助函数 + 模板主函数)、UB 全段布局(0 基字节偏移逐字节一致,preSum 尾部两互斥分支)、手工 set/wait flag 流水编排(含 `EVENT_ID0..3/6/7 + curr` 动态 ID、V→S `EVENT_ID4`、MTE2→S `EVENT_ID0` 往返)、`__DAV_C220_VEC__` 守卫与 `HC_ACT_FUNC_DEFINE` 入口宏(导出 stub 签名不变),仅做调用替换:

| 迁移前(CCE) | 迁移后(AscendC) |
|---|---|
| `(__ubuf__ float *)off` 裸指针 + ping-pong 指针数组 | `LocalTensor<T>(TPosition::VECCALC, off, 容量)` 三参构造绑址;两元素数组聚合初始化;preSum 分支槽位在分支内构造后拷贝赋值(`address_` 三字段整体覆盖,未绑分支保持垃圾值但从不解引用) |
| `__gm__ T *` 指针算术(`mixPtr`/`xBase`/`yRow`/`pre + process*hcMult`) | `GlobalTensor` 入口 `SetGlobalBuffer` 一次,`gm[elemOff]` 偏移视图(nullptr 形参仅绑定不解引用) |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(raw 指针形态) | 同名张量化共享 helper 直调用(入参 `LocalTensor`/`GlobalTensor`;helper 内部按 32B 对齐性分派块计数 `DataCopy` 与字节粒度 `DataCopyPad`) |
| `set_vector_mask(0x0, maskX)` + `vmuls`/`vadd`/`vexp`/`vadds`/`vdiv` | Level-0 位掩码形态:`Muls`/`Add`/`Exp`/`Adds`/`Div`(dst, src, …, `uint64_t mask[2]{lo, hi}`, repeat, RepeatParams)——`mask[0]=lo`、`mask[1]=hi`,repeat/步长位置实参逐参透传到底层同一条原语(maskPre/maskPost/maskComb/maskPrePost/maskAll 五个位掩码预先备好) |
| `SetMask(hcMult)` + `vcadd`/`vcmax`(repeat=hcMult, dstRep=1, srcBlk=1, srcRep=1) | `ReduceRepeat<ReduceType::SUM/MAX>`(Level-0 mask[] 形态,repeatTime=hcMult, dstRepStride=1, srcBlkStride=1, srcRepStride=1;MAX 带 `ReduceOrder::ORDER_ONLY_VALUE`)——同一条 `vcadd`/`vcmax` |
| `vbrcb(brcbBuf, scalarBuf, 1, 8, 1)` | `Brcb(brcbBuf, scalarBuf, 1, BrcbRepeatParams(1, 8))`(impl 内 `ResetMask` 全掩码,与原调用点前的 `set_vector_mask(-1,-1)` 等价) |
| `SetMask(hcMult)` + `vgather(dst, offRamp, rowBase, 8, 1)` | `Gather(dst, src 基址 LocalTensor, offRamp, srcBaseOffset 字节, hcMult)`(Level-2 count<64 经尾段路径落 Level-0 位掩码 + 同一条 `vgather`,dstRepStride=8/repeat=1/掩码逐位相同;原绝对地址 `rowBase` 改为 src 基址 + 字节偏移,impl 内相加同值) |
| `vgather(yCalc, …, preAddr)`/`vgather(postOut[curr], …)` 同上 | 同上(pre:srcBaseOffset=0;post:`hcMult*sizeof(float)`) |
| `convert_input`(升精度 vconv,chunk 分块) | `ConvertInput(xFp32[chunk*calcPad], inDtypeArr[curr][chunk*calcPad], rep)` 直调用(升精度固定 CAST_NONE;fullRepeat 为 8 位故保留 chunk 分块;hc_mean_collapse 同款) |
| `convert_output` | `ConvertOutput(outDtypeArr[curr], yCalc, vecRep)` 直调用(舍入模式由 helper 按 dtype 分派:fp16 `CAST_NONE`/bf16 `CAST_RINT`——数值同义均为就近舍入,分派仅因 dav_c220 无 f32→bf16 的 `CAST_NONE` 指令实现) |
| `vaxpy(yCalc, xFp32 + h*hidden, preH, vecRep, ...)`(全掩码) | `Axpy<float, false>(yCalc, xFp32[h*hidden], preH, fullMask, vecRep)`(Level-0 读入口钉满窗,包络 repeat) |
| `vector_dup(onesUb, 1.0f, repeat, ...)` | `Duplicate(onesUb, 1.0f, (int32_t)(repeat * calcPad))` | 每 kernel 一次,保留 count 形态 |
| `vector_dup(yCalc, 0.0f, vecRep, ...)` | `Duplicate<float, false>(yCalc, 0.0f, fullMask, vecRep)` | 热路径,Level-0 读入口钉满窗 |
| `copy_ubuf_to_ubuf(preOut[curr], yCalc, 0, 1, preBlocks, 0, 0)` | `DataCopy(preOut[curr], yCalc, DataCopyParams(1, preBlocks, 0, 0))` |
| `copy_ubuf_to_ubuf(combOut[curr], combAlign, 0, hcMult, 1, 0, 0)` | `DataCopy(combOut[curr], combAlign, DataCopyParams(hcMult, 1, 0, 0))` |
| `scaleUb[0..2]`/`calcUb[h]` 标量读、`offRamp[p] = …` 标量写 | `scaleUb.GetValue(i)`(冷路径,每 kernel 3 读,保留)/`calcUb` 的 `__ubuf__` 裸指针解引用(热路径,V_S 事件对保序)/`offRamp.SetValue(p, …)`(S 管道同一 `__ubuf__` 解引用;UB 标量写为 hc_act 首例) |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::V_MTE2/MTE2_V/V_S/MTE2_S/V_MTE3/MTE3_V>`、`PipeBarrier<PIPE_V>()`(逐条平移,事件 ID 与编排不变) |
| `set_atomic_none()` | `SetAtomicNone()` |
| `block_idx`/`block_num` | `GetBlockIdx()`/`GetBlockNum()` |

**掩码初始化保守保留**:kernel 入口的 `set_mask_norm(); set_vector_mask(-1,-1);` 按判据**保留**(本内核含 Level-0 位掩码调用、`Gather`、`ReduceRepeat`,它们只写掩码寄存器值、不设置掩码模式,入口把 mode 钉在 norm,防止同核上一个 kernel 残留 count 模式改变位掩码语义);循环内原有的逐点 `set_mask_norm()`/`set_vector_mask(-1,-1)` 已随 Level-0 mask[] 形态与 Level-2 count 自管理而删除,所有后续调用均自设自恢复掩码,无跨调用掩码依赖。

### 包络计数

原 repeat 型全掩码指令(`vaxpy`/`vector_dup`,repeat=vecRep、每 repeat 64 个 fp32 lane)覆盖到 repeat 取整包络;`vconv` 走 `ConvertInput`/`ConvertOutput` 的 repeat 形态(同一包络),`vaxpy`/`vector_dup`(热路径)迁移后为 Level-0 isSetMask=false 形态(repeat=vecRep 全掩码、读入口钉满窗),覆盖同一 `vecRep * calcPad` 包络,尾部 lane 的 UB 残留行为与迁移前一致。GM 写回只写精确字节(DataCopy 块计数或 DataCopyPad 字节粒度),尾部 lane 不外泄。Sinkhorn 段的全掩码 `vsub`/`vexp`/`vdiv`/`vadds`(repeat=combRep=1)同样取 `combRep * calcPad` 包络。

### 验证结果(NPU 实测,910B3,2026-11-26)

- `tests/kernels/hc_act.py`(直接 launch,preSum=1 × headOnly{0,1},gate/merge/head/head-merge 共 11 场景 23 项检查):**全部通过**,与迁移前基线逐场景一致;
- `tests/kernels/hc_pre.py`(`ForwardHcPre` 宿主链路,rmsnorm→matmul→hc_act 融合,4 场景 × 5 项):**20/20 全部通过**,与迁移前基线一致;
- `tests/kernels/hc_split_sinkhorn.py`(直接 launch,preSum=0 拆分路径,gate-only 3 场景):**全部通过**,与迁移前基线一致(迁移前后均各重跑一次确认)。

### 预存在缺陷与行为备注

- 无迁移引入的缺陷。`h*hidden` 定址 UB 槽的字节粒度搬运在 hidden 非 16 倍数时残差行 UB 目的地址仅 2B 对齐、非 32B 整倍数行载入走 `DataCopyPad` 字节粒度路径——与迁移前 `CopyGmToUbufAligned`/`align_b16` 行为一致(同 hc_pre;hidden 非 16 倍数时的 507035 预存在缺陷原样保留,当前测试 shape hidden∈{256,4096} 均为 16 倍数,不触发);
- `Gather` Level-2 的内部位掩码由 `AscendCUtils::SetMask<T>(count)` 生成,该工具在 `count == DEFAULT_BLOCK_SIZE/sizeof(T)`(fp32 为 8)或 `count ≥ 128` 时返回全 1 掩码,与 kernel_macro.h `SetMask` 的纯位掩码不同——本内核 `assert(hcMult ∈ [1,7])` 恒走位掩码路径,无行为差异;若未来放宽 K 上限需先核对这一点;
- `scalarBuf` 的 `hcMult..7` 残留 lane 与 `Brcb` 的 8 元素广播读取:与迁移前逐位一致(同一 stale 值集合,`vdiv` 只消费前 K 行 lane);
- hcScale(4/12B)与 pre/post/comb 段(16B@K=4)的 GM 侧 2B 对齐地址走 `DataCopyPad` fp32→b32 字节原语,与原 helper 的 b16 原语同字节不同原语(已实证等价,设备通过)。
