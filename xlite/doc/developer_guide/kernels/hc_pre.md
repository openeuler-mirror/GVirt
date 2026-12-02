# hc_pre

## 功能概述

DeepSeek-V4 Hyper-Connection 的 pre-activation **pre sum** 算子(非融合版),即 [`hc_act`](hc_act.md) 融合路径中 Step-5 pre-sum 的拆分对应物。它消费由 [`hc_split_sinkhorn`](hc_act.md)(=`hc_act` `preSum=0`)写到 GM 的 `pre` 门,把 K 份残差按 `pre` 加权求和成一份:

```text
y[m, hidden] = Σ_h pre[m, h] * xResid[m, h, hidden]      # fp32 累加, bf16 输出
```

与 `tests/kernels/hc_pre_sum.py` 中参考实现 `torch.sum(pre.unsqueeze(-1) * x.float(), dim=2)` 一致(亦见 `tests/models/deepseek_v4.py` 的 `hc_pre`)。在拆分模型路径里,门控阶段由 `hc_split_sinkhorn` 完成、pre-sum 阶段由本算子完成;融合路径则由 `hc_act(preSum=1)` 一步完成,二者数学等价(`tests/kernels/hc_pre.py` 覆盖该融合端到端路径)。

## 输入输出参数

Python 侧调用:`hc_pre(rt, x_resid, pre, output, m, hc_mult, hidden)`(`xlite/_C.pyi`),host 侧封装 `XliteOpHcPre`(`csrc/op.cpp` 的 `XliteOpHcPre`),以 `hc_pre_bfloat16_t` 启动(同函数内 `aclrtlaunch_hc_pre_bfloat16_t` 调用)。

kernel 签名(模板 `csrc/kernels/hc_pre.h` 的 `hc_pre`,入口宏 `HC_PRE_FUNC_DEFINE` 导出 `hc_pre_bfloat16_t`):

```cpp
hc_pre_bfloat16_t(GM_ADDR pre, GM_ADDR xResid, GM_ADDR yOut, uint32_t m, uint32_t hcMult, uint32_t hidden)
```

记 `K = hcMult`:

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| pre | 输入 | `[m, K]` | FP32 | pre 门(`hc_split_sinkhorn` 写到 GM 的输出) |
| xResid | 输入 | `[m, K, hidden]` | BF16 | 未归一化残差(pre-sum 输入) |
| yOut | 输出 | `[m, hidden]` | BF16 | pre-sum 结果 `Σ_h pre[h]*xResid[:,h,:]`(in-place 写出) |
| m | 标量 | - | uint32 | token 数 n |
| hcMult | 标量 | - | uint32 | Hyper-Connection 流数 K |
| hidden | 标量 | - | uint32 | 每流特征维 D |

host 校验 `xResid`/`yOut` 为 BF16、`pre` 为 FP32(`csrc/op.cpp` 的 `XliteOpHcPre`,关键字 `xResid.dtype != BF16 || output.dtype != BF16 || pre.dtype != FP32`)。

## 支持的数据类型

- 模板 `csrc/kernels/hc_pre.h`(模板参数 Dtype 只影响 `xResid`/`yOut`)。
- 实例化文件 `csrc/kernels/hc_pre_bfloat16_t.cpp`,导出 `hc_pre_bfloat16_t`,固定 `Dtype = bfloat16_t`,即 **pre FP32、残差/输出 BF16、累加 FP32** 的单一组合。
- kernel 整体用 `#ifdef __DAV_C220_VEC__` 保护,非 C220 向量核平台编译为空实现(`csrc/kernels/hc_pre.h` 的 `#else` 分支 `HC_PRE_FUNC_DEFINE`)。

## 实现原理

单 AIV 向量核 kernel,`m` 个 token 按 `process = GetBlockIdx(); process < m; process += GetBlockNum()` 网格切分(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `process = GetBlockIdx()`),每 token 全流程在 UB 内完成,双缓冲(`curr = 0/1`)流水重叠 MTE2 载入与 V 计算。

### UB 布局

`csrc/kernels/hc_pre.h` 的 `hc_pre`(关键字 `inDtype0`/`preStage0`/`preCalc` 的 UB 分配段)依次分配:`inDtype0/1`(残差 bf16 双缓冲,`[K, hidden]`)、`outDtype0/1`(y bf16 双缓冲,`[hidden]`)、`preStage0/1`(pre fp32 双缓冲)、`preCalc`(ub2ub 中转目标,供标量核读取)、`xFp32`([K, hidden] 残差 fp32)、`yCalc`(累加器)。pre 经 MTE2 载入到 `preStage`,再由 `DataCopy`(UB→UB,底层同一条 `copy_ubuf_to_ubuf` 指令)中转到 `preCalc`,最后由标量核逐元素读取——这条 ub2ub 中转是让标量核安全访问的关键。

### 计算步骤

每 token(`csrc/kernels/hc_pre.h` 的 `hc_pre` 的 token 循环体,关键字 `process = GetBlockIdx()`):

1. MTE2 载入 `preStage[curr]`(K 个 fp32)与 `inDtypeArr[curr]`(K×hidden bf16 残差,逐 h 载入;`CopyGmToUbufAligned` 直调用,helper 内部按 32B 对齐性分派,`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `CopyGmToUbufAligned(preStage[curr]`);
2. `DataCopy(preCalc, preStage[curr], DataCopyParams(...))` 把 pre 中转到标量可读区(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `DataCopy(preCalc, preStage[curr]`);
3. bf16 残差逐行升精度转 fp32(`ConvertInput(xFp32[xfp], inDtypeArr[curr][h*hidden], vecRep)` 直调用,升精度固定 CAST_NONE,repeat 包络,`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `ConvertInput(xFp32[xfp]`),`Duplicate<float, false>(yCalc, 0.0f, fullMask, vecRep)` 清零累加器(Level-0 读入口钉满窗);
4. `PipeBarrier<PIPE_V>()` 排空上述 V 操作,随后 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0+curr)` 释放 `inDtypeArr[curr]` 给下一轮 MTE2(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `PipeBarrier<PIPE_V>()` 与紧随其后的 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)`);
5. 经 `SetFlag/WaitFlag<HardEvent::V_S>(EVENT_ID4)` 让 V→S 可见(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `SetFlag<HardEvent::V_S>(EVENT_ID4)`/`WaitFlag<HardEvent::V_S>(EVENT_ID4)`),标量核从 `preCalc` 的 `__ubuf__` 裸指针解引用逐个读出 `preH`,对 fp32 残差做 `Axpy<float, false>(yCalc, xFp32[xfp], preH, fullMask, vecRep)` 累加 K 次(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `Axpy<float, false>(yCalc, xFp32[xfp]`);
6. `ConvertOutput(outDtypeArr[curr], yCalc, vecRep)` 直调用(bf16 舍入 round-to-nearest-even,由 helper 按 dtype 选 `CAST_RINT`)把 `yCalc` 转 bf16,MTE3 写 `yRow`(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `ConvertOutput(outDtypeArr[curr], yCalc` 与 `CopyUbufToGmAligned(yRow`)。

### 流水线同步

`EVENT_ID0/1+curr` 管理 pre+残差载入与 V 计算的交接(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 与 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)`),`EVENT_ID2/3+curr` 管理 y 的 bf16 转换与写出(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `ConvertOutput(outDtypeArr[curr], yCalc` 与 `CopyUbufToGmAligned(yRow`),`EVENT_ID4` 做 V→S 事件往返让标量核安全读取 `preCalc`(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `SetFlag<HardEvent::V_S>(EVENT_ID4)`/`WaitFlag<HardEvent::V_S>(EVENT_ID4)`)。收尾 wait 与启动 set 一一对应(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID3)` 收尾段)。每轮 `curr = 1 - curr` 翻转缓冲。

### 片上缓冲分配与占用汇总(AIV UB)

`hc_pre` 为单 AIV 向量核 kernel,片上缓冲全部在 UB 上:`csrc/kernels/hc_pre.h` 的 `hc_pre`(关键字 `inDtype0` 起的 UB 分配段)自偏移 0 顺序累进排布,IO 槽按 `UB_BUF_ALIGN_SIZE`(32B)、标量 pre 槽按 `VECTOR_MAX_BYTESIZE`(256B)向上取整,末尾 `assert(off <= UB_SIZE)` 防溢出。硬件容量基准(910B/dav C220,NpuArch 2201):UB 取 `UB_SIZE=192KB`(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV block 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `Dtype`,仅影响 `xResid`/`yOut`):唯一实例化 `hc_pre_bfloat16_t`(`csrc/kernels/hc_pre_bfloat16_t.cpp`)固定 2B,门控 `pre` 恒为 FP32,故单占用列。典型模型配置取 DeepSeek-V4(`csrc/model.cpp` 的 `XModel::ForwardHcPre` 调用 `_c.hcMult`/`_c.hiddenSize`):hcMult K=4、hidden=4096(dim)、残差/输出 BF16、门控 FP32。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `inDtype0/1` | `(K, hidden)` = (4, 4096) 残差 | Dtype(bf16) | 2(事件 EVENT_ID0/1,MTE2 载入与 V 计算交接) | `ROUND_UP(K*hidden*sizeof(Dtype),32)` = 32768 B | 65536 |
| `outDtype0/1` | `(hidden,)` = (4096,) y 行 | Dtype(bf16) | 2(事件 EVENT_ID2/3,V 转换与 MTE3 写出交接) | `ROUND_UP(hidden*sizeof(Dtype),32)` = 8192 B | 16384 |
| `preStage0/1` | K 个 float(pre 门载入) | float | 2(随 EVENT_ID0/1 载入组) | `ROUND_UP(K*sizeof(float),256)` = 256 B | 512 |
| `preCalc` | K 个 float(ub2ub 中转,标量核读取) | float | 1 | `ROUND_UP(K*sizeof(float),256)` = 256 B | 256 |
| `xFp32` | `(K, hidden)` 残差 fp32 副本 | float | 1 | `ROUND_UP(K*hidden*sizeof(float),32)` = 65536 B | 65536 |
| `yCalc` | `(hidden,)` fp32 累加器 | float | 1 | `ROUND_UP(hidden*sizeof(float),32)` = 16384 B | 16384 |
| **合计** | | | | | **164608** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(每 AIV block) | 192 KB | 164608 | 83.7% |

要点:

- UB 是唯一使用的片上存储级,典型配置下占 83.7%(余量 32000 B),是本算子的实际上限来源;K=4、BF16 下总占用 ≈ `40*hidden + 768`(B),`assert(off <= UB_SIZE)` 把 hidden 卡在约 4896 以内——host 侧无对应校验,靠模型配置(hidden=4096)保证;
- `xFp32`(65536 B)与 `inDtype0/1` 双缓冲(合计 65536 B)并列大头,各占 UB 占用的近 40%,合计近八成——都是 `[K, hidden]` 整块残差的 fp32/bf16 形态,单 token 全流程不切块是占用高的原因;
- `preStage`/`preCalc` 的 K=16B 数据各按 `VECTOR_MAX_BYTESIZE` 取整占 256B 槽,合计仅 768 B,是标量核 ub2ub 中转的小代价;
- 容量来源是 kernel 内的 `assert(off <= UB_SIZE)`(`csrc/kernels/hc_pre.h` 的 `hc_pre`);`hidden` 是唯一显著影响占用的运行期参数(本算子对 K 无显式断言,DeepSeek-V4 固定 K=4)。

## 关键代码位置

- 模板入口:`csrc/kernels/hc_pre.h` 的 `hc_pre` 模板函数
- `hc_pre_bfloat16_t` 导出宏:`csrc/kernels/hc_pre.h` 的 `HC_PRE_FUNC_DEFINE`
- token 循环:`csrc/kernels/hc_pre.h` 的 `hc_pre`(关键字 `process = GetBlockIdx()`)
- ub2ub pre 中转:`csrc/kernels/hc_pre.h` 的 `hc_pre`(关键字 `DataCopy(preCalc, preStage[curr]`)
- pre-sum 累加:`csrc/kernels/hc_pre.h` 的 `hc_pre`(关键字 `Axpy(yCalc, xFp32[xfp], preH`)
- host 封装 `XliteOpHcPre`:`csrc/op.cpp` 的 `XliteOpHcPre`

## AscendC 迁移说明

hc_pre 内核已从 CCE 内联 API 迁移到 AscendC 官方 API,采用**路线 A(保结构换 API)**,与 `add`/`muls`/`cast` 同批样板。

### 迁移方式(`csrc/kernels/hc_pre.h`)

保留原函数骨架、UB 七段布局(0 基字节偏移、in/out/preStage 双缓冲轮转)、手工 set/wait flag 流水编排(含 V→S 的 `EVENT_ID4` 往返与 `EVENT_ID0..3 + curr` 动态 ID)、`__DAV_C220_VEC__` 守卫与 `HC_PRE_FUNC_DEFINE` 入口宏(导出 stub 签名不变),仅做调用替换:

| 迁移前(CCE) | 迁移后(AscendC) |
|---|---|
| `(__ubuf__ Dtype *)off` 裸指针(含 ping-pong 指针数组) | `LocalTensor<T>(TPosition::VECCALC, off, 容量)` 三参构造绑址;两元素数组聚合初始化(`preStage[2]`/`inDtypeArr[2]`/`xFp32[2]`) |
| `__gm__ Dtype *` 指针算术(`xBase`/`yRow`) | `GlobalTensor` 入口 `SetGlobalBuffer` 一次,`gm[elemOff]` 偏移视图 |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(raw 指针形态) | 同名张量化共享 helper 直调用(helper 内部按 32B 对齐性分派块计数 `DataCopy` 与字节粒度 `DataCopyPad`;pre(fp32)/x(y,bf16)字节数恒偶,b8 分支不可达) |
| `copy_ubuf_to_ubuf(preCalc, preStage[curr], 0, 1, preBlocks, 0, 0)` | `DataCopy(preCalc, preStage[curr], DataCopyParams(1, preBlocks, 0, 0))`(底层同一条 `copy_ubuf_to_ubuf` 指令,块参数逐字段相同) |
| `convert_input`(升精度 vconv) | `ConvertInput(xFp32[xfp], inDtypeArr[curr][h*hidden], vecRep)` 直调用(升精度固定 CAST_NONE,dtype 由 LocalTensor 模板参数携带) |
| `vaxpy(yCalc, xFp32[xfp], preH, vecRep, ...)` | `Axpy<float, float, false>(yCalc, xFp32[xfp], preH, fullMask, vecRep)`(Level-0 读入口钉满窗,底层同一条 `vaxpy` 指令) |
| `convert_output`(`vconv_f322bf16r`) | `ConvertOutput(outDtypeArr[curr], yCalc, vecRep)` 直调用(bf16 为 `CAST_RINT`,round-to-nearest-even,由 helper 按 dtype 分派) |
| `vector_dup(yCalc, 0.0f, vecRep, ...)` | `Duplicate<float, false>(yCalc, 0.0f, fullMask, vecRep)` |
| `preCalc[h]` 标量读 | `*(reinterpret_cast<__ubuf__ float *>(preCalc.GetPhyAddr()) + h)` 裸解引用(同一 `__ubuf__` 解引用,S 管道;去掉 `GetValue` 的隐式管道处理,V_S 事件对保序) |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::...>`(V_MTE2/MTE2_V/V_MTE3/MTE3_V/V_S)、`PipeBarrier<PIPE_V>()`(逐条平移,事件 ID 与编排不变) |
| `set_atomic_none()` | `SetAtomicNone()`;入口 `set_mask_norm`/`set_vector_mask(-1,-1)` 两行按 r11 检视恢复 legacy 形式(紧跟 `SetAtomicNone()`,防前序 kernel 残留掩码模式) |
| `block_idx`/`block_num` | `GetBlockIdx()`/`GetBlockNum()` |

### 包络计数

原 repeat 型指令(`vaxpy`/`vector_dup`,repeat=`vecRep = DIV_ROUND_UP(hidden, 64)`、全 mask、每 repeat 64 个 fp32 lane)覆盖到 repeat 取整包络;`vconv` 走 `ConvertInput`/`ConvertOutput` 的 repeat 形态(同一包络),`vaxpy`/`vector_dup` 迁移后为 Level-0 isSetMask=false 形态(repeat=vecRep 全掩码、读入口钉满窗),覆盖同一 `vecRep * calcPad` 包络,尾部 lane 的 UB 残留行为与迁移前一致。GM 写回只写精确 `hidden * sizeof(Dtype)` 字节(DataCopy 块计数或 DataCopyPad 字节粒度),尾部 lane 不外泄,GM 可见结果逐位一致。

### 验证结果(NPU 实测,910B3)

- `tests/kernels/hc_pre_sum.py`(直接 launch `hc_pre_bfloat16_t`,7 个直接场景 + 7 个 premix 路径场景):**14/14 全部通过**,与迁移前基线逐场景一致(y 检查 atol=1e-5/rtol=1e-3,对 bf16 输出而言接近逐位一致);
- `tests/kernels/hc_pre.py`(`ForwardHcPre` 宿主链路 e2e,走 `hc_act` `preSum=1` 融合路径,不 launch 本内核):4 个场景 × 5 个检查项 **20/20 全部通过**,与迁移前基线一致。

### 预存在缺陷与行为备注

- 无迁移引入的缺陷。UB 各段偏移经 `ROUND_UP(…, 32)` 后天然 32B 对齐,GM↔UB 搬运无对齐问题;非 32B 整倍数的 pre 载入(hcMult=4 时 16B)由 `DataCopyPad` 字节粒度路径正确处理(与迁移前 `align_b16` 原语一致);
- 调用点已改回 `ConvertInput`/`ConvertOutput`(`kernel_macro.h` 张量化共享 helper)直调:helper 对 float 是空操作,若模板未来实例化 float 等其它 Dtype,升/降精度将不生效——当前唯一实例化 `hc_pre_bfloat16_t`(bf16),无行为差异;
- 老版本 `hc_pre.py` 曾因环境性 OOM 重试一次后全过(共享 NPU,非内核问题)。
