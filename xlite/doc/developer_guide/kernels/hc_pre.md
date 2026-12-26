# hc_pre

## 功能概述

DeepSeek-V4 Hyper-Connection 的 pre-activation **pre sum** 算子(非融合版),即 [`hc_act`](hc_act.md) 融合路径中 Step-5 pre-sum 的拆分对应物。它消费由 [`hc_split_sinkhorn`](hc_act.md)(=`hc_act` `preSum=0`)写到 GM 的 `pre` 门,把 K 份残差按 `pre` 加权求和成一份:

```text
y[m, hidden] = Σ_h pre[m, h] * xResid[m, h, hidden]      # fp32 累加, bf16 输出
```

与 `tests/kernels/test_hc_pre_sum.py` 中参考实现 `torch.sum(pre.unsqueeze(-1) * x.float(), dim=2)` 一致(亦见 `tests/models/deepseek_v4.py` 的 `hc_pre`)。在拆分模型路径里,门控阶段由 `hc_split_sinkhorn` 完成、pre-sum 阶段由本算子完成;融合路径则由 `hc_act(preSum=1)` 一步完成,二者数学等价(`tests/kernels/test_hc_pre.py` 覆盖该融合端到端路径)。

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
| yOut | 输出 | `[m, hidden]` | BF16 | pre-sum 结果 `Σ_h pre[h]*xResid[:,h,:]`(独立输出张量,非原位) |
| m | 标量 | - | uint32 | token 数 n |
| hcMult | 标量 | - | uint32 | Hyper-Connection 流数 K |
| hidden | 标量 | - | uint32 | 每流特征维 D |

host 校验 `xResid`/`yOut` 为 BF16、`pre` 为 FP32(`csrc/op.cpp` 的 `XliteOpHcPre`,关键字 `xResid.dtype != BF16 || output.dtype != BF16 || pre.dtype != FP32`)。

## 支持的数据类型

- 模板 `csrc/kernels/hc_pre.h`(模板参数 Dtype 只影响 `xResid`/`yOut`)。
- 实例化文件 `csrc/kernels/hc_pre_bfloat16_t.cpp`,导出 `hc_pre_bfloat16_t`,固定 `Dtype = bfloat16_t`,即 **pre FP32、残差/输出 BF16、累加 FP32** 的单一组合。
- kernel 整体用 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫保护,C220 与 C310(A5)向量核均有实现,其余平台编译为空桩(`csrc/kernels/hc_pre.h` 的 `#else` 分支 `HC_PRE_FUNC_DEFINE`)。

## 实现原理

单 AIV 向量核 kernel,`m` 个 token 按 `process = block_idx; process < m; process += uint32_t(block_num)` 网格切分(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `process = block_idx`),每 token 全流程在 UB 内完成,双缓冲(`curr = 0/1`)流水重叠 MTE2 载入与 V 计算。UB 各段为裸 `__ubuf__` 指针(0 基字节偏移布局),每个使用点经 `kernel_macro.h` 的 `UbView(ptr, elems)` 绑定 `LocalTensor` 视图(position 保持编译期,避免存进数组的 `LocalTensor` 触发 `--cce-auto-sync`);GM 形参保持裸 `__gm__` 指针,行寻址经 `GmView(ptr + offset)` 使用点视图。

### UB 布局

`csrc/kernels/hc_pre.h` 的 `hc_pre`(关键字 `inDtype0`/`preStage0`/`preCalc` 的 UB 分配段)依次分配:`inDtype0/1`(残差 bf16 双缓冲,`[K, hidden]`)、`outDtype0/1`(y bf16 双缓冲,`[hidden]`)、`preStage0/1`(pre fp32 双缓冲)、`preCalc`(ub2ub 中转目标,供标量核读取)、`xFp32_0/1`(残差 fp32 的**单行双槽乒乓**,每槽 `[hidden]`——第 h+1 行的 ConvertInput 与第 h 行的 Axpy 在 V 内重叠)、`yCalc`(累加器)。pre 经 MTE2 载入到 `preStage`,再由 `DataCopy`(UB→UB,底层同一条 `copy_ubuf_to_ubuf` 指令)中转到 `preCalc`,最后由标量核逐元素读取——这条 ub2ub 中转是让标量核安全访问的关键。

### 计算步骤

每 token(`csrc/kernels/hc_pre.h` 的 `hc_pre` 的 token 循环体,关键字 `process = block_idx`):

1. MTE2 载入 `preStage[curr]`(K 个 fp32)与 `inDtypeArr[curr]`(K×hidden bf16 残差,逐 h 载入;`CopyGmToUbufAligned` 直调用,helper 内部按 32B 对齐性分派,`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `CopyGmToUbufAligned(UbView(preStage[curr], preElems)`);
2. `DataCopy(UbView(preCalc, preElems), UbView(preStage[curr], preElems), DataCopyParams(...))` 把 pre 中转到标量可读区(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `DataCopy(UbView(preCalc, preElems), UbView(preStage[curr], preElems)`);
3. `Duplicate(yCalc, 0.0f, ...)` 清零累加器(Level-0 全窗口形态,读入口 pin 的全 1 掩码,lane 包络同 `vecCount`),随后 `PipeBarrier<PIPE_V>()` 排空上述 V(ub2ub 中转 + 清零)操作(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `Duplicate<float, false>(UbView(yCalc, mergeF32Elems)` 与 `PipeBarrier<PIPE_V>()`);
4. 经 `SetFlag/WaitFlag<HardEvent::V_S>(EVENT_ID4)` 让 V→S 可见(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `SetFlag<HardEvent::V_S>(EVENT_ID4)`/`WaitFlag<HardEvent::V_S>(EVENT_ID4)`),进入 K 行 merge 循环:每行先做 bf16→fp32 升精度(`ConvertInput(UbView(xFp32[xfp], rowF32Elems), UbView(inDtypeArr[curr], residElems)[h * hidden], vecRep)` 直调用,升精度固定 CAST_NONE,repeat 包络,`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `ConvertInput(UbView(xFp32[xfp], rowF32Elems)`),标量核从 `preCalc` 裸解引用(`preCalc[h]`,直接 `__ubuf__` 解引用,绕开 `GetValue` 的 `__inout_pipe__(S)` 隐式按读管道处理;V_S 事件对已把 ub2ub 中转排序)逐个读出 `preH`,对 fp32 残差做 `Axpy(UbView(yCalc, mergeF32Elems), UbView(xFp32[xfp], rowF32Elems), preH, ...)`(Level-0 `isSetMask=false` 读入口 pin 的全窗)累加——`xFp32_0/1` 双槽乒乓使第 h+1 行的 ConvertInput 与第 h 行的 Axpy 在 V 内重叠,K 次累加得 `y`(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `Axpy<float, float, false>(UbView(yCalc, mergeF32Elems), UbView(xFp32[xfp], rowF32Elems)`);
5. merge 循环结束后才 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0+curr)` 释放 `inDtypeArr[curr]` 给下一轮 MTE2——每一行 ConvertInput 都要读它,只能在整行循环后释放(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `release inDtype[curr] for next work's prefetch` 注释处的 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)`);
6. `ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, mergeF32Elems), vecRep)` 直调用(bf16 舍入 round-to-nearest-even,由 helper 按 dtype 选 `CAST_RINT`)把 `yCalc` 转 bf16,MTE3 写 `yRow`(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, mergeF32Elems)` 与 `CopyUbufToGmAligned(GmView(yOut + yRow)`)。

### 流水线同步

`EVENT_ID0/1+curr` 管理 pre+残差载入与 V 计算的交接(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 与 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)`),`EVENT_ID2/3+curr` 管理 y 的 bf16 转换与写出(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, mergeF32Elems)` 与 `CopyUbufToGmAligned(GmView(yOut + yRow)`),`EVENT_ID4` 做 V→S 事件往返让标量核安全读取 `preCalc`(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `SetFlag<HardEvent::V_S>(EVENT_ID4)`/`WaitFlag<HardEvent::V_S>(EVENT_ID4)`)。收尾 wait 与启动 set 一一对应(`csrc/kernels/hc_pre.h` 的 `hc_pre`,关键字 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID3)` 收尾段)。每轮 `curr = 1 - curr` 翻转缓冲。

### 片上缓冲分配与占用汇总(AIV UB)

`hc_pre` 为单 AIV 向量核 kernel,片上缓冲全部在 UB 上:`csrc/kernels/hc_pre.h` 的 `hc_pre`(关键字 `inDtype0` 起的 UB 分配段)自偏移 0 顺序累进排布,残差输入槽按 `UB_BUF_ALIGN_SIZE`(32B)、其余各槽按 64-lane 向量包络向上取整(`outDtype` 按 `calcPad*sizeof(Dtype)`=128B,`xFp32_0/1`/`yCalc` 按 `VECTOR_MAX_BYTESIZE`=256B,pre 标量槽按 256B),防止 `hidden % 64 != 0` 时转换/Axpy 的包络 lane 溢出到相邻槽,末尾 `assert(off <= UB_SIZE)` 防溢出。硬件容量基准(910B/dav C220,NpuArch 2201):UB 取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,C220 侧 196608B = 4KB×48 bank),每个 AIV block 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `Dtype`,仅影响 `xResid`/`yOut`):唯一实例化 `hc_pre_bfloat16_t`(`csrc/kernels/hc_pre_bfloat16_t.cpp`)固定 2B,门控 `pre` 恒为 FP32,故单占用列。典型模型配置取 DeepSeek-V4(`csrc/model.cpp` 的 `XModel::ForwardHcPre` 调用 `_c.hcMult`/`_c.hiddenSize`):hcMult K=4、hidden=4096(dim)、残差/输出 BF16、门控 FP32。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `inDtype0/1` | `(K, hidden)` = (4, 4096) 残差 | Dtype(bf16) | 2(事件 EVENT_ID0/1,MTE2 载入与 V 计算交接) | `ROUND_UP(K*hidden*sizeof(Dtype),32)` = 32768 B | 65536 |
| `outDtype0/1` | `(hidden,)` = (4096,) y 行 | Dtype(bf16) | 2(事件 EVENT_ID2/3,V 转换与 MTE3 写出交接) | `ROUND_UP(hidden*sizeof(Dtype),128)` = 8192 B | 16384 |
| `preStage0/1` | K 个 float(pre 门载入) | float | 2(随 EVENT_ID0/1 载入组) | `ROUND_UP(K*sizeof(float),256)` = 256 B | 512 |
| `preCalc` | K 个 float(ub2ub 中转,标量核读取) | float | 1 | `ROUND_UP(K*sizeof(float),256)` = 256 B | 256 |
| `xFp32_0/1` | `(hidden,)` = (4096,) 残差 fp32 单行 | float | 2(V 内行级乒乓:convert h+1 与 Axpy h 重叠) | `ROUND_UP(hidden*sizeof(float),256)` = 16384 B | 32768 |
| `yCalc` | `(hidden,)` fp32 累加器 | float | 1 | `ROUND_UP(hidden*sizeof(float),256)` = 16384 B | 16384 |
| **合计** | | | | | **131840** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(每 AIV block) | 192 KB | 131840 | 67.1% |

要点:

- UB 是唯一使用的片上存储级,典型配置下占 67.1%(余量 64768 B);K=4、BF16 下总占用 ≈ `32*hidden + 768`(B),`assert(off <= UB_SIZE)` 把 hidden 卡在约 6120 以内——host 侧无对应校验,靠模型配置(hidden=4096)保证;
- `inDtype0/1` 双缓冲(合计 65536 B,占 49.7%)是最大头——`[K, hidden]` 整块残差以 bf16 形态驻留 UB、单 token 全流程不切块;fp32 侧不再整块驻留,`xFp32` 拆成两个 `[hidden]` 单行乒乓槽(合计 32768 B,24.9%),行级转换/累加交替重叠,把整块 fp32 副本(旧布局 65536 B)的占用砍半,也是 hidden=5120 不再溢出 192KB 的原因;
- `preStage`/`preCalc` 的 K=16B 数据各按 `VECTOR_MAX_BYTESIZE` 取整占 256B 槽,合计仅 768 B,是标量核 ub2ub 中转的小代价;
- 容量来源是 kernel 内的 `assert(off <= UB_SIZE)`(`csrc/kernels/hc_pre.h` 的 `hc_pre`);`hidden` 是唯一显著影响占用的运行期参数(本算子对 K 无显式断言,DeepSeek-V4 固定 K=4)。

## AscendC 迁移说明

hc_pre 内核已从 CCE 内联 API 迁移到 AscendC 官方 API,采用**路线 A(保结构换 API)**,与 `add`/`muls`/`cast` 同批样板。

### 迁移方式(`csrc/kernels/hc_pre.h`)

保留原函数骨架、UB 七段布局(0 基字节偏移、in/out/preStage 双缓冲轮转)、手工 set/wait flag 流水编排(含 V→S 的 `EVENT_ID4` 往返与 `EVENT_ID0..3 + curr` 动态 ID)、`HC_PRE_FUNC_DEFINE` 入口宏(导出 stub 签名不变;守卫初始为 `__DAV_C220_VEC__`,后续统一扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构),仅做调用替换:

| 迁移前(CCE) | 迁移后(AscendC) |
|---|---|
| `(__ubuf__ Dtype *)off` 裸指针(含 ping-pong 指针数组) | 仍为裸 `__ubuf__` 指针,每个使用点 `UbView(ptr, elems)` 绑定视图(position 编译期);两元素裸指针数组聚合(`preStage[2]`/`inDtypeArr[2]`/`xFp32[2]`);期间曾改 `LocalTensor` 三参构造,后因数组元素的运行期 position 触发 `--cce-auto-sync` 回归而回退 |
| `__gm__ Dtype *` 指针算术(`xBase`/`yRow`) | GM 形参保持裸 `__gm__` 指针,行寻址 `GmView(ptr + offset)` 使用点视图 |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(raw 指针形态) | 同名张量化共享 helper 直调用(helper 内部按 32B 对齐性分派块计数 `DataCopy` 与字节粒度 `DataCopyPad`;pre(fp32)/x(y,bf16)字节数恒偶,b8 分支不可达) |
| `copy_ubuf_to_ubuf(preCalc, preStage[curr], 0, 1, preBlocks, 0, 0)` | `DataCopy(UbView(preCalc, preElems), UbView(preStage[curr], preElems), DataCopyParams(1, preBlocks, 0, 0))`(底层同一条 `copy_ubuf_to_ubuf` 指令,块参数逐字段相同) |
| `convert_input`(升精度 vconv) | `ConvertInput(UbView(xFp32[xfp], rowF32Elems), UbView(inDtypeArr[curr], residElems)[h*hidden], vecRep)` 直调用(升精度固定 CAST_NONE,dtype 由 LocalTensor 模板参数携带) |
| `vaxpy(yCalc, xFp32[xfp], preH, vecRep, ...)` | `Axpy<float, float, false>(UbView(yCalc, mergeF32Elems), UbView(xFp32[xfp], rowF32Elems), preH, fullMask, vecRep, UnaryRepeatParams(1, 1, 8, 8))`(Level-0 全窗口,lane 包络同 `vecCount`,底层同一条 `vaxpy` 指令) |
| `convert_output`(`vconv_f322bf16r`) | `ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, mergeF32Elems), vecRep)` 直调用(bf16 为 `CAST_RINT`,round-to-nearest-even,由 helper 按 dtype 分派) |
| `vector_dup(yCalc, 0.0f, vecRep, ...)` | `Duplicate<float, false>(yCalc, 0.0f, fullMask, vecRep, ...)`(Level-0 全窗口,lane 包络同 `vecCount`) |
| `preCalc[h]` 标量读 | 裸 `__ubuf__` 指针直接解引用 `preCalc[h]`(绕开 `GetValue` 的 `__inout_pipe__(S)` 隐式按读管道处理;读序由前置 V_S 事件对保证;期间曾走 `GetPhyAddr` 裸解引用,现随裸指针迁移回到直接解引用) |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::...>`(V_MTE2/MTE2_V/V_MTE3/MTE3_V/V_S)、`PipeBarrier<PIPE_V>()`(逐条平移,事件 ID 与编排不变) |
| `set_atomic_none()` | `SetAtomicNone()`;入口 `set_mask_norm`/`set_vector_mask(-1,-1)` 两行按 r11 检视恢复 legacy 形式(紧跟 `SetAtomicNone()`,防前序 kernel 残留掩码模式),并升级为全窗 pin:循环内 `Duplicate`/`Axpy` 以 Level-0 `isSetMask=false` 读该 pin 的寄存器值,`ConvertInput`/`ConvertOutput` 的 Cast 也读它(不再逐调用自发射掩码) |
| `block_idx`/`block_num` | `block_idx`/`block_num`(CANN 现名;期间曾用 `GetBlockIdx()`/`GetBlockNum()`,后随裸指针迁移统一回退,int64 语义不变) |

### 包络计数

原 repeat 型指令(`vaxpy`/`vector_dup`,repeat=`vecRep = DIV_ROUND_UP(hidden, 64)`、全 mask、每 repeat 64 个 fp32 lane)覆盖到 repeat 取整包络;`vconv` 走 `ConvertInput`/`ConvertOutput` 的 repeat 形态(同一包络),`vaxpy`/`vector_dup` 现为 Level-0 全窗口 repeat 形态,覆盖同一 `vecCount = vecRep * calcPad` 包络 lane,尾部 lane 的 UB 残留行为与迁移前一致。GM 写回只写精确 `hidden * sizeof(Dtype)` 字节(DataCopy 块计数或 DataCopyPad 字节粒度),尾部 lane 不外泄,GM 可见结果逐位一致。

### 验证结果(NPU 实测,910B3)

- `tests/kernels/test_hc_pre_sum.py`(直接 launch `hc_pre_bfloat16_t`,7 个直接场景 + 7 个 premix 路径场景):**14/14 全部通过**,与迁移前基线逐场景一致(y 检查 `(1e-2, 1e-2)`:kernel 与 torch 是两条独立 fp32 链,1-ulp 摆动翻转最终 bf16 舍入,口径同 `test_hc_act`);
- `tests/kernels/test_hc_pre.py`(`ForwardHcPre` 宿主链路 e2e,走 `hc_act` `preSum=1` 融合路径,不 launch 本内核):4 个场景 × 5 个检查项 **20/20 全部通过**,与迁移前基线一致。

### 预存在缺陷与行为备注

- 无迁移引入的缺陷。UB 各段偏移经 `ROUND_UP(…, 32)` 后天然 32B 对齐,GM↔UB 搬运无对齐问题;非 32B 整倍数的 pre 载入(hcMult=4 时 16B)由 `DataCopyPad` 字节粒度路径正确处理(与迁移前 `align_b16` 原语一致);
- 调用点已改回 `ConvertInput`/`ConvertOutput`(`kernel_macro.h` 张量化共享 helper)直调:helper 对 float 是空操作,若模板未来实例化 float 等其它 Dtype,升/降精度将不生效——当前唯一实例化 `hc_pre_bfloat16_t`(bf16),无行为差异;
- 老版本 `hc_pre.py`(现 `test_hc_pre.py`)曾因环境性 OOM 重试一次后全过(共享 NPU,非内核问题)。
