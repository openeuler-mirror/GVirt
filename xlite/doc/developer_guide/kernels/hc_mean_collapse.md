# hc_mean_collapse

## 功能概述

GLM-5.3-Flash MHC(Multi-Hyper-Connection)多流均值坍缩算子(无权重版),是 [`hc_pre`](hc_pre.md) 的无权重对应物:GLM-5.3 的 head 没有 `hc_head` 参数,因此对 `hcMult` 路残差流做普通的逐元素均值(而非 `pre` 加权和)。MHC 层输出的残差 `[m, hcMult*hidden]` 由 ConcatCol/ForwardHcPre 沿列方向拼接了 `hcMult` 份 `hidden` 长的流,本算子将其坍缩回一份:

```text
y[m, j] = (1 / hcMult) * Σ_{h=0}^{hcMult-1} x[m, h*hidden + j]
```

累加在 fp32 中完成(与 PyTorch bf16 `.mean()` 内部上转型为 fp32 的行为一致,见 `tests/kernels/test_hc_mean_collapse.py` 的参考实现 `x.view(m, hc_mult, hidden).float().mean(dim=1)`),最后转回输入 dtype。每流缩放因子 `1/hcMult` 被折叠进 Axpy 累加器(迁移前为 vaxpy),无需单独的 Muls 遍。

## 输入输出参数

Python 侧调用:`hc_mean_collapse(rt, input, output, m, hc_mult, hidden)`(`xlite/_C.pyi`),host 侧封装 `XliteOpHcMeanCollapse`(`csrc/op.cpp` 的 `XliteOpHcMeanCollapse`)。`invHcMult` 不出现在 Python 签名中,由 host 计算为 `1.0f / hcMult` 后传入(CCE 不允许 aicore 内做 uint→float 转换)。

kernel 签名(模板 `csrc/kernels/hc_mean_collapse.h` 的 `hc_mean_collapse`,入口宏 `HC_MEAN_COLLAPSE_FUNC_DEFINE` 导出 `hc_mean_collapse_bfloat16_t` / `hc_mean_collapse_float16_t`):

```cpp
hc_mean_collapse_<dtype>(GM_ADDR xResid, GM_ADDR yOut, uint32_t m, uint32_t hcMult, uint32_t hidden, float invHcMult)
```

记 `K = hcMult`、`D = hidden`:

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| xResid(input) | 输入 | `[m, K*D]` | BF16/FP16 | K 路残差流按列拼接;流 h 位于偏移 `h*hidden` |
| yOut(output) | 输出 | `[m, D]` | BF16/FP16 | 均值坍缩结果(非原位,独立输出张量) |
| m | 标量 | - | uint32 | token 数 |
| hcMult | 标量 | - | uint32 | MHC 流数 K |
| hidden | 标量 | - | uint32 | 每流特征维 D,**必须为 64 的倍数**(见下) |
| invHcMult | 标量 | - | float | host 预计算的 `1/hcMult` |

host 侧约束(`csrc/op.cpp` 的 `XliteOpHcMeanCollapse`,fail-closed):

- 维度合法性:`m`/`hcMult`/`hidden` 均不得为 0;`input.shape == [m, hcMult*hidden]`、`output.shape == [m, hidden]`;
- `hidden % 64 != 0` 直接抛错:kernel 内 Dtype→fp32 转换按 64 元素为一个 repeat 单元推进,不处理 hidden 余数,非 64 倍数的 hidden 会写越界 UB 缓冲(支持任意 hidden 需 kernel 侧尾部修复,留作后续);
- **UB 192KB 预算校验**:host 按 kernel 的 UB 分配(inDtype + outDtype + xFp32 + yCalc,各段按 `UB_BUF_ALIGN_SIZE=32B` 向上取整)镜像计算 `ubNeed`(`csrc/op.cpp` 的 `HcMeanUbNeed`),`HcMeanUbNeed(...) + 512 > rt.hw.ubSize`(留 512B 余量;`rt.hw.ubSize` 是 kernel 侧 `UB_SIZE`(`csrc/kernels/kernel_param.h`)的 host 镜像,C220/2201 下同为 192KB)即抛错——kernel 侧 `assert` 在 release 编译下不可靠,故 host 侧 fail-closed 兜底;
- dtype 校验:input/output dtype 必须一致,且仅接受 BF16/FP16(fp32 hidden state 不是受支持的运行配置,kernel 的降精度舍入按 dtype 分叉,无 fp32→fp32 恒等路径);
- dummy runtime 或空张量直接返回;block 数取 `PickMinBlockNum(rt.aivNum, m)`;binding 同步。

## 支持的数据类型

- 模板 `csrc/kernels/hc_mean_collapse.h`(模板参数 Dtype 同时作用于输入与输出)。
- 实例化文件:
    - `csrc/kernels/hc_mean_collapse_bfloat16_t.cpp` → `hc_mean_collapse_bfloat16_t`(BF16);
    - `csrc/kernels/hc_mean_collapse_float16_t.cpp` → `hc_mean_collapse_float16_t`(FP16)。
- 累加类型固定 FP32;无 fp32 输入输出变体。
- kernel 整体用 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫保护,C220 与 C310(A5)向量核均有实现,其余平台编译为空桩(`csrc/kernels/hc_mean_collapse.h` 的 `#else` 分支 `HC_MEAN_COLLAPSE_FUNC_DEFINE`)。

## 实现原理

单 AIV 向量核 kernel,`m` 个 token 按 `process = block_idx; process < m; process += block_num` 网格切分(`csrc/kernels/hc_mean_collapse.h` 的 `hc_mean_collapse`,关键字 `process = block_idx`),每个 token 的整条 `hcMult*hidden` 行一次性驻留 UB,单遍完成载入—转换—累加—写回。UB 四段为裸 `__ubuf__` 指针(0 基字节偏移布局),每个使用点经 `kernel_macro.h` 的 `UbView(ptr, elems)` 绑定 `LocalTensor` 视图(position 保持编译期);GM 形参保持裸 `__gm__` 指针,行寻址经 `GmView(ptr + offset)` 使用点视图。

### 片上缓冲分配与占用汇总(AIV UB)

`csrc/kernels/hc_mean_collapse.h` 的 `hc_mean_collapse`(关键字 `inDtype`/`outDtype`/`xFp32`/`yCalc` 的 UB 分配段)从 UB 偏移 0 依次分配 4 段,每段按 `UB_BUF_ALIGN_SIZE=32B` 向上取整,`assert(off <= UB_SIZE)` 收尾。典型配置取 GLM-5.3-Flash 的 `hcMult=4, hidden=4096`;BF16 与 FP16 的 `sizeof(Dtype)` 均为 2B,占用相同。

**AIV UB(容量 192KB,每 block 一份)**

| 缓冲 | 内容 | shape(每份) | dtype | 乒乓个数 | 单份大小(字节) | 典型配置占用(B) |
|---|---|---|---|---|---|---|
| `inDtype` | 输入残差 | `[hcMult, hidden]` | Dtype(2B) | 1 | `ROUND_UP(hcMult*hidden*2, 32)` | 32768 |
| `outDtype` | 输出行 | `[hidden]` | Dtype(2B) | 1 | `ROUND_UP(hidden*2, 32)` | 8192 |
| `xFp32` | 残差 fp32 影子 | `[hcMult, hidden]` | float | 1 | `ROUND_UP(hcMult*hidden*4, 32)` | 65536 |
| `yCalc` | fp32 累加器 | `[hidden]` | float | 1 | `ROUND_UP(hidden*4, 32)` | 16384 |
| **合计** | | | | | | **122880** |

**占用汇总**(字节数):

| 存储级 | 硬件容量 | BF16/FP16 占用 | 占比 |
|---|---|---|---|
| UB(每 block) | 192 KB | 122880 B | 62.5% |

要点:

- 布局对 `hcMult`/`hidden` 是编译期公式、运行期定长,单缓冲无乒乓,占用不随 `m` 变化;
- `xFp32`(65536 B)与 `inDtype`(32768 B)是占用大头,二者合计 98304 B,占 UB 的 50.0%;
- `hidden % 64 == 0` 由 host 保证;UB 预算由 host `HcMeanUbNeed`(同样按 32B 对齐)在 launch 前 fail-closed 校验;
- kernel 只注册 BF16/FP16,没有 FP32 输入输出变体,故不列 FP32 占用列。

### 计算步骤

每 token 循环体(`csrc/kernels/hc_mean_collapse.h` 的 `hc_mean_collapse`):

1. **MTE2 载入**:逐 h 把 `hcMult` 路残差行从 GM 拷入 `inDtype`(`CopyGmToUbufAligned(UbView(inDtype, residElems)[h * hidden], ...)` 直调用,helper 内部按 32B 对齐性分派,每段 `hidden*sizeof(Dtype)` 字节),`PipeBarrier<PIPE_MTE2>` 后 `SetFlag/WaitFlag<HardEvent::MTE2_V>(EVENT_ID0)` 交接给 V;
2. **Dtype→fp32 转换**:`ConvertInput(UbView(xFp32, residF32Elems)[chunk*calcPad], UbView(inDtype, residElems)[chunk*calcPad], rep)` 直调用分块执行——以 `calcPad = VECTOR_MAX_BYTESIZE / sizeof(float)`(每满向量 fp32 元素数)为单元,`totalRep = hcMult * vecRep`(`vecRep = DIV_ROUND_UP(hidden, calcPad)`)个 repeat 按 `VECTOR_MAX_REPEAT` 上限切 chunk,写入 `xFp32`;
3. **fp32 均值累加**:`Duplicate(UbView(yCalc, mergeF32Elems), 0.0f, ...)` 清零累加器,随后对每路 h 执行 `Axpy(UbView(yCalc, mergeF32Elems), UbView(xFp32, residF32Elems)[h*hidden], invHcMult, ...)`——两者均为 Level-0 全窗口形态(`fullMask` + `vecRep` repeat,读入口 pin 的全 1 掩码寄存器,lane 包络即 `vecRep*calcPad`),即 `yCalc += invHcMult * xFp32[h]`,`1/hcMult` 的缩放被折叠进 Axpy 系数,K 次 Axpy 后 `yCalc` 即均值,无需独立 Muls 遍;
4. **fp32→Dtype 转换与写回**:`ConvertOutput(UbView(outDtype, yElems), UbView(yCalc, mergeF32Elems), vecRep)` 直调用转回 Dtype(舍入模式由 helper 按 dtype 分派:fp16 `CAST_NONE`/bf16 `CAST_RINT`——数值同义均为就近舍入,分派仅因 dav_c220 无 f32→bf16 的 `CAST_NONE` 实现),`SetFlag/WaitFlag<HardEvent::V_MTE3>(EVENT_ID0)` 后 `CopyUbufToGmAligned` 把 `outDtype` 存入 GM 输出行 `yRow`。

### 流水线同步(自排空,免尾排)

采用"每轮 set 紧跟同轮 wait"的自包含同步对(单缓冲非乒乓布局,见 kernel 头注释 `self-contained per-iteration set/wait pairs`),无任何标志跨迭代残留,因此对任意 `m >= 1`(包括 ping-pong 尾排会死锁的 warmup 小 batch)都免挂死,不需要尾排 drain:

- **迭代内两对**:`MTE2→V`(保护 V 读 `inDtype`,在步骤 1 末)与 `V→MTE3`(保护 MTE3 存 `outDtype`,在步骤 4 中);
- **跨迭代两对**(每轮末尾):`MTE3→MTE2` 保护下一轮的 `inDtype` 载入、`MTE3→V` 保护下一轮的 `outDtype` 写入——均等价于"下一轮使用缓冲前等上一轮 MTE3 写出完成"。

## AscendC 迁移说明

2026-11 将 `csrc/kernels/hc_mean_collapse.h` 从 CCE 内联 API 迁移到 AscendC 官方 API,采用**路线 A(保结构换 API)**,与 `add.h`/`muls.h` 同批样板。

### 迁移方式(`csrc/kernels/hc_mean_collapse.h`)

保留原函数骨架、UB 四段布局(字节偏移自 0 累积、段长按 32B 向上取整)、自排空的每轮 set/wait flag 流水编排、双架构守卫(初始 `__DAV_C220_VEC__`,后统一扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__`)与 `HC_MEAN_COLLAPSE_FUNC_DEFINE` 入口宏(导出 stub 签名不变),仅做调用替换:

| 迁移前(CCE) | 迁移后(AscendC) |
|---|---|
| `reinterpret_cast<__ubuf__ T *>(off)` 裸指针 | 仍为裸 `__ubuf__` 指针,每个使用点 `UbView(ptr, elems)` 绑定视图(position 编译期;期间曾改 `LocalTensor` 三参构造,后随 auto-sync 修复回退) |
| `__gm__ Dtype *` 指针算术(`xBase`/`yRow`) | GM 形参保持裸 `__gm__` 指针,行寻址 `GmView(ptr + offset)` 使用点视图 |
| UB 段内子窗口指针算术(`inDtype + h*hidden`、`xFp32 + chunk*calcPad`) | 使用点 `UbView(ptr, elems)[h*hidden]` / `UbView(ptr, elems)[chunk*calcPad]` 元素偏移视图 |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(raw 指针形态) | 同名张量化共享 helper 直调用(helper 内部按 32B 对齐性分派块计数 `DataCopy`/字节粒度 `DataCopyPad`;2 字节源恒偶,`align_b8` 分支不可达) |
| `convert_input`(=`vconv_f162f32`/`vconv_bf162f32`) | `ConvertInput(UbView(xFp32, residF32Elems)[chunk*calcPad], UbView(inDtype, residElems)[chunk*calcPad], rep)` 直调用(升精度无损即 CAST_NONE,dtype 由模板参数区分) |
| `vector_dup(yCalc, 0.0f, vecRep, ...)` | `Duplicate<float, false>(yCalc, 0.0f, fullMask, vecRep, ...)`(Level-0 全窗口,lane 包络同 `vecRep*calcPad`) |
| `vaxpy(yCalc, xFp32 + h*hidden, invHcMult, vecRep, ...)` | `Axpy<float, float, false>(UbView(yCalc, mergeF32Elems), UbView(xFp32, residF32Elems)[h*hidden], invHcMult, fullMask, vecRep, UnaryRepeatParams(1, 1, 8, 8))`(Level-0 全窗口,底层同一条 vaxpy 指令;声明在 `kernel_operator_vec_ternary_scalar_intf.h`) |
| `convert_output`(fp16: 无后缀 `vconv_f322f16`;bf16: `vconv_f322bf16r`) | `ConvertOutput(UbView(outDtype, yElems), UbView(yCalc, mergeF32Elems), vecRep)` 直调用(helper 内部按 dtype 分派舍入模式:fp16 `CAST_NONE`/bf16 `CAST_RINT`——两种模式数值同义,有精度损失的转换 `CAST_NONE` 即按就近舍入(CANN RoundMode 文档),并非"截尾 vs 就近"的数值分叉;分派仅因 dav_c220 无 f32→bf16 的 `CAST_NONE` 指令实现,设备实测统一 CAST_NONE 时 bf16 输出保留残值) |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::...>`、`PipeBarrier<PIPE_X>()`(MTE2→V、V→MTE3、MTE3→MTE2、MTE3→V 四对事件逐条平移,ID 与编排不变) |
| `set_atomic_none()` | `SetAtomicNone()`;`set_mask_norm`/`set_vector_mask(-1,-1)` 两行按 r11 检视恢复 legacy 形式(紧跟 `SetAtomicNone()`,防前序 kernel 残留掩码模式),并作为全窗 pin:循环内 `Duplicate`/`Axpy` 以 Level-0 `isSetMask=false` 读该 pin 的寄存器值(不再逐调用自发射掩码) |

### 行为与数值一致性

- UB 布局逐字节一致:inDtype/outDtype/xFp32/yCalc 四段偏移与段长公式不变,`assert(off <= UB_SIZE)` 保留,典型配置仍占 122880 B/192KB;
- **降精度舍入模式按 dtype 分派**:fp16 记 `CAST_NONE`、bf16 记 `CAST_RINT`——按 CANN RoundMode 文档,有精度损失的转换 `CAST_NONE` 与 `CAST_RINT` 同义(均为就近舍入),并非"截尾 vs 就近"的数值分叉;保留分派仅因 dav_c220 上 f32→bf16 的 `CAST_NONE` 没有指令实现(设备实测:统一 `CAST_NONE` 时 bf16 输出保留残值、恢复 `CAST_RINT` 通过)。该分派现已收口在 `ConvertOutput`(`kernel_macro.h`)内部,本内核调用形态为单条直调;
- 包络计数语义:host 强制 `hidden % 64 == 0`,`vecRep*calcPad == hidden`、`totalRep*calcPad == hcMult*hidden` 精确成立,`ConvertInput`/`ConvertOutput` 的 repeat 包络与 `Duplicate`/`Axpy` 的 Level-0 全窗 repeat 包络在本内核所有合法 shape 下相等,无 cast.h 那类尾部 lane 携带问题;
- 事件 choreography 逐条平移:迭代内 MTE2→V / V→MTE3 与跨迭代 MTE3→MTE2 / MTE3→V 四对 set-wait 的顺序、EVENT_ID0 配对与自排空结构全部保持,免尾排特性不变。

### 验证结果(NPU 实测,910B3)

- `tests/kernels/test_hc_mean_collapse.py`:bf16/fp16 各 4 个计算场景(m∈{1,4,8}×hcMult=4×hidden=4096、m=2×hcMult=2×hidden=128)+ 2 个 host 拒绝场景,**ALL PASS**,与迁移前基线逐场景一致;
- **逐位一致性探针**:固定 seed 下 6 个场景(m=3/hcMult=4/hidden=4096 双 dtype、m=2/hcMult=5/hidden=4096 双 dtype 覆盖 totalRep=320 的 255+65 chunk 余数、m=2/hcMult=2/hidden=128 双 dtype)在迁移前后两套二进制下的输出 **md5 完全一致**(迁移前后两套二进制产物逐位 cmp 无差异)。

### 预存在缺陷

无新增。`hidden % 64 != 0` 由 host fail-closed 拒绝(kernel 不处理尾部),UB 预算由 host `HcMeanUbNeed` 把守,迁移未改变这两条边界的行为。
