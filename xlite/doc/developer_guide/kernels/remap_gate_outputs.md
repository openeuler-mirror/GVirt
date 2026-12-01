# remap_gate_outputs

## 功能概述

EPLB(Expert-Level Load Balancing)场景下,将 `ForwardMoEGate` 产出的门控输出从**逻辑专家列**散列(scatter)到**物理专家列**的融合算子。一次 AIV kernel 启动同时完成两件事:

- **权重散列**:`wOut[t, log2phy[L]] = wIn[t, L]`(BF16/FP32,按字节拷贝,dtype 无关)
- **路由位散列**:若 `rIn` 中位 `(t, L)` 置位,则置位 `rOut` 中 `(t, log2phy[L])`(BIT1 位图,test-set)

`log2phy` 是本 rank 上逻辑→物理槽位的双射,因此散列无冲突。`rOut` 每行在 UB 内先清零再 bit-set(`bitmapSet` 是 OR 语义);`rIn` 的填充行(`[m, M)`)已被 `ForwardMoEGate` 置零,故 `rOut` 填充行自然为零。模型层在 `log2phy` 缺失(非 EPLB)时跳过本算子,零开销。

伪代码:

```text
for t in [0, M):              # 多 block 轮询
    for L in [0, nRoutedExperts):
        wOut[t, log2phy[L]] = wIn[t, L]            # 字节拷贝
        if bit_test(rIn[t], L): bit_set(rOut[t], log2phy[L])
```

## 输入输出参数

Python 侧调用(`xlite/_C.pyi`,`remap_gate_outputs`):

```python
remap_gate_outputs(rt, w_in, r_in, w_out, r_out, log2phy)
```

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpRemapGateOutputs`(以 `PickMinBlockNum(rt.aivNum, M)` 个 block 启动,`elemBytes = XDtypeBit(wIn.dtype) / 8`)。kernel 签名(`csrc/kernels/remap_gate_outputs.cpp` 的 `remap_gate_outputs` 入口):

```cpp
remap_gate_outputs(GM_ADDR wIn, GM_ADDR rIn, GM_ADDR wOut, GM_ADDR rOut,
                   GM_ADDR log2phy, uint32_t M, uint32_t nRoutedExperts,
                   uint32_t totalPhysicalExperts, uint32_t elemBytes)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| wIn | 输入 | `[M, nRoutedExperts]` | bf16 / fp32 | 逻辑门控权重;按 `elemBytes` 字节拷贝,dtype 无关 |
| rIn | 输入 | `[M, ceil(nRoutedExperts/8)]` | BIT1 | 逻辑路由位图(逐 expert 一 bit),padding 行 `[m, M)` 已置零 |
| wOut | 输出 | `[M, totalPhysicalExperts]` | 与 wIn 同 | 物理门控权重;每行在 UB 内先清零再散列 |
| rOut | 输出 | `[M, ceil(totalPhysicalExperts/8)]` | BIT1 | 物理路由位图;每行在 UB 内先清零再 bit-set |
| log2phy | 输入 | `[nRoutedExperts]` | uint32 | 逻辑→物理槽位双射(本 rank) |
| M | — | 标量 | uint32 | token 数(`wIn.shape[0]`) |
| nRoutedExperts | — | 标量 | uint32 | 逻辑专家数(`wIn.shape[1]`) |
| totalPhysicalExperts | — | 标量 | uint32 | 物理专家数(`wOut.shape[1]`) |
| elemBytes | — | 标量 | uint32 | 单个权重元素字节数(host 由 dtype 推断) |

`M == 0 || nRoutedExperts == 0 || totalPhysicalExperts == 0 || elemBytes == 0` 时 kernel 直接返回(`csrc/kernels/remap_gate_outputs.cpp` 的 `remap_gate_outputs_kernel`,关键字 `if (M == 0 || nRoutedExperts == 0`)。

## 支持的数据类型

本算子为单文件 `csrc/kernels/remap_gate_outputs.cpp`(非模板),通过 `elemBytes` 标量对任意元素宽度的 `wIn/wOut` 做字节级拷贝,因此**无 dtype 实例化文件**。host 侧约束(`csrc/op.cpp` 的 `XliteOpRemapGateOutputs`):`wIn`/`wOut` 为 BF16 或 FP32(`XDtypeBit` 推断 `elemBytes`),`rIn`/`rOut` 为 BIT1,`log2phy` 为 uint32。kernel 仅在 `__DAV_C220_VEC__` 下编译,任务类型 `KERNEL_TYPE_MIX_AIV_1_0`(`csrc/kernels/remap_gate_outputs.cpp` 的 `remap_gate_outputs` 入口,关键字 `KERNEL_TYPE_MIX_AIV_1_0`,纯 AIV)。

## 实现原理

### 数据流与并行

核心函数 `remap_gate_outputs_kernel`(`csrc/kernels/remap_gate_outputs.cpp` 的 `remap_gate_outputs_kernel`)。token 维度按 block 轮询切分:`for (t = GetBlockIdx(); t < M; t += GetBlockNum())`,每个 block 独立处理若干 token 行,无块间依赖。每行内串行执行"权重散列 → 路由位散列"两个阶段。

### UB 内存布局

UB 分五段,每段向上取整到 `VECTOR_MAX_BYTESIZE`(256B),使 `Duplicate` 清零(repeat 包络 256B)不会越界写相邻段(与 `permutation.cpp` 同模式):

```text
log2phy | wInRow | wOutRow | rInRow | rOutRow
```

`log2phy` 在循环前由 MTE2 一次性搬入(`nRoutedExperts * 4B`,小),随后 `PipeBarrier<PIPE_ALL>()` 保证落 UB,供 S 管线标量在循环内读取(`csrc/kernels/remap_gate_outputs.cpp` 的 `remap_gate_outputs_kernel`,关键字 `CopyGmToUbufAligned(log2phyUb`、`PipeBarrier<PIPE_ALL>()` 之后的首次)。

### 权重散列

每行:MTE2 搬入 `wInRow`(`wInRowBytes = nRoutedExperts*elemBytes`),`Duplicate` 清零 `wOutRow`(`wOutRowBytes = totalPhysicalExperts*elemBytes`),`PipeBarrier<PIPE_ALL>()` 后由 **S 管线标量**逐 expert 拷贝 `elemBytes` 字节:`dst = wOutRow + phy*elemBytes`、`src = wInRow + L*elemBytes`(`csrc/kernels/remap_gate_outputs.cpp` 的 `remap_gate_outputs_kernel`,关键字 `dst = wOutRow + (uint64_t)phy * elemBytes`、`src = wInRow + (uint64_t)L * elemBytes`)。完成后 `PipeBarrier<PIPE_ALL>()` 再 MTE3 写回 GM。

### 路由位散列

每行:MTE2 搬入 `rInRow`(`ceil(nRoutedExperts/8)` 字节),`Duplicate` 清零 `rOutRow`,`PipeBarrier<PIPE_ALL>()` 后用 `bitmapTest`/`bitmapSet`(按 `uint64_t` 行指针)做 test-set:`if (bitmapTest(rInRow64, L)) bitmapSet(rOutRow64, log2phy[L])`(`csrc/kernels/remap_gate_outputs.cpp` 的 `remap_gate_outputs_kernel`,关键字 `bitmapTest(rInRow64, L)`、`bitmapSet(rOutRow64, log2phyUbuf[L])`)。完成后写回 GM。

### 流水线同步

各 token 阶段以 `PipeBarrier<PIPE_ALL>()` 串行化:MTE2 搬入、V 清零、S 标量散列、MTE3 写回四类管线两两依赖(散列读 wInRow/rInRow、读写 wOutRow/rOutRow),用全屏障保证正确性(比 `SetFlag`/`WaitFlag` 配对更重但实现简单,token 数有限,开销可忽略)。

### 模型层位置

`ForwardMoEGate` 之后、`ForwardMoEDispatch` 之前(`csrc/model.cpp` 的 EPLB 路径):仅当 `log2phy[layer]` 非空时执行,产出 `wPhy`/`rPhy` 供 Dispatch 按物理槽位索引权重;非 EPLB 时直接透传,零开销。

### 片上缓冲分配与占用汇总(AIV UB)

`remap_gate_outputs_kernel`(`csrc/kernels/remap_gate_outputs.cpp`)无 Init,UB 五段就地排布:`log2phy | wInRow | wOutRow | rInRow | rOutRow`,每段按 `VECTOR_MAX_BYTESIZE`(256B)向上取整(垫片按槽位字节计),使 `Duplicate` 清零的 repeat 包络(256B 整倍数)不越界写相邻段(与 `permutation.cpp` 同模式)。dtype 记法:kernel 按 `elemBytes`(host 侧由 dtype 推断,BF16=2、FP32=4)做字节级拷贝,五段布局公式相同、仅 `wInRow`/`wOutRow` 两段随 elemBytes 缩放,给 BF16/FP32 两列占用。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`)。典型模型配置:GLM-5.x 类 EPLB,nRoutedExperts=160、numRedundantExperts=32(totalPhysicalExperts=192)、BF16 权重;FP32 列同取 160/192 配置,占用差异仅来自 elemBytes。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | BF16 占用(B) | FP32 占用(B) |
|---|---|---|---|---|---|---|
| `log2phyUbuf` | nRoutedExperts | uint32 | 1(串行,PIPE_ALL 全屏障) | `ROUND_UP(nRoutedExperts*4, VECTOR_MAX_BYTESIZE)` B | 768 | 768 |
| `wInRow` | nRoutedExperts×elemBytes 字节 | uint8(字节视角) | 1(串行,PIPE_ALL 全屏障) | `ROUND_UP(nRoutedExperts*elemBytes, VECTOR_MAX_BYTESIZE)` B | 512 | 768 |
| `wOutRow` | totalPhysicalExperts×elemBytes 字节 | uint8(字节视角) | 1(串行,PIPE_ALL 全屏障) | `ROUND_UP(totalPhysicalExperts*elemBytes, VECTOR_MAX_BYTESIZE)` B | 512 | 768 |
| `rInRow` | DIV_ROUND_UP(nRoutedExperts, 8) 字节 | uint8(BIT1 行) | 1(串行,PIPE_ALL 全屏障) | `ROUND_UP(DIV_ROUND_UP(nRoutedExperts, 8), VECTOR_MAX_BYTESIZE)` B | 256 | 256 |
| `rOutRow` | DIV_ROUND_UP(totalPhysicalExperts, 8) 字节 | uint8(BIT1 行) | 1(串行,PIPE_ALL 全屏障) | `ROUND_UP(DIV_ROUND_UP(totalPhysicalExperts, 8), VECTOR_MAX_BYTESIZE)` B | 256 | 256 |
| **合计** | | | | | **2304** | **2816** |

**占用汇总**(字节数):

| 存储级 | 硬件容量 | BF16 占用 | 占比 | FP32 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 block) | 192 KB | 2304 B | 1.2% | 2816 B | 1.4% |

要点:

- 行级缓冲,占用仅约 1%——token 维按 block 轮询逐行处理,UB 只需容下一行权重、一行位图与 `log2phy` 映射表,容量完全不是瓶颈;
- `log2phyUbuf`+`wInRow`+`wOutRow` 三段合计 1792 B(BF16),约占 78%,是占用大头,随专家数线性增长,典型 160/192 规模远低于上限;
- 无 assert;唯一的"额外"开销是每段 256B 槽位垫片(`rInRow` 实际 20 字节按 256 字节槽位计),这是 `Duplicate` 清零不越界的实现代价(见上文 UB 内存布局段)。

## AscendC 迁移说明(路线 A:保结构换 API)

内核已从 CCE 内联 API 迁移到 AscendC 官方 API,函数骨架、UB 五段布局(偏移与 256B 对齐)、`PipeBarrier<PIPE_ALL>` 事件编排、入口签名(`extern "C" remap_gate_outputs`,launch stub `aclrtlaunch_remap_gate_outputs`)、`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)` 与 `__DAV_C220_VEC__` 守卫全部保留,数值逐位一致(迁移前后对同一输入的输出位级相同)。

主要替换(`csrc/kernels/remap_gate_outputs.cpp`):

| CCE(迁移前) | AscendC(迁移后) |
|---|---|
| `set_atomic_none()` + `set_mask_norm`/`set_vector_mask` | `SetAtomicNone()` + `set_mask_norm()` + `set_vector_mask((uint64_t)-1,(uint64_t)-1)`(原样保留) |
| `block_num` / `block_idx`(变量形态) | `GetBlockNum()` / `GetBlockIdx()` |
| `pipe_barrier(PIPE_ALL)` | `PipeBarrier<PIPE_ALL>()`(逐条平移,循环外 1 处 + 循环内 6 处) |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(kernel_macro.h 共享 helper,按字节对齐三路派发 `copy_gm_to_ubuf`/`_align_b16`/`_align_b8`,裸指针签名) | 同名共享 helper 直调(张量签名,`kernel_macro.h`),调用点传 `LocalTensor<uint8_t>`/`GlobalTensor<uint8_t>` 子视图:32B 整倍数走元素计数 `DataCopy`(uint8 计数=字节数,硬件落回与原 helper 对齐分支同一条块搬运原语),否则 `DataCopyPad` + `DataCopyExtParams(1, byteSize, 0, 0, 0)`(uint32 blockLen 字节单位,匹配原 align 原语的 uint32 lenBurst);GM→UB 方向第 4 参显式传全零 `DataCopyPadExtParams<uint8_t>()`(等价原 helper 的全零 pad 实参) |
| `vector_dup((__ubuf__ uint32_t *)row, 0, DIV_ROUND_UP(rowBytes, 256), 1, 1, 8, 1)`(repeat 粒度覆盖) | `Duplicate(rowZeroUb, (uint32_t)0, (int32_t)count)`,`count = DIV_ROUND_UP(rowBytes, 256) × (256/4)` 个 uint32 元素——repeat × 256B ≡ count × 4B,同一取整段包络,逐位一致 |
| `(__gm__ uint8_t *)wIn + (uint64_t)t * wInRowBytes` 指针算术 | `GlobalTensor<uint8_t>` 入口 `SetGlobalBuffer` 一次 + `gm[t * rowBytes]` 字节偏移视图(`operator[]` 收 uint64) |

绑定方式:

- 五段 UB 全部"同址双绑定":裸 `__ubuf__` 指针(`log2phyUbuf`/`wInRow`/`wOutRow`/`rInRow`/`rOutRow`,由 `(uintptr_t)addr` 整型转换)承载 S 管线标量访问(log2phy 读取、逐 expert 字节散列、`bitmapTest`/`bitmapSet`),`LocalTensor<uint8_t>`(三参构造 `(TPosition::VECCALC, addr, size)`,addr 取自 `log2phyAddr(=0)+段偏移`)承载 MTE 搬运;`wOutRow`/`rOutRow` 另绑同地址 `LocalTensor<uint32_t>` 供 `Duplicate`——与 unpermutation/reorder_moe 同款;
- UB 布局逐字节不变,`LocalTensor` 的 `dataLen` 取各段取整后的字节容量(uint32 视图则为元素数)。

预存在缺陷备案(迁移不修,行为在可达 shape 上一致):

- 原 `vector_dup` 的 repeat 形参是 `uint8_t`,行字节数 > 65280(fp32 物理专家数 > 16320)时会截断、清零不足;AscendC `Duplicate` 的 count 按 uint32 算术展开,不截断。可达规模(现实专家数 ≤ 千级,行字节数 ≤ 数 KB)下两者逐位一致;超过 65280 字节的 shape 现实中不可达(log2phy 表本身即需 64KB UB),不构成行为差异。
- GM 侧行地址按 `t × rInRowBytes` 定址,奇数行字节数(如 ceil(33/8)=5)会给出奇数 GM 地址——`DataCopyPad` 的 b8 路径(原 helper `_align_b8` 同款)支持任意字节对齐,与迁移前一致。

验证(NPU):直接驱动 `xlite._C.remap_gate_outputs` 的 6 场景探针(GLM 典型 160/192 bf16、非对齐 157/191 fp32、奇数字节行 33/47 fp16、最小 1/1、多 repeat 256/288、大 M identity 64/64 fp32)对 torch 参考全部逐位一致,且与迁移前基线输出位级相同;`tests/kernels/test_gdn_prefill_paged.py` 全 21+13 场景 PASS(注意:该测试走 GDN prefill 管线,不触达本内核,仅作构建健康检查——本内核当前无入库的 kernel 级测试)。
