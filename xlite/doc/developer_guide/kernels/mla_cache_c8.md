# mla_cache_c8

## 功能概述

将归一化后的 latent KV 和 RoPE 后的 PE 写入独立的 SFA-C8 分页缓存。latent 每 128 维动态量化一次，PE 保留 BF16，scale 单独保存为 FP32。

latent 和 PE 维度分别为 `D`、`R`，每个 token 的有效数据总量为 `D + 2R + 4(D/128)` 字节，分开存放：

| 缓存 | 每 token 内容 |
|---|---|
| cache | `D` 个 INT8 latent 元素 |
| pe_cache | `R` 个 BF16 PE 元素 |
| k_scale_cache | `D/128` 个 FP32 scale |

## 输入输出参数

```python
mla_cache_c8(rt, latent, pe, slot_mapping, cache, pe_cache, k_scale_cache)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| latent | 输入 | `[T, D]` | BF16 | RMSNorm 后的 latent KV |
| pe | 输入 | `[T, R]` | BF16 | RoPE 后的 PE，实部和虚部分半存放 |
| slot_mapping | 输入 | `[T]` | INT32 | 物理块号 × block size + 块内位置；`-1` 跳过 |
| cache | 输出 | `[numBlocks, blockSize, 1, D]` | INT8 | latent，未选中的 slot 不变 |
| pe_cache | 输出 | `[numBlocks, blockSize, 1, R]` | BF16 | PE，与 latent 使用相同 slot |
| k_scale_cache | 输出 | `[numBlocks, blockSize, 1, D/128]` | FP32 | 分组 scale，与 latent 使用相同 slot |
| tokens | kernel 标量 | — | uint32_t | 本次 token 数，由 `latent.shape[0]` 得到 |
| latentDim / ropeDim | kernel 标量 | — | uint32_t | 由 `latent.shape[1]`、`pe.shape[1]` 得到 |

`D` 为正且是 128 的整数倍，`R` 为正且 BF16 字节按 32 字节对齐；缓冲区须能放入 UB。输入和缓存连续存放；调用方保证有效 slot 不重复且在缓存范围内。输入不会被修改。host 侧校验 latent/pe 均为 2D、行数一致且 `slotMapping` 条目数等于 T，T=0 时直接返回（`csrc/op.cpp` 的 `XliteOpMlaCacheC8`）；launch 前另按钉死的容量包络（`MLA_CACHE_C8_MAX_LATENT_DIM` / `MLA_C8_MAX_ROPE_DIM`，见下文容量契约）对 `(D, R)` 做越界 fail fast（issue #46）。

## 支持的数据类型

输入 BF16，latent 缓存 INT8，PE 缓存 BF16，scale 缓存 FP32。实例化入口为 `csrc/kernels/mla_cache_c8_bfloat16_t.cpp`，host 入口为 `XliteOpMlaCacheC8`。

## 实现原理

每个 AIV 任务处理一个完整 token，MTE2 分别搬入 `D` 维 latent 和 `R` 维 PE。latent 整行转换到 FP32 后，分为 `D/128` 个组，逐组计算绝对值和组内最大值，再缩放：

```text
amax = max(abs(x))
scale = amax * FP32(1/127)
factor = FP32(1/amax) * 127
q = round(x * factor)
```

以上为 dav_c220 形态（`mla_cache_c8_quant` 的 `#else` 分支，与发布版 `npu_dynamic_block_quant` 参考逐位一致：scale 在 S 管线按 `amax * fl(1/127)` 标量写入，factor 经 1-lane 向量 `Div`（1/amax）+ `Muls`（×127）链计算——参考侧与 vdiv 舍入逐位一致，C++ 标量除法做不到）。dav_c310 走 arch35 主线公式（`mla_cache_c8_quant` 内 `#if __NPU_ARCH__ == 3510` 分支）：`scale = amax / 127`、`q = round(x / scale)`，两步均用向量 `Div` 真除法（scale 为 1-lane `Div`，q 为按存回 scale 广播后的整组 `Div`）——A5 参考侧已改用该公式，乘倒数形态与其存在 1 ULP 级分歧（约 1/16 的块上 scale 差 1 ULP），会被逐字节断言抓住。

除法、乘法和舍入保持分步执行；全零组写 `q=0, scale=0`。各组缩放完成后，整行采用 FP32→FP16(ODD)→INT8(RINT) 两段转换，避免 FP16 中间舍入改变量化值。量化值饱和到 INT8 范围。

UB 使用两套缓冲，`512/64` 配置下每核共 12 KiB，每套保存一个 token 的输入、连续排列的 K/PE/scale 输出暂存区、整行 FP32 数据和 FP16 转换缓冲，以及单组计算临时区。每个有效 token 切换一次 `eid`，在同一套缓冲内完成搬入、量化和写回；无效 slot 直接跳过。MTE3→MTE2→V 保证旧输出写回后才搬入并计算新输入，V→S 读取归约结果；scale 经 S→V 同步后，与量化结果一起由 V→MTE3 保证写回就绪。

K 和 PE 使用连续 DMA；scale 行可能不足 32 字节，使用按字节长度的 DMA。组内计算使用向量指令，外层循环分配 token，内层循环逐组独立量化。

`XliteOpMlaPrepare` 在 SFA-C8 模式使用融合内核，复用本文件中的 `mla_cache_c8_quant` 分组量化（helper 已 AscendC 化，`LocalTensor<float>` 张量形参，见文末迁移说明）；RMSNorm 仍使用模型的 `normEps`。读取端见 [gather_sparse_kv_cache](gather_sparse_kv_cache.md)。

### 片上缓冲分配与占用汇总(AIV UB)

`mla_cache_c8`(`csrc/kernels/mla_cache_c8.h` 的 `mla_cache_c8`)为纯 AIV kernel,在函数入口自 UB 偏移 0 为两套 token 级乒乓缓冲顺序累进偏移:各段以 `__ubuf__` 裸指针数组成员保存(`inputs`/`packed`/`peBuf`/`xBuf`/`tmpBuf`/`amaxBufs`/`factorBufs`/`halfBuf`/`scale`),使用点经 `UbView`(kernel_macro.h)钉住常量 position 的 `LocalTensor` 视图——成员 tensor 对象或运行期下标的 tensor 数组会把 position 洗成运行期值、激活 auto-sync(e8d9b82f);`packed` 行内部 `peBuf`/`scale` 按槽位字节偏移绑定(`scale` 槽经 `UbView(scale[eid], groupNum)[group]` 切片寻址),`mla_cache_c8_quant` 仍为 `LocalTensor<float>` 张量形参、调用方传 UbView 视图。每套依次排布搬入行(`inputs`)、K/PE/scale 连续打包行(`packed`)、整行 fp32 数据(`xBuf`)、单组计算临时(`tmpBuf`/`amaxBufs`/`factorBufs`)与 fp16 中转行(`halfBuf`),每套末尾按 `UB_BANKGROUP_ROW_SIZE=512B` 行对齐垫片推进,尾部 `assert(off <= UB_SIZE)` 收口。硬件容量:AIV UB 预算取 `UB_SIZE`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,C220 为 192KB/4KB×48 bank,C310/3510 为 248KB 可用;下表按约束侧 C220 的 192KB 计),每核一份。

dtype 记法:仅 BF16 单路径(`csrc/kernels/mla_cache_c8_bfloat16_t.cpp`),`Dtype=bfloat16_t`(2B),latent INT8 / PE BF16 / scale FP32 由 `packed` 行内混排。典型配置取 `tests/kernels/test_mla_cache_c8.py` 的默认 `latentDim=512、ropeDim=64`(即模型 latent 档 `D=512、R=64`),`groupSize=128、groupNum=D/128=4`,每 token 打包行 `cacheBytes=D+2R+4×groupNum=656` B。

| 变量 | shape(每套) | dtype | 乒乓套数 | 单套大小 | 占用(B) |
|---|---|---|---|---|---|
| `inputs` | `(latentDim,)`=(512,) | Dtype | 2(事件0/1) | `ROUND_UP(latentDim*sizeof(Dtype),256)` | 2048 |
| `packed` | 656 B 混合行(INT8 latent&#124;BF16 PE&#124;FP32 scale) | int8 视图 | 2(事件0/1) | `ROUND_UP(cacheBytes,256)` | 1536 |
| `xBuf` | `(latentDim,)` | float | 2 | `ROUND_UP(latentDim*sizeof(float),32)` | 4096 |
| `tmpBuf` | `(groupSize,)`=(128,) | float | 2 | `ROUND_UP(groupSize*sizeof(float),32)` | 1024 |
| `amaxBufs` | 1 个 256B repeat | float | 2 | `VECTOR_REPEAT_BYTESIZE` | 512 |
| `factorBufs` | 1 个 256B repeat | float | 2 | `VECTOR_REPEAT_BYTESIZE` | 512 |
| `halfBuf` | `(latentDim,)` | half | 2 | `ROUND_UP(latentDim*sizeof(half),32)` | 2048 |
| 套间 512B 行对齐垫片 | — | — | 2 | 各 256 B | 512 |
| **合计** | | | | | **12288** |

**占用汇总**(vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(每核) | 192 KB | 12288 | 6.25% |

要点:

- 两套乒乓各 5888 B(未对齐),加 2×256 B 行对齐垫片共 12288 B(恰 12 KiB,与上文「每核共 12 KiB」一致),仅占 UB 6.3%,非常宽裕;
- 大头是整行 fp32 暂存 `xBuf`(每套 2048 B)与搬入/打包行 `inputs`/`packed`(每套 1024/768 B);latentDim 增大时线性部分约 18 B/维(`inputs`/`packed`/`xBuf`/`halfBuf` 两套共 2×(2+1+4+2) B);
- 容量来源:kernel 内 `assert(off <= UB_SIZE)`(`csrc/kernels/mla_cache_c8.h` 的 `mla_cache_c8`);host 侧 `XliteOpMlaCacheC8`(`csrc/op.cpp` 的 `XliteOpMlaCacheC8`)校验 `latentDim%128==0`、`ropeDim*sizeof(Dtype)` 按 32B 对齐,并在 launch 前按容量包络常量（`MLA_CACHE_C8_MAX_LATENT_DIM` / `MLA_C8_MAX_ROPE_DIM`，`csrc/kernels/kernel_param.h`）对 `(latentDim, ropeDim)` 做越界 fail fast(issue #46);
- **UB 容量契约改为编译期钉死的矩形包络（issue #46）**：kernel 的 `assert(off <= UB_SIZE)` 在 release（NDEBUG）构建下为空操作，超大 `(latentDim, ropeDim)` 的 UB 溢出原本只能落硬件报错兜底。现支持面钉死为 `csrc/kernels/kernel_param.h` 的 `MLA_CACHE_C8_MAX_LATENT_DIM`（10624）/ `MLA_C8_MAX_ROPE_DIM`（256）：`csrc/kernels/mla_cache_c8.h` 的 static_assert 在编译期按上表逐段复算包络角落 `(10624, 256)` 的布局（195584B ≤ 196608B，随架构各验一次、C220 的 192KB UB 为约束侧），host 侧 `XliteOpMlaCacheC8`（`csrc/op.cpp`）只对两常量做简单的逐维越界判断、与算子布局零耦合，报错含钉住的上限与 issue #46 指引。两维独立设界（矩形）而非联合字节预算是解耦的代价：`ropeDim=64` 下逐字节布局最宽可到 10752（恰顶满 196608B），包络改按 `ropeDim≤256` 的角落取 10624。契约用例见 `tests/kernels/test_mla_cache_c8.py` 的 UB 容量段。

## AscendC 迁移说明(路线 A:保结构换 API)

`csrc/kernels/mla_cache_c8.h` 已由 CCE 内联 API 迁移到 AscendC 官方 API:保留原函数骨架、UB 字节偏移布局(0 基窗口,占用表不变)、`SetFlag`/`WaitFlag` 手工流水编排、`MLA_CACHE_C8_FUNC_DEFINE` 入口宏(`#else` 空桩不变,launch stub `aclrtlaunch_mla_cache_c8_bfloat16_t` 签名不变),只逐条替换 CCE 调用;迁移时守卫为 `__DAV_C220_VEC__`,现扩展为 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构形式。本算子特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| 共享 helper `mla_cache_c8_quant` 形参签名 | `LocalTensor<float>` 张量形参(内部 kernel_macro `ReduceMax` 调用点经 `GetPhyAddr` 走裸指针重载;调用方 mla_cache_c8/mla_prepare_c8 以 `UbView` 视图直调,scale 槽经 `UbView(scale[eid], groupNum)[group]` 切片寻址) |
| kernel_macro.h 树归约 `ReduceMax` | 双签名(裸指针 + `LocalTensor` 视图),本内核经 `GetPhyAddr` 走裸指针重载(跨 repeat 树归约与 AscendC 高层归约不等价;该 helper 自管 mask 且出口恢复全掩码) |
| 1-lane 标量链(`SetMask(1)` + repeat-1 + 末尾掩码恢复) | `SetMask(1)` 钉一次 lane-0 窗口,`Duplicate`/`Div`/`Muls` 以 Level-0 `isSetMask=false` 读窗口(仅 lane 0 参与,与原位掩码语义一致),链尾 `ResetMask` 恢复全位掩码 |
| `vabs` / `vmuls` fp32 全宽调用 | Level-0 `Abs`/`Muls`(`isSetMask=false`,读入口钉住的全位掩码),repeat 包络 = groupSize(groupSize=128 恒整除,包络=精确) |
| UB 标量读/写 `*amaxBuf` / `*scale` / `*factorBuf` | 读改为 `GetPhyAddr` 裸 `__ubuf__` 解引用(Raw UB deref:`GetValue` 的 `__inout_pipe__(S)` 附加每次读取的隐式管线处理,V_S 配对已定序,零开销直读);`scale` 的 `SetValue` 写保留 |
| `ConvertInput`(BF16→FP32 升精度 vconv) | `Cast(..., RoundMode::CAST_NONE, repeat 包络 = latentDim)`(升精度仅支持 NONE;latentDim/64 恰整除,包络=精确;`isSetMask=false` 读入口全位掩码) |
| `vconv_f322f16o` / `vconv_f162s8r` | `Cast(..., CAST_ODD, repeat 包络)` / `Cast(LocalTensor<int8_t>, ..., CAST_RINT, repeat 包络)`(`isSetMask=false` 读入口全位掩码;dav_c220 实现直落同名原语,stride 与原调用一致) |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(K/PE 路径) | count 形态 `DataCopy`:host 已强制 `latentDim%128==0` 与 `ropeDim*sizeof(Dtype)` 按 32B 对齐,原分派恒走块计数路径,count 形态与其逐字节等价 |
| scale 写回(<32B 字节粒度,原 `align_b16` 原语) | `DataCopyPad(..., DataCopyExtParams(1, groupNum*sizeof(float), 0, 0, 0))`(blockLen 为字节语义;`packed+scaleOffset` 恒偶数地址,满足 b16 的 2B 对齐) |
| 全局 `set_atomic_none` + `set_mask_norm` + `set_vector_mask` 初始化 | `SetAtomicNone()` 后 `set_mask_norm()` + `set_vector_mask((uint64_t)-1, (uint64_t)-1)` 两行 legacy 内建钉住入口全位掩码(供 Level-0 `isSetMask=false` 调用与 kernel_macro `ReduceMax` 读取;`ReduceMax` 自管窗口且出口恢复全掩码) |
| GM 标量读 `((__gm__ int32_t *)slots)[row]` | 保持 `__gm__` 裸指针成员 + 下标直读 `slotsGm[row]`(免 `GetValue` 的隐式 pipe 处理) |
| UB 乒乓窗口(`__ubuf__` 裸指针算术) | 保持 `__ubuf__` 裸指针数组成员,使用点 `UbView(ptr, numel)` 钉常量 position 视图(布局逐字节一致;成员 tensor 对象会洗掉编译期 position、激活 auto-sync,e8d9b82f) |
| `GetBlockIdx()` / `GetBlockNum()` | CANN 内建 `block_idx` / `block_num`(int64_t,语义不变) |

计数语义:本内核全部 repeat 形参被 64/128 整除(host 强制 `latentDim%128==0`,groupSize=128 常量),repeat 包络恒等于精确元素数,不存在"块取整写回依赖包络刷新尾 lane"的场景;向量调用现为 Level-0 `isSetMask=false`(读入口钉住的全位掩码,1-lane 链读钉住的 lane-0 窗口),语义与原 count 形态逐 lane 一致;写回路径恒为字节精确(块计数 `DataCopy` 或 `DataCopyPad` 精确字节),迁移前后 GM 字节逐位一致。

验证:`tests/kernels/test_mla_cache_c8.py` 全部 24 个 pytest 场景(14 处直达 `mla_cache_c8` 写路径 + 10 处经 `mla_prepare` 融合内核触达共享 `mla_cache_c8_quant`,`latent/rope dim` 变体同时覆盖两路;另含 4 个 host 侧容量契约拒绝用例,`test_write_ub_rejected`×2 + `test_prepare_ub_rejected`×2)迁移前基线与迁移后均 PASS(NPU 实测,基线/迁移后二进制分别构建;日志 `agent_log_scripts/ascendc_migration/mla_cache_c8/test_baseline.log` / `test_after.log`,两份日志逐行一致);d93a39cf arch35 公式对齐后 A5(dav_c310)与 910B 均全场景 PASS。

### 预存在特性(迁移前后行为一致,未顺手修,备案)

- `mla_cache_c8_quant` 的 vabs/vmuls 包络按 `groupSize/64` 向下取整:groupSize 非 64 整倍时余数 lane 不参与计算(现两处调用方均传常量 128,不可达);
- `mla_prepare_c8.h`(迁移时仍 CCE,现已 AscendC 化)与本内核共用 `mla_cache_c8_quant`:helper 内部 AscendC 化对两条调用路径同步生效,`mla_prepare` 侧 9 个场景已随上表验证一并回归通过。
