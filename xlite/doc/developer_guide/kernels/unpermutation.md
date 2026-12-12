# unpermutation

## 功能概述

MoE token 逆重排（unpermutation）：把按专家分组排序的计算结果 `input` 按路由位图和门控权重还原为按 token 排列的输出，即对每个 token 做 `output[t, :] = Σ_e w[t, e] * input[start[e] + j(e,t), :]`（e 取 token t 命中的专家）。与 `permutation` 配对，实现 MoE experts 计算后的 combine。

内核已从 CCE 内联 API 迁移到 AscendC 官方 API（路线 A，保结构换 API）：`copy_gm_to_ubuf`/`copy_ubuf_to_gm`（`__set_dmi_config` 打包形态）改为 `DataCopy` + `DataCopyParams`（字段值与原 dmi config 一一对应），`vconv_bf162f32`/`vconv_f322bf16r` 改为 `Cast`（CAST_NONE/CAST_RINT），`vmuls`/`vadd` 改为 `Muls`/`Add`，`vector_dup` 改为 `Duplicate`，`set_flag`/`wait_flag` 改为 `SetFlag`/`WaitFlag<HardEvent::...>`，`pipe_barrier(PIPE_ALL)` 改为 `PipeBarrier<PIPE_ALL>()`；入口 `set_mask_norm`/`set_vector_mask` 全局掩码初始化保留（紧跟 `SetAtomicNone()`，legacy 内建形式）。数值逐位一致。迁移后的后续变更（不影响迁移结论）：DAV 编译守卫扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构形态；行内向量算子换为入口钉满窗的 Level-0 `isSetMask=false` repeat 形态（见下文实现原理）；存储形态回归「裸指针 + 使用点视图」（19b2cad0，kernel-scalar-optimization 纪律）：UB/GM 基址一律为裸 `__ubuf__`/`__gm__` 指针成员，`DataCopy`/`Cast` 等张量接口的调用点以 `UbView`/`GmView`（`kernel_macro.h`）现取视图、GM 标量读取一律裸解引用（81aca0bf 清除迁移遗留的 `GetValue` 标量残留），张量位置保持编译期常量、避免 `--cce-auto-sync` 包裹与额外标量流指令（同迁移同时恢复了函数体的内联）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| input (in) | 输入 | [max_expert_sorted, dim] | bfloat16 | 按专家分组排序的 experts 输出（permutation 的 output）。host 侧传 `in.shape[1]` 作 dim（`csrc/op.cpp` 的 `XliteOpUnpermutation`，关键字 `in.shape[1]`）；元素大小硬编码为 `sizeof(bfloat16_t)`（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `dim * sizeof(bfloat16_t)`） |
| routing_map (routing) | 输入 | [num_tokens, n_routed_experts] 位图（BIT1，每行 n_routed_experts/8 字节） | uint8 位图 | 与 permutation 相同的路由位图 |
| weights_map (weights) | 输入 | [num_tokens, n_routed_experts] | bfloat16 或 float | 门控权重 w[t, e]；host 侧传 `weights.shape[1]` 作 n_routed_experts。bfloat16 变体要求 weights 为 BF16（`csrc/op.cpp` 的 `XliteOpUnpermutation`，关键字 `EachXDtype(BF16, in, out, weights)`）；float 变体用于 in/out 为 BF16 而 weights 为 FP32 的组合（`csrc/op.cpp` 的 `XliteOpUnpermutation`，关键字 `weights.dtype == FP32`），此时权重直接从 GM 按裸指针标量读取 |
| output (out) | 输出 | [num_tokens, dim] | bfloat16 | 还原并加权求和后的 token；host 侧传 `out.shape[0]` 作 n_tokens |
| unp_idx | 输入 | [n_routed_experts, num_tokens+1] | int32 | permutation 写出的索引：`[e, t]` 为 token t 在专家 e 段内的行号 j，最后一列 starts[e] 为专家 e 段起始行号（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，`startsGm` 绑定 `unp_idx + n_routed_experts * n_tokens * sizeof(uint32_t)` 处） |
| experts_start_idx / experts_end_idx | 标量 | - | uint32 | 本卡负责的专家区间 [start, end) |

Python 调用方式（`tests/kernels/test_permutation.py` 中 `unpermutation(runtime, experts_sorted, routing_xlite, weights, start, end, token_sorted, unp_idx)` 调用）。

## 支持的数据类型

| dtype 变体 | 实例化文件 | kernel 符号 | host 侧 dtype 条件（`csrc/op.cpp` 的 `XliteOpUnpermutation`，关键字 `EachXDtype`、`weights.dtype == FP32`） |
|------|-----------|-------------|------|
| bfloat16_t | `csrc/kernels/unpermutation_bfloat16_t.cpp` | `unpermutation_bfloat16_t` | in/out/weights 均为 BF16 |
| float | `csrc/kernels/unpermutation_float.cpp` | `unpermutation_float` | in/out 为 BF16，weights 为 FP32（权重从 GM 按 float 标量读取） |

模板定义在 `csrc/kernels/unpermutation.h`；两个变体中 input/output 数据通路均按 bfloat16 搬运（`sizeof(bfloat16_t)` 硬编码，`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `dim * sizeof(bfloat16_t)`），差异仅在权重的读取与换精度路径（`if constexpr (std::is_same<Dtype, bfloat16_t>::value)` 分支）。支持 `__DAV_C220_VEC__` 与 `__DAV_C310_VEC__` 两个向量核通道（C220 与 C310/A5 均有实现，其余架构下宏导出空实现，`csrc/kernels/unpermutation.h` 的 `UNPERMUTATION_FUNC_DEFINE` 宏 `#else` 分支）。

`tests/kernels/test_permutation.py` 对 160/256/384 experts 分别覆盖 bfloat16_t（weights 为 BF16）与 float（weights 为 FP32）变体，均与同一参考实现比较。

## 实现原理

### 数据流（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `for (curr_token = block_idx`）

token 维多 block 并行：`for (curr_token = block_idx; curr_token < n_tokens; curr_token += block_num)`（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `for (curr_token = block_idx`；`block_idx`/`block_num` 为裸块几何内建变量）。每个 token：

1. 从 GM 搬入该 token 的 routing 位图行（`routing`，n_routed_experts/8 字节，`DataCopy(UbView(routing, routingElems), GmView(routingMapGm + curr_token*n_routed_experts/8), routingParams)`）；bfloat16 变体同时搬入 `weights_map[curr_token, :]` 整行（n_routed_experts 个 bf16，`DataCopy(UbView(wBf16, wBf16Elems), GmView(...), weightsParams)`）。位图行 GM 侧地址按 token 行推进（`curr_token * n_routed_experts / 8` 字节），行宽非 32B 整倍数时 GM 源地址仅 2/4B 对齐——MTE 对 GM 侧宽容，预存在行为，迁移前后一致；
2. bfloat16 变体用 `Cast<float, bfloat16_t, false>(UbView(wFloat, wFloatElems), UbView(wBf16, wBf16Elems), RoundMode::CAST_NONE, fullMask, wCastRepeat, ...)` 把权重整行转成 FP32 存 UB（`wFloat`），之后按专家标量读取——裸 `__ubuf__` 指针直接解引用 `wFloat[i]`（`GetValue` 的 `__inout_pipe__("S")` 会引入与显式 V_S 事件对重复的隐式管道依赖，裸解引用只保留显式同步；该读由 `Cast` 之后的 `V_S` 事件对定序，`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `w = wFloat[i]`）；float 变体直接从 GM 按 `weights_map[curr_token*n_routed_experts + i]` 裸 `__gm__` 解引用读 float 标量（`wF32Gm[...]`）；
3. 累加器初始化：`Duplicate` 清零 FP32 累加缓冲 `row2` 和 BF16 结果缓冲 `row3`（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `UbView(row2`、`UbView(row3`）；
4. 对 [start, end) 内每个位图命中的专家 i（位图测试用共享头 helper `bitmapTest`，按 `__ubuf__ uint64_t *` 裸指针读 `routingBits`，与 `routing` 同一 UB 地址）：
   - 读 `starts[i]`（专家段起始，GM 裸解引用 `startsGm[i]`）与 `unp_idx[i, curr_token]`（组内行号 j，`off_T == 0` 特判为 0，规避被 permutation2 覆盖的 `[0,0]`，`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `off_T == 0 ? 0`）；
   - 搬入 `input[start[i]+j, :]`（`row`，dim 个 bf16）→ `Cast`（`UbView(rowf32)` ← `UbView(row)`，CAST_NONE）升到 FP32 → `Muls`（`UbView(row1)` ← `UbView(rowf32)`，乘权重 w）→ `Add`（`UbView(row2)` ← `UbView(row1)` + `UbView(row2)`，dst==src1 原地累加）→ `Cast`（`UbView(row3)` ← `UbView(row2)`，`RoundMode::CAST_RINT`）round-to-nearest-even 转回 BF16 存 `row3`（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `RoundMode::CAST_RINT`）。每个专家迭代都刷新一次 BF16 结果，保证数值路径与测试参考一致（参考实现用 FP32 累加 + 单次最终转换，`tests/kernels/test_permutation.py` 参考实现段，关键字 `standard_token_sorted`、`.float() * weights[idx, i].unsqueeze(-1).float()`）；
   - 向量算子均为 Level-0 `isSetMask=false` repeat 形态（入口 `set_mask_norm()` + `set_vector_mask((uint64_t)-1, (uint64_t)-1)` 钉满窗，`fullMask` + repeat 计数）：行内计算链 repeat = `repeats32`（fp32 视图）、BF16 清零/结果 repeat = `repeats`、权重升精度 repeat = `wCastRepeat`，包络覆盖的 lane 集合与迁移前 count 包络一致（每 repeat 64 个 fp32 / 128 个 bf16 lane），块取整行搬运/GM 写回依赖的尾部 lane UB 覆写行为与迁移前一致；
5. 把 `row3`（dim 个 bf16）写回 `output[curr_token, :]`（`DataCopy(GmView(outputGm + curr_token * dim), UbView(row3, rowElems), rowParams)`）。

### UB 内存布局（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `rowLen`、`routingOff`）

手工偏移分配（与迁移前逐字节一致）：`row`（一行 bf16）、`rowf32`（FP32 转换缓冲）、`row1`（乘权重结果）、`row2`（FP32 累加器）、`row3`（BF16 输出）、`routing`/`routingBits`（位图行，同一 UB 地址的 uint8 与 uint64 两种裸指针视图）、bfloat16 变体额外的 `wFloat` / `wBf16`（权重换精度缓冲）。每段按 VECTOR_MAX_BYTESIZE（256B）对齐；全部槽位存为裸 `__ubuf__` 指针（0 基字节偏移直接强转，原 `get_imm` 偏移的等值整数），张量接口（DataCopy/Cast/Duplicate 等）的调用点经 `UbView` 现取 `LocalTensor` 视图、元素数由配套常量（`rowElems`/`rowF32Elems`/`routingElems`/`wFloatElems`/`wBf16Elems`）给出，同一地址按用途绑多 dtype 视图。

### 流水线同步

- 行内专家循环中，`HardEvent::V_MTE2`、`HardEvent::MTE2_V` 的 EVENT_ID0 交替握手（set 后立即 wait，自含式），使下一专家行的 MTE2 搬入与上一专家行的向量计算重叠（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)`、`SetFlag<HardEvent::MTE2_V>(EVENT_ID0)`）；
- token 级：行计算（V）写回（MTE3）之间用 `HardEvent::V_MTE3` EVENT_ID0 同步；写回完成后再归还给下一轮的 V 阶段（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `SetFlag<HardEvent::V_MTE3>(EVENT_ID0)`、`DataCopy(GmView(outputGm + curr_token * dim)`），配合初始 `SetFlag<HardEvent::MTE3_V>(EVENT_ID0)`（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `SetFlag<HardEvent::MTE3_V>(EVENT_ID0)`）形成跨 token 的读写重叠；
- 位图行搬入后用 `HardEvent::MTE2_S` EVENT_ID0 同步（S 管道标量读 `bitmapTest` 前置）；权重换精度路径额外用 `HardEvent::MTE2_V`、`HardEvent::V_S` 的 EVENT_ID1 同步（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `SetFlag<HardEvent::MTE2_V>(EVENT_ID1)`、`SetFlag<HardEvent::V_S>(EVENT_ID1)`）；
- kernel 末尾 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0)` + `PipeBarrier<PIPE_ALL>()` 收尾（`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `PipeBarrier<PIPE_ALL>()`）。

### 片上缓冲分配与占用汇总（AIV UB）

`unpermutation` 模板（`csrc/kernels/unpermutation.h` 的 `unpermutation`）在函数入口手工排布 UB（裸 `__ubuf__` 指针 + 0 基字节偏移，原 `get_imm` 偏移的等值整数；张量视图使用点经 `UbView` 现取），槽位按 `VECTOR_MAX_BYTESIZE`（256B）对齐推进：先 5 个 dim 系行缓冲（`row`/`rowf32`/`row1`/`row2`/`row3`），再位图行 `routing`，bfloat16 变体额外追加权重换精度缓冲 `wFloat`/`wBf16`；float 变体的权重直接从 GM 标量读取，无后两个槽位。硬件容量基准（910B/dav C220，NpuArch 2201）：AIV UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`，4KB×48 bank），各 AIV block 各持一份独立 UB、布局相同。dtype 记法：数据通路（in/out/全部行缓冲）两条变体均按 bfloat16（2B）硬编码，`Dtype=bfloat16_t` 与 `Dtype=float` 的差异仅在权重读取路径（bf16 权重整行搬入并 `Cast` 升 FP32 vs GM 标量直读）。典型配置（两变体同取）：dim=7168、n_routed_experts=256（DSV3 系），占用差异仅来自权重槽位。

**AIV UB（预算 `UB_SIZE=192KB`）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | bfloat16 变体占用(B) | float 变体占用(B) |
|---|---|---|---|---|---|---|
| `row` | `dim`（输入行） | bfloat16 | 1 | `ROUND_UP(dim*2, VECTOR_MAX_BYTESIZE)` | 14336 | 14336 |
| `rowf32` | `dim`（升精度） | float | 1 | `ROUND_UP(dim*4, VECTOR_MAX_BYTESIZE)` | 28672 | 28672 |
| `row1` | `dim`（乘权重） | float | 1 | `ROUND_UP(dim*4, VECTOR_MAX_BYTESIZE)` | 28672 | 28672 |
| `row2` | `dim`（FP32 累加器） | float | 1 | `ROUND_UP(dim*4, VECTOR_MAX_BYTESIZE)` | 28672 | 28672 |
| `row3` | `dim`（BF16 结果） | bfloat16 | 1 | `ROUND_UP(dim*2, VECTOR_MAX_BYTESIZE)` | 14336 | 14336 |
| `routing`/`routingBits` | 单 token 位图行（`n_routed_experts/8` B） | uint8 位图 | 1 | bf16 变体槽位 `ROUND_UP(n_routed_experts, VECTOR_MAX_BYTESIZE)`；float 变体为末槽实际字节 | 256 | 32 |
| `wFloat` | `n_routed_experts` 个 FP32 权重 | float | 1 | `ROUND_UP(n_routed_experts*4, VECTOR_MAX_BYTESIZE)` | 1024 | —（无此槽） |
| `wBf16` | `n_routed_experts` 个 bf16 权重（末槽） | bfloat16 | 1 | `n_routed_experts*2` | 512 | —（无此槽） |
| **合计** | | | | | **116480** | **114720** |

**占用汇总**（占用 vs 硬件容量；字节数）：

| 存储级 | 硬件容量 | bfloat16 变体占用 | 占比 | float 变体占用 | 占比 |
|---|---|---|---|---|---|
| UB | 192 KB | 116480 B | 59.2% | 114720 B | 58.3% |

要点：

- **大头是 5 个 dim 系行缓冲**：2 个 BF16（各 14336 B）+ 3 个 FP32（各 28672 B）共 114688 B，占 bfloat16 变体占用的 98%，随 dim 线性增长（dim=7168 时约 59.2%；E=256、256B 对齐下隐含 dim 上界约 12K）；
- 两变体布局仅差权重相关槽位 1760 B（`routing` 槽在 bf16 变体按 256B 对齐取 256 B + `wFloat` 1024 B + `wBf16` 512 B；float 变体 `routing` 为末槽按实际 32 B 计、无权重双槽）；
- 无乒乓、无运行期容量断言：行缓冲单份串行复用，事件标志只做行内专家迭代的 MTE2/V 重叠（见上文「流水线同步」）；
- `routing` 实际数据仅 `n_routed_experts/8` = 32 B，bfloat16 变体中被后继槽位的 256B 对齐推到整个槽位（见上文「UB 内存布局」）；
- 权重 `Cast` 的 repeat 包络（`wCastRepeat` 次满 repeat，即 ROUND_UP(n_routed_experts,64) 个元素）会越读 `wBf16` 中 n_routed_experts 之后的尾部残留 lane（预存在行为，迁移前 vconv 的 repeat 取整同样越读，GM 侧不外泄）。
