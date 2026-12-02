# hc_post

## 功能概述

DeepSeek-V4 Hyper-Connection 的后融合算子(post-attn/FFN merge):注意力或 FFN 子模块输出后,用 `hc_act` 算出的 `post`/`comb` 门控把被 hc_pre 压缩的 H 条残差流重新展开。数学定义(`tests/kernels/hc_post.py` 模块 docstring,关键字 `term1`/`term2`):

```text
y[m, k, d] = post[m, k] * x[m, d] + Σ_h comb[m, h*K + k] * residual[m, h, d]
```

即 `term1` 为 post 门控的子模块输出广播,`term2` 是一个 K=H 的小批量 GEMM(comb [H,H] × residual [H,D])。这种小 K GEMM 在 Cube 矩阵核上效率很低,因此整个算子用纯 Vector 指令(`Muls` + K 次 `Axpy`)一次 AIV pass 完成,同时融合 bf16↔fp32 类型转换,fp32 精度计算。模型中以 in-place 方式调用(residual == y,`csrc/model.cpp` 的 `XliteOpHcPost` 调用处,测试 `tests/kernels/hc_post.py` 的 `run_case` 同样,关键字 `residual_inplace`)。

## 输入输出参数

Python 侧调用:`hc_post(rt, x_n, post_n, comb_n, residual_inplace, residual_inplace, n, HC_MULT, hidden)`(`tests/kernels/hc_post.py` 的 `run_case`,关键字 `residual_inplace`),host 侧封装 `XliteOpHcPost`(`csrc/op.cpp` 的 `XliteOpHcPost`)。

kernel 签名(`csrc/kernels/hc_post.h` 的 `hc_post` 模板函数 / `HC_POST_FUNC_DEFINE` 宏):

```cpp
hc_post_<dtype>(GM_ADDR x, GM_ADDR post, GM_ADDR comb, GM_ADDR residual, GM_ADDR y,
                uint32_t m, uint32_t hcMult, uint32_t hidden)
```

记 `K = hcMult`(当前模型固定 4):

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| x | 输入 | `[m, D]` | BF16 | 子模块(attn/FFN)输出,`D = hidden` |
| post | 输入 | `[m, K]` | FP32 | post 门(`hc_act` 输出,取值约 [0,2]) |
| comb | 输入 | `[m, K*K]` | FP32 | Sinkhorn 双随机混合矩阵,`comb[h*K+k]`:h=源流,k=输出流 |
| residual | 输入 | `[m, K, D]` | BF16 | hc 域残差(K 条流);in-place 调用时与 y 同一 tensor |
| y | 输出 | `[m, K, D]` | BF16 | 展开后的 K 条残差流;in-place 时覆写 residual |
| m | 标量 | - | uint32 | token 数(host 校验 `m == x.shape[0]` 隐含,`x.numel == 0` 时直接返回,`csrc/op.cpp` 的 `XliteOpHcPost`,关键字 `x.numel == 0`) |
| hcMult | 标量 | - | uint32 | 流数 K |
| hidden | 标量 | - | uint32 | 每流特征维 D(测试覆盖 256 ~ 4096) |

host 侧 dtype 校验:x/residual/y 必须为 BF16、post/comb 必须为 FP32,否则抛错(`csrc/op.cpp` 的 `XliteOpHcPost`,关键字 `x.dtype == BF16 && post.dtype == FP32`)。测试 shape 约定(`tests/kernels/hc_post.py` 的 `run_case`):`[b, s, ...]` 展平为 `[n=b*s, ...]`,case 从 `(1,1,256)` decode 单 token 到 `(8,1024,4096)` 真实 prefill 规模。

## 支持的数据类型

- 模板 `csrc/kernels/hc_post.h`(模板参数 Dtype 为 x/residual/y 的类型)。
- 实例化文件 `csrc/kernels/hc_post_bfloat16_t.cpp`,导出 `hc_post_bfloat16_t`,即仅 **BF16**(门控 post/comb 固定 FP32)。
- kernel 整体用 `#ifdef __DAV_C220_VEC__` 保护,非 C220 向量核平台编译为空实现(`csrc/kernels/hc_post.h` 的 `#else` 分支 `HC_POST_FUNC_DEFINE`)。

## 实现原理

单 AIV 向量核 kernel。并行按两级展开:`m` 个 token 以 `tok = GetBlockIdx(); tok < m; tok += GetBlockNum()` 网格切分(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `tok = GetBlockIdx()`);token 内 `hidden` 维再按 `dTile` 分块流式处理。

### tiling 与 UB 布局

`dTile = min(hidden, 2048)`(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `dTile = hidden < 2048`):上限由 UB 容量决定——最大的 UB 占用是整块残差的 fp32 副本 `residualFp32[K * dTile]`(K=4、dTile=2048 时 32KB fp32),加上双缓冲的 `inXDtype/inResidDtype/outDtype` 与 `xFp32/outFp32`,选 2048 恰好装进 192KB UB(代码注释 `csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `dTile<=2048: dual slot`)。UB 依次分配:标量表 `postU[K]`、`combU[K*K]`(token 级、跨 dTile 复用)、`residualFp32[K*dTile]`、`xFp32/outFp32[dTile]`,以及 x/残差/输出的双缓冲 IO 槽(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `postU`/`combU`/`residualFp32` 的 UB 分配段),末尾 `assert(off <= UB_SIZE)` 防溢出。

### 每 token 流程

1. **载入标量表**:MTE2 把该 token 的 `post[K]`、`comb[K*K]` 拷入 UB,`EVENT_ID5` 通知标量核(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `CopyGmToUbufAligned(postU`/`CopyGmToUbufAligned(combU` 与 `SetFlag<HardEvent::MTE2_S>(EVENT_ID5)`;拷贝走 `CopyGmToUbufAligned` 直调用,helper 内部按 32B 对齐性分派,见"实现原理"末尾说明)。in-place 调用时(测试与模型即如此),全部 K 条源流先读完才写任何输出,避免覆写尚未消费的输入(代码注释 `csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `in-place (residual==y)` 注释段);顺序由 dTile 循环内"先载入再写出"的流水约束保证。
2. **D-tile 循环**(`d = 0; d < hidden; d += dTile`,`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `for (uint32_t d = 0; d < hidden`):
   - MTE2 载入 `xGm[tok*hidden + d]` 与 K 条 `residualGm[tok*K*hidden + h*hidden + d]` 到 IO 槽 `curr`(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `CopyGmToUbufAligned(inXDtypeArr[curr]` 与 `CopyGmToUbufAligned(inResidDtypeArr[curr][h * dTile]`),V 侧 `Cast(..., RoundMode::CAST_NONE, dCur)` 全部升精度转 fp32(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `Cast(xFp32, inXDtypeArr[curr]` 与 `Cast(residualFp32[h * dTile]`);
   - 对每个输出流 k(共 K 个):`Muls<float, false>(outFp32, xFp32, postK, fullMask, rep)` 完成 term1,再对 h=0..K-1 依次 `Axpy<float, false>(outFp32, residualFp32[h*dTile], combHK, fullMask, rep)` 完成 term2(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `Muls<float, false>(outFp32, xFp32, postK` 与 `Axpy<float, false>(outFp32, residualFp32[h * dTile]`;标量门 `postK`/`combHK` 由 UB 标量表经 `__ubuf__` 裸指针解引用读出(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `reinterpret_cast<__ubuf__ float *>(postU.GetPhyAddr()`;相邻 `MTE2_S` 事件编排保序,替代 `GetValue` 的隐式管道处理);
   - `Cast<Dtype, float, false>(outDtypeArr[curr], outFp32, kRound, fullMask, rep)`(舍入模式由 `constexpr kRound` 按 dtype 分派:fp16 `CAST_NONE`/bf16 `CAST_RINT`——两种模式数值同义,均为就近舍入;分派仅因 dav_c220 无 f32→bf16 的 `CAST_NONE` 实现,对应原 `vconv_f322f16`/`vconv_f322bf16r`)转回 dtype,MTE3 写出到 `yGm[tok*K*hidden + k*hidden + d]`(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `Cast(outDtypeArr[curr], outFp32` 与 `CopyUbufToGmAligned(yGm[tok * hcMult * hidden + k * hidden + d]`)。

GM↔UB 拷贝为 `CopyGmToUbufAligned`/`CopyUbufToGmAligned` 张量化共享 helper 直调用(helper 内部按 32B 对齐性分派块计数 `DataCopy` 与字节粒度 `DataCopyPad`;2 字节 dtype 下 b8 分支不可达)。`Muls`/`Axpy`/`Cast` 已转为 Level-0 isSetMask=false 形态(repeat 取整包络 `rep = DIV_ROUND_UP(dCur, 64)`、读入口钉满窗,免去 Level-2 count 的每调用掩码管理),dtype 转换保留内联单条 `Cast`、不走 `ConvertInput`/`ConvertOutput`:GM 写出恒为字节精确(整块或 `DataCopyPad` 精确字节),包络多算的 UB 尾 lane 从不出 UB,与原精确 `dCur` 计数对 GM 结果逐位一致。

term2 的总向量操作量为 `K*K` 次 `vaxpy`(每 dTile),K=4 时 16 次,远小于一次 Cube GEMM 的启动开销,这正是用纯 Vector 实现的动机(`tests/kernels/hc_post.py` 模块 docstring,关键字 `tiny-K=H batched GEMM`)。

### 流水线同步

三段流水用事件对管理:

- `EVENT_ID0 + curr`:MTE2 载入与 V 计算的交接,双向 wait/set(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 与 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)`);
- `EVENT_ID2 + curr`:V 计算(fp32 结果 + bf16 转换)与 MTE3 写出的交接(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `EVENT_ID2 + curr`);
- `EVENT_ID5`:标量表(post/comb)MTE2 → 标量核读取,每个 token 只在第一个 dTile(`d == 0`)等待一次(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `if (d == 0)` 内的 `WaitFlag<HardEvent::MTE2_S>(EVENT_ID5)`)。

IO 槽 `curr` 在每个 dTile 末尾翻转(`curr = 1 - curr`,`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `curr = 1 - curr`),实现载入与写出的双缓冲重叠。kernel 末尾按对称顺序 wait 掉所有已 set 的事件(`csrc/kernels/hc_post.h` 的 `hc_post`,关键字 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID3)` 收尾段)。

### 片上缓冲分配与占用汇总(AIV UB)

`hc_post` 为单 AIV 向量核 kernel,片上缓冲全部在 UB 上:`csrc/kernels/hc_post.h` 的 `hc_post`(关键字 `postU` 起的 UB 分配段)自偏移 0 顺序累进排布,各槽按 `UB_BUF_ALIGN_SIZE`(32B)向上取整,末尾 `assert(off <= UB_SIZE)` 防溢出;`dTile = min(hidden, 2048)` 使 hidden 超过 2048 时按 tile 流式处理、占用不再随 hidden 增长。硬件容量基准(910B/dav C220,NpuArch 2201):UB 取 `UB_SIZE=192KB`(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV block 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `Dtype`,为 x/residual/y 的类型):唯一实例化 `hc_post_bfloat16_t`(`csrc/kernels/hc_post_bfloat16_t.cpp`)固定 2B,门控 post/comb 恒为 FP32,故单占用列。典型模型配置取 DeepSeek-V4(`csrc/model.cpp` 的 `XModel::ForwardHcPost` 调用 `_c.hcMult`/`_c.hiddenSize`):hcMult K=4、hidden=4096(dim)→ dTile=2048、BF16、门控 FP32。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `postU` | K 个 float(post 门表,token 级) | float | 1 | `ROUND_UP(K*4,32)` = 32 B | 32 |
| `combU` | `K*K` 个 float(comb 矩阵,token 级) | float | 1 | `ROUND_UP(K*K*4,32)` = 64 B | 64 |
| `residualFp32` | `(K, dTile)` = (4, 2048) 残差 fp32 副本 | float | 1 | `ROUND_UP(K*dTile*4,32)` = 32768 B | 32768 |
| `xFp32` | `(dTile,)` x 的 fp32 副本 | float | 1 | `ROUND_UP(dTile*4,32)` = 8192 B | 8192 |
| `outFp32` | `(dTile,)` 输出 fp32 工作区 | float | 1 | `ROUND_UP(dTile*4,32)` = 8192 B | 8192 |
| `inXDtype_0/1` | `(dTile,)` x 输入槽 | Dtype(bf16) | 2(事件 EVENT_ID0/1,MTE2 载入与 V 计算交接) | `ROUND_UP(dTile*sizeof(Dtype),32)` = 4096 B | 8192 |
| `inResidDtype_0/1` | `(K, dTile)` 残差输入槽 | Dtype(bf16) | 2(事件 EVENT_ID0/1) | `ROUND_UP(K*dTile*sizeof(Dtype),32)` = 16384 B | 32768 |
| `outDtype_0/1` | `(dTile,)` 输出槽 | Dtype(bf16) | 2(事件 EVENT_ID2/3,V 转换与 MTE3 写出交接) | `ROUND_UP(dTile*sizeof(Dtype),32)` = 4096 B | 8192 |
| **合计** | | | | | **98400** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(每 AIV block) | 192 KB | 98400 | 50.0% |

要点:

- UB 是唯一使用的片上存储级,典型配置下占 50.0%(余量 98208 B);K=4、BF16 下总占用 = `48*dTile + 96`(B),随 `dTile = min(hidden, 2048)` 封顶,hidden 继续增大不增占用;
- `residualFp32`(32768 B)与 `inResidDtype_0/1` 双缓冲(合计 32768 B)并列大头,各占总占用三分之一——都是 `[K, dTile]` 整块残差的 fp32/bf16 形态;
- `dTile` 上限 2048 正是 UB 容量的产物:代码注释 `dTile<=2048: dual slot + residualFp32[H*dTile] (the big one) fits 192KB UB`(`csrc/kernels/hc_post.h` 的 `hc_post`)——若取 dTile=4096,总占用 196704 B 将以 96 B 之差越过 `UB_SIZE`,2048 是能装下的最大 2 的幂;
- 容量来源是 kernel 内的 `assert(off <= UB_SIZE)`(`csrc/kernels/hc_post.h` 的 `hc_post`),与 `dTile` 的编译期钳制共同保证;hidden < 2048 时占用随 hidden 线性缩小(decode 单 token 等小包场景余量极大)。

## AscendC 迁移说明(路线 A:保结构换 API)

`csrc/kernels/hc_post.h` 已由 CCE 内联 API 迁移到 AscendC 官方 API:保留原函数骨架、`get_imm` 时代的 UB 布局偏移(裸 0 基字节偏移)、手工 `SetFlag`/`WaitFlag` 流水编排、`__DAV_C220_VEC__` 守卫与 `HC_POST_FUNC_DEFINE` 入口宏(launch stub 签名不变),只逐条替换底层调用。UB 包络与迁移前逐字节一致(占用表不变)。

### 替换映射(本算子实际用到的)

| 迁移前(CCE) | 迁移后(AscendC) | 备注 |
|---|---|---|
| `(__ubuf__ float *)off` 裸指针布局 | `LocalTensor<T>(TPosition::VECCALC, off, numel)` 三参构造 | 乒乓数组 `{slot0, slot1}` 聚合初始化;`+ h*dTile` 指针步进改 `local[h * dTile]` 偏移视图 |
| `__gm__ T*` 行指针算术 | `GlobalTensor<T>` + `gm[elemOffset]` 视图 | 每个 GM 操作数入口 `SetGlobalBuffer` 一次 |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(raw 指针形态) | 同名张量化共享 helper 直调用 | helper 内部按 32B 对齐性分派块计数 `DataCopy`/字节粒度 `DataCopyPad`;2 字节 dtype 下 b8 分支不可达 |
| `convert_input`(vconv_f162f32/bf162f32) | `Cast<float, Dtype, false>(..., RoundMode::CAST_NONE, fullMask, rep)` | 升精度无损,CAST_NONE 即不舍入;dtype 由 LocalTensor 模板参数携带,f16/bf16 收敛为单条;Level-0 读入口钉满窗,repeat 取整包络,故保留内联 |
| `convert_output`(vconv_f322f16 / f322bf16r) | `Cast<Dtype, float, false>(outDtypeArr[curr], outFp32, kRound, fullMask, rep)`(单条 Cast + `constexpr kRound` 按 dtype 分派) | 两种模式数值同义(就近舍入);分派仅因 dav_c220 无 f32→bf16 的 `CAST_NONE` 实现 |
| `vmuls(dst, src, scalar, repeat, 1, 1, 8, 8)` | `Muls<float, false>(dst, src, scalar, fullMask, rep, UnaryRepeatParams(1, 1, 8, 8))` | Level-0 isSetMask=false,读入口钉满窗,strides 逐参还原 CCE 原值 |
| `vaxpy(dst, src, scalar, repeat, 1, 1, 8, 8)` | `Axpy<float, float, false>(dst, src, scalar, fullMask, rep, UnaryRepeatParams(1, 1, 8, 8))` | `kernel_operator_vec_ternary_scalar_intf.h` 的 Level-0 重载,dav_c220 实现即同一条 vaxpy 指令 |
| `postU[k]` / `combU[h*K+k]` 标量读 | `*(reinterpret_cast<__ubuf__ float *>(postU.GetPhyAddr()) + k)` 裸解引用 | S 管道标量读,与 MTE2_S 事件编排配套;去掉 `GetValue` 的 `__inout_pipe__(S)` 隐式管道处理 |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::A_B>`/`PipeBarrier<PIPE_V>` | 事件 ID、顺序、`EVENT_ID0 + curr` 动态算术全部原样;用到 `HardEvent::MTE2_S` |
| `block_idx`/`block_num`、`set_atomic_none()` | `GetBlockIdx()`/`GetBlockNum()`、`SetAtomicNone()` | |
| `set_mask_norm` + `set_vector_mask(-1, -1)` | 恢复 legacy 两行(紧跟 `SetAtomicNone()`) | r11 检视要求:不能假设前序 kernel 的掩码状态统一,入口钉死 norm 模式防偶发异常 |

计数语义:`Cast/Muls/Axpy` 现取 repeat 取整包络(`rep = DIV_ROUND_UP(dCur, 64)` × 64 lane,Level-0 `<false>` 读入口钉满窗;原为精确 `dCur` 的 Level-2 count,包络多算的尾 lane 原留 stale、现在会计算)。二者对 GM 结果逐位一致——GM 写出路径恒为字节精确(32B 整块或 `DataCopyPad` 精确字节),包络多算的尾 lane 从不离开 UB;dtype 转换保留内联、不走 `ConvertInput`/`ConvertOutput`(其写入包络同为 repeat 取整,行为等价,内联仅为省一层 helper 调用);cast.h 迁移中"块取整写回依赖包络刷新"的场景在 hc_post 不存在。

### 验证(NPU 实测,Ascend910B3 / CANN 9.1.0)

- `tests/kernels/hc_post.py` 官方 5 场景迁移前、后均全 PASS(基线二进制与迁移后二进制分别实测)。
- 追加非对齐 shape 探针(`agent_log_scripts/ascendc_migration/hc_post/probe_unaligned.py`,不属于 tests/):`m=1 hidden=2052`(tile 尾块 dCur=4,dBytes=8 走 pad 路径)、`m=5 hidden=192` 迁移前后均 PASS;`m=3 hidden=300`、`m=2 hidden=1032` 迁移前后均以同样的 507035("MTE 指令地址未按数据类型位宽对齐")崩溃——行为逐位一致。

### 预存在缺陷(迁移前后行为一致,未修复,备案)

`hidden % 16 != 0`(即 dTile 非偶数个 16 元素、`dBytes` 非 32B 整倍数)时 kernel 崩 507035。根因:K 条残差流的 UB 目的地址 `inResidDtypeArr[curr] + h*dTile` 在 h 为奇数时仅 2B 对齐(`h*dTile*sizeof(Dtype)` 非 32B 整倍数),GM→UB 字节粒度拷贝(原 `copy_gm_to_ubuf_align_b16`、迁移后 `DataCopyPad`,同一硬件路径)要求 UB 侧地址 32B 对齐。该缺陷源于 `kernel_macro.h` 共享 helper 的"任意字节数即可"假设(其 b16/b8 分派只保证 GM 侧 2B/1B 粒度),非迁移引入;修复需把 `h*dTile` 步进 ROUND_UP 到 16 元素(UB 布局随之变化),属行为变更,单独决策。host 侧当前并无 shape 约束,模型实际 hidden=4096 不受影响。
