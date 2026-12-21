# rope_and_cache

## 功能概述

对融合 QKV 张量中的 Q 和 K 做 NeoX 风格的旋转位置编码(RoPE),对 Q 追加 `1/sqrt(headDim)` 缩放,并将旋转后的 K 以及未旋转的 V 按 `slot_mapping` 写入 paged KV cache;同时把旋转后的 K、缩放旋转后的 Q 原地写回 QKV 张量。支持多模态 MroPE(文本/高/宽三路位置)与标准单路 RoPE 两种模式。该算子由小艺团队贡献,参考论文《XY-Serve: End-to-End Versatile Production Serving for Dynamic LLM Workloads》[ASPLOS 2026](https://arxiv.org/abs/2412.18106),见 [csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 文件头注释,关键字 `XY-Serve`。

数学语义(NeoX 半旋转,`half = rotDim / 2`):

```text
q_out[:half]   = (q[:half] * cos - q[half:] * sin) * scale
q_out[half:]   = (q[half:] * cos + q[:half] * sin) * scale
k_out[:half]   = k[:half] * cos - k[half:] * sin
k_out[half:]   = k[half:] * cos + k[:half] * sin
```

MroPE 模式下 `cos/sin` 为文本、h、w 三路表按 lane 掩码逐元素相加的结果。

默认情况下 cos/sin 表为 FP32:旋转全程在 fp32 域完成,Q 缩放后再做**一次**最终舍入回 inout dtype,以减少中间舍入损失、提升精度。该路径由 host 侧根据 `cossin.dtype == FP32` 自动判定并经 `cossinInFp32` 标志传入 kernel(详见下文及 [实现原理](#实现原理))。

## 输入输出参数

Python 接口:`rope_and_cache(rt, inout, k_cache, v_cache, position, cosin, slot_mapping, n_heads, n_kv_heads, head_dim, rot_dim, block_size, is_neox, mrope_mask_h=0, mrope_mask_w=0)`。`cossinInFp32` 不是 Python 参数,由 host 从 `cossin.dtype` 推导;K/V cache 的 dim-0 跨度 `key_cache_stride` / `value_cache_stride` 以及 2D position 的 dim-0 跨度 `positions_stride` 亦非 Python 参数,由 host 从 `k_cache.stride[0]` / `v_cache.stride[0]` / `position.stride[0]` 读取传入。

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| inout | 输入/输出 | `[num_tokens, (num_heads + 2 * num_kv_heads) * head_dim]` | float16 / bfloat16 | 融合 QKV。host 侧按 TP 切分后的头数拆出 q/k/v 三个指针([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeCache` 中 q/k/v 指针拆分段),q 在行首,k、v 依次随其后;Q/K 旋转后原地写回 |
| k_cache | 输出 | `[block_num, block_size, num_kv_heads, head_dim]` | 同 inout | KV cache 的 K 平面,按 slot 展开寻址 |
| v_cache | 输出 | 同 k_cache | 同 inout | KV cache 的 V 平面,V 不做旋转,直接搬运写入 |
| position | 输入 | `[num_tokens]`(MroPE 为 `[3, num_tokens]`) | int64 | 每 token 的位置 id;MroPE 时第 2/3 行为 h/w 位置。2D 时各行按 dim-0 跨度寻址,支持非连续(列切片产生的 pitch)且列数可超过 num_tokens(预分配缓冲);文本 1D 路按平坦连续读取,不消费跨度([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 MroPE 三路位置搬入段,关键字 `positionsGm + processed_num_tokens + positions_stride`) |
| positions_stride | 标量(host 推导) | - | uint32 | 2D position 的 dim-0 跨度(元素数),host 传 `position.stride[0]`;仅 MroPE 的 h/w 行寻址消费,1D 平坦读取路径不使用 |
| cossin | 输入 | `[max_pos, rot_dim]` | **float32(推荐)** 或同 inout | 预计算表,前 `rot_dim/2` 列为 cos、后 `rot_dim/2` 列为 sin(见测试 `precompute_freqs_cis` 的 `cat((cos, sin), dim=-1)`)。FP32 时走精度优先的 fp32 旋转路径;与 inout 同 dtype 时走已废弃的 model-dtype 路径(bf16 舍入回退仿真 / fp16 直接计算) |
| slot_mapping | 输入 | `[num_tokens]` | int32 | 每 token 在 cache 中的平坦 slot 索引 |
| key_cache_stride / value_cache_stride | 标量(host 推导) | - | uint32 | K/V cache 的 dim-0 跨度(元素数),host 传 `kCache.stride[0]` / `vCache.stride[0]`;连续 cache 时等于 block_size × num_kv_heads × head_dim 的乘积,非连续时为宿主传入的真实跨距 |
| n_heads / n_kv_heads | 标量 | - | uint32 | **全局** Q 头数与 KV 头数(host 内部除以 tpSize 得本 rank 头数,见 [csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeCache`,关键字 `localHeads = nHeads / rt.tpSize()`) |
| head_dim | 标量 | - | uint32 | 每头维度,支持 64 / 128 |
| rot_dim | 标量 | - | uint32 | 旋转维度,支持 64 / 128(可小于 head_dim,如 head_dim=128 + rot_dim=64) |
| block_size | 标量 | - | uint32 | cache 块大小;kernel 将 slot_mapping 的平坦 slot 按 block_size 分解为块号与块内偏移,结合 cache 跨度寻址 |
| is_neox | 标量 | - | bool | 仅支持 NeoX 风格,gptj 会抛错([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeCache`,关键字 `unsupported rope type gptj`) |
| mrope_mask_h / mrope_mask_w | 标量 | - | uint64 | MroPE 的向量 lane 掩码,非 0 时启用三路位置模式 |
| cossinInFp32 | 标量(host 推导) | - | bool / uint32 | cos/sin 表是否按 FP32 读取以提升精度。host 侧 `cossinInFp32 = cossin.dtype == FP32`([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeCache`,关键字 `cossinInFp32 = cossin.dtype == FP32`),kernel 据此在 `rope_and_cache<Dtype, COSSIN_FP32>` 的两条模板实例间分派([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `ROPEANDCACHE_FUNC_DEFINE` 宏)。true 时旋转全程 fp32、仅末尾一次舍入;false 时走已废弃的 model-dtype 路径 |

`scale = 1.0 / sqrt(headDim)` 由 host 计算传入([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeCache`,关键字 `scale = 1.0f / sqrtf`);q/k/v 的行 stride 均为 `inout.shape[1]`(整行 QKV 宽度)。

## 支持的数据类型

inout、kCache、vCache 三者必须同为 `float16_t` 或 `bfloat16_t`;cossin 可为 **FP32(推荐)** 或与 inout 同 dtype。host 分派逻辑见 [csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeCache` dtype 分派段:

- **FP32 cossin(默认/推荐路径,`cossinInFp32=true`)**:fp16 与 bf16 均适用。cos/sin 直接以 fp32 搬入 UB,旋转在 fp32 域完成,Q 缩放后由单条 `Cast`(`ConvertOutput` 语义内联:f16 `CAST_NONE`/bf16 `CAST_RINT`,两 mode 数值同为就近舍入,拼写分派仅因 dav_c220 无 f32→bf16 `CAST_NONE` 实现)做唯一一次 fp32→Dtype 舍入。精度最优,见 `calc_cossin_cast<Dtype, true>`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast`)。
- **model-dtype cossin(已废弃,`cossinInFp32=false`)**:cossin 与 inout 同 dtype,保留至旧路径移除。
    - `bfloat16_t`([rope_and_cache_bfloat16_t.cpp](../../../csrc/kernels/rope_and_cache_bfloat16_t.cpp)):转 fp32 计算,两个乘积 `x*cos`、`x*sin` 先 `Cast(..., CAST_RINT)` 舍入回 bf16 再升回 fp32,然后才做 `Sub`/`Add`,以仿真 torch_npu 的逐算子舍入行为(`calc_cossin_cast<Dtype, false>`,[csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast` 中 bf16 往返舍入段,注释"为了保证与torch_npu计算结果一致")。
    - `float16_t`([rope_and_cache_float16_t.cpp](../../../csrc/kernels/rope_and_cache_float16_t.cpp)):fp16 域内直接计算(`calc_cossin`,[csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin`)。

## 实现原理

实现位于 [csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h),为 C220/C310 向量核(`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫)上的标量 C 风格 kernel,由 `XliteOpRopeCache`([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeCache`)以 `rt.aivNum` 个 AIV block 启动。kernel 主体 `rope_and_cache<Dtype, COSSIN_FP32>`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache`)以 `COSSIN_FP32` 模板参数在两条路径间静态分派,封装宏 `ROPEANDCACHE_FUNC_DEFINE` 根据 host 传入的 `cossinInFp32` 运行时选择实例([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `ROPEANDCACHE_FUNC_DEFINE` 宏)。

### 两级循环与多 Block 并行

- 外层按批搬运 `positions`/`slot_mapping`(Mrope 还包括 pos_h/pos_w)到 UB 尾部暂存区,批量大小 `iter_posslot_num` 由剩余 UB 空间动态推出([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 `iter_posslot_num` 推导段);Mrope 的 h/w 行按 `GmView(positionsGm + processed_num_tokens + positions_stride)` / `GmView(positionsGm + processed_num_tokens + 2 * positions_stride)` 定位(文本行与 1D 路为 `GmView(positionsGm + processed_num_tokens)` 平坦读取),`positions_stride` 为 2D position 的 dim-0 跨度,非连续与列数超出 num_tokens 的缓冲均正确;
- 内层将 token 条带化分配到各 block:`loop1 = (block_idx + processed_num_tokens)`,步长 `block_num`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 `loop1 = (block_idx + processed_num_tokens)` 内层循环),即 token 级多核并行。

每个 token 的 GM 地址由标量单元从 UB 暂存区读出 position/slot 计算得到(pos/slot/pos_h/pos_w 各读取点均为裸 `__ubuf__` 指针解引用(`*(posUb + poslot_idx)`、`*(slotUb + poslot_idx)` 等,载荷与 `GetValue` 逐位一致、无隐式 pipe 处理,读取次序由批搬入后的覆盖性 `PipeBarrier<PIPE_ALL>` 保证):cos/sin 表偏移 `pos * rot_dim`(sin 再加 `rot_dim/2`);cache 侧把平坦 slot 按 `block_size` 分解为块号与块内偏移,K/V cache 各自按 `slot / block_size * key_cache_stride(value_cache_stride) + slot % block_size * num_kv_heads * head_dim` 寻址,连续 cache 时等价于 `slot * num_kv_heads * head_dim`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 slot/kcache 寻址段)。

### UB 内存布局

以 `PINGPONG_BUF_NUM = 2` 组乒乓缓冲组织,从地址 0 起依次排布([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 UB 布局分配段):

| 区域 | 份数 | 大小 | 用途 |
| --- | --- | --- | --- |
| query | 2 | `num_heads * head_dim` | Q 暂存 |
| key / value | 各 2 | `num_kv_heads * head_dim` | K/V 暂存 |
| cos / sin(Dtype 暂存) | 各 2 | `rot_dim`(对齐 32B) | model-dtype 路径的 cos/sin 暂存;FP32 路径下空闲 |
| cos/sin h、w(MroPE,Dtype) | 各 2 | 同上 | 三路位置表的 Dtype 暂存;FP32 路径下空闲 |
| fp32 工作区 | query/key/cos/sin 各 2 + mrope 各 2 + 计算区 | fp32 字节数 | `COSSIN_FP32 \|\| is_bf16` 时启用:FP32 路径下 cos/sin 行为 GM→UB 直接落点;bf16 旧路径下为 `Cast(..., CAST_NONE)`(原 `vconv_bf162f32`)的目标 |
| fp16 计算区 | 2 | `q_bytesize` | 仅 legacy fp16 直接计算路径使用(`calc_cossin` 的 `x*sin` 中间结果) |
| 尾部 params 区 | 1 | 剩余空间 | positions(pos/pos_h/pos_w)与 slot_mapping 分批暂存 |

搬运统一用预配置的 burst 描述(`DataCopyParams`,原 `__set_dmi_config` 的字段一一对应:blockCount=nBurst、blockLen=lenBurst[32B 块]、gap 全 0、sid 固化 0,[csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 `qParams`/`kvParams`/`cossinParams`/`posParams`/`slotParams` burst 描述段),q/kv/cossin/pos/slot 各一份;其中 `lenBurst_cossin` 随 `COSSIN_FP32` 在 fp32 与 Dtype 字节数间切换,尾批 pos/slot 只改 `blockLen` 字段([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 `lenBurst_cossin` 段)。

### 数据流与流水线同步

每 token 按顺序执行,全程通过事件标志驱动 MTE2(搬入)→ V(计算)→ MTE3(搬出)三级流水,乒乓两组事件(`EVENT_ID0`/`EVENT_ID1`,[csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 `SetFlag<HardEvent::MTE3_MTE2>` 预置段):

1. **V 写 cache**:value 经 GM→UB→GM 中继写回 `gm_vcache`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 value GM→UB→GM 写 cache 段);
2. **加载 cos/sin**:`COSSIN_FP32` 时按 fp32 直接搬入 `cosFp32Ub`/`sinFp32Ub` 缓冲([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 `COSSIN_FP32` cos/sin 搬入段);否则按 Dtype 搬入 `cosDtypeUb`/`sinDtypeUb`,bf16 路径再 `Cast(..., CAST_NONE)` 升精度([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 legacy Dtype 搬入 + `Cast` 升精度段)。每份 `d/2` 数据加载两次分别落在缓冲前/后半,拼成全宽表;MroPE 模式额外加载 h/w 两路表(fp32 路径 [csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 MroPE fp32 h/w 加载段,legacy 路径 [csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 MroPE legacy 加载段);
3. **K 旋转**:`COSSIN_FP32 || is_bf16` 调 `calc_cossin_cast<Dtype, COSSIN_FP32>`,legacy fp16 调 `calc_cossin`;`COSSIN_FP32` 时旋转后单条 `Cast`(原 `convert_output<Dtype>` 内联)做唯一一次舍入写回 `keyDtypeUb`,然后 `DataCopy` 同时写回 `gm_key`(原地)与 `gm_kcache`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 K 旋转 + 写回段);
4. **Q 旋转 + 缩放**:再次调用旋转函数;`COSSIN_FP32` 时先 `Muls ... scale_fp32` 在 fp32 域缩放,再单条 `Cast` 一次舍入写回 `gm_query`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 中 Q 旋转 + `Muls ... scale_fp32` 缩放段);legacy bf16 路径则把已舍入的 Q 再升回 fp32 缩放、再次舍入,以匹配 torch_npu 的逐算子舍入;legacy fp16 路径直接 `Muls ... scale` 在 fp16 域缩放。

同步链:`HardEvent::S_MTE2`(标量读 pos/slot 对 MTE2 可见)→ `HardEvent::MTE3_MTE2`(上一 token 搬出完成、缓冲可复用)→ `HardEvent::MTE2_V`(数据就绪)→ `HardEvent::V_MTE3`(结果就绪)。外层批间用 `WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0/1)` 等全部搬出完成。

### 关键计算:旋转的核心向量指令

旋转核心函数有两个,均按 `COSSIN_FP32` 静态分派:

**`calc_cossin_cast<Dtype, COSSIN_FP32>`**([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast`,fp32 路径与 bf16 旧路径共用):

- 输入先经单条 Level-0 `Cast<..., false>(..., CAST_NONE)`(共享 helper `ConvertInput`([csrc/kernels/kernel_macro.h](../../../csrc/kernels/kernel_macro.h) 的 `ConvertInput`)语义内联,fp16/bf16 两分支同为无舍入升精度;`isSetMask=false` 读入口/调用点 pin 的全窗寄存器,count 取 repeat × `VECTOR_MAX_NUM_OF_FP32` 包络)升精度到 fp32;`COSSIN_FP32` 时 cos/sin 已是 fp32,无需此步;
- MroPE 合成:h/w 并、h、w 三个掩码组各以 `set_vector_mask` pin 一次稀疏 lane 窗口,组内 Level-0 `Duplicate` 清零与 `Add` 累加均 `isSetMask=false` 读寄存器;复制到后半的 UB→UB `DataCopy`(copy_ubuf_to_ubuf 在向量 pipe 上会读 mask 寄存器)前置恢复全窗,复制后保持全窗供后续乘法链([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast` 中 MroPE 合成段);
- Level-0 `Mul` 计算 `x * sin` 与 `x * cos`(`n_head` 次 repeat,块步长 `head_stride`,表侧 repeat stride 0 即按行广播);head_dim=128 时 fp32 数据达 512B,超出单次 repeat 的 256B(`VECTOR_MAX_BYTESIZE`),乘法分前/后两半两次 `Mul`([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast` 中 `Mul` x*sin/x*cos 段);
- Level-0 `Sub`/`Add` 完成半旋转:前半取 `x[:half]*cos - x[half:]*sin`,后半取 `x[half:]*cos + x[:half]*sin`,半旋转对共享一次 `rotMask` 窗口 pin、两条调用均 `isSetMask=false`,链尾恢复全窗([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast` 中 `Sub`/`Add` 半旋转段);
- **舍入分叉**:`COSSIN_FP32=true` 时**不在函数内做最终舍入**,把 fp32 结果留给调用方(其 fp32 缩放步骤之后由 `Cast` 统一舍入);`COSSIN_FP32=false && is_bf16` 时,在乘积之后做一次 bf16 往返舍入(`Cast(..., CAST_RINT)` + `Cast(..., CAST_NONE)`)仿真 torch_npu 的逐算子舍入([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast` 中 bf16 往返舍入段,注释"为了保证与torch_npu计算结果一致"),并在函数末尾把旋转结果舍入回 bf16 供调用方再次升精度缩放([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin_cast` 末尾 bf16 舍入段)。

**`calc_cossin<Dtype>`**([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin`,仅 legacy fp16 直接计算路径)在 fp16 域执行同类计算:

- MroPE 合成:h/w 并、h、w 三个掩码组各以 `set_vector_mask` pin 一次稀疏 lane 窗口,组内 Level-0 `Duplicate` 清零与 `Add` 累加均 `isSetMask=false` 读寄存器;复制到后半的 UB→UB `DataCopy`(copy_ubuf_to_ubuf 在向量 pipe 上会读 mask 寄存器)前置恢复全窗,复制后保持全窗供后续乘法链([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin` 中 MroPE 合成段);
- Level-0 `Mul` 计算 `x * sin` 与 `x * cos`(`n_head` 次 repeat,块步长 `head_stride`,表侧 repeat stride 0 即按行广播,[csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin` 中 `Mul` x*sin/x*cos 段);
- Level-0 `Sub`/`Add` 完成半旋转:前半取 `x[:half]*cos - x[half:]*sin`(mask 限制只写前 `half` 条 lane),后半取 `x[half:]*cos + x[:half]*sin`,半旋转对共享一次窗口 pin、两条调用均 `isSetMask=false`、链尾恢复全窗([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `calc_cossin` 中 `Sub`/`Add` 半旋转段)。head_dim=128 时全宽 mask 一次 repeat 覆盖 128 个 fp16;head_dim=64 时 mask 取低 64 lane。

原 `convert_input` / `convert_output`(kernel_macro.h 模板助手,现名 `ConvertInput`/`ConvertOutput`)的调用点保持单条 Level-0 `Cast<..., false>` 内联:升精度两 dtype 分支(f16/bf16 → fp32)同为无舍入 `CAST_NONE` 故收敛为单条;降精度按 dtype 选 RoundMode——f16 = `CAST_NONE`、bf16 = `CAST_RINT`——两 mode 数值同为就近舍入(CANN RoundMode 文档语义),拼写分派仅因 dav_c220 无 f32→bf16 `CAST_NONE` 实现,`if constexpr` 分支保留;调用均 `isSetMask=false` 读 pin 的全窗寄存器(`calc_cossin_cast`/`calc_cossin` 退出前已恢复全窗),repeat 均取原 repeat 包络,尾 lane 的 UB 残留行为与迁移前一致。

### AscendC 迁移注记(路线 A)

本算子已按路线 A 完成 CCE 内联 API → AscendC 迁移(函数骨架、UB 布局、逐行事件编排逐字节保持,仅替换调用表面):

- 搬运:`__set_dmi_config` 句柄 + 3 参 `copy_gm_to_ubuf`/`copy_ubuf_to_gm` → `DataCopy(Local/Global, DataCopyParams)`(字段一一对应,sid 固化 0;尾批 pos/slot 只改 `blockLen` 字段);`copy_ubuf_to_ubuf` → `DataCopy(Local, Local, DataCopyParams)`(MroPE 合成的后半复制,gap 1/1 随 nBurst=1 为空语义,逐值平移;拷贝在向量 pipe 上读 mask 寄存器,复制前须恢复全窗);
- 同步:`set_flag`/`wait_flag`/`pipe_barrier` → `SetFlag`/`WaitFlag<HardEvent::S_MTE2|MTE3_MTE2|MTE2_MTE3|MTE2_V|V_MTE3>`/`PipeBarrier<PIPE_V|PIPE_ALL>`(顺序与事件 ID 逐条平移,含运行时 eventID);`set_atomic_none` → `SetAtomicNone`;`block_idx`/`block_num` 现用 CANN 裸名(期间曾改 `GetBlockIdx()`/`GetBlockNum()`,后随裸指针迁移统一回退,int64 语义不变);
- 寻址:UB 布局最终形态仍为裸指针(`reinterpret_cast<__ubuf__ T*>`,0 基偏移不变)——期间曾改 `LocalTensor(TPosition::VECCALC, addr, size)` 三参构造,后因乒乓数组的运行期 position 触发 `--cce-auto-sync` 回归,恢复裸指针并在每个使用点经 `kernel_macro.h` 的 `UbView(ptr, elems)` 绑编译期 position 视图;UB 标量读保持 `*(p + i)` 裸解引用(载荷与 GetValue 逐位一致、无隐式 pipe 处理,读取次序由批搬入后的覆盖性 `PipeBarrier<PIPE_ALL>` 保证;期间曾绕经 `GetPhyAddr`,现随裸指针迁移回到直接解引用);GM 基址保持裸 `__gm__` 指针,行偏移在使用点经 `GmView(p + off)` 绑视图;cossin GM 同一区域按 fp32/Dtype 各持一个裸 `__gm__` 指针;
- 旋转核心走 **Level-0**:`head_stride` 行距 repeat、表侧 `src1RepStride=0` 广播、`rot_dim=64` 半窗掩码(`{0xFFFFFFFF, 0}`)与 MroPE 稀疏 lane 掩码均不可折叠进 Level-2 规范 stride/count,故 `vmul`/`vsub`/`vadd`/`vector_dup` → `Mul`/`Sub`/`Add`/`Duplicate`(mask[0]=lo、mask[1]=hi,`BinaryRepeatParams`/dst 步长逐参平移);mask 发射为「组入口 `set_vector_mask` pin 一次窗口 + 组内调用 `isSetMask=false` 读寄存器 + 组尾恢复全窗」的 Level-0 false 形态(MroPE 三个掩码组、半旋转 `rotMask` 组与全窗乘法组各一套),不再逐调用发射掩码编排;
- 连续 repeat 形态同为 Level-0 `isSetMask=false`(mask 实参加入口 pin 的全窗值):`convert_input`/`convert_output`/`vmuls`/`vconv_bf162f32`/`vconv_f322bf16r` → `Cast`/`Muls`,repeat = 原包络的 repeat 数(每 repeat 64/128 lane,块取整包络,尾 lane UB 残留与迁移前一致);
- 保留的 2 行 raw CCE:入口 `set_mask_norm()` + `set_vector_mask(-1, -1)`(hc_act / gather_sparse_kv_cache 先例)——Level-0 的 `SetMask` 只写掩码值不写掩码模式,此两行把模式钉在 norm,并把全窗值 pin 进寄存器供全部 `isSetMask=false` 调用读取,防同核前序内核残留 count 模式;各掩码组退出前恢复全窗,内核各路径出口掩码态为 (norm, 全窗);
- 本内核无 `vsin`/`vcos` 三角函数指令:RoPE 由 host 预计算 cos/sin 表驱动,内核只做查表 + 乘加,故 AscendC 的 `Sin`/`Cos`(vec_unary) 无迁移触点;
- `ROPEANDCACHE_FUNC_DEFINE` 入口宏、内核签名、`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫(CANN dual-arch 形态)与 `#else` 空桩保持原样。

### 测试参考

[tests/kernels/test_rope_and_cache.py](../../../tests/kernels/test_rope_and_cache.py):以 `use_fp32` 开关分别覆盖 FP32 cossin(默认)与 model-dtype cossin(已废弃)两条路径,fp16/bf16 × (head_dim, rot_dim) ∈ {(64,64), (128,128), (128,64)},batch 8 × seq 10,与 torch 的 NeoX 风格 `apply_rotary_emb` + Q 缩放 + cache 写入对比;另含 MroPE 三路位置交织用例、dim-0 pitched(非连续)cache 回归用例(K/V cache 为 `buf[::2]` 视图,dim-0 stride 为连续 pitch 的两倍,验证按 `slot/block_size*key_cache_stride + slot%block_size*kv_size` 的 stride 寻址),以及 2D MroPE position 非连续/超宽回归用例(pitched 列切片 `[3, 2N][:, :N]` 与列数超出 num_tokens 的 `[3, N+64]` 连续缓冲,验证按 dim-0 跨度定位 h/w 行)。

### 片上缓冲分配与占用汇总(AIV UB)

[csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache` 在 kernel 主体入口处以标量偏移累进方式运行期排布全部 UB 缓冲(无独立 Init 成员缓冲):Q/K/V 与 cos/sin 暂存按 `PINGPONG_BUF_NUM=2` 组乒乓(事件 0/1),fp32 工作区随后,剩余空间整段留作 position/slot_mapping 分批暂存区,批大小 `iter_posslot_num` 由剩余空间自适应。本算子为纯向量核,仅使用 UB,硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB([csrc/kernels/kernel_param.h](../../../csrc/kernels/kernel_param.h) 的 `UB_SIZE`)。dtype 记法:`Dtype` 为 inout 模板实参(fp16/bf16,均 2B),UB 布局与 dtype 无关,不按 dtype 分列;模板布尔 `COSSIN_FP32` 的 true 分支(默认,FP32 cossin)与 legacy bf16 往返路径共用同一布局(条件 `COSSIN_FP32 || is_bf16`),legacy fp16 走更小的直接计算布局(见要点)。典型配置取 MroPE 回归用例的 Qwen3-VL-8B 形状([tests/kernels/test_rope_and_cache.py](../../../tests/kernels/test_rope_and_cache.py)):numHeads=8、numKvHeads=2、headDim=rotDim=128、blockSize=128、bf16;两列分别为标准单路 RoPE(pos_dim=1)与 MroPE 三路(pos_dim=3,即 Qwen3-VL-8B 实际形态),占用差异仅来自位置模式。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 单路占用(B) | MroPE 占用(B) |
| --- | --- | --- | --- | --- | --- | --- |
| `queryDtypeUb`(Q 暂存) | (numHeads, headDim) = (8, 128) | Dtype | 2(事件0/1) | `numHeads*headDim*sizeof(Dtype)` = 2048 B | 4096 | 4096 |
| `keyDtypeUb`(K 暂存) | (numKvHeads, headDim) = (2, 128) | Dtype | 2(事件0/1) | `numKvHeads*headDim*sizeof(Dtype)` = 512 B | 1024 | 1024 |
| `valueDtypeUb`(V 中继) | (2, 128) | Dtype | 2(事件0/1) | 同 key | 1024 | 1024 |
| `cosDtypeUb`/`sinDtypeUb`(cos/sin Dtype 暂存) | rotDim = 128 | Dtype | 各 2(事件0/1) | `ROUND_UP(rotDim*sizeof(Dtype),32B)` = 256 B | 1024 | 1024 |
| `cosMropeHUb` 等 h/w 四组 Dtype 暂存(仅 MroPE) | rotDim | Dtype | 各 2(事件0/1) | 同上 | — | 2048 |
| `queryCalcDtypeUb`(bf16 往返 tmp) | MAX(q,kv) 宽 = 1024 | Dtype | 1 | `MAX(q_bytesize,kv_bytesize)` = 2048 B | 2048 | 2048 |
| `queryFp32Ub`(Q fp32) | (8, 128) | float | 2(事件0/1) | `ROUND_UP(q_size*4,32B)` = 4096 B | 8192 | 8192 |
| `keyFp32Ub`(K fp32) | (2, 128) | float | 2(事件0/1) | `ROUND_UP(kv_size*4,32B)` = 1024 B | 2048 | 2048 |
| `cosFp32Ub`/`sinFp32Ub`(cos/sin fp32) | rotDim | float | 各 2(事件0/1) | `ROUND_UP(rotDim*4,32B)` = 512 B | 2048 | 2048 |
| `cosFp32MropeHUb` 等 h/w 四组 fp32(仅 MroPE) | rotDim | float | 各 2(事件0/1) | 同上 | — | 4096 |
| `queryCalcFp32Ub`(Q 乘积工作区) | (8, 128) | float | 1 | `ROUND_UP(q_size*4,32B)` = 4096 B | 4096 | 4096 |
| `keyCalcFp32Ub`(K 乘积工作区) | (2, 128) | float | 1 | `ROUND_UP(kv_size*4,32B)` = 1024 B | 1024 | 1024 |
| `posUb`(position 批暂存,pos_dim 行) | 14160/5848 个 int64 × pos_dim 行 | int64 | 1 | `ROUND_UP(iter_posslot_num*8,32B)` | 113280 | 140352 |
| `slotUb`(slot_mapping 批暂存) | 14160/5848 个 int32 | int32 | 1 | `ROUND_UP(iter_posslot_num*4,32B)` | 56640 | 23392 |
| **合计** | | | | | **196544** | **196512** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 标准单路占用 | 占比 | MroPE 三路占用 | 占比 |
| --- | --- | --- | --- | --- | --- |
| UB(每 AIV) | 192 KB | 196544 B | 99.97% | 196512 B | 99.95% |

要点:

- **尾部 params 暂存区是 UB 的绝对大头**:旋转固定区仅 26624 B(单路)/32768 B(MroPE),其余 169984/163840 B 全部给 position/slot_mapping 分批暂存,批大小按剩余空间自适应(单路 14160、MroPE 5848 个 token/批),总占用恒贴近 192KB(99.9%+);
- 固定区内的大头是 fp32 域旋转工作区(`queryFp32Ub`/`keyFp32Ub` 乒乓与两个乘积工作区共 15360 B);FP32 路径下 Dtype cos/sin 暂存槽(单路 4 槽、MroPE 12 槽)与 bf16 往返 tmp 槽占位但空闲,仅 legacy model-dtype 路径使用;
- **容量来源是 kernel 内断言**([csrc/kernels/rope_and_cache.h](../../../csrc/kernels/rope_and_cache.h) 的 `rope_and_cache`,关键字 `assert(params_start <= UB_SIZE)` 与 `assert(iter_posslot_num > 0)`),仅 debug 构建生效——host 侧不校验头数×headDim 的组合上界,固定区超限时先触发该断言;
- 已废弃的 legacy fp16 直接计算路径布局更小(无 fp32 工作区,固定区单路 11264 B/MroPE 13312 B,尾区相应扩大),总占用同为 196544 B;legacy bf16 与 FP32 路径布局完全相同。
