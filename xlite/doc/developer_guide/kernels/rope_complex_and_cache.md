# rope_complex_and_cache

## 功能概述

复数风格的旋转位置编码(complex RoPE,DeepSeek MLA 系约定):把每个 head 中长度为 `ropeDim` 的 rope 区视为 `ropeDim/2` 个复数,与 `e^{i·pos·θ_k}` 相乘完成旋转,并把整个 head(含 rope 区前的 remain 部分)按 `slot_mapping` 写入 vCache。支持正向/逆向(`inverse`,共轭旋转)与输出交错/半分两种布局(`outInterleaved`),兼容 rope 区位于 head 头部(MLA pe cache)或尾部(CXA swa kv `[remain \| rope]` 布局)两种排布。非 cache 的纯计算入口 `rope_complex` 复用同一 kernel(host 传 `output_ptr` 非 null、`vcache=nullptr`,见 [csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeComplex`)。另支持可选的整 head 缩放(`do_rotate` 开关):启用时按 host 推导的 `rotateScale`(cache 路径 `1/sqrt(vdim)`、非 cache 路径 `1/sqrt(stepDim)`)对 rope 区做 fp32 标量乘(`Muls`),用于 `rotate_activation` 类融合(详见参数表 `do_rotate`/`rotateScale`)。

数学语义(输入按 `(r0, i0, r1, i1, ...)` 交错解释,`half = ropeDim/2`):

```text
real[k] = x[2k]  * cos_k ∓ x[2k+1] * sin_k     (正向 -, 逆向 +)
imag[k] = x[2k+1] * cos_k ± x[2k]   * sin_k     (正向 +, 逆向 -)
```

输出布局:`outInterleaved=false` 时为半分 `[r0..r(half-1) | i0..i(half-1)]`(MLA/DSA kv-cache 约定),`true` 时为交错 `[r0,i0,r1,i1,...]`(torch `view_as_real().flatten` 约定)。

## 输入输出参数

Python 接口(cache 形式):`rope_complex_and_cache(rt, n_local_heads, step_dim, rope_dim, offset, vdim, input_with_r, freqs, position, block_size, v_cache, slot_mapping, out_interleaved, do_rotate)`(完整签名见 `xlite/_C.pyi` 的 `rope_complex_and_cache`,末参 `out_interleaved: bool = False`、`do_rotate: bool = False`)。

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| input_with_r | 输入 | `[num_tokens, n_local_heads, step_dim]` | float16 / bfloat16 | 每 token 的 head 数据;`offset` 指向其中 rope 区起始(CXA:`[remain \| rope]`,rope 在尾部;MLA:offset=0,rope 在头部) |
| freqs | 输入 | `[max_pos, rope_dim]` | float32 | 复数频率表,交错存 `cos(pos·θ_k), sin(pos·θ_k)`(`torch.polar` 实部/虚部 flatten,见测试 [tests/kernels/test_rope_complex.py](../../../tests/kernels/test_rope_complex.py) 的 `precompute_freqs_cis`) |
| position | 输入 | `[num_tokens]` | int64 | 每 token 的位置 id,用于索引 freqs 行;二维(mrope)布局时仅消费第一行,host 打印一次性警告(`csrc/op.cpp` 的 `WarnPositions2D`) |
| v_cache | 输出 | `[num_blocks, block_size, n_local_heads, vdim]` | 同 input | 每 slot 存一个完整 head(vdim);CXA 场景 vdim=step_dim 包含 remain,MLA pe cache 场景 vdim=rope_dim 只存 rope 区 |
| slot_mapping | 输入 | `[num_tokens]` | int32 | token 的平坦 slot 索引;按 `v_cache + (slot / block_size) * MAX(vcacheStride, block_size*n_local_heads*vdim) + (slot % block_size) * n_local_heads * vdim` 分解寻址(块号方向步长经 MAX 钳制 ≥ 自然步长) |
| output | 输出(纯计算模式) | `[num_tokens, n_local_heads, rope_dim]` | 同 input | 仅 `rope_complex` 入口使用;cache 入口 host 传 `nullptr`([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeComplexAndCache`,cache 入口传 `output_ptr=nullptr`) |
| n_local_heads | 标量 | - | uint32 | 头数;cache 模式断言为 1 |
| step_dim | 标量 | - | uint32 | input 第 2 维(完整 head 维度) |
| rope_dim | 标量 | - | uint32 | rope 区长度(偶数),测试覆盖 64/128/192/576 |
| offset | 标量 | - | uint32 | rope 区在 head 内的起始偏移,`step_dim - rope_dim` |
| vdim | 标量 | - | uint32 | vCache 每 slot 的 head 宽度 |
| block_size | 标量 | - | uint32 | cache 块大小,用于把平坦 slot 分解为块号与块内偏移;非 0 且 vcache/slot_mapping 非空时启用 cache 写入([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `need_v_cache` 判定段) |
| vcacheStride | 标量(host 推导) | - | uint32 | vCache 的 dim-0 跨度(元素数),host 传 `vCache.stride[0]`;连续 cache 时等于 block_size × n_local_heads × vdim 的乘积,非连续时为宿主传入的真实跨距 |
| inverse | 标量 | - | bool | 逆向旋转(共轭),kernel 内按 `±` 选择 `Add`/`Sub` 方向 |
| out_interleaved | 标量 | - | bool | 输出交错布局开关 |
| do_rotate | 标量 | - | bool | 可选整 head 缩放开关(Python 末参 `do_rotate`,host 透传为内核 `doRotate`);启用时按 `rotateScale` 对 rope 区做 `Muls` 缩放(cache 模式 `doRotate && fullHeadLoad` 缩放整 head 含 remain,非 cache 模式 `doRotate && !need_v_cache` 只缩 rope 区)。非 cache 入口 `rope_complex` 的 nope 区缩放由调用方另做 `muls` 补齐([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeComplex` 注释,关键字 `rotate_activation`) |
| rotateScale | 标量(host 推导) | - | float | `doRotate` 缩放系数,host 内部推导(不从 Python 透传):cache 路径 `XliteOpRopeComplexAndCache` 取 `1/sqrt(vdim)`、非 cache 路径 `XliteOpRopeComplex` 取 `1/sqrt(stepDim)`([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeComplexAndCache`/`XliteOpRopeComplex`,关键字 `rotateScale = doRotate ? (1.0f / sqrtf(...))`) |
| minPosition | 标量(内核参数,host 不透传) | - | uint64 | 非 cache 模式下跳过 `position < minPosition` 的行(不搬入、不旋转、不写回;[csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `minPosition` 跳过段,关键字 `pos_per_row < minPosition`)。cache 模式强制归零(写 cache 的行不可跳)。调用方 `indexer_prepare` 传 `top_k` 跳过稠密注意力 token 的 Q-RoPE |

## 支持的数据类型

- `float16_t`([rope_complex_and_cache_float16_t.cpp](../../../csrc/kernels/rope_complex_and_cache_float16_t.cpp))
- `bfloat16_t`([rope_complex_and_cache_bfloat16_t.cpp](../../../csrc/kernels/rope_complex_and_cache_bfloat16_t.cpp))

按 `inputWithR.dtype` 单独判别([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpRopeComplex`/`XliteOpRopeComplexAndCache` dtype 校验段),内部统一升到 fp32 计算。

另有 `if constexpr (std::is_same_v<Dtype, float>)` 的 **fp32 分支**(无独立 `rope_complex_float` 实例;该分支为 `compressor_float` 内联本头文件的链路而设,见 [compressor.md](compressor.md) 的 issue #42 修复):fp32 输入已是计算 dtype,同型 `Cast` 不发射数据,故升精度改为逐 head 的 2D `DataCopy` 暂存、三处降精度写回改为 pitch 映射的 `DataCopy` 拷贝、cache 路径 rotate 改为整 head 原地 `Muls`(升/降精度往返对同型 Cast 为空,会把缩放丢掉)。对 2B 实例这些分支是死代码。

## 实现原理

实现位于 [csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h),C220/C310 向量核(`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫;奇偶分离按架构分叉,见「关键计算步骤」),token 级多 Block 并行:每个 block 处理 `index = (block_idx + block_num - coreOffset) % block_num` 起、步长 `block_num` 的 token([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `first = (int)((block_idx + block_num - coreOffset) % block_num)` token 循环段)。

### UB 内存布局

从地址 0 顺序排布([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 UB 布局分配段),全部按 `VECTOR_MAX_BYTESIZE` 对齐。token 循环消费的乒乓对(`inputUb`/`outUb`/`freqs`)为**裸 `__ubuf__` 指针**(数组元素按运行期 `curr` 取半会让张量 position 变运行期值、触发 `--cce-auto-sync`),各使用点经 `kernel_macro.h` 的 `UbView(ptr, elems)` 绑编译期 position 视图;GatherMask 原语消费的 fp32 缓冲(`inOutFP32`/`x_even`/`x_odd`/`cos`/`sin`)保持裸指针,供一次性绑定的 u32 视图(`inOutU32`/`xEvenU32` 等)与逐 token 重绑的 freqs u32 视图解引用;标量直接构造的局部槽(`vRemainUb`/`positionUb` 等)仍为 `LocalTensor`:

- `inputUb0/inputUb1`、`outUb0/outUb1`:输入/输出乒乓对,大小 `nLocalHeads * headBytes`(cache 模式为整 head 宽度,非 cache 模式仅 rope 宽度);
- `freqs0/freqs1`:频率表乒乓对;
- `vRemainUb`:head 中 rope 区以外部分的暂存(cache 模式整 head 加载时用);
- fp32 工作区:`inOutFP32`、`x_even`/`x_odd`、`cos`/`sin`、`x_even_cos`/`x_odd_sin`/`x_even_sin`/`x_odd_cos`(各 `ropeDim * nLocalHeads` 个 float);
- `positionUb`(maxCnt=256 个 uint64)、`slotMappingUb`(cache 模式):索引批量预取区;
- `rotateFp32Ub`:`doRotate && fullHeadLoad` 条件分配(`ROUND_UP(totalHeadFPBytes, VECTOR_MAX_BYTESIZE)`,整 head 的 fp32 暂存),供 cache 路径 `Cast→Muls(rotateScale)→Cast` 整 head 缩放使用(fp32 实例改原地 `Muls`,见「支持的数据类型」);`doRotate` 关闭或 `!fullHeadLoad` 时分配 0 字节([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `rotateFp32Ub` 条件分配段,关键字 `doRotate && fullHeadLoad`);
- `vgatherIndicesUb`(含 i32 视图 `vgatherIndicesI32Ub`)+ `interleavedUb`:仅 `outInterleaved` 路径的 Gather 索引表与交错暂存——`flatGather`(`ropeDim == 64`、`totalRepeat ≤ 255` 且表装得进剩余 UB)时为扁平表(每个向量 repeat 一行 64 项、含各 head 绝对偏移),否则为单头相对偏移表(每头 Gather 基址复用);交错暂存 `interleavedUb` 别名到 rope 数学死区 `x_odd_cos`(`ropeDim * nLocalHeads` 个 float,另绑 u32 视图 `interleavedU32` 作 Gather 目的),不额外占 UB。

`assert(off <= UB_SIZE - UB_GATHERMASK_GUARD)`(两处:rotateFp32Ub 分配后与 Gather 索引表分配后;`UB_GATHERMASK_GUARD`=4KB 顶部预留带,`csrc/kernels/kernel_macro.h` 的 `UB_GATHERMASK_GUARD`——dav_c310 的 `KmGatherMaskDintlv` count-mode squeeze 借用 UB 顶 32B 临时缓冲,该带在 dav_c310 上是活余量,dav_c220 上仅保持缓冲地址不变)保证布局可容纳。

### 数据流与流水线同步

每 token 一次乒乓切换(`curr = 1 - curr`),用 4 组事件(`EVENT_ID0+curr` 数据链、`EVENT_ID2+curr` freqs 链)驱动 MTE2→V→MTE3 三级流水([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `SetFlag<HardEvent::V_MTE2`/`MTE3` 预置初始 flags 段):

1. **索引批量预取**:每 256 个 token 从 GM 搬一批 `position`(及 cache 模式的 `slot_mapping`)到 UB,经共享 helper `CopyGmToUbufAligned`(32B 整倍走块计数 `DataCopy`,否则字节粒度 `DataCopyPad`),标量单元以 `GetPhyAddr` 裸解引用取用(position/slot 两个消费点,载荷与 `GetValue` 逐位一致、仅去掉其隐式 pipe 处理,读取次序由前置 `HardEvent::MTE2_S` 事件对保证;[csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `positionUb`/`slotMappingUb` 批量预取段),用 `HardEvent::S_MTE2`/`MTE2_S` 事件同步;
2. **输入搬入**:`DataCopy(UbView(inputUb[curr], headElems), GmView(inputView), DataCopyParams)` 按 `nLocalHeads` 个 burst、块步长 `srcStride` 装载([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `UbView(inputUb[curr], headElems), GmView(inputView)` 搬入段);cache 模式且 remain>0 时整 head 装载(`fullHeadLoad`),否则只装 rope 区;
3. **freqs 搬入**:`freqs[pos * ropeDim]` 行视图([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `freqsView` 搬入段);
4. **升精度**:单条 Level-0 `Cast<..., false>`(两 dtype 均为无舍入 `CAST_NONE` 升精度;`isSetMask=false` 读 ambient 全窗寄存器)把 rope 区升到 fp32,行距/输入行距 repeat stride 逐参平移([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中升精度 `Cast` 段;fp32 实例的同型 Cast 不发射数据,改走逐 head 的 2D `DataCopy` 暂存,见「支持的数据类型」);`fullHeadLoad` 时同时把 remain 区 `DataCopy(Local, Local, DataCopyParams)` 暂存到 `vRemain`([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `DataCopy(vRemainUb` 暂存段);
5. **计算**(纯向量指令,见下节);
6. **降精度写回**:非交错路径一次 Level-0 `Cast<..., false>`(f16 `CAST_NONE`/bf16 `CAST_RINT`,读 pair-math 恢复的全窗)转换全部头;交错路径在 `ropeDim == 64`(行与 head 对齐)、`totalRepeat ≤ 255` 且扁平表装得进剩余 UB 时(`flatGather`),一次多 repeat Level-0 `Gather`(全 1 位掩码、`dstRepStride=8`)把整 token 重排为 `[r0,i0,r1,i1,...]` 后再一次 `Cast` 整体转换(替代每头 `Gather`+`Cast`+双 `PipeBarrier` 串行链,该链是 prefill 交错路径的主导开销);其余形态(ropeDim 非 64、repeat 超 255、表超 UB)退回逐头循环(逐头 `Gather` 单 mask 元素计数形 + Level-0 `Cast<..., false>` 读 ropeDim 精确的 `headMask` 位窗——窗口在头循环外一次 `set_vector_mask(0x0, headMask[0])` pin、循环后恢复全窗,[csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `Gather`/`Cast` 降精度写回段);`fullHeadLoad` 时把 remain 区拷回输出缓冲;
7. **(可选)doRotate 缩放 + 写出**:`doRotate` 启用时先对旋转结果做 `Muls(rotateScale)` 缩放——非 cache 路径(`doRotate && !need_v_cache`)直接对 fp32 rope 区缩放,cache 路径(`doRotate && fullHeadLoad`)对整 head(含 remain)做 `Cast→Muls(rotateScale)→Cast` 缩放回原 dtype(fp32 实例无升/降精度可做,改为对整 head 原地 `Muls`,否则同型 Cast 对不发数据会把缩放丢掉)([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `doRotate` 缩放两段);随后写出([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 cache/output 写出段):cache 模式把整 head 写到 `v_cache + (slot / block_size) * MAX(vcacheStride, block_size*nLocalHeads*vdim) + (slot % block_size) * nLocalHeads * vdim`(经共享 helper `CopyUbufToGmAligned`,32B 整倍走块计数 `DataCopy`,否则字节粒度 `DataCopyPad`),若 `output_ptr` 非空再把 rope 区写到 output;非 cache 模式直接写 output。

### 关键计算步骤

全部在 fp32 域完成([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 fp32 计算段):

1. **奇偶分离**:`vreducev2`(双架构分叉——dav_c220 走 AscendC **GatherMask deprecated 1:1 形态**:impl 直发裸 vreducev2、零掩码副作用,窗口取调用方 ambient 掩码寄存器,由每 token 一条 kernel_macro.h 的 `SetMask(ropeDim)` 供给,调用组后无需恢复(后续 pair-math 的半窗 pin 直接覆写寄存器值);src1 显式同址绑定,勿用 4 参形态的 +4KB 派生哑指针(507035 越界实证)。dav_c310 无 1:1 `GatherMaskImpl`(原 `vlds DIST_DINTLV_B32`/Reg::DeInterleave 路径在当前 CANN 的 dav-c310-vec 后端无 lowering),改走 kernel_macro.h 的 **`KmGatherMaskDintlv`**:非弃用 AscendC GatherMask pattern 形态的 count-mode 软件 squeeze(reduceMode=true;bit 形态在 A5 上触发 "scalar instruction abnormal",禁用),几何与 c220 调用点一致,产出稠密前缀与 vreducev2 一致。该 squeeze 会在掩码寄存器留下瞬态 `(0, count)` 残留(helper 尾部的全掩码 + norm 恢复清掉),并借用 UB 顶 32B 临时缓冲(由 `UB_GATHERMASK_GUARD` 带覆盖))以 step=1/2 分别抽取偶数 lane(`x0,x2,...` → real)与奇数 lane(`x1,x3,...` → imag)——同时用于 freqs 表(得到交错的 cos/sin 序列)与输入([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 GatherMask 奇偶分离段);
2. **四组乘积**:Level-0 `Mul` 计算 `x_even*cos`、`x_odd*sin`、`x_even*sin`、`x_odd*cos`(head 间块步长 `half_rope_blocks`,表侧 `src1RepStride=0` 按行广播,[csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中四组 `Mul` 乘积段);
3. **复数乘法合成**(`inverse` 二选一,[csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `inverse` 复数乘法合成段):
   - 正向:`real = x_even*cos - x_odd*sin`(`Sub`),`imag = x_even*sin + x_odd*cos`(`Add`),其中 imag 写到 `inOutFP32 + ropeDim/2`;
   - 逆向:符号取反,即旋转 `-θ`。

四组乘积与合成均以 Level-0 位掩码 `halfMask`(原 `SetMask(ropeDim/2)` 寄存器值的逐位复现,低 `ropeDim/2` 条 fp32 lane)限制写宽:半窗每 token 以 `set_vector_mask(halfMask[1], halfMask[0])` pin 一次,链上 4 条 `Mul` 与 2 条 `Add`/`Sub` 均 `isSetMask=false` 读寄存器,链尾恢复全窗(供 doRotate `Muls` 与写回 `Cast` 读取)。

交错输出路径在 kernel 启动时填一张 Gather 索引表,按 `flatGather` 是否成立分两种:`ropeDim == 64`(行与 head 对齐)、`totalRepeat ≤ 255` 且表装得进剩余 UB 时用扁平表——表项为每个输出槽位的绝对源字节偏移(含各 head 基址),标量单元只填第 0 行模板 `indices[2k] = k*4`(real[k])、`indices[2k+1] = (half+k)*4`(imag[k]),其余行各用一条 Level-0 `Adds<int32_t, false>`(fullMask、单 repeat;flatGather 蕴含 ropeDim==64 恰为 int32 的一个全 repeat,覆盖 lane 集合与原 count=ropeDim 形态一致)加上 head 基址(把每次 launch 的标量开销限制在 O(nLocalHeads),decode 不为填表买单),之后每 token 一次多 repeat Level-0 `Gather` 把整 token 半分布局 `[r0..r31 | i0..i31]` 重排为 `[r0,i0,r1,i1,...]`;其余形态退回相对偏移表 + 每头一次 `Gather` 的逐头链([csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 中 `vgatherIndicesUb` 索引表填写与 `Gather` 重排两段)。

### AscendC 迁移注记(路线 A)

本算子已按路线 A 完成 CCE 内联 API → AscendC 迁移(函数骨架、UB 布局、逐行事件编排逐字节保持,仅替换调用表面):

- 搬运:`copy_gm_to_ubuf`(带 `srcGap` 的 `nLocalHeads` 多 burst)→ `DataCopy(Local, Global, DataCopyParams)` 字段平移;`CopyGmToUbufAligned`(position/slot/freqs)与 `CopyUbufToGmAligned`(vcache)r11 起恢复直调共享 helper(张量签名),32B 整除性分派(`DataCopy` 块计数 / `DataCopyPad` 字节粒度)由 helper 内部处理;`copy_ubuf_to_ubuf`(remain 暂存/写回)→ `DataCopy(Local, Local, DataCopyParams)`;
- 同步:`set_flag`/`wait_flag`/`pipe_barrier` → `SetFlag`/`WaitFlag<HardEvent::V_MTE2|MTE2_V|MTE3_V|V_MTE3|MTE3_MTE2|S_MTE2|MTE2_S|V_S|S_V>`/`PipeBarrier<PIPE_V|PIPE_ALL>`(事件 ID 含运行时 `EVENT_ID0+curr` 逐条平移);`set_atomic_none` → `SetAtomicNone`;`block_idx`/`block_num` 现用 CANN 裸名(期间曾改 `GetBlockIdx()`/`GetBlockNum()`,后随裸指针迁移统一回退,int64 语义不变);
- 寻址:token 循环的 UB 乒乓布局最终形态仍为裸指针(`reinterpret_cast<__ubuf__ T*>(off)`,偏移不变)——期间曾改 `LocalTensor(TPosition::VECCALC, addr, size)` 三参构造,后因乒乓数组运行期 position 触发 `--cce-auto-sync` 回归,恢复裸指针并逐使用点经 `kernel_macro.h` 的 `UbView(ptr, elems)` 绑编译期 position 视图;标量直接构造的局部槽(`positionUb`/`slotMappingUb`/`vgatherIndicesUb` 等)保持 `LocalTensor`;UB 标量读 position/slot 走 `GetPhyAddr` 裸解引用(次序由前置 `HardEvent::MTE2_S` 事件对保证);标量写(索引表第 0 行填写)仍为 `SetValue`;GM 基址为裸 `__gm__` 指针,行偏移在使用点经 `GmView(p + off)` 绑视图;inOut/交错暂存另绑 u32 视图供 Gather(源/目的按位型收集);
- 旋转核心走 **Level-0**:升精度/降精度 `vconv` 的行距 repeat stride(rope 区 pitch vs 输入行 pitch,cache 路径非规范)不可折叠 Level-2,`vconv_f162f32`/`vconv_f322f16`/`vconv_f322bf16r` → Level-0 `Cast(CAST_NONE/CAST_RINT)` + `UnaryRepeatParams` 逐参平移(升精度两 dtype 同为无舍入,收敛单条);四组乘积/合成的 `vmul`/`vsub`/`vadd` → Level-0 `Mul`/`Sub`/`Add`(表侧 `src1RepStride=0` 广播、半窗掩码均不可折叠 Level-2;`SetMask(ropeDim/2)` 的半窗值每 token 经 `set_vector_mask` pin 一次、链上调用 `isSetMask=false` 读寄存器、链尾恢复全窗,数组按 `{set_vector_mask 第 2 参, 第 1 参}` 排布,与 rope_and_cache 的 rotMask 同约定);
- **包络 repeat 计数(同为 Level-0 `isSetMask=false`)**:`vmuls`(doRotate 两路径)→ `Muls`,repeat = 原包络的 repeat 数(repeat × `VECTOR_MAX_NUM_OF_FP32` lane,块取整包络,尾 lane UB 残留与迁移前一致),读 pair-math 恢复/各写回路径留下的全窗寄存器;rotate 整 head 往返的 `vconv_*` → Level-0 `Cast<..., false>` 同包络(升精度两 dtype 收敛单条,降精度 f16 `CAST_NONE`/bf16 `CAST_RINT` 分支保留);
- **Gather**:`vgather`(扁平多 repeat 全掩码)→ Level-0 `Gather(dst, src, srcOffset, srcBaseOffset=0, 全 1 位掩码, repeat, dstRepStride=8)`(原绝对基址由 inOutU32 张量承载);逐头 count 掩码窗口形态 → 单 mask 元素计数形(R10 indexer_prepare 先例);窗口内 `vconv` → Level-0 `Cast<..., false>` 读 ropeDim 精确的 `headMask` 位窗(legacy `set_mask_count` + `set_vector_mask(0x0, ropeDim)` 计数窗的 norm 模式位掩码改写,恰好前 `ropeDim` 条 lane——子 64 的 ropeDim 不被 64 lane 固定窗多覆盖;窗口在头循环外 pin 一次、循环后恢复全窗);
- **保留的 raw CCE 表面**:`vreducev2` × 4 双架构分叉——dav_c220 走 AscendC **GatherMask deprecated 1:1 形态**(`GatherMask(dst, src0, src1 同址, pattern, GatherMaskParams)`;impl 直发裸 vreducev2、零掩码副作用,src1 显式同址绑定防 4 参形态 +4KB 派生哑指针越界(507035)),其消费的每 token `SetMask(ropeDim)` 亦保留;dav_c310 走 kernel_macro.h 的 `KmGatherMaskDintlv`(count-mode AscendC GatherMask pattern 形态:留下瞬态 `(0, count)` 残留,由 helper 尾部全掩码 + norm 恢复清掉;借用 UB 顶 32B 临时缓冲,`UB_GATHERMASK_GUARD` 带覆盖;原 `vlds DIST_DINTLV_B32` 路径在当前 CANN 无 lowering,已弃)。入口/出口的 `set_mask_norm()` + `set_vector_mask(-1,-1)` 两对保留(钉住 normal 模式与全掩码值,防同核前序内核残留 count 模式,并供 `isSetMask=false` 调用读取;其余向量调用为 Level-0 `isSetMask=false` 形态,半窗/逐头 cast 窗口各自 pin 并在退出前恢复全窗,各路径出口掩码态为 (norm, 全窗)),此前为复位非弃用立即数形态残留的 (0, mask) 而增设的循环内恢复行已随分叉删除、文件级 `#define UBA(T)`(indexer_prepare.h 经 include 本文件取用);
- 本内核无 `vsin`/`vcos`/三角函数指令:RoPE 由 host 预计算 freqs 复数表驱动,内核只查表 + 乘加,故 AscendC 的 `Sin`/`Cos`(vec_unary) 无迁移触点;
- `ROPE_COMPLEX_CACHE_FUNC_DEFINE` 入口宏、模板签名(含默认实参与 `nextCoreOffset` 出参,compressor/indexer_prepare/mla_prepare 直接调用)、`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫(CANN dual-arch 形态)与 `#else` 空桩保持原样。

### 测试参考

- [tests/kernels/test_rope_complex.py](../../../tests/kernels/test_rope_complex.py):非 cache 路径(n_local_heads=64,inverse × interleaved × (rope_dim, q_dim) 组合,含 doRotate+`muls` 组合的 rotate_activation 对拍),与 torch `view_as_complex` 复数乘对比;
- [tests/kernels/test_rope_complex_and_cache.py](../../../tests/kernels/test_rope_complex_and_cache.py):cache 路径(CXA `[remain|rope]` head_dim 512/128 与 MLA rope-only 64,n_local_heads=1,交错/半分 × doRotate),校验 vCache 逐 slot 与参考一致;另含 slot=-1 哨兵(跳过 paged 写)回归;
- 组合回归:[tests/kernels/test_mla_prepare.py](../../../tests/kernels/test_mla_prepare.py)(norm + 本内核 pe-cache 路径)、[tests/kernels/test_indexer_prepare.py](../../../tests/kernels/test_indexer_prepare.py)(长序列 `is_long` 走已迁 indexer_prepare + 本内核多头扁平 Gather 路径,含 `minPosition=top_k` 跳行)。

### 片上缓冲分配与占用汇总(AIV UB)

[csrc/kernels/rope_complex_and_cache.h](../../../csrc/kernels/rope_complex_and_cache.h) 的 `rope_complex_and_cache` 在 kernel 主体内以 `off` 偏移累进方式运行期排布全部 UB 缓冲,每个槽位按 `VECTOR_MAX_BYTESIZE=256B` 向上对齐,容量由 `assert(off <= UB_SIZE - UB_GATHERMASK_GUARD)` 守护(两处:rotateFp32Ub 分配后与 Gather 索引表分配后;4KB 顶部预留带 `UB_GATHERMASK_GUARD`,见「UB 内存布局」)。本算子为纯向量核,仅使用 UB,硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB([csrc/kernels/kernel_param.h](../../../csrc/kernels/kernel_param.h) 的 `UB_SIZE`)。dtype 记法:`Dtype` 为 input 模板实参(fp16/bf16,均 2B),UB 布局与 dtype 无关,单占用列。典型配置取 MLA Q-RoPE 的容量上界形状:ropeDim=64、nLocalHeads=64(每 token rope 元素数 64×64=4096)、非 cache 纯计算路径、半分输出(outInterleaved=false)、doRotate=false;cache 路径(nLocalHeads 断言为 1)占用远低,见要点。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
| --- | --- | --- | --- | --- | --- |
| `inputUb0`/`inputUb1` | (nLocalHeads, ropeDim) = (64, 64)(非 cache 仅装 rope 区) | Dtype | 2(事件0/1) | `ROUND_UP(ropeDim*nLocalHeads*sizeof(Dtype),256B)` = 8192 B | 16384 |
| `freqs0`/`freqs1` | ropeDim 个 float | float | 2(事件2/3) | `ROUND_UP(ropeDim*4,256B)` = 256 B | 512 |
| `outUb0`/`outUb1` | (64, 64) | Dtype | 2(事件0/1) | 同 input | 16384 |
| `vRemainUb` | (vdim−ropeDim)×nLocalHeads 个 Dtype(cache 模式) | Dtype | 1 | `ROUND_UP(totalVRemainBytes,256B)` | 0(非 cache 不分配) |
| `inOutFP32` | ropeDim×nLocalHeads 个 float = 4096 | float | 1 | `ROUND_UP(ropeDim*nLocalHeads*4,256B)` = 16384 B | 16384 |
| `x_even` | 同上 | float | 1 | 同上 | 16384 |
| `x_odd` | 同上 | float | 1 | 同上 | 16384 |
| `cos` | 同上 | float | 1 | 同上 | 16384 |
| `sin` | 同上 | float | 1 | 同上 | 16384 |
| `x_even_cos` | 同上 | float | 1 | 同上 | 16384 |
| `x_odd_sin` | 同上 | float | 1 | 同上 | 16384 |
| `x_even_sin` | 同上 | float | 1 | 同上 | 16384 |
| `x_odd_cos` | 同上 | float | 1 | 同上 | 16384 |
| `positionUb` | 256 个 uint64 | uint64 | 1 | `ROUND_UP(256*8,256B)` = 2048 B | 2048 |
| `slotMappingUb` | 256 个 uint32(cache 模式) | uint32 | 1 | `ROUND_UP(256*4,256B)` = 1024 B | 0(非 cache 不分配) |
| 交错暂存 `interleavedUb`(仅 outInterleaved) | ropeDim×nLocalHeads 个 float | float | - | 别名 `x_odd_cos`(rope 数学死区,转换点前已死) | 0(不额外占 UB) |
| `vgatherIndicesUb`(仅 outInterleaved) | flatGather 时 ropeDim×nLocalHeads、否则 ropeDim 个 uint32 | uint32 | 1 | `ROUND_UP(ropeDim*nLocalHeads*4,256B)`(flatGather)/`ROUND_UP(ropeDim*4,256B)`(逐头) | 0 |
| `rotateFp32Ub`(仅 doRotate && fullHeadLoad) | vdim×nLocalHeads 个 float | float | 1 | `ROUND_UP(totalHeadFPBytes,256B)` | 0 |
| **合计** | | | | | **182784** |

**占用汇总**(vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
| --- | --- | --- | --- |
| UB(每 AIV) | 192 KB | 182784 B | 93.0% |

要点:

- **容量上界由非 cache 的 Q-RoPE 路径决定**:9 个 fp32 工作槽(`inOutFP32`、`x_even`/`x_odd`、`cos`/`sin`、四组乘积)合计 147456 B,占总占用的 80.7%,是绝对大头——复数旋转全程在 fp32 域展开的代价;
- **上界来源**:ropeDim=64、nLocalHeads=64(每 token 4096 个 rope 元素)时总占用 182784 B(178.5 KiB),正是 [csrc/kernels/kernel_param.h](../../../csrc/kernels/kernel_param.h) 的 `ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN=4096`(注释「Conservative BF16 Q RoPE budget for 192 KiB UB (178.5 KiB at ropeDim=64)」)的出处;host 侧把多头 Q 按 `headsPerTile = MAX(1, ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN/ropeHeadDim)` 切成不超过上界的 tile([csrc/model.cpp](../../../csrc/model.cpp) 的 `XModel::ForwardAttnMLAV2DsaCp`,关键字 `ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN / _c.ropeHeadDim`),保证每 token rope 元素数 ≤ 4096;
- cache 路径占用远低于上界(nLocalHeads 断言为 1):CXA kv 写(vdim=512、ropeDim=128、outInterleaved=true)14080 B,MLA rope-only pe cache(vdim=ropeDim=64)6912 B;`outInterleaved` 输出的交错暂存别名到 rope 数学死区 `x_odd_cos`、不额外占 UB,额外仅 `vgatherIndicesUb` 一槽——`flatGather`(`ropeDim` 与 256B 行对齐、repeat 数 ≤ 255 且表装得进剩余 UB)时为 `ropeDim×nLocalHeads` 扁平表(上界配置 64×64 达 16KB、装不下即回退),否则为 `ropeDim` 项相对偏移表(上界配置 256 B);`doRotate && fullHeadLoad` 再加整 head 的 fp32 暂存;
- 容量守护仅 kernel 断言 `assert(off <= UB_SIZE - UB_GATHERMASK_GUARD)`(两处,debug 构建生效;`UB_GATHERMASK_GUARD`=4KB 顶部预留带,`csrc/kernels/kernel_macro.h`——dav_c310 的 count-mode squeeze 借用 UB 顶 32B 临时缓冲,该带是活余量;dav_c220 上仅保持布局稳定),host 无等价校验,上界依赖上述切头约束。
