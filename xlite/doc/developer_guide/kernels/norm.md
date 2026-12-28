# norm

## 功能概述

归一化算子族,一个 kernel 通过 `NormKind` 枚举(`csrc/kernels/kernel_param.h` 的 `NormKind` 枚举)统一实现三种归一化:

- **Rms(RMSNorm)**:`y = x / sqrt(mean(x^2) + eps) * weight (+ bias)`,对每个 norm 段(每 head 或每 token)按均方根归一化;
- **Layer(LayerNorm)**:`y = (x - mean) / sqrt(variance + eps) * weight + bias`,先减均值再除以标准差;
- **L2(L2Norm)**:`y = x / sqrt(sum(x^2) + eps)`,不除以 n,直接按 L2 范数归一化,无仿射。

同一 kernel 还支持多种模式:纯归一化、带 weight/bias 仿射、variance-only(只算方差,供 TP 先 AllReduce 再归一化的两阶段 rmsnorm_full 流程)、AddAndRmsNorm 融合(残差加 + 归一化)、以及可选的 fp32 输出;`useNorm && !outFp32` 时还可选地把归一化结果按 paged slot 写一份到 KV cache(供 `mla_prepare` 等融合算子复用,支持 dim-0 pitch,见下文「(可选)写 KV cache」步骤)。

## 输入输出参数

Python 侧入口:`rmsnorm / rmsnorm_with_bias / rmsnorm_variance_only / layernorm / l2norm`(`csrc/_C.cpp` 的 pybind `m.def("rmsnorm"` 等 norm 绑定块)。以 kernel 签名(`csrc/kernels/norm.h` 的 `norm<Dtype>` 签名)为准(下表仅列公开/Python 侧参数;内部模板的 `kcache`/`slot_mapping`/`block_size`/`coreOffset`/`nextCoreOffset` 等 plumbing 参数见下文「(可选)写 KV cache」步骤,公开 `norm_*` 导出符号经 `NORM_FUNC_DEFINE` 固定传 `nullptr/nullptr/0/0/0/nullptr` 不暴露):

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| input | 输入 | `[token_num, in_step]` | float16 / bfloat16 | 输入矩阵,行主序;实际参与计算的是从 `in_start_offset` 起、每行 `norm_dim * cnt_per_token` 个元素 |
| addInOut | 输入/输出 | 同 input | 同 input | 残差缓冲,仅 AddAndRmsNorm 使用;先读入与 x 相加并写回,再对相加结果归一化 |
| weight | 输入 | `[norm_dim]` | 同 input | 仿射缩放(γ),Rms/Layer 可选,L2 恒为空 |
| bias | 输入 | `[norm_dim]` | 同 input | 仿射偏置(β),可选 |
| output | 输出 | `[token_num, out_step]` | 同输入 或 float32 | 归一化结果;`outFp32=true` 时为 fp32 |
| variance | 输入(可选) | `[token_num, 1]` | float32 | 为空时内部算方差;非空时读入已 AllReduce 的方差(按 `1/tpSize` 缩放后使用)。variance-only(useNorm=false)模式下每段方差以 fp32 写出到 output,本参数恒只读 |
| token_num | 标量 | - | uint32_t | token(行)数,host 传 `in.shape[0]` |
| norm_dim | 标量 | - | uint32_t | 单次归一化的维度(每 head 维度或整行维度) |
| norm_eps | 标量 | - | float | ε,加在方差上防除零 |
| kind | 标量 | - | int | NormKind 枚举值:0=Rms, 1=Layer, 2=L2 |
| cnt_per_token | 标量 | - | uint32_t | 每行内独立归一化的段数(如 MHA qkNorm 时每 head 一段) |
| in_step / out_step | 标量 | - | uint32_t | 输入/输出行步长(元素数),host 传 `in.shape[1]` / `out.shape[1]` |
| in_start_offset / out_start_offset | 标量 | - | uint32_t | 行内起始列偏移,支持在同一行内对不同列段做归一化 |
| useNorm | 标量 | - | bool | true=完整归一化;false=variance-only 模式 |
| tpSize | 标量 | - | uint32_t | 张量并行规模,用于把 AllReduce 后的方差和除回均值 |
| kcacheStride | 标量 | - | uint32_t | 写 cache 路径的 kcache dim-0 跨度(元素数),与 kcache/slot_mapping/block_size(默认传 nullptr/nullptr/0)配套;连续 cache 时等于 block_size × norm_dim × cnt_per_token(即 total_dim)的乘积,非连续时由宿主(如 mla_prepare 传 `MAX(kCache.stride[0], blockSize*kvLoraRank)`)传入,kernel 内层再做 `MAX(kcacheStride, block_size*total_dim)` 钳制 |
| outFp32 | 标量 | - | bool | 输出是否为 fp32 |

测试参考:[tests/kernels/test_rmsnorm.py](../../../tests/kernels/test_rmsnorm.py)(`[64, 8192]`、带 stride 的 `DIM=128, CNT=8`)、[tests/kernels/test_layernorm.py](../../../tests/kernels/test_layernorm.py)、[tests/kernels/test_l2norm.py](../../../tests/kernels/test_l2norm.py)、[tests/kernels/test_rmsnorm_full.py](../../../tests/kernels/test_rmsnorm_full.py)(variance-only + all_reduce + apply 三步)。

## 支持的数据类型

- `float16_t`([norm_float16_t.cpp](../../../csrc/kernels/norm_float16_t.cpp))
- `bfloat16_t`([norm_bfloat16_t.cpp](../../../csrc/kernels/norm_bfloat16_t.cpp))

host 侧要求输入为 FP16/BF16,输出为同 dtype 或 FP32(`csrc/op.cpp` 的 `XliteOpRmsNorm` dtype 分派块);计算全程在 fp32 进行。

## 实现原理

实现位于 [csrc/kernels/norm.h](../../../csrc/kernels/norm.h),模板函数 `norm<Dtype>`(`csrc/kernels/norm.h` 的 `norm<Dtype>`)。另有一个大维度分块变体 `rmsnorm_noaffine_tiled`(`csrc/kernels/norm.h` 的 `rmsnorm_noaffine_tiled`)。

### 总体数据流

GM → (MTE2) → UB 输入缓冲 → (V pipe) 经 kernel_macro.h `ConvertInput`(`CAST_NONE` 无舍入升精度)升 fp32 → 向量计算 → 经 `ConvertOutput` 降精度转回 Dtype → (MTE3) → GM。UB 内所有中间计算都在 fp32 上进行,保证精度。`Dtype=float` 时升/降精度转换是空操作(`ConvertInput`/`ConvertOutput` 对 fp32 不发射指令),输入暂存(calc0)与输出暂存(out)改走普通 UB→UB `DataCopy`(in/calc0、out/calc1 均按 32B 取整到同一长度,单 burst 覆盖;不暂存会残留上一行旧值)——当前 host 仅以 FP16/BF16 输入 launch,float 分支为模板预留。

### 分块与多 Block 并行

- **主路径**:一个 token(一行中 `norm_dim * cnt_per_token` 的整段)一次性搬入 UB,不按 norm_dim 切块。因此 UB 需容纳 `total_dim = norm_dim * cnt_per_token` 个元素的双缓冲,大 hidden_size(如 8192)时 fp32 计算缓冲约占大头。
- **多 Block 并行**:按 token 循环跨 step 分配,`for (loop = first; loop < token_num; loop += uint32_t(block_num))`(`csrc/kernels/norm.h` 的 `norm<Dtype>`),`block_idx` 不同的 AIV 处理不同 token。`coreOffset` 机制(`csrc/kernels/norm.h` 的 `norm<Dtype>`,关键字 `first = (block_idx + block_num - coreOffset)`)让多次 norm 调用(如 qk_rms_norm 的 Q/K 两段、mla_prepare 的三段)在同一批核上接力,行号从上次结束位置继续轮转,避免每次都从 block 0 起跳造成负载不均;kernel 结束时通过 `nextCoreOffset = (coreOffset + token_num) % block_num` 把终点交回调用者(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 `nextCoreOffset` 写回段)。
- **大维度分块路径** `rmsnorm_noaffine_tiled`:当 `useNorm && !weight && norm_dim > 6144 && cnt_per_token == 1 && kind == Rms`(`csrc/kernels/norm.h` 的 `norm<Dtype>`,关键字 `rmsnorm_noaffine_tiled` 派发条件)时启用,专用于超大 hidden_size 的无仿射 RMSNorm(如 MHA qkNormFull 的 variance 阶段)。按 `tileDim = 8192` 分两遍扫描:第一遍累加 `sum(x^2)` 得标量,第二遍重读 GM 做 `y = x * rsqrt(sum/n + eps)`(行约 32KB,重读代价低)。该路径 UB 只需约 96KB,避开单次整行搬入的 UB 压力。

### UB 内存布局(主路径,`csrc/kernels/norm.h` 的 `norm<Dtype>`)

| 缓冲 | 大小 | 用途 |
|---|---|---|
| in[0] / in[1] | `ROUND_UP(total_dim*sizeof(Dtype), 32)` ×2 | 输入 ping-pong |
| out[0] / out[1](或 out_float[0..1]) | 同上 ×2 | 输出 ping-pong;outFp32 时为 fp32 尺寸 |
| in_variance_float[0..1] | fp32 尺寸 ×2 | 仅有 variance 输入时分配 |
| calc0 / calc1 | `ROUND_UP(total_dim*4, 32)` ×2 | fp32 计算缓冲(calc0=x,calc1=平方和/均值) |
| weight_calc / bias_calc | fp32 尺寸 | 仿射参数,加载一次后按 cnt_per_token 复制扩展 |

weight/bias 先 `DataCopy` 搬入 UB 再升 fp32:`Dtype=float` 时直接 UB→UB `DataCopy`(权重已是 fp32,无需转换),其余 dtype 经 `Cast(..., CAST_NONE, ...)` 升 fp32(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 weight/bias 搬入升 fp32 段);当前 host 仅以 FP16/BF16 输入 launch(norm_float16_t / norm_bfloat16_t),故 float 分支为预留、实际走 `Cast`。再对 `cnt_per_token > 1` 的情况用 UB→UB `DataCopy` 在段间复制(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 `cnt_per_token > 1` 段间复制段),避免每行重复从 GM 搬运。

### 流水线同步

MTE2(搬入)/ V(计算)/ MTE3(搬出)三管线,事件标志协议:

- `V→MTE2`(EVENT_ID0/1):输入缓冲空闲,可发起下一次 GM→UB 搬运;
- `MTE2→V`:数据就绪,可以转换/计算;
- `V→MTE3`(EVENT_ID0/1):输出缓冲就绪;`MTE3→V`:输出缓冲已被搬出、可复用。

输入、输出各自 ping-pong(`inCurr`/`outCurr` 翻转,`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 `inCurr`/`outCurr` 翻转两处),搬入下一行与搬出上一行同当前行计算重叠。kernel 末尾 `WaitFlag` 收干净所有事件并 `PipeBarrier<PIPE_ALL>()`(`csrc/kernels/norm.h` 的 `norm<Dtype>` 末尾收尾)。标量回读(如 sum 后取段首元素)通过 `SetFlag/WaitFlag<HardEvent::V_S>(EVENT_ID0)` 同步 S 管线,随后裸解引用 `__ubuf__` 指针读取——主路径经 `duplicate_item` 内部 `*(reinterpret_cast<__ubuf__ float*>(calc_norm.GetPhyAddr()))`,tiled 路径直接 `sum_sq += *calc` / `float sqrt_val = *scalar`(载荷与 `GetValue` 逐位一致、仅去掉其隐式 pipe 处理;`csrc/kernels/norm.h` 的 `norm<Dtype>` / `rmsnorm_noaffine_tiled` 中标量回读同步)。

### 关键计算步骤

1. **(可选)残差加**:`addInOut` 非空时搬入第二路数据,`Add(calc0, calc1, calc0)` 后先降精度 `Cast` 写回 addInOut,再继续归一化(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 addInOut 残差加段)。
2. **LayerNorm 减均值**:`Muls` 乘 `1/n` → `reduce_sum` 逐段求和得 mean → `duplicate_item` 把段内标量广播 → `Sub` 减去均值(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 `NormKind::Layer` 减均值段)。
3. **方差**:`Mul` 平方;`kind != L2` 时再 `Muls` 乘 `1/n`(RMSNorm 除以维度,L2Norm 不除);`reduce_sum` 逐段归约到段首元素(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中平方/方差段)。若传入 variance,则直接读入 GM 方差并 `Muls` 乘 `1/tpSize`(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 variance 输入分支,关键字 `divTpSize`)——对应 rmsnorm_full:本 rank 方差 AllReduce 后求和,除以 tpSize 还原全局均值。
4. **归一化**:`Adds` 加 eps → `Sqrt` → `duplicate_item` 广播 → `Div` 除(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中归一化段);Level-0 位掩码 `mask[]={0x1,0x0}` + 段距 `repeat_stride` 只对每段首元素做 eps/sqrt 类运算(原 `SetMask(1)` 形态;lane-0 窗口在 `Adds`/`Sqrt` 对前 `set_vector_mask` pin 一次、两条调用 `isSetMask=false` 读寄存器,对后恢复全窗供 `Duplicate`/`Div` 链读取)。
5. **仿射**:`Mul(weight)`、`Add(bias)`(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中仿射段)。
6. **输出**:useNorm 时降精度 `Cast` 转 Dtype 写 GM(outFp32 时 fp32 直写);variance-only(useNorm=false)时只把每段方差(fp32)写出(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中输出写出段)。
7. **(可选)写 KV cache**:kcache/slot_mapping/block_size 非空时,归一化结果按 `slot_mapping` 的平坦 `slot_idx` 以 `block_size` 分解为块号/块内偏移,按 `block * MAX(kcacheStride, block_size*total_dim) + block_offset * total_dim` 定位,额外写一份到 paged cache(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 need_cache 写 KV cache 段);`kcacheStride` 为 kcache 的 dim-0 跨度(元素数),连续 cache 时等于 `block_size * total_dim`,非连续时由宿主传入(mla_prepare 传 `MAX(kCache.stride[0], blockSize*kvLoraRank)`,kernel 内层再做一次 `MAX(kcacheStride, block_size*total_dim)` 钳制)。该路径目前由 mla_prepare 等调用方使用,`norm_*` 导出符号固定传 nullptr(`csrc/kernels/norm.h` 的 `NORM_FUNC_DEFINE` 宏,关键字 `nullptr, nullptr, 0, 0, 0, nullptr`)。

`reduce_sum`(`csrc/kernels/norm.h` 的 `reduce_sum`)对 `norm_dim == 128` 走快速路径:先一条 Level-0 `Add<..., false>`(读调用方 ambient 全窗)折半,再逐段 `WholeReduceSum<..., false>`(底层即单条 `vcadd`,结果落在段首);其他维度调用通用 `ReduceSum`(`csrc/kernels/kernel_macro.h` 的 `ReduceSum`,逐层树归约:每层一条 `WholeReduceSum` 把各 64 lane 段折到段首,尾部非整段 lane 经 `Duplicate` 补零后再折;有 LocalTensor 与裸 `__ubuf__ Dtype*` 两个重载,裸指针重载内部经 `UbView` 绑视图,`reduce_sum` 的非 128 维度分支即以裸指针调用)。`duplicate_item`(`csrc/kernels/norm.h` 的 `duplicate_item`)经 S 管线以 `GetPhyAddr` 裸解引用读段首标量(次序由相邻 `V_S` 事件对保证)后 Level-0 `Duplicate<..., false>` 广播整段。

### 边界处理

- 尾部 token 数不是 block_num 整数倍时,循环条件自然让部分 AIV 空转;`token_num < block_num` 时通过 coreOffset 相关的进入条件(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 `token_num >= block_num` 进入条件)保证只有持有有效行的核参与。
- `rmsnorm_noaffine_tiled` 中尾 tile(`dCur < tileDim`)按实际长度搬算(`csrc/kernels/norm.h` 的 `rmsnorm_noaffine_tiled` 尾 tile 段);`outFp32` 时输出按 float 类型的 `__gm__` 裸指针(同基址、fp32 元素偏移)经 `GmView` 寻址,避免 dtype 指针按 sizeof(Dtype) 缩放导致错位(`csrc/kernels/norm.h` 的 `rmsnorm_noaffine_tiled` 中 outFp32 寻址说明)。
- L2Norm 无 weight/bias(host 侧 `XliteOpL2Norm` 固定传空);variance-only(useNorm=false)模式要求无仿射参数,由断言保证(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 `assert(useNorm || (!weight && !bias))`);addInOut 与 outFp32 互斥(`csrc/kernels/norm.h` 的 `norm<Dtype>` 中 `assert(!(addInOut && outFp32))`)。

### Host 侧调用

`csrc/op.cpp` 的 `XliteOpRmsNorm` / `XliteOpLayerNorm` / `XliteOpL2Norm` / `XliteOpAddAndRmsNorm`:`XliteOpRmsNorm` / `XliteOpLayerNorm` / `XliteOpL2Norm` / `XliteOpAddAndRmsNorm` 分别以不同 `kind`、`useNorm`、仿射参数组合 launch 同一个 `norm_<dtype>` kernel,grid 为 `PickMinBlockNum(rt.aivNum, in.shape[0])`(即 `min(aivNum, token_num)`,token 数少于核数时按 token 数收敛;`XliteOpRmsNorm`/`XliteOpLayerNorm`/`XliteOpL2Norm`/`XliteOpAddAndRmsNorm` 一致,见 `csrc/auto_tuner.h` 的 `PickMinBlockNum`),`outFp32 = (out.dtype == FP32)`。

### 片上缓冲分配与占用汇总

主路径 `norm<Dtype>` 与大维度分块路径 `rmsnorm_noaffine_tiled`(`csrc/kernels/norm.h` 的 `norm<Dtype>` / `rmsnorm_noaffine_tiled`)各自在函数入口把 UB 自偏移 0 顺序累进排布,容量唯一守卫是 kernel 断言 `assert(off <= UB_SIZE)`;host 侧(`csrc/op.cpp` 的 `XliteOpRmsNorm`)只校验 dtype、不限制 norm_dim。硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE=196608`,4KB×48 bank),本算子为纯 AIV 向量算子,不使用 L1/L0A/L0B/L0C。dtype 记法:模板实参 `Dtype` 为输入/输出元素类型,fp16/bf16 两个实例(`norm_float16_t` / `norm_bfloat16_t`)均为 2B,UB 布局相同、占用不分列;全部中间计算在 fp32 上。典型配置取两组:带仿射整行 RMSNorm(norm_dim=8192、cnt_per_token=1,即 `tests/kernels/test_rmsnorm.py` 的 `[64, 8192]` 用例)与逐 head qkNorm(headDim=128、cnt_per_token=8,total_dim=1024,即同测试 `DIM=128, CNT=8` 用例)。

**UB(主路径 `norm<Dtype>`,预算 `UB_SIZE=192KB`)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | RMSNorm 8192 占用(B) | qkNorm 128×8 占用(B) |
|---|---|---|---|---|---|---|
| `in` | `(total_dim,)` | Dtype | 2(事件0/1) | `ROUND_UP(total_dim*sizeof(Dtype),32)` | 32768 | 4096 |
| `out` | `(total_dim,)` | Dtype | 2(事件0/1) | 同 `in`(useNorm 且非 outFp32 时分配) | 32768 | 4096 |
| `out_float` | `(total_dim,)` | float | 2(事件0/1) | `ROUND_UP(total_dim*4,32)`(outFp32 输出或 variance-only 时分配) | —(未分配) | —(未分配) |
| `in_variance_float` | `(total_dim,)` | float | 2(事件0/1) | 同 `out_float`(仅 variance 输入非空时分配) | —(未分配) | —(未分配) |
| `calc0` | `(total_dim,)` | float | 1 | `ROUND_UP(total_dim*4,32)` | 32768 | 4096 |
| `calc1` | `(total_dim,)` | float | 1 | 同上 | 32768 | 4096 |
| `weight_calc` | `(total_dim,)` | float | 1(加载一次) | 同上 | 32768 | 4096 |
| `bias_calc` | `(total_dim,)` | float | 1(加载一次) | 同上 | 32768 | 4096 |
| **合计** | | | | | **196608** | **24576** |

`addInOut` 残差路径复用 `in` 槽暂存第二路输入,不新增槽位;`weight_calc`/`bias_calc` 不论仿射参数是否为空都常驻分配。variance 输入路径(rmsnorm_full 的 apply 阶段)额外分配 `in_variance_float` 两个 fp32 槽,总占用升至约 32×total_dim:total_dim=6144 时合计恰为 196608 B(100%,见 [qk_rms_norm.md](qk_rms_norm.md)),total_dim=8192 时为 262144 B、超出 UB 断言失败。

**UB(大维度分块路径 `rmsnorm_noaffine_tiled`,预算 `UB_SIZE=192KB`;tileDim=8192,同取 norm_dim=8192、Dtype 2B、非 outFp32)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `in0`/`in1` | `(tileDim,)` | Dtype | 2(事件0/1) | `ROUND_UP(tileDim*sizeof(Dtype),32)` | 32768 |
| `calc` | `(tileDim,)` | float | 1 | `ROUND_UP(tileDim*4,32)` | 32768 |
| `out0`/`out1` | `(tileDim,)` | Dtype | 2(事件2/3) | 同 `in`(outFp32 时为 fp32 尺寸) | 32768 |
| `scalar` | `(1,)` | float | 1 | `ROUND_UP(sizeof(float),32)` | 32 |
| **合计** | | | | | **98336** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级(路径/形态) | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(主路径,带仿射 RMSNorm 8192) | 192 KB | 196608 | 100% |
| UB(主路径,逐 head qkNorm 128×8) | 192 KB | 24576 | 12.5% |
| UB(大维度分块路径,norm_dim=8192) | 192 KB | 98336 | 50.0% |

要点:

- **带仿射整行 RMSNorm 是 UB 的顶格形态**:total_dim=8192 时主路径合计恰 196608 B(100%),四个 fp32 计算槽(`calc0`/`calc1`/`weight_calc`/`bias_calc`)占 131072 B(67%)是绝对大头——fp32 中间计算保证精度的直接代价;host 侧不限 norm_dim,超过 8192 的带仿射整行(如 total_dim=12288 时合计 294912 B)将由 `assert(off <= UB_SIZE)` 拒绝。
- **variance 输入路径多两个 fp32 槽**:占用约 32×total_dim,段宽 6144(如 MiniMax-M2 qkNormFull Q 段 48 头×128)恰满 192KB,是 qkNormFull apply 的容量上限;不带 variance 输入的 plain qkNorm 同段宽仅 147456 B(75%)。
- **大维度分块路径是 norm_dim>6144 无仿射 RMSNorm 的自动分流**:两遍扫描把 8192 维的占用压到 98336 B(50%),代价是第二遍重读 GM;outFp32 输出时 `out0`/`out1` 翻倍为 fp32 尺寸,合计 131104 B(66.7%)。
- 逐 head 小段(128×8)仅占 12.5%,UB 余量充足;两 dtype 实例占用完全相同。

## AscendC 迁移说明(路线 A:保结构换 API)

`csrc/kernels/norm.h` 已由 CCE 内联 API 迁移到 AscendC 官方 API:保留原函数骨架、UB 字节偏移布局(占用表不变)、`SetFlag`/`WaitFlag` 手工流水编排、`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫(CANN dual-arch 形态)与 `NORM_FUNC_DEFINE` 入口宏(`#else` 空桩不变,launch stub `aclrtlaunch_norm_float16_t`/`aclrtlaunch_norm_bfloat16_t` 签名不变),数值与迁移前逐位一致。本算子特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| `reduce_sum` / `duplicate_item` 共享 helper | **签名保留 `__ubuf__ float*`**(indexer_prepare/indexer_prepare_c8/mla_prepare_c8 以裸指针调用,归 norm 轮次迁移的"CCE 签名壳 + AscendC 内芯"形态):内部经 `reinterpret_cast<uint64_t>` 取窗口偏移后按 3 参构造绑 `LocalTensor` 视图 |
| `reduce_sum` 的 `norm_dim==128` 快速路径 | 折半 `vadd` → Level-0 `Add(..., mask[2] 全 1, cnt_per_token, BinaryRepeatParams{1,1,1,16,16,16})`(非连续 repStride 不可折叠 count;`isSetMask=false` 读调用方 ambient 全窗);逐段单条 `vcadd` → `WholeReduceSum<..., false>(..., fullMask, 1, 1, 1, 8)`(张量化形态,impl 直落同一条 `vcadd(dst, src, 1, 1, 1, 8, 0)`);其他维度的 kernel_macro.h `ReduceSum` 树归约原样保留(签名与分治结构保留;内部张量化:逐层 `WholeReduceSum`、尾部补齐 `Duplicate`) |
| `duplicate_item` 的 `vector_dup` | Level-0 `Duplicate<..., false>(dst, val, fullMask, repeat, ...)`(`isSetMask=false` 读调用方 ambient 全窗;repeat × 64 lane 包络);S→V 标量事件对平移为 `SetFlag/WaitFlag<HardEvent::S_V>` |
| `convert_input`(升精度) | 直调共享 helper `ConvertInput`(f16/bf16 均为无舍入升精度 `CAST_NONE`,repeat 包络);weight 的 `Dtype=float` 特例保留 UB→UB `DataCopy` |
| `convert_output`(降精度) | 直调共享 helper `ConvertOutput`(内部 `constexpr` 按 dtype 选 RoundMode:f16 `CAST_NONE`/bf16 `CAST_RINT`——两 mode 数值同为就近舍入,CANN RoundMode 文档语义;拼写分派仅因 dav_c220 无 f32→bf16 `CAST_NONE` 实现);写入 repeat 包络 |
| `SetMask(1)` + 段距 strided `vadds`/`vsqrt` + 末尾掩码恢复 | Level-0 位掩码形态 `Adds`/`Sqrt<..., false>(..., mask[2]{0x1,0x0}, cnt_per_token, UnaryRepeatParams{1,1,repeat_stride,repeat_stride})`(repStride 截断语义与 CCE uint8 形参一致);lane-0 窗口以 `set_vector_mask` 在对前 pin 一次、两条调用 `isSetMask=false` 读寄存器,对后恢复全窗供 `duplicate_item`/`Div` 链读取——kernel 退出时掩码状态为 (norm, 全窗) |
| tiled 路径的 `SetMask(1)` + repeat-1 `vector_dup`/`vsqrt` | `SetMask(1)` pin 一次 lane-0 窗口 + Level-0 `Duplicate`/`Sqrt<..., false>`(`laneMask`、单 repeat),对后 `ResetMask()` 恢复全窗(单 lane 标量链折叠) |
| `vadd`/`vsub`/`vmul`/`vdiv`/`vmuls`(连续全掩码 repeat 型) | `Add`/`Sub`/`Mul`/`Div`/`Muls<..., false>` Level-0(`fullMask` 实参、repeat 包络,读入口 pin 的全窗寄存器);variance 输入的 repeat=1 `vmuls` 同为单 repeat Level-0 |
| `copy_gm_to_ubuf`/`copy_ubuf_to_gm`(块计数单 burst) | count 形态 `DataCopy`(count = len_burst×32/sizeof(Dtype),字节等价) |
| `copy_gm_to_ubuf_align_b16`(variance 4B 标量读) | `DataCopyPad(..., DataCopyExtParams(1, 4, 0, 0, 0), DataCopyPadExtParams<float>())`:float 绑定落 b32 原语(原 b16),同 4 字节 |
| `copy_ubuf_to_gm_align_b16`(outFp32/variance-only 写出) | UB→GM `DataCopyPad(..., DataCopyExtParams(1, bytes, 0, 0, 0))`(blockLen 字节语义) |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(tiled 路径) | r11 起恢复直调共享 helper(张量签名;现在调用点从裸 `__ubuf__`/`__gm__` 指针经 `UbView`/`GmView` 构造视图传入):32B 整倍走块计数 `DataCopy`,否则字节粒度 `DataCopyPad`,由 helper 内部分派 |
| `copy_ubuf_to_ubuf`(weight/bias 段间复制、outFp32 暂存) | `DataCopy(dst, src, DataCopyParams{1, lenBurst, 0, 0})`(字段同值) |
| GM 标量读 `*((__gm__ uint32_t*)slot_mapping + loop)` | 迁移期 `slotMappingGm.GetValue(loop)`;现回归裸指针下标 `slotMappingGm[loop]`(空指针形参仅持有不读,受 `need_cache` 守卫) |
| UB 标量读 `*calc` / `*scalar` | 裸解引用:`duplicate_item` 段首经 `GetPhyAddr`(`*(reinterpret_cast<__ubuf__ float*>(calc_norm.GetPhyAddr()))`),tiled 两遍的 sum/sqrt 回读直接 `*calc`/`*scalar`(载荷与 `GetValue` 逐位一致、仅去掉其隐式 pipe 处理,次序由相邻 `V_S` 事件对保证) |
| `block_idx` / `block_num` | `block_idx` / `block_num`(迁移期短暂改用 `GetBlockIdx()`/`GetBlockNum()`,现按 CANN 重命名回归原生全局量,均为 int64_t) |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::...>`(V_MTE2/MTE2_V/V_MTE3/MTE3_V/V_S/S_V/S_MTE3,设置侧-等待侧与 CCE 参数序一致)/ `PipeBarrier<PIPE_V>()`/`PipeBarrier<PIPE_ALL>()`,编排逐条平移 |
| 入口 `set_mask_norm()`+`set_vector_mask(-1,-1)` | **保守保留**(保留判据):本内核含 Level-0 位掩码调用(只写掩码值不切模式),须防同核上一 kernel 残留 count 模式,并把全窗值 pin 进寄存器供全部 `isSetMask=false` 调用读取 |

计数语义:Level-0 `isSetMask=false` 调用(Add/Mul/Muls/Sub/Div/Duplicate/Sqrt 等)mask 实参加入口 pin 的全窗值、repeat 取原包络(repeat×64,可达维度上包络=精确;超出精确长度的包络 lane 刷新的是与迁移前相同的陈旧 UB lane,GM 写回恒为字节精确);dtype 转换经 `ConvertInput`/`ConvertOutput` 走 repeat 形态,写入范围与包络一致(repeat 上界受 `assert(off <= UB_SIZE)` 的 UB 布局约束,2B dtype 下 total_dim≤8192 即 repeat≤128)。GM 侧双类型指针:同一 output 基址按实际写出 dtype 持 `__gm__ Dtype*`(cast 路径)与 `__gm__ float*`(outFp32/variance-only)两个裸指针,使用点经 `GmView` 构造视图。

验证:`tests/kernels/test_rmsnorm.py`(8 场景:8192 tiled±bias ×2dtype、128×cnt8±bias ×2dtype 含 in/out_start_offset)、`test_layernorm.py`(2)、`test_l2norm.py`(4:8192/128 ×2dtype)、`test_add_and_rmsnorm.py`(2:6144 残差路径)、`test_rmsnorm_full.py`(2:variance-only + apply,`pytest -m multi_npu`)、下游组合 `test_mla_prepare.py`(6 场景 ALL PASS,norm+rope_complex_and_cache[已迁])、`test_indexer_prepare.py`(104 场景全 match,norm+muls[已迁]+rope_complex[已迁] 组合)、加测 `test_compressor.py`(18 PASS,compressor.h[已迁] 调用 norm 的组合;仅迁移后跑,对 torch 参照自校验)——迁移前基线与迁移后均 PASS 且场景行逐行一致(迁移前后日志场景行逐行一致;clang-format 定稿后又全量重跑一遍,全过)。

## 多组 FP32 输出

`outFp32` 路径按 `cnt_per_token` 拷贝全部 head/group 的归一化结果。
多组 RMSNorm 输出可直接交给 `silu_gate_mul`，避免先舍入到 BF16/FP16。
`tests/kernels/test_silu_gate_mul.py` 校验多组 norm/gate 组合。
