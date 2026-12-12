# unpack_activation

## 功能概述

MSD(Mixed-precision Split-activation Decomposition,W4A8)管线的第二步:把 INT8 激活按字节拆成低 4bit / 高 4bit 两部分,打包成 INT4-packed 的交错双行布局。数学基础是恒等式 `INT8 = high_nibble × 16 + low_nibble`:

- 高 nibble:`floor(x / 16)`,值域 [-8, 7],算术右移天然带符号;
- 低 nibble:`x & 0x0F` 得 [0, 15] 的无符号值,再减 8 映射到 [-8, 7];这个 "-8" 偏移由下游 `msd_merge_dequant` 的 scale_bias(每列 `8 × Σ W_int4×w_scale`)补偿。

输入 `[m, k]` INT8(每字节含相邻两个 INT4 值),输出 `[2m, k/2]` INT8(每字节含两个 INT4):对输入第 r 行,输出第 `2r` 行放低 nibble 序列、第 `2r+1` 行放高 nibble 序列(相邻行交错)。这样激活被分解为两组 INT4,可走 INT4×INT4 的 cube 矩阵乘,再在 `msd_merge_dequant` 中合并还原。

## 输入输出参数

Python 入口 `unpack_activation(rt, input, output)`(`csrc/_C.cpp` 的 `UnpackActivation`,关键字 `m.def("unpack_activation"`)。kernel 签名见 `csrc/kernels/unpack_activation.h` 的 `unpack_activation`:

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| act_packed | 输入 | `[m, k]` | int8 | 量化后的激活;每字节 = 低4bit(偶数列 INT4,无符号 0-15)+ 高4bit(奇数列 INT4,带符号) |
| act_out | 输出 | `[2m, k/2]` | int8(INT4-packed) | 交错布局:token r 的低 nibble → 行 2r,高 nibble → 行 2r+1;每字节两个 4bit |
| m | 标量 | - | uint32_t | 输入行数,host 传 `input.shape[0]` |
| k | 标量 | - | uint32_t | 输入列数(字节数),host 传 `input.shape[1]`,要求偶数(host 校验) |

测试参考:[tests/kernels/test_unpack_activation.py](../../../tests/kernels/test_unpack_activation.py),覆盖 `[20, 64]`、`[100, 6144]`、`[20000, 2048]`;参考实现强调高 nibble 必须用算术右移(floor)而非截断除法,否则负数会破坏 `x = high×16 + (low&0xF)` 恒等式。

## 支持的数据类型

- `int8_t`(INT8 → INT4-packed INT8;[unpack_activation_int8_t.cpp](../../../csrc/kernels/unpack_activation_int8_t.cpp))

host 校验 `input.dtype == INT8 && shape 为 2D && shape[1] % 2 == 0`(`csrc/op.cpp` 的 `XliteOpUnpackActivation`,关键字 `input.shape[1] % 2 == 0`)。

## 实现原理

实现位于 [csrc/kernels/unpack_activation.h](../../../csrc/kernels/unpack_activation.h),函数 `unpack_activation`(入口符号 `unpack_activation_int8_t` 由 `UNPACK_ACTIVATION_FUNC_DEFINE` 宏展开)。

### 分块与多 Block 并行

- 无 k 切块,整行一次搬入(`k_pad = ROUND_UP(k, 256)` 按 INT8 向量粒度对齐);
- 行间按 block 跨步认领:每个 block 处理 `n = ceil((m - block_idx) / block_num)` 行,行号自 `block_idx` 起按 `block_num` 跨步推进(`csrc/kernels/unpack_activation.h` 的 `unpack_activation`,关键字 `uint32_t n = (m - block_idx + block_num - 1) / block_num`),输入/输出各 ping-pong。

### tile overlap 三级解耦流水

每个 block 对自己认领的行做三级重叠:迭代 `i` 同时执行 `store(i-1)` ∥ `load(i+1)` ∥ `compute(i)`(`csrc/kernels/unpack_activation.h` 的 `unpack_activation`,关键字 `store row (i-1)`/`Load row (i+1)`/`Compute row (i)` 注释块)。关键在于 **MTE2/MTE3 的 DMA 指令先于 V 的 `WaitFlag` 下发**:V 即便阻塞在等待上,已派发的 load/store 仍在推进,使访存与计算真正重叠。结构为 prologue(载入第 0、1 行并算第 0 行)→ 稳态循环(store 上一行 + 预取下一行 + 计算当前行)→ epilogue(store 末行)→ drain 清算残留 flag(`csrc/kernels/unpack_activation.h` 的 `unpack_activation`,关键字 `Prologue`/`Steady state`/`Epilogue`/`Drain` 注释块)。

### UB 内存布局(`csrc/kernels/unpack_activation.h` 的 `unpack_activation`)

各段为 `__ubuf__` 裸指针(0 起累进字节偏移绑定),使用点经 `UbView`(kernel_macro.h)钉常量 position 视图——成员 tensor 对象会把 position 洗成运行期值、激活 DataCopy/转换包装的 auto-sync(63385ec0);双 dtype 复用的槽位(输入/low_and 的 int8+int16 视图、输出的 int4b_t+int8 视图)在使用点经同一地址的指针 cast 重绑视图。

| 缓冲 | 大小 | 用途 |
|---|---|---|
| in_buf_0 / in_buf_1 | k_pad (int8) | 输入行 ping-pong |
| low_and_buf | k_pad (int8) | `x & 0x0F` 结果 |
| work_fp16 | k_pad × half | 低 nibble 的 fp16 工作区 |
| vand_mask | k_pad × half 槽(int16 视图) | 0x0F0F 掩码 |
| fp16_buf | k_pad × half | 原值 fp16,后用作高 nibble fp16 |
| out_low_0/1, out_high_0/1 | kh_pad (int8) | 低/高 nibble 的 INT4-packed 输出 ping-pong(kh_pad = ROUND_UP(k/2, 256)) |

### 流水线同步(MTE2 / V / MTE3)

三管线事件协议,`eid = EVENT_ID0/1` ping-pong,循环前预置 4 条 `SetFlag`(每 eid 两个方向):`V→MTE2` 各一条把两个 in 缓冲标记为已释放(首次 `unpack_load` 不阻塞),`MTE3→V` 各一条把两个 out 缓冲标记为空闲(首次 `unpack_compute` 不阻塞);结尾对称地以 4 条 `WaitFlag` 排空残余事件:

- `unpack_load`:`WaitFlag<HardEvent::V_MTE2>(eid)` 等 V 释放 in 缓冲 → GM→UB → `SetFlag<HardEvent::MTE2_V>(eid)` 就绪;
- `unpack_compute`:`WaitFlag<HardEvent::MTE2_V>(eid)` 等输入就绪;`And`/`Cast` 读完输入后 `SetFlag<HardEvent::V_MTE2>(eid)` 释放 in 缓冲;`WaitFlag<HardEvent::MTE3_V>(eid)` 等上一轮 store 回收 out 缓冲,INT4 打包(`Cast(CAST_NONE)`/`Cast(CAST_FLOOR)`)后 `SetFlag<HardEvent::V_MTE3>(eid)` 交给写出;
- `unpack_store`:`WaitFlag<HardEvent::V_MTE3>(eid)` 等输出就绪 → 两行 UB→GM → `SetFlag<HardEvent::MTE3_V>(eid)` 回收 out 缓冲。

`vand_mask` 常量在循环外一次性 `Duplicate` 生成:以 int16 视图写 0x0F0F,使 int8 数据按 16bit 字与掩码对齐做按位与(`csrc/kernels/unpack_activation.h` 的 `unpack_activation`,关键字 `0x0f0f`)。

### 关键计算步骤(`csrc/kernels/unpack_activation.h` 的 `unpack_activation`)

对输入行 x(int8,k 字节,每字节两个 INT4):

1. **低 nibble 路径**:`And(low_and_i16, in_i16, 0x0F0F 掩码)`(int16 视图)得每字节两个 [0,15] 的 nibble → `Cast(CAST_NONE)` 转 fp16([0.0, 15.0])→ `Adds(-8.0)` 平移到 [-8, 7];
2. **高 nibble 路径**:`Cast(CAST_NONE)`(int8→half)转 fp16 → `Muls(0.0625)` 即除以 16,fp16 乘法配合 cast 的舍入实现 floor 语义,得 [-8, 7];
3. **INT4 打包**:`Cast(out_low, work_fp16, CAST_NONE)` 把低 nibble fp16 打包为 INT4-packed(`out_low`),`Cast(out_high, fp16_buf, CAST_FLOOR)` 把高 nibble fp16 打包(`out_high`;FLOOR 即原 `f` 变体舍入);
4. **写出**:`unpack_store` 经 32B 分派的 `DataCopy`/`DataCopyPad` 把低/高两行分别写到 `act_out + (2r)·(k/2)` 与 `act_out + (2r+1)·(k/2)`(`csrc/kernels/unpack_activation.h` 的 `unpack_store`)。

### AscendC 迁移说明(路线 A)

内核已从 CCE 内联 API 迁移到 AscendC 官方 API(路线 A:保结构换 API)。函数骨架、三级解耦流水编排、`UNPACK_ACTIVATION_FUNC_DEFINE` 入口宏(launch stub 签名不变)全部保留;守卫初始为 `__DAV_C220_VEC__`,后续统一扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构;UB 偏移布局与迁移前逐字节一致。替换映射(逐条与 dav_c220 实现核对,Level-0 调用落到同一条 CCE 指令、同 stride):

| 原 CCE | AscendC | 说明 |
|---|---|---|
| `__ubuf__` 裸指针 + `reinterpret_cast` 双视图 | 保持 `__ubuf__` 裸指针成员 + 使用点 `UbView(cast 指针, numel)` 重绑(输入/low_and 槽经 `(__ubuf__ int16_t *)` 重绑 int16 视图,输出槽经 `(__ubuf__ int4b_t *)` 重绑 INT4 视图,同地址);初版迁移引入的 LocalTensor 成员/形参已回退(63385ec0 auto-sync 修复) | ping-pong 槽以裸指针数组传递(`unpack_load`/`unpack_compute`/`unpack_store` 形参同步改回 `__ubuf__` 指针) |
| `__gm__` 行指针 `packed_gm + gm_row * k` | 保持 `__gm__` 裸指针 + `GmView(指针 + 偏移)` 视图(搬运实参构造) | |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`(共享 helper) | 恢复共享 helper 张量化直调(32B 整倍数 → 块计数 `DataCopy`;否则 → 字节粒度 `DataCopyPad`,分派内置) | int8 绑定下 pad 分支落 `align_b8` 原语,搬运字节与原内联三分派一致;load 传 `k` 字节、store 传 `k_half` 字节 |
| `vand(dst, s0, s1, rep, 1,1,1,8,8,8)` | `And<int16_t, false>(dst, s0, s1, fullMask, int16_rep, BinaryRepeatParams(1,1,1,8,8,8))` | Level-0 `isSetMask=false` 读入口 pin 的全窗;dav_c220 实现即同一条 `vand`,stride {1,1,1,8,8,8} |
| `vconv_s82f16(dst, src, rep, 1,1,8,4)` | `Cast<half, int8_t, false>(dst, src, RoundMode::CAST_NONE, fullMask, fp16_rep, UnaryRepeatParams(1,1,8,4))` | Level-0;int8→half 仅支持 CAST_NONE |
| `vmuls` / `vadds` | `Muls<half, false>` / `Adds<half, false>`(fullMask + fp16_rep) | 标量算子,Level-0 读入口 pin 的全窗 |
| `vconv_f162s4` / `vconv_f162s4f` | `Cast<int4b_t, half, false>(…, CAST_NONE, fullMask, fp16_rep, …)` / `Cast<int4b_t, half, false>(…, CAST_FLOOR, …)` | Level-0;S4 打包 cast 的 dst 用 `int4b_t` LocalTensor;无后缀=CAST_NONE、`f`=CAST_FLOOR |
| `vector_dup(mask, 0x0f0f, rep, 1,1,8,0)` | `Duplicate<int16_t, false>(mask, 0x0f0f, fullMask, int16_rep, …)` | Level-0 读入口 pin 的全窗 |
| `set_flag` / `wait_flag` / `pipe_barrier(PIPE_V)` | `SetFlag` / `WaitFlag<HardEvent::A_B>` / `PipeBarrier<PIPE_V>` | 事件编排逐条平移,eid 仍为 EVENT_ID0/1 |
| `set_atomic_none()` + `set_mask_norm()` + `set_vector_mask(-1,-1)` | `SetAtomicNone()` + legacy 内建 mask 两行**恢复**(紧跟原子设置) | 入口两行升级为全窗 pin:unpack_compute 的 7 个包络调用与 vand_mask `Duplicate` 均以 Level-0 `isSetMask=false` 读该 pin(不再逐调用自发射掩码);恢复入口 mask 亦防前序算子残留 count 模式 |
| `GetBlockIdx()` / `GetBlockNum()` | CANN 内建 `block_idx` / `block_num`(int64_t,语义不变) | |

计数语义取**包络计数**(Level-0 repeat 实参 × 每 repeat lane 数,即 `fp16_rep × VECTOR_MAX_NUM_OF_FP16` 与 `int16_rep × VECTOR_MAX_NUM_OF_INT16`),不取精确 `k`:迁移前的 repeat 写法把 [k, k_pad) 的垃圾 lane 一并算进并写进 out 缓冲 padding 区(INT4 打包按 64B 整行写),GM 写出恒为字节精确,两种计数对 GM 结果一致,但改精确计数属行为变更(S4 双输入交替场景实证有 FAIL 风险),按迁移纪律保持包络。同理,`And` 的 int16 包络(2×kh_pad 字节)可越过 low_and_buf 的 k_pad 字节上界写进 work_fp16 头部,越界部分随后被同一 `unpack_compute` 内的 `Cast` 整体覆写(读侧 in_buf 越界仅为读相邻缓冲的垃圾尾),均不产生可见影响——这是迁移前即存在的包络副作用,行为原样保持。

验证(Ascend910B3 / CANN 9.1.0,迁移前后二进制各跑一遍):`tests/kernels/test_unpack_activation.py` 三场景 `[20,64]`/`[100,6144]`/`[20000,2048]` 全 PASS;非对齐探针 `[8,130]`(load pad、store 奇数字节 65)/`[5,34]`/`[3,96]`(load 32B 整块、store pad)迁移前后均 PASS,字节粒度搬运路径行为一致;固定 seed 的 7 组 shape 输出与迁移前基线**逐位一致**(`torch.equal`)。UB 包络(9×k_pad + 4×kh_pad)与迁移前一致。

注意 k_pad 与 fp16 缓冲按 k 字节分配:一个 int8 字节展开成一个 fp16 值(两个 nibble 各一个),fp16 视图下 `fp16_rep = k_pad / VECTOR_MAX_NUM_OF_FP16`。

### 边界处理

- k 非 256 整数倍时计算侧 pad 到 k_pad(向量指令粒度),搬运/写出按真实 `k` / `k/2` 字节;
- 每行产出 2 行输出,GM 写地址按 `k_half = k/2` 字节行距计算,天然对齐到字节边界。

### 片上缓冲分配与占用汇总(AIV UB)

`unpack_activation`(`csrc/kernels/unpack_activation.h`)入口处从 UB 偏移 0 一次性排布全部缓冲:3 个 int8 输入/掩码缓冲与 3 个 fp16 工作区按 `k_pad = ROUND_UP(k, VECTOR_MAX_NUM_OF_INT8)` 定长,4 个 INT4-packed 输出缓冲按 `kh_pad = ROUND_UP(k/2, VECTOR_MAX_NUM_OF_INT8)` 定长,`assert(off <= UB_SIZE)` 是唯一的容量断言。dtype 记法:模板实参(`UNPACK_ACTIVATION_FUNC_DEFINE` 的 `dtype`,实例 `int8_t`)只决定入口符号,内部固定 int8→half 双通路,UB 布局单一,单占用列。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,C220 侧 196608B)。典型模型配置:MSD W4A8 管线的 hiddenSize 量级,取 k=6144(测试最大列 [100, 6144]),k_pad=6144、kh_pad=3072。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `in_buf_0`/`in_buf_1` | k_pad | int8_t | 2(事件 EVENT_ID0/1,MTE2↔V) | `k_pad` B | 12288 |
| `low_and_buf` | k_pad | int8_t | 1 | `k_pad` B | 6144 |
| `work_fp16` | k_pad | half | 1 | `k_pad*sizeof(half)` B | 12288 |
| `vand_mask` | k_pad | int16_t(原 half 槽) | 1 | `k_pad*sizeof(half)` B | 12288 |
| `fp16_buf` | k_pad | half | 1 | `k_pad*sizeof(half)` B | 12288 |
| `out_low_0`/`out_low_1` | kh_pad | int8_t(INT4-packed) | 2(事件 EVENT_ID0/1,V↔MTE3) | `kh_pad` B | 6144 |
| `out_high_0`/`out_high_1` | kh_pad | int8_t(INT4-packed) | 2(与 `out_low` 同 eid) | `kh_pad` B | 6144 |
| **合计** | | | | | **67584** |

**占用汇总**(字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB(每 block) | 192 KB | 67584 B | 34.4% |

要点:

- 布局对 k 定长,总占用 = 9×k_pad + 4×kh_pad;`assert(off <= UB_SIZE)` 给出整行输入的硬上界 k=17664(此时占用 194816 B,99.1% 顶满),MSD 典型 hiddenSize(≤8K)余量充足;
- 三个 fp16 工作区(`work_fp16`/`vand_mask`/`fp16_buf`,合计 36864 B)占 54.5%,是占用大头——int8→fp16 的逐元素展开(1B→2B)使 fp16 侧缓冲天然双倍;
- 输入/输出各两份乒乓(in 缓冲 MTE2↔V、out 缓冲 V↔MTE3,共用 EVENT_ID0/1 两条 eid),循环前 4 条 `SetFlag` 预置使首拍不阻塞;断言即容量来源,host 侧无 UB 相关校验。
