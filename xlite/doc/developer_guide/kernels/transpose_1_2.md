# transpose_1_2

## 功能概述

对 3 维张量的维度 1 和维度 2 进行转置,即 `[dim0, dim1, dim2] -> [dim0, dim2, dim1]`,等价于 PyTorch 的 `input.transpose(1, 2)`。主要用于注意力计算前后 Q/K 张量的布局变换(如 `[batch, seq_len, channels]` 与 `[batch, channels, seq_len]` 之间的转换)。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| input | 输入 | `[dim0, dim1, dim2]` | float16 / bfloat16 | 源张量,行主序连续存储 |
| output | 输出 | `[dim0, dim2, dim1]` | float16 / bfloat16 | 转置结果,与 input 同 dtype |
| dim0 | 标量 | - | uint32_t | 批次大小(不参与转置) |
| dim1 | 标量 | - | uint32_t | 输入的第 1 维长度 |
| dim2 | 标量 | - | uint32_t | 输入的第 2 维长度 |

## 支持的数据类型

- `float16_t`([transpose_1_2_float16_t.cpp](../../../csrc/kernels/transpose_1_2_float16_t.cpp))
- `bfloat16_t`([transpose_1_2_bfloat16_t.cpp](../../../csrc/kernels/transpose_1_2_bfloat16_t.cpp))

## 实现原理

实现位于 [csrc/kernels/transpose_1_2.h](../../../csrc/kernels/transpose_1_2.h),采用 Ascend C 类封装风格(`Transpose_1_2` 类,Init / CopyIn / Compute / CopyOut / Process 五段式)。

### 分块策略

- 以 `16×tileDim1 × 16×tileDim2`(`tileDim1 = tileDim2 = 8`,即 128×128)的二维块为处理单元,沿 dim1、dim2 双重循环切块(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::Process`,关键字 `for (uint32_t i = 0; i < dim1; i += 16 * tileDim1)`)。
- 块间用 `aivCnt` 轮转计数将块轮流分配给各个 AIV core(`aivCnt % block_num != block_idx` 则跳过),实现多 Block 并行(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::Process`,关键字 `aivCnt`)。
- 尾部不足整块时计算 `padDim1` / `padDim2` 补齐量,拷贝时通过 `DataCopyPadExtParams` 处理边界(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::Process`,关键字 `padDim1` / `padDim2`)。

### UB 内存布局

UB 被均分为 4 份,两份输入 ping-pong 缓冲(`VECIN`)+ 两份输出 ping-pong 缓冲(`VECOUT`),每份 `UB_SIZE / 4`(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::Init`,关键字 `inBuf` / `UB_SIZE / 4`)。ping-pong 交替使用,实现搬运与计算的流水重叠。

### 三级流水

每个 tile 依次执行,通过事件标志同步 MTE2(搬入)→ V(计算)→ MTE3(搬出)三级流水:

1. **CopyIn**:`DataCopyPad` 从 GM 搬入 `inBuf[ping]`,按 `blockCount × blockLen` 分块描述源矩阵,`srcStride` 跳过行间不搬运部分(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::CopyIn`)。
2. **Compute**:用 `TransDataTo5HD` 指令完成 16×16 矩阵的片上转置。对块内每个 `tileDim1` 行,构造 16 个源/目的 `LocalTensor` 列表,一次指令完成 16 列的同时转置;`dstRepStride = tileDim1 * 16`、`srcRepStride = 1` 控制转置后的排布(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::Compute`,关键字 `TransDataTo5HD`)。
3. **CopyOut**:`DataCopyPad` 将转置结果从 `outBuf[ping]` 写回 GM,输出侧的 `blockCount` / `blockLen` / stride 与输入侧互换(维度 1、2 角色对调),`dstStride = dim1 * 2 - blockLen` 反映输出行距(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::CopyOut`)。

同步链:`MTE3→MTE2`(缓冲空闲)、`MTE2→V`(数据就绪)、`V→MTE3`(结果就绪),各用 `EVENT_ID0 + ping` 区分 ping/pong 两组事件(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::CopyIn` / `CopyOut`,关键字 `SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + ping)`)。

### 边界处理

- `padDim1`、`padDim2` 分别记录 dim1、dim2 方向的补齐元素数,搬入时尾部 pad、搬出时裁剪;
- `CopyIn` 的 `dstStride = padDim2 / 16` 与 `padParams` 中的 `padDim2 % 16` 配合,保证 UB 内数据 32B 对齐的同时不引入脏数据(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::CopyIn`,关键字 `dstStride = padDim2 / 16`)。

### 测试参考

[tests/kernels/test_transpose_1_2.py](../../../tests/kernels/test_transpose_1_2.py):对 batch 1~8、seq_len 2^0~2^12、fp16/bf16 组合验证,与 `torch.transpose(1, 2)` 对比。

### 片上缓冲分配与占用汇总(AIV UB)

`Init`(`csrc/kernels/transpose_1_2.h` 的 `Transpose_1_2::Init`)静态把 UB 四等分:输入两份 `inBuf[0]`/`inBuf[1]`(`TPosition::VECIN`)与输出两份 `outBuf[0]`/`outBuf[1]`(`TPosition::VECOUT`)各占 `UB_SIZE / 4`,自偏移 0 顺序排布,槽位编译期固定、与输入规模无关。硬件容量基准(910B/dav C220,NpuArch 2201):AIV UB 预算取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV block 各持一份独立 UB、布局相同。dtype 记法:模板参数 `Dtype` 只决定实例化入口,缓冲与搬运均按 `half`(2B)处理(`LocalTensor<half>` 硬编码),fp16 与 bf16 两条路径布局完全相同,占用单列。典型配置取注意力 Q/K 布局变换(如 `[4, 4096, 64×128]`,nHeads=64、headDim=128,fp16/bf16 同取):处理块恒为 `16×tileDim1 × 16×tileDim2` = 128×128,单块数据 128×128×2 = 32768 B,占用不随配置变化。

**AIV UB(预算 `UB_SIZE=192KB`)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `inBuf[ping]` | `(16×tileDim1, 16×tileDim2)` = (128, 128) | half | 2(事件0/1) | `UB_SIZE / 4` | 98304 |
| `outBuf[ping]` | `(16×tileDim2, 16×tileDim1)` = (128, 128) | half | 2(事件0/1) | `UB_SIZE / 4` | 98304 |
| **合计** | | | | | **196608** |

**占用汇总**(占用 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB | 192 KB | 196608 B | 100% |

要点:

- **UB 静态四等分、恰好占满 192KB**:槽位由 `UB_SIZE / 4` 编译期固定,占比恒为 100%,与输入规模、dtype 均无关;
- 单块实际数据仅 32768 B,约为槽位(49152 B)的 2/3,余量来自固定划分而非数据需求,不存在运行期动态扩缩;
- 无运行期断言或 host 侧容量校验:tile 尺寸(`tileDim1 = tileDim2 = 8`)硬编码,`Init` 一次排定全部缓冲;
- 乒乓以 `EVENT_ID0 + ping` 区分两组事件,MTE2→V→MTE3 三级流水在 `inBuf`/`outBuf` 各两份之间轮转(见上文「三级流水」)。

## AscendC 迁移说明(路线 A)

本内核原已采用 AscendC 类封装风格(`GlobalTensor` / `DataCopyPad` / `TransDataTo5HD`),2026-11 按路线 A(保结构换 API)清除残留 CCE 内联接口:保留原函数骨架、UB 四段布局与 ping-pong 流水编排,仅逐条替换调用,迁移前后数值逐位一致。

### 替换清单

| 残留 CCE | AscendC 替换 | 说明 |
|---|---|---|
| `set_atomic_none()` | `SetAtomicNone()` | Init 防御性初始化 |
| `set_flag` / `wait_flag(PIPE_A, PIPE_B, EVENT_ID0 + ping)` | `SetFlag` / `WaitFlag<HardEvent::A_B>(EVENT_ID0 + ping)` | 10 处逐条平移;A=设置侧、B=等待侧,与 CCE 参数顺序一致(`MTE3_MTE2` / `MTE2_V` / `V_MTE3`),三条同步链与双缓冲编排不变 |
| Init 默认构造后手填 `address_.logicPos/.bufferAddr` | `LocalTensor<half>(TPosition, addr, size)` 三参构造 | UB 四段布局字节偏移不变(0 / `UB_SIZE/4` / `UB_SIZE/2` / 3×`UB_SIZE/4`);三字段一次绑齐,顺带修复原 `dataLen` 未初始化的问题 |

有意保留项:

- `set_mask_norm(); set_vector_mask(-1, -1);`: `TransDataTo5HD` 在 dav_c220 落到裸 `scatter_vnchwconv_b16` 指令(Level-0 形态,调用链内无 mask 自管理),依赖此处建立的全局 mask 状态;r11 起入口 mask 两行为全仓统一口径,不可删除。
- `DumpBufferIndex(__ubuf__ float *, ...)` 调试桩:签名由共享 `debug.h` 的 `DumpBuffer(__ubuf__ T *, ...)` 接口决定,本内核内无调用点。
- `TRANSPOSE_1_2_FUNC_DEFINE` 入口宏、launch stub 签名、`__DAV_C220_VEC__`/`__DAV_C310_VEC__` 双架构守卫与 `#else` 空桩分支不变。

### 行为 / UB 包络

UB 布局与迁移前逐字节一致(四等分各 `UB_SIZE / 4`,占用仍为 196608 B / 100%);唯一元数据差异是 `inBuf`/`outBuf` 的 `address_.dataLen` 由未初始化垃圾值变为真实槽位大小,设备路径不消费该字段,无行为影响。

### 验证结果

[tests/kernels/test_transpose_1_2.py](../../../tests/kernels/test_transpose_1_2.py) 全部 208 个场景(bfloat16/float16 × batch 1~8 × seq_len 2^0~2^12)迁移前后均 PASS,无行为差异。

### 预存在缺陷

- 无已知预存在缺陷;`dataLen` 垃圾值问题已随三参构造消除(非设备可见行为变化)。
