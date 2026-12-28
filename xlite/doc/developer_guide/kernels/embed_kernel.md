# embed_kernel

## 功能概述

带词表切分的 embedding 查表:对每个 token id,若其落在本 rank 的词表区间 `[emb_start_idx, emb_end_idx)` 内,则从权重矩阵中取出对应行写入输出;否则输出全零行。配合 TP 部署时,各 rank 只持有 `vocab_size / tp_size` 行切片,区间外置零后由上层 `all_reduce` 求和得到完整 embedding(见 `tests/kernels/test_embed.py` 的参考实现段,关键字 `F.embedding` 与 `all_reduce`;以及 `csrc/model.cpp` 的 `XModel::ForwardParallelEmbed`)。

## 输入输出参数

Python 接口:`embed(rt, weight, in_, out, start, end)`(`XliteOpEmbed`,见 `csrc/op.cpp` 的 `XliteOpEmbed`)。

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| x(weight) | 输入 | `[emb_end_idx - emb_start_idx, dim]` | float16 / bfloat16 | 本 rank 的词表切片权重,行 `row - emb_start_idx` 对应全局 token id `row` |
| y(in) | 输入 | `[batch_size]` | int32 | token id 序列(全局词表编号) |
| z(out) | 输出 | `[batch_size, dim]` | 同 weight | embedding 结果;区间外 token 为全零行 |
| dim | 标量 | - | uint32 | embedding 维度(即 hidden_size),要求能被 16 整除(见 `csrc/kernels/embed_kernel.h` 的 `embed_kernel` 模板函数,关键字 `dim % 16`) |
| batch_size | 标量 | - | uint32 | token 数 |
| emb_start_idx / emb_end_idx | 标量 | - | uint32 | 本 rank 词表区间 `[start, end)`,host 由 `vocab_size / world_size * rank` 推得 |
| tp_size | 标量 | - | uint32 | `tp_size > 1` 时区间外行写零;`tp_size == 1` 时所有 id 都在区间内,跳过写零路径 |

## 支持的数据类型

- `float16_t`([embed_kernel_float16_t.cpp](../../../csrc/kernels/embed_kernel_float16_t.cpp))
- `bfloat16_t`([embed_kernel_bfloat16_t.cpp](../../../csrc/kernels/embed_kernel_bfloat16_t.cpp))

要求 embed 权重与 out dtype 一致(见 `csrc/op.cpp` 的 `XliteOpEmbed`,关键字 `EachXDtype`)。

## 实现原理

实现位于 [csrc/kernels/embed_kernel.h](../../../csrc/kernels/embed_kernel.h),dav C220/C310 向量核(`#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫,非向量核平台为空桩)上的极简行搬运 kernel,不做任何数值计算。

### 多 Block 并行

`for (index = block_idx; index < batch_size; index += block_num)`:token 级条带化分配,每个 AIV core 处理一批不相交的 token(见 `csrc/kernels/embed_kernel.h` 的 `embed_kernel` 模板函数,关键字 `index += block_num`)。

### UB 内存布局

占 UB 头部三块、各 `dim` 个元素,以裸 `__ubuf__ Dtype *` 指针定址(见 `csrc/kernels/embed_kernel.h` 的 `embed_kernel` 模板函数,关键字 `zero_ub`/`stage_ub_addr`;搬运/清零调用点经 `kernel_macro.h` 的 `UbView`/`GmView` 构造张量视图,使 tensor position 保持编译期常量):

- `zero_ub`(偏移 0):`Duplicate` 预填充的全零行,仅 `tp_size > 1` 时初始化(见 `csrc/kernels/embed_kernel.h` 的 `embed_kernel` 模板函数,关键字 `Duplicate(UbView(zero_ub`);
- `stage_ub_addr[2]`(偏移 `dim * 2` / `dim * 4` 字节):ping-pong 双暂存,让第 `i+1` 行的 MTE2 读入与第 `i` 行的 MTE3 写出重叠。

三块共 `3 * dim` 个元素,`dim % 16 == 0` 且容量约束由 host 侧 `XliteOpEmbed` 强制(`EMBED_UB_BUDGET` 定义于 `csrc/kernels/kernel_param.h`,host 检查与 kernel 内的 assert 共用同一常量、不会漂移;kernel 内的 assert 在 NDEBUG 下会被编译掉,host 检查是唯一守卫)。

### 数据流

每 token 三步(见 `csrc/kernels/embed_kernel.h` 的 `embed_kernel` 模板函数,关键字 `DataCopy` 的 token 循环):

1. 标量单元直接从 GM 读 `row = y_gm_addr[index]`(裸 `__gm__` 解引用,逐元素 GM 标量读,无预取);
2. **区间判断**:若 `row >= emb_end_idx || row < emb_start_idx`,把 UB 中的全零行 `DataCopy` 到 `z_gm_addr[index * dim]`;
3. **正常路径**:`DataCopy` 把权重第 `row - emb_start_idx` 行(长度 `dim` 个元素,单 burst 无 gap 的 count 形态搬运)搬入暂存,再 `DataCopy` 写到输出第 `index` 行。

行按 token id 离散聚集,单行搬运无法合并;搬运为 GM→UB→GM 中继(而非 GM 到 GM 直搬)。kernel 按每核行数二选一(见 `csrc/kernels/embed_kernel.h` 的 `embed_kernel` 模板函数,关键字 `PIPE_MIN_ROWS_PER_CORE`):

- **小批量(每核 < 4 行,典型 decode batch)**:沿用逐行 `PipeBarrier<PIPE_ALL>()` 串行循环 —— 每核行数不足以让下一行的读与当前行的写重叠,事件标志只增加每行固定开销;
- **大批量(prefill / 大 decode batch)**:MTE2/MTE3 ping-pong 事件流水(与 `concat_kernel` 相同的模式):第 `i` 行读入 `stage_ub_addr[curr]` 的同时,把上一行从 `stage_ub_addr[1-curr]` 写出;`SetFlag`/`WaitFlag` 的 EVENT_ID0/1 链保证一个暂存半区只在两行之前的 MTE3 写完成后才被复用。910B2 实测 bf16 大批量场景 kernel 时长 −24% ~ −53%,小批量持平。

### 测试参考

[tests/kernels/test_embed.py](../../../tests/kernels/test_embed.py):BATCH=64/512、VOCAB=32000、DIM=4096/4112,fp16/bf16(64 行走小批量串行路径,512 行走 ping-pong 流水路径;DIM=4112 是 16 的倍数而非 128 的倍数,覆盖零模板尾部 `dim % 128` 车道)。多卡时与 `F.embedding` + 掩码置零 + `all_reduce` 的参考实现对比,并在 all_reduce 前断言区间外 token 行整行精确为零(测试注入确定性 id 三元组 `0`、`VOCAB_SIZE - 1` 与 `VOCAB_SIZE // world_size - 1`:前两个分别只落在 rank 0 与最后一个 rank 的分片内,保证每个 rank 都有整行写零行;第三个是 rank 0 分片末行,对 rank 0 为区间内行、对其余 rank 为区间外行,三者对任意 world size 均在 `[0, VOCAB_SIZE)` 内);单卡由 `test_embed_single_npu` 直接与 `F.embedding` 对比。msprof 逐 kernel 计时见 [tests/perf/embed.py](../../../tests/perf/embed.py)。

### 片上缓冲分配与占用汇总(AIV UB)

`embed_kernel` 模板(`csrc/kernels/embed_kernel.h` 的 `embed_kernel`)占 UB 头部三块、各 `dim` 个元素:`zero_ub` 在偏移 0、`stage_ub_addr[2]` 在偏移 `dim * 2` / `dim * 4` 字节(ping-pong 双暂存;小批量路径只复用 `stage_ub_addr[0]`)。硬件容量基准(910B/dav C220,NpuArch 2201):AIV UB 预算取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV block 各持一份独立 UB、布局相同。dtype 记法:模板参数 `Dtype` 为 fp16/bf16(均 2B),两条路径布局完全相同,占用单列。典型配置:dim=4096(embedding 维度即 hiddenSize,测试 `tests/kernels/test_embed.py` 取 DIM=4096/4112、BATCH=64/512、VOCAB=32000,fp16/bf16 同取),占用 = `6*dim` B。

**AIV UB(预算 `UB_SIZE=192KB`)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `zero_ub` | `dim` | Dtype(fp16/bf16,2B) | 1 | `dim*2`(即 `dim*sizeof(Dtype)`) | 8192 |
| `stage_ub_addr[2]` | `dim` | Dtype(fp16/bf16,2B) | 2(事件0/1,大批量 ping-pong 流水) | `dim*2` | 16384 |
| **合计** | | | | | **24576** |

**占用汇总**(占用 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB | 192 KB | 24576 B | 12.5% |

要点:

- **占用极小且线性于 dim**:3×dim 个 2B 元素(dim=4096 时 24576 B、12.5%),远低于 UB 预算;容量约束为 3×dim 元素 ≤ `EMBED_UB_BUDGET`(`csrc/kernels/kernel_param.h`,= `UB_SIZE`:C220 192KB / dim ≤ 32768,C310(3510)248KB / dim ≤ 42320,issue #47),host 侧(`csrc/op.cpp` 的 `XliteOpEmbed`)与 kernel 内 assert 共用同一常量、不会漂移(assert 在 NDEBUG 下被编译掉,host 检查是唯一守卫),并与 `dim % 16 == 0` 一并强制;
- `zero_ub` 全零行仅 `tp_size > 1` 时由 `Duplicate` 预填充一次,之后区间外 token 直接整行写出(见上文「UB 内存布局」);
- 按每核行数二选一(`PIPE_MIN_ROWS_PER_CORE=4`):小批量(每核 < 4 行,典型 decode batch)沿用逐行 `PipeBarrier<PIPE_ALL>()` 串行、只用单个暂存;大批量(prefill / 大 decode batch)走 MTE2/MTE3 ping-pong 事件流水(EVENT_ID0/1),第 `i` 行的读入与第 `i-1` 行的写出重叠(见上文「数据流」)。

## AscendC 迁移说明(2026-11)

### 迁移路线

路线 A(保结构换 API,参照 `add.h` 样板):保留原函数骨架、裸 UB 偏移布局(`zero_ub` @0、`stage_ub_addr[2]` @`dim*2`/`dim*4` 字节)、双路径结构(小批量逐行 barrier / 大批量 MTE2-MTE3 ping-pong 事件流水)、向量核守卫与 `EMBED_FUNC_DEFINE` 入口宏(迁移时守卫为 `__DAV_C220_VEC__` 单架构,其后随全仓统一翻转为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` CANN 双架构形式),仅把 CCE 内联调用替换为 AscendC 官方 API。迁移初版曾把暂存半区存成运行时下标选择的 `LocalTensor` 数组、GM 基址绑成 `GlobalTensor` 对象;后随 auto-sync 修复(`d8a5832f`)恢复 a6d49217 的裸指针存储形态——`zero_ub`/`stage_ub_addr` 与 `x_gm_addr`/`y_gm_addr`/`z_gm_addr` 均为裸 `__ubuf__`/`__gm__` 指针,每次搬运在调用点经 `kernel_macro.h` 的 `UbView`/`GmView` 构造局部张量视图,使 tensor position 保持编译期常量(运行时下标选 tensor 会让 `GetPosition()` 退化为运行期加载,`--cce-auto-sync` 因此给每个搬运点武装 `set_flag/wait_flag` 对,见 `d8a5832f`:TU 同步字 17 → 0)。逐项映射("AscendC"列为现行形态):

| CCE(迁移前) | AscendC(现行形态) |
|---|---|
| `(__gm__ Dtype *)x` + 指针算术 | 同款裸 `__gm__` 基址(`x_gm_addr`/`y_gm_addr`/`z_gm_addr`),搬运点 `GmView(x_gm_addr + elemOff)` 构造视图 |
| `(__ubuf__ Dtype *)0 / (dim*2) / (dim*4)` 裸 UB 指针 | 同款裸 `__ubuf__` 指针(`zero_ub`/`stage_ub_addr[2]`),搬运点 `UbView(stage_ub_addr[i], dim)` 构造视图 |
| `*(y_gm_addr + index)` GM 标量读 | `y_gm_addr[index]` 裸解引用(同一形态回退) |
| `vector_dup(zero, 0, dim/128, 1, 1, 8, 0)` | `Duplicate(UbView(zero_ub, dim), (Dtype)0, dim)`(count 形态精确覆盖整行,见下) |
| `copy_gm_to_ubuf/copy_ubuf_to_gm(..., nBurst=1, lenBurst=dim/16, gap=0)` | `DataCopy(dst, src, dim)` count 形态(单 burst 无 gap,`dim*2` 字节 32B 对齐,字节等价;dst/src 为 `GmView`/`UbView` 视图) |
| `set_flag/wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_IDx)` | `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>(EVENT_IDx)`(MTE2_MTE3 同理,含 `EVENT_ID0 + curr` 运行时 ID) |
| `pipe_barrier(PIPE_ALL)` | `PipeBarrier<PIPE_ALL>()` |
| `block_idx / block_num` | 裸内建 `block_idx / block_num`(迁移初版曾换 `GetBlockIdx()/GetBlockNum()`,后随全仓 `6e342119` 恢复) |
| `set_atomic_none(); set_mask_norm(); set_vector_mask(-1,-1);` | `SetAtomicNone(); set_mask_norm(); set_vector_mask((uint64_t)-1,(uint64_t)-1);`(原样保留) |

### 行为与 UB 包络

- UB 布局逐字节不变:三块各 `dim` 元素、偏移 0 / `dim*2` / `dim*4` 字节,占用仍 `6*dim` B(dim=4096 时 24576 B、12.5%),无 TPipe 队列引入。
- 每行搬运字节量不变(`dim` 元素 = `dim*2` B,单 burst 无 gap),数值逐位一致。
- 零模板覆盖改为 count 形态精确 `dim`:`Duplicate` 的 count 形态自设自恢复元素计数掩码,任意精确 count 合法(与 `dim % 128 == 0` 时 legacy repeat 粒度覆盖逐位一致)。

### 预存在缺陷修复(issue #41)

- 零模板 `Duplicate` 的 count 原为 `floor(dim/128)*128`(legacy repeat 粒度),`dim % 16 == 0 但 dim % 128 != 0` 时零模板尾部 `dim % 128` 个元素未覆盖,区间外 token 的输出行尾部残留 UB 值;现改为 count 形态精确 `dim`。`dim % 128 == 0` 的常规配置(如 4096)字节级行为不变;变更仅影响 `dim % 128 != 0` 且 `tp_size > 1` 的区间外整行写零路径(从行尾残留变为精确全零)。
- 本 kernel 无非对齐 UB 偏移问题:所有偏移的 32B 对齐性由 `dim % 16 == 0` 保证。

### 验证结果

- 单卡 `test_embed_single_npu`:fp16/bf16 × DIM=4096/4112 × BATCH=64/512 直接与 `F.embedding` 对比(8/8 PASS);64 行走小批量串行路径,512 行走 ping-pong 流水路径。
- 双卡 `pytest tests/kernels/test_embed.py -m multi_npu` 同一测试:fp16/bf16 × BATCH=64/512 迁移后 4/4 PASS —— `tp_size=2` 下 `Duplicate` 零模板与区间外整行写零路径被真实覆盖(单卡模式永远走不到该路径),与 `F.embedding` + 掩码置零 + `all_reduce` 参考一致。
- issue #41 修复复测(2026-12):双卡同测试加 DIM=4112(`%16==0`、`%128==16`)后,修复前 fp16 batch=64 在 all_reduce 前检出区间外行 19/23 行 × 尾部 16 元素 stale 非零(共 304/368 个);修复后 fp16/bf16 × BATCH=64/512 × DIM=4096/4112 全部 8/8 PASS,区间外行整行精确为零。
- 测试环境:NPU 4(+双卡复测时加 NPU 5),Ascend910B3,CANN 9.1.0,DIM=4096/4112、VOCAB=32000。
