# ring_sync

## 功能概述

`RingSync` 是一个跨核 ring 同步辅助类(仅头文件,`csrc/kernels/ring_sync.h`),供单卡内部的 attention 类算子使用,不属于卡间通信。它把所有 AIV block 按编号连成一个环:block i 完成自己的阶段后向 block i+1 发信号,并自旋等待 block i-1 的信号。典型用途是 online-softmax:当同一段 query 的连续 KV tile 被切到不同核上计算时,后一核必须拿到前一核产出的 `max/sum` 统计量才能正确做 softmax 合并,RingSync 保证了这种跨核的链式更新顺序(头文件注释,见 `csrc/kernels/ring_sync.h` 文件顶部的 `// Cross-core ring-sync helper:` 注释块)。

当前使用方:`flash_attention`(`csrc/kernels/flash_attention.h` 中 `RingSync<Dtype> ringSync` 成员,`Init` 中 `ringSync.Init`,`RunAiv` 中 `ringSync.WaitPrevCore` / `ringSync.SetNextCore` / `ringSync.ResetPrevCore` 围绕 `RunAivSoftmaxUpdate` 的 online-softmax 更新)、`flash_mla_v2`(`csrc/kernels/flash_mla_v2.h` 中同名的 `ringSync` 成员及相同调用点)、`flash_cxa`(`csrc/kernels/flash_cxa.h` 中同名的 `ringSync` 成员及相同调用点)。三处用法相同:每处理完一个 KV tile 的 softmax,若不是最后一个 tile 则 `SetNextCore()` 放行下一核;进入新 tile 的 update 阶段前 `WaitPrevCore()` 等上一核放行;kernel 结束时 `ResetPrevCore()` 清零信号。`indexer_topk` 的 kvSplit=1 中继是同构模式的自有内联实现(非本类,见下文"片上缓冲分配"),不 include 本头文件。

## 输入输出参数

这是一个 C++ 辅助类,无独立 kernel 入参,无 dtype 实例化文件(以成员方式组合进宿主 kernel,模板参数 Dtype 仅沿用宿主类型)。

| 成员/接口 | 说明 |
|---|---|
| `Init(GM_ADDR sync)` | 在宿主 kernel 的 `Init` 中调用。`sync` 指向 GM 上的一块 int32 数组,长度至少 `block_num * 2`(每个 block 两个信号槽,按 `blockIdx*2 + subBlockIdx` 索引,支持一个 block 内两个 subblock 各自独立同步,`csrc/kernels/ring_sync.h` 的 `RingSync::Init` 中 `setNextSync` / `waitPrevSync` 槽位计算,两个槽位以裸 `__gm__ int32_t *` 指针直接赋值,`DataCopyPad` 调用点经 `kernel_macro.h` 的 `GmView` 构造局部 `GlobalTensor` 视图——GmView 在 kernel_macro.h 中无 VEC 守卫,cube 编译通道同样可见)。同时记录 `nextBlockIdx = (blockIdx+1) % block_num`、`prevBlockIdx = blockIdx==0 ? block_num-1 : blockIdx-1`,并把发送/等待的 generation 初值置 1(`RingSync::Init` 中 `nextBlockIdx` / `prevBlockIdx` / `setNextGeneration` / `waitPrevGeneration` 赋值)。GM 张量由 host 侧 `XModel::Init` 按查询到的向量核数定尺寸(`aclGetDeviceCapability` 的 `ACL_DEVICE_INFO_VECTOR_CORE_NUM`,`csrc/model.cpp` 的 `XModel::Init` 中 `_sync` 分配段):MIX 宿主 kernel 以 `block_dim = aicNum` launch,最高槽位 `2*aicNum - 1` 恰等于 `vector_core_cnt - 1`,故按查询核数分配恰好覆盖;此前按固定 `AIV_MAX_NUM = 50` 分配在 72 向量核的 Ascend950PR 上会越界写 84 字节(issue #47),该宏已随修复删除 |
| `SetNextCore()` | 生产者侧:向 `sync[nextBlockIdx*2 + subBlockIdx]` 写入当前 `setNextGeneration`,然后自增 |
| `WaitPrevCore()` | 消费者侧:自旋读 `sync[prevBlockIdx*2 + subBlockIdx]`(即前一核的"next"槽,恰为本核的"prev"槽),直到值 ≥ `waitPrevGeneration`,然后自增 |
| `ResetPrevCore()` | 将 prev 槽清零(供下一次 kernel 启动前复位) |

## 支持的数据类型

不适用——纯同步逻辑,信号为 GM 上的 `int32_t`。模板参数 `Dtype` 只是为了嵌入任意宿主 kernel,不参与运算。

## 实现原理

### 信号量布局与 generation 机制

每个 block 在 GM 数组 `sync` 中拥有槽位 `blockIdx*2 + subBlockIdx`。约定:**block i 的槽只由 block i 写、由 block i+1 读**——`setNextSync` 指向自己的槽,`waitPrevSync` 指向 prev 的槽(`csrc/kernels/ring_sync.h` 的 `RingSync::Init` 中 `setNextSync` / `waitPrevSync` 槽位计算),即"我写我的,你读我的",天然一写一读无竞争。

信号值使用单调递增的 generation(`setNextGeneration` / `waitPrevGeneration` 初值均为 1,每次成功后 `++`,见 `csrc/kernels/ring_sync.h` 的 `RingSync::Init` 中 generation 初值):等待条件是 `*(reinterpret_cast<__ubuf__ int32_t *>(val.GetPhyAddr())) < waitPrevGeneration` 则继续自旋(`csrc/kernels/ring_sync.h` 的 `RingSync::WaitPrevCore` 的 do-while)——读侧为 S 管线标量**裸解引用**(与迁移前 legacy `*val < waitPrevGeneration` 同一形态与同一混合符号比较):自旋读不走 `LocalTensor::GetValue`(其隐式的 S 管线逐读处理在环内事件配对下是冗余的,裸读经双 rank A/B 实测持平或更快),读取的顺序保证完全由每轮迭代内 `DataCopyPad` 重载 + `SetFlag/WaitFlag<HardEvent::MTE2_S>` 配对提供。这样同一 kernel 内多次循环同步不会因为旧值残留而误判(与 all_gather 等 ccl 算子的 IPC flag + generation 机制同理);`ResetPrevCore()` 写 0(`csrc/kernels/ring_sync.h` 的 `RingSync::ResetPrevCore`)则用于跨 kernel 启动的显式复位场景。

### 读写路径与流水线同步

GM 信号读写都经由 UB 中转并显式做流水线同步(事件编排自 CCE 版逐条平移,语义不变):

- 写(`SetNextCore`,`csrc/kernels/ring_sync.h` 的 `RingSync::SetNextCore`):先用 `LocalTensor::SetValue` 把 generation 值写到 UB 偏移 0 处(S 管道标量写,同 legacy `__ubuf__` 解引用),`SetFlag/WaitFlag<HardEvent::S_MTE3>(EVENT_ID0)` 保证标量写对 MTE3 可见,再 `DataCopyPad(GmView(setNextSync), val, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0))` 落到 GM,最后 `PipeBarrier<PIPE_ALL>()` 确保到达全局可见点后才返回。
- 读(`WaitPrevCore`,`csrc/kernels/ring_sync.h` 的 `RingSync::WaitPrevCore`):do-while 循环里反复 `DataCopyPad(val, GmView(waitPrevSync), DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0), DataCopyPadExtParams<int32_t>())` 从 GM 拉信号值到 UB,`SetFlag/WaitFlag<HardEvent::MTE2_S>(EVENT_ID0)` 保证 MTE2 搬运完成后标量核再对 `val.GetPhyAddr()` 裸解引用比较,未达标则继续轮询(每轮迭代重新 load 并重新配对事件)。

`GetSubBlockIdx()`(1:1 直落 `get_subblockid` intrinsic)区分同 block 的两个 subblock,使半核粒度的任务也能各自维护独立信号链。

`block_idx` / `block_num` **有意保留 CCE 裸内建**:三个使用方均为 MIX_AIC_1_2 融合内核,AscendC `GetBlockIdx()` 在 AIV 侧返回展平值(`get_block_idx() * get_subblockdim() + get_subblockid()`)而 AIC 侧返回裸值,混用会使 ring 邻居计算与任务切分失配(MIX 红线)。

### 在 flash_attention/flash_mla_v2/flash_cxa 中的用法

三处用法相同,以 `flash_attention.h` 为例:一个 KV tile 的 softmax 计算完成后,若后续还有 KV tile(`!lastIsLastKvTile`),`SetNextCore()` 放行下一核(`csrc/kernels/flash_attention.h` 的 `RunAiv` 中 `ringSync.SetNextCore` 调用点);下一核进入 update(合并前一核的 `max/sum` 统计量做 online-softmax 修正)前 `WaitPrevCore()`(`RunAiv` 中 `ringSync.WaitPrevCore` 调用点,围绕 `RunAivSoftmaxUpdate`);kernel 收尾若等过 prev(`resetPrevCore` 标记),`ResetPrevCore()` 复位信号(`RunAiv` 末尾 `ringSync.ResetPrevCore` 调用点)。由此,同一段 query 跨多核的 softmax 统计量传递形成一条沿核编号回绕的环形依赖链,这正是"ring"得名的由来。

### 片上缓冲分配与占用汇总

`RingSync` 无独立的片上缓冲分配:信号本体在 GM——`Init` 只把 `setNextSync`/`waitPrevSync` 两个 GM int32 槽位按裸 `__gm__ int32_t *` 指针直接赋值(a6d49217 基线存储形态;`DataCopyPad` 调用点经 `GmView` 构造局部 `GlobalTensor` 视图,GM position 本就是类型级信息,两种存储形态无 auto-sync 开销差异)并记录 ring 邻居编号、generation 计数,不申请任何 UB/L1/L0 区域。三个接口(`SetNextCore`/`WaitPrevCore`/`ResetPrevCore`)各自使用一个函数内局部标量 `val`(`csrc/kernels/ring_sync.h` 的 `RingSync::SetNextCore` / `RingSync::WaitPrevCore` / `RingSync::ResetPrevCore`,关键字 `LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1)`——三参构造把裸 UB 地址 0 绑成 tensor,替代 legacy `__ubuf__ int32_t *val = (__ubuf__ int32_t *)(0ull)`)——**借用宿主 kernel UB 偏移 0 的 4 字节**,与宿主 kernel 的 UB 首缓冲别名、不占独立槽位,因此没有任何可计入容量预算的占用(4B vs UB 192KB,`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,非 3510 架构 192KB/3510 为 248KB 可用、256KB bank 总量中保留 8KB),也无需容量校验。

正因这 4 字节是借用而非分配,正确性约束全部转嫁给宿主 kernel 的调用点:在 `SetNextCore` 的标量写与 `DataCopyPad` 落盘期间,宿主 kernel 的 UB 偏移 0 处不得有未完成的 MTE2/MTE3 访问。`flash_attention`/`flash_mla_v2`/`flash_cxa` 中该位置是 softmax 的输入槽 `in1` 首元素(`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`,关键字 `in1` 自偏移 0 排布),须依赖宿主 kernel 的乒乓事件族保证调用时刻无在途搬运;`indexer_topk` 的 `kvSplit=1` 路径(同构内联实现,非本类)则显式在调用前先 `SetFlag/WaitFlag<HardEvent::MTE3_S>(EVENT_ID0)` 排空 MTE3 队列再进其自有 `SetNextCore`(`csrc/kernels/indexer_topk.h` 的 `IndexerTopK::SetNextCore` 调用点,详见 [indexer_topk.md](indexer_topk.md) 的 `kvSplit=1` 段)。`WaitPrevCore` 的轮询读与 `SetNextCore` 的写共用同一个借用标量,每次都在 `PIPE_S↔PIPE_MTE3` / `PIPE_MTE2↔PIPE_S` 的 `EVENT_ID0` 事件对内完成,不跨调用残留任何片上状态。

要点:

- 无独立片上缓冲、无 GM staging 大块,是本仓库中"零缓冲"的同步组件——同步开销仅每核一次 4B 的 GM 信号写与对端 4B 轮询读;
- 唯一的片上足迹是借用宿主 kernel UB 偏移 0 的 4 字节标量,须由宿主 kernel 的事件族管理保证该时刻无别名冲突(容量维度无约束,正确性维度有约束);
- 信号槽(`sync` 数组,每 block 2×int32)在 GM 上由 host 分配,元素个数 = 查询到的向量核数(`XModel::Init` 的 `ACL_DEVICE_INFO_VECTOR_CORE_NUM` 查询,覆盖最高槽位 `vector_core_cnt - 1`),不占片上。

### AscendC 迁移注记

本类已从 CCE 内联迁移到 AscendC API(路线 A,保结构换 API)。原语级映射全部有先例:标量写 `__ubuf__` 解引用 → `LocalTensor::SetValue`(`SetNextCore`/`ResetPrevCore`);自旋读(`WaitPrevCore`)现为 `val.GetPhyAddr()` 裸解引用——读回迁移前 legacy `*val` 的同一形态(裸读在环内 `MTE2_S` 事件配对提供的顺序保证下等价且经 A/B 实测持平或更快,`GetValue` 的隐式 S 管线逐读处理在此是冗余的);`set_flag/wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0)` → `SetFlag/WaitFlag<HardEvent::S_MTE3>(EVENT_ID0)`;`set_flag/wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0)` → `SetFlag/WaitFlag<HardEvent::MTE2_S>(EVENT_ID0)`;4B 信号搬运 `copy_{gm,ubuf}_*_align_b16` 直调 → `DataCopyPad` + `DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0)`(GM→UB 方向另显式传 `DataCopyPadExtParams<int32_t>()`,indexer_topk 的同构内联版即此形态;不换共享 `CopyGmToUbufAligned`/`CopyUbufToGmAligned` 的原因:本头文件无 `__DAV_C220_VEC__` 守卫,会被 MIX 宿主 kernel 的 AIC 编译通道一并解析,而共享 helper 仅在 VEC 守卫内声明——该 4B `DataCopyPad` 形态即 helper 非 32B 对齐分支的逐指令等价,保留内联属"helper 表达不了"的合法例外)。

唯一的原语级差异:int32 张量绑定的 `DataCopyPad` 编译期选 **b32** 原语,而 legacy `align_b16` 走 b16——同字节、不同指令,已设备实证逐位一致(int32 4B 载入先例)。`block_idx`/`block_num` 因 MIX 红线保留裸内建(见上文"读写路径"段)。成员存储形态:迁移初版曾把 `setNextSync`/`waitPrevSync` 存为 `GlobalTensor<int32_t>` 类成员并在 `Init` 中 `SetGlobalBuffer` 绑定;后随 `a805a1e2` 恢复 a6d49217 的裸 `__gm__ int32_t *` 指针成员(GM position 本就是类型级信息、无 auto-sync 税,指针形态仅为与基线存储一致),三个 `DataCopyPad` 调用点在局部以 `GmView` 构造视图(kernel_macro.h 中 GmView 无 VEC 守卫,cube 通道可见)。`dbg_printf` 调试输出、generation 自增、事件 ID、`PipeBarrier<PIPE_ALL>()` 全部原样保留;迁移后 `attention`/`attention_native_tail`/`cxa`/`mla`/`mla_flash_topk_align` 测试与迁移前基线一致通过(native_tail 逐位一致)。
