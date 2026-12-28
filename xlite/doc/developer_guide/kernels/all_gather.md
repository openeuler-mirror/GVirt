# all_gather

## 功能概述

AllGather 集合通信算子:每个 rank 持有形状相同的输入张量,通信完成后每个 rank 的输出张量按 rank 顺序拼接了所有 rank 的输入(`out[r*count:(r+1)*count] = rank r 的输入`)。与走 HCCL 库的通用实现不同,本算子通过 NPU 间 IPC 直通内存(peer-to-peer 映射)在 kernel 内直接读写其他 rank 的显存,单机多卡(TP/DP/EP 域)场景下省去了 HCCL 框架开销,延迟更低。语义等价于 `torch.distributed.all_gather` 后按 dim 0 拼接。

## 输入输出参数

Python 侧调用:`all_gather(rt, z, x, comm_type)`(`tests/kernels/test_all_gather.py` 中 `all_gather(rt, z, x, comm_type)` 调用),host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpAllGather`。

kernel 签名(`csrc/kernels/all_gather.cpp` 的 `allgather_##dtype` 入口,由宏 `ALLGATHER_FUNC_DEFINE` 定义):

```cpp
allgather_<dtype>(GM_ADDR input, GM_ADDR output, uint64_t count, uint32_t rankId,
                  uint32_t rankSize, uint64_t generation, GM_ADDR param,
                  uint32_t copySize, bool fetchOffset)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| input | 输入 | `[N]`(逻辑上任意形状,展开后 N = count 个元素) | FP16 / BF16 / INT8 / BIT1(打包为 INT8) / INT32 / FP32 | 本 rank 的输入张量。BIT1 时 host 侧将 count 折算为打包字节数(`csrc/op.cpp` 的 `XliteOpAllGather` 中 `case BIT1` 分支) |
| output | 输出 | `[rankSize * N]` | 同 input | 拼接结果,第 r 段为 rank r 的数据;要求 `out.numel == in.numel * rankSize`(`csrc/op.cpp` 的 `XliteOpAllGather` 中张量校验) |
| count | 标量 | - | uint64 | 单个 rank 的元素个数(`in.numel`;BIT1 为 `in.numel / 8`) |
| rankId / rankSize | 标量 | - | uint32 | 通信域内本 rank 编号与 rank 总数(TP 域取 `rankId % tpSize`,DP 域取 `rankId / tpSize`,`csrc/op.cpp` 的 `XliteOpAllGather` 中 TP/DP/EP 分支) |
| generation | 标量 | - | uint64 | 通信代数,每次调用递增(`xcclComm->generation++`,见 `csrc/op.cpp` 的 `XliteOpAllGather` 中 `launchKernel` 调用),用于 IPC flag 的单调比较,避免跨调用残留信号 |
| param | 输入 | - | `XcclParam` | 设备侧指针,含所有 rank 的 `ipcMems` / `ipcXTensorMems` 基址(`csrc/kernels/kernel_param.h` 的 `struct XcclParam`) |
| copySize | 标量 | - | uint32 | 每次 UB 搬运的目标字节数,默认 `COPY_SIZE`(32768),host 侧按 `MAX_TOTAL_COPY_SIZE / corePerRank` 向下调整(`csrc/op.cpp` 的 `XliteOpAllGather` 中 `copySize` 调整段) |
| fetchOffset | 标量 | - | bool | 为 true 时 kernel 先把自己的 input/output 相对 `ipcXTensorMems` 的偏移发布到 IPC 内存再互相同步;host 侧在 DP 域或上层显式要求时置 true(`csrc/op.cpp` 的 `XliteOpAllGather` 中 `launchKernel` 调用,关键字 `fetchOffset \|\| type == DP`) |

测试中的 shape 约定(`tests/kernels/test_all_gather.py` 中 shape 循环,关键字 `for dim1, dim2 in SHAPES`,`SHAPES = [(1, 1), (1, 37), (2, 4), (4, 16), (8, 16), (32, 32), (512, 7168)]`):输入 `[dim1, dim2]`(如 `[1,1]`、`[1,37]`、`[512,7168]`,含非 32B 对齐的 37),输出 `[dim1*world_size, dim2]`,`count = dim1*dim2`,按行展开后逐 rank 拼接。

## 支持的数据类型

单一模板实现 `csrc/kernels/all_gather.cpp`,文件末尾统一实例化 6 个变体(`csrc/kernels/all_gather.cpp` 末尾的 `ALLGATHER_FUNC_DEFINE` 实例化列表):

| dtype 变体 | kernel 符号 |
| --- | --- |
| int8_t | `allgather_int8_t` |
| int16_t | `allgather_int16_t` |
| int32_t | `allgather_int32_t` |
| float16_t | `allgather_float16_t` |
| bfloat16_t | `allgather_bfloat16_t` |
| float | `allgather_float` |

host 侧实际 dispatch 的是 FP16/BF16/INT8/BIT1(复用 int8 变体)/INT32/FP32(`csrc/op.cpp` 的 `XliteOpAllGather` 中 dtype dispatch `switch (in.dtype)`);INT16 有实例化但 host 侧未启用。INT64 走 HCCL 回退路径。

## 实现原理

### IPC 直通通信机制

通信建立在 host 侧 `XcclComm::Init`(`csrc/ccl.cpp` 的 `XcclComm::Init`)准备好的两组 IPC 内存上:

1. **ipcXTensorMems**:每个 rank 通过 TCP socket(`XSock::AllGather`)交换大块共享内存(权重/激活池)的 `aclrtIpcMemGetExportKey` 导出 key,再用 `aclrtIpcMemImportByKey`(开启 `ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS`)互相导入,得到跨 rank 可直接寻址的基地址数组(`csrc/ccl.cpp` 的 `XcclComm::Init` 中 `aclrtIpcMemImportByKey` 段)。通信的张量落在这块内存里,各 rank 只需交换"张量相对基址的偏移"即可互访。
2. **ipcMems**:每 rank 另外分配一块同步小内存(`XLITE_CCL_IPC_MEM_SIZE` = 2465792 B ≈ 2.4MB,定义于 `csrc/ccl.cpp` 顶部)。布局约定:`[0,16)` 字节为 `XcclIpcMemData{inputOffset, outputOffset}`(`csrc/kernels/kernel_param.h` 的 `struct XcclIpcMemData`),`XLITE_IPC_MEM_FLAG_OFFSET`(4096)处开始是同步 flag 数组。per-rank IPC flag 槽的统一语义(flag 0 = kernel 已启动/偏移已发布;flag 1 = 本 rank 数据拉取完成,all_gather 在 kernel 退出前置位,兼作退出 barrier;flag 2 = 尾部 consumers-done barrier,all_gather/all_reduce/reduce_scatter 三算子中仅后两者使用)集中注释于 `csrc/kernels/kernel_param.h` 的 per-rank IPC flag 段。
3. 两组基址被打包成 `struct XcclParam` 拷贝到设备,通信 kernel 通过 `param` 入参读到(`csrc/kernels/all_gather.cpp` 的 `AllGather::Init` 中读 `XcclParam` 段)。

### offset 发布与 rank 间同步

`Init` 中 block 0 负责发布偏移:`fetchOffset` 为 true 时把本 rank input/output 指针相对自己 `ipcXTensorMems` 基址的偏移写入 `ipcMems[myRankId]` 的前两个 uint64,并 `DataCacheCleanAndInvalid` 刷写(`csrc/kernels/all_gather.cpp` 的 `AllGather::Init` 中 `fetchOffset` 发布偏移段);随后 `SetIpcFlag(0, generation)` 置起始 flag。每个核再用 `WorkSplit` 把"等待其余 rankSize-1 个 rank 的 flag 0"均分到各核(`csrc/kernels/all_gather.cpp` 的 `AllGather::Init` 中 `WorkSplit` 等待 flag 0 段),避免所有核对同一 GM 地址自旋造成热点。

`SetIpcFlag` / `WaitIpcFlag`(`csrc/kernels/all_gather.cpp` 的 `AllGather::SetIpcFlag` / `AllGather::WaitIpcFlag`)实现 GM 信号量:写侧用 `DataCopyPad` 把 4 字节 value 写到对端可见的 `ipcMems[myRankId][flagId]`;读侧在 do-while 中反复 `DataCopyPad` 回 UB,每轮以环内 `SetFlag/WaitFlag<HardEvent::MTE2_S>(EVENT_ID3)` 配对定序(MTE2 搬运落地后 S 管线才读),再经 `*(reinterpret_cast<__ubuf__ uint32_t *>(flagBuf.GetPhyAddr()))` 裸解引用取 4 字节信号值比较 `flagValue < expectValue`——自旋读不走 `GetValue`(其隐式 S 管线处理在环内事件配对下是冗余的,裸读经双 rank A/B 实测持平或更快);由于 generation 每次调用单调递增,即使上次调用的旧值 1 残留,也不会误判本次完成。

等待所有 rank 就绪后,每个核重建远端 GlobalTensor:从 `ipcMems[r]` 读出(或按对称布局推算)对端 input/output 偏移,加到 `ipcXTensorMems[r]` 上得到远端地址(`csrc/kernels/all_gather.cpp` 的 `AllGather::Init` 中重建远端 GlobalTensor 的循环)。特例:`skipMyRank`(本 rank 输入正好是输出中自己那一段,`csrc/kernels/all_gather.cpp` 的 `AllGather::Init`,关键字 `this->skipMyRank = input == (output + offsetCurrRank * sizeof(Dtype))`)时,远端读地址改取远端 output 基址加 `r * countPerRank`(`AllGather::Init` 中 `skipMyRank` 改取远端 output 段),直接从对端输出缓冲读,省一次本地搬运;此时本 rank 段的复制被整体跳过(`AllGather::Run` 中 `skipMyRank` 跳过本 rank 段,关键字 `skipMyRank && processRankIdx == myRankId`)。

### 数据搬运与多核分工

`Run`(`csrc/kernels/all_gather.cpp` 的 `AllGather::Run`)按 rank 与核数的关系分两种方式:

- **rankSize > coreNum**:每个核串行处理多个 rank 段(`rankPerCore = DIV_ROUND_UP(rankSize, coreNum)`);
- **rankSize <= coreNum**:每个 rank 段由 `corePerRank = coreNum / rankSize` 个核分摊,核 `coreIdx` 负责 `taskIdx = coreIdx % corePerRank` 号子任务,处理该段中 `[taskOffset, taskOffset+countPerTask)` 的元素(`csrc/kernels/all_gather.cpp` 的 `AllGather::Run` 中 `corePerRank` 分工段)。

host 侧对应地把 launch 核数钳到上限 `rank`(每 rank 数据量 ≥ `DOUBLE_AIVNUM_SIZE_BOUND`(327680 字节)时放宽到 `2*rank`),并 `ROUND_DOWN(coreNum, rank)` 保证整除(`csrc/op.cpp` 的 `XliteOpAllGather` 中核数选择段)。

段内数据按 `copyCount = ROUND_DOWN(copySize, 32) / sizeof(Dtype)` 个元素一块,经 UB 中转:`CopyGMtoUbuf` → `CopyUbufToGM`。非 32B 对齐的尾巴(如测试中 dim2=37 的行)走 `DataCopyPad` 分支(`csrc/kernels/all_gather.cpp` 的 `AllGather::CopyGMtoUbuf` / `AllGather::CopyUbufToGM`)。UB 使用 `PINGPONG_BUF_NUM`(2)个 `COPY_SIZE`(32KB)缓冲做双缓冲,搬运与写出通过 `SetFlag/WaitFlag<HardEvent::MTE2_MTE3 / MTE3_MTE2>(EVENT_ID0+i)` 交替流水(`csrc/kernels/all_gather.cpp` 的 `AllGather::Run` 中 ping-pong 双缓冲段)。

### 完成同步

数据写完后各核 `CrossCoreSetFlag/CrossCoreWaitFlag` 汇合,block 0 置 flag 1 = generation,各核再分摊等待所有对端的 flag 1(`csrc/kernels/all_gather.cpp` 的 `AllGather::Run` 中完成同步段,关键字 `SetIpcFlag(1, generation)`)。此时可保证本 rank 的 output 已全部就绪,后续算子可安全读取。

### 回退路径

无 `XcclComm`(单卡或未建立 IPC)、dtype 为 INT64、或张量不在共享池中时,host 侧先做 D2D 临时拷贝再走 kernel,或直接回退 HCCL 的 `HcclAllGather`(`csrc/op.cpp` 的 `XliteOpAllGather` 末尾 HCCL 回退,关键字 `HcclAllGather`)。`rankSize <= 1` 时退化为一次 `aclrtMemcpyAsync`(`csrc/op.cpp` 的 `XliteOpAllGather` 中 `rankSize <= 1` 分支)。

### 片上缓冲分配与占用汇总(AIV UB)

`Init`(`csrc/kernels/all_gather.cpp` 的 `AllGather::Init`)手动排布全部片上缓冲:UB 上自偏移 0 起顺序累进,先给 `flagBuf` 一个 `UB_BUF_ALIGN_SIZE`(32B)对齐槽(实际只用 4 字节信号值),随后 `ubBuf[PINGPONG_BUF_NUM]` 两槽连续排布、每槽固定 `COPY_SIZE`(32768B);`inputBuf` / `outputBuf` / `ipcFlagBuf` 是 GM 侧 GlobalTensor,不占片上。硬件容量基准(910B/dav C220,NpuArch 2201):AIV UB 取 `UB_SIZE=192KB`(定义于 `csrc/kernels/kernel_param.h` 的 `UB_SIZE`:非 3510 架构 192KB,`__NPU_ARCH__ == 3510`(C310)为 248KB 可用(256KB bank 总量中保留 8KB);C220 下 4KB×48 bank 见 `csrc/kernels/kernel_macro.h` 的 `UB_BANK_SIZE`/`UB_BANK_NUM`),kernel 为 `KERNEL_TYPE_MIX_AIV_1_0`(一核一 block),每个 AIV block 各持一份独立 UB、布局相同。

dtype 记法(模板实参 `Dtype`,见 `ALLGATHER_FUNC_DEFINE` 实例化列表):`int8_t`/`int16_t`/`int32_t`/`float16_t`/`bfloat16_t`/`float`(BIT1 打包后复用 int8 变体)。UB 槽位大小是字节常量(`COPY_SIZE`、`UB_BUF_ALIGN_SIZE`),与 `Dtype` 无关,故单占用列;运行期入参 `copySize` 只决定每块搬运元素数 `copyCount = ROUND_DOWN(copySize, 32)/sizeof(Dtype)`,不改变槽位——host 侧默认即上限 `COPY_SIZE`,仅在 `corePerRank > 1` 且 `copySize*corePerRank > MAX_TOTAL_COPY_SIZE` 时向下钳到 `MAX_TOTAL_COPY_SIZE/corePerRank`(`csrc/op.cpp` 的 `XliteOpAllGather` 中 `copySize` 调整段)。下表占用按典型配置代入:TP=8(rankSize=8)、BF16、每 rank 张量 `[8192, 4096]`(count=33554432,DeepSeek-V4 TP 域 hidden 拼接规模)——占用与 rankSize/count/copySize 均无关,数值恒定。

**AIV UB(容量 192KB,每 block 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `flagBuf` | 1 个 uint32(`SetIpcFlag`/`WaitIpcFlag` 的 4B 信号中转) | uint32 | 1(无乒乓,`PipeBarrier<PIPE_ALL>` 串行复用) | `UB_BUF_ALIGN_SIZE` = 32 B | 32 |
| `ubBuf` | `COPY_SIZE/sizeof(Dtype)` 个元素(BF16 时 16384) | Dtype | 2(事件 EVENT_ID0/1,MTE3_MTE2↔MTE2_MTE3) | `COPY_SIZE` = 32768 B | 65536 |
| **合计** | | | | | **65568** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| UB(每 AIV block) | 192 KB | 65568 | 33.3% |

要点:

- UB 是唯一使用的片上存储级,占用恒 65568 B(33.3%,余量 131040 B),与 dtype、rankSize、count、运行期 `copySize` 均无关——本算子的压力全部落在 GM 间 IPC 直通读取上,片上缓冲极其宽松;
- `ubBuf` 两份 32KB 乒乓(`Run` 的对端段搬运循环独占使用)是绝对大头,占 UB 占用的 99.95%;
- `flagBuf` 实际只用 4 字节信号值,却按 `UB_BUF_ALIGN_SIZE`(32B)对齐占一整槽;
- kernel 侧无容量断言;host 对 `copySize` 的钳制(`MAX_TOTAL_COPY_SIZE=12800`,`csrc/kernels/kernel_param.h` 的 `MAX_TOTAL_COPY_SIZE`)约束的是 `copySize*corePerRank` 的搬运粒度预算而非 UB 容量,且 host 从不调大 `copySize`(默认即 `COPY_SIZE` 上限),UB 槽位恒不被写溢。
