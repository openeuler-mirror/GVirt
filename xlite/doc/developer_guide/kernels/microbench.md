# microbench：算子微基准套件（launch floor / 标量链 / MTE 访存 / 向量指令 / Cube matmul）

微基准 kernel 家族，统一入口 `tests/performance/micro_bench.py`。五个实验按序执行，
覆盖 AIV / AIC / MIX 三种核型，主要回答：一次 kernel 下发本身多久（实验 1）；单条
标量 / 向量指令或一次 matmul 的 device 侧成本（实验 2、4、5）；经 MTE 数据通路的
带宽与时延如何随工作集变化（实验 3）。

kernel 源文件只有一套（每核型一个合并 kernel，共 3 个 TU）：默认构建只编译 untimed
case（EMPTY + 6 标量链）；`XLITE_BENCH_TIMED=ON` 构建在同一批 3 个 TU 内追加编译
kernel 内计时家族（`GetSystemCycle()` 读 SYS_CNT，不依赖 profiler）。

## 1. 实验总览

| 实验 | kernel / Python 入口 | 核型 | 测量对象 | 子步骤 | 构建 |
|------|----------------------|------|----------|--------|------|
| 1 空算子 launch floor | `empty_{aiv,aic,mix}` / `bench_empty` | AIV / AIC / MIX | 一次下发的 device 固有开销 | — | 默认 |
| 2 标量依赖链 | `scalar_<op>_{aiv,aic}` / `bench_scalar`；timed 孪生 / `bench_timed` | AIV / AIC | 单次标量运算 + 循环控制 | 2a 核对 / 2b wall / 2c 核内计时 | 2a、2b 默认；2c timed |
| 3 MTE 访存 | `mte_{read,write,copy,chase}_aiv` / `bench_mte` | AIV | 带宽 / 指针追逐时延 vs 工作集 | 3a 核对 / 3b 反消解 / 3c 带宽 / 3d 时延 | timed |
| 4 向量指令 | `vec_<variant>_aiv` / `bench_vec` | AIV | 向量吞吐 vs 向量长度 | 4a 核对 / 4b 反消解 / 4c 吞吐 | timed |
| 5 Cube matmul | `cube_mmad_aic` / `bench_cube` | AIC | 单次 matmul 完成时间 / TFLOPS vs tile | 5a 核对 / 5b 反消解 / 5c tile sweep | timed |

- **实验 1**：无计算、无搬运、无同步，测该核型下单次 launch 的执行底线。
- **实验 2**：kernel 内一条标量依赖链，`iters` 为运行时参数；2c 用 timed 孪生做
  核内计时，分离循环控制与运算本身。
- **实验 3**：lmbench 风格，read/write/copy 测 MTE 带宽，chase 测依赖链时延。
- **实验 4**：数据 UB 驻留，测向量吞吐 vs 向量长度；sqrt/exp 用载体差分。
- **实验 5**：每次下发一次完整 `A @ Bᵀ`（FP16 输入 / FP32 累加 / FP16 输出）；
  依赖链由 host 多次下发实现。

实验 2c/3/4/5 仅 timed 构建存在；默认构建下脚本打印提示并跳过。

## 2. 使用方法

### 2.1 构建

```bash
# 默认构建（实验 1、2a、2b）
rm -rf build && cmake -B build && cmake --build build -j "${MAX_JOBS:-128}" && cmake --install build

# timed 构建（追加实验 2c、3、4、5）
rm -rf build && cmake -B build -DXLITE_BENCH_TIMED=ON \
    && cmake --build build -j "${MAX_JOBS:-128}" && cmake --install build
```

- ascendc 子工程不支持增量编译，必须 `rm -rf build`。
- 两种构建的 TU 构成不同，数值不可互比；切回默认口径须重装默认构建。
- editable 安装等价：设置环境变量 `XLITE_BENCH_TIMED=ON` 后执行
  `pip install --force-reinstall --no-deps --no-build-isolation -v -e .`。

### 2.2 运行环境

```bash
export PYTHONPATH=<xlite 源码树>
export LD_LIBRARY_PATH=$PYTHONPATH/xlite/lib:<torch>/lib:$LD_LIBRARY_PATH
```

site-packages 中的旧 xlite wheel 会遮蔽源码树构建，必须用 `PYTHONPATH` 指回。

### 2.3 命令行

`python <xlite>/tests/performance/micro_bench.py [选项]`

| 选项 | 作用 | 约束 |
|------|------|------|
| （无参数） | 按 1→5 顺序执行；缺失 timed 的实验跳过 | — |
| `--quick` | 缩减重复次数与规模档位，约 1/4 时间 | 冒烟用，精度降低 |
| `--mte-sizes 64k,1m,...` | 实验 3 工作集档位；支持 `k/m/g` 与十进制/0x，对齐 64B | timed |
| `--mte-only` | 只跑实验 3 | timed；与另两个 only 互斥 |
| `--vec-sizes 64,256,2k,...` | 实验 4 elems 档位；对齐 repeat 量子并钳 UB 上限 | timed |
| `--vec-only` | 只跑实验 4 | 同上 |
| `--cube-sizes '128,128,32;...'` | 实验 5 tile 列表，分号分隔，每项 `m0,n0,k0` | timed；须满足 L0/L1 预算 |
| `--cube-only` | 只跑实验 5 | 同上 |
| `--analyze <csv> ...` | 读取 profiler CSV 输出分析报告 | 必须为第一个参数 |

`--*-only` 在默认构建下直接报错。实验 3/4 的 `iters` 由脚本按“总搬运量 / 总元素量
恒定”自适应；实验 5 缺省为五个固定 tile。

### 2.4 profiler 外部口径

```bash
python tests/performance/perf_xlite_ops.py tests/performance/micro_bench.py  # → CSV
python tests/performance/micro_bench.py --analyze xlite_prof_results/<csv>
```

- 报告分段：`[1]` launch floor、`[2]` 标量每操作成本、`[3]` 槽模型、`[4]` AIV vs
  AIC、`[5]` 循环开销分解、`[6]` `bench_timed` 外部视角、`[7]` 自动结论、`[8]`
  `bench_mte` 外部视角、`[9]` `bench_vec` 外部视角。
- 干净 wall 口径：`perf_xlite_ops.py` 配置区 `DEVICE_TIME` 置 False。
- `bench_*` 的 kernel 名按变体派生，自动归因会拒绝；`KERNEL_OP_OVERRIDES` 已按
  前缀指回。实验 5 目前没有外部视角分析段。

### 2.5 调用约束

- `bench_mte/bench_vec/bench_cube` 走 `Runtime` 私有流，与 torch 当前流不排序；
  调用前必须 `torch.npu.synchronize()`（`micro_bench.py` 的包装已内置）。
- ticks / acc 按 64B/block 步距分配，紧排会被跨核同线 store 互踩。
- host 校验：`div` 拒绝 seed=0；`add_unroll4` 要求 iters 为 4 的倍数；MTE 的
  `bytes` 为 32B 倍数（chase 64B）；向量 `elems` 为 repeat 量子整数倍且不超 UB；
  Cube 的 `m0/n0/k0` 为 16 的倍数且满足 L0/L1 预算。
- blockNum：empty / MTE / VEC 族 0 → 满核（chase 恒 1）；标量 / Cube 族 0 → 1。

## 3. 实现原理与数据说明

三个合并 kernel（`bench_aic` / `bench_aiv` / `bench_mix`，每 TU 一个 kernel，见 3.7）共用统一签名
`bench_<ct>(GM_ADDR p0, p1, p2, p3, ticks, uint32_t seed, uint64_t sz0, sz1, sz2, uint32_t iters, uint32_t op)`，
`op` 取 `csrc/kernels/kernel_param.h` 的 `BenchOp` 枚举，kernel 顶部 `switch(op)` 分发到对应 body 宏；除 `op`/`ticks` 外的参数槽按实验复用——scalar 用 `p0`(out) + `seed`/`iters`，MTE 用 `p0`(src)/`p1`(dst)/`sz0`(bytes)，vec 用 `p0`(src)/`p1`(out)/`sz0`(elems)，cube 用 `p0/p1/p2`(A/B/C) + `sz0/sz1/sz2`(m0/n0/k0)，empty 全不使用（host 以 nullptr 传入）。`seed` 以 uint32 位模式过桥（`fadd` 变体在核内经 union 还原 float：device 侧无双精度通路，csrc kernel 标量参数只有 32/64 位）。

核型形态：`bench_aiv`/`bench_aic` 为单核 kernel（`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY / KERNEL_TYPE_AIC_ONLY)`，AIV/AIC 各数自己的 block）；`bench_mix` 为 `KERNEL_TYPE_MIX_AIC_1_2`（1 AIC : 2 AIV 硬件配对，`blockNum` 指 Cube block 数），仅 EMPTY case。CANN 会把 AIC kernel 下发到全部 cube 核，cube case 以 `block_idx < block_num` 守卫早退（无 tile 的核不做 SetFlags/WaitFlags）。

三种形态的数据流与同步一览（逐实验细节见 3.2–3.6）：

| 族 | 核型 | 数据流 | 同步 / 屏障 |
|----|------|--------|-------------|
| empty | AIV / AIC / MIX | 无计算、无搬运 | 无 |
| scalar | AIV / AIC | 寄存器依赖链（anti-DCE：累加结果直写 GM；anti-folding：操作数与计数器纠缠） | 收尾标量 store 后 `PipeBarrier<PIPE_ALL>()` |
| mte | AIV | GM↔UB：read = MTE2 流式灌 `ring[2]` 双 tile；write = 计时段外填充 `pat` 后 MTE3 流式写；copy = `buf[2]` 上 MTE2↔MTE3 ping-pong；chase = 64B 块 GM→UB + 标量读出下一偏移的依赖链 | read 逐段无同步（尾段 `MTE2_S` 事件对后消费）；write 计时前 `MTE2_MTE3` ID0 一对；copy 每段 `MTE2_MTE3`/`MTE3_MTE2` 事件 0/1 flag 对 + 每 rep 双 flag 排空；chase 每步 `MTE2_S` ID0 |
| vec | AIV | UB 驻留：计时前 MTE2 stage-in `dst`/`cst`，chunk 循环（≤ `VECTOR_MAX_REPEAT`=255 repeat/次）纯 V 管计算，计时后 MTE3 copy-out 到每 block 独立段 | stage-in 后 `MTE2_V` ID0 一对；每 chunk 末 `PipeBarrier<PIPE_V>()`（RAW 竞态） |
| cube | AIC | 单次 `Matmul::Run()`（`csrc/kernels/matmul.h` 的 `Matmul`）：GM→L1(Nd2Nz)→L0A/L0B 乒乓→`CalMmad`→L0C→FIX 管写 GM；依赖链由 host 多次下发 | `Matmul` 的 `SetFlags`/`WaitFlags` 事件族（`M_MTE1`/`MTE1_MTE2`/`MTE2_MTE1`/`MTE1_M`/`M_FIX`/`FIX_M` 等） |

### 3.1 公共机制：kernel 内 SYS_CNT 计时

- `GetSystemCycle()` 读 SYS_CNT，固定 50 MHz（非核频），`cycles / 50 = µs`，
  分辨率 20 ns；单条指令成本须用 iters 斜率法。
- 三个采样点：t0 测量区起点；t1 循环/搬运全部下发完；t2
  `PipeBarrier<PIPE_ALL>()`（R15-2 换出，原 `pipe_barrier(PIPE_ALL)`，dav_c220 impl 同一条指令）排空后（真实完成）。
- 三个口径：`issue = t1-t0`、`complete = t2-t0`（主口径）、`drain = t2-t1`
  （在飞指令排空）。
- ticks 由调用方预分配，采样值先存寄存器，测量区关闭后批量回写；边采边写会让
  MTE3 store 落进被测区间。
- 多 block 聚合取各 block complete 的最大值（最慢 block 决定 kernel 完成）。
- 每 block 输出独占一条 64B GM line（`BENCH_MTE_STRIDE`），避免同线互踩。
- timed 与 untimed 同源：同一生成宏的两套定义，函数体一致，只多打点与 ticks 回写。

### 3.2 实验 1：空算子 launch floor

kernel 无计算/搬运/同步，测一次 launch 的 device 侧固有开销（下发-调度-执行-返回）。
`empty_mix` 为 MIX_AIC_1_2（1 AIC : 2 AIV）；blockNum 对 AIV/AIC 分别指对应核的
block 数，MIX 指 Cube block 数（硬件配 2 个 AIV）。合并 kernel 的统一签名保留
`p0..p3`/`ticks` 等 GM 槽位，EMPTY case 全部不使用（host 以 nullptr 传入）——签名
对所有 body 统一，host stub 提取器也要求参数表非空。

**数据说明**：运行输出 `wall_med_us`（含 host 下发 + 同步）；device 精确值看
`--analyze [1]`。空 kernel 的 wall 远大于 device，说明小 kernel 端到端成本由 host
下发与同步主导，减少下发次数（融合）比选核型收益更大。

### 3.3 实验 2：标量依赖链

变体为 `add / xor / mul / div / fadd / add_unroll4` × `{aiv, aic}`，`iters` 均按
总运算次数计（`add_unroll4` 内部除以 4），ns/op 可直接对比。add/xor/unroll4 的
操作数与循环计数器纠缠（`x ^ i`），mul/div/fadd 用普通操作数。

**测量有效性**：

1. anti-DCE：累加结果在循环后直写 GM + `PipeBarrier<PIPE_ALL>()`。
2. anti-folding：仅靠运行时 `seed` 不够，bisheng 会把 `acc += x` 重结合为闭式解；
   故操作数与计数器纠缠。mul/div/fp32 链无廉价闭式解，无需纠缠。
3. 链式语义：每迭代消费上一结果，测得“运算延迟 + 循环控制”，不是吞吐。
4. 双通道可编译：结果回写用标量直存 GM（UB→GM 搬运 intrinsic 在 cube 通道不可
   用），每 launch 一次的成本只进截距。

**三方程分解**（b=循环控制、a=add、o=xor）：`s1 = b+a+o`、`sx = b+2o`、
`s4 = b/4+a+o`，解得 `b = 4(s1-s4)/3`、`o = (sx-b)/2`、`a = s1-b-o`。mul/div/fadd
直接测得“运算 + 循环控制”之和。

**数据说明**：2a 与 Python 参考模型逐位比对；2b 为含 host 的 wall 粗测；2c 输出
`issue / compl / ns/op / drain`，`ns/op = compl×1000/iters`。不同 iters 下 ns/op
应基本相等。`--analyze [2]` 拟合斜率与截距，`[3]` 槽模型，`[4]` AIV/AIC 对比，
`[5]` b/a/o 分解，`[6]` timed 与 untimed 之差（应为打点机制开销）。纯标量链
`drain ≈ 0`，是计时机制的零点校准。

### 3.4 实验 3：MTE 内存微基准

四个 kernel 共用 `bench_mte` 入口：

| kernel | lmbench 对应 | 机制 | bytes / iters |
|--------|--------------|------|---------------|
| `mte_read_aiv` | `bw_mem rd` | MTE2 GM→UB，96KB×2 双缓冲，逐段无同步 | 每 rep 流过量 / rep 数 |
| `mte_write_aiv` | `bw_mem wr` | tile 在计时段外填充后 MTE3 流式写 GM | 同上 |
| `mte_copy_aiv` | `bw_mem bcopy` | MTE2↔MTE3 ping-pong（flag 对） | 同上，字节只计一遍 |
| `mte_chase_aiv` | `lat_mem_rd` | 64B 块 GM→UB + 握手 + 读出下一偏移 | 工作集 / 追逐步数 |

- `src` 为 INT8 工作集；read/chase 的 `dst` 为 INT32（acc 字按 64B 步距），
  write/copy 的 `dst` 为 INT8；`ticks` 每 block 独占一条 64B line。
- 非 chase 时 block 以 grid-stride 平分工作集：block b 从 `b*96KB` 起，步长
  `blockNum*96KB`，尾段收缩。chase 恒 1 block。
- chase 工作集为随机单一环置换：`size/64` 个 64B 块，块首 u32 存后继块偏移。
- MTE intrinsic 仅 vec flavor 支持，生成宏用 `__DAV_C220_VEC__` 或 `__DAV_C310_VEC__`
  （CANN 双架构守卫）守卫，cube 通道得到同签名空体。

**数据说明**：3a 核对 copy/write/read/chase；3b 用 iters 翻倍检查搬运未被消解；
3c 输出 `issue / compl / drain / 聚合 GB/s / 每核 GB/s`，聚合
`GB/s = iters*bytes/compl`，每核 = 聚合 / actB（`actB` 为实际有工作的 block 数）；
3d 输出 `ns/步 = compl/iters`。带宽分母必须用 complete：MTE 是异步引擎，drain
可能很大。带宽 sweep 不刻意 flush L2，曲线在 L2 容量处出现拐点。chase 是“经 MTE
的 load-to-use”（含下发 + GM 时延 + 握手 + 标量读），不能当裸 HBM 时延引用。

### 3.5 实验 4：向量指令微基准

变体：`add_f32 / mul_f32 / add_i32 / add_f16 / sqrt_f32 / exp_f32`，数据 UB 驻留，
每 chunk 256B，只跑 AIV。

**载体差分**：`dst = op(dst)` 直链会发散或收敛，改为 `dst = dst * op(c)`，取
`op(c)=1` 使 dst 逐位不变；`cost(op) = compl(本变体) − compl(mul_f32 同参数)`。
sqrt 不在依赖链上，差分量是“mul 链上再加一条超越指令”的边际成本，不是孤立吞吐。
`xor_u32` 不可实现（无 raw 32 位 vxor、host 无 INT16），以 add_i32 替代。

**RAW 竞态**：相邻向量指令的读与在飞写会重叠，不插屏障时连续加法只有一次生效；
每 chunk 末尾必须 `PipeBarrier<PIPE_V>()`（原 `pipe_barrier(PIPE_V)`，指令不变；二元与载体变体各恰一条，差分不受污染）。
因此小向量档测的是“一条指令 + 一条屏障”的节拍。

**参数**：`src = [x0; c]`；`out` 每 block 独立一段；`elems` 为 repeat 量子整数倍，
且 `2*elems*sz + scratch ≤ UB_SIZE(196608)`（4B dtype 上限 16384，2B 上限 32768）。

**数据说明**：4a 用最小/最大 elems × 单 block/满核做全数组逐位比对；4b 用 iters
翻倍检查指令未被消解；4c 输出 `ns/elem = compl×1000/(iters×elems)`、
`Gelem/s` 与超越函数差分表。小向量档由固定开销主导，大向量档趋近饱和吞吐。V pipe
的 drain 很小（逐 chunk 屏障把完成信息拉回 issue 端）。

### 3.6 实验 5：Cube matmul 微基准

每次下发执行一次完整 `Matmul::Run()`（`csrc/kernels/matmul.h` 的 `Matmul`）。kernel 内不循环：flag
生命周期在 `kLoop <= 4` 的 tile 上不能干净重置，几轮后 L0A/L0B 读写冲突；依赖链
由 host 多次下发实现。`blockNum` 恒 1，未分到 tile 的核早退。bench 的 k0 为被测 tile 的 K 量程：
`cube_mmad_body` 直接以 `k0` 作为 `Matmul::Init` 的 `k0` 下发（GEMM 的 `k` 同为 `k0`，
`kLoop=1`，单次 Mmad）。tile 约束（m0/n0/k0 为 16 的倍数）：`L0A=4*m0*k0≤64KB`、
`L0B=4*n0*k0≤64KB`、`L0C=4*m0*n0≤64KB`、`L1=(8*m0+4*n0)*k0*4≤512KB`（half：2 乒乓
× (m0×8k0 + n0×4k0) × 2B）。host 预算检查（`csrc/op.cpp` 的 `XliteOpBenchCube`）在
host TU 内自带一份 `PINGPONG_BUF_NUM=2` 常量与 kernel 侧
`csrc/kernels/kernel_macro.h` 的 `PINGPONG_BUF_NUM` 保持同步——该头是 device-only
（引入 `kernel_operator.h` 与 `using namespace AscendC`），host 侧无法包含。

**数据说明**：5a 与 numpy `A@Bᵀ` 比对；5b 用 host 下发次数翻倍检查未消解；5c 输出
`wall us/launch`（含 host）、`issue / compl / drain` 与
`TFLOPS = 2*m0*n0*k0/compl/1e6`。Cube 吞吐看核内 complete，端到端下发成本看 wall。

### 3.7 实现与构建机制

| 文件 | 职责 |
|------|------|
| `csrc/kernels/microbench.h` | 全部实现：五族 body 宏、核型路由、双风味守卫、`cube_mmad_body` 模板。R15-2 将其核内同步原语（`pipe_barrier` ×22、`set_flag`/`wait_flag` ×20）换为 AscendC `PipeBarrier<PIPE_ALL/PIPE_V>` 与 `SetFlag`/`WaitFlag<HardEvent::MTE2_S/MTE2_MTE3/MTE3_MTE2/MTE2_V>`（映射逐条平移，指令不变；MTE/VEC body 仅在 AIV flavor 编译，AIC no-op 守卫不触达）；向量族计算内建（`vadd`/`vmul`/`vsqrt`/`vexp`）后换为 AscendC Level-0 `Add`/`Mul`/`Sqrt`/`Exp`（`isSetMask=false` + body 顶部钉满掩码，`csrc/kernels/quant.h` 同款）——CCE BuiltIn 无跨代兼容保证且 dav_3510 无实现，timed 向量族此前仅在 2201 可编（issue #47 T5）；910B 实测 A/B：二元链四变体全部档位 ≤1%（dav_c220 Level-0 实现即同一条内建指令），sqrt/exp 载体链（双算子依赖链）有固定 ~13 ns/chunk 代码生成附加（64 元素档 +70%、16384 元素饱和档 +4%），载体数字自成新基线、勿与旧 log 互比 |
| `csrc/kernels/kernel_param.h` | 共享常量与枚举；`BenchOp` 枚举（`BENCH_OP_*`），host 与 kernel 共用 |
| `csrc/kernels/kernel_macro.h` | 通用 kernel 内 SYS_CNT 采样（`BENCH_TICK*`） |
| `csrc/kernels/bench_aic.cpp` | 1 个 `bench_aic` kernel，`switch(op)` 分发 AIC 有效 op |
| `csrc/kernels/bench_aiv.cpp` | 1 个 `bench_aiv` kernel，`switch(op)` 分发 AIV 有效 op |
| `csrc/kernels/bench_mix.cpp` | 1 个 `bench_mix` kernel，仅 EMPTY case |

- 每个核型一个合并 kernel（`bench_aic` / `bench_aiv` / `bench_mix`），kernel 内按
  `uint32_t op` 参数 `switch` 分发到对应 body 宏；op 枚举单源在 `kernel_param.h`
  的 `BenchOp`，host（`op.cpp`）与 kernel 共用，dispatch 不会失配。host 6 个
  `XliteOpBench*` 函数按变体名选 `BENCH_OP_*` 常量，末尾单发
  `aclrtlaunch_bench_<ct>(..., op)`。
- `MICROBENCH_TIMED` 由 CMake 选项 `XLITE_BENCH_TIMED` 控制（默认 OFF）。两种构建都是
  同一批 3 个 TU：OFF 时只编译 untimed case（EMPTY + 6 scalar）；ON 时同一批 kernel
  内追加编译 timed 孪生、Cube、MTE、向量族 case（case 标签与 host 入口均由
  `MICROBENCH_TIMED` 门控），不新增 TU。
- 宏经 `ascendc_compile_definitions` 送进 precompile / preprocess / aic / aiv 四个阶段，
  host 侧由 `target_compile_definitions` 给 `xlite` 与 `_C`。
- 合并后各 body 的代码生成上下文与原 per-TU 基线不同（switch 与兄弟 body 对编译器
  可见），数值自成基线；切换构建或增删 op 后须重新定标，不得与旧 per-TU 数或跨构建
  互比。

### 3.8 片上缓冲分配与占用汇总

五族实验按档位使用片上缓冲，来源有二：实验 3/4 的 AIV 档在 body 宏内以
`__ubuf__` 指针直接钉在固定 UB 偏移上、搬运点经 `csrc/kernels/kernel_macro.h` 的
`UbView` 构造局部 `LocalTensor` 视图（`csrc/kernels/microbench.h` 的
`BENCH_MTE_READ_BODY` / `BENCH_MTE_COPY_BODY` / `BENCH_VEC_BIN_BODY` /
`BENCH_VEC_CARRIER_BODY`），实验 5 的 Cube 档复用 `csrc/kernels/matmul.h` 的
`Matmul::Init`（`Matmul<half, float, half>`，见 3.7）按 tile 形状排布 L1/L0A/L0B/L0C。
硬件容量（910B/dav C220，NpuArch 2201，CANN 平台配置）：L0A 64KB、L0B 64KB、
L1 512KB，L0C 总容量 128KB（`l0_c_size=131072`，16 bank × 8KB），Mmad 累加缓冲即 `TPosition::CO1` 且占满整个 L0C；AIV UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_param.h`
的 `UB_SIZE`，4KB×48 bank），每 AIV block 一份。

**空档与标量档无片上缓冲**：实验 1（`empty_{aiv,aic,mix}`）与实验 2
（`scalar_<op>_{aiv,aic}` 及其 timed 孪生）不分配任何 UB/L1/L0——`acc`/`x` 与计时槽
`benchTicks[8]`（`BENCH_TICKS_DECL`）全部驻留寄存器，结果与 ticks 以标量 store 直写
GM（UB 搬运 intrinsic 在 cube 通道不可用，见 3.3/3.7），MIX 档仅 EMPTY、同样无缓冲。

**实验 3（MTE 档，AIV UB，预算 192KB；四变体互斥，占用与工作集 sz0 无关）**

| 变体 | 缓冲（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|------|--------------|-------|----------|----------|-----------|
| `mte_read_aiv` | `ring[2]`（UB 偏移 0 / `BENCH_MTE_TILE`） | uint8 | 2（双 tile 轮转，逐段无同步） | `BENCH_MTE_TILE=UB_SIZE/2` | 196608 |
| `mte_write_aiv` | `pat`（UB 偏移 0） | uint8 | 1（计时段外填充一次） | `MIN(sz0, BENCH_MTE_TILE)`，满档 98304 | 98304 |
| `mte_copy_aiv` | `buf[2]`（UB 偏移 0 / `BENCH_MTE_TILE`） | uint8 | 2（MTE2↔MTE3，flag 事件0/1） | 同 `ring` | 196608 |
| `mte_chase_aiv` | `ptr`（UB 偏移 0） | uint8 | 1 | 64（每步一个 64B 块） | 64 |
| **峰值占用（mte_read / mte_copy）** | | | | | **196608** |

**实验 4（VEC 档，AIV UB；典型档位取最大 elems——4B 变体 16384、f16 变体 32768，bytes 同为 65536）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 二元链占用（B） | 载体占用（B） |
|------|--------------|-------|----------|----------|------------------|---------------|
| `dst` | elems 个 T（65536B，UB 偏移 0） | float / int32_t / half | 1 | `elems*sizeof(T)` | 65536 | 65536 |
| `cst` | elems 个 T（65536B，UB 偏移 bytes） | 同上 | 1 | 同上 | 65536 | 65536 |
| `tmp` | 255 repeat × 256B（UB 偏移 2*bytes） | float | 1（仅 sqrt_f32 / exp_f32） | `BENCH_VEC_TMP_BYTES=255*256` | —（不分配） | 65280 |
| **合计** | | | | | **131072** | **196352** |

**实验 5（Cube 档，AIC，复用 `Matmul<half,float,half>`；典型档位取缺省五档中 L1 最深的 (m0,n0,k0)=(128,128,64)，hasBias=hasDeqScale=false）**

AIC L1（A1/B1，容量 512KB）：

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|------|---------------|-------|----------|----------|------------|
| `l1aBuf` | `(m0, k8TileSize=8*k0=512)`（K 方向预取窗） | half | 2（事件0/1） | `m0*k8TileSize*sizeof(half)` | 262144 |
| `l1bBuf` | `(n0, k4TileSize=4*k0=256)` | half | 2（事件2/3） | `n0*k4TileSize*sizeof(half)` | 131072 |
| **合计** | | | | | **393216** |

AIC L0A（A2，容量 64KB）：

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|------|---------------|-------|----------|----------|------------|
| `l0aBuf` | `(m0, k0=64)`（`Matmul::Init` 的 k0，即单次 Mmad 的 K 量程） | half | 2（事件0/1） | `m0*k0*sizeof(half)` | 32768 |
| **合计** | | | | | **32768** |

AIC L0B（B2，容量 64KB）：

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|------|---------------|-------|----------|----------|------------|
| `l0bBuf` | `(n0, k0=64)` | half | 2（事件0/1） | `n0*k0*sizeof(half)` | 32768 |
| **合计** | | | | | **32768** |

AIC L0C（CO1 区，容量 128KB）：

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|------|---------------|-------|----------|----------|------------|
| `l0cBuf` | `(m0, n0)` | float | 1（事件0） | `4*m0*n0`（fp32 累加） | 65536 |
| **合计** | | | | | **65536** |

**占用汇总**（各档位峰值 vs 硬件容量；字节数）：

| 存储级 | 硬件容量 | 档位 | 占用 | 占比 |
|--------|----------|------|------|------|
| AIV UB | 192 KB | MTE read / copy | 196608 B | 100% |
| AIV UB | 192 KB | MTE write / chase | 98304 B / 64 B | 50% / <0.1% |
| AIV UB | 192 KB | VEC 最大档（二元链 / 载体） | 131072 B / 196352 B | 66.7% / 99.9% |
| AIC L1 | 512 KB | Cube (128,128,64) | 393216 B | 75% |
| AIC L0A | 64 KB | 同上 | 32768 B | 50% |
| AIC L0B | 64 KB | 同上 | 32768 B | 50% |
| AIC L0C（CO1） | 128 KB | 同上 | 65536 B | 50% |

要点：

- **两族 AIV 档几乎钉满 UB**：`BENCH_MTE_TILE = UB_SIZE/2` 让 read/copy 的双 tile
  乒乓恰好 2×96KB=192KB 顶满 UB；VEC 的 host 预算 `2*elems*sz + BENCH_VEC_TMP_BYTES
  (65280) ≤ UB_SIZE`（`csrc/op.cpp` 的 `XliteOpBenchVec`）即由此而来——4B 上限
  16384 elems、2B 上限 32768，两者 bytes 相同（65536），最大档仅余 256B。顶满 UB 的
  档位与 c220 库保留 scratch 带（UB 顶端 8KB，`[TMP_UB_OFFSET=184KB, UB_SIZE)`，仅
  `Select`/`AddDeqRelu` 会写，见 `csrc/kernels/kernel_macro.h` 的顶端保留区注释）相安：
  MTE/VEC body 均不调用这两类 helper；
- Cube 档占用随 tile 参数线性走：`L1=(8*m0+4*n0)*k0*4`、`L0A=4*m0*k0`、`L0B=4*n0*k0`、
  `L0C=4*m0*n0`（host 校验 L0A/L0B/L0C≤64KB、L1≤512KB，见 2.5）；缺省五档中
  (128,128,64) 与 (64,256,64) 的 L1 最深（393216B，75%），m0=n0=128 的 tile 把
  L0C 恰好顶到 64KB 校验上限——按 CO1 128KB 硬件容量仅 50%，host 校验口径严于硬件；
- 空/标量/MIX 档无任何片上缓冲（见上文），全档位里只有 MTE/VEC/Cube 三族占 UB 或
  L1/L0；
- dtype 对 AIV 档占用无影响：MTE 工作集恒为字节 tile；VEC 默认档位按 repeat 阶梯
  （1/4/16/64/256）×每 repeat 元素数取 elems，2B/4B 折算后 bytes 相同；Cube 档固定
  half 输入 / fp32 累加 / half 输出。

## 4. 实测经验

**测量有效性**

- 运行时 `seed` 不足以阻止编译器把 `acc += x` 重结合为闭式解，必须让操作数与
  循环计数器纠缠。
- 空 inline-asm 屏障不可用：aicore 后端只支持 64 位 `"l"` 约束，往返开销会淹没
  被测运算。
- 1 槽级整数运算对 TU 代码生成上下文敏感：同 TU 增删其他 kernel 会让未改动的
  kernel 漂移发射槽数；默认 TU 必须冻结。
- profiler 与核内口径之差 = kernel 前后缀；大额分配后的首调、满核配置会出现单向
  膨胀（派发倾斜 + 收尾），属口径差异。稳态看核内窗口，端到端看 `device_us`。

**硬件与工具链**

- MTE 是异步引擎，带宽分母必须用 complete；drain 可能占很大比例。
- 跨核标量 GM store 打进同一 64B line 会整线互踩且不可恢复；ticks/acc 必须
  64B/block 独占（MTE3 store 不受影响）。
- `rt.stream` 与 torch 流不排序，不同步会与 H2D 上传 / `zeros` 填充竞态，且为
  间歇性；调用前必须同步。
- V pipe 相邻指令存在真实 RAW 竞态，`PipeBarrier<PIPE_V>()`（原 `pipe_barrier(PIPE_V)`）
  是载荷性的，生产 kernel 同样绕不开。
- Cube 不能在 kernel 内循环 `Matmul::Run()`；CANN 会在所有 cube core 上 launch，
  无 tile 的核必须早退。
