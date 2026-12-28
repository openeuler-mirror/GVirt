# dequant_swiglu_quant

## 功能概述

融合 W8A8 MoE gate/up 投影之后的逐行反量化、BF16 SwiGLU 和动态 INT8 量化。输入为 grouped matmul 的 FP16 FixPipe 输出，输出为 down 投影所需的 INT8 激活和 FP32 行 scale。

```text
gate, up = BF16(x * inScale).split(D)
if L > 0:
    gate = min(gate, L)
    up = clamp(up, -L, L)
h = BF16(silu(gate) * up)
outScale = absmax(h) / 127
out = dynamic_quant(h)
```

## 输入输出参数

算子入口要求所有非空张量与 runtime 位于同一 NPU，并使用连续 ND 布局。检测到 FRACTAL_NZ 时报告错误。

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| x | 输入 | [M, 2D] | FP16 | 连续行主序，前 D 列为 gate |
| inScale | 输入 | [M] | FP32 | gate/up 投影共用的输入行 scale |
| out | 输出 | [M, D] | INT8 | 量化激活 |
| outScale | 输出 | [M] | FP32 | 激活量化的行 scale |
| num | 可选输入 | [1] | INT32 | 设备侧有效行数，限制在 [0, M]；Python 传空张量表示 M |
| m | 标量 | — | uint32_t | 物理行数 M |
| dim | 标量 | — | uint32_t | 输出宽度 D，要求 32 对齐且不超过 8192 |
| swigluLimit | 标量 | — | float | 正数启用 clamp |

## 支持的数据类型

`csrc/kernels/dequant_swiglu_quant_bfloat16_t.cpp` 使用 FP16 输入、BF16 中间舍入、FP32 计算及 INT8 输出。Xlite 的 W8A8 routed expert 在宽度符合契约且 gate/up 投影走串行 grouped matmul 派发时使用该路径。该融合当前默认关闭（26.12.22 daily 中 512/512 decode-only 场景较 rc7 回退 ~5-7% TPOT/吞吐，同构建 A/B 关闭融合后回到 rc7 水位；待融合按 shape 回避后再评估恢复默认），设置 `XLITE_ENABLE_MOE_SWIGLU_FUSION=1` 可启用。

## 实现原理

AIV 按实际有效行数分配连续行区间。每批行数由 UB 大小和向量 repeat 数量上限共同决定，计算宽度向上补齐到 128 个元素。GM→UB 的两次 2D DMA 分别加载 gate 和 up，尾块只搬运有效行及有效列。两次 BF16 cast 对应原链路反量化和 SwiGLU 写回时的两次舍入。

`SwiGLUFloat` 复用 BF16 SwiGLU 的计算次序。动态量化只归约有效列，沿用 FP32→FP16 ODD→INT8 RINT 的 cast 链。MTE2→V 和 V/S→MTE3 分别同步读入及输出，MTE3→S 确认写回后释放本批 UB。

### 片上缓冲分配与占用汇总

以 GLM-5.3-Flash 的 D=2048、每核至少 5 个有效行为例。每核最多 5 行一批。设 `E=批行数×补齐列宽`。本算子无乒乓（各缓冲份数均为 1），批内串行计算；MTE2/V/S/MTE3 事件统一使用单一事件族 `EVENT_ID0`（`MTE2_V`/`S_V`/`V_S`/`S_MTE3`/`V_MTE3`/`MTE3_S`/`V_MTE2`）。

| 缓冲 | 单份 shape | dtype | 份数 | 字节公式 | 典型占用 B |
| --- | --- | --- | --- | --- | ---: |
| staging | [2E] | FP16，复用为 BF16 | 1 | 4E | 40960 |
| gate | [E] | FP32，复用为 absmax scratch | 1 | 4E | 40960 |
| up | [E] | FP32 | 1 | 4E | 40960 |
| activation | [E] | FP32 | 1 | 4E | 40960 |
| quant | [E] | INT8 | 1 | E | 10240 |
| scale | [批行数] | FP32 | 1 | 4×批行数 | 20 |
| **合计** | | | | | **174100** |

| 存储级 | 硬件容量 B | 占用 B | 占比 |
| --- | ---: | ---: | ---: |
| AIV UB | 196608 | 174100 | 88.6% |
