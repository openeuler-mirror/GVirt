# hc_pre_fused

## 功能概述

DeepSeek-V4 Hyper-Connection **pre 激活全链路融合算子**:把 `XModel::ForwardHcPre` 由
四个独立算子组成的链(`norm_bfloat16_t` → `matmul_float` → `hc_act_float` /
`hc_split_sinkhorn`,V4.1 再加 `hc_pre_bfloat16_t`)折叠进**一次
`KERNEL_TYPE_MIX_AIC_1_2` 混核 launch**,AIC(Cube)与 AIV(Vector)在同一个
kernel 内按 m 行 tile 流水协作,消除 3~4 次 launch 间隙与 stream 同步开销。

数学语义与组合链一致(m > 32 逐位一致;m ≤ 32 走 decode split-K,重结合 fp32
求和、容差一致,见下文"精度对齐"):

```text
hc_dim = hc_mult * hidden;  mix_hc = (2 + hc_mult) * hc_mult(head 模式为 hc_mult)
x_norm[m, hc_dim] = rmsnorm_noaffine(x[m, hc_dim])            # bf16 入, fp32 工作区
mixes[m, mix_hc]  = x_norm @ hc_fn^T                          # fp32 GEMM, fp32 工作区
pre[m, K]         = sigmoid(mixes[:, :K]     * scale[0] + base[:K])     + eps
post[m, K]        = 2 * sigmoid(mixes[:, K:2K] * scale[1] + base[K:2K])
comb[m, K*K]      = sinkhorn(softmax(mixes[:, 2K:] * scale[2] + base[2K:]) + eps)
y[m, hidden]      = sum_h pre[m, h] * x[m, h, hidden]         # 合并, bf16 出
```

三种 `mergeMode`(对应原链的三条路径):

| mergeMode | 等价原链 | 行为 |
|---|---|---|
| 0 | `hc_split_sinkhorn` | 只写 pre/post/comb,不做 merge(y 不落盘) |
| 1 | `hc_act` preSum=1(V4) | kernel 内算 pre 并直接做 pre sum,只写 post/comb/y |
| 2 | `hc_split_sinkhorn` + `hc_pre`(V4.1) | 写 pre/post/comb **且**用外部 `preMix` 路由权重做 merge |

head 模式(`hc_head`,host 侧由 `hcFn.shape[0] == hcMult` 识别):mixes 只有
`[m, K]`、scale 只有 1 个标量,仅算 pre(+merge),不算 post/comb/Sinkhorn。

## 输入输出参数

Python 侧:

```python
hc_pre_fused(
    rt,
    x,
    hc_fn,
    hc_scale,
    hc_base,
    post,
    comb,
    output,
    hc_mult,
    norm_eps,
    hc_eps,
    sinkhorn_iters,
    merge_mode,
    pre=None,
    pre_mix=None,
)
```

| 参数 | 方向 | Shape / Dtype | 说明 |
|---|---|---|---|
| x | 输入 | `[m, hc_dim]` bf16 | 残差(RMSNorm 输入 + merge 源;3-D 调用方先展平,与 ForwardHcPre 一致) |
| hc_fn | 输入 | `[mix_hc, hc_dim]` fp32 | GEMM 权重(Linear 布局,等价 `transpose=false` 的 matmul) |
| hc_scale | 输入 | `[3]`(head `[1]`) fp32 | pre/post/comb 三段 scale |
| hc_base | 输入 | `[mix_hc]` fp32 | 三段 bias |
| post | 输出 | `[m, hc_mult]` fp32 | 非 head 模式必给;head 模式可空 |
| comb | 输出 | `[m, hc_mult*hc_mult]` fp32 | 同上 |
| output | 输出 | `[m, hidden]` bf16 | merge 输出(mergeMode 1/2);mergeMode 0 可空 |
| hc_mult | 输入 | int | K,限定 [1, 7](== 8 命中 SetMask 全掩码特例,host 拒绝) |
| norm_eps | 输入 | float | RMSNorm eps(`_c.normEps`) |
| hc_eps | 输入 | float | pre / softmax / Sinkhorn 分母 eps(`_c.hcEps`) |
| sinkhorn_iters | 输入 | int | Sinkhorn 迭代次数 |
| merge_mode | 输入 | int | 0/1/2,见上表 |
| pre | 输出 | `[m, hc_mult]` fp32 | mergeMode 0 必给;mergeMode 2 可省(op 内部从池中取一次性 scratch 承接,对应 ForwardHcPre 的丢弃式 preSink) |
| pre_mix | 输入 | `[m, hc_mult]` fp32 | mergeMode 2 的外部 merge 系数;其余模式忽略 |

host 封装 `XliteOpHcPreFused`(`csrc/op.cpp`)内部从池中取两个中间工作区:
`xNorm [m, hc_dim]` fp32(AIV norm → AIC GEMM 的 A 操作数)与
`mixes [m, mix_hc]` fp32(AIC GEMM 输出 → AIV act 输入),launch 后归还。
launch 维度 = 全栅格 `aicNum`(`KERNEL_TYPE_MIX_AIC_1_2` 下 AIV 数为其 2 倍);
kernel 的两道 SyncAll 按物理核阵列计数,部分栅格发射会挂死,故覆盖
`PickMatmulTiling` 建议的 launch 数(其结果只用于 tiling)。

## 支持的数据类型

`csrc/kernels/hc_pre_fused_bfloat16_t.cpp` 实例化 `HC_PRE_FUSED_FUNC_DEFINE(bfloat16_t)`
即 `hc_pre_fused_bfloat16_t`;模板固定 bf16 I/O + fp32 计算(与组合链一致),
GEMM 为 fp32×fp32→fp32(`Matmul<float, float, float>`)。

## 实现原理

### 流水线与核间同步

launch 维度 L = AIC 数(全栅格,aicNum),AIC:AIV = 1:2。同步只靠**两道硬件
`SyncAll<false>` 屏障**(CANN 的 C->C 链:AIV 从 MTE3 pipe raise → AIC wait →
AIC 从 FIX pipe raise → 全 AIC 屏障 → wake 配对 AIV):

1. **AIV phase 1(norm)**:`m` 行按 flat `block_idx*2+sub` 摊给全部 `2L` 个 AIV
   (各拿 `ceil(m/2L)` 行,不做 pair 内对半切),做 RMSNorm 写 fp32 工作区;
2. **SyncAll #1**:每个 AIV 的 raise 从 MTE3 pipe 发出(norm 例程尾部 MTE3 已
   排空),保证所有 xNorm 行对 AIC 的 L1 装载可见;
3. **AIC(GEMM)**:`TaskTilesInit` 一次,`for idx = block_idx; idx < tiles;
   idx += block_num` 驱动全部 tile(`nLoop == 1` 由 host 保证:n0 ≥ mix_hc,
   单 tile 覆盖整行 mixes);`WaitFlags` 排空 FIX 后进 SyncAll #2;
4. **AIV phase 2(act)**:行同 norm 一样摊满全部 AIV,逐行跑 hc_act 行体
   (门控 + merge;Sinkhorn 按 `hc_act.h` 的 D1 组批——每 AIV 连续 8 个 token
   一组,Gathers 落入 `combBatch` 后整组批化迭代,head/组尾保留逐行),
   mixes(或 split-K partials)已在 #2 后落地。

同步不采用 per-tile 握手而行全栅格摊行 + 一对 SyncAll:GEMM 由 k 流水延迟主导
(~60us,与 tile 数无关),norm/act 由 AIV 并行度主导——行按核阵列摊满,相位
并行度不随 tile 数收缩,中档/大档 m 都能喂满核阵列。

`nLoop == 1` 是 host 硬约束(`PickMatmulTiling` 的 n0 下限 64 ≥ mix_hc,任何
hc_mult ≤ 7 的 shape 都满足):一个 GEMM tile 覆盖整行 mixes。

### decode split-K(m ≤ 32)

单 m-tile(m ≤ 32,host 强制 m0=32/n0=64)时 GEMM 由 per-AIC 的 B 矩阵 DMA +
k 循环流水延迟主导(与 k0 无关)。host 把 k 范围切给 splitK 个 AIC(每片一段,
per-AIC B 流量与 k 步数同比缩小):`splitK = min(aicNum, max(2, hcDim/1024))`,
再以 `kSlice = ceil(hcDim/splitK)` 重推导归一化,**保证每片非空**(host 契约,
kernel 依赖)。每片的 fp32 部分和写入 `mixes` 工作区尾部(行 `[m, (1+splitK)*m)`),
AIV act 逐 lane 求和;splitK 之外的 AIC 只参与屏障、不切片。fp32 k 求和顺序因此
与单片 GEMM 不同(~1e-6 相对),UT 对 m ≤ 32 断言容差而非逐位(见"精度对齐")。

### UB 布局

AIV 两阶段在各自相位独占 UB,相位之间以跨核等待 + 尾部 `PIPE_ALL` 屏障分隔,
两套布局都从 0 起排(互不共存,无需并存预算):

- norm 阶段:复刻 `norm.h` 两套路由。`hcDim > 6144` 走
  `rmsnorm_noaffine_tiled` 的两遍扫描(8192 元素 tile、bf16 in×2 + fp32 calc +
  fp32 out×2 + 32B 标量,共 ~128KB);`hcDim <= 6144` 走 `norm()` 的单遍序列
  (bf16 in×2 + fp32 out×2 + calc0/calc1,hcDim=6144 上限档共 ~120KB)。
- act 阶段:`hc_act.h` 的布局(D1 组批后含 `combBatch` 1024 B 与批化
  `brcbBuf`)+ split reduce 的
  `max(splitK-1, 1) × ROUND_UP(mix_hc*4, 256)` partial 槽(每片独立,无复用;
  splitK=1 也保留 1 槽),
  (merged IO ping-pong + 门控小段),
  hidden=4096/hcMult=4 时 merge 模式约 118~119KB ≤ 192KB;`mergeMode` 分支按需绑定
  inDtype/outDtype/xFp32/yCalc(merge)与 preOut×2(mergeMode 0/2)、
  preGather、preMixRow 双槽(mergeMode 2;extPre 的 merge 系数行为
  `curr` 双槽,与 `mixesUb` 同形态),
  其余段与 `hc_act` 完全一致。

### 精度对齐(与组合链逐位一致)

UT(`tests/kernels/test_hc_pre_fused.py`)对 **m > 32(非分割路径)以
atol=rtol=0 断言逐位相等**;m ≤ 32(split-K)以容差断言(atol=1e-4/rtol=1e-3,
y 为 bf16 量化主导取 2e-2)。逐位成立的机制:

- **GEMM**:AIC 侧用与 `XliteOpMatmul` 相同的 `Matmul<float,float,float>` 类 +
  相同 `PickMatmulTiling` 结果(同 k0 → 同 L0C 累加顺序;swizzle 只重排 tile 归属,
  不改单 tile 数学),mixes 逐位一致;
- **act 行**:复刻 `hc_act.h` 的指令序列——组路径与 `hc_act.h` 的 D1 组循环同构
  (Sinkhorn 组调用以 `tokens=HC_BATCH_GROUP` 复用其 `hc_softmax_rows` /
  `hc_row_normalize` / `hc_col_normalize`),head/组尾保留逐行序列,per-token Sinkhorn
  子例程直接 include 复用;
  行序不同(按 tile 半区)但行间无依赖,逐行逐位一致;
- **norm 行**:复刻 `norm.h` 的 dispatch——`hcDim > 6144` 逐字复用
  `rmsnorm_noaffine_tiled` 的两遍扫描体(含标量 rsqrt 的 Sqrt + S-pipe 读回技巧);
  `hcDim <= 6144` 逐指令复刻 `norm()` 单遍序列(含 `normDim == 128` 的
  `reduce_sum` vcadd 特例与 `duplicate_item` 广播),x_norm 逐位一致。

### 与旧算子的关系

`ForwardHcPre`(`csrc/model.cpp`)现在只调 `XliteOpHcPreFused`(mergeMode 由
preMix 是否为空决定 1/2)。`norm_bfloat16_t` / `matmul_float` / `hc_act_float` /
`hc_pre_bfloat16_t` / `hc_split_sinkhorn` 保留:独立算子仍被其它路径与
`tests/kernels/test_hc_*.py` 使用,也是本算子的逐位参照。

### 片上缓冲分配与占用汇总(AIC L1/L0A/L0B/L0C、AIV UB)

混核算子,两侧片上缓冲来源不同:AIC 侧无自有布局,完全继承共享 `Matmul` 类
(`csrc/kernels/matmul.h` 的 `Matmul::Init`,本算子以
`Matmul<float, float, float>`、`bias=false`/`deqScale=false`/`transpose=false`
实例化,`l1BiasBuf`/`l1DeqScaleBuf` 故不分配);AIV 侧为两套互不共存的相位布局
(norm 先行、act 后行,以两道 `SyncAll` 分隔,各自从偏移 0 起排,`off` 各自独立
累进,`assert(off <= UB_SIZE)` 各一),UB 峰值取两相位较大者。硬件容量基准
(910B/dav C220,NpuArch 2201,CANN 平台配置 `l0_a_size`/`l0_b_size`/
`l0_c_size`/`l1_size`):L1 512KB、L0A 64KB、L0B 64KB、L0C 128KB
(`l0_c_size=131072`,CO1 的 Mmad 累加缓冲占满整个 L0C),UB 取
`UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,4KB×48 bank);AIC
与 AIV 分属不同物理核,L1/L0 与 UB 互不挤占。

典型模型配置取 DeepSeek-V4:hcMult K=4、hidden=4096(hcDim=16384)、mixHc=24、
bf16 I/O + fp32 GEMM。AIC 占用只由分块决定、与 m/n/k 无关,两条典型 regime 同列
对照:prefill(m > 32)沿用 `PickMatmulTiling` 原结果(24-cube 网格、小 n=24 触发
均载 tier:m0=64/n0=64/k0=32,k0 = 1024/dtypeBits = 32);decode(m ≤ 32)host
强制 m0=32/n0=64/k0=32(k0 不变,splitK 只切 k 范围、不改缓冲尺寸)。dtype 单一
实例化,故各表占两列 regime 而非 dtype。

**AIC L1(A1/B1,容量 512KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | decode split-K(m0=32/n0=64/k0=32) | prefill tier(m0=64/n0=64/k0=32) |
|---|---|---|---|---|---|---|
| `l1aBuf` | `(m0, k8TileSize)`=`(m0, 8×k0)` | float | 2(事件 0/1) | `m0*k8TileSize*sizeof(Dtype)` | 65536 | 131072 |
| `l1bBuf` | `(n0, k4TileSize)`=`(n0, 4×k0)` | float | 2(事件 2/3) | `n0*k4TileSize*sizeof(Dtype)` | 65536 | 65536 |
| **合计** | | | | | **131072** | **196608** |

**AIC L0A(A2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | decode split-K | prefill tier |
|---|---|---|---|---|---|---|
| `l0aBuf` | `(m0, k0)` | float | 2(事件 0/1,kIdx2) | `m0*k0*sizeof(Dtype)` | 8192 | 16384 |
| **合计** | | | | | **8192** | **16384** |

**AIC L0B(B2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | decode split-K | prefill tier |
|---|---|---|---|---|---|---|
| `l0bBuf` | `(n0, k0)` | float | 2(事件 0/1,kIdx2) | `n0*k0*sizeof(Dtype)` | 16384 | 16384 |
| **合计** | | | | | **16384** | **16384** |

**AIC L0C(`TPosition::CO1`,容量 128KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | decode split-K | prefill tier |
|---|---|---|---|---|---|---|
| `l0cBuf` | `(m0, n0)` | float | 1(事件 0) | `m0*n0*sizeof(MatDtype)`(Mmad 分形累加,按满 tile 计) | 8192 | 16384 |
| **合计** | | | | | **8192** | **16384** |

**AIV UB — norm 相位(`rmsnorm_rows_fp32`,hcDim=16384 走 tiled 两遍扫描,容量 192KB,每 AIV 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `in0/in1` | `(tileDim,)` = (8192,) x tile | Dtype(bf16) | 2(事件 EVENT_ID0/1,MTE2 载入与 V 计算交接) | `ROUND_UP(tileDim*sizeof(Dtype),32)` = 16384 B | 32768 |
| `calc` | `(tileDim,)` x²/缩放区 | float | 1 | `ROUND_UP(tileDim*sizeof(float),32)` = 32768 B | 32768 |
| `outFp0/outFp1` | `(tileDim,)` fp32 输出 tile | float | 2(事件 EVENT_ID2/3,V 计算与 MTE3 写出交接) | `ROUND_UP(tileDim*sizeof(float),32)` = 32768 B | 65536 |
| `scalar` | 1 个 float(vector_dup/vsqrt 落点) | float | 1 | 32 B | 32 |
| **合计** | | | | | **131104** |

**AIV UB — act 相位(`RunActRows`,splitK=1;容量 192KB,每 AIV 一份)**

按 `mergeMode` 两条典型路径同列对照(同取 hidden=4096/K=4,差异仅来自 merge 分支
槽位);槽位顺序即 `RunActRows` 的分配顺序,前缀段与 [hc_act](hc_act.md) 同构。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | mergeMode 1(V4 融合) | mergeMode 2(V4.1 extPre) |
|---|---|---|---|---|---|---|
| `mixesUb0/1` | mixHc=24 个 float | float | 2(事件 EVENT_ID0/1) | `ROUND_UP(mixHc*4,256)` = 256 B | 512 | 512 |
| `calcUb` | 24 个 float 门控计算区 | float | 1 | 256 B | 256 | 256 |
| `postOut0/1` | K 个 float(post gather 暂存) | float | 2(事件 EVENT_ID6/7) | `ROUND_UP(K*4,256)` = 256 B | 512 | 512 |
| `combOut0/1` | mixHc 个 float(comb 写出缓冲) | float | 2(事件 EVENT_ID2/3) | 256 B | 512 | 512 |
| `combAlign` | `(K, hcMultAlign)` = (4, 8) 对齐 comb | float | 1 | 256 B | 256 | 256 |
| `baseUb` | 24 个 float 偏置 | float | 1 | 256 B | 256 | 256 |
| `colBuf` | K 个 float 列和 scratch | float | 1 | 256 B | 256 | 256 |
| `scalarBuf` | K 个 float 行统计 scratch | float | 1 | 256 B | 256 | 256 |
| `brcbBuf` | `(G, K, hcMultAlign)` = (8, 4, 8) 广播窗口(非 head) | float | 1 | 1024 B | 1024 | 1024 |
| `onesUb` | 1.0 常数 | float | 1 | 256 B | 256 | 256 |
| `scaleUb` | 3 个 float 缩放 | float | 1 | 256 B | 256 | 256 |
| `offRamp` | K 个 uint32(Gather 字节斜坡) | uint32 | 1 | 256 B | 256 | 256 |
| `mixPartsUb` | split-K partial 槽,每片 mixHc 个 float | float | 1 | `max(splitK-1,1) × 256 B` = 256 B(splitK=1) | 256 | 256 |
| `inDtype0/1` | `(K, hidden)` = (4, 4096) 残差(doMerge) | Dtype(bf16) | 2(事件 EVENT_ID0/1) | `ROUND_UP(K*hidden*2,32)` = 32768 B | 65536 | 65536 |
| `outDtype0/1` | `(hidden,)` y 行(doMerge) | Dtype(bf16) | 2(事件 EVENT_ID6/7) | `ROUND_UP(hidden*2,128)` = 8192 B | 16384 | 16384 |
| `xFp32` | `(hidden,)` 单行残差 fp32(doMerge) | float | 1 | `ROUND_UP(hidden*4,256)` = 16384 B | 16384 | 16384 |
| `yCalc` | `(hidden,)` merge 累加器(doMerge;mergeMode 0 退为 256 B Gather 暂存) | float | 1 | 16384 B | 16384 | 16384 |
| `preOut0/1` | K 个 float(pre 写出缓冲,writePre) | float | 2(事件 EVENT_ID6/7) | 256 B | — | 512 |
| `preGather` | K 个 float(extPre 的 pre 段暂存) | float | 1 | 256 B | — | 256 |
| `preMixRow0/1` | K 个 float 外部 merge 系数行(extPre,curr 双槽) | float | 2(载入随 EVENT_ID0/1 释放、读取走 EVENT_ID5 MTE2_S) | 256 B | — | 512 |
| `combBatch` | `(G, K, hcMultAlign)` = (8, 4, 8) 组批 Sinkhorn 暂存(非 head) | float | 1(事件 EVENT_ID2) | 1024 B | 1024 | 1024 |
| **合计** | | | | | **120576** | **121856** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数;AIV UB 取两相位较大者):

| 存储级 | 硬件容量 | decode split-K 占用 | 占比 | prefill tier 占用 | 占比 |
|---|---|---|---|---|---|
| L1(AIC) | 512 KB | 131072 B | 25% | 196608 B | 37.5% |
| L0A(AIC) | 64 KB | 8192 B | 12.5% | 16384 B | 25% |
| L0B(AIC) | 64 KB | 16384 B | 25% | 16384 B | 25% |
| L0C(CO1,AIC) | 128 KB | 8192 B | 6.3% | 16384 B | 12.5% |
| UB(AIV,相位峰值) | 192 KB | 131104 B | 66.7% | 131104 B | 66.7% |

要点:

- **UB 峰值在 norm 相位**(tiled 路径 131104 B,66.7%,大头是 `outFp0/1` 65536 B
  与 `calc` 32768 B):两相位互不共存、各自从 0 起排,不叠加;act 相位
  mergeMode 1 为 120576 B(61.3%)、mergeMode 2 为 121856 B(62.0%)、mergeMode 0
  仅 6656 B(3.4%,前缀 4864 B + preOut 512 B + yCalc 256 B + combBatch 1024 B);
- act 相位的大头同样是 `inDtype0/1` 的 `[K, hidden]` 残差 bf16 双缓冲
  (65536 B),fp32 只驻留单行 hidden(`xFp32` 逐 h 转换原地复用,与
  [hc_act](hc_act.md) 同款);decode split-K(hidden=4096 时 splitK=16)下
  `mixPartsUb` 扩为 15×256 = 3840 B,act 相位 mode 1 合计 124160 B(63.2%),
  仍低于 norm 相位峰值;
- AIC 侧占用只由分块决定:非 tier 大 m(m0=128/n0=256/k0=32)回到
  [matmul.md](matmul.md) 的标准格局(L1/L0B/L0C 顶满 100%、L0A 50%);本文两档
  tier(m0≤64/n0=64)是 `PickMatmulTiling` 均载再平衡的结果,各级按比例缩小;
- 容量来源是 kernel 内三处 `assert(off <= UB_SIZE)`
  (`csrc/kernels/hc_pre_fused.h` 的 `rmsnorm_rows_fp32` tiled/single-pass 两分支
  与 `HcPreFused::RunActRows` 各一);AIC 侧 CO1 之外的 C2 Bias Table /
  C2PIPE2GM fixpipe buffer 本算子不用(bias/deqScale 均无);
- `nLoop == 1` 的 host 硬约束(`PickMatmulTiling` 的 n0 下限 64 ≥ mixHc,
  hc_mult ≤ 7 时 mixHc ≤ 63)保证 GEMM 单 tile 覆盖整行 mixes,任何合法 shape
  都满足;split-K 的 per-slice partial 落 GM(`mixesWs` 尾部
  `(1+splitK)*m` 行),不占片上。

## 正确性测试

`tests/kernels/test_hc_pre_fused.py`:四种模式 × 多 shape(含 m=1 解码角、n=32/33
split-K 边界、m=1024 多 tile 多组、hidden=256/512 单遍 norm 路径、hidden=5120 即
hc_dim=20480 的 act-UB 上限档、hidden=96 即 hidden%64!=0 的包络边角
(xFp32/yCalc 256B 取整槽)、hc_mult ∈ {1,2,7} 扫描(mix_hc=63 贴 n0 下限;
n=520:本机 24-cube/48-AIV 网格实测 47/48 个 AIV 各得
1 个完整组 + 3 个组尾 token,末位 AIV 仅 3 个尾 token——组路径与逐行路径均被
覆盖)、
head 模式、mergeMode 2 省略 pre 的池化 scratch 路径),对拍组合链;另有一条校验
路径用例(hc_mult=8 / 坏 merge_mode / 非 bf16 / hc_dim 不整除 / mode 0 缺 pre 均须
抛错)。对照链与 `tests/kernels/test_hc_pre.py` 同序(rmsnorm → matmul → hc_act /
hc_split_sinkhorn(→ hc_pre))。m > 32 断言逐位相等;m ≤ 32 断言容差
(split-K 重结合,见"精度对齐"),覆盖全部 split 实际路径。

性能对比脚本:`tests/perf/hc_pre_fused.py`(chain V4 / chain V4.1 / fused V4 /
fused V4.1 四项,decode 到 prefill token 档,可 msprof 采集单 kernel 时长;
注意脚本的 `-T` 是确定性发射前等待,发射点需落在 msprof 采集窗口内,且进程须
活过窗口尾部)。

实测(hidden=4096/hcMult=4,Ascend 910B3,融合合入时点,内核 Task Duration / wall-clock):

| m | fused 内核 | 链路内核和 | fused wall | 链路 wall |
|---|---|---|---|---|
| 8 | 25.9us | ~117us(3 launch) | 90us | 175us |
| 64 | 89.7us | ~117us | 154us | 199us |
| 128 | 98.2us | ~117us | 162us | 202us |
| 512 | 159.1us | ~194us | 222us | 259us |
| 1024 | 242.5us | ~264us | 306us | 339us |
| 2048 | 433.8us | ~459us | 497us | 549us |

每个 m 档 fused 都优于未融合链路;m=8 低于 ops-transformer 同算子 35us 参考值。
