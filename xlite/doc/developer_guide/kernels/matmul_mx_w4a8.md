# matmul_mx_w4a8

## 功能概述

MXFP W4A8 融合矩阵乘(issue #47 T5 Phase B, dav_3510/A5 专属):fp8 e4m3 激活 `[m, k]` × fp4x2_e2m1 打包权重 `[n, k/2]`(两元素一 byte,lo nibble = 偶元素)→ fp16 输出;per-32 E8M0 scale(`[m, k/32]` / `[n, k/32]`)。单次 `KERNEL_TYPE_MIX_AIC_1_2` 发射:激活侧走 Matmul 家族的 MXFP8 通路;权重侧由 AIV prologue 在管线内把 W4 展开为 W8(fp8 e4m3)并直写 L1,共享核上 AIC 直接消费——权重在 host 视角保持原始打包布局,不做 host 侧预展开。

位拼接输出恰为 e4m3(v × 2⁻⁶)(e2m1 bias 1 → e4m3 bias 7,subnormal 逐值核对),恒定 2⁻⁶ 由**调用方**折进 B 侧 e8m0 scale 字节(`scale_b.add_(6)` 一行,E8M0 纯 2 幂无损);原始码须 ≤248,使预加后的码永不触及 e8m0 的 NaN 码 255。

实现位于 `csrc/kernels/matmul_mx_w4a8.h` 的 `MatmulMxW4A8`(TU `csrc/kernels/matmul_mx_w4a8_t.cpp`,入口 `matmul_mx_w4a8_mxfp_t`);matmul 主文档见 [matmul.md](matmul.md)。

## host 门控与几何约束

- dtype 门控 w4a8 分支:fp8 e4m3 激活 × uint8 打包权重 × fp16 输出(`csrc/op.cpp` 的 `XliteOpMatmul`);ND only,transpose/NZ 拒绝(共享推导见到的权重 K 维是打包字节数,`k` 从激活 shape 重推导)。
- `k % 64 == 0`(mx 粒度下限,成对 scale);bias fp32 或缺省。
- tiling 按**展开后** 8bit 占位(`operandBits=8`),L1B 窗预算为 fp8 全尺寸;钳制 `n0 = ROUND_UP(min(n0, 256), 16)`、`k0 = 64`——AIV 的 UB 窗共 3×n0×k4TileSize ≈ 192KB(打包窗 + 展开窗 × 双缓冲),共享解析器未建模该预算。

## 实现

### AIV prologue:W4 展开 + L1B 直写

AIV 从 GM 读 `[n, k/2]` 打包 fp4x2 字节进 UB(MTE2),`W4A8ExpandWindow`(`__simd_vf__` Reg 层向量化,与 catlass `block_mx_a8w4_prologue` 的 `RegComputeNd` 同构)以 8-bit lane 位算把每个 packed byte 拆为 even/odd 两个 fp8 平面:

```text
even plane = ((v << 2) & 0x1C) | ((v << 4) & 0x80)   # lo nibble 拼接
odd  plane = ((v >> 2) & 0x1C) | (v & 0x80)          # hi nibble 拼接
Interleave(dst0, dst1, even, odd)                    # 1→2 lane shuffle
```

`dst0` 为源序前半、`dst1` 为后半,逐 byte 展开为 e4m3(out(2i)=even(lo)、out(2i+1)=odd(hi));每行约 11 条 SIMD 指令。`Reg::LoadAlign/StoreAlign` 按全宽(256B)读写整行,故 ubIn 槽尾部 +128B pad(末行 LoadAlign 读越行尾)。展开产物按 CANN `DataCopyUB2L1ND2NZImplV2` by-row 配方 `DataCopy` 直写 L1B 槽(B1 标签,不经 GM 中转)。

三个非显然实现约束:

1. Reg Shift 的移位量张量必须是 int8 lanes(SupportType 拒 uint8);
2. Reg 序列必须包在 `__simd_vf__` 标注的函数里(普通 aicore 内联会被 ccec 后端以 "Do not know how to split the result of this operator" 拒编译),且 vf 函数内禁 `PipeBarrier`(移到调用方);
3. Reg 指令跑 V 管道,事件链相应为 V 管对——`V_MTE2/MTE2_V` 包裹 GM→UB 灌装→展开交接,`V_MTE3/MTE3_V` 包裹展开→MTE3 散布交接(展开尾不设 `PipeBarrier<PIPE_MTE3>`:数据就绪 CrossCoreSetFlag 与 `MTE3_V` re-arm 同骑 MTE3 队列,队内顺序已覆盖排序)。

### AIC 消费与握手

AIC 侧 B 窗消费路径 = `CopyToL0BColMx`(L1B 上已是展开后的 fp8 NZ 布局,5 参 Mx LoadData)+ `MmadMx` f8×f8 in-cube e8m0 scale;B scale 本体由 AIC 按 Matmul 同款 GM→L1 dn2nz 搬运。A 侧 = MXFP8 通路(fp8 激活 `CopyGmToL1Nd2Nz` + e8m0 `Dn2Nz` scale tile + `CopyToL0AColMx`)。

B 数据窗 UB→L1 按 NZ 分形 by-row 散布(`DataCopyParams(rowBlocks, 1, 0, nPad-1)`,块 j 落 `(j*nPad+row)*32B`,与 GM dn2nz 落位同构;stride 均为 32B 块单位)。

AIC↔AIV 握手:CrossCore **mode-0x4 intra-block 通道**(AIV 各 sub 自动映射自己的硬件 id,AIC 显式 wait/set 两条:base 与 +16=sub1),旗标 6/7(AIV→AIC 数据就绪,双 sub 各 set 一条、AIC 逐窗 wait 两条)/8/9(AIC→AIV 缓冲释放,AIC Init 预置每 slot 双 sub credit、AIV 每窗无条件 wait 且收尾对账)。

## 验证

`tests/kernels/test_matmul_mx_w4a8.py`:36 用例(27 形状扫描 + m128/m192 多 m-tile B 重生产 + m8-n40 pad 行 + bias 有/无 ×2 + 官方 oracle ×2 + scale 形状/ragged-k 拒绝 ×2),NaN 显式守卫 + IEEE 溢出带断言;数值依据 = `_cpu_ref` 与朴素 fp64 三重循环逐位一致,oracle 对拍口径 = `torch_npu.npu_quant_matmul`(vllm-ascend `AscendW4A8MXFPDynamicLinearMethod.apply()` 同参数配方)。A5 950PR 实机 34 passed + 2 skipped + 0 failed(skip 为官方 oracle 用例在该环境 torch_npu 缺 MX kwargs 的设计内跳过)。
