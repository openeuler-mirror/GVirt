# matmul

## 功能概述

通用矩阵乘法 `z = x * y^T`（即 `out = ((A * B) + bias) * deqScale`，bias 与 deqScale 可选；host 侧形参 !906 起更名 `scaleB`，kernel 内部名不变），基于 Ascend Cube（Mmad）单元实现，是 xlite 推理库所有 Linear 层的核心算子。支持权重 ND / NZ（Fractal NZ）两种布局、权重转置（`[K, N]` 输入）、bias 融合（Mmad 带 bias 表）以及 int8 / int4 权重量化路径的 fixpipe 反量化（deqScale/scaleB）融合；A5（dav-c310）上另有 fp8 e4m3 的 W8A8 路径，分 plain（fp32 L0C 累加、fp16 输出，仅 `!transpose`、无 scale）与 mx（MXFP8：per-32 组 e8m0 scale 经 MmadMx 在 cube 内应用，scaleA+scaleB 成对出现，见「量化路径」）两形态，以及 MXFP4（W4A4）路径：打包 fp4x2_e2m1 字节经 fp4×fp4 原生 MmadMx 的 mx 形态（见「量化路径」）。

## 输入输出参数

kernel 入口（`csrc/kernels/matmul.h` 的 `matmul_##dtype`，由宏 `MATMUL_FUNC_DEFINE` 定义）：

```cpp
matmul_##dtype(x, y, z, m, n, k, nz, transpose, m0, n0, k0, swizzl, bias, deqScale)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| x | 输入 | [M, K]（ND，行主序）；fp4 mx 路径 [M, K/2] 打包 | float16 / bfloat16 / float / int8 / int4 / fp8 / uint8（MXFP4 打包 fp4x2_e2m1，低半字节=偶元素） | 激活矩阵 A |
| y | 输入 | [N, K]（ND）或 NZ 格式；transpose 时 [K, N]；fp4 mx 路径 [N, K/2] 打包 uint8 ND | 同 x | 权重矩阵 B。`nz=1` 时为 Fractal NZ 布局（`matrix_nd2nz` / `ACL_FORMAT_FRACTAL_NZ` 转换得到） |
| z | 输出 | [M, N]（ND） | float16 / bfloat16 / float；量化与 fp8 路径固定 float16 | 输出矩阵 C |
| m, n, k | 标量 | - | uint64_t | GEMM 维度。host 侧由 weight shape 推导：`n = transpose ? weight.shape[1] : weight.shape[0]`，`k = transpose ? weight.shape[0] : weight.shape[1]`（`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `n = transpose ? weight.shape[1]`） |
| nz | 标量 | - | uint64_t | y 是否为 NZ 格式 |
| transpose | 标量 | - | uint64_t | y 是否为 `[K, N]` 转置存储（fp8 与 fp4 mx 路径必须为 0，host 拒绝转置） |
| m0, n0, k0 | 标量 | - | uint64_t | 分块尺寸；`k0` 为单次 Mmad 的 K 量程（最小量化单位，A 的 L1 预取窗 `k8TileSize = 8*k0` 与 B 的 `k4TileSize = 4*k0` 由它派生，L0A/L0B 单片 K 深度即 `k0`）；传 `(uint64_t)-1` 时由 kernel/device 侧取默认值 |
| swizzl | 标量 | - | uint64_t | tile 遍历 swizzle 参数：高 8 位以上为 `swizzlCount`，低 8 位为 `swizzleDirection`（0=Zn，1=Nz），用于提升 L2 命中率 |
| bias | 输入（可选） | [N] | int32（int8/int4 量化路径）或 float（浮点与 fp8 路径，bf16 时 host 先 cast 成 fp32；fp8 路径须 FP32 或缺省） | 加法偏置，走 Mmad bias 表（C2） |
| deqScale（host 侧名 `scaleB`） | 输入（可选） | int8/int4 路径 [N]（以 uint64_t 视角）；fp8/fp4 mx 路径 [n, k/32] | int8/int4：uint64_t（低位 32bit 存 fp32/TF32）；fp8/fp4 mx：1 字节 e8m0 码（E8M0 或 UINT8） | fixpipe 反量化 scale。TF32 格式：1 符号位 + 8 指数位 + 10 尾数位，低 13 位不参与计算。Python 侧以 `[2N]` fp32 交错数组提供（偶数位为 scale、奇数位为 0，见 `tests/kernels/test_matmul_int8.py` 的 fixpipe scale 构造段，关键字 `scale[0::2] = deqScale`）。fp8 路径：plain 形态 scaleA/scaleB 双空；fp8/fp4 mx 形态 scaleB 为权重侧 per-32 组 e8m0 scale `[n, k/32]` |
| scaleA | 输入（可选） | [m, k/32]（仅 mx 路径） | 1 字节 e8m0 码（E8M0 或 UINT8） | 激活侧 per-32 组 e8m0 scale，仅 mx 形态使用；与 scaleB 必须成对出现（缺一即 host fail-fast），两者齐备触发 in-cube MmadMx 路径，且 `k` 须为 64 的倍数（配对打包 e8m0 行） |

Python 调用方式：

- `matmul(rt, x, y, z, weight_nz, transpose)`（`tests/kernels/test_matmul.py` 的 `matmul(runtime, x, y, z, ...)` 调用示例，关键字 `matmul(runtime, x, y, z`）
- `matmul_with_bias(rt, x, y, z, bias, weight_nz)`（`tests/kernels/test_matmul_with_bias.py` 的 `matmul_with_bias(...)` 调用示例，关键字 `matmul_with_bias(runtime, x, y, z`）
- `matmul_dequant(rt, x, y, bias, scale, z, weight_nz, transpose)`（`tests/kernels/test_matmul_int8.py` 的 `matmul_dequant(...)` 调用示例，关键字 `matmul_dequant(runtime, x, y_in`；`tests/kernels/test_matmul_int4.py` 的 `matmul_dequant(...)` 调用示例，关键字 `matmul_dequant(runtime, x_int4_pack`）
- `matmul_mx(rt, x, y, z, scale_a, scale_b, bias=None, *, weight_nz=False, transpose=False)`（`csrc/_C.cpp` 的 `MatmulMx`，MX 入口：fp8 e4m3 与打包 fp4x2_e2m1（uint8 容器）按操作数 dtype 选路，直通 `XliteOpMatmul` 的 mx 分派；测试 `tests/kernels/test_matmul_fp8_mx.py`（fp8）与 `tests/kernels/test_matmul_mx_w4a4.py`（fp4））

各接口的 `weight_nz` 参数已废弃并将被移除：传入值被忽略，NZ 权重布局由 `InitXTensor` 边界自动检测的 FRACTAL_NZ 存储格式决定（`csrc/xlite.h` 的 `IsNpuNzFormat`），matmul 类 op 据此选择 kernel 路径。

int4 路径中 x/y 为 int32 容器（`npu_convert_weight_to_int4pack` 打包结果），`_C.cpp` 中 `View(INT4)` 重解释为 int4（`csrc/_C.cpp` 的 `Matmul` 与 `MatmulDeQuant` 两处 `if (_x.dtype == INT32 && _y.dtype == INT32)` 块，关键字 `View(INT4)`）。

## 支持的数据类型

| Dtype（x/y） | bias（MatDtype） | 输出（OutDtype） | 实例化文件 | kernel 符号 |
|------|------|------|------|------|
| float16_t | float | float16_t | `csrc/kernels/matmul_float16_t.cpp` | `matmul_float16_t` |
| bfloat16_t | float（host 侧 bf16 bias 先 cast 为 fp32，`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_cast_bfloat16_t_float` + bias） | bfloat16_t | `csrc/kernels/matmul_bfloat16_t.cpp` | `matmul_bfloat16_t` |
| float | float | float | `csrc/kernels/matmul_float.cpp` | `matmul_float`（仅 `!transpose`，`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_matmul_float`） |
| int8_t | int32_t | half | `csrc/kernels/matmul_int8_t.cpp` | `matmul_int8_t`（W8A8：`in/weight INT8 + out FP16`，`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_matmul_int8_t`） |
| int4b_t | int32_t | half | `csrc/kernels/matmul_int4b_t.cpp` | `matmul_int4b_t`（W4A4/W4A8：`in/weight INT4 + out FP16`，`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_matmul_int4b_t`） |
| fp8_e4m3fn_t | float | half | `csrc/kernels/matmul_fp8_e4m3_t.cpp` | `matmul_fp8_e4m3fn_t`（A5 FP8 W8A8：`in/weight FP8_E4M3 + out FP16`，`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_matmul_fp8_e4m3fn_t`） |
| fp8_e4m3fn_t（mx） | float | half | `csrc/kernels/matmul_mx_fp8_e4m3_t.cpp` | `matmul_mx_fp8_e4m3fn_t`（A5 MXFP8：fp8 + scaleA/scaleB e8m0 组 scale，`Matmul` 模板 `MxScale=true`，`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_matmul_mx_fp8_e4m3fn_t`） |
| fp4x2_e2m1_t（mx） | float | half | `csrc/kernels/matmul_mx_fp4x2_e2m1_t.cpp` | `matmul_mx_fp4x2_e2m1_t`（A5 MXFP4：uint8 容器打包 fp4x2_e2m1 + scaleA/scaleB e8m0 组 scale，`Matmul` 模板 `MxScale=true`，`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_matmul_mx_fp4x2_e2m1_t`） |
| fp8×fp4（w4a8） | float | half | `csrc/kernels/matmul_mx_w4a8_t.cpp` | `matmul_mx_w4a8_mxfp_t`（A5 MXFP W4A8：`in FP8_E4M3 + weight UINT8 打包 fp4x2_e2m1 + out FP16`，`csrc/kernels/matmul_mx_w4a8.h` 的 `MatmulMxW4A8` MIX 内核；实现细节（AIV Reg 展开 + mode-0x4 握手）见 [matmul_mx_w4a8.md](matmul_mx_w4a8.md)；`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_matmul_mx_w4a8_mxfp_t`） |

另外 host 侧还支持混合精度组合（`csrc/op.cpp` 的 `XliteOpMatmul`，BF16+FP32 混合精度分支，关键字 `in.dtype == BF16` 与 `FP32`）：`in BF16 + weight/out FP32`、`in BF16 + weight FP32 + out BF16`（均 `!transpose`），通过前置/后置 cast kernel 走 `matmul_float`。

int4 路径在 A5（Ascend950PR，dav-c310，`__NPU_ARCH__` 3510）上整体编译裁剪：CANN 的 LoadData 2dv2 拒绝 int4b_t（`dav_3510/kernel_operator_mm_impl.h` 把 L1→L0A/L0B 加载类型 static_assert 限定为 uint8/int8/uint16/int16/half/bf16/float/int32/uint32），故 `csrc/kernels/matmul_int4b_t.cpp` 的 TU 以 `__DAV_C310__` 门控编译为空、`aclrtlaunch_matmul_int4b_t` 符号不存在；`CMakeLists.txt` 对 `SOC_VERSION ^Ascend950` 定义 `XLITE_DISABLE_INT4_MATMUL`，`csrc/op.cpp` 的 `XliteOpMatmul` 据此把 INT4 分派分支编译裁剪，A5 上 INT4 请求在运行时落入 "not supported" 报错（待 A5 原生 4bit 加载路径落地后移除该门控）。910B（dav C220）不受影响。

fp8 e4m3 路径与 int4 相反，是 A5（dav-c310）专属：fp8 Mmad 仅 dav-c310 提供（`csrc/kernels/kernel_macro.h` 的 `IsFp8Type` 特化按 `__NPU_ARCH__ == 3510` 门控，`fp8_e4m3fn_t` 类型名仅在 dav-c310 编译可见；`IsFp8Type` 同时特化了 `fp8_e5m2_t`，但当前仅 e4m3 有实例化与 host 分派），`csrc/kernels/matmul_fp8_e4m3_t.cpp` 的 TU 以 `__DAV_C310__` 门控、A 系列编译为空；`CMakeLists.txt` 对非 `^Ascend950` 的 `SOC_VERSION` 定义 `XLITE_DISABLE_FP8_MATMUL`，`csrc/op.cpp` 的 `XliteOpMatmul` 据此把 FP8 分派分支编译裁剪，A 系列（2201）上 FP8 请求在运行时落入 "not supported" 报错。A5 上生效的 host 分派约束（`csrc/op.cpp` 的 `XliteOpMatmul`，任一不满足即同样落入 "not supported" fail-fast）：输入与权重均为 FP8_E4M3（torch `float8_e4m3fn`，`csrc/xlite.h` 的 `XDtypeOf` 识别）、输出 FP16、`!transpose`（dav_3510 无 fp8 的转置 L1→L0B 加载）、bias 缺省或 FP32（kernel 按 `MatDtype=float` 读 bias，fp16/bf16 bias 等于在 n*2B 缓冲上按 n*4B 步长越界读）。scale 语义（!906 起）：scaleA/scaleB 双空为 plain 形态（`matmul_fp8_e4m3fn_t`）；双备为 mx 形态（`matmul_mx_fp8_e4m3fn_t`），仅单边出现即抛 `mx matmul requires both scaleA and scaleB (or neither)!`，scale 须为 1 字节 e8m0 码（E8M0 或 UINT8 dtype）、shape `[m, k/32]` / `[n, k/32]`，且 `k` 为 64 的倍数（配对打包 e8m0 行，host 关键字 `k must be a multiple of 64`）。NZ 权重布局可用（ND / NZ 均可，检测方式同浮点路径）。测试见 `tests/kernels/test_matmul_fp8.py`（plain，fp64 CPU 参考对拍）与 `tests/kernels/test_matmul_fp8_mx.py`（mx，参考 `tests/kernels/fp8_mx_reference.py`），非 A5 SoC 自动 skip。

fp4 e2m1 mx 路径同为 A5 专属：`csrc/kernels/kernel_macro.h` 的 `IsFp4x2Type` 特化按 `__NPU_ARCH__ == 3510` 门控，`csrc/kernels/matmul_mx_fp4x2_e2m1_t.cpp` 的 TU 以 `__DAV_C310__` 门控、A 系列编译为空；`CMakeLists.txt` 对非 `^Ascend950` 的 `SOC_VERSION` 另定义 `XLITE_DISABLE_FP4_MATMUL`，`csrc/op.cpp` 的 `XliteOpMatmul` 据此把 fp4 分派分支编译裁剪。A5 上生效的 host 分派约束：输入与权重均为 UINT8 打包字节（torch 无 fp4 dtype，两元素/字节、低半字节=偶元素，shape `[m, k/2]` / `[n, k/2]`，`k` 由打包字节数 ×2 推导）、输出 FP16、`!transpose`（fp4 转置 L0B 加载几何未验证）、权重 ND（NZ 打包权重的 nz 分支按元素单位取址对打包布局不成立，host 一并拒绝，请求落入 "not supported" fail-fast）、bias 缺省或 FP32、scaleA/scaleB 双备且为 1 字节 e8m0 码、`k` 为 64 的倍数（配对打包 e8m0 行）。测试见 `tests/kernels/test_matmul_mx_w4a4.py`（fp64 CPU 参考 + 按项幅值缩放的容差 + L0B 窗/分形/逐组 scale 的确定性全矩阵解码器，Phase A 调试文件收敛而来），非 A5 SoC 自动 skip。

kernel 任务类型为 `KERNEL_TYPE_AIC_ONLY`（`csrc/kernels/matmul.h` 的宏 `MATMUL_FUNC_DEFINE`，关键字 `KERNEL_TYPE_AIC_ONLY`），运行在 AI Cube 核上。

## 实现原理

### 整体数据流

单核处理一个或多个 `(m0 x n0)` 输出 tile，单个 tile 内沿 K 维循环。数据流为经典的五级 Cube 流水（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`）：

```text
A(x): GM --MTE2: Nd2Nz--> L1(A1, pingpong) --MTE1: LoadData2d--> L0A(A2, pingpong) \
B(y): GM --MTE2: Nd2Nz/CopyGmToL1--> L1(B1, pingpong) --MTE1: LoadData2d--> L0B(B2, pingpong) \
    --> M(Mmad): L0A x L0B --> L0C(CO1, int32/float累加) \
bias: GM --MTE2--> L1(C1) --MTE1--> C2(Bias Table) \
    --> FIX(fixpipe): L0C --NZ2ND + 可选反量化--> GM(z)
deqScale: GM --MTE2--> L1(C1) --FIX--> C2PIPE2GM(fixpipe buffer)
```

- A 矩阵 ND→NZ 转换由 DMA 硬件完成：`CopyGmToL1Nd2Nz` 使用 `DataCopy` 的 `Nd2NzParams`（`csrc/kernels/kernel_macro.h` 的 `CopyGmToL1Nd2Nz`），即 GM→L1 搬运时直接落成 NZ 分形布局；当 `srcDValue > 65535`（K 超过 16bit stride 上限）时退化为按行循环搬运。
- `CopyGmToL1`（`csrc/kernels/kernel_macro.h` 的 `CopyGmToL1`）的 `DataCopyParams` 字段以 32 字节块为单位计数（burst 长度 `nValue` 块、GM 行距 `nStride` 块、L1 目的行距 `nValue` 块）；`srcGap` 为 uint16，NZ 权重行距超过 65535 块（如大词表 lm_head 的 n = 151936）时会回绕错读，此时退化为每行单独 `DataCopy`（源地址按元素全宽计算，1 块 = 32*8/dtypeBits 个元素），L1 布局不变。
- B 矩阵按 `(transpose, nz)` 四种组合搬运（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，B GM→L1 四组合分支，关键字 `/* B GM -> L1 */`）：
    - `transpose=0, nz=0`：`CopyGmToL1Nd2Nz`，与 A 相同的 ND→NZ 硬件转换；
    - `transpose=0, nz=1`：`CopyGmToL1` 直接按 NZ 分形块拷贝（源已是 NZ）；
    - `transpose=1, nz=0`：`CopyGmToL1Nd2Nz` 把 `[K, N]` 的 ND 矩阵按 K 为 N 维、N 为 D 维转成 NZ；
    - `transpose=1, nz=1`：`CopyGmToL1` 按转置后的 NZ 块拷贝。
- L1→L0 搬运使用 Cube 的 `LoadData`（load2d）：`CopyToL0ACol`（`csrc/kernels/kernel_macro.h` 的 `CopyToL0ACol`）与 `CopyToL0BCol`（`csrc/kernels/kernel_macro.h` 的 `CopyToL0BCol`）；转置路径的 `CopyToL0BTCol`（`csrc/kernels/kernel_macro.h` 的 `CopyToL0BTCol`，关键字 `LoadDataWithTranspose`）对 int8/int4 使用 `LoadDataWithTranspose`（B 转置时 L1→L0 的分形单元为 32x32x1B，`csrc/kernels/matmul.h` 的 `Matmul::Init`，关键字 `nBlockSize = 32 * BYTE_BITS / dtypeBits`）。
- 矩阵计算：`CalMmad`（`csrc/kernels/kernel_macro.h` 的 `CalMmad`）在 L0C 上沿 K 累加，首轮 `cmatrixInitVal=true` 清零；带 bias 时首轮改用 `CalMmadWithBias`（`csrc/kernels/kernel_macro.h` 的 `CalMmadWithBias`），bias 从 C2 Bias Table 参与累加。
- 输出：`CopyToGmWithDequant`（`csrc/kernels/kernel_macro.h` 的 `CopyToGmWithDequant`）通过 fixpipe 把 L0C 的 NZ 数据以 `SetFixpipeNz2ndFlag` 转 ND 写回 GM；浮点路径 mode 为 `F322F16/F322BF16/NoQuant`，int32→half 量化反量化路径 mode 为 `VDEQF16` 并通过 `SetFixPipeConfig(deqScale)` 提供 per-N 反量化向量。

### 分块与多核并行

- tile 划分：`mLoop = ceil(m/m0)`，`nLoop = ceil(n/n0)`（`csrc/kernels/matmul.h` 的 `Matmul::TaskTilesInit`，关键字 `mLoop = DIV_ROUND_UP(m, m0)`），`TaskTilesInit` 返回 `mLoop * nLoop` 个 tile；多核按 `for (idx = block_idx; idx < tiles; idx += block_num)` 交错认领（`csrc/kernels/matmul.h` 的 `Matmul::Run`，关键字 `for (int64_t idx = block_idx`；`block_idx`/`block_num` 为 CANN 块几何内建变量的裸形式，int64_t 语义与旧 `GetBlockIdx()`/`GetBlockNum()` 一致）。
- 自持调度访问器（多批次驱动如 einsum 逐头批处理使用）：`RunTileByMN(midx, nidx)` 绕过 swizzle 重排直接执行指定 tile；`RebindGm(x, y, z)` 在保持 `TaskTilesInit` 几何的前提下换 A/B/C 基址,并因 residency 跟踪器键不含 GM 基址而同步重置全部跟踪器（`mROffset/nROffset/kRAOffset/kRBOffset/biasROffset`）；`MLoop()`/`NLoop()` 读出批几何；`BWholeKResident(k)` 判断 k 是否能整体驻留 B 的两个 L1 乒乓槽（`k ≤ 8*k0`,跨 tile B 复用的成立条件,chunked 遍历的准入门槛）（`csrc/kernels/matmul.h` 的 `Matmul::RunTileByMN` / `Matmul::RebindGm` / `Matmul::BWholeKResident`）。
- 默认分块（`m0 == -1` 时）：`m0=128`，基线 `n0`/`k0` 按架构——容量由 `csrc/runtime.cpp` 的 `XRuntime::Init` 在运行期按 `aclrtGetSocName` 的 SoC 名配置进 `hwCap`（结构定义在 `csrc/runtime.h`：Init 内联赋 C220/2201 保守默认列，`Ascend950*` 前缀覆盖为 C310/3510 加宽列，替代原 CMake `XLITE_SOC_3510` 编译门，单 host 二进制服务两代；L1/L0A/L0B 两代同值、仅作文档性容量契约，推导只用 L0C 与两个 staging 窗）：基线 `n0 = l0cBytes/(128*4)`（m0=128 的 L0C 满载分形列数：2201 128KB→256，历史默认；3510 256KB→512，A5 sweep 实测最优），`k0` 跟随最终 `n0` 档位——`n0 ≤ 256` 取 `1024/dtypeBits`、`n0 > 256` 取 `512/dtypeBits`（原 384 候选的同款减半，已外提为统一规则：`k0*dtypeSize` 随 `k0` 减半使 L0B=`2*n0*k0*dtypeSize` 在每一档 ≤64KB，512 档恰满 256KB L0C）。host 侧默认逻辑在 `csrc/auto_tuner.cpp` 的 `PickMatmulTiling`（容量入参平铺自 `rt.hw`：aicNum/l0cBytes/biasBufBytes/deqBufBytes）：`m0 = min(ROUND_UP(m,32), 128)` + 基线 n0，`totalLoops < 3*aicNum` 且尾核负载不均时进入小 shape 均摊 tier（n0 压到 64/128/256/384、部分档缩 m0 到 64；tier 逻辑两代相同，各自从自己的基线 n0 与 aicNum 起跑——3510 因基线即 512，tier 触发面与旧实现不同，launch-bound/尾核均衡形状不再回落 256 网格而保持 512；3510 大形状产出与旧 `≥3*aicNum` 抬升门一致），hasBias/hasDeqScale 时钳 `n0 ≤ min(biasBufBytes/4, deqBufBytes/8)`（两 staging 窗的较小列数：2201 256——FB deqTensor 2KB/BiasTable 1KB；3510 512——BiasTable 4KB 但 FB deqTensor 窗 A5 实测 512 列即 4096B 绿、768 列即 6144B 撞 kernel 507015，CANN `maxDeqNums=1024` 只覆盖其分片用法、`sys_constants.h` 3510 块无 `ASC_FB_SIZE`，故 deq 窗为经验上界；384 tier 在 bias/deq 下于 A5 实测绿、在 3510 的 512 钳下存活）；实测 A5（m=4096/n=6144/k=2048，tier 调优时点）：fp16 plain 248.0→236.1us、fp16+bias 265.4→235.3us、int8 W8A8 186.7→143.5us，dense W8A8 8192/7168/7168 1038.6→954.8us；2201 行为逐字节不变。kernel 侧兜底是单一硬上限 `MATMUL_N0_MAX`（`csrc/kernels/kernel_macro.h`：2201 256 / 3510 512，容量出处见该宏注释），`Matmul::Init`/`GroupMatmul::Init` 在 hasBias/hasDeqScale 且 `n0` 超限时直接取上限——生产 tiling 不会超限（host 解析即用同容量），该钳是对显式调用方的防御。显式 m0/n0/k0 调用方（内部 C++ 接口的 tiling 形参）绕过 host 解析块（解析器 all-or-nothing），kernel 侧 `MATMUL_N0_MAX` 只对独立 Matmul/GroupMatmul 入口兜底——fused W8A8 系列（fused_quant_matmul_dequant / fusion_operator_matmul_dequant_pipeline）的 AIV 臂按原始 tiling 走网格，host 须自行传入钳制内的值（fused_group 钉 256 即此因）。
- K 维两级量化：`k0` 即单次 Mmad 的 K 量程（最小单位）；L1 中 A 的预取窗 `k8TileSize = 8*k0`（整 8 次 Mmad 的重载周期，`kIdx8`），B 的预取窗 `k4TileSize = 4*k0`（`kIdx4`），L0A/L0B 乒乓单片 K 深度 = `k0`（`kIdx2`）（`csrc/kernels/matmul.h` 的 `Matmul::Init`，关键字 `k8TileSize = k0 << 3`），即 A 的 GM→L1 每 8 次 K 循环做一次，B 每 4 次一次，L0A/L0B 乒乓每 2 次一次。
- 分形块尺寸：`mBlockSize=16`；`nBlockSize=16`，transpose 时 `nBlockSize = 32*8/dtypeBits`（float 8、fp16/bf16 16、int8 32、int4 64，int8/int4 转置对应 32x32x1B 分形单元）；`kBlockSize = 32*8/dtypeBits`，取值同为 float 8、fp16/bf16 16、int8/fp8 32、int4/fp4 64，`csrc/kernels/matmul.h` 的 `Matmul::Init`，关键字 `mBlockSize = 16`）。边界 tile 用 `mActual/nActual` 与对应 `ROUND_UP(..., xBlockSize)` 的 pad 值处理（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，关键字 `mActual = m - mOffset`）。
- swizzle 重排：`GetMNBlockIdx`（`csrc/kernels/matmul.h` 的 `Matmul::GetMNBlockIdx`）支持两种方向——`swizzleDirection=0`（Zn：沿 M 方向按 `swizzlCount` 分组、组间 N 序蛇形遍历）与 `=1`（Nz：沿 N 方向分组、组间 M 序蛇形遍历）——调整 tile 遍历顺序以提升 cache 命中；重排实现委托 `csrc/kernels/group_tile_walker.h` 的共享函数 `GetSwizzledMNBlockIdx`（fused_group_matmul_dequant 的 AIV 侧镜像遍历复用同一函数）。host 侧 `XlitePickSwizzle` 按 (n, k) 查表（实测 910B3 上 `{6144,2048}` 与 `{2048,6144}` 均取 `0xe01`，即 count=14、direction=1，`csrc/swizzle.cpp` 的 `XlitePickSwizzle`，关键字 `BestSwizzles` 表）。

### L1/L0 缓冲布局

`Init`（`csrc/kernels/matmul.h` 的 `Matmul::Init`）按 tile 尺寸静态规划各 buffer 偏移：

| Buffer | 位置 | 份数 | 大小 |
|--------|------|------|------|
| l1aBuf | A1（L1） | 2（乒乓） | `m0 * k8TileSize * dtypeBits/8` |
| l1bBuf | B1（L1） | 2（乒乓） | `n0 * k4TileSize * dtypeBits/8` |
| l1BiasBuf | C1（L1） | 1 | `n0 * sizeof(MatDtype)` |
| l1DeqScaleBuf | C1（L1） | 1 | `n0 * sizeof(uint64_t)` |
| l0aBuf / l0bBuf | A2 / B2（L0） | 2（乒乓） | `m0/n0 * k0 * dtypeBits/8` |
| l0BiasBuf | C2（Bias Table，数据块 `C2_DATABLOCK`：2201/C220 64B、3510/A5 32B） | 1 | - |
| fixpipeBuf | C2PIPE2GM（fixpipe buffer，2KB，数据块 128B） | 1 | - |
| l0cBuf | CO1（L0C） | 1 | 累加结果 |

bias 从 L1 到 C2 的搬运的数据块单位 `C2_DATABLOCK` 按架构双定义（`csrc/kernels/kernel_macro.h`）：2201/C220 为 64B，3510/A5（dav-c310）为 32B——3510 的 L1→C2 blockLen 单元缩半，且 dav_3510 兼容层对 BiasTable 路径（`DataCopyL12BTImpl`）不像 fixpipe 路径（`DataCopyL12FBImpl`）那样把块数重缩放回来，块计数原样透传，因此块数必须按 `DIV_ROUND_UP(nActualBlockPad * sizeof(MatDtype), C2_DATABLOCK)` 以 32B 计才能把整个 bias 向量完整 staging 进 BiasTable（按旧 64B 计数只搬一半，Mmad 会用未触碰的 BiasTable 字节初始化 L0C 后半 nPad/2 列）；`MATMUL_N0_MAX` 同时保证 staging 窗口不越出 BiasTable（2201 ≤ 256 列 = 1KB；3510 ≤ 512 列 = 2KB）。deqScale 从 L1 到 fixpipe buffer 以 128B 数据块为单位（`FIXPIPE_DATABLOCK`，两架构一致），见 `csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`（bias L1→C2 段关键字 `C2_DATABLOCK`；deqScale L1→fbuf 段关键字 `FIXPIPE_DATABLOCK`）。

### 流水线同步（事件旗标）

`SetFlags`/`WaitFlags`（`csrc/kernels/matmul.h` 的 `Matmul::SetFlags` 与 `Matmul::WaitFlags`）在 tile 生命周期的起止成对补齐全部事件；tile 内部使用：

- `MTE1_MTE2` EVENT_ID0/1（+乒乓位）：L1A 缓冲释放/占用，A 的 GM→L1 用；
- `MTE1_MTE2` EVENT_ID2/3（+乒乓位）：L1B 缓冲，B 的 GM→L1 用；
- `M_MTE1` EVENT_ID0/1（+`kIdx2`）：L0A/L0B 就绪，Mmad 消费后释放；
- `M_MTE1`/`MTE1_M` EVENT_ID4：bias 的 C2 Bias Table（`l0BiasBuf`）生命周期，按 tile 配对：tile 入口无条件 `WaitFlag(M_MTE1)`（等上一 tile 的 Mmad 放行），本 tile 实际装载 bias 时 L1→C2 完成后 `SetFlag(MTE1_M)`，首个 Mmad 仅在装载发生时（局部量 `loadBias`）等待该旗标，释放统一在 tile 末尾 fixpipe 搬出之后——residency 命中跳过装载时（见「L1 residency」）旗标依然逐 tile 平衡；
- `FIX_MTE2`/`MTE2_FIX` EVENT_ID5：deqScale 的 L1↔fixpipe 链路（属于 fixpipe barrier，`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，关键字 `belong to fixpipe barrier` 注释）；
- `M_FIX`/`FIX_M` EVENT_ID0：L0C 就绪与 fixpipe 搬出完成。

此外两处 cube-pipe PipeBarrier 经 `AicPipeBarrier`（`csrc/kernels/kernel_macro.h` 的 `AicPipeBarrier`）门控到 AIC 通道：deqScale L1→fixpipe buffer 拷贝之后的 `PIPE_FIX` barrier（保证 fbuf 落数先于任何读取 fbuf 的 fixpipe 指令与放行 MTE2 回填 `l1DeqScaleBuf` 的旗标链），以及小 tile（`mActualBlockNum * nActualBlockNum < 10`，即 m/16 × n/16 不足 10 个 cube 分形块）Mmad 之间的 `PIPE_M` barrier（大 tile 由 Cube 调度器自行流水 Mmad 并化解 L0C 写读冒险，小 tile 需要 barrier 显式串行化）。A5（dav-c310）的 M/MTE1/FIX pipe 仅存在于 cube 核，`AicPipeBarrier` 在 vec 通道直接跳过该调用。

乒乓选择器 `pingpongL1A`/`pingpongL1B` 是类成员、跨 tile 持久（`SetFlags` 时归零，`csrc/kernels/matmul.h` 的 `Matmul::SetFlags`）：L1 residency（见下节）让 L1 内容跨 tile 存活，「tile 退出时两级缓冲都已释放」的旧前提不再成立，tile 退出只归还事件旗标、不失效驻留数据。L1A 的乒乓在 `kIdx8==7` 或末轮翻转（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，关键字 `kIdx8 == 7`），L1B 在 `kIdx4==3` 或末轮翻转（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，关键字 `kIdx4 == 3`）。

### L1 residency（跨 tile 驻留）

`Init` 增设 `residency` 开关（默认 true，`csrc/kernels/matmul.h` 的 `Matmul::Init`）：开启时 GM→L1 的 A/B/bias/deqScale 装载都带驻留跟踪，tile 重复访问相同数据时跳过搬运、直接复用 L1 旧内容。这是一核多 tile 的 GEMM（如带 bias 的多 tile 遍历）与 einsum 逐头批处理 chunked 遍历（见 einsum_mht_hdt_mhd / einsum_mht_htd_mhd 文档）省 MTE2 带宽的来源。

跟踪器（均为类成员，`csrc/kernels/matmul.h` 的 `Matmul` 私有段）：

- **A**：`mROffset[i]`/`kRAOffset[i]` 记录 `l1aBuf[i]` 当前驻留的 `(mOffset, kOffset)`，`kIdx8==0` 的窗口装载前比对，命中（两个偏移都相等）则跳过 `CopyGmToL1Nd2Nz`；
- **B**：`nROffset[i]`/`kRBOffset[i]` 同理跟踪 `l1bBuf[i]` 的 `(nOffset, kOffset)`（`kIdx4==0` 的窗口）；
- **bias/deqScale**：`biasROffset` 跟踪唯一一份 C2 bias 表 / fixpipe buffer 的 `nOffset`，命中时跳过整段 GM→L1→C2/fbuf 装载（事件链也随之不触发，见上文 EVENT_ID4 生命周期）；
- **`k4TileActualBlockNum[i]`**：`l1bBuf[i]` 当前驻留 B 窗口的 K 分形块数（`DIV_ROUND_UP(kRemSize, kBlockSize)`），由建立该槽位驻留的装载写入；transpose 路径的 `CopyToL0BTCol`（作 srcStride）与 `transpose=0, nz=1` 的 `CopyGmToL1`（作块数）消费。必须按槽位记录：一个 tile 的两个 B 窗口宽度可能不等（`4*k0 < k < 8*k0` 且 k 非 `4*k0` 倍数时的部分尾窗），单一共享计数会把第二窗口的块数带进第一窗口的 residency 命中，转置路径即按错误的 n 分形步距读 L1（回归锚点：`tests/kernels/test_einsum_mht_mhd.py` 的 (m,h,t,d)=(257,64,384,128) 用例）。

失效与重置：

- `TaskTilesInit` 与 `RebindGm` 重置全部驻留键跟踪器（`mROffset/nROffset/kRAOffset/kRBOffset/biasROffset`，不含 `k4TileActualBlockNum`）——跟踪键是 tile 偏移而非 GM 基址，换批次（einsum 换头）后旧驻留键会对上一头的数据"假命中"；`k4TileActualBlockNum` 不重置亦无害：驻留键置 -1 后任何比对必 miss，miss 进入装载块时会先于一切拷贝无条件重写块数；
- bias/deqScale 经 L1 中转的装载会覆写 `l1bBuf[0]` 头部（`l1BiasBuf`/`l1DeqScaleBuf` 与其共享槽位，见「片上缓冲分配与占用汇总」），装载后必须把 `nROffset[0]` 置失效，否则 B 后续命中 buf0 会把 bias 的 fp32 字节当 B 分形读出（回归锚点：`tests/kernels/test_matmul_with_bias.py` 的 `BIAS_RESIDENCY_SHAPES` 与 `tests/kernels/test_fused_quant_matmul_dequant.py` 的 residency 用例）；
- `!residency`（关闭）时驻留判据恒假，每次装载都执行，等价于无驻留的原始行为——A/B 键跟踪器不再写入；`biasROffset`/`nROffset[0]` 的维护性写入仍在，但不参与任何判断。

### 量化路径（int8 / int4 / fp8 / fp4）

- int8（W8A8）：`Matmul<int8_t, int32_t, half>`（`csrc/kernels/matmul.h` 的宏 `MATMUL_FUNC_DEFINE`，关键字 `Matmul<int8_t, int32_t, half>`）。A/B 以 int8 进入 Mmad，L0C 累加为 int32；fixpipe 阶段以 `VDEQF16` 模式将 int32 乘以 deqScale 向量后转 fp16 写 GM（`csrc/kernels/kernel_macro.h` 的 `CopyToGmWithDequant`，关键字 `VDEQF16`）。
- int4（W4A4 / W4A8 激活拆分）：`Matmul<int4b_t, int32_t, half>`。dtypeBits 按 4 计（`GetDTypeBits`，`csrc/kernels/kernel_macro.h` 的 `GetDTypeBits` 宏），因此 `kBlockSize=64`、`nBlockSize`（转置时）=64，`CopyGmToL1Nd2Nz` 对 int4 把 `srcDValue/dValue` 折半（int4 两两打包进一个字节，`csrc/kernels/kernel_macro.h` 的 `CopyGmToL1Nd2Nz`，关键字 `srcDValue / 2`），B 转置路径的 `CopyToL0BTCol` 用 `LoadDataWithTranspose` 以 32x32x1B 分形、dstGap=3 解包搬运（`csrc/kernels/kernel_macro.h` 的 `CopyToL0BTCol`，关键字 `LoadDataWithTranspose`）。W4A8 场景下激活先由 `unpack_activation` 拆成 `[2m, k/2]` 的 int4 打包矩阵（行交错 low/high 4bit），本算子按 int4 GEMM 计算，结果再由 `msd_merge_dequant` 合并（见 group_matmul 文档与 `tests/kernels/test_matmul_int4.py`）。A5（dav-c310）上该路径被整体编译裁剪，运行时报 "not supported"（见「支持的数据类型」）。
- fp8 e4m3（W8A8，A5 专属）：`Matmul<fp8_e4m3fn_t, float, half>`（`csrc/kernels/matmul.h` 的宏 `MATMUL_FUNC_DEFINE`，`IsFp8Type` 分支）。A/B 以 1 字节 fp8 进入 Mmad，L0C 累加为 fp32（`MatDtype=float`）；host 要求 scaleA/scaleB 双空（plain 形态），fixpipe 走无反量化的 `F322F16` 模式把 fp32 转 fp16 写 GM（`csrc/kernels/kernel_macro.h` 的 `CopyToGm`），bias 走 fp32 的首轮 `CalMmadWithBias` 融合。几何与 int8 相同（`dtypeBits=8`：`kBlockSize=32`、默认 `k0=128`）。差异点：L1→L0B 加载因 legacy `LoadData2dParams` 的 dtype 列表拒绝 fp8，fp8 分支改用 `LoadData2DParamsV2` 形式喂同一 load_cbuf_to_cb intrinsic（`csrc/kernels/kernel_macro.h` 的 `CopyToL0BCol` fp8 分支，仅 3510 编译）；转置加载 `CopyToL0BTCol` 的 fp8 分支为空（dav_3510 无 fp8 转置加载，host 侧拒绝 transpose，空分支仅为让 legacy `LoadData` 的 static_assert 不进入 fp8 实例化）。
- fp8 e4m3 mx（MXFP8，A5 专属，!906 起）：`Matmul<fp8_e4m3fn_t, float, half, true>`（`MxScale=true` 模板参数，仅 dav_3510）。在 plain 路径之上叠加 per-32 组 e8m0 scale：scale 以 half 行视图（2 个 e8m0 码 = 1 个 half）经 `Dn2Nz` 载入 L1 的 `l1AScaleBuf`/`l1BScaleBuf` scale tile（`Dn2NzParams`，`srcDValue = k/64` halves、窗口步进 `kOffset/64`；ISA 上用 dn2nz 而非 nd2nz——两变体交换 nValue/dValue 源角色，`csrc/kernels/matmul.h` 关键字 `Dn2NzParams scaleParams`），每份 L1 槽位记录窗口对数 `aScaleWinPairs`/`bScaleWinPairs`（= `kRemSize/64`，供 Mx LoadData 的 srcStride 使用）；再经 `CopyToL0AColMx`/`CopyToL0BColMx` 随数据 tile 的 LoadData 进入 L0A_MX/L0B_MX 伴随缓冲，由 `MmadMx`（`CalMmad<true>`/`CalMmadWithBias<true>`）在 cube 内按组应用；L0C 仍 fp32 累加、fixpipe 仍无反量化 `F322F16`。几何约束：`k0` 以 64 为下限——host `PickMatmulTiling` 按 mx L1 占用公式 `2*(m0*k0*bits + n0*k0*bits/2 + m0*k0/4 + n0*k0/8)`（`bits` = 操作数位宽：fp8 8、fp4 4；数据 tile 随位宽缩放，e8m0 scale 窗 `k/64 对×2B` dtype 无关）折半收缩 `k0` 直至 ≤ dav_c310 512KB L1（`csrc/auto_tuner.cpp` 关键字 `mxL1Bytes`），`Matmul::Init` 侧 `MxScale` 时同样钳 `k0=64` 并断言 `k0 % 64 == 0`（scale 窗起点须落在配对边界）；host 侧另要求 `k % 64 == 0`。
- fp4 e2m1 mx（MXFP4，A5 专属）：`Matmul<fp4x2_e2m1_t, float, half, true>`（`MxScale=true`，仅 dav_3510，TU `csrc/kernels/matmul_mx_fp4x2_e2m1_t.cpp`）。scale 侧与 MXFP8 完全同构（e8m0 `Dn2Nz` scale tile + `CopyToL0AColMx`/`CopyToL0BColMx` 伴随缓冲 + `MmadMx` in-cube 应用）；数据侧操作数为打包 fp4x2_e2m1——GM/L1 全链以 `GlobalTensor<Dtype>` 模板直传 fp4x2 类型，GM 寻址一律元素单位（`GlobalTensor::operator[]` 对 IsHalfByteDataType 即 fp4x2/int4b 自带元素偏移→字节折半，见 `matmul.h` B 侧 GM→L1 调用点注释），GM→L1 的 `CopyGmToL1Nd2Nz` 对打包 4bit 类型（int4b_t/fp4x2_e2m1_t）内部按字节折半 `dValue/srcDValue`（调用方一律传元素单位）；mx LoadData 以 fp4x2_e2m1_t src 直传——dav_3510 实现只白名单 src（fp4x2_e2m1_t/e1m2_t 与 fp8 tuple 并列），按 src 分派 `load_cbuf_to_ca/cb_s4`，dst 类型不受约束。A/B 两侧 mx LoadData 遵循同一 `LoadData2DParamsV2` 网格约定（第 4 参为 kStep 而非 repeat count：mStep=nBlockNum、kStep=kBlockNum、srcStride=NZ C0 步距/16 即 512B 分形单位、kStartPosition=c0 块单位，B 侧与 A 侧严格 M↔N 镜像）。几何：`dtypeBits=4` → 默认 `k0 = 1024/4 = 256`（n0>256 档 `512/4 = 128`），fp4 典型（m0=128、n0=512）得 `k0=128`、mxL1Bytes=417792 B 无需收缩。
- fp8×fp4 mx（MXFP W4A8，A5 专属，issue #47 T5）：`MatmulMxW4A8` 融合内核（AIV Reg 展开 + mode-0x4 握手，独立成文）——见 [matmul_mx_w4a8.md](matmul_mx_w4a8.md)。
- deqScale 的硬件格式：fixpipe 要求以 uint64_t 存储 fp32——高 32 位为 0、低 32 位为 fp32 二进制值（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，关键字 `fp32 is stored as uint64_t` 注释）；有效精度为 TF32（低 13 位尾数忽略，`csrc/kernels/matmul.h` 顶部注释，关键字 `remaining 13 bits ignored`）。Python 侧生成 `[2N]` fp32 数组，偶数位放 scale、奇数位补 0（`tests/kernels/test_matmul_int8.py` 的 fixpipe scale 构造段，关键字 `scale[0::2] = deqScale`）。

### 权重 NZ 与 bias 融合

- `weightNZ=True` 时 y 已是 Fractal NZ 格式（`torch_npu.npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` 或 `matrix_nd2nz`），kernel 走 `CopyGmToL1` 免去 ND→NZ 转换（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，B GM→L1 分支中 `CopyGmToL1` 的 nz 分支），节省 MTE2 带宽；float 类型不支持 NZ 与 transpose（`tests/kernels/test_matmul.py` 的 `_cases`：`dtype == torch.float and (weight_nz or transpose)` 直接 continue）。
- bias 仅在 int8/int4 量化路径为 int32；浮点与 fp8 路径 MatDtype=float（fp8 的 bias 须为 FP32 或缺省，见「支持的数据类型」），bf16 调用时 host 先用 `cast_bfloat16_t_float` 把 bias 升精度（`csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_cast_bfloat16_t_float`）。bias 在首个 K 块通过 `Mmad(c, a, b, bias, params)` 一次进入 L0C（`csrc/kernels/matmul.h` 的 `Matmul::RunTileBody`，关键字 `CalMmadWithBias` 首轮）。

### 片上缓冲分配与占用汇总（AIC L1/L0A/L0B/L0C）

`Init`（`csrc/kernels/matmul.h` 的 `Matmul::Init`）按分块尺寸手动排布全部片上缓冲：L1 上 `l1aBuf`/`l1bBuf` 两对乒乓自偏移 0 顺序累进，`l1BiasBuf` 与 `l1DeqScaleBuf` 逻辑位为 C1、偏移重置回 `l1bBuf[0]` 起点与其共享槽位（bias/deqScale 在 B 的首次 GM→L1 之前用毕释放，时序互斥，见 `Init` 的 `shared with l1bBuf` 注释）；L0A（A2）、L0B（B2）、L0C（CO1）三级物理独立、各自从偏移 0 重新起排；bias 表与 deqScale 分别落在 CO1 之外的固定专用区 C2 Bias Table（1KB）与 C2PIPE2GM fixpipe buffer（2KB）。mx 形态（`MxScale=true`，仅 3510）额外追加 `l1AScaleBuf`/`l1BScaleBuf` 两对乒乓 scale tile（TPosition A1/B1，紧随四个数据 tile 之后：`scaleOff = (l1ATileBytes + l1BTileBytes) * PINGPONG_BUF_NUM`，单份 `m0*(k8TileSize/64)*2` / `n0*(k4TileSize/64)*2` 字节，`Matmul::Init` 关键字 `l1AScaleBuf`，`assert(scaleOff <= TOTAL_L1_SIZE)` 把守；bias/deq 与 `l1bBuf[0]` 共享槽位、不得向 scale 区延伸）。硬件容量（910B/dav C220，NpuArch 2201，CANN 平台配置 `l0_a_size`/`l0_b_size`/`l0_c_size`/`l1_size`）：L0A 64KB、L0B 64KB、L1 512KB，L0C 总容量 **128KB**（`l0_c_size=131072`，16 bank × 8KB），Mmad 累加缓冲即 `TPosition::CO1` 且占满整个 L0C；本算子为 `KERNEL_TYPE_AIC_ONLY`，不使用 UB。

dtype 记法（模板实参，见宏 `MATMUL_FUNC_DEFINE`）：`Dtype` 为 x/y 元素类型，`MatDtype` 为 bias/L0C 累加类型，`OutDtype` 为 z 类型——浮点路径 `<fp16|bf16|float, float, 同 Dtype>`，int8 路径 `<int8_t, int32_t, half>`（W8A8），int4 路径 `<int4b_t, int32_t, half>`（W4A4/W4A8），fp8 路径 `<fp8_e4m3fn_t, float, half>`（A5 W8A8），fp8 mx 路径 `<fp8_e4m3fn_t, float, half, true>`（A5 MXFP8，`MxScale=true`），fp4 mx 路径 `<fp4x2_e2m1_t, float, half, true>`（A5 MXFP4）。典型配置取 GLM-5.1 TP16 per-rank dense W8A8 线性（`tests/performance/perf_fused_quant_matmul_dequant.py` 的 `MODEL_SIZES` 中 `dense_gate_up`：m=4096、n=1536、k=6144，带 deqScale），host `PickMatmulTiling`（`csrc/auto_tuner.cpp` 的 `PickMatmulTiling`）产出 m0=128、n0=256、k0=128（int8/fp8）/64（fp16/bf16）/256（int4/fp4）；mx 路径 `k0` 按位宽基准（fp8 128、fp4 256/128，随 n0 档）再按 mx L1 占用公式折半收缩至 ≤512KB（fp8 典型几何收缩至 `k0=64`、mxL1Bytes=270336 B；fp4 典型几何 `k0=128` 不收缩、mxL1Bytes=417792 B）。默认 `k0 = 128*8/dtypeBits`（单次 Mmad 的 K 量程）随 dtype 反比缩放，非 mx 四条路径的字节占用完全一致（各缓冲 shape 的 K 维深度随 `k0` 反比缩放，例：`l1bBuf` 的 `k4TileSize = 4*k0`——fp16 256、int8/fp8 512、int4 1024），占用列故取单列；占用只由分块决定，与问题规模 m/n/k 无关（尾部 tile 只会更小）。下表 shape 为逻辑形状（L1/L0 内实际按 Nd2Nz/NZ 分形排布）。

**AIC L1（A1/B1/C1，容量 512KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l1aBuf` | `(m0, k8TileSize)`=`(128, 8×k0)` | Dtype | 2（事件0/1） | `m0*k8TileSize*sizeof(Dtype)` | 262144 |
| `l1bBuf` | `(n0, k4TileSize)`=`(256, 4×k0)` | Dtype | 2（事件2/3） | `n0*k4TileSize*sizeof(Dtype)` | 262144 |
| `l1BiasBuf` | `(n0,)`=`(256,)` | MatDtype | 1（事件4） | `n0*sizeof(MatDtype)` | 0（与 `l1bBuf[0]` 共享槽位） |
| `l1DeqScaleBuf` | `(n0,)`=`(256,)` | uint64_t | 1（事件5） | `n0*sizeof(uint64_t)` | 0（与 `l1bBuf[0]` 共享槽位） |
| **合计** | | | | | **524288** |

`l1BiasBuf`/`l1DeqScaleBuf` 的槽位（2201 的 n0=256：1024/2048 B；3510 按钳制上限 512 列：2048/4096 B）落在 `l1bBuf[0]`（131072 B）头部，不新增 L1 占用；`n0` 钳制（2201 256；3510 512，见 `MATMUL_N0_MAX`）保证其不越出 `l1bBuf[0]`。

**AIC L0A（A2，容量 64KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l0aBuf` | `(m0, k0)`=`(128, k0)` | Dtype | 2（事件0/1，kIdx2） | `m0*k0*sizeof(Dtype)` | 32768 |
| **合计** | | | | | **32768** |

**AIC L0B（B2，容量 64KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l0bBuf` | `(n0, k0)`=`(256, k0)` | Dtype | 2（事件0/1，kIdx2） | `n0*k0*sizeof(Dtype)` | 65536 |
| **合计** | | | | | **65536** |

**AIC L0C（`TPosition::CO1`，容量 128KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l0cBuf` | `(m0, n0)`=`(128, 256)` | MatDtype | 1（事件0） | `m0*n0*sizeof(MatDtype)`（Mmad 分形累加，无显式分配字节数，按满 tile 计） | 131072 |
| **合计** | | | | | **131072** |

bias 链路的 `l0BiasBuf`（C2 Bias Table，数据块 `C2_DATABLOCK`：2201 64B / 3510 32B）与 deqScale 链路的 `fixpipeBuf`（C2PIPE2GM，128B 数据块）是 CO1 之外的独立专用硬件区，占用恒定、不计入上表；`MATMUL_N0_MAX` 的容量来源即这两区（2201：deqScale `n0*8B ≤ 2KB`、bias `n0*4B ≤ 1KB`，即 256 列；3510 取两窗较小者 512 列——bias 窗 BiasTable 4KB=1024 列、deq 窗 A5 实测 512 列即 4096B 绿 / 768 列即 6144B 撞 507015，经验上界；容量出处与依据见 `csrc/kernels/kernel_macro.h` 的 `MATMUL_N0_MAX` 注释）。mx 路径无 fixpipe 反量化（scaleB 在该路径是 e8m0 组 scale 而非 deq 向量），deq staging 窗钳制不适用（host `hasDeqScale = !mxKernel && scaleB.ptr != nullptr`）。

**占用汇总**（各表占用列之和 vs 硬件容量；字节数）：

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| L1 | 512 KB | 524288 B | 100% |
| L0A | 64 KB | 32768 B | 50% |
| L0B | 64 KB | 65536 B | 100% |
| L0C | 128 KB | 131072 B | 100% |

要点：

- **默认分块恰好同时顶满 L1、L0B 与 L0C CO1 三级**：m0=128、n0=256、k0=128×8/dtypeBits 下三者均达容量 100%，L0A 因 m0 只有 n0 的一半而半满（50%）——任何分块维度的放大都先破这三级，默认值即容量上界点；
- `l1aBuf` 与 `l1bBuf`（各 262144 B）平分 L1、是绝对大头；bias/deqScale 共享 `l1bBuf[0]` 头部槽位，零额外 L1 开销；mx 形态另有 `l1AScaleBuf`/`l1BScaleBuf` 两对 scale tile（紧随数据 tile 之后的独立 L1 区，fp8 `k0=64` 时 mxL1Bytes=270336 B、fp4 `k0=128` 时 417792 B，均 ≤ 512KB）；
- **`n0` 钳制（2201：256；3510：512）的容量来源是 CO1 之外的 C2 Bias Table 与 C2PIPE2GM fixpipe buffer，而非 L1/L0 本身**——3510 按两窗较小者（FB deqTensor A5 实测 512 列绿 / 768 撞 507015；BiasTable 4KB 名义 1024 列），容量出处见 `csrc/kernels/kernel_macro.h` 的 `MATMUL_N0_MAX` 注释；
- host `PickMatmulTiling` 的均载再平衡（`csrc/auto_tuner.cpp` 的 `PickMatmulTiling`：小 n 时 m0≤64/n0=64，特大 n 时 m0≤64/n0=384/k0 减半）只会按比例缩小占用，不改变「L1/L0B/L0C 同紧」的格局。
