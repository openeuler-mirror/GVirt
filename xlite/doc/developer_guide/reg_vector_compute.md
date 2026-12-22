# Reg 矢量计算（VF）内核改写指南（A5/dav_c310，issue #47 T4）

面向 3510（Ascend 950PR/950DT）Regbase Vector Core 的寄存器级编程范式：用 `__simd_vf__` Vector Function + `asc_vf_call` 把"多步链式 elementwise 计算"从 membase 形态（每 op 读写 UB + 逐 op PipeBarrier）改写为三段式（LoadAlign → 寄存器内 Compute → StoreAlign），中间结果全部驻留寄存器。

**收益来源**（950PR/950DT 专属）：

- 寄存器间运算不受"UB 每 cycle 只读 2 个 VL（256B）"的带宽约束，基础算术/逻辑/搬入类指令可**双发**（指令单双发表见 CANN 文档《Reg矢量计算接口指令单双发汇总》）；membase 链的每 op UB 往返（读 2 VL/写 1 VL 每 op）被压缩为整链 2 读 1 写。
- 满足编码规范的循环编译为 **HardwareLoop**（硬件循环），消除迭代变量/条件跳转开销。
- 中间量不再落 UB：省暂存区、省同步。

**约束**（评估改写收益时必须计入）：

- RegTensor 上限 32 个（溢出退化为 8KB UB 预留区，性能劣化）；生命周期限单次 VF 调用内。
- VF 循环内 if/else/三元/跳转会阻碍 HardwareLoop 生成（编译器做部分消除但不保证）——分支用模板参数/`if constexpr` 提升到编译期，运行期分支在主侧调用点选模板实例。
- VF 过长触发 ICache miss；指令过多/依赖过密也会抑制双发——适当拆分 VF、必要时中间量落 UB。
- `asc_vf_call` 是**同步直调**（`impl` 为普通函数调用），VF 指令按程序序进 V 管线：主侧既有的 `WaitFlag<MTE2_V>` / `SetFlag<V_MTE3>` 等 HardEvent 编排对 VF 调用同样成立；VF 内部跨管线的同步用 `LocalMemBar`。C220（2201）无 Reg 层 API，全部 VF 代码必须 `#if __NPU_ARCH__ == 3510` 守卫。
- VF 的 StoreAlign 写回**不会自动对紧随的 V 管线读可见**（950PR 实测依赖消费可脏读；CANN 自带 950 softmax 参考实现也在 VF 调用与后续 vconv 之间放 `PipeBarrier<PIPE_V>`）。调用点若在 `SetFlag<V_MTE3>` 等 HardEvent 之前有 V 管线指令回读 VF 输出（如 vconv Cast），必须在调用后补 `PipeBarrier<PIPE_V>`——这对应被替换 membase 链的尾部 barrier，不得随链一起删除。

## 已验证的改写模板

首例落地：`silu_and_mul`（fp16/fp32 模板 + bf16 变体，见 `doc/developer_guide/kernels/silu_and_mul.md` 的"dav_c310（A5）Reg-base VF 计算路径"）。

后续落地：engram_gate / hc_act / conv1d_and_silu_paged / beta_decay（!875–!878，均 dav_c310 守卫）。

结构（与 CANN arch35 参考算子 dawsn/scale 的范式一致）：

```cpp
#if __NPU_ARCH__ == 3510
template <typename T, bool CLAMP>   // CLAMP: 编译期分支臂
__simd_vf__ inline void XxxVF(__ubuf__ T *dstAddr, __ubuf__ T *src0Addr, /*...*/, float scalarArg,
                              uint32_t count, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg0, srcReg1, dstReg;   // ≤32 个
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addr;
    for (uint16_t i = 0; i < repeatTimes; ++i) {           // HardwareLoop 形态
        addr = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - i * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, addr);  // 双发的连续对齐搬入
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, addr);
        // ...寄存器内链式计算（Add/Mul/Div/Exp/Mins/Maxs/Cast 等，全双发族）...
        AscendC::Reg::StoreAlign(dstAddr, dstReg, addr, mask);
    }
}
#endif
// 主侧调用点（夹在既有 WaitFlag<MTE2_V> 与 SetFlag<V_MTE3> 之间）：
// asc_vf_call<XxxVF<T, true/false>>(dst, src0, src1, limit, count, repeatTimes);
```

**位宽转换链**（bf16/fp16 输入、fp32 计算）：链上最宽类型决定掩码格式与每迭代 lane 数（fp32 即 64 lane/迭代）；小位宽类型用分布模式搬入/搬出——`LoadAlign<T, LoadDist::DIST_UNPACK_B16>`（16bit 元素各占一个 32bit 槽）+ `Cast<float, T, trait>` 加宽（trait RoundMode 可 UNKNOWN），计算后 `Cast<T, float, trait>` 收窄（trait RoundMode 与 membase 出口一致，如 bf16 出口 `CAST_RINT`）+ `StoreAlign<T, StoreDist::DIST_PACK_B32>`。地址步进按 64 元素（最宽类型 lane 数）计。

## AddrReg/VAG 寻址陷阱与循环形态约束

3510 上 `CreateAddrReg`/VAG 有两条已实证陷阱与一条硬约束（第一梯队四内核落地时逐一撞过，修复形态可直接照抄）：

- **AddrReg 步进按自身类型元素宽度计，逐流建 typed AddrReg**：位宽混合链（bf16 输入 + fp32 中间量）不能让多条流共用一个 AddrReg——bf16 类型的 addr 按 16-bit 元素步进，fp32 流从第二个 repeat 起全部错位（`engram_gate` triple-dot 实证）。修复=每条流各建自己 dtype 的 AddrReg（`addr`/`addrF` 形态，见 `EngramTripleDotVF`）。
- **vag 内建丢 index，指针步进兜底**：repeat>1 时 vag 的 index/stride 组合在 3510 上只携带单一 stride、index 被丢弃，第二个 repeat 窗口寻址错误（camodel 实证：`beta_decay` heads=192 时第二 repeat 窗口错位、g 链失败；同形双 AddrReg 在 engram 却正常——触发边界未定，勿依赖）。稳妥形态=裸指针步进：`ptr + i * lanesPerRepeat`（lanesPerRepeat=最宽类型 lane 数，混合链为 64；CANN `CastIntrinsicsImplVF` 同款），`LoadAlign`/`StoreAlign` 直接接受裸指针（beta_decay 终态）。从第二个 repeat 窗口起数据错位/寻址跳变时优先怀疑本条。
- **循环形态承重（trip=1 也须保持循环）**：`CreateAddrReg` 降为 VAG 寻址内建，编译器只在循环体内接受——即使某调用点运行期 repeatTimes 恒为 1，VF 源码也必须保持 for 循环形态，不得直线展开或加 `repeatTimes==1` 早退直线臂（`hc_act` 实证）。

内核侧细则见 `kernels/engram_gate.md`、`kernels/beta_decay.md`、`kernels/hc_act.md` 对应小节。

## 数值 parity 须知

- Reg API 与 memory API 降低到**同一批硬件指令**（VMULS/VEXP/VDIV/VCVT…），但 unary/binary 的 memory 形态默认 config（`ExpAlgo::INTRINSIC`/`DivAlgo::INTRINSIC`）在 dav_3510 的实现里会被包一层映射到 `PRECISION_1ULP_FTZ_*` 模式；FTZ 构建下多数组合最终同条指令，但**改写前先在 camodel 上做同路径 A/B 指纹对拍**（见下），不一致时对齐 mode（`Reg::Exp<T, &ExpSpecificMode{...}>` 形态）。
- 除法注意 issue #57：dav_c310 的 vdiv 有输入相关 8~200 dtype ULP 误差。VF 沿用 `Reg::Div` 与 membase 同侧共享该误差（逐位一致）；若被改写的内核此前已做标量倒数化（#821 形态），VF 内应沿用倒数乘形态而不是回退 vdiv。

## 验证工作流（与 A5 实测分工）

1. **2201 零变化**：守卫内改动，同路径 A/B 构建后用 `agent_log_scripts/a5_divsweep/extract_text_manifest.sh` 对比设备侧符号 .text md5 清单，必须全等（跨 worktree 构建有路径噪声，务必同路径两轮）。
2. **910B 功能回归**：`pytest tests/kernels/test_<kernel>.py` 全绿（2201 走原路径，证明宿主流程无扰动）。
3. **3510 编译**：`cmake -B build950 -DSOC_VERSION=Ascend950PR_9599` + `cmake --build build950 -j 64`（必须 -j64）。
4. **camodel 功能对拍**（`tests/run_sim.sh`，`XLITE_SIM_SOC=Ascend950PR_9599`）：`wrap_pytest.py` + `sim_cpu_compat.py` CPU 往返 shim（复制到自己的 `agent_log_scripts/a5_<名>/` 目录再扩展，勿原地改）。已知 camodel 缺口，判读规则：
   - 失败用例在**强制 membase 的基线**上以**相同指纹**（元素数/最大差/索引）失败 → 预存 camodel 伪影，非 VF 回归（先例：silu 的 fp16 近平局 1-ULP 伪影、clamp 链 abort）。
   - VF 与 membase 指纹不同 → VF 数值/结构回归，定位后再推进。
5. **A5 实机（用户执行）**：`pytest tests/kernels/test_<kernel>.py` 全量 + `tests/perf/<kernel>.py` msprof before/after（基线树与 VF 树同参数各一轮）：
   `msprof --delay=8 --duration=5 python tests/perf/<kernel>.py -T 10`
   导出 timeline 后按 kernel 名对比时长与 veccore busy；双发收益定案后再决定推广范围。
