# GVirt / xlite Agent Skills

本目录汇总本仓库提供的 Agent Skills,供各类 AI 编码代理(Claude Code、其他兼容 `.agents/` 约定的工具)发现和使用。`.claude/skills/` 是 Claude Code 专属入口,与本目录保持同步。

## Skills 列表

| Skill | 文件 | 用途 |
|---|---|---|
| data-levels-and-transfer | [skills/data-levels-and-transfer/SKILL.md](skills/data-levels-and-transfer/SKILL.md) | Ascend NPU 数据层级(GM/L2/L1/L0A/L0B/L0C/UB/BiasTable/Fixpipe buffer)与 MTE1/MTE2/MTE3/FixPipe 搬运单元:哪个 buffer 存什么、哪条 pipe 搬运、数据路径是否存在(如 L0C→GM→UB vs L0C→L1)、32B block/16KB burst 搬运口径 |
| cube-optimization | [skills/cube-optimization/SKILL.md](skills/cube-optimization/SKILL.md) | Cube(Mmad)单元工作原理与调优:16×16 分块、GM→L1→L0A/L0B→L0C→GM 五级流水、ND/NZ 分形布局、bias 表/fixpipe 反量化融合,以及 tiling/swizzle/双缓冲/L0-L1 预算等优化手段 |
| debug-accuracy | [skills/debug-accuracy/SKILL.md](skills/debug-accuracy/SKILL.md) | 通过对比 xlite 与 torch_npu 后端输出,系统性定位 xlite 精度问题 |
| update-kernel-docs | [skills/update-kernel-docs/SKILL.md](skills/update-kernel-docs/SKILL.md) | 生成 / 刷新 `xlite/doc/developer_guide/kernels/` 下的算子实现原理文档 |
| optimize-vector-kernel | [skills/optimize-vector-kernel/SKILL.md](skills/optimize-vector-kernel/SKILL.md) | 优化昇腾 910B3(arch 2201)向量核算子的 UB bank 冲突(constexpr 布局、多行批处理、A/B 位一致验证) |
| transfer-larger-blocks | [skills/transfer-larger-blocks/SKILL.md](skills/transfer-larger-blocks/SKILL.md) | 通过单次 DataCopy 搬运更大数据块(≥16KB)最大化 AscendC 算子的 MTE 搬运带宽 |
| enable-double-buffer | [skills/enable-double-buffer/SKILL.md](skills/enable-double-buffer/SKILL.md) | 用 Ping/Pong 双缓冲重叠搬运与计算,将 MTE2/MTE3 传输延迟隐藏在 Vector/Cube 计算之后(TPipe/TQue `InitBuffer(que, 2, ...)` 与 C-API `set_flag`/`wait_flag` 手动双缓冲) |
| cross-core-sync | [skills/cross-core-sync/SKILL.md](skills/cross-core-sync/SKILL.md) | 实现 AscendC MIX 核 AIC/AIV 间手动同步(`CrossCoreSetFlag`/`CrossCoreWaitFlag`)并选择正确的 handoff 粒度,避免死锁 / 假唤醒 / 性能回退 |
| op-perf-bottleneck-analysis | [skills/op-perf-bottleneck-analysis/SKILL.md](skills/op-perf-bottleneck-analysis/SKILL.md) | 定位 NPU 算子性能瓶颈(msprof 负载基线 → MIX AIC/AIV 关键路径消融 → pipeline 与流水并行性分析 → 逐段消融定位代码段),输出瓶颈结论与优化手段建议 |
| xlite-review | [skills/xlite-review/SKILL.md](skills/xlite-review/SKILL.md) | 提交 PR 前的本地检视:对分支或 commit 按六项标准逐项审查(逻辑正确/越界访存排查、代码与注释精简、算子测试覆盖并实际运行、非必须禁止 PipeBarrier&lt;PIPE_ALL&gt;、参数命名统一、_C.cpp 前向兼容并同步 _C.pyi),输出按标准编号逐项记录的检视报告 |
| kernel-scalar-optimization | [skills/kernel-scalar-optimization/SKILL.md](skills/kernel-scalar-optimization/SKILL.md) | AscendC 内核开发性能纪律:减少 --cce-auto-sync 影响(DataCopy/DataCopyPad 存储纪律——position 编译期可见的裸指针成员 + UbView/GmView 使用点视图;GetValue/SetValue 裸下标与 GM 读喂 MTE 地址的定序字)、块几何与掩码入口一次钉置(GetBlockIdx/Num 循环内重读、Level-2 count 形态、isSetMask=false 读 caller mask 契约)、同步字增加的判定方法(msprof 管道签名 + 二进制普查)与测量纪律 |

## 使用方式

- Claude Code:在 `.claude/skills/` 中以 `/debug-accuracy <model>` 形式调用(debug-accuracy);update-kernel-docs 以 `/update-kernel-docs` 调用
- 其他 agent:直接将对应 skill 的 markdown 内容作为任务指引注入上下文

## 新增 Skill 约定

1. 在 `skills/` 下新增 `<skill-name>/SKILL.md`,frontmatter 必须包含 `name` 与 `description`
2. 在 `.claude/skills/` 建立**相对路径软链接**(单一来源,避免副本不同步):
   ```bash
   ln -s ../../.agents/skills/<skill-name>/SKILL.md .claude/skills/<skill-name>.md
   ```
3. 在上方 Skills 列表中登记
