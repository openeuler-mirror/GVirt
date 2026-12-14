---
name: xlite-review
description: xlite 仓库提交 PR 前的本地检视。对分支或 commit 按六项标准逐项审查：1 逻辑正确（含算子越界访存排查）、2 代码与注释精简（注释只写原因、英文、1-3 行预算）、3 算子改动测试覆盖并实际运行、4 非必须禁止 PipeBarrier<PIPE_ALL>、5 参数命名合理统一、6 _C.cpp 前向兼容并同步 _C.pyi。用户要求检视分支/commit、提交 PR 前自查、本地 review 时使用。用法：/xlite-review <分支名或 commit 范围>。
---

# xlite 提交 PR 前本地检视

对**分支或 commit**（本 skill 用于提交 PR 前的本地检视，检视对象不是 PR）按以下六项标准逐项检查，**1 为首要要求**。检视结论按标准编号逐项记录。

## 输入与范围

- 参数（`$ARGUMENTS`）：分支名、commit 范围（如 `c1c7f39bb..HEAD`）或单个 commit SHA。
- 未指定时：检视当前分支相对 base 的全部改动。base 默认 `origin/master`，拿不准时先与用户确认。
- 获取检视材料（在仓库根目录执行）：
  - 提交列表：`git log --oneline <base>..HEAD`；逐 commit 用 `git show <sha>` 审查。
  - 整体 diff：`git diff <base>...HEAD --stat` 与 `git diff <base>...HEAD`。
  - 在 worktree 中检视时，以该 worktree 的 HEAD 为准。
- 先统计改动画像：涉及哪些目录（`xlite/csrc/kernels/`、`xlite/csrc/`、python 侧、`xlite/tests/`、文档）、commit 数量，据此判断规模。

## 规模判断

- **小型改动**（文件少、单模块）：主会话直接自查全部六项。
- **大型改动**（涉及多模块算子改动）：派只读子 agent 分模块并行检视（见文末"子 agent 分工"），主会话汇总。

## 六项检视标准

### 1. 逻辑正确（首要要求）

- 逐 commit 审查：实现是否真正达成 commit message 声称的目的。
- 重点检查：边界条件、空值/异常路径、数值类型与溢出、并发/同步正确性、shape/tiling 假设。
- **涉及算子改动（`xlite/csrc/` 下的 kernel/算子实现）时，重点排查越界访存**：
  - GM 侧：按 shape/stride/offset 计算出的访问范围是否超出 tensor 实际分配大小（尾块、边界 tile、对齐 padding 是高危点）。
  - UB 侧：数据搬运与参与计算的读写长度是否超出 buffer 分配大小、越过 buffer 末端。
  - tiling/索引：循环边界、尾块处理、block 索引在极端 shape（0、1、非对齐、超大值）下是否会越界。
  - 越界访存在 NPU 上常表现为隐性精度劣化或偶发崩溃而非稳定报错，不能因测试通过就跳过排查；确认越界属 blocking 问题。
- 审查改动与既有代码的交互：是否破坏其他调用方、是否有遗漏的调用点未同步修改。
- 对存疑的逻辑，用最小 Python 片段或 grep 仓库实际验证后再下结论，不要臆断。
- 逻辑错误属 blocking 问题。

### 2. 代码与注释精简，便于维护

**注释合规**（逐项检查）：

- **只写原因**：注释仅表述原因——不变量、硬件/ABI 假设、同步契约、坑点；不陈述修改过程与仓库历史（"ported from"、"previously"、"used to be"、MR/issue 编号出处等叙述，git 历史可查）。保留历史叙述中的有效约束时须去历史框架、改写为当前语义——时态错误会把已修复的故障链安到现行代码头上，误导读者"修复"回去。
- **代码可读即免注释**：复述代码的 what 型注释（逐步算式标签、控制流复述、参数表罗列）与注释化死代码一律删除。
- **长度预算**：常规原因 1 行，复杂 2-3 行；>3 行仅限非常复杂的原因（多核同步协议、UB 容量推导、跨文件 ABI、容差推导），且须为最短忠实形式——压缩不得删失关键约束（条件限定词、数值锚点、前置条件、失败模式）。>3 行保留项要求作者给出汇总清单逐条审查。
- **一律英文**：注释与 docstring 正文禁止中文；字符串字面量（echo/日志/测试数据）不受限。docstring 属 API 文档：仅删出处叙述句，功能性描述不动。
- **纯注释改动核验**：大范围注释改动用"剥离注释后逐 token 对比"（C++ 词法状态机剥注释、Python AST 剥 docstring）验证代码零变化；提防 lint 自动修复夹带语义改动（如 ruff SIM114 --fix 合并相邻 elif）。

**其他精简项**：

- 死代码与无效逻辑：被注释掉的代码、遗留调试打印、恒不成立的分支、结果从未被使用的语句——能运行但对结果无作用，同样删除。
- 能复用现有工具函数/宏的不得重复造轮子。
- 日志打印须克制：禁止过量日志，内容精简、便于定位；错误路径不靠日志报错，统一用 raise error 向上游返回；debug 日志统一使用 `XDebugStream`。
- **commit 描述与代码、注释禁止携带悬垂引用**：引用的文件路径、日志必须在仓库内真实存在，禁止指向仅本地存在的 agent 日志、分析记录等临时产物。
- 文档规范：禁止提交过程性文档（草稿、分析记录、临时笔记）；文档内路径必须真实存在，内容简明扼要、不堆砌冗余。
- 文件结构与 xlite 仓库一致：算子在 `xlite/csrc/kernels/`，host 侧在 `xlite/csrc/`，共用结构定义在 `xlite/csrc/kernels/kernel_param.h`；单算子测试在 `xlite/tests/kernels/`，模型测试在 `xlite/tests/models/`。
- 与改动目的无关的顺带改动（drive-by）应指出并建议拆分；为不存在需求预留的抽象/参数（过度设计）应指出。

### 3. 算子修改必须有测试用例覆盖

- 将 diff 中的算子改动（`xlite/csrc/` 下的 kernel/算子实现）与 `xlite/tests/` 侧改动一一对照。
- 新增算子必须有新测试；修改算子必须有对应测试更新（优先 `xlite/tests/kernels/` 单算子测试，其次 `xlite/tests/run.sh`）。
- 修复类改动最好附带能复现原问题的用例。
- **无测试覆盖的算子改动属 blocking 问题。**
- **分支带有可运行的算子测试用例时，在环境中实际运行验证**：优先 `xlite/tests/kernels/` 单算子测试（按 clean CMake 方式编译，见下方"测试运行注意事项"），其次 `xlite/tests/run.sh`，最后才 vllm e2e。记录验证命令与结果，写入检视报告。
- `.gitcode/run_static_checks.py` 等静态检查**无需运行**，CI 流程已保证。
- NPU 多人共享：跑完立即释放，不留后台进程。测试失败先重试一次，仅用于区分环境因素（如共享卡 OOM）：重试通过须记为 flaky、在报告中保留原始失败输出，且**不得据此免除标准 1 的越界访存/同步排查**——间歇性失败（首跑失败、重跑通过）恰是越界与同步缺陷的典型表现；重试仍失败直接计为问题。

### 4. 算子非必须禁止增加 PipeBarrier<PIPE_ALL>()

- 检查 diff 中新增的 `PipeBarrier<...>` 调用，尤其是 `PipeBarrier<PIPE_ALL>()`；仓库已完成 CCE 内建到 AscendC API 的迁移，新增 CCE 时代旧式内建写法（如 `pipe_barrier(...)`）本身也应指出。手动流水线同步是合法用法，以 AscendC API 为例：`SetFlag<HardEvent::...>`/`WaitFlag<HardEvent::...>`、`CrossCoreSetFlag`/`CrossCoreWaitFlag`（手动双缓冲参见 enable-double-buffer skill）。
- PIPE_ALL 会同步所有流水线，开销大。新增时要求作者论证必要性：是否存在确实无法用窄域同步表达的跨流水线依赖。
- 能用窄域同步表达的，要求改为窄域方案：`PipeBarrier<PIPE_ALL>()` 收窄为仅 drain 真正存在数据依赖的那条流水线（如 `PipeBarrier<PIPE_MTE3>()`），或进一步用 `SetFlag<HardEvent::...>`/`WaitFlag<HardEvent::...>`、`CrossCoreSetFlag`/`CrossCoreWaitFlag` 事件机制表达精确依赖。**收窄不得改变原有同步语义**——模板参数即被等待的流水线，把对 A 流水线的等待换成对 B 流水线的等待（如把 `PIPE_MTE3` 换成 `PIPE_V`）并非收窄，而是移除了对 MTE3 搬出完成的等待，会诱发隐性精度劣化或偶发崩溃。
- 无法论证必要性的 `PIPE_ALL` 属 blocking 问题。

### 5. 参数命名合理并统一

- **"合理"的标准**：命名能正确表达参数背后的含义，让人便于读懂——一眼看到就能明确其含义；正确命名的作用是减少注释（名称本身达意，无需再写注释解释该参数）。
- 新增/修改的参数命名与仓库既有风格一致（先 grep 仓库确认同类参数的既有名称）。
- 同一概念在接口、实现、调用点必须用同一名称，禁止一个参数多个名字（如 `seq_len`/`seqlen`、`head_num`/`n_heads` 混用）。
- 发现改名不彻底的残留引用应指出。

### 6. `_C.cpp` 接口变化保持前向兼容并同步 `_C.pyi`

- 检查 `xlite/csrc/_C.cpp`（pybind11 绑定）的 diff 是否改变对外接口：新增/删除/重命名函数或参数、参数顺序或默认值变化、返回类型变化。
- **前向兼容**：接口变化后，既有 Python 调用方（xlite python 侧、vllm-ascend 等）按旧签名调用必须仍然可用。新增参数必须带默认值；删除参数、改变参数顺序或语义属破坏性变更，需确认仓库内外所有调用点已同步。**破坏既有调用且未同步的属 blocking 问题。**
- **同步 `_C.pyi`**：`xlite/xlite/_C.pyi` 接口文档须与 `xlite/csrc/_C.cpp` 实际绑定保持一致（函数名、参数名、默认值、类型标注）。接口发生变化而 `_C.pyi` 未同步修改的，要求补齐。

## 测试运行注意事项（执行标准 3 时）

- **编译（clean CMake）**：在仓库内 `xlite/` 目录下执行（`CMakeLists.txt` 位于该目录，仓库根没有）：先清空并新建 build 目录，再 `cmake -B build`、`cmake --build build -j`、`cmake --install build`。
- **跑前查卡**：`npu-smi info` 现场确认空闲卡再跑，用最后一张空闲卡；跑完立即释放。
- **防 stale 二进制**：运行前确认所测 `.so` 与源码一致（对比 build 产物与源码树/安装处的 `.o`/`.so` 时间戳或 md5）。源码树孤儿 `libxlite.so`、单独的 `libxlite_kernels_*.so` 漏拷、CMake 重 configure 后 install 翻转到 `build/out`，都会导致测到 stale kernel 得出错误结论。
- **PYTHONPATH 追加式**：`PYTHONPATH=<仓库内 xlite/ 目录（Python 包的父目录）>:$PYTHONPATH`，覆盖式会断 CANN tbe 依赖导致误报。

## 子 agent 分工（大型改动）

- 按改动模块分组派只读子 agent 并行检视（例如：`xlite/csrc/kernels/` 下某组算子、host 侧 `xlite/csrc/` 与 python 侧、`xlite/tests/` 侧）。分组以文件为单位，不重不漏。
- 每个子 agent 的 prompt 必须包含：检视范围（base..HEAD + 具体文件列表）、适用的标准条目（六项中与其模块相关的子集）、**明确只读、不得修改任何文件**、要求逐条给出"通过 / 问题（含 file:line 与依据）"的明确结论。
- 主会话汇总各子 agent 结论，亲自复核每个标记为 blocking 的问题（用代码证据确认，不直接采信），再按输出格式合并成报告。

## 输出格式

检视报告按以下结构输出（blocking 问题必须给出 file:line 与证据）：

```markdown
# 检视报告：<分支/commit 范围>（base：<base>，N commits，改动文件画像）

## 总体结论
可提交 / 需修复（共 X 个 blocking：…）

## 1. 逻辑正确
- 逐 commit 结论：…（涉及算子改动时附越界访存排查过程与依据）
## 2. 代码与注释精简
- …（注释合规：原因/免注释/长度预算/英文/核验；死代码/无效逻辑/日志/文档/文件结构/drive-by/过度设计）
## 3. 测试覆盖
- 算子改动 ↔ 测试对照表
- 实际运行验证：命令 + 结果（含重试记录）
## 4. PipeBarrier
- 新增同步调用清单及必要性论证结论
## 5. 参数命名
- …
## 6. _C.cpp / _C.pyi
- 接口变化清单、兼容性结论、pyi 同步状态

## 问题清单
| # | 级别(blocking/建议) | 标准 | 位置 | 描述 | 依据 |
```
