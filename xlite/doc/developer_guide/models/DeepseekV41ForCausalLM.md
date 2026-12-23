# DeepseekV41ForCausalLM Forward 流程图

DeepSeek-V4.1-Flash 系列（`model_type=deepseek_v41_text`，`architectures=DeepseekV41ForCausalLM`，xlite `attnType=XMODEL_ATTN_CXA`）在 xlite C++ 侧的前向流程。与 [DeepseekV4ForCausalLM](DeepseekV4ForCausalLM.md) 共享 MHC 多流主循环 + CXA 压缩稀疏注意力 + sqrtsoftplus MoE 三大骨架，V4.1 的五条差异主线：

1. **Engram n-gram 查表注入**（`engram_layer_ids=[1,14]`）：host 侧按 token-id n-gram 哈希查巨型 int8 嵌入表，查表行经 `wkv` 投影与双基（QuaRot 旋转/original）gate 后写回残差流，见 §1.1。主循环按 `engramLayerIds` 非空分派到新入口 `ForwardLayersMhcEngram`。
2. **角色驱动 attention**（`v41_roles`，`XV41LayerRole`）：压缩 KV 与 index-K 的**写权**集中到 `kv_source_layers=[2,8,14,20]`，top-k 选路在 `index_source_layers=[2,8,14,20,24,28,32,36]`，consumer 层直接别名（alias）源层缓存平面并复用跨层携带的 topk——取代 V4 的「`ratio==4 ⇒ indexer`、`ratio!=0 ⇒ compress`」推断式。`compress_ratios` 取值变为 {0,1,2}（V4 为 {0,4,128}），且**无 ape、无 overlap、无 idxComp 二级压缩器**。
3. **Pipelined MHC**：hc_pre 的 pre 权重不再当场算出，而是从上一子块线程化传入（`preMix`：identity → attn_pre → ffn_pre → 下一层 attn），层尾以 **hc_collapse** 收束（无 hc_head、无 `hc_head_*` 权重）。
4. **部署 TP8 + DP2 = EP16**（16 卡，engram 要求 TP ∈ {1,2,4,8}，384 专家需 EP16）：dense 层通信收在 TP 组；MoE 与 engram 嵌入表按 global 组做 EP 级求和（C++ 侧分解为 AllGather/ReduceScatter(DP) + AllReduce(TP)）。
5. **w8a8 量化面收窄**：仅 `attn.wq_b`、`indexer.wq_b`、routed/shared experts 的 `w1/w2/w3` 为 INT8 动态量化；`wq_a/wkv/wo_a/wo_b`、compressor、`indexer.{wk,k_norm,weights_proj}`、`engram.wkv`、hc/gate 权重均为 **FLOAT bf16/fp32**（V4 的 attention 路径全 w8a8）。indexer 的 TopK 打分恒走 **LI-C8 int8 路径**（`index_c8_mask` 按 `is_index_source` 逐层导出，见 §2）。

生产适配器（vllm-ascend 的 `xlite.py` 的 `DeepseekV41XliteModel`）与测试路径 [tests/models/deepseek_v4_1.py](../../../tests/models/deepseek_v4_1.py) 的 `forward_xlite` 使用同一套绑定（`v41_roles` / `engram_layer_ids` / `Runtime.set_engram_inputs` / `idx_w_k` 等），本文按该测试路径描述（`forward_v2` + per-layer `freqs_cis` 列表 + `forward_get_logits`）。

**与 DeepSeek-V4 的区别**（V4 图见 [DeepseekV4ForCausalLM.md](DeepseekV4ForCausalLM.md)）：V4 的 hc_pre 为融合 `XliteOpHcAct`（pre 在核内算出并当场合并）、层尾 `hc_head`；V4.1 改为 `XliteOpHcSplitSinkhorn`（post/comb + pre 输出）+ `XliteOpHcPre`（外部 preMix 合并）两步，preMix 跨层线程化，层尾 hc_collapse 复用 HcPre 的合并数学。V4 每层 ratio≠0 都写压缩缓存、ratio==4 层有独立 idxComp 压缩器（带 ape/overlap）；V4.1 仅 4 个 kv_source 层写压缩缓存（ratio2 走 fp32 门控池化 + state 溢写、ratio1 走 bf16 旁路恒等压缩），index-K 由共享压缩 latent 经 `idxWK/idxKNorm` 投影 + `XliteOpQuantCacheC8`（int8 + fp16 scale）写入，indexer 头数 32 且 q 侧无 post-wq_b per-head RMSNorm。V4.1 MoE 无 hash 选路层（`n_hash_layers=0`）。V4.1 的长 ratio=1 行还会把 `XliteOpFlashCXA` 带进模型前向（V4 只有 standalone 入口）。checkpoint 的 `candidate_*` 两级 top-k（L20 锚定候选块）已进入 C++ 前向：L20 按块 amax 发射候选块 ID，其后的 index_source 层把 top-k 限制在候选块内（见 §2 关键点「候选预筛」）。

配置依据（取自 [tests/run.sh](../../../tests/run.sh) 的 `run_deepseek_v4_1_w8a8` / **DeepSeek-V4.1-Flash-1017-w8a8**；字段核对自 checkpoint `config.json` 与 [tests/models/deepseek_v4_1.py](../../../tests/models/deepseek_v4_1.py) 的 `ModelArgs` 默认值）：

| 变体 | run.sh 函数 / 模型 | 部署 | FFN | 关键参数 |
|------|-------------------|------|-----|----------|
| `deepseek_v41_text`（Flash） | `run_deepseek_v4_1_w8a8` / **DeepSeek-V4.1-Flash-1017-w8a8** | TP=8 + DP2 = EP16（`moe_ep_size=16, moe_tp_size=1`，16 卡，~32.3 GiB/卡） | 全 MoE + 1 shared expert | dim=5120, n_layers=40, n_heads=64, head_dim=512, rope_head_dim=64, q_lora_rank=1280, o_groups=8, o_lora_rank=1024, window_size=128, compress_ratios（层 0/1=0，层 2..19=2，层 20..39=1，另 3 个尾部幻影项，共 43 项）, index_n_heads=32, index_head_dim=128, index_topk=512, candidate_source_layer_id=20 / topk_blocks=2048 / block_size=8, kv_source_layer_ids=(2,8,14,20), index_source_layer_ids=(2,8,14,20,24,28,32,36), hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-20, engram_layer_ids=(1,14)（表 384006168/384016682 行 × 256，ngram ≤4、8 头、hash 词表 16M、压缩词表 99092）, n_routed_experts=384, n_activated_experts=6, score_func=sqrtsoftplus, route_scale=1.5, swiglu_limit=10.0, norm_topk_prob=True, n_hash_layers=0, w8a8 动态量化（收窄面，见上）, max_batch_size=1, max_seq_len=2048, vocab=129280, rope：theta=10000 / compress_rope_theta=160000 + YaRN（factor=16, beta 32/1, original_seq_len=65536）, max_position_embeddings=1048576, num_nextn_predict_layers=3（MTP 权重在，C++ 不构造） |

> 下文 shape 数值示例均为 **per-rank 视角**（TP=8 + DP2 + EP=16，取 run.sh 配置；`max_seq_len` 默认 2048——它同时决定 C++ 张量池与 kvCache 容量，TP8+DP2+EP16 下设备近满，单条正确性 harness 可用 `XLITE_MAX_SEQ_LEN` 调小以给 HCCL 工作区让内存，见 run.sh 注释）。

## 图例与记号

图例（节点形状与配色、箭头语义）统一见 [图示规范](../../conventions/diagram_conventions.md) §4，本文各节 mermaid 图内的 classDef 与规范一致。

### Shape 记号（per-rank / TP 切分后）

| 记号 | 含义 | 取值（DeepSeek-V4.1-Flash-w8a8，TP=8+DP2+EP16） |
|------|------|------|
| `T` | currTokens | 运行时（≤ 2048） |
| `M` | maxTokensDp（本 DP rank token 上界） | 运行时（dp=2 时 = T，上界 2048） |
| `mAllDp` | M·dpSize（DP AllGather 后的全量 token） | ≤ 4096 |
| `B` | batch（≤ max_batch_size） | ≤ 1 |
| `H` | hiddenSize | 5120 |
| `hcM` | hcMult（MHC 流数） | 4 |
| `hcDim` | hcM·H（MHC 残差总维，不 TP 切分） | 20480 |
| `mixHc` | hc 门控输出维 (2+hcM)·hcM | 24 |
| `hcIters` / `hcEps` | hcSinkhornIters / hcEps | 20 / 1e-6 |
| `eps` | normEps（全部 RmsNorm 与 engram gate 共用） | 1e-20 |
| `nH` | nHeads/tp | 64/8 = 8 |
| `hD` | headDim = kv_lora_rank = v_head_dim（K/V 同源单缓存，同 V4） | 512 |
| `rH` / `noH` | ropeHeadDim / nopeHeadDim（hD - rH） | 64 / 448 |
| `qLR` | qLoraRank | 1280 |
| `oG` / `oG_loc` | oGroups / oGroups÷tp | 8 / 1 |
| `oLR` | oLoraRank | 1024 |
| `win` | windowSize（SWA 滑窗宽） | 128 |
| `compR` | compress_ratios 的逐层值 | {0, 1, 2} |
| `coff` | 压缩器输出系数 = 1 + overlap（V4.1 恒无 overlap） | 1 |
| `idxNH` | indexNHeads（C++ 直接取 config 值为本 rank 头数，见 §2 关键点） | 32 |
| `idxHD` | indexHeadDim | 128 |
| `indexTopK` | 压缩段 top-k 路数 | 512 |
| `candK` / `candB` | candidateTopkBlocks / candidateBlockSize（两级 top-k 第 1 级） | 2048 / 8 |
| `IS` | moeIntermediateSize（EP 内每专家） | 2304 |
| `E` / `E_loc` | nRoutedExperts / E÷moeEpSize | 384 / 24 |
| `nA` | nActExperts | 6 |
| `nHashLayers` | hash 选路层数 | 0（V4.1 全层 topk 路由） |
| `P` | expertsSorted 行数（DP AllGather 后按本卡 24 专家分片，总 ≈ mAllDp·nA） | ≈ 4096·6 |
| `blk` | 缓存平面块大小（per-plane，per-ratio，见 §2 kvCache 表） | 见 §2 表 |
| `ngramCols` | engram n-gram 哈希列数 = (engram_max_ngram_size−1)·engram_n_heads = 3·8 | 24 |
| `engHD` | engramHeadDim（查表行宽） | 256 |
| `V` | 词表大小 | 129280 |

### 复合维度计算示例

| 表达式 | 展开 | 代入（DeepSeek-V4.1-Flash-w8a8） |
|--------|------|------|
| MHC 残差维 `hcDim = hcM·H` | 4·5120 | **20480** |
| hc 门控维 `mixHc` | (2+4)·4 | **24** |
| q 投影维 `qD = nH·hD` | 8·512 | **4096** |
| 压缩器输入 `coff·hD` | 1·512 | **512**（ratio2 的 compKv/compScore 为 FP32；ratio1 旁路 latent 为 BF16） |
| compress state 维 `2·coff·hD` | 2·1·512 | **1024**（V4 C4A 为 2048：其 coff=2） |
| indexer q 维 `idxNH·idxHD` | 32·128 | **4096** |
| indexer 打分缩放 | Q 侧 `idxHD^-0.5`（C8 折入 quant_q_c8）× weights 侧 `_dsaIndexerScale=(idxNH·idxHD)^-0.5` | **1/64** |
| engram 查表行 `ngramCols·engHD` | 24·256 | **6144** |
| engram `wkv` 输出 `(hcM+1)·H` | 5·5120 | **25600**（key `hcM·H`=20480 ++ value `H`=5120） |
| engram 表容量（L1 / L14） | 行数 × engHD | **384006168 / 384016682** 行 ≈ 98 GiB int8（TP8 后 ~12 GiB/rank，CPU 常驻） |
| 压缩 token 数 `max_seq_len/compR` | 2048/2、2048/1 | **1024 / 2048** |
| SWA 窗块数 `win/blk_swa` | 128/128 | **1** 块（存储 blk=128，环形窗口语义同 V4） |
| MoE expert `2·IS` / `IS` | 2·2304 / 2304 | **4608 / 2304** |
| o 分组输入 `nH·hD/oG_loc` / `oa = oG_loc·oLR` | 4096/1 / 1·1024 | **4096 / 1024** |
| wo_a / wo_b per-rank 权重 | [oG·oLR/tp, nH·hD/oG_loc] / [H, oG·oLR/tp] | **[1024, 4096]** / **[5120, 1024]** |

---

## 1. 顶层主循环

源码入口：[csrc/model.cpp](../../../csrc/model.cpp) 的 `Forward` → `ForwardEmbedAndLayers`。分派判据是 **`engramLayerIds` 是否非空**（[csrc/model.h](../../../csrc/model.h)）：空（V4 及一切非 V4.1 CxA 模型）恒走 `ForwardLayersMhc`（byte-identical 回归路径）；非空走 **`ForwardLayersMhcEngram`**。`v41Roles` 则只改变层内 CXA 的写/读路径（§2），与主循环分派解耦。`hcMult == 0` 的 Naive / CommOptimize 路径本系列不适用（同 V4）。

```mermaid
flowchart TB
  classDef tensor fill:#dbe9ff,stroke:#3b6ea8,color:#163a5f
  classDef op     fill:#d6f5e0,stroke:#2e8a4a,color:#155a2e
  classDef dec    fill:#ffe8a8,stroke:#b8862e,color:#5a3a00
  classDef comm   fill:#eed6ff,stroke:#7a3a9a,color:#3a1e4a

  in(["input_ids [T]"]):::tensor
  embed["ForwardParallelEmbed<br/>(每 rank 持 vocab/tp 段)"]:::op
  xpart(["x (per-rank 部分) [T, H]"]):::tensor
  are["AllReduceSum (TP 组, dense 集合通信收在 TP 组)"]:::comm
  x(["x [T,H]"]):::tensor
  concat["XliteOpConcatCol(x × hcM)"]:::op
  residual(["residual [T, hcDim]<br/>(hcM 条流, 跨层原地改写)"]):::tensor
  preinit["preMix 初始化: identity<br/>[T, hcM] FP32, slot0=1.0 (host H2D, 每步一次)"]:::op

  subgraph loop ["loop · 对每层 i = 0 .. nLayers-1 (40, 全为 MoE 层)"]
    direction TB
    engr{"i ∈ engramLayerIds?<br/>(L1 / L14)"}:::dec
    egate["§1.1: Engram gate+inject<br/>(wkv(查表行) + 双基 gate, 原地写回 residual)"]:::op
    resE(["residual (engram 注入后) [T, hcDim]"]):::tensor
    hcpreA["ForwardHcPre(residual, hcAttnFn[i], preMix=外部线程传入)<br/>XliteOpHcSplitSinkhorn(post/comb + pre 输出)<br/>+ XliteOpHcPre(按 preMix 合并)<br/>pre 输出 = attnPre (线程出)"]:::op
    hA(["h (attn hcPre 合并出) [T, H]"]):::tensor
    normA["XliteOpRmsNorm(h, attnNorm[i])"]:::op
    hN(["h (RmsNorm 后) [T, H]"]):::tensor
    attn["§2: CXA (ForwardAttnCXA)<br/>角色驱动: kv_source 写压缩平面, consumer 别名源层"]:::op
    hO(["h (attn 输出写回) [T, H]"]):::tensor
    hcpostA["ForwardHcPost<br/>按 post/comb 门原地写回 residual"]:::op
    resA(["residual (attn hcPost 后) [T, hcDim]"]):::tensor
    hcpreF["ForwardHcPre(residual, hcFfnFn[i], preMix=attnPre)<br/>pre 输出 = ffnPre (线程出)"]:::op
    hF(["h (ffn hcPre 合并出) [T, H]"]):::tensor
    normF["XliteOpRmsNorm(h, mlpNorm[i])"]:::op
    hNF(["h (RmsNorm 后) [T, H]"]):::tensor
    ffn["§3: MoE (ForwardMoEGate → ForwardMoE)<br/>sqrtsoftplus 门控 + shared expert, DP2/EP16 通信链"]:::op
    hFF(["h (ffn 输出写回) [T, H]"]):::tensor
    hcpostF["ForwardHcPost → residual"]:::op
    resF(["residual (ffn hcPost 后) [T, hcDim]<br/>(下一层入口)"]):::tensor
    swap["preMix/attnPre/ffnPre 三缓冲指针轮换<br/>(std::swap 指针, 不交换 pool 对象)"]:::op
    pm(["preMix (下一层) [T, hcM] FP32"]):::tensor
    engr -- "是 (且查表行非空)" --> egate --> resE --> hcpreA
    engr -- "否" --> hcpreA
    hcpreA --> hA --> normA --> hN --> attn --> hO --> hcpostA --> resA --> hcpreF --> hF --> normF --> hNF --> ffn --> hFF --> hcpostF --> resF --> swap
    swap -.-> pm
    pm -.->|"跨层线程化: 下一层 attn hcPre 的 preMix 输入 (= 本层 ffnPre)"| hcpreA
    hcpostF -.->|"i &lt; nLayers-1: 下一层, residual 原地续写"| engr
  end

  collapse["hc_collapse (层尾, 无 hc_head)<br/>XliteOpHcPre(residual, preMix=末层 ffnPre)<br/>(复用 HcPre 合并数学)"]:::op
  col(["collapsed [T, H]"]):::tensor
  finalnorm["XliteOpRmsNorm(collapsed, norm)"]:::op
  colN(["collapsed (final RmsNorm 后) [T, H]"]):::tensor
  lmhead["ForwardGetLogits<br/>(batch &lt; T 时先按 indices 采样行<br/>h × head, head 按 vocab/tp 切分, FP32)"]:::op
  lgt(["logits (本 rank vocab 段) [B, V/tp]"]):::tensor
  arh["AllGather (TP 组)"]:::comm
  logits(["logits [B, V] FP32"]):::tensor

  in --> embed --> xpart --> are --> x --> concat --> residual --> loop
  x -.-> preinit
  preinit -.->|"preMix 初值进入 L0 的 attn hcPre"| loop
  loop --> collapse --> col --> finalnorm --> colN --> lmhead --> lgt --> arh --> logits
```

关键点：

- **preMix 线程化**（pipelined MHC，镜像 vllm-ascend dspark/model.py 的块循环）：L0 的 attention 用 identity one-hot（slot0=1）作 preMix；每层的 ffn hc_pre 产出 `ffnPre`，指针轮换后成为下一层 attention 的 preMix；attention 的 hc_pre 产出 `attnPre` 供本层 FFN 使用。三个 [T, hcM] FP32 缓冲从池分配一次，**角色随层轮换**（`std::swap(preMix, ffnPre)` 后再 `std::swap(attnPre, ffnPre)`，交换的是 `XTensor*` 指针，不是 pool 对象——交换对象字段会打乱池 `_used` 的升地址序，使 first-fit `GetTensor` 算出回绕空隙、后续 engram 层的 kv 张量叠到活张量上）。
- **hc_pre 两种形态**（`ForwardHcPre` 按 preMix 是否为空分流）：preMix 空 = V4 融合 `XliteOpHcAct`（pre 核内算出并合并）；preMix 给定 = `XliteOpHcSplitSinkhorn`（sinkhorn 只出 post/comb + pre，公式见 [hc_act](../kernels/hc_act.md)）+ `XliteOpHcPre`（按外部 preMix 合并，镜像 vllm-ascend `npu_hc_pre_v3` 的 preMix tiling）。post/comb 仍由本层 residual 的 mixes 导出。
- **hc_collapse 无 hc_head**：循环结束后以末层 `ffnPre` 为权重对 residual 做 `Σ_h preMix[h]·residual[:,h,:]`（数学与 `XliteOpHcPre` 合并一致，直接复用），再最终 `RmsNorm` + `ForwardGetLogits`。V4.1 不绑定 `hc_head_*` 权重（[csrc/_C.cpp](../../../csrc/_C.cpp) 按 `engramLayerIds.empty()` 门控，空则走 V4 绑定路径）。
- **engram 输入面**：查表行与 token 掩码由适配器在 Forward 前经 `Runtime.set_engram_inputs` 注入（`_engramRowsVec` 按 engram 槽位索引、`_engramMask` 跨层共享，[csrc/runtime.h](../../../csrc/runtime.h)）；`ForwardTask` 上的 `engramRows/engramMask` 是 legacy 入口面，非活路径。空 rows_vec ⇒ 整个 engram 块跳过（禁用/空注入路径）。
- **DP2**：dense 集合通信（embed 尾 AllReduce、wo_b 尾 AllReduce、head 尾 AllGather、engram 查表 all_gather）都收在 **TP 组**（8 卡），DP 副本互不干扰；MoE 与 engram 嵌入表的跨卡求和走 **global 组**（16 卡），见 §1.1 / §3。
- **hc 门控前的 RmsNorm 为无权重形式**（`XliteOpRmsNorm` 权重传空，eps=`normEps`=1e-20），`hcFn/hcScale/hcBase` 为 FP32 不量化——同 V4。
- MTP / DSpark：checkpoint 带 `num_nextn_predict_layers=3` 与 `dspark_*` 字段（config.json），C++ 侧不构造、不前向（MTP 推测解码由 vllm-ascend 侧处理；compress_ratios 的 3 个尾部幻影项对应 MTP 槽位，`Init` 只校验 `size ≥ n_layers`）。
- 测试路径备忘：V4.1 是 reasoning 模型，`generate.py` 会在 prompt 尾拼接 `thinking_start`（128821）触发生成（`XLITE_V41_THINKING=0` 可换 128822），与 C++ 前向无关，见 [tests/generate.py](../../../tests/generate.py)。

### 1.1 Engram n-gram 查表注入（host 查表 + C++ wkv/gate）

Engram 在**每层 attention 的 hc_pre 之前**作用于 residual（残差流）本体：命中 n-gram 的 token 从 per-layer 巨型哈希嵌入表中取回先验表示，经门控加回残差。流程横跨 host 侧（查表）与 C++ 侧（投影 + gate + 注入），以 `set_engram_inputs` 为界。

```mermaid
flowchart TB
  classDef tensor fill:#dbe9ff,stroke:#3b6ea8,color:#163a5f
  classDef op     fill:#d6f5e0,stroke:#2e8a4a,color:#155a2e
  classDef dec    fill:#ffe8a8,stroke:#b8862e,color:#5a3a00
  classDef comm   fill:#eed6ff,stroke:#7a3a9a,color:#3a1e4a

  subgraph host ["host 侧 (适配器/测试 prepare_engram_inputs, Forward 之前)"]
    direction TB
    ids(["input_ids [T]"]):::tensor
    tokmap["token_map 压缩词表映射<br/>(129280 → 99092, tokenizer 离线构建)"]:::op
    idsM(["mapped_ids [T]<br/>(压缩词表 id)"]):::tensor
    hashst["NgramHashState<br/>位置回看 ≤ max_ngram_size(4) 个 token<br/>逐级 XOR-rolling hash → 2/3/4-gram<br/>每 (n-gram 尺寸, 头) 一个素数桶"]:::op
    hid(["hash_ids [B, L, ngramCols] int64<br/>(DEAD=-1 截断 image span)"]):::tensor
    tables(["engram 表 ×2 (L1/L14)<br/>int8 [N, 256] + F8_E8M0 scale [N, 8]<br/>(per-32-group e8m0, 2^(v-127))<br/>CPU 常驻, head-row 按 TP 分片"]):::tensor
    isel["index_select (本 rank 头列段)<br/>out-of-range id 落 0 行"]:::op
    codesT(["codes + scale (本 rank 行段)<br/>int8 [N, 256] + uint8 [N, 8]<br/>CPU 常驻"]):::tensor
    deq["反量化 (per-32-group e8m0) → bf16<br/>owned-row 掩码清零 out-of-range 行"]:::op
    rowsL(["rows (本 rank 头列段)<br/>[T, ngramCols/tp·engHD] bf16<br/>(反量化后 H2D 到 NPU)"]):::tensor
    aga["AllGather (TP 组)"]:::comm
    gathT(["gathered 头列段 ×tp<br/>[T, ngramCols/tp·engHD] × 8"]):::tensor
    catq["cat 头列 (按 TP 次序拼接)"]:::op
    rows(["rows_vec[e] [T, ngramCols·engHD] bf16<br/>(每 engram 层一张表, 行不同)"]):::tensor
    maskT(["mask [T] int32<br/>(文本 token 恒 1, 纯 input_ids 的函数)"]):::tensor
    seti["Runtime.set_engram_inputs(rows_vec, mask)"]:::op
    ids --> tokmap --> idsM --> hashst --> hid
    hid --> isel
    tables -.-> isel
    isel --> codesT --> deq --> rowsL
    rowsL --> aga --> gathT --> catq --> rows --> seti
    maskT --> seti
  end

  rtrows(["rt._engramRowsVec[slot] [T, ngramCols·engHD] bf16<br/>(set_engram_inputs 注入的 runtime 槽位, 按 engram 槽位索引)"]):::tensor
  rtmask(["rt._engramMask [T] int32 (跨层共享)"]):::tensor
  seti --> rtrows
  seti --> rtmask

  subgraph cpp ["C++ 侧 (ForwardLayersMhcEngram, engram 层内)"]
    direction TB
    res(["residual [T, hcM, H]<br/>(QuaRot 旋转基)"]):::tensor
    wkv["XliteOpMatmul(rows_vec[slot], engramWkv[slot])<br/>engramWkv [(hcM+1)·H, ngramCols·engHD] bf16<br/>= [25600, 6144] (nn.Linear 布局, kv = rows_vec @ wkv.T)"]:::op
    kv(["kv [T, (hcM+1)·H] BF16<br/>= [T, 25600]<br/>(key hcM·H = 20480 ++ value H = 5120)"]):::tensor
    unrot["XliteOpMatmul(residual 视图 [T·hcM·160, 32],<br/>engramRotation [32,32] FP32)<br/>(块对角 un-rotate, 本 checkpoint<br/>value_projection_rotated=true 恒走)"]:::op
    unr(["unRotated [T, hcM, H] (original 基)<br/>= residual @ R.T"]):::tensor
    gate["XliteOpEngramGate<br/>hidden=unRotated (original 基, gate 数学)<br/>hiddenResidual=residual (旋转基, 注入加法)<br/>qw/kw = engramQWeight/KWeight [hcM, H]<br/>out 原地写回 residual<br/>(AIV, 每 (token, branch) 一个 work item)"]:::op
    res2(["residual (更新) [T, hcM, H]"]):::tensor
    res --> unrot --> unr --> gate
    rtrows --> wkv --> kv --> gate
    rtmask --> gate
    gate --> res2
  end
```

关键点：

- **双基分离**（gate 数学的核心，详见 [engram_gate](../kernels/engram_gate.md)）：checkpoint 的 `engram_rotation_config` 为 `value_basis=quarot_global / key_and_gate_basis=original / runtime_delta_rotation=false`——残差流与 value 处于 QuaRot 全局旋转基（`optional/quarot.safetensors` 的 32×32 块对角旋转，模型级单矩阵），key 与 `q_weight·k_weight` 处于 original 基。C++ 仅对 residual 做 `@ R.T` 临时还原给 gate 数学（`engramRotation` 为 NPU 常驻的 [32,32] FP32；host 指针会触发 GM 读越界），kv 两半各自已在正确基上。`hiddenResidual` 实参恒传 residual 视图（非空），kernel 走 rotated 分支；unrotate checkpoint（`engramRotation` 空）则不旋转、两 view 同 storage。
- **gate 数学**（[csrc/kernels/engram_gate.h](../../../csrc/kernels/engram_gate.h)）：`rstd = rsqrt(mean(h²)+eps)·rsqrt(mean(key²)+eps)`，`dot = Σ(h·(qw·kw)·key)·rstd·H^-0.5`，`gate = sigmoid(copysign(sqrt(max(|dot|,1e-6)), dot))`，`mask=0` 的 token gate 置 0，`out = hResid + gate·value`。eps 取 `normEps`（1e-20）。qw·kw 预乘为 per-branch 常量、不做归一化。key 是 per-branch（kv 前 20480 按 5120 切 4 段），value 跨 branch 共享（kv 尾 5120）。
- **查表行 = 每 engram 层独立**：L1 与 L14 各有一张表（384006168 / 384016682 行，≈98 GiB int8），素数桶布局互不重叠（`EngramLayout`，每层 RNG 生成各自的 hash 乘子），`rows_vec` 按 engram 槽位（`engramLayerIds` 中的序号）索引。表 int8 + per-32-group F8_E8M0 反量化在 host 侧完成；TP8 head-row 分片后 ~12 GiB/rank，CPU `index_select` + NPU all_gather（生产适配器走 UVA 路径，同语义）。
- **量化面**：`engram.wkv` 为 FLOAT bf16（**不得**绑 deq_scale——绑定假 scale 属 dummy-scale bug 族，见测试文件 docstring）；`q_weight/k_weight` bf16；嵌入表本身 I8+F8_E8M0 在 host 反量化。w8a8 路径下 window/compress/indexer KV 均为 bf16 存储、不做 KV 量化——与官方参考（fp8/fp4 backbone，窗口 KV 无条件 act_quant 逐层钳制残差幅度）的关键分叉，见下条。
- **已知精度风险（w8a8）**：L1 的 `q·k` 权重存在极端 outlier（实测 abs_max≈44.7，L14 仅 8.5），dot 量级 ±64 经 sqrt→sigmoid 使 gate 饱和到 ~0.9997，注入近常量 value 膨胀残差流；参考实现靠 fp8/fp4 KV 逐层钳制残差幅度，w8a8 无此机制（`XLITE_DISABLE_ENGRAM` / `XLITE_SKIP_ENGRAM` 可作 A/B 探针定位）。
- 空注入路径：`rows_vec` 为空（或 `XLITE_SKIP_ENGRAM=1`）时 gate 整块跳过，`DummyRun`/池预估阶段按哨兵处理不真实解引用。

---

## 2. Attention

40 层 attention **全层同型**（CXA：q/kv 公共路径 → 角色 gated 压缩/indexer → 联合 softmax → 分组低秩输出投影），入口 [csrc/model.cpp](../../../csrc/model.cpp) 的 `ForwardAttnCXA`，按 `XV41LayerRole` 分流写/读路径。与 V4 的机制差异：**无 ape、无 overlap（coff 恒 1）、无 idxComp 二级压缩器**；ratio==1 为恒等旁路压缩（每 token 一行，无门控无 state）；ratio==2 保留 fp32 `wkv/wgate` + fp32 state 溢写。滑窗段 + 压缩段拼接联合 softmax、`attn_sink` 并入分母、K/V 同源单缓存（`kv_lora_rank = v_head_dim = head_dim = hD`）——与 V4 完全一致，见 [cxa](../kernels/cxa.md)。

`compress_ratios` 共 **43 项 = 40 个 per-layer 值 + 3 个尾部 MTP 幻影项**。逐层角色与每层状态缓存（`kvCache[layer]` 按 `index_c8_mask` 取 5 或 6 元组，`CxaCacheIndex` 定义于 [csrc/runtime.h](../../../csrc/runtime.h)；示例 shape 取 max_seq_len=2048、max_batch=1；**存储块大小 per-ratio**：indexer_k / compress_kv 为 `block_size // ratio`，state 32，swa_kv 128，`cxa_block_sizes = [8, 128, 128, 32, 128]`）：

| 层段 | compR | 角色 | 压缩段形态 | 非空缓存槽与示例 shape |
|------|------|------|------|------|
| L0–1 | 0 | 无角色（纯滑窗）；**L1 另为 engram 层** | 无压缩段（kvsize=0） | swa_kv [16, 128, 1, 512] BF16 |
| L2–19 | 2 | **L2/8/14 = kv_source ∧ index_source（own K）**；其余为 consumer | 每 2 token 一行，fp32 门控池化 + state 溢写 | 源层：indexer_k [16, 64, 1, 128] INT8 + scale [16, 64, 1, 1] FP16（第 6 槽）；compress_kv [16, 64, 1, 512]；state [64, 32, 1, 1024] FP32；swa_kv 同上。consumer：compress_kv/state 别名**源层同一 tensor**；ratio&gt;0 的 consumer index_source 层另别名源层 indexer_k，仅 swa 自持 |
| L20–39 | 1 | **L20 = kv_source ∧ index_source ∧ candidate_source**；L24/28/32/36 = consumer index_source（candidate filter）；L14 兼为 engram 层（在上一段） | 每 token 一行，bf16 恒等旁路压缩（无门控无 state） | 源层：indexer_k [16, 128, 1, 128] INT8 + scale 第 6 槽；compress_kv [16, 128, 1, 512]；swa_kv 同上。consumer：同上别名 + topk 跨层复用 |

> indexer_state 槽（平面 0）**恒空**（V4.1 无 indexer 压缩器）。`index_c8_mask = [r.is_index_source for r in v41_roles]`（适配器/测试同源导出）：index_source 层恒 C8——index-K 写路径无条件 `XliteOpQuantCacheC8`（int8 + fp16 scale），故这些层按 **6 元组**建池（`_C.cpp` 按 mask 逐层 `resize(6/5)`，`CheckForwardParam` 校验元组 arity 与 mask 一致）；非 index_source 层 5 元组，C++ 不读其第 6 槽。

同一层型的完整 forward 先给一张**三步总览图**（Step 间接口张量关系），再按调用序拆三张详图（Step 1 `ForwardAttnCXACommon` / Step 2 `ForwardAttnCXAIndexer` / Step 3 `ForwardAttnCXA` 尾段；`ForwardAttnCXACommon` 返回 `{qr, q, latent}`，latent 为压缩器**pre-rope** 输出、仅 kv_source 层非空，线程化交由 indexer 推导 index-K。详图输入张量的 label 标注其来源 Step）：

**总览 · 三步接口关系**（h 直通 Step 2 是 idxWeight 投影输入；swa_kv/compress_kv 为缓存平面，虚线表示写入）：

```mermaid
flowchart TB
  classDef tensor fill:#dbe9ff,stroke:#3b6ea8,color:#163a5f
  classDef op     fill:#d6f5e0,stroke:#2e8a4a,color:#155a2e
  classDef dec    fill:#ffe8a8,stroke:#b8862e,color:#5a3a00
  classDef comm   fill:#eed6ff,stroke:#7a3a9a,color:#3a1e4a

  h(["h [T,H] (RmsNorm 后)"]):::tensor
  step1["Step 1 · 公共路径: q/kv 投影、滑窗缓存与压缩器<br/>(ForwardAttnCXACommon, 详图见下)"]:::op
  qt(["q [T, nH, hD] → Step 3"]):::tensor
  qr(["qr [T, qLR] → Step 2 (idxQ 投影输入)"]):::tensor
  lat(["latent (pre-rope 压缩输出)<br/>仅 kv_source 层非空 → Step 2"]):::tensor
  swa(["swa_kv [16, 128, 1, hD] → Step 3"]):::tensor
  ck(["compress_kv → Step 3 (源层写, consumer 别名)"]):::tensor
  step2["Step 2 · index-K 写与 TopK 选路<br/>(ForwardAttnCXAIndexer, 仅 index_source 8 层, 详图见下)"]:::op
  tk(["topkIndices [T, indexTopK] → Step 3<br/>(本层产出或跨层 carry, !isLong 时空)"]):::tensor
  step3["Step 3 · 联合 softmax 与输出投影<br/>(ForwardAttnCXA 尾段, 详图见下)"]:::op
  hout(["hiddenState (更新) [T, H]"]):::tensor

  h --> step1
  h -- "兼作 Step 2 idxWeight 投影输入" --> step2
  step1 --> qt
  step1 --> qr
  step1 --> lat
  step1 -.-> swa
  step1 -.-> ck
  lat --> step2
  qr --> step2
  step2 --> tk
  qt --> step3
  tk --> step3
  swa --> step3
  ck --> step3
  step3 --> hout
```

**Step 1 · 公共路径：q/kv 投影、滑窗缓存与压缩器（ForwardAttnCXACommon）**

```mermaid
flowchart TB
  classDef tensor fill:#dbe9ff,stroke:#3b6ea8,color:#163a5f
  classDef op     fill:#d6f5e0,stroke:#2e8a4a,color:#155a2e
  classDef dec    fill:#ffe8a8,stroke:#b8862e,color:#5a3a00
  classDef comm   fill:#eed6ff,stroke:#7a3a9a,color:#3a1e4a

  h(["h [T,H] (RmsNorm 后)"]):::tensor

  wqa["ForwardLinear(attnWqA, bf16 不量化)"]:::op
  qr(["qr [T, qLR] (q_norm 原地, 兼供 Step 2)"]):::tensor
  wqb["ForwardLinear(mlaQB, w8a8 int8, ColumnParallel)"]:::op
  qpr(["q (pre-rope) [T, nH, hD]"]):::tensor
  qrope["XliteOpRopeComplex(每 head 末 rH 维)<br/>★V4.1 无 post-wq_b per-head Q RMSNorm (V4 有)"]:::op
  qt(["q [T, nH, hD] → Step 3"]):::tensor

  wkv["ForwardLinear(attnWKv, bf16 不量化)"]:::op
  kvt(["kv [T, hD]"]):::tensor
  kn["XliteOpRmsNorm(mlaKVNorm, hD 维, in-place)"]:::op
  kvn(["kv (RmsNorm 后) [T, hD]"]):::tensor
  krope["XliteOpRopeComplexAndCache<br/>(末 rH 维旋转 + 写 swa_kv, blk=128)"]:::op
  swa(["swa_kv [16, 128, 1, hD] BF16 → Step 3"]):::tensor

  cr{"compR?"}:::dec
  skipc["跳过压缩器 (L0/1, kvsize=0)"]:::op
  mm1r["XliteOpMatmul(h, compWKv, bf16)"]:::op
  latpre(["latent (未归一) [T, hD] BF16"]):::tensor
  rnorm1["XliteOpRmsNorm(compNorm, in-place)"]:::op
  r1rope["XliteOpRopeComplexAndCache<br/>(末 rH 维, doRotate=false)<br/>散写 compress_kv (存储 blk=128//1)"]:::op
  mm2kv["XliteOpMatmul(h, compWKv, FP32 ND)"]:::op
  ckv(["compKv [T, coff·hD=512] FP32"]):::tensor
  mm2g["XliteOpMatmul(h, compWGate, FP32 ND)"]:::op
  csc(["compScore [T, coff·hD=512] FP32"]):::tensor
  comp["XliteOpCompressor (无 ape, overlap=0)<br/>softmax 门控池化 + RMSNorm + 末 rH 维 rope<br/>写 compress_kv (blk=64) + state 溢写 (blk=32, FP32)"]:::op
  lat(["latent (pre-rope 压缩输出, 仅 is_kv_source 层非空 → Step 2)<br/>ratio1 = 归一后旁路 latent [T, hD] BF16<br/>ratio2 = weightedSum [nTotalBlocks, hD] BF16"]):::tensor
  ck(["compress_kv (源层写, consumer 别名) → Step 3"]):::tensor
  st(["state [64, 32, 1, 2·coff·hD] FP32 (仅 ratio2 源层)"]):::tensor

  h --> wqa --> qr --> wqb --> qpr --> qrope --> qt
  h --> wkv --> kvt --> kn --> kvn --> krope
  krope -.-> swa
  h --> cr
  h --> mm2g
  cr -- "0 (L0/1)" --> skipc
  skipc -.->|"latent 恒空 (非压缩层不产出)"| lat
  cr -- "1 (L20 源层)" --> mm1r
  mm1r --> latpre --> rnorm1 --> lat
  lat -- "仅 ratio1: 读 latent 散写 (不改写)" --> r1rope
  r1rope -.-> ck
  cr -- "2 (L2/8/14 源层)" --> mm2kv
  mm2kv --> ckv --> comp
  mm2g --> csc --> comp
  comp --> lat
  comp -.-> ck
  comp -.-> st
```

**Step 2 · index-K 写与 TopK 选路（ForwardAttnCXAIndexer, 仅 index_source 8 层）**

```mermaid
flowchart TB
  classDef tensor fill:#dbe9ff,stroke:#3b6ea8,color:#163a5f
  classDef op     fill:#d6f5e0,stroke:#2e8a4a,color:#155a2e
  classDef dec    fill:#ffe8a8,stroke:#b8862e,color:#5a3a00
  classDef comm   fill:#eed6ff,stroke:#7a3a9a,color:#3a1e4a

  lat(["latent (来自 Step 1, pre-rope)"]):::tensor
  qr(["qr [T, qLR] (来自 Step 1)"]):::tensor
  h(["h [T,H] (attention 入口, 同 Step 1 的输入)"]):::tensor

  ownk{"is_kv_source?<br/>(L2/8/14/20 own K:<br/>latent 线程入, 写 index-K;<br/>L24/28/32/36 consumer: 跳过写,<br/>别名源层 INDEXER-K 池)"}:::dec
  kmm["XliteOpMatmul(latent, idxWK [hD, idxHD])"]:::op
  kpre(["k (未归一) [nKRows, idxHD] BF16<br/>(nKRows: ratio2 = nTotalBlocks / ratio1 = T)"]):::tensor
  knorm["XliteOpRmsNorm(idxKNorm, in-place)"]:::op
  knr(["k (归一后) [nKRows, idxHD]"]):::tensor
  krope2["XliteOpRopeComplex (末 rH 维)<br/>压缩坐标 pos/compR, doRotate=false"]:::op
  kr(["k (rope 后) [nKRows, idxHD]"]):::tensor
  kq8["XliteOpQuantCacheC8<br/>int8 + fp16 scale 写 indexer_k (+scale 第 6 平面)"]:::op
  ik(["indexer_k cache (源层写, consumer 池级别名)"]):::tensor
  iqmm["ForwardLinear(idxWqB, w8a8 int8)"]:::op
  iqpre(["idxQ (pre-rope) [T, idxNH·idxHD]"]):::tensor
  iqrope["XliteOpRopeComplex (末 rH 维, doRotate=false)<br/>★V4.1 恒 C8: Q 不缩放, 1/√idxHD 折入量化"]:::op
  iqt(["idxQ [T, idxNH·idxHD]"]):::tensor
  wpmm["XliteOpMatmul(h, idxWeightsProj)"]:::op
  iwraw(["idxWeight (未缩放) [T, idxNH] bf16"]):::tensor
  wpmul["XliteOpMuls × _dsaIndexerScale (= 1/64)"]:::op
  iw(["idxWeight [T, idxNH] bf16"]):::tensor
  qc8["XliteOpQuantQC8 (C8 恒走)<br/>idxQ → q8 INT8 (rotateScale 折入)<br/>idxWeight → scaledWeights FP16"]:::op
  q8t(["q8 [T, idxNH·idxHD] INT8<br/>+ scaledWeights [T, idxNH] FP16"]):::tensor
  islong{"isLong? (运行时)<br/>本层 indexer_k 块表容量(块数×存储 blk) &gt; indexTopK"}:::dec
  shortp["返回 nullptr: Step 3 压缩段全量因果参与<br/>并清空跨层 topk carry (防 stale 泄漏给 consumer)"]:::op
  cand{"candidateMode?<br/>(candidateTopkBlocks&gt;0 时按 v41Roles 派生:<br/>isCandidateSource→1 / usesCandidateFilter→2)"}:::dec
  csrc["mode 1 (L20 source): 块 amax group 池化<br/>(candB=8 一组) + 因果界组 pin<br/>→ top-candK 候选块 ID (写入 cbuf)"]:::op
  cbuf(["rt._cxaCandidateBuffer 候选块 ID [T, candK]<br/>INT32 (升序, -1 pad) + candidateRelay [T, 2·candK]<br/>(跨 KV 块接力, 后续 filter 层消费)"]):::tensor
  topk["XliteOpIndexerTopK · int8 分支<br/>scores = ReLU(q8·k8), fp32 工作区<br/>按头 Σ(scaledWeights·scores)<br/>因果界内 top-indexTopK, 输出压缩坐标 (-1 = mask)<br/>★V4.1 写入 persistent _dsaTopkBuffer 并挂<br/>rt.dsaPerLayerTopk 供 consumer 层复用"]:::op
  tk(["topkIndices [T, indexTopK] INT32 → Step 3<br/>(本层产出或跨层 carry)"]):::tensor

  lat --> ownk
  ownk -- "是: 写 index-K" --> kmm
  kmm --> kpre --> knorm --> knr --> krope2 --> kr --> kq8
  kq8 -.-> ik
  kq8 --> islong
  ownk -- "否 (consumer index_source)" --> islong
  qr --> iqmm --> iqpre --> iqrope --> iqt --> qc8
  h --> wpmm --> iwraw --> wpmul --> iw --> qc8
  qc8 --> q8t --> topk
  ik --> topk
  lat --> cand
  cand -- "1 (L20)" --> csrc --> cbuf
  cbuf --> topk
  cand -- "2 (L24/28/32/36): 核内读 cbuf, 非候选块分数置 NEG_HUGE<br/>(高于 FLOAT_MIN pad, 与参考 where 语义一致)" --> topk
  cand -- "0 (V4 / 关闭)" --> topk
  topk --> tk
  islong -- "否 (块表容量 ≤ indexTopK): early return nullptr" --> shortp
  islong -- "是: 进入 idxQ / idxWeight 链" --> iqmm
  shortp -.->|"topk = 空: carry 已清空, Step 3 压缩段全量因果"| tk
```

**Step 3 · 联合 softmax 打分与输出投影（ForwardAttnCXA 尾段）**

```mermaid
flowchart TB
  classDef tensor fill:#dbe9ff,stroke:#3b6ea8,color:#163a5f
  classDef op     fill:#d6f5e0,stroke:#2e8a4a,color:#155a2e
  classDef dec    fill:#ffe8a8,stroke:#b8862e,color:#5a3a00
  classDef comm   fill:#eed6ff,stroke:#7a3a9a,color:#3a1e4a

  qt(["q [T, nH, hD] (来自 Step 1)"]):::tensor
  tk(["topkIndices [T, indexTopK] INT32<br/>(来自 Step 2 或跨层 carry)"]):::tensor
  swa(["swa_kv [16, 128, 1, hD] (来自 Step 1)"]):::tensor
  ck(["compress_kv (来自 Step 1, consumer 别名源层)"]):::tensor

  seg{"压缩段读路径?<br/>(路由优先级: dense-gather → 非 flash → flash)"}:::dec
  gather["XliteOpGatherSparseKVCache (NoPE 变体)<br/>compress_kv 按 topkIndices 聚成连续 cache<br/>(单压缩 K 通道, 走 compress 块表, SWA 段仍 paged)"]:::op
  kdense(["kDense [T, indexTopK, hD]<br/>(top-k 连续化)"]):::tensor
  cxad["XliteOpCXA · dense 分支 (isDense)<br/>无块表无 top-k mask, 压缩段钳到 indexTopK<br/>score 行宽 = swaSegWidth + ROUND_UP(indexTopK, 256) = 784<br/>(softmaxScale = 1/√hD, attnSink 并入分母)"]:::op
  cxa["XliteOpCXA · paged 分支<br/>SWA 段滑窗 causal mask 与压缩段拼接单行 softmax<br/>块表游走, topk 非空时核内 top-k mask<br/>score 行宽 = swaSegWidth + kvsize (须容纳全部压缩位置)<br/>(softmaxScale = 1/√hD, attnSink 并入分母)"]:::op
  flash["XliteOpFlashCXA (长行分发, 运行时)<br/>压缩维按 tile ≤ 8192 切块 + online softmax 合并<br/>(sparse paged only; 仅未命中 dense 时可达)<br/>ratio=1 长序列必需, V4 不触发"]:::op
  o(["o [T, nH, hD]"]):::tensor
  orope["XliteOpRopeComplex(逆向: 末 rH 维 un-rotate)"]:::op
  ou(["o (un-rotate 后) [T, nH, hD]"]):::tensor
  ogrp["View (分组重排)"]:::op
  ov(["o view [T, oG_loc, nH·hD/oG_loc]"]):::tensor
  woa["XliteOpMatmul(o, attnWoA, bf16 ND 不量化)"]:::op
  oa(["oa [T, oG_loc·oLR]"]):::tensor
  wob["XliteOpMatmul(oa, attnWoB, bf16)<br/>RowParallel → hiddenState [T,H]"]:::op
  tp{"TP &gt; 1?"}:::dec
  ar["AllReduceSum (TP 组)"]:::comm
  hout(["hiddenState (更新) [T,H]"]):::tensor

  qt --> seg
  tk -.->|"index_source 产出或 consumer 复用 carry (ratio&gt;0 非 index_source 层)"| seg
  swa --> seg
  ck --> seg
  seg -- "1 · dense-gather (优先): topk 非空 ∧ ratio&gt;0<br/>∧ qLen ≤ 6 (decode/MTP 步形) ∧ kvRaw &gt; 2·indexTopK<br/>(对齐契约 indexTopK%256 ∧ compBs%32, 见关键点)" --> gather
  gather --> kdense --> cxad --> o
  seg -- "2 · 非 flash: 其余全部<br/>(纯滑窗 kvsize=0 / 全量因果 / 带 top-k mask)" --> cxa
  cxa --> o
  seg -- "3 · flash: 未命中 dense ∧ ratio&gt;0<br/>∧ scoreRowWidth &gt; MAX_SOFTMAX_PINGPONG_LEN(10496@C220/14592@C310)" --> flash
  flash --> o
  o --> orope --> ou --> ogrp --> ov --> woa --> oa --> wob --> tp
  tp -- "TP=1: 跳过" --> hout
  tp -- "TP &gt; 1 (run.sh: TP=8)" --> ar --> hout
```

关键点：

- **角色谓词**（[csrc/model.h](../../../csrc/model.h) 的 `IsV41/LayerHasIndexer/LayerHasCompress/LayerOverlap/LayerCoff`）：`v41Roles` 为空时全部回退 V4 的 ratio 推断（`LayerHasCompress ⇔ ratio!=0`、`LayerHasIndexer ⇔ ratio==4`），V4 byte-identical；非空时写压缩平面只看 `isKvSource`（4 层），TopK 只看 `isIndexSource`（8 层），`LayerOverlap` 恒 0（coff=1）。**读路径保持 ratio 驱动**：每个 ratio&gt;0 层都读 compress_kv——consumer 层（ratio&gt;0 非源）经 host 侧 `AttnMetaV2` 的 **per-layer 行**（`block_tables_per_layer` / `slot_mapping_per_layer`）别名源层平面读压缩 KV——kvCache 元组里 consumer 层直接持源层 compress_kv 的**同一 tensor**（Python 侧别名，C++ 校验「非 kv_source reader 必须绑源层 long_kv_cache」）。INDEXER-K 池同理：consumer index_source 层别名源层写好的 indexer_k（pass 级别名，e2e harness `init_xlite_kvcache` 先建源层池、consumer 复用；C++ 写侧由 `latent == nullptr` 门控跳过）。
- **latent 线程化**：`ForwardAttnCXACommon` 返回 `{qr, q, latent}`——kv_source 层把 pre-rope 压缩输出（ratio2 的 `weightedSum` / ratio1 的旁路 latent）交给 indexer 推导 index-K（`idxWK [hD, idxHD]` + `idxKNorm` 投影 + 压缩坐标 RoPE），取代 V4 的独立 idxComp 压缩器；latent 的 rope 只发生在**缓存散写**内部（`XliteOpCompressor` / `XliteOpRopeComplexAndCache` 均不改写输入张量），故传给 indexer 的 latent 恒为 pre-rope。ratio1 旁路（「compressor-as-identity」）不是 kernel 选项：compressor 非状态路径无条件解引用 score，故用 bf16 `XliteOpMatmul` + `XliteOpRmsNorm` + 同一 scatter 写缓存三算子拼出（`compWKv` 在 ratio1 层装 bf16）。
- **恒 C8（LI-C8 Path B）**：index_source 层 `index_c8_mask` 恒 true，TopK 读路径走 int8 分支——`idxQ` 不做 1/√idxHD 缩放（rope `doRotate=false`、无 nope Muls），`XliteOpQuantQC8` 把 rotateScale 折入 Q 量化得 `q8` INT8 + `scaledWeights` FP16，`XliteOpIndexerTopK` 消费 int8 Q/K + fp32 score 工作区；index-K 写侧无条件 `XliteOpQuantCacheC8`（逐行 `scale = absmax/127`、int8 + fp16 scale 同页写，语义见 [quant_cache_c8](../kernels/quant_cache_c8.md)），镜像上游 `npu_dynamic_quant + scatter`；存储块 per-ratio（`128//ratio`）。uniform row scale 被 per-row quant scale 吸收，int8 打分与 float 仅差每 query 常数（ReLU/排序不变）。isLong 判据按**本层 per-layer 块表**的容量（块数 × 存储 blk）与 indexTopK 比较。
- **topk 跨层 carry**：index_source 层把 TopK 结果写 persistent `rt._dsaTopkBuffer` 并挂 `rt.dsaPerLayerTopk`；ratio&gt;0 的非 index_source 层（如 L3..7）直接复用最近一个 index source 的 topk 做稀疏 attention（等价参考实现 `SharedAttentionRuntime.topk_idxs` 的一槽语义）；`!isLong` 时源层返回 nullptr 且**清空 carry**（防上一段/上一步的 stale topk 泄漏给 consumer）。ratio=0 层永不读 carry。
- **候选预筛（candidate two-level top-k，第 1 级）已实现**：`candidate_source_layer=20 / candidate_topk_blocks=2048 / candidate_block_size=8` 传入 C++，`candidateTopkBlocks > 0` 时按角色派生 `candidateMode`——L20（`isCandidateSource`，mode 1）在 `XliteOpIndexerTopK` 内按参考 `select_candidate_blocks` 语义做块 amax group 池化（candB=8 一组）、pin 因果边界组、保留 top-2048 候选块 ID（升序、-1 pad）写入 persistent `rt._cxaCandidateBuffer`，跨 KV 块接力经 `candidateRelay` [T, 2·candK]（仅 source 层分配）；其后的 index_source 层（`usesCandidateFilter`，mode 2，即 L24/28/32/36）先把非候选块分数置 NEG_HUGE（高于 FLOAT_MIN pad 填充，与参考 `where(...)` 泄漏语义一致）再 topk。C++ `CheckForwardParam` 校验 `candidateSourceLayer` 角色一致。**数值上当前窗口为 no-op**：压缩长度 ≤ topk·blockSize（2048 ≤ 512·8）时因果组全 fit 预算，mode 1 走 dense 退化行（全部组入选）、mode 2 无块被屏蔽——该路径主要保证模式分派与角色校验被真实覆盖。
- **dense-gather 读路径（`useDense`，路由优先级最高）**：`ForwardAttnCXA` 尾段按 **dense-gather → 非 flash → flash** 优先级路由。`useDense` 门控：topk 非空（本层 isLong 产出或 consumer carry）∧ `ratio != 0` ∧ `indexTopK > 0` ∧ `rt._maxQueryLen ≤ XLITE_SMALL_PREFILL_THRESHOLD=6`（decode/MTP 步形）∧ 对齐契约（`indexTopK % (4·CXA_SVCK0=256) == 0`、`compBs % GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP=32 == 0`）∧ `kvRaw > 2·indexTopK`（break-even：压缩段太短则 gather 拷贝不划算，关门回退 paged）。命中时 `XliteOpGatherSparseKVCache`（NoPE 变体，单压缩 K 通道、走 compress 块表）先把 compress top-k 按 topkIndices 聚成连续的 kDense [T, indexTopK, hD]，再调 `XliteOpCXA` **dense 分支**（isDense=true）：无块表、无 top-k mask、压缩段钳到 indexTopK（kvsizeDense = ROUND_UP(512, 256) = 512），SWA 段仍走 paged 块表——decode/MTP 长上下文步把全量压缩段 paged 游走换成 512 列连续读，score 工作区行宽从 `swaSegWidth + kvsize` 降到 `swaSegWidth + 512`（272+512=784）。
- **Flash 分发进入模型前向**：压缩段 score 行宽 = `swaSegWidth + kvsize`（swaSegWidth = win+XLITE_MAX_M0+K_BLOCK_SIZE_2B = 272；kvsize 按 `maxTotalLens/compR` 无条件 ROUND_UP 到 4·CXA_SVCK0=256 的倍数——score 工作区必须容纳**全部**压缩位置（topkIndices 是对全行的索引，稀疏 QK/SV 游走不由 indexTopK 截断）。ratio=1 在长上下文下行宽超非 flash kernel 的 UB 预算（`MAX_SOFTMAX_PINGPONG_LEN`=10496@C220 / 14592@C310，issue #47，host 经 `SoftmaxPingPongLenCap(rt.hw.ubSize)` 运行期取值），超限且未命中 dense-gather 时走 `XliteOpFlashCXA` tile + online softmax（路由优先级最低；V4 无 ratio1 层不触发，故 V4 文档称 FlashCXA 仅 standalone）。
- **indexer TP 约定（绑定契约核对点）**：C++ 把 `config.index_n_heads`（32）直接用作本 rank 头数（idxQ [T, 4096]、TopK nHeads、`_dsaIndexerScale` 全量公式），**无 TP 头维 all-reduce**——同 V4 的 replicated 约定；而测试参考的 native 路径把 `indexer.wq_b/weights_proj` TP 切分到 4 头/rank 并在打分后按 tp_group all-reduce 聚合。两套约定并存：绑定侧须与 C++ 的 replicated 假设核对一致（绑全量头权重），接入生产前应显式核对。
- RoPE 按层不同（`freqs_cis` 为 per-layer 列表）：压缩层（compR≠0）用 `compress_rope_theta=160000` + YaRN（`original_seq_len=65536, rope_factor=16, beta 32/1`）；非压缩层（L0/1）用 `rope_theta=10000`、无 YaRN——同 V4。index-K 的 rope 在压缩坐标（`pos/compR`）上进行。
- **量化面**（w8a8 收窄）：仅 `wq_b`（attn 与 indexer 各自的）为 int8 + deq_scale；`wq_a/wkv/wo_a/wo_b/compWKv(ratio1)/idxWK/idxKNorm/idxWeightsProj` 均 FLOAT bf16（V4 的 attention 全 w8a8）。`attn_sink` per-head FP32 随 head 切分（本 rank 8 个）。
- 输出投影分组低秩两段同 V4：`wo_a` ColumnParallel（本 rank [1024, 4096]，ND 不走 NZ）、`wo_b` RowParallel（[5120, 1024]）；TP=8 = oG，每 rank 恰持 1 个完整组。o 的末 rH 维处于旋转域，先逆向 un-rotate 再投影（[rope_complex_and_cache](../kernels/rope_complex_and_cache.md)）。滑窗环形 buffer 语义（ring slot `start_pos % win`、oldest-first 读序）同 V4。

---

## 3. FFN

40 层 FFN **全层同型**：MoE（sqrtsoftplus + bias 门控 + 1 个共享专家，`n_shared_experts=1`，同结构 SwiGLU，`swiglu_limit=10`）。`n_dense_layers=0`，`n_hash_layers=0`（V4.1 无 hash 查表选路层、无 `tid2eid`；`gate_bias` 存在、`bias_vl` 仅 VL 路径），`ForwardFFN` 全部层直派 `ForwardMoE`。与 V4 §3 的主链（dispatch → experts → combine → shared expert → AllReduce）一致，差异集中在 **EP16 跨 DP 组的通信分解**与量化面（routed/shared experts int8，gate fp32）。入口链 `ForwardMoEGate` → `ForwardMoE`（[csrc/model.cpp](../../../csrc/model.cpp)）。

同一层型的完整 forward 一张图按调用序分 Step 展示（Step 1 `ForwardMoEGate` 门控 / Step 2 `ForwardMoE` 主链）：

```mermaid
flowchart TB
  classDef tensor fill:#dbe9ff,stroke:#3b6ea8,color:#163a5f
  classDef op     fill:#d6f5e0,stroke:#2e8a4a,color:#155a2e
  classDef dec    fill:#ffe8a8,stroke:#b8862e,color:#5a3a00
  classDef comm   fill:#eed6ff,stroke:#7a3a9a,color:#3a1e4a

  h(["h [T,H] (RmsNorm 后, View 到 [M,H])"]):::tensor

  subgraph step1 ["Step 1 · 门控：sqrtsoftplus + bias（ForwardMoEGate, 无 hash 层）"]
    direction TB
    gate["XliteOpMatmul(h, moeGate [E,H] FP32)"]:::op
    sc(["scores [M, E] FP32 (无量化)"]):::tensor
    gtop["XliteOpSqrtsoftplusHashTopK · topk 模式<br/>indices = topk(√softplus(scores) + bias, nA)<br/>bias 仅导向选路, w 取 pre-bias 原值<br/>归一化后 × routeScale (norm_topk_prob)"]:::op
    w(["weights [M,E] FP32 (top-nA 槽位非零)"]):::tensor
    r(["routing [M,E] BIT1"]):::tensor
    h --> gate --> sc --> gtop
    gtop --> w
    gtop --> r
  end

  subgraph step2 ["Step 2 · 主链：DP AllGather → dispatch → experts → combine → shared（ForwardMoE）"]
    direction TB
    dp{"DP &gt; 1?<br/>(run.sh: DP=2)"}:::dec
    qdyn["XliteOpQuantDyn (w8a8 quant-hoist 前置, per-token)<br/>h → INT8 行 + per-token scale (DP 载荷减半)"]:::op
    x8(["h8 (per-DP) [m, H] INT8 + scale [m] FP32"]):::tensor
    pkc["XliteOpConcat (pack: h8/scale/权重/路由)"]:::op
    packedT(["sendBuf (打包字节流) [totalBytes] INT8"]):::tensor
    agdp["XliteOpAllGather (DP 组)"]:::comm
    recvT(["recvBuf [totalBytes·dp] INT8"]):::tensor
    splt["XliteOpSplit (还原全 DP 输入/权重/路由张量)"]:::op
    dpag(["inputAllDp/weightsAllDp/routingAllDp [mAllDp, ·]<br/>(hoist 时另含 scaleAllDp [mAllDp];<br/>experts 计算面对全 DP token)"]):::tensor
    perm["XliteOpPermutation (非 AllToAll)<br/>按本 rank 专家段 [rank·E_loc, (rank+1)·E_loc) 排<br/>收集 INT8 行 + 散射 per-token scale"]:::op
    es(["expertsSorted [P,H] INT8<br/>(另有 expertsScale [P] FP32)"]):::tensor
    up["XliteOpGroupMatmulDeQuant (INT8 w8a8)<br/>(hoist: 直接消费 INT8 行 + scale)"]:::op
    h13(["h13 [P, 2·IS]"]):::tensor
    silu["XliteOpSiluAndMul (swigluLimit 截断上下限 10)"]:::op
    h2(["h2 [P, IS]"]):::tensor
    qdn["XliteOpQuantDyn (down 段, h2 恒 BF16 不 hoist)"]:::op
    h2q(["h2q [P, IS] INT8 + scale [P] FP32"]):::tensor
    gmd["XliteOpGroupMatmulDeQuant (INT8, down 段)"]:::op
    moeout(["out [P,H]"]):::tensor
    unp["XliteOpUnpermutation (本卡 24 专家段部分和)"]:::op
    rsT(["partial (全 DP 行部分和) [mAllDp, H]"]):::tensor
    rsdp["XliteOpReduceScatter (DP 组)"]:::comm
    rout(["routed 部分和 [T, H]<br/>(本 DP rank 收回自己 m 行的跨 DP 求和)"]):::tensor
    semm["ForwardLinear(moeSEUpGate, w8a8)<br/>共享专家 up/gate 段 (SwiGLU 同构, swigluLimit 同 10)"]:::op
    seh13(["h13 (shared) [T, 2·IS]"]):::tensor
    sesilu["XliteOpSiluAndMul (swigluLimit 同 10)"]:::op
    seh2(["h2 (shared) [T, IS]"]):::tensor
    sedn["ForwardLinear(moeSEDown, w8a8)<br/>共享专家 down 段 (输出原地覆写 h)"]:::op
    seo(["shared 输出 [T, H]"]):::tensor
    add["XliteOpAdd (routed + shared, 每 DP 组 TP 根)"]:::op
    tp{"TP &gt; 1?"}:::dec
    ar["AllReduceSum (TP 组)<br/>(汇 EP 各 rank 分片 + 一次 shared)"]:::comm
    hout(["hiddenState (更新) [T,H]"]):::tensor

    h --> qdyn --> x8
    w --> dp
    r --> dp
    x8 --> dp
    dp -- "是 (DP=2): pack → AllGather → Split" --> pkc
    pkc --> packedT --> agdp --> recvT --> splt --> dpag --> perm
    dp -- "否 (DP=1): 跳过 pack/AllGather/Split" --> perm
    perm --> es --> up --> h13 --> silu --> h2 --> qdn --> h2q --> gmd --> moeout --> unp
    unp --> rsT --> rsdp --> rout --> add
    h -.->|"shared 输入 (TP 根)"| semm
    semm --> seh13 --> sesilu --> seh2 --> sedn --> seo --> add
    add --> tp
    tp -- "TP=1: 跳过" --> hout
    tp -- "TP &gt; 1 (run.sh: TP=8)" --> ar --> hout
  end
```

关键点：

- **EP16 = global 组的通信分解**：EP 段 `E_loc=24` 按 **global rank** 划分（`init` 收 global rank，`moeTPSize=1`），专家 partial 遍布全部 16 卡；C++ 把这个 16 卡求和分解为 **AllGather(DP) → experts(mAllDp 行) → ReduceScatter(DP) → AllReduceSum(TP)**：dispatch 前 pack 三张量过 DP 组（INT8 行使载荷减半），combine 的 Unpermutation 输出全 DP 行的部分和、ReduceScatter(DP) 收回本 DP rank 的 m 行，最后 TP 组 AllReduce 汇同副本内 8 个 EP 段的分片。V4（EP=TP=8、dp=1）只有尾一条 AllReduce——这正是 V4 文档「EP 与 TP 同组」在 V4.1 的推广形态。
- **共享专家在每个 DP 组的 TP 根计算**（`rankId % tpSize == 0`，即 global rank 0 与 8）：本 DP rank 的 shared 输出在 TP AllReduce 前加进 routed 部分和，等效参考实现的 all_reduce 后加 shared——副本内只加一次。`moeSEGate` 不存在（无标量门）。
- **EPLB（MRV2 上游契约）与 AllToAll 互斥**：任一 MoE 层绑定路由表时 `Model.init` 直接拒绝 AllToAll（`XLITE_MOE_ALLTOALL`，路径未适配物理槽位表）；EPLB + DP（非 AllToAll）受支持。重映射按上游 `expert_replica_routing_table`（`[numRows, n_routed]` int32，逐行查表 `phy = table[t % numRows][L]`，副本轮转已烘焙进表）融合进三个门控 kernel；**表已绑定即激活**（零冗余的纯置换同样重映射），专家负载录制融合进 permutation 计数尾（`expert_load` 视图 + 共享 record 标志，设备端单字节读取）。**MoE AllToAll 在 TP&gt;1 时对 `hcMult != 0` 的模型禁用**（`enableMoEAllToAll && defTpSize > 1 && hcMult != 0` 直接 throw，TP=1 不受此限）：AllToAll+TP&gt;1 依赖 commOptimize 的 row-sliced 布局（`ConfigRtCommOptimize` 强制），而 MHC 模型在 `ForwardEmbedAndLayers` 恒置 `enableCommOptimize = false`，退回 naive 全 token 布局会算出垃圾结果。
- 门控语义同 V4 的非 hash 分支（[sqrtsoftplus_hash_topk](../kernels/sqrtsoftplus_hash_topk.md)）：`s0 = √softplus(scores)`，indices = topk(s0 + bias)——**bias 仅导向选路**，权重取 pre-bias 原值，归一化（norm_topk_prob）后 ×`routeScale`（1.5）；MoE AllToAll 未启用（run.sh）。
- w8a8 quant-hoist 生效条件同 V4（`moeReDtype==INT8 && hiddenSize%32==0`，5120%32=0；非 AllToAll / graph 通信）：`XliteOpQuantDyn` 前置 per-token 量化，permutation 收集 INT8 行并散射 per-token scale；up/gate 段直接 `XliteOpGroupMatmulDeQuant`（fused vs serial 由 `(expectedRows, n, k)` 收益函数分派），down 段恒段内 QuantDyn；`expertsSorted` 缓冲 [mAllDp·nA, H] 按本卡段分片。checkpoint 的 w1/w3 独立存放，绑定时合并 w13（对齐 C++ `se_up_gate/re_up_gate` 合并权重契约）。
- `swiglu_limit=10`：`up = clamp(up, -10, 10)`、`gate = clamp(gate, max=10)`（[silu_and_mul](../kernels/silu_and_mul.md)），共享专家同样启用。
