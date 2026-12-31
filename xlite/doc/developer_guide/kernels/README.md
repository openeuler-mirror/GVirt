# xlite 算子实现原理文档

本目录包含 [csrc/kernels](../../../csrc/kernels) 下所有 NPU 算子的实现原理说明文档。

每份文档包含:

- **功能概述**:算子的数学语义与用途
- **输入输出参数**:各参数的方向、Shape、Dtype 与含义
- **支持的数据类型**:实例化的 dtype 变体及对应源文件
- **实现原理**:数据流、UB 内存布局、tiling 与多 Block 并行策略、流水线同步、关键向量指令与边界处理

## 算子列表

### 基础算子

| 算子 | 文档 | 说明 |
|---|---|---|
| add | [add.md](add.md) | 逐元素矩阵加法 `z = x + y` |
| add_bias | [add_bias.md](add_bias.md) | 逐元素加 bias |
| muls | [muls.md](muls.md) | 逐元素标量乘 |
| silu_and_mul | [silu_and_mul.md](silu_and_mul.md) | SiLU 激活与门控乘融合 |
| silu_gate_mul | [sigmoid_gate_mul.md](sigmoid_gate_mul.md) | FP32 norm 与 SiLU gate 融合 |
| sigmoid_gate_mul | [sigmoid_gate_mul.md](sigmoid_gate_mul.md) | Sigmoid 门控乘融合 |
| cast | [cast.md](cast.md) | dtype 类型转换(tiling 按输出粒度 32B 对齐,防核间尾块越界) |
| softmax | [softmax.md](softmax.md) | Softmax |
| concat | [concat.md](concat.md) | 按指定维度拼接 |
| split | [split.md](split.md) | 按指定维度切分 |
| transpose_1_2 | [transpose_1_2.md](transpose_1_2.md) | 交换维度 1 与 2 |

### 归一化与量化

| 算子 | 文档 | 说明 |
|---|---|---|
| norm | [norm.md](norm.md) | RMSNorm / LayerNorm / L2Norm |
| qk_rms_norm | [qk_rms_norm.md](qk_rms_norm.md) | Q、K 联合 RMSNorm |
| rms_norm_sigmoid_gate | [rms_norm_sigmoid_gate.md](rms_norm_sigmoid_gate.md) | KDA RMSNorm+sigmoid 输出门控融合 |
| quant | [quant.md](quant.md) | 量化 |
| quant_cache_c8 | [quant_cache_c8.md](quant_cache_c8.md) | C8 缓存写入(compressor 路径):BF16 行量化 INT8 写分页 key cache + 每 slot fp16 scale |
| quant_q_c8 | [quant_q_c8.md](quant_q_c8.md) | C8 Indexer Q 量化(INT8 q8 + 融合逐行 scale 的 fp16 scaledWeights) |
| quant_dyn | [quant_dyn.md](quant_dyn.md) | 动态量化 |
| quant_dyn_mx | [quant_dyn_mx.md](quant_dyn_mx.md) | MXFP8 动态量化(每 (row, 32 元素组) e8m0 scale + fp8 e4m3 码,dav_3510 专属) |
| dequant | [dequant.md](dequant.md) | 反量化 |
| dequant_swiglu_quant | [dequant_swiglu_quant.md](dequant_swiglu_quant.md) | W8A8 MoE 反量化、BF16 SwiGLU 和动态 INT8 量化 |
| msd_merge_dequant | [msd_merge_dequant.md](msd_merge_dequant.md) | MSD 多份合并反量化 |
| unpack_activation | [unpack_activation.md](unpack_activation.md) | 激活值解包(int8) |
| beta_decay | [beta_decay.md](beta_decay.md) | beta 衰减 |

### 矩阵乘

| 算子 | 文档 | 说明 |
|---|---|---|
| matmul | [matmul.md](matmul.md) | 矩阵乘(含 int8/int4 量化变体) |
| matmul_mx_w4a8 | [matmul_mx_w4a8.md](matmul_mx_w4a8.md) | MXFP W4A8 融合矩阵乘(AIV Reg 展开 W4→W8 直写 L1 + AIC f8×f8 MmadMx,dav_3510 专属) |
| fusion_operator_matmul_dequant_pipeline | [fusion_operator_matmul_dequant_pipeline.md](fusion_operator_matmul_dequant_pipeline.md) | W8A8 matmul+dequant 跨核流水融合(AIC 算 / AIV 反量化,单 MIX kernel) |
| fused_quant_matmul_dequant | [fused_quant_matmul_dequant.md](fused_quant_matmul_dequant.md) | W8A8 三段融合(quant→matmul→dequant 单 launch,吸收上游量化) |
| fused_group_matmul_dequant | [fused_group_matmul_dequant.md](fused_group_matmul_dequant.md) | W8A8 MoE 两段融合(group_matmul→dequant 单 launch,AIC per-expert matmul + AIV 锁步反量化,收益函数门控) |
| group_matmul | [group_matmul.md](group_matmul.md) | 分组矩阵乘(MoE) |
| conv1d_and_silu_paged | [conv1d_and_silu_paged.md](conv1d_and_silu_paged.md) | 原生分页 Conv decode/prefill |

### 注意力

| 算子 | 文档 | 说明 |
|---|---|---|
| attention | [attention.md](attention.md) | Decode 注意力 |
| flash_attention | [flash_attention.md](flash_attention.md) | Flash Attention(Prefill) |
| mla_v2 | [mla_v2.md](mla_v2.md) | MLA V2 |
| flash_mla_v2 | [flash_mla_v2.md](flash_mla_v2.md) | Flash MLA V2 |
| gather_mla_v2 | [gather_mla_v2.md](gather_mla_v2.md) | DSA 大 prefill/大 batch 稀疏 gather 融合注意力(cost-model 路由) |
| mla_prepare | [mla_prepare.md](mla_prepare.md) | MLA 前处理 |
| mla_cache_c8 | [mla_cache_c8.md](mla_cache_c8.md) | SFA-C8 分组量化与缓存写入 |
| mla_prepare_c8 | [mla_prepare_c8.md](mla_prepare_c8.md) | SFA-C8 MLA 前处理 |
| gather_sparse_kv_cache | [gather_sparse_kv_cache.md](gather_sparse_kv_cache.md) | 稀疏 KV Cache 收集 |
| indexer_prepare | [indexer_prepare.md](indexer_prepare.md) | Indexer 前处理(DSA 稀疏注意力) |
| indexer_prepare_c8 | [indexer_prepare_c8.md](indexer_prepare_c8.md) | Lightning Indexer C8 K/Q 前处理(LN/RoPE/Hadamard/动态量化→INT8,GLM-5.1) |
| indexer_k_cache_c8 | [indexer_prepare_c8.md](indexer_prepare_c8.md) | Indexer C8 独立 K-cache 测试入口(indexer_prepare_c8 的 Q 禁用路径) |
| indexer_scores | [indexer_scores.md](indexer_scores.md) | Indexer 分数计算 |
| indexer_topk | [indexer_topk.md](indexer_topk.md) | Indexer TopK 选路(HYBRID_KDA kpool prefill 经 packTail 契约复用本算子) |
| indexer_expand_pool_topk | [indexer_expand_pool_topk.md](indexer_expand_pool_topk.md) | GLM TP 分片 Indexer 的本地池索引展开、因果尾与 packed top-k 布局恢复 |
| cxa | [cxa.md](cxa.md) | C4A/C128A 滑窗+压缩稀疏注意力(DeepSeek-V4) |
| flash_cxa | [flash_cxa.md](flash_cxa.md) | CXA 的 flash 在线 softmax 变体(KV-len 分 tile 合并,长 prefill/topk 行) |
| compressor | [compressor.md](compressor.md) | DeepSeek-V4 KV 压缩(overlap_transform + softmax 加权求和 + RMSNorm + RoPE + cache 写) |
| compressor_slot | [compressor_slot.md](compressor_slot.md) | 压缩 cache FLAT 写槽位派生(块表+cachedLens/qLens→slot,零片上缓冲纯标量 GM 核,PrepareAttn 设备侧替代 aclnnCompressorMetadata) |
| dsa_cp | [dsa_cp.md](dsa_cp.md) | DSA-CP 上下文并行 prefill 算子族(分片元数据 / 复制写 cache / 每 query Top-K 收集 + dense MLA) |
| dsa_cp_metadata | [dsa_cp.md](dsa_cp.md) | 全局请求元数据 → 本卡 token shard 局部元数据 |
| dsa_cp_write_kv_cache_by_slot | [dsa_cp.md](dsa_cp.md) | AllGather 复制后的新 KV 按全局 slot 写入持久 paged cache |
| dsa_cp_gather_mla | [dsa_cp.md](dsa_cp.md) | 每 query Top-K KV 收集 + dense-per-query MLA 注意力 |
| einsum_mht_hdt_mhd | [einsum_mht_hdt_mhd.md](einsum_mht_hdt_mhd.md) | 线性注意力 einsum |
| einsum_mht_htd_mhd | [einsum_mht_htd_mhd.md](einsum_mht_htd_mhd.md) | 线性注意力 einsum |
| recurrent_gated_delta_rule_paged | [recurrent_gated_delta_rule_paged.md](recurrent_gated_delta_rule_paged.md) | 原生 VK 分页 GDN decode/prefill(GLM5 safe-gate 变体同文档) |
| hc_mean_collapse | [hc_mean_collapse.md](hc_mean_collapse.md) | GLM-5.3 MHC 多流均值坍缩(fp32 累加,BF16/FP16) |
| kpool_tail_compress_and_spill | [kpool_tail_compress.md](kpool_tail_compress.md) | GLM5 kpool 压缩:tail ring 池槽折叠写 indexer cache + 新 token 尾部追加(compress+spill 双 kernel) |
| linear_att_proj | [linear_att_proj.md](linear_att_proj.md) | 线性注意力 QKV 投影(concat→matmul→split host 融合) |
| linear_att_conv_and_silu_paged | [conv1d_and_silu_paged.md](conv1d_and_silu_paged.md) | 线性注意力分页 Conv1d+SiLU decode 入口(conv1d_and_silu_paged 单 token 路径) |

### 位置编码与 embedding

| 算子 | 文档 | 说明 |
|---|---|---|
| rope_and_cache | [rope_and_cache.md](rope_and_cache.md) | RoPE + KV Cache 写入 |
| rope_complex_and_cache | [rope_complex_and_cache.md](rope_complex_and_cache.md) | 复数形式 RoPE + KV Cache 写入 |
| rope_complex | [rope_complex_and_cache.md](rope_complex_and_cache.md) | 复数 RoPE 纯计算(rope_complex_and_cache 的非 cache 入口) |
| embed_kernel | [embed_kernel.md](embed_kernel.md) | Embedding 查表 |

### TopK

| 算子 | 文档 | 说明 |
|---|---|---|
| topk | [topk.md](topk.md) | TopK 选取 |
| softmax_topk | [softmax_topk.md](softmax_topk.md) | Softmax + TopK 融合(含 EPLB 逻辑→物理查表重映射) |
| sigmoid_topk | [sigmoid_topk.md](sigmoid_topk.md) | Sigmoid + TopK 融合(含 EPLB 逻辑→物理查表重映射) |
| sqrtsoftplus_hash_topk | [sqrtsoftplus_hash_topk.md](sqrtsoftplus_hash_topk.md) | SqrtSoftplus + Hash TopK(含 EPLB 逻辑→物理查表重映射) |

### MoE 与重排

| 算子 | 文档 | 说明 |
|---|---|---|
| permutation | [permutation.md](permutation.md) | Token 按索引重排(含 EPLB expert-load 融合录制) |
| unpermutation | [unpermutation.md](unpermutation.md) | Token 逆重排 |
| reorder_moe | [reorder_moe.md](reorder_moe.md) | MoE Token 重排 |
| experts_counts_sum | [experts_counts_sum.md](experts_counts_sum.md) | 专家计数求和 |

### 通信

| 算子 | 文档 | 说明 |
|---|---|---|
| all_gather | [all_gather.md](all_gather.md) | IPC 直通 AllGather |
| all_reduce | [all_reduce.md](all_reduce.md) | IPC 直通 AllReduce |
| reduce_scatter | [reduce_scatter.md](reduce_scatter.md) | IPC 直通 ReduceScatter |
| ring_sync | [ring_sync.md](ring_sync.md) | 通信 ring 同步辅助 |

### 模型专属融合算子

| 算子 | 文档 | 说明 |
|---|---|---|
| engram_gate | [engram_gate.md](engram_gate.md) | DeepSeek-V4.1 engram post-wkv 融合 gate + 残差 inject |
| hc_act | [hc_act.md](hc_act.md) | HC 模型激活融合(preSum=1 pre sum操作 / preSum=0 写 pre) |
| hc_split_sinkhorn | [hc_act.md](hc_act.md) | HC 拆分路径(hc_act preSum=0:写 pre,pre sum 由 hc_pre 完成) |
| hc_post | [hc_post.md](hc_post.md) | HC 模型后处理融合 |
| hc_pre | [hc_pre.md](hc_pre.md) | HC pre sum操作(消费 hc_split_sinkhorn 的 pre) |
| hc_pre_fused | [hc_pre_fused.md](hc_pre_fused.md) | ForwardHcPre 全链路融合(norm+matmul+hc_act(+merge),AIC/AIV MIX 单 launch) |

### 微基准与工具

| 文档 | 说明 |
|---|---|
| [microbench.md](microbench.md) | 算子微基准套件(launch floor / 标量链 / MTE 访存 / 向量指令 / Cube matmul) |

## 目录约定

- 算子实现在 `csrc/kernels/<name>.h`(模板)或 `csrc/kernels/<name>.cpp`
- dtype 实例化在 `csrc/kernels/<name>_<dtype>.cpp`,文件名即对应支持的 dtype
- 算子正确性测试在 [tests/kernels](../../../tests/kernels)
- host 侧启动与参数封装在 `csrc/op.cpp`、`csrc/ccl.cpp`
- 算子输入张量的 shape/stride/连续性语义见 [XTensor 布局与 stride 语义](../xtensor.md)
