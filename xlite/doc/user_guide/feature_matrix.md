# xlite与vllm ascend的特性交互矩阵

符号说明：

- ✅ = Full compatibility
- 🟠 = Partial compatibility
- ❌ = No compatibility
- ❔ = Unknown or TBD

| 特性 | xlite full mode | xlite decode only mode |
| --- | --- | --- |
| ACLGraph Full_Decode_Only | N/A | ✅ |
| ACLGraph Piecewise | N/A | ✅ |
| Async Scheduling | ✅ | ✅ |
| Automatic Prefix Caching | ✅ | ✅ |
| Balance Scheduling | ✅ | ✅ |
| Chunked Prefill | ✅ | ✅ |
| Context Parallel | ❌ | ❌ |
| DSACP | ✅ | ✅ |
| Cpu Binding | ✅ | ✅ |
| Data Parallel | ✅ | ✅ |
| Disaggregated Prefill | ✅ | ✅ |
| Dsv4 Dsa Overlap | N/A | ✅ |
| Speculative Decoding(MTP) | ✅ | ✅ |
| Speculative Decoding(Eagle3) | ✅ | ✅ |
| Speculative Decoding(ExtractHiddenStates) | ✅ | ✅ |
| Speculative Decoding(DSpark) | ✅ | ✅ |
| Speculative Decoding(DFlash) | ✅ | ✅ |
| EPLB | ✅ | ✅ |
| EP | ✅ | ✅ |
| Flashcomm1 | N/A | ✅ |
| Fuse Muls Add | N/A | ✅ |
| KV Cache Pool | ✅ | ✅ |
| Lmhead TP | ✅ | ✅ |
| MLAPO | N/A | ✅ |
| Multimodal Inputs | ✅ | ✅ |
| Multistream Moe | N/A | ✅ |
| Npugraph Ex | N/A | ✅ |
| Shared Expert DP | ✅ | ✅ |
| Short Request First | ✅ | ✅ |
| Quantization W4A8 | ✅ | ✅ |
| Quantization W8A8 | ✅ | ✅ |
| Tensor Parallel | ✅ | ✅ |
| Weight NZ | ✅ | ✅ |

备注说明：

- KV Cache Pool/Disaggregated Prefill：kv connector仅支持非layerwise方式
- Speculative Decoding：仅支持线性因果关系的投机推理，暂不支持树形投机；draft model依赖vllm-ascend的实现
- EPLB：仅支持上游 MRV2（vllm-ascend Model Runner V2）`--enable-eplb` + `--eplb-config`（legacy V1 `eplb_config` 不支持）；要求 `n_routed_experts + num_redundant_experts` 为 8 的倍数（否则 init 拒绝），且与 `XLITE_MOE_ALLTOALL` 互斥。前端适配器已随上游 vllm-ascend [PR #26452](https://github.com/vllm-project/vllm-ascend/pull/26452) 合入，量化模型动态重排的 packed deq scale 由其在重排提交点就地回放，端到端支持完整。
- N/A: 由于xlite full mode已经接管了全部forward流程，对应特性在xlite中有相关实现，因此无需再手动开启vllm ascend的特性
