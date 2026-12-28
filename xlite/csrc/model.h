/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_MODEL_H_
#define _XLITE_MODEL_H_

#include "runtime.h"
#include "base.h"

enum XModelRopeType {
    XMODEL_ROPE_NEOX,
    XMODEL_ROPE_GPTJ,
    XMODEL_ROPE_MAX_TYPE,
};

enum XModelScoringFuncType {
    XMODEL_SCORING_FUNC_SOFTMAX,
    XMODEL_SCORING_FUNC_SIGMOID,
    XMODEL_SCORING_FUNC_SQRTSOFTPLUS,
    XMODEL_SCORING_FUNC_MAX_TYPE,
};

// DeepSeek-V4.1 per-layer role, mirroring vllm's DeepseekV41LayerRole;
// populated by the Python adapter. Empty v41Roles ⇒ ratio-driven V4 path.
struct XV41LayerRole {
    int32_t kvSourceLayer = -1;        // -1 = none
    int32_t indexSourceLayer = -1;     // -1 = none
    bool isKvSource = false;           // writes the long-KV plane
    bool isIndexSource = false;        // writes the index-K plane
    bool isCandidateSource = false;    // candidate-prefilter publisher
    bool usesCandidateFilter = false;  // restricts top-k to the candidate blocks
    int32_t engramSlot = -1;           // -1 = not an engram layer
};

struct XModelConfig {
    // global config
    uint32_t vocabSize;
    uint32_t hiddenSize;
    uint32_t nLayers = 0;

    // attention config
    enum XModelAttnType attnType = XMODEL_ATTN_MHA;
    enum XModelRopeType ropeType = XMODEL_ROPE_NEOX;
    bool addBias = false;
    bool qkNorm = false;
    bool qkNormFull = false;
    // Qwen3.5 full-attention output gate: attn *= sigmoid(gate).
    // When true, fused mhaQKV layout is [Q | K | V | Gate].
    bool attnOutputGate = false;
    uint32_t nHeads = 0;
    uint32_t nKvHeads = 1;
    uint32_t headDim;
    uint32_t ropeHeadDim;
    uint32_t nopeHeadDim;
    uint32_t vHeadDim;
    uint32_t qLoraRank;
    uint32_t kvLoraRank;
    uint32_t blockSize;  // drop after next version, use blockSizes instead
    std::vector<uint32_t> blockSizes;
    uint32_t deepstackNumLevel = 0;
    uint64_t maxBatchedTokens;
    uint64_t maxBatch;
    uint64_t maxSeqLen;
    int numSpecTokens = -1;  // -1 = unset
    bool quantAttnWeightTrans = false;
    // Deprecated no-op: ignored (nz is auto-detected); will be removed.
    bool quantAttnWeightNz = false;
    float normEps;
    float ropeTheta;
    float softmaxScale;
    std::vector<uint32_t> mropeSection;
    bool mropeInterleaved = false;
    uint32_t indexHeadDim;
    uint32_t indexNHeads;
    uint32_t indexTopK;
    float indexSoftmaxScale;
    // Candidate pre-filtering (two-level top-k, level 1): source layers emit
    // candidate block IDs, filter layers restrict their top-k to those blocks.
    // candidateSourceLayer < 0 disables it.
    int32_t candidateSourceLayer = -1;  // -1 = none
    uint32_t candidateTopkBlocks = 0;   // 0 = disabled
    uint32_t candidateBlockSize = 0;    // block size for level-1 block-max pooling
    bool indexRopeInterleaved = false;
    std::vector<bool> indexFullMask;  // per-layer indexer mask - true: full indexer, false: shared
    std::vector<bool> indexC8Mask;    // per-runtime-layer C8 mask; empty disables C8
    std::vector<bool> sfaC8Mask;      // per-runtime-layer INT8 main KV cache
    // Native DSA-CP layout: local tokens, all attention heads, replicated KV.
    bool enableDsaCp = false;

    // linear attention config
    uint32_t linearNumKHeads = 0;
    uint32_t linearNumVHeads = 0;
    uint32_t linearKeyHeadDim = 0;
    uint32_t linearValueHeadDim = 0;
    uint32_t linearConvKernelDim = 0;
    // Hybrid (Qwen3.5): full-attention every fullAttentionInterval layers.
    uint32_t fullAttentionInterval = 4;

    // mlp
    uint32_t nDenseLayers = 0;
    uint32_t nRoutedExperts = 0;
    // EPLB redundant expert slots. totalPhysicalExperts = nRoutedExperts + numRedundantExperts.
    // 0 ⟺ non-EPLB (logical == physical, byte-equivalent to the legacy path).
    uint32_t numRedundantExperts = 0;
    uint32_t nSharedExperts = 0;
    uint32_t nExpertGroups = 1;
    uint32_t nLimitedGroups = 1;
    uint32_t nActExperts = 0;
    uint32_t intermediateSize;
    uint32_t moeIntermediateSize;
    enum XModelScoringFuncType scoringFunc = XMODEL_SCORING_FUNC_SOFTMAX;
    float routeScale = 1.0f;
    bool normTopKProb;
    bool expertsWeightTrans = false;
    // Deprecated no-op: ignored (nz is auto-detected); will be removed.
    bool expertsWeightNZ = false;
    // Deprecated no-op: ignored; will be removed.
    bool gateCaptured = true;

    // Deprecated no-op: ignored (nz is auto-detected); will be removed.
    bool mlaWuvWeightNZ = false;
    bool mlaWuktWeightNZ = false;

    // parallel config
    uint32_t defTpSize;
    uint32_t defDpSize;
    uint32_t moeEpSize;
    uint32_t moeTPSize;

    // Deprecated no-op: ignored (nz is auto-detected); will be removed.
    bool weightNZ = false;

    // ===== DeepSeek-V4 (CxA) =====
    uint32_t oGroups = 0;
    uint32_t oLoraRank = 0;
    uint32_t windowSize = 0;
    float compressRopeTheta = 10000.0f;
    uint64_t originalSeqLen = 0;
    float ropeFactor = 1.0f;
    uint32_t betaFast = 32;
    uint32_t betaSlow = 1;
    uint32_t hcMult = 0;
    uint32_t hcSinkhornIters = 0;
    float hcEps = 1e-6f;
    float swigluLimit = 0.0f;
    uint32_t nHashLayers = 0;
    std::vector<uint32_t> compressRatios;

    // DeepSeek-V4.1 per-layer roles; empty for V4 (ratio-driven path stays).
    std::vector<XV41LayerRole> v41Roles;

    // DeepSeek-V4.1 engram layer ids; empty ⇒ V4 path (ForwardLayersMhc).
    // Sole dispatch predicate for the engram path, decoupled from v41Roles.
    std::vector<uint32_t> engramLayerIds;

    std::vector<uint32_t> auxLayerIds;

    // ===== GLM-5.3-Flash (GLM5) =====
    // KDA safe_gate lower bound: gate = gateLowerBound * sigmoid(exp(A_log) * (g1 + dt_bias)).
    float gateLowerBound = 0.0f;
    // Indexer kpool compression: kpool group size (1 disables).
    uint32_t indexKpool = 1;
    bool indexKpoolCompress = false;
    // Force the current tail token into the last top-k slot; kpool indexer requires true.
    bool indexKpoolAlwaysSelectTail = true;
    // Per-layer dispatch source: layer ids using KDA linear attention / sparse MLA.
    // KDA layers resolve to XMODEL_LAYER_ATTN_LINEAR; MLA layers to XMODEL_LAYER_ATTN_FULL.
    std::vector<uint32_t> kdaLayers;
    std::vector<uint32_t> fullAttnLayers;
};

// Per-layer attention dispatch for hybrid models (empty for non-hybrid): GDN
// alternates by fullAttentionInterval; KDA derives from kdaLayers/fullAttnLayers
// (GLM-5.3-Flash), defaulting every layer to FULL. Single source of truth — XModel
// and the _C.cpp weight checks must agree on layer types.
inline std::vector<uint32_t> DeriveLayerTypes(const XModelConfig &c)
{
    std::vector<uint32_t> layerTypes;
    if (IsHybridGdn(c.attnType)) {
        if (c.fullAttentionInterval == 0) {
            throw std::invalid_argument("fullAttentionInterval must be > 0 for hybrid attention");
        }
        layerTypes.resize(c.nLayers);
        for (uint32_t i = 0; i < c.nLayers; i++) {
            layerTypes[i] = ((i + 1) % c.fullAttentionInterval == 0) ? XMODEL_LAYER_ATTN_FULL
                                                                     : XMODEL_LAYER_ATTN_LINEAR;
        }
    } else if (IsHybridKda(c.attnType)) {
        layerTypes.resize(c.nLayers, XMODEL_LAYER_ATTN_FULL);
        for (uint32_t l : c.kdaLayers) {
            if (l < c.nLayers) {
                layerTypes[l] = XMODEL_LAYER_ATTN_LINEAR;
            }
        }
        for (uint32_t l : c.fullAttnLayers) {
            if (l < c.nLayers) {
                layerTypes[l] = XMODEL_LAYER_ATTN_FULL;
            }
        }
    }
    return layerTypes;
}

struct MoEAlltoAllMeta {
    std::vector<int64_t> sendCountsData;
    std::vector<int64_t> recvCountsData;
    std::vector<int64_t> sdisplsData;
    std::vector<int64_t> rdisplsData;
    XTensor sendCounts;
    XTensor recvCounts;
    XTensor sdispls;
    XTensor rdispls;
    uint64_t totalRecvElements = 0;
    // per-source per-expert counts for reorder, pointer to device tensor (not value copy)
    XTensor *expertsCountsAllEpDevice = nullptr;
    uint32_t nRoutedExperts = 0;
};

// Payload bytes of the largest message each collective can issue, ordered {tp, dp, ep}.
// Pure arithmetic so it stays testable without loading a model: every input is a plain
// scalar, and the caller passes the token budget already rounded up to a whole number of
// TP ranks (the function does not round; unrounded tokens under-size the buffers).
//   tp: AllReduce/AllGather/ReduceScatter move hidden states: tokens*hidden*elem
//   ep: MoE dispatch sends every token to its topK experts, hence the topK factor
//   dp: all-gather packs activations + gate weights + the BIT1 routing mask, per DP rank
std::vector<int64_t> ComputeCollectiveMsgBytes(uint64_t tokens, uint64_t hiddenSize,
                                               uint64_t nRoutedExperts, uint64_t nActExperts,
                                               uint64_t moeEpSize, uint64_t defDpSize,
                                               uint64_t elemBytes);

class XModel
{
public:
    XModel(struct XModelConfig &c, uint32_t rankId);
    void Init(void);
    ~XModel(void);
    void Forward(XRuntime &rt, XTensor &input, XModelAttnMeta &attnMeta,
                 std::vector<std::vector<XTensor>> &kvCache,
                 std::vector<XTensor> &deepstackInputEmbeds, std::vector<XTensor> &freqsCis,
                 XTensor &output);
    void ForwardGetLogits(XRuntime &rt, XTensor &input, XTensor &indices, XTensor &output);
    void ForwardAndGetLogits(XRuntime &rt, XTensor &input, XModelAttnMeta &attnMeta,
                             std::vector<std::vector<XTensor>> &kvCache,
                             std::vector<XTensor> &deepstackInputEmbeds,
                             std::vector<XTensor> &freqsCis, XTensor &indices, XTensor &output);
    void ForwardWithInputsEmbeds(XRuntime &rt, XTensor &input, XModelAttnMeta &attnMeta,
                                 std::vector<std::vector<XTensor>> &kvCache,
                                 std::vector<XTensor> &deepstackInputEmbeds,
                                 std::vector<XTensor> &freqsCis, XTensor &inputIds,
                                 XTensor &output);
    void NormalizeFreqsCis(std::vector<XTensor> &freqsCis) const;
    void SetAuxOutputs(std::vector<XTensor> &aux)
    {
        _auxOutputs = aux;
    }
    void ClearAuxOutputs()
    {
        _auxOutputs.clear();
    }
    std::vector<XTensor> StealAuxOutputs()
    {
        return std::move(_auxOutputs);
    }
    void RegisterForwardHandlers(XRuntime &rt);
    size_t GetTensorPoolSize(int dbg);
    // Payload bytes of the largest message each collective can issue, ordered {tp, dp, ep}.
    [[nodiscard]] std::vector<int64_t> GetCollectiveMsgBytes() const;
    void ConfigRtCommOptimize(XRuntime &rt, size_t tokenNum)
    {
        if (_c.hcMult != 0) {
            // MHC SP uses its own token threshold; replicated and sharded dense
            // both enter the same SP loop.
            rt.enableCommOptimize = _c.defTpSize > 1 && tokenNum >= rt.mhcCommOptimizeLen;
        } else {
            rt.enableCommOptimize =
                (_c.defTpSize > 1 &&
                 (_c.enableDsaCp || tokenNum >= rt.commOptimizeLen || rt.multiTaskParallel)) ||
                (_c.defDpSize > 1 && _c.defTpSize > 1 && _c.moeEpSize > 1 && rt.enableMoEAllToAll);
        }
    }
    // SP eligibility; callers fall back to ForwardLayersMhc and disable CommOptimize.
    [[nodiscard]] bool UseMhcSp(const XRuntime &rt) const
    {
        return _c.hcMult > 0 && rt.enableCommOptimize && _c.defTpSize > 1 &&
               IsHybridKda(_c.attnType) && _c.engramLayerIds.empty() && _c.deepstackNumLevel == 0 &&
               !_c.enableDsaCp && !rt.enableMoEAllToAll && !rt.multiTaskParallel;
    }
    // whether to pad the token number to match the max tokens across DP ranks
    bool PadForDp(XRuntime &rt)
    {
        return (!rt.IsDummyRuntime() && rt.dpSize() > 1 && _c.nRoutedExperts > 0 &&
                !rt.enableMoEAllToAll);
    }

    // weights
    XTensor embed;
    XTensor norm;
    XTensor normBias;
    XTensor head;

    std::vector<XTensor> attnNorm;
    std::vector<XTensor> attnNormBias;
    std::vector<MatmulWeight> attnOut;
    std::vector<MatmulWeight> mhaQKV;
    std::vector<XTensor> mhaQKVBias;
    std::vector<XTensor> mhaQNorm;
    std::vector<XTensor> mhaQNormBias;
    std::vector<XTensor> mhaKNorm;
    std::vector<XTensor> mhaKNormBias;

    std::vector<MatmulWeight> mlaQKVA;
    std::vector<MatmulWeight> mlaQB;
    std::vector<XTensor> mlaQNorm;
    std::vector<XTensor> mlaQNormBias;
    std::vector<XTensor> mlaWUV;
    std::vector<XTensor> mlaWUKT;
    // Pure decode uses TP head shards of QB/WUV/WUKT when DSA-CP is enabled.
    // Native weight formats are retained in both prefill and decode.
    std::vector<MatmulWeight> mlaQBDecodeTp;
    std::vector<MatmulWeight> attnOutDecodeTp;
    std::vector<XTensor> mlaWUVDecodeTp;
    std::vector<XTensor> mlaWUKTDecodeTp;
    std::vector<XTensor> mlaKVNorm;
    std::vector<XTensor> mlaKVNormBias;

    std::vector<MatmulWeight> indexQB;
    std::vector<XTensor> indexKWeightsProj;
    std::vector<XTensor> indexKNorm;
    std::vector<XTensor> indexKNormBias;

    std::vector<MatmulWeight> linearInProjQKV;
    std::vector<MatmulWeight> linearInProjZ;
    std::vector<MatmulWeight> linearInProjB;
    std::vector<MatmulWeight> linearInProjA;
    std::vector<XTensor> linearConv1d;
    std::vector<XTensor> linearALog;
    std::vector<XTensor> linearDtBias;
    std::vector<XTensor> linearNorm;
    std::vector<MatmulWeight> linearOutProj;

    std::vector<XTensor> mlpNorm;
    std::vector<XTensor> mlpNormBias;
    std::vector<MatmulWeight> mlpUpGate;
    std::vector<MatmulWeight> mlpDown;
    // Materialized TP shards of replicated dense weights for the naive loop.
    std::vector<MatmulWeight> mlpUpGateSp;
    std::vector<MatmulWeight> mlpDownSp;
    // Dense MLP weights are replicated; SP skips the dense allreduce.
    bool spDenseMlpReplicated = false;

    std::vector<XTensor> moeGate;
    std::vector<XTensor> moeGateBias;
    std::vector<XTensor> moeTid2Eid;
    std::vector<MatmulWeight> moeSEUpGate;
    std::vector<MatmulWeight> moeSEDown;
    std::vector<XTensor> moeSEGate;
    std::vector<std::vector<XTensor>> moeREUpGate;
    std::vector<std::vector<XTensor>> moeREUpGateDeqScale;
    std::vector<std::vector<XTensor>> moeREDown;
    std::vector<std::vector<XTensor>> moeREDownDeqScale;
    std::vector<std::vector<XTensor>> moeREUpGateScaleBias;
    std::vector<std::vector<XTensor>> moeREDownScaleBias;
    // EPLB: per-MoE-layer logical→physical expert table [numRows, nRoutedExperts] INT32,
    // zero-captured: upstream refreshes it in place after each rearrangement so captured graphs
    // stay live without rebinding. Row t remaps through table[t % numRows] (per-row replica
    // rotation baked in). Remap is active iff the table is bound — NOT iff numRedundantExperts > 0
    // (upstream EPLB permutes experts across ranks even with zero redundancy); empty skips remap.
    std::vector<XTensor> expertReplicaRoutingTable;
    // EPLB: per-MoE-layer expert-load accumulation view [nRoutedExperts+numRedundantExperts]
    // INT32 (the upstream expert_load_view), accumulated in place by the fused gate dispatch
    // (XliteOpPermutation) gated by recordExpertLoad. Binds independently of the table.
    std::vector<XTensor> expertLoad;
    // EPLB: shared should-record flag, 1-element INT32 or INT8, read on device (graph-safe).
    XTensor recordExpertLoad;

    // ===== DeepSeek-V4 (CxA) attention weights =====
    std::vector<XTensor> attnSink;
    std::vector<MatmulWeight> attnWqA;
    std::vector<XTensor> attnWoA;
    std::vector<XTensor> attnWoB;
    std::vector<MatmulWeight> attnWKv;

    // Compressor (per-layer; empty tensor for non-compress layers)
    std::vector<XTensor> compApe;
    std::vector<XTensor> compWKv;
    std::vector<XTensor> compWGate;
    std::vector<XTensor> compNorm;

    // Indexer (per-layer; empty tensor for non-indexer layers)
    std::vector<MatmulWeight> idxWqB;
    std::vector<XTensor> idxWeightsProj;

    // Indexer's internal Compressor (per-layer; only on compress_ratio==4 layers)
    std::vector<XTensor> idxCompApe;
    std::vector<XTensor> idxCompWKv;
    std::vector<XTensor> idxCompWGate;
    std::vector<XTensor> idxCompNorm;

    // V4.1 index-K projection on is_kv_source layers.
    std::vector<XTensor> idxWK;
    std::vector<XTensor> idxKNorm;

    // V4.1 engram weights, indexed by engramLayerIds position (not layer id).
    // wkv projects lookup rows; q/k gate weights; rotation: empty = unrotated.
    std::vector<XTensor> engramWkv;
    std::vector<XTensor> engramQWeight;
    std::vector<XTensor> engramKWeight;
    XTensor engramRotation;

    // Multi-stage Hyper-Connections (per-layer)
    std::vector<XTensor> hcAttnFn;
    std::vector<XTensor> hcFfnFn;
    std::vector<XTensor> hcAttnBase;
    std::vector<XTensor> hcFfnBase;
    std::vector<XTensor> hcAttnScale;
    std::vector<XTensor> hcFfnScale;
    // MHC head (one for the whole Transformer)
    XTensor hcHeadFn;
    XTensor hcHeadBase;
    XTensor hcHeadScale;

    // ===== GLM-5.3-Flash (GLM5) attention weights =====
    // KDA linear-attention layers (q/k/v/b/f_a/f_b/g_a/g_b/wo projections; conv1d; A_log; dt_bias;
    // o_norm). Reuses attnNorm / attnOut (output proj) / mlpNorm / MoE-FFN weight slots shared by
    // all attnTypes.
    std::vector<MatmulWeight> linearInProjQ;
    std::vector<MatmulWeight> linearInProjK;
    std::vector<MatmulWeight> linearInProjV;
    // linear_in_proj_b / linear_a_log / linear_dt_bias / linear_norm / linear_out_proj reuse the
    // GDN members of the same names (attnTypes are mutually exclusive).
    std::vector<MatmulWeight> linearInProjFA;
    std::vector<MatmulWeight> linearFBProj;
    std::vector<MatmulWeight> linearInProjGA;
    std::vector<MatmulWeight> linearGBProj;
    // Per-stream causal-conv weights [localProj, K-1] over the merged native conv pool
    // [S, K-1, 3*localProj]: each call views its own [K-1, localProj] window segment via
    // pointer offset + row-pitch stride (the 1D conv is independent per channel).
    std::vector<XTensor> linearQConv1d;
    std::vector<XTensor> linearKConv1d;
    std::vector<XTensor> linearVConv1d;
    // Sparse-MLA layers reuse mlaQKVA / mlaQB / mlaWUV / mlaWUKT / mlaQNorm / mlaKVNorm slots.
    // Indexer (sparse-MLA layers): wq_b replicated; wk / weights_proj fp32; k_norm LayerNorm; kpool
    // gate+ape. index_q_b / index_k_norm / index_k_norm_bias reuse the DSA members.
    std::vector<XTensor> indexWK;
    std::vector<XTensor> indexWeightsProj;
    std::vector<XTensor> indexKpoolGate;
    std::vector<XTensor> indexKpoolApe;

    // Detect replicated dense MLP weights and set spDenseMlpReplicated.
    void DetectSpDenseMlpReplicated();

private:
    // Prefill receives a token shard; pure decode receives all batch tokens.
    // Positions, request metadata and persistent KV caches remain global.
    void ForwardAttnMLAV2DsaCp(XRuntime &rt, uint32_t layer,
                               std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
                               XTensor &hiddenState);
    [[nodiscard]] bool RunDsaCp(const XRuntime &rt) const;
    void ForwardAttnMLAV2DsaCpOutput(XRuntime &rt, uint32_t layer, XTensor &localOutput,
                                     size_t shardLen);
    void ForwardParallelEmbed(XRuntime &rt, XTensor &input, XTensor &embed, XTensor &output);
    std::tuple<XTensor &, XTensor &, XTensor &> ForwardAttnMLACommonV2(
        XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
        XTensor &hiddenState);
    void ForwardAttnIndexer(XRuntime &rt, uint32_t layer, XTensor &hiddenState, XTensor &attnNormQc,
                            XTensor &indexKCache, XTensor &freqsCis,
                            const XTensor &indexKScaleCache = XTensor());
    void ForwardAttnMLAV2(XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache,
                          XTensor &freqsCis, XTensor &hiddenState);
    // HYBRID_KDA linear-attention layer: shared MHC dispatch + weight-free mean
    // collapse head, selected by attnType == XMODEL_ATTN_HYBRID_KDA.
    void ForwardAttnLinearKda(XRuntime &rt, uint32_t layer,
                              std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
                              XTensor &hiddenState);
    // HYBRID_KDA sparse-MLA layers reuse ForwardAttnMLAV2 (the indexer dispatch is
    // selected inside it by attnType == XMODEL_ATTN_HYBRID_KDA).
    struct IndexerKpoolShardPlan {
        bool shardQueries = false;
        uint32_t rank = 0;
        uint32_t queryBegin = 0;
        uint32_t queryEnd = 0;
        uint32_t queryRows = 0;
        uint32_t capacity = 0;
    };
    struct IndexerKpoolProjections {
        XTensor *q = nullptr;
        XTensor *weights = nullptr;
        XTensor *k = nullptr;
        XTensor *gate = nullptr;
    };
    IndexerKpoolShardPlan BuildIndexerKpoolShardPlan(XRuntime &rt, uint32_t m, bool selectTopk);
    IndexerKpoolProjections ForwardIndexerKpoolProjections(XRuntime &rt, uint32_t layer,
                                                           XTensor &hiddenState,
                                                           XTensor &attnNormQc, bool selectTopk,
                                                           const IndexerKpoolShardPlan &plan);
    void ForwardIndexerKpoolTopk(XRuntime &rt, const XTensor &hiddenState, XTensor &indexKCache,
                                 const IndexerKpoolShardPlan &plan,
                                 const IndexerKpoolProjections &projections);
    void ForwardAttnIndexerKpool(XRuntime &rt, uint32_t layer, XTensor &hiddenState,
                                 XTensor &attnNormQc, std::vector<XTensor> &layerCache);
    void ForwardAttnMHA(XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache,
                        XTensor &freqsCis, XTensor &hiddenState);
    void ForwardAttnLinear(XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache,
                           XTensor &freqsCis, XTensor &hiddenState);
    // Returns {qr, q, latent}: latent = pre-rope compressor output on V4.1
    // kv-source layers, nullptr otherwise. When non-null the caller owns it.
    std::tuple<XTensor &, XTensor &, XTensor *> ForwardAttnCXACommon(XRuntime &rt, uint32_t layer,
                                                                     std::vector<XTensor> &kvCache,
                                                                     XTensor &freqsCis,
                                                                     XTensor &hiddenState);
    XTensor *ForwardAttnCXAIndexer(XRuntime &rt, uint32_t layer, XTensor &hiddenState, XTensor &qr,
                                   std::vector<XTensor> &kvCache, XTensor &freqsCis,
                                   XTensor *latent = nullptr);
    void ForwardAttnCXA(XRuntime &rt, uint32_t layer, std::vector<XTensor> &kvCache,
                        XTensor &freqsCis, XTensor &hiddenState);
    void ForwardAttn(XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache,
                     XTensor &freqsCis, XTensor &hiddenState);
    void ForwardMLP(XRuntime &rt, uint32_t layer, XTensor &hiddenState,
                    std::vector<MatmulWeight> &upGate, std::vector<MatmulWeight> &down,
                    bool withAllReduce);
    std::tuple<XTensor &, XTensor &> ForwardMoEGate(XRuntime &rt, uint32_t layer, XTensor &input);
    std::tuple<XTensor &, XTensor &, XTensor &, XTensor &, XTensor &, XTensor *, MoEAlltoAllMeta>
        ForwardMoEDispatch(XRuntime &rt, XTensor &tokenSorted, XTensor &weights, XTensor &routing,
                           enum XDtype moeReDtype, const XTensor &expertLoad = XTensor(),
                           const XTensor &recordFlag = XTensor());
    void ForwardMOECombine(XRuntime &rt, XTensor &tokenSorted, XTensor &weights, XTensor &routing,
                           XTensor &unpIdx, XTensor &expertsSorted, XTensor &expertsCounts);
    MoEAlltoAllMeta MoeComputeAlltoAllVMeta(const int32_t *tokensPerEpGroupAllEpHost,
                                            uint32_t moeEpSize, uint32_t moeTpSize,
                                            uint32_t hiddenSize, uint32_t rankId,
                                            uint32_t nRoutedExperts);
    MoEAlltoAllMeta MoeComputeReverseAlltoAllVMeta(const MoEAlltoAllMeta &meta, uint32_t moeEpSize);
    std::tuple<XTensor &, XTensor &, XTensor &, XTensor &, XTensor &, MoEAlltoAllMeta>
        ForwardMoEDispatchAllToAll(XRuntime &rt, XTensor &tokenSorted, XTensor &weights,
                                   XTensor &routing);
    void ForwardMoECombineAllToAll(XRuntime &rt, XTensor &tokenSorted, XTensor &weights,
                                   XTensor &routing, XTensor &unpIdx, XTensor &expertsSorted,
                                   XTensor &expertsCounts, const MoEAlltoAllMeta &meta);
    void ForwardMoE(XRuntime &rt, uint32_t layer, XTensor &hiddenState);
    void ForwardMoEMSD(XRuntime &rt, uint32_t layer, XTensor &expertsSorted, XTensor &counts,
                       XTensor &num, uint32_t start, uint32_t end, uint32_t outDim,
                       std::vector<XTensor> &weights, std::vector<XTensor> &deqScales,
                       std::vector<XTensor> &scaleBias, XTensor &output, bool weightNz);
    void ForwardFFN(XRuntime &rt, uint32_t layer, XTensor &hiddenState);
    void ForwardEmbedAndLayers(XRuntime &rt, XTensor &input,
                               std::vector<std::vector<XTensor>> &kvCache,
                               std::vector<XTensor> &deepstackInputEmbeds,
                               std::vector<XTensor> &freqsCis, XTensor &h);
    void ForwardLayersNaive(XRuntime &rt, XTensor &x, std::vector<std::vector<XTensor>> &kvCache,
                            std::vector<XTensor> &deepstackInputEmbeds, XTensor &freqsCis,
                            XTensor &output);
    void ForwardHcPre(XRuntime &rt, XTensor &input, XTensor &hcFn, XTensor &hcScale,
                      XTensor &hcBase, XTensor &output, XTensor &post, XTensor &comb,
                      const XTensor &preMix = XTensor(), XTensor *pre = nullptr);
    void ForwardHcPost(XRuntime &rt, XTensor &input, XTensor &post, XTensor &comb,
                       XTensor &residual, XTensor &output);
    void ForwardLayersMhc(XRuntime &rt, XTensor &x, std::vector<std::vector<XTensor>> &kvCache,
                          std::vector<XTensor> &freqsCis, XTensor &output);
    // Token-sliced MHC loop: HC on TP row slices, GEMM on the pad with AG/RS.
    void ForwardLayersMhcCommOptimize(XRuntime &rt, XTensor &xPad,
                                      std::vector<std::vector<XTensor>> &kvCache,
                                      std::vector<XTensor> &freqsCis, XTensor &output);
    // DeepSeek-V4.1 main block loop: pipelined mHC, engram gate+inject before
    // attn, hc_collapse at the end (no hc_head). Dispatched by engramLayerIds.
    void ForwardLayersMhcEngram(XRuntime &rt, XTensor &x,
                                std::vector<std::vector<XTensor>> &kvCache,
                                std::vector<XTensor> &freqsCis, XTensor &output);
    void ForwardLayersCommOptimize(XRuntime &rt, XTensor &x,
                                   std::vector<std::vector<XTensor>> &kvCache,
                                   std::vector<XTensor> &deepstackInputEmbeds, XTensor &freqsCis,
                                   XTensor &output);
    // Binds hiddenStatePad/Slice for both CommOptimize loops; caller owns the pad.
    XTensor *InitCommOptimizeBuffers(XRuntime &rt, size_t mPad, size_t &M);
    // All-gather hiddenStateSlice and copy it to output.
    void FinishCommOptimizeOutput(XRuntime &rt, XTensor &output);
    // Per-layer MHC attention dispatch shared by both MHC loops.
    void ForwardMhcAttn(XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache,
                        std::vector<XTensor> &freqsCis, XTensor &h);
    // MHC tail: mean collapse, final norm, optional SP output gather.
    void FinishMhcOutput(XRuntime &rt, XTensor &residual, XTensor &hidden, XTensor &output,
                         bool sp);
    void CheckForwardParam(XRuntime &rt, std::vector<std::vector<XTensor>> &kvCache);
    void MaybeCaptureAuxHidden(XRuntime &rt, uint32_t layer, XTensor &layerOut);
    void MaybeCaptureAuxHcMean(XRuntime &rt, XTensor &residual, uint32_t layer, uint32_t tokens);
    [[nodiscard]] bool IsAuxLayer(uint32_t layer) const;
    size_t DummyRun(int dbg = 0);
    void ForwardLinear(XRuntime &rt, uint32_t layer, XTensor &x, std::vector<MatmulWeight> &weights,
                       XTensor &out, const std::vector<XTensor> &weightBias = {});

    // V4.1 per-layer role predicates: fall back to the V4 ratio-driven values
    // when v41Roles is empty (V4 stays byte-identical); write-path ownership
    // otherwise follows the role flags.
    [[nodiscard]] bool IsV41() const;
    [[nodiscard]] bool LayerHasIndexer(uint32_t layer) const;   // TopK-select dispatch
    [[nodiscard]] bool LayerHasCompress(uint32_t layer) const;  // compressor write gate
    [[nodiscard]] uint32_t LayerOverlap(
        uint32_t layer) const;                               // 1 when 2nd (indexer) compressor runs
    [[nodiscard]] uint32_t LayerCoff(uint32_t layer) const;  // 1 + overlap

    struct XModelConfig _c;
    uint32_t _rankId;
    // Hybrid (Qwen3.5): per-layer attn type, 0=full 1=linear. Empty => non-hybrid.
    std::vector<uint32_t> _layerTypes;

    // FFN
    XTensor _gateIndices;
    XTensor _inputIds;
    std::vector<XTensor> _moeREUpGate;
    std::vector<XTensor> _moeREUpGateDeqScale;
    std::vector<XTensor> _moeREDown;
    std::vector<XTensor> _moeREDownDeqScale;
    std::vector<XTensor> _moeREUpGateScaleBias;
    std::vector<XTensor> _moeREDownScaleBias;
    bool _isSharedExpertWeightFull = false;

    // ATTN
    uint64_t _mropeMaskH;
    uint64_t _mropeMaskW;
    XTensor _sync;
    XTensor _dsaSeqPositions;  // identity table 0...topK...maxSeqLen-1
    float _dsaIndexerScale = 1.0f;

    std::vector<XTensor> _auxOutputs;
};

#endif
