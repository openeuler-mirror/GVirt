/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>
#include <tuple>
#include "ascend.h"
#include "base.h"
#include "runtime.h"
#include "op.h"
#include "model.h"
#include "debug.h"

// Per-seq cached-KV token threshold for routing decode+DSA to the dense
// (sparse gather) path vs the paged path; see ForwardAttnMLAV2.
#define XLITE_MLA_DENSE_THRESHOLD 280
// Small DSA-CP batches use head TP to avoid full W^O gathering.
#define XLITE_DSA_CP_TP_TOKEN_THRESHOLD 1024
XModel::XModel(struct XModelConfig &c, uint32_t rankId) : _c(c), _rankId(rankId)
{
    // Physical slot count = logical + redundant; equals nRoutedExperts when EPLB is off.
    uint32_t totalPhysicalExperts = c.nRoutedExperts + c.numRedundantExperts;
    attnNorm.resize(c.nLayers);
    attnOut.resize(c.nLayers);
    mhaQKV.resize(c.nLayers);
    mhaQKVBias.resize(c.nLayers);
    mhaQNorm.resize(c.nLayers);
    mhaKNorm.resize(c.nLayers);
    mlaQKVA.resize(c.nLayers);
    mlaQB.resize(c.nLayers);
    if (c.enableDsaCp) {
        mlaQBDecodeTp.resize(c.nLayers);
        attnOutDecodeTp.resize(c.nLayers);
        mlaWUVDecodeTp.resize(c.nLayers);
        mlaWUKTDecodeTp.resize(c.nLayers);
    }
    mlaQNorm.resize(c.nLayers);
    mlaQNormBias.resize(c.nLayers);
    mlaWUV.resize(c.nLayers);
    mlaWUKT.resize(c.nLayers);
    mlaKVNorm.resize(c.nLayers);
    mlaKVNormBias.resize(c.nLayers);
    mlpNorm.resize(c.nLayers);
    mlpUpGate.resize(c.nDenseLayers);
    mlpDown.resize(c.nDenseLayers);
    indexQB.resize(c.nLayers);
    indexKWeightsProj.resize(c.nLayers);
    indexKNorm.resize(c.nLayers);
    indexKNormBias.resize(c.nLayers);
    linearInProjQKV.resize(c.nLayers);
    linearInProjZ.resize(c.nLayers);
    linearInProjB.resize(c.nLayers);
    linearInProjA.resize(c.nLayers);
    linearConv1d.resize(c.nLayers);
    linearALog.resize(c.nLayers);
    linearDtBias.resize(c.nLayers);
    linearNorm.resize(c.nLayers);
    linearOutProj.resize(c.nLayers);
    moeGate.resize(c.nLayers);
    moeGateBias.resize(c.nLayers);
    moeTid2Eid.resize(c.nHashLayers);
    moeSEUpGate.resize(c.nLayers);
    moeSEDown.resize(c.nLayers);
    moeSEGate.resize(c.nLayers);
    moeREUpGate.resize(c.nLayers);
    moeREUpGateDeqScale.resize(c.nLayers);
    moeREDown.resize(c.nLayers);
    moeREDownDeqScale.resize(c.nLayers);
    _moeREUpGate.resize(c.nLayers);
    _moeREUpGateDeqScale.resize(c.nLayers);
    _moeREDown.resize(c.nLayers);
    _moeREDownDeqScale.resize(c.nLayers);
    _moeREUpGateScaleBias.resize(c.nLayers);
    _moeREDownScaleBias.resize(c.nLayers);
    expertReplicaRoutingTable.resize(c.nLayers);
    expertLoad.resize(c.nLayers);
    for (uint32_t i = 0; i < c.nLayers; i++) {
        // Indexed by GLOBAL physical slot; each EP rank fills its [start, end) slice.
        moeREUpGate[i].resize(totalPhysicalExperts);
        moeREDown[i].resize(totalPhysicalExperts);
    }

    attnSink.resize(c.nLayers);
    attnWqA.resize(c.nLayers);
    attnWoA.resize(c.nLayers);
    attnWoB.resize(c.nLayers);
    attnWKv.resize(c.nLayers);
    compApe.resize(c.nLayers);
    compWKv.resize(c.nLayers);
    compWGate.resize(c.nLayers);
    compNorm.resize(c.nLayers);
    idxWqB.resize(c.nLayers);
    idxWeightsProj.resize(c.nLayers);
    idxCompApe.resize(c.nLayers);
    idxCompWKv.resize(c.nLayers);
    idxCompWGate.resize(c.nLayers);
    idxCompNorm.resize(c.nLayers);
    idxWK.resize(c.nLayers);
    idxKNorm.resize(c.nLayers);
    engramWkv.resize(c.engramLayerIds.size());
    engramQWeight.resize(c.engramLayerIds.size());
    engramKWeight.resize(c.engramLayerIds.size());
    hcAttnFn.resize(c.nLayers);
    hcFfnFn.resize(c.nLayers);
    hcAttnBase.resize(c.nLayers);
    hcFfnBase.resize(c.nLayers);
    hcAttnScale.resize(c.nLayers);
    hcFfnScale.resize(c.nLayers);

    // GLM-5.3-Flash (GLM5) per-layer attention weights (KDA + indexer); the b/a_log/dt_bias/
    // norm/wo and index_q_b/k_norm/k_norm_bias slots reuse the GDN/DSA members above.
    linearInProjQ.resize(c.nLayers);
    linearInProjK.resize(c.nLayers);
    linearInProjV.resize(c.nLayers);
    linearInProjFA.resize(c.nLayers);
    linearFBProj.resize(c.nLayers);
    linearInProjGA.resize(c.nLayers);
    linearGBProj.resize(c.nLayers);
    linearQConv1d.resize(c.nLayers);
    linearKConv1d.resize(c.nLayers);
    linearVConv1d.resize(c.nLayers);
    indexWK.resize(c.nLayers);
    indexWeightsProj.resize(c.nLayers);
    indexKpoolGate.resize(c.nLayers);
    indexKpoolApe.resize(c.nLayers);

    attnNormBias.resize(c.nLayers);
    mhaQNormBias.resize(c.nLayers);
    mhaKNormBias.resize(c.nLayers);
    mlpNormBias.resize(c.nLayers);
    moeREUpGateScaleBias.resize(c.nLayers);
    moeREDownScaleBias.resize(c.nLayers);
    for (uint32_t i = 0; i < c.nLayers; i++) {
        moeREUpGateDeqScale[i].resize(totalPhysicalExperts);
        moeREDownDeqScale[i].resize(totalPhysicalExperts);
        moeREUpGateScaleBias[i].resize(totalPhysicalExperts);
        moeREDownScaleBias[i].resize(totalPhysicalExperts);
    }

    if (IsHybridAttn(c.attnType)) {
        _layerTypes = DeriveLayerTypes(c);
    }
    if (_c.blockSizes.empty()) {
        _c.blockSizes.push_back(_c.blockSize);
    }
}

void XModel::Init(void)
{
    std::vector<uint32_t> vbitsortIndices;
    std::vector<uint64_t> weights;
    size_t size;
    bool isWeightEmpty = true;
    void *ptr;
    uint32_t totalPhysicalExperts = _c.nRoutedExperts + _c.numRedundantExperts;
    uint32_t nLocalPhysicalExperts = totalPhysicalExperts / _c.moeEpSize;
    uint32_t start = _c.moeEpSize == 1 ? 0 : _rankId / _c.moeTPSize * nLocalPhysicalExperts;
    uint32_t end = start + nLocalPhysicalExperts;

    if (_c.nDenseLayers != _c.nLayers || _c.attnType == XMODEL_ATTN_DSA ||
        _c.attnType == XMODEL_ATTN_CXA || _c.attnType == XMODEL_ATTN_HYBRID_KDA) {
        // generate the identity index table 0.1.2...max(maxSeqLen,topK)-1
        uint64_t maxSeqLen = ROUND_UP(_c.maxSeqLen, _c.blockSizes[0]);
        maxSeqLen = INIT_MIN_SEQ_POS > maxSeqLen ? INIT_MIN_SEQ_POS : maxSeqLen;
        uint64_t maxIndices = maxSeqLen > _c.nRoutedExperts ? maxSeqLen : _c.nRoutedExperts;
        vbitsortIndices.resize(maxIndices);
        size = maxIndices * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
        for (uint32_t i = 0; i < maxIndices; i++) {
            vbitsortIndices[i] = i;
        }
        CHECK_ACL(aclrtMemcpy(ptr, size, vbitsortIndices.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
        if (_c.nDenseLayers != _c.nLayers) {
            _gateIndices.Init({_c.nRoutedExperts}, INT32, ptr);
        }
        // indexer_topk consumes this arange as its sortIndices source and
        // dense-row template; DSA/CXA/HYBRID_KDA all share it.
        if (_c.attnType == XMODEL_ATTN_DSA || _c.attnType == XMODEL_ATTN_CXA ||
            _c.attnType == XMODEL_ATTN_HYBRID_KDA) {
            _dsaSeqPositions.Init({maxSeqLen}, INT32, ptr);
        }
    }

    if (!_c.sfaC8Mask.empty()) {
        if (_c.attnType != XMODEL_ATTN_DSA || _c.sfaC8Mask.size() < _c.nLayers) {
            throw std::invalid_argument("sfaC8Mask must cover every DSA runtime layer");
        }
        if (_c.enableDsaCp && std::any_of(_c.sfaC8Mask.begin(), _c.sfaC8Mask.begin() + _c.nLayers,
                                          [](bool v) { return v; })) {
            throw std::invalid_argument("SFA-C8 does not yet support DSA context parallelism");
        }
    }
    if (_c.attnType == XMODEL_ATTN_DSA || _c.attnType == XMODEL_ATTN_CXA) {
        if (!_c.indexC8Mask.empty()) {
            // Like compress_ratios, a trailing MTP-draft entry is tolerated; the
            // mask must still cover every runtime layer.
            if (_c.indexC8Mask.size() < static_cast<size_t>(_c.nLayers)) {
                throw std::invalid_argument(
                    "indexC8Mask must describe every DSA/CXA runtime layer");
            }
            if (_c.attnType == XMODEL_ATTN_DSA) {
                for (uint32_t i = 0; i < _c.nLayers; ++i) {
                    if (_c.indexC8Mask[i] && i < _c.indexFullMask.size() && !_c.indexFullMask[i]) {
                        throw std::invalid_argument("LI-C8 requires a full Indexer layer");
                    }
                }
            }
        }
    }
    if (_c.attnType == XMODEL_ATTN_DSA || _c.attnType == XMODEL_ATTN_CXA) {
        _dsaIndexerScale = 1.0f / std::sqrt(static_cast<float>(_c.indexNHeads));
        _dsaIndexerScale *= 1.0f / std::sqrt(static_cast<float>(_c.indexHeadDim));
    } else if (!_c.indexC8Mask.empty()) {
        throw std::invalid_argument("indexC8Mask requires DSA/CXA");
    }

    if (_c.attnType == XMODEL_ATTN_CXA) {
        if (_c.oGroups == 0 || _c.oLoraRank == 0) {
            throw std::invalid_argument("CxA: o_groups and o_lora_rank must be set");
        }
        if (_c.windowSize == 0) {
            throw std::invalid_argument("CxA: window_size must be set");
        }
        if (!_c.compressRatios.empty() &&
            _c.compressRatios.size() < static_cast<size_t>(_c.nLayers)) {
            throw std::invalid_argument(
                "CxA: compress_ratios size must be 0 or greater than n_layers");
        }
        if (_c.hcMult == 0) {
            throw std::invalid_argument("CxA: hc_mult must be set");
        }
    }

    size = totalPhysicalExperts * XDtypeBit(INT64) / 8;
    // EPLB binding validation: remap is active iff the table is bound (not iff
    // numRedundantExperts > 0 — upstream EPLB permutes experts even with zero redundancy).
    // The table must cover every MoE layer (a partial binding would silently leave some layers
    // routing logical ids against a permuted physical layout); recording binds independently of
    // the table but needs load views + the shared flag together.
    bool anyTable = false, anyLoad = false;
    for (uint32_t i = _c.nDenseLayers; i < _c.nLayers; i++) {
        const XTensor &table = expertReplicaRoutingTable[i];
        if (table.ptr != nullptr) {
            anyTable = true;
            if (table.dtype != INT32 || table.shape.size() != 2 ||
                table.shape[1] != _c.nRoutedExperts || table.shape[0] == 0) {
                throw std::invalid_argument(
                    std::string(__func__) +
                    ": EPLB routing table must be [numRows, n_routed_experts] "
                    "INT32, got a table with shape[1]=" +
                    std::to_string(table.shape.size() == 2 ? table.shape[1] : 0));
            }
        }
        const XTensor &load = expertLoad[i];
        if (load.ptr != nullptr) {
            anyLoad = true;
            if (load.dtype != INT32 || load.numel != totalPhysicalExperts) {
                throw std::invalid_argument(std::string(__func__) +
                                            ": EPLB expert load view must be [n_routed_experts + "
                                            "num_redundant_experts] INT32");
            }
        }
    }
    if (_c.numRedundantExperts > 0 && !anyTable) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": EPLB num_redundant_experts > 0 requires "
                                    "expert_replica_routing_table bindings for every MoE layer");
    }
    if (anyTable) {
        // The gate kernels write BIT1 routing rows at ceil(nOut/8) bytes while
        // permutation/unpermutation read them at nOut/8 stride: nOut must be a multiple of 8.
        if (totalPhysicalExperts % 8 != 0) {
            throw std::invalid_argument(std::string(__func__) +
                                        ": EPLB requires n_routed_experts + num_redundant_experts "
                                        "to be a multiple of 8");
        }
        for (uint32_t i = _c.nDenseLayers; i < _c.nLayers; i++) {
            if (expertReplicaRoutingTable[i].ptr == nullptr) {
                throw std::invalid_argument(std::string(__func__) +
                                            ": EPLB routing tables must cover every MoE layer");
            }
        }
    }
    if (anyLoad) {
        for (uint32_t i = _c.nDenseLayers; i < _c.nLayers; i++) {
            if (expertLoad[i].ptr == nullptr) {
                throw std::invalid_argument(std::string(__func__) +
                                            ": EPLB expert load views must cover every MoE layer");
            }
        }
    }
    if ((anyTable || anyLoad) && isEnvironmentVariableTrue(std::getenv("XLITE_MOE_ALLTOALL"))) {
        throw std::runtime_error("EPLB + MoE AllToAll is not yet supported");
    }
    if (recordExpertLoad.ptr != nullptr &&
        ((recordExpertLoad.dtype != INT32 && recordExpertLoad.dtype != INT8) ||
         recordExpertLoad.numel != 1)) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": EPLB record flag must be a 1-element INT32 or INT8 tensor");
    }
    if (anyLoad && recordExpertLoad.ptr == nullptr) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": EPLB expert load views require the shared record flag");
    }
    if (recordExpertLoad.ptr != nullptr && !anyLoad) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": EPLB record flag requires expert load views");
    }
    for (uint32_t i = _c.nDenseLayers; i < _c.nLayers; i++) {
        weights.resize(totalPhysicalExperts);
        CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
        for (uint32_t j = 0; j < totalPhysicalExperts; j++) {
            weights[j] = reinterpret_cast<uint64_t>(moeREUpGate[i][j].ptr);
        }
        CHECK_ACL(aclrtMemcpy(ptr, size, weights.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
        _moeREUpGate[i].Init({totalPhysicalExperts}, INT64, ptr);

        CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
        for (uint32_t j = 0; j < totalPhysicalExperts; j++) {
            weights[j] = reinterpret_cast<uint64_t>(moeREDown[i][j].ptr);
        }
        CHECK_ACL(aclrtMemcpy(ptr, size, weights.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
        _moeREDown[i].Init({totalPhysicalExperts}, INT64, ptr);

        isWeightEmpty = true;
        for (uint32_t j = 0; j < totalPhysicalExperts; j++) {
            if (j >= start && j < end) {
                weights[j] = reinterpret_cast<uint64_t>(moeREUpGateDeqScale[i][j].ptr);
                if (weights[j] != 0) {
                    isWeightEmpty = false;
                }
            } else {
                weights[j] = 0;
            }
        }
        if (!isWeightEmpty) {
            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            CHECK_ACL(aclrtMemcpy(ptr, size, weights.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
            _moeREUpGateDeqScale[i].Init({totalPhysicalExperts}, INT64, ptr);
        }

        isWeightEmpty = true;
        for (uint32_t j = 0; j < totalPhysicalExperts; j++) {
            if (j >= start && j < end) {
                weights[j] = reinterpret_cast<uint64_t>(moeREDownDeqScale[i][j].ptr);
                if (weights[j] != 0) {
                    isWeightEmpty = false;
                }
            } else {
                weights[j] = 0;
            }
        }

        if (!isWeightEmpty) {
            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            CHECK_ACL(aclrtMemcpy(ptr, size, weights.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
            _moeREDownDeqScale[i].Init({totalPhysicalExperts}, INT64, ptr);
        }

        // MSD W4A8 is auto-detected from weight dtype (INT4) and scale_bias presence.
        // When weights are INT4-packed and scale_bias tensors are bound, build the
        // scale_bias pointer arrays for the merge_dequant kernel.
        if (moeREUpGate[i][start].dtype == INT4 && moeREUpGateScaleBias[i][start].ptr != nullptr) {
            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            for (uint32_t j = 0; j < totalPhysicalExperts; j++) {
                if (j >= start && j < end) {
                    weights[j] = reinterpret_cast<uint64_t>(moeREUpGateScaleBias[i][j].ptr);
                } else {
                    weights[j] = 0;
                }
            }
            CHECK_ACL(aclrtMemcpy(ptr, size, weights.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
            _moeREUpGateScaleBias[i].Init({totalPhysicalExperts}, INT64, ptr);

            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            for (uint32_t j = 0; j < totalPhysicalExperts; j++) {
                if (j >= start && j < end) {
                    weights[j] = reinterpret_cast<uint64_t>(moeREDownScaleBias[i][j].ptr);
                } else {
                    weights[j] = 0;
                }
            }
            CHECK_ACL(aclrtMemcpy(ptr, size, weights.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
            _moeREDownScaleBias[i].Init({totalPhysicalExperts}, INT64, ptr);
        }
    }

    // One int32 slot per vector core: the MIX kernels' ring-sync index
    // (blockIdx * 2 + subBlockIdx with block_dim = aicNum) tops out at vector_core_cnt - 1.
    int32_t devid = 0;
    int64_t aivMaxNum = 0;
    CHECK_ACL(aclrtGetDevice(&devid));
    CHECK_ACL(aclGetDeviceCapability(devid, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aivMaxNum));
    size = DIV_ROUND_UP(aivMaxNum * XDtypeBit(INT32), 8);
    CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemset(ptr, size, 0, size));
    _sync.Init({static_cast<size_t>(aivMaxNum)}, INT32, ptr);

    _mropeMaskH = 0;
    _mropeMaskW = 0;
    uint32_t mropeSectionH = _c.mropeSection.size() > 1 ? _c.mropeSection[1] : 0;
    uint32_t mropeSectionW = _c.mropeSection.size() > 2 ? _c.mropeSection[2] : 0;
    if (_c.mropeInterleaved) {
        for (uint32_t i = 1; i < mropeSectionH * 3; i += 3) {
            _mropeMaskH |= 1ULL << i;
        }
        for (uint32_t i = 2; i < mropeSectionW * 3; i += 3) {
            _mropeMaskW |= 1ULL << i;
        }
    } else {
        uint32_t sectionStartH = !_c.mropeSection.empty() ? _c.mropeSection[0] : 0;
        uint32_t sectionStartW = sectionStartH + mropeSectionH;
        for (uint32_t i = sectionStartH; i < sectionStartW; i++) {
            _mropeMaskH |= 1ULL << i;
        }
        for (uint32_t i = sectionStartW; i < sectionStartW + mropeSectionW; i++) {
            _mropeMaskW |= 1ULL << i;
        }
    }

    if (_c.nDenseLayers < _c.nLayers && _c.nSharedExperts != 0 &&
        !moeSEUpGate[_c.nDenseLayers].weight.shape.empty() &&
        !moeSEDown[_c.nDenseLayers].weight.shape.empty()) {
        if (_c.quantAttnWeightTrans) {
            _isSharedExpertWeightFull =
                moeSEUpGate[_c.nDenseLayers].weight.shape.size() >= 2 &&
                moeSEUpGate[_c.nDenseLayers].weight.shape[1] == _c.moeIntermediateSize * 2 &&
                moeSEDown[_c.nDenseLayers].weight.shape[0] == _c.moeIntermediateSize;
        } else {
            _isSharedExpertWeightFull =
                moeSEDown[_c.nDenseLayers].weight.shape.size() >= 2 &&
                moeSEUpGate[_c.nDenseLayers].weight.shape[0] == _c.moeIntermediateSize * 2 &&
                moeSEDown[_c.nDenseLayers].weight.shape[1] == _c.moeIntermediateSize;
        }
    }
}

XModel::~XModel(void)
{
    auto freeAllocated = [](void *ptr) {
        if (ptr != nullptr) {
            (void)aclrtFree(ptr);
        }
    };
    if (_gateIndices.ptr != nullptr) {
        freeAllocated(_gateIndices.ptr);
        // both views wrap the same identity-index allocation; free it exactly once
        _dsaSeqPositions.ptr = nullptr;
    }
    freeAllocated(_dsaSeqPositions.ptr);
    for (uint32_t i = _c.nDenseLayers; i < _c.nLayers; i++) {
        freeAllocated(_moeREUpGate[i].ptr);
        freeAllocated(_moeREUpGateDeqScale[i].ptr);
        freeAllocated(_moeREDown[i].ptr);
        freeAllocated(_moeREDownDeqScale[i].ptr);
        freeAllocated(_moeREUpGateScaleBias[i].ptr);
        freeAllocated(_moeREDownScaleBias[i].ptr);
    }
    freeAllocated(_sync.ptr);
}

static void DispatchAllReduceSum(XRuntime &rt, XTensor &t, enum commType type, DebugSrcLoc loc)
{
    uint32_t arM = 0;
    bool inGraph = rt.AllReduceSumInGraphActive(type) &&
                   rt.AllReduceSumInGraphMatch(type, t.dtype, t.numel, &arM);
    if (inGraph) {
        rt.AllReduceSumInGraph(t.ptr, t.ptr, arM, static_cast<int>(XDtype2HcclDtype(t.dtype)),
                               type);
    } else {
        XliteOpAllReduceSum(rt, t, t, type, false, loc);
    }
}

void XModel::ForwardParallelEmbed(XRuntime &rt, XTensor &input, XTensor &embed, XTensor &output)
{
    uint32_t vocabPerTp = DIV_ROUND_UP(_c.vocabSize, _c.defTpSize);
    uint32_t id = _rankId % _c.defTpSize;
    uint32_t start = id * vocabPerTp;
    uint32_t end = start + vocabPerTp;

    XliteOpEmbed(rt, input, embed, start, end, output);
    if (_c.defTpSize > 1) {
        DispatchAllReduceSum(rt, output, TP, DBG_LOC);
    }
}

// TODO: optimize XTensor allocation and release order
void XModel::ForwardLinear(XRuntime &rt, uint32_t layer, XTensor &x,
                           std::vector<MatmulWeight> &weights, XTensor &out,
                           const std::vector<XTensor> &weightBias)
{
    MatmulWeight &w = weights[layer];
    enum QuantType quantType = w.GetQuantType();
    bool isTransposed = false;

    if (quantType == NO_QUANT) {
        if (layer < weightBias.size()) {
            XliteOpMatmul(rt, x, w.weight, out, weightBias[layer]);
        } else {
            XliteOpMatmul(rt, x, w.weight, out);
        }
        return;
    }

    isTransposed = _c.quantAttnWeightTrans;

    XTensor &xQuanted = rt.GetTensor(x.shape, INT8, DBG_LOC);
    if (quantType == DYNAMIC_QUANT) {
        // quant(x) -> xQuanted, perChannelScale
        XTensor &scale = rt.GetTensor({x.shape[0]}, FP32, DBG_LOC);
        XliteOpQuantDyn(rt, x, scale, xQuanted);
        // matmulDequant(xQuanted, weight, quantBias, deqScale, perChannelScale) -> out
        XliteOpMatmulDeQuant(rt, xQuanted, w.weight, out, w.quantBias, w.deqScale, isTransposed,
                             scale);
        rt.PutTensor(scale);
    } else {
        // quant(x) -> xQuanted
        XliteOpQuant(rt, x, w.inputScale, w.inputOffset, xQuanted);
        // matmul(xQuanted, weight, quantBias, deqScale) -> outQuanted
        XliteOpMatmulDeQuant(rt, xQuanted, w.weight, out, w.quantBias, w.deqScale, isTransposed);
    }
    rt.PutTensor(xQuanted);
}

void XModel::ForwardAttnIndexer(XRuntime &rt, uint32_t layer, XTensor &hiddenState,
                                XTensor &attnNormQc, XTensor &indexKCache, XTensor &freqsCis,
                                const XTensor &indexKScaleCache)
{
    // TODO not interleaved case
    if (!_c.indexRopeInterleaved) {
        throw std::runtime_error(std::string(__func__) + ": TODO");
    }

    XTensor &kw = rt.GetTensor({hiddenState.shape[0], _c.indexHeadDim + _c.indexNHeads},
                               hiddenState.dtype, DBG_LOC);
    XliteOpMatmul(rt, hiddenState, indexKWeightsProj[layer], kw);

    const uint32_t maxNumBlocks = rt._attnBlockTables[0].shape[1];
    // only use sparse attention when the sequence length is long enough
    bool isLong = maxNumBlocks * _c.blockSizes[0] > _c.indexTopK;
    const bool c8 = !_c.indexC8Mask.empty() && _c.indexC8Mask[layer];
    XTensor *qPtr = nullptr;
    XTensor *q8 = nullptr;
    XTensor *qScale = nullptr;
    XTensor *scaledWeights = nullptr;
    if (isLong) {
        qPtr = &rt.GetTensor({hiddenState.shape[0], _c.indexNHeads * _c.indexHeadDim},
                             hiddenState.dtype, DBG_LOC);
        ForwardLinear(rt, layer, attnNormQc, indexQB, *qPtr);
        if (c8) {
            q8 = &rt.GetTensor(qPtr->shape, INT8, DBG_LOC);
            qScale = &rt.GetTensor({hiddenState.shape[0], _c.indexNHeads}, FP16, DBG_LOC);
            scaledWeights =
                &rt.GetTensor(qScale->shape, FP16,
                              DBG_LOC);  // Fold Q dequantization scales into head weights for C8.
        }
    }
    XliteOpIndexerPrepare(rt, kw, indexKNorm[layer], indexKNormBias[layer], freqsCis,
                          rt._attnPosition, _c.indexHeadDim, _c.indexNHeads, _c.ropeHeadDim,
                          _c.blockSizes[0], indexKCache, rt._attnSlotMapping[0], _c.normEps,
                          qPtr == nullptr ? XTensor() : *qPtr, _dsaIndexerScale, _c.indexTopK,
                          isLong, 1, indexKScaleCache, q8 == nullptr ? XTensor() : *q8,
                          qScale == nullptr ? XTensor() : *qScale,
                          scaledWeights == nullptr ? XTensor() : *scaledWeights);

    if (!isLong) {
        rt.PutTensor(kw);
        rt.dsaPerLayerTopk = nullptr;
        return;
    }

    XTensor &scores =
        rt.GetTensor({2 * rt.aicNum * MAX_INDEXER_Q_TILE_LEN, MAX_INDEXER_KV_TILE_LEN},
                     c8 ? FP32 : hiddenState.dtype, DBG_LOC);
    XTensor &lastTopk = rt.GetTensor({hiddenState.shape[0], 2 * _c.indexTopK}, INT32, DBG_LOC);
    rt._dsaTopkBuffer.View(hiddenState.shape[0]);
    rt.dsaPerLayerTopk = &rt._dsaTopkBuffer;
    XliteOpIndexerTopK(rt, c8 ? *q8 : *qPtr, indexKCache, c8 ? *scaledWeights : kw, scores,
                       lastTopk, _dsaSeqPositions, rt._dsaTopkBuffer, rt._attnQueryStartLoc,
                       rt._attnLens, rt._attnCachedLens, rt._attnBlockTables[0], _sync,
                       _c.indexNHeads, _c.indexHeadDim, _c.blockSizes[0], rt._batch, _c.indexTopK,
                       0, indexKScaleCache, 1, rt._indexerKvSplit, rt._indexerQTile);
    rt.PutTensor(kw);
    rt.PutTensor(*qPtr);
    rt.PutTensor(lastTopk);
    rt.PutTensor(scores);
    if (c8) {
        rt.PutTensor(*scaledWeights);
        rt.PutTensor(*qScale);
        rt.PutTensor(*q8);
    }
}

namespace
{

XTensor DsaCpTensorRows(const XTensor &tensor, size_t rowBegin, size_t rowEnd)
{
    // Non-owning view of contiguous rows; the caller retains the source buffer.
    auto shape = tensor.shape;
    shape[0] = rowEnd - rowBegin;
    return {shape, tensor.dtype,
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(tensor.ptr) +
                                     rowBegin * tensor.stride[0] * XDtypeBit(tensor.dtype) / 8)};
}

// True if a 2-D weight matches the replicated shape in either orientation.
// Throws on any other shape; both dims are checked to avoid square ambiguity.
bool IsReplicatedWeight(const XTensor &t, uint64_t fullOther, uint64_t full, uint64_t shard,
                        const std::string &name)
{
    if (t.shape.size() != 2) {
        throw std::invalid_argument(name + " must be 2D, got rank " +
                                    std::to_string(t.shape.size()));
    }
    const uint64_t d0 = t.shape[0], d1 = t.shape[1];
    if ((d0 == fullOther && d1 == full) || (d0 == full && d1 == fullOther)) {
        return true;
    }
    if ((d0 == fullOther && d1 == shard) || (d0 == shard && d1 == fullOther)) {
        return false;
    }
    throw std::invalid_argument(name + " shape=[" + std::to_string(d0) + "," + std::to_string(d1) +
                                "] matches neither full [" + std::to_string(fullOther) + "," +
                                std::to_string(full) + "] nor shard [" + std::to_string(fullOther) +
                                "," + std::to_string(shard) + "]");
}

}  // namespace

bool XModel::RunDsaCp(const XRuntime &rt) const
{
    const uint32_t verifyQueryLen = static_cast<uint32_t>(std::max(_c.numSpecTokens, 0)) + 1;
    return _c.enableDsaCp && rt._maxQueryLen > verifyQueryLen &&
           rt.batchedTokens > XLITE_DSA_CP_TP_TOKEN_THRESHOLD;
}

void XModel::ForwardAttnMLAV2DsaCp(XRuntime &rt, uint32_t layer,
                                   std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
                                   XTensor &hiddenState)
{
    if (_c.attnType != XMODEL_ATTN_DSA || _c.defTpSize < 2) {
        throw std::invalid_argument("MLA DSA-CP requires DSA attention and defTpSize > 1");
    }
    // The regular MLA path checks this in ForwardAttnMLACommonV2, which this path bypasses.
    if (_c.nHeads == 0 || _c.nHeads % _c.defTpSize != 0) {
        throw std::invalid_argument("MLA DSA-CP requires positive nHeads divisible by defTpSize");
    }
    // MLA tiles must hold all heads of at least one local query token.
    if (_c.nHeads > XLITE_MAX_M0) {
        throw std::invalid_argument("MLA DSA-CP nHeads exceeds the MLA tile capacity XLITE_MAX_M0");
    }
    // Select this rank's token shard and retain global request coordinates.
    const size_t localTokenCapacity = hiddenState.shape[0];
    const size_t paddedTokens = localTokenCapacity * _c.defTpSize;
    const size_t rankOffset = (_rankId % _c.defTpSize) * localTokenCapacity;
    const size_t shardBegin = std::min<size_t>(rankOffset, rt.batchedTokens);
    const size_t shardEnd = std::min<size_t>(rankOffset + localTokenCapacity, rt.batchedTokens);
    const size_t shardLen = shardEnd - shardBegin;
    const auto dtype = hiddenState.dtype;
    // The comm path already owns this rank's token shard. Only positions and
    // request metadata remain global; do not apply the rank offset twice.
    auto hidden = DsaCpTensorRows(hiddenState, 0, shardLen);
    auto positionTokens = rt._attnPosition;
    if (positionTokens.dtype != INT64 ||
        (positionTokens.shape.size() != 1 &&
         (positionTokens.shape.size() != 2 || positionTokens.shape[0] != 1)) ||
        positionTokens.numel < rt.batchedTokens) {
        throw std::invalid_argument(
            "MLA DSA-CP requires INT64 positions shaped [N] or [1, N] covering all batch tokens");
    }
    // The Python adapter supplies [1, N]. Slice tokens, not rows of width N;
    // View also checks contiguity and leaves the runtime's original metadata intact.
    positionTokens.View(std::vector<size_t>{positionTokens.numel});
    auto position = DsaCpTensorRows(positionTokens, shardBegin, shardEnd);
    auto &localQueryStartLoc = rt.GetTensor({rt._batch}, INT32, DBG_LOC);
    auto &localQueryLens = rt.GetTensor({rt._batch}, INT32, DBG_LOC);
    auto &localCachedLens = rt.GetTensor({rt._batch}, INT32, DBG_LOC);
    auto &localSlotMapping = rt.GetTensor({localTokenCapacity}, INT32, DBG_LOC);
    XliteOpDsaCpMetadata(rt, rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens,
                         localQueryStartLoc, localQueryLens, localCachedLens, localSlotMapping,
                         rt._batch, shardBegin, shardEnd);

    // Prepare local latent KV and K PE directly in the packed AllGather buffer.
    const size_t packedWidth = _c.kvLoraRank + _c.ropeHeadDim;
    const size_t elementBytes = XDtypeBit(dtype) / 8;
    auto &attnQkvc = rt.GetTensor({localTokenCapacity, _c.qLoraRank + packedWidth}, dtype, DBG_LOC);
    auto &attnNormQc = rt.GetTensor({localTokenCapacity, _c.qLoraRank}, dtype, DBG_LOC);
    auto &gatheredBuffer = rt.GetTensor({paddedTokens, packedWidth}, dtype, DBG_LOC);
    auto packedNewKV = DsaCpTensorRows(gatheredBuffer, rankOffset, rankOffset + localTokenCapacity);
    XTensor localNewKV({localTokenCapacity, _c.kvLoraRank}, dtype, packedNewKV.ptr,
                       std::vector<size_t>{packedWidth, 1});
    XTensor localNewKPe({localTokenCapacity, _c.ropeHeadDim}, dtype,
                        reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(packedNewKV.ptr) +
                                                 _c.kvLoraRank * elementBytes),
                        std::vector<size_t>{packedWidth, 1});
    attnQkvc.View(shardLen);
    attnNormQc.View(shardLen);
    if (shardLen > 0) {
        ForwardLinear(rt, layer, hidden, mlaQKVA, attnQkvc);
        // Block size 1 makes the cache stride the distance between packed token rows.
        XliteOpMlaPrepare(rt, attnQkvc, mlaQNorm[layer], mlaQNormBias[layer], attnNormQc,
                          mlaKVNorm[layer], mlaKVNormBias[layer], freqsCis, position, _c.qLoraRank,
                          _c.kvLoraRank, _c.ropeHeadDim, 1, localNewKV, localNewKPe,
                          localSlotMapping, _c.normEps);
    }
    rt.PutTensor(attnQkvc);

    // Replicate new KV and write only real tokens to the persistent caches.
    // Gather padding is never consumed by attention and needs no initialization.
    XliteOpAllGather(rt, packedNewKV, gatheredBuffer, TP, true, DBG_LOC);
    XTensor gatheredNewKV({paddedTokens, _c.kvLoraRank}, dtype, gatheredBuffer.ptr,
                          std::vector<size_t>{packedWidth, 1});
    XTensor gatheredNewKPe(
        {paddedTokens, _c.ropeHeadDim}, dtype,
        reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(gatheredBuffer.ptr) +
                                 _c.kvLoraRank * elementBytes),
        std::vector<size_t>{packedWidth, 1});
    XliteOpDsaCpWriteKVCacheBySlot(rt, gatheredNewKV, kvCache[layer][0], rt._attnSlotMapping[0],
                                   rt.batchedTokens, _c.blockSizes[0]);
    XliteOpDsaCpWriteKVCacheBySlot(rt, gatheredNewKPe, kvCache[layer][1], rt._attnSlotMapping[0],
                                   rt.batchedTokens, _c.blockSizes[0]);
    rt.PutTensor(gatheredBuffer);

    const bool useTopK = rt._attnBlockTables[0].shape[1] * _c.blockSizes[0] > _c.indexTopK;
    if (layer >= _c.indexFullMask.size() || _c.indexFullMask[layer]) {
        const bool c8 = !_c.indexC8Mask.empty() && _c.indexC8Mask[layer];
        // Indexer workspace: generate K in this rank's final Gather region.
        auto &indexKW =
            rt.GetTensor({localTokenCapacity, _c.indexHeadDim + _c.indexNHeads}, dtype, DBG_LOC);
        auto &indexQ =
            rt.GetTensor({localTokenCapacity, _c.indexNHeads * _c.indexHeadDim}, dtype, DBG_LOC);
        auto &gatheredIndexK =
            rt.GetTensor({paddedTokens, _c.indexHeadDim}, c8 ? INT8 : dtype, DBG_LOC);
        auto localIndexK =
            DsaCpTensorRows(gatheredIndexK, rankOffset, rankOffset + localTokenCapacity);
        indexKW.View(shardLen);
        indexQ.View(shardLen);
        XTensor *gatheredIndexKScale = nullptr;
        XTensor localIndexKScale({0}, FP16, nullptr);
        XTensor *indexQ8 = nullptr, *indexQScale = nullptr, *indexScaledWeights = nullptr;
        if (c8) {
            gatheredIndexKScale = &rt.GetTensor({paddedTokens, 1}, FP16, DBG_LOC);
            localIndexKScale =
                DsaCpTensorRows(*gatheredIndexKScale, rankOffset, rankOffset + localTokenCapacity);
            if (useTopK) {
                indexQ8 = &rt.GetTensor(indexQ.shape, INT8, DBG_LOC);
                indexQScale = &rt.GetTensor({shardLen, _c.indexNHeads}, FP16, DBG_LOC);
                indexScaledWeights = &rt.GetTensor(indexQScale->shape, FP16, DBG_LOC);
            }
        }

        // Prepare local index Q/K; K is updated even when Top-K is unnecessary.
        if (shardLen > 0) {
            XliteOpMatmul(rt, hidden, indexKWeightsProj[layer], indexKW);
            if (useTopK) {
                ForwardLinear(rt, layer, attnNormQc, indexQB, indexQ);
            }
            XliteOpIndexerPrepare(
                rt, indexKW, indexKNorm[layer], indexKNormBias[layer], freqsCis, position,
                _c.indexHeadDim, _c.indexNHeads, _c.ropeHeadDim, 1, localIndexK, localSlotMapping,
                _c.normEps, useTopK ? indexQ : XTensor(), _dsaIndexerScale, _c.indexTopK, useTopK,
                1, localIndexKScale, indexQ8 == nullptr ? XTensor() : *indexQ8,
                indexQScale == nullptr ? XTensor() : *indexQScale,
                indexScaledWeights == nullptr ? XTensor() : *indexScaledWeights);
        }

        // Replicate new index K before scoring against the complete history.
        XliteOpAllGather(rt, localIndexK, gatheredIndexK, TP, true, DBG_LOC);
        XliteOpDsaCpWriteKVCacheBySlot(rt, gatheredIndexK, kvCache[layer][2],
                                       rt._attnSlotMapping[0], rt.batchedTokens, _c.blockSizes[0]);
        rt.PutTensor(gatheredIndexK);
        if (c8) {
            // K and its dequantization scale must address the same global slots.
            // Empty shards still participate in both collectives.
            XliteOpAllGather(rt, localIndexKScale, *gatheredIndexKScale, TP, true, DBG_LOC);
            XliteOpDsaCpWriteKVCacheBySlot(rt, *gatheredIndexKScale, kvCache[layer][3],
                                           rt._attnSlotMapping[0], rt.batchedTokens,
                                           _c.blockSizes[0]);
            rt.PutTensor(*gatheredIndexKScale);
        }

        // Score this rank's queries and retain their Top-K for shared indexer layers.
        rt.dsaPerLayerTopk = nullptr;
        if (useTopK) {
            rt._dsaTopkBuffer.View(shardLen);
            rt.dsaPerLayerTopk = &rt._dsaTopkBuffer;
            if (shardLen > 0) {
                auto &scores =
                    rt.GetTensor({2 * rt.aicNum * MAX_INDEXER_Q_TILE_LEN, MAX_INDEXER_KV_TILE_LEN},
                                 c8 ? FP32 : dtype, DBG_LOC);
                auto &lastTopk =
                    rt.GetTensor({localTokenCapacity, 2 * _c.indexTopK}, INT32, DBG_LOC);
                // Partitioning mode from PrepareAttn (global lens). Intentionally
                // not re-decided per rank: CP runs prefill-width tiles, where
                // S0/S1 is governed by the KV chunk-chain length (measured:
                // split loses 16-43% at cl=64k, wins 8-12% at cl=16k), not by
                // this rank's post-slicing tile count - the blockNum/2 flip is
                // a decode thin-tile result and does not transfer here.
                XliteOpIndexerTopK(rt, c8 ? *indexQ8 : indexQ, kvCache[layer][2],
                                   c8 ? *indexScaledWeights : indexKW, scores, lastTopk,
                                   _dsaSeqPositions, rt._dsaTopkBuffer, localQueryStartLoc,
                                   localQueryLens, localCachedLens, rt._attnBlockTables[0], _sync,
                                   _c.indexNHeads, _c.indexHeadDim, _c.blockSizes[0], rt._batch,
                                   _c.indexTopK, 0, c8 ? kvCache[layer][3] : XTensor(), 1,
                                   rt._indexerKvSplit, rt._indexerQTile);
                rt.PutTensor(lastTopk);
                rt.PutTensor(scores);
            }
        }
        if (c8 && useTopK) {
            rt.PutTensor(*indexScaledWeights);
            rt.PutTensor(*indexQScale);
            rt.PutTensor(*indexQ8);
        }
        rt.PutTensor(indexQ);
        rt.PutTensor(indexKW);
    }
    rt.PutTensor(localSlotMapping);

    // Prepare all attention heads for each local query, then absorb WUK into Q.
    XTensor *oAbsorb = nullptr;
    if (shardLen > 0) {
        auto &q =
            rt.GetTensor({shardLen, _c.nHeads * (_c.nopeHeadDim + _c.ropeHeadDim)}, dtype, DBG_LOC);
        auto &qPe = rt.GetTensor({shardLen, _c.nHeads * _c.ropeHeadDim}, dtype, DBG_LOC);
        auto &qAbsorb = rt.GetTensor({shardLen, _c.nHeads * _c.kvLoraRank}, dtype, DBG_LOC);
        oAbsorb = &rt.GetTensor({shardLen, _c.nHeads * _c.kvLoraRank}, dtype, DBG_LOC);
        ForwardLinear(rt, layer, attnNormQc, mlaQB, q);
        const size_t headsPerTile =
            std::max<size_t>(1, ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN / _c.ropeHeadDim);
        if (_c.nHeads <= headsPerTile) {
            XliteOpRopeComplex(rt, _c.nHeads, _c.nopeHeadDim + _c.ropeHeadDim, _c.ropeHeadDim,
                               _c.ropeHeadDim, _c.nopeHeadDim, 0, q, freqsCis, position, qPe);
        } else {
            std::vector<XTensor> qParts, peParts;
            std::vector<XTensor *> qPartBuffers, pePartBuffers;
            for (size_t h = 0; h < _c.nHeads; h += headsPerTile) {
                size_t heads = std::min(headsPerTile, _c.nHeads - h);
                auto &qPart = rt.GetTensor({shardLen, heads * (_c.nopeHeadDim + _c.ropeHeadDim)},
                                           dtype, DBG_LOC);
                auto &pePart = rt.GetTensor({shardLen, heads * _c.ropeHeadDim}, dtype, DBG_LOC);
                qParts.push_back(qPart);
                peParts.push_back(pePart);
                qPartBuffers.push_back(&qPart);
                pePartBuffers.push_back(&pePart);
            }
            XliteOpSplitCol(rt, q, qParts);
            for (size_t i = 0; i < qParts.size(); ++i) {
                XliteOpRopeComplex(rt, peParts[i].shape[1] / _c.ropeHeadDim,
                                   _c.nopeHeadDim + _c.ropeHeadDim, _c.ropeHeadDim, _c.ropeHeadDim,
                                   _c.nopeHeadDim, 0, qParts[i], freqsCis, position, peParts[i]);
            }
            XliteOpConcatCol(rt, peParts, qPe);
            for (size_t i = 0; i < qPartBuffers.size(); ++i) {
                rt.PutTensor(*pePartBuffers[i]);
                rt.PutTensor(*qPartBuffers[i]);
            }
        }
        XliteOpEinsumMhtHtdMhd(rt, q, mlaWUKT[layer], qAbsorb, shardLen, _c.nHeads, _c.nopeHeadDim,
                               _c.kvLoraRank, static_cast<int>(_c.nopeHeadDim + _c.ropeHeadDim));

        rt.PutTensor(q);
        // Run sparse prefill on gathered Top-K KV; retain the existing paged fallbacks.
        auto topkIndices = rt.dsaPerLayerTopk == nullptr ? XTensor() : *rt.dsaPerLayerTopk;
        if (useTopK) {
            XliteOpDsaCpGatherMLA(rt, qAbsorb, qPe, kvCache[layer][0], kvCache[layer][1], *oAbsorb,
                                  localQueryStartLoc, localQueryLens, localCachedLens,
                                  rt._attnBlockTables[0], topkIndices, _c.nHeads, _c.ropeHeadDim,
                                  _c.kvLoraRank, _c.blockSizes[0], rt._batch, _c.indexTopK,
                                  _c.softmaxScale);
        } else {
            const size_t maxLen = rt._attnBlockTables[0].shape[1] * _c.blockSizes[0];
            const size_t tile = std::min(maxLen, static_cast<size_t>(rt._tileSizeOfCachedKV));
            auto &qk = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, tile}, dtype, DBG_LOC);
            if (maxLen <= tile) {
                XliteOpMLAV2(rt, qAbsorb, qPe, kvCache[layer][0], kvCache[layer][1], qk, *oAbsorb,
                             localQueryStartLoc, localQueryLens, localCachedLens,
                             rt._attnBlockTables[0], _c.nHeads, _c.ropeHeadDim, _c.kvLoraRank,
                             _c.blockSizes[0], rt._batch, maxLen, _c.softmaxScale,
                             useTopK ? _c.indexTopK : 0, topkIndices);
            } else {
                auto &sv =
                    rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, _c.kvLoraRank}, dtype, DBG_LOC);
                auto &softmaxMax = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
                auto &softmaxSum = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
                auto &lastSoftmaxMax = rt.GetTensor({shardLen, _c.nHeads}, FP32, DBG_LOC);
                auto &lastSoftmaxSum = rt.GetTensor({shardLen, _c.nHeads}, FP32, DBG_LOC);
                XliteOpFlashMLAV2(rt, qAbsorb, qPe, kvCache[layer][0], kvCache[layer][1], qk, sv,
                                  softmaxMax, softmaxSum, lastSoftmaxMax, lastSoftmaxSum, _sync,
                                  *oAbsorb, localQueryStartLoc, localQueryLens, localCachedLens,
                                  rt._attnBlockTables[0], _c.nHeads, _c.ropeHeadDim, _c.kvLoraRank,
                                  _c.blockSizes[0], rt._batch, _c.softmaxScale, tile,
                                  useTopK ? _c.indexTopK : 0, topkIndices);
                rt.PutTensor(lastSoftmaxSum);
                rt.PutTensor(lastSoftmaxMax);
                rt.PutTensor(softmaxSum);
                rt.PutTensor(softmaxMax);
                rt.PutTensor(sv);
            }
            rt.PutTensor(qk);
        }
        rt.PutTensor(qAbsorb);
        rt.PutTensor(qPe);
    }
    rt.PutTensor(attnNormQc);
    rt.PutTensor(localCachedLens);
    rt.PutTensor(localQueryLens);
    rt.PutTensor(localQueryStartLoc);

    // Expand the latent attention output with WUV, then apply the output projection.
    auto &attnOutput = rt.GetTensor({localTokenCapacity, _c.nHeads * _c.vHeadDim}, dtype, DBG_LOC);
    if (shardLen > 0) {
        auto validAttnOutput = DsaCpTensorRows(attnOutput, 0, shardLen);
        XliteOpEinsumMhtHtdMhd(rt, *oAbsorb, mlaWUV[layer], validAttnOutput, shardLen, _c.nHeads,
                               _c.kvLoraRank, _c.vHeadDim);
        rt.PutTensor(*oAbsorb);
    }
    ForwardAttnMLAV2DsaCpOutput(rt, layer, attnOutput, shardLen);
    rt.PutTensor(attnOutput);
}

void XModel::ForwardAttnMLAV2DsaCpOutput(XRuntime &rt, uint32_t layer, XTensor &localOutput,
                                         size_t shardLen)
{
    const size_t tp = _c.defTpSize;
    std::vector<MatmulWeight> weights{attnOut[layer]};
    MatmulWeight &weight = weights[0];
    const auto quant = weight.GetQuantType();
    const bool transposed = quant != NO_QUANT && _c.quantAttnWeightTrans;
    auto &fullWeight = XliteOpDsaCpGatherWeight(rt, weight.weight, transposed);
    weight.weight = fullWeight;
    XTensor *fullInputScale = nullptr, *fullInputOffset = nullptr;
    if (quant == STATIC_QUANT) {
        // Native static W8A8 repeats the input-channel quantization vectors.
        auto expand = [&](XTensor &tensor) -> XTensor * {
            if (tensor.numel <= 1) {
                return nullptr;
            }
            auto &full = rt.GetTensor({1, tensor.numel * tp}, tensor.dtype, DBG_LOC);
            XTensor row({1, tensor.numel}, tensor.dtype, tensor.ptr);
            XliteOpConcatCol(rt, std::vector<XTensor>(tp, row), full);
            full.View(std::vector<size_t>{tensor.numel * tp});
            tensor = full;
            return &full;
        };
        fullInputScale = expand(weight.inputScale);
        fullInputOffset = expand(weight.inputOffset);
    }
    // Valid rows are overwritten by the full projection. Clear only
    // padding, which is still consumed by the following residual/Norm.
    if (!rt.IsDummyRuntime()) {
        rt.hiddenStateSlice.Memset(0, rt.stream, shardLen * _c.hiddenSize);
    }
    if (shardLen > 0) {
        auto input = DsaCpTensorRows(localOutput, 0, shardLen);
        auto attnOutput = DsaCpTensorRows(rt.hiddenStateSlice, 0, shardLen);
        ForwardLinear(rt, 0, input, weights, attnOutput);
    }
    if (fullInputOffset != nullptr) {
        rt.PutTensor(*fullInputOffset);
    }
    if (fullInputScale != nullptr) {
        rt.PutTensor(*fullInputScale);
    }
    rt.PutTensor(fullWeight);
    if (rt.multiTaskParallel) {
        rt.NotifyRecordPeerStream();
    }
}

std::tuple<XTensor &, XTensor &, XTensor &> XModel::ForwardAttnMLACommonV2(
    XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
    XTensor &hiddenState)
{
    if (_c.defTpSize == 0 || _c.nHeads % _c.defTpSize != 0) {
        throw std::invalid_argument("nHeads must be divisible by defTpSize and defTpSize > 0");
    }
    uint32_t nLocalHeads = _c.nHeads / _c.defTpSize;

    XTensor &kCache = kvCache[layer][0];
    XTensor &peCache = kvCache[layer][1];
    const XTensor &kScaleCache =
        !_c.sfaC8Mask.empty() && _c.sfaC8Mask[layer] ? kvCache[layer][4] : XTensor();
    XTensor &attnQkvc =
        rt.GetTensor({hiddenState.shape[0], _c.qLoraRank + _c.kvLoraRank + _c.ropeHeadDim},
                     hiddenState.dtype, DBG_LOC);
    XTensor &attnNormQc =
        rt.GetTensor({hiddenState.shape[0], _c.qLoraRank}, hiddenState.dtype, DBG_LOC);
    XTensor &attnQWithQr =
        rt.GetTensor({hiddenState.shape[0], nLocalHeads * (_c.nopeHeadDim + _c.ropeHeadDim)},
                     hiddenState.dtype, DBG_LOC);

    ForwardLinear(rt, layer, hiddenState, mlaQKVA, attnQkvc);

    XliteOpMlaPrepare(rt, attnQkvc, mlaQNorm[layer], mlaQNormBias[layer], attnNormQc,
                      mlaKVNorm[layer], mlaKVNormBias[layer], freqsCis, rt._attnPosition,
                      _c.qLoraRank, _c.kvLoraRank, _c.ropeHeadDim, _c.blockSizes[0], kCache,
                      peCache, rt._attnSlotMapping[0], _c.normEps, XTensor(), kScaleCache);
    rt.PutTensor(attnQkvc);

    ForwardLinear(rt, layer, attnNormQc, _c.enableDsaCp ? mlaQBDecodeTp : mlaQB, attnQWithQr);

    XTensor &qPe = rt.GetTensor({hiddenState.shape[0], nLocalHeads * _c.ropeHeadDim},
                                hiddenState.dtype, DBG_LOC);
    XliteOpRopeComplex(rt, nLocalHeads, _c.nopeHeadDim + _c.ropeHeadDim, _c.ropeHeadDim,
                       _c.ropeHeadDim, _c.nopeHeadDim, 0, attnQWithQr, freqsCis, rt._attnPosition,
                       qPe);

    return {attnQWithQr, qPe, attnNormQc};
}

void XModel::ForwardAttnMLAV2(XRuntime &rt, uint32_t layer,
                              std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
                              XTensor &hiddenState)
{
    if (RunDsaCp(rt)) {
        ForwardAttnMLAV2DsaCp(rt, layer, kvCache, freqsCis, hiddenState);
        return;
    }
    XTensor &kCache = kvCache[layer][0];
    XTensor &peCache = kvCache[layer][1];
    const bool c8 = !_c.sfaC8Mask.empty() && _c.sfaC8Mask[layer];
    const XTensor &kScaleCache = c8 ? kvCache[layer][4] : XTensor();
    uint32_t nLocalHeads = _c.nHeads / _c.defTpSize;
    const uint32_t maxNumBlocks = rt._attnBlockTables[0].shape[1];

    auto [attnQWithQr, qPe, attnNormQc] =
        ForwardAttnMLACommonV2(rt, layer, kvCache, freqsCis, hiddenState);

    if (_c.attnType == XMODEL_ATTN_DSA &&
        (layer >= _c.indexFullMask.size() || _c.indexFullMask[layer])) {
        // For shared indexer, only update the current topk for a full indexer layer
        ForwardAttnIndexer(
            rt, layer, hiddenState, attnNormQc, kvCache[layer][2], freqsCis,
            !_c.indexC8Mask.empty() && _c.indexC8Mask[layer] ? kvCache[layer][3] : XTensor());
    } else if (_c.attnType == XMODEL_ATTN_HYBRID_KDA) {
        // GLM5: unconditional per-layer indexer (kpool-compressed, no RoPE; the DSA
        // indexFullMask gate does not apply -every sparse-MLA layer runs its own indexer).
        ForwardAttnIndexerKpool(rt, layer, hiddenState, attnNormQc, kvCache[layer]);
    }
    XTensor *topkIndices = rt.dsaPerLayerTopk;
    // Runtime owns the topk buffer geometry. No topk row means topK=0 (dense).
    uint32_t topkWidth = topkIndices != nullptr ? rt._dsaTopkWidth : 0;
    rt.PutTensor(attnNormQc);

    XTensor &qAbsorb = rt.GetTensor({hiddenState.shape[0], nLocalHeads * _c.kvLoraRank},
                                    hiddenState.dtype, DBG_LOC);
    XliteOpEinsumMhtHtdMhd(rt, attnQWithQr,
                           _c.enableDsaCp ? mlaWUKTDecodeTp[layer] : mlaWUKT[layer], qAbsorb,
                           hiddenState.shape[0], nLocalHeads, _c.nopeHeadDim, _c.kvLoraRank,
                           static_cast<int>(_c.nopeHeadDim + _c.ropeHeadDim));
    rt.PutTensor(attnQWithQr);

    XTensor &oAbsorb = rt.GetTensor({hiddenState.shape[0], nLocalHeads * _c.kvLoraRank},
                                    hiddenState.dtype, DBG_LOC);

    const uint32_t kvCapacity = maxNumBlocks * _c.blockSizes[0];
    // Fused-eligibility fold for the branch below: small prefill (decode/MTP)
    // enters the gather family unconditionally (XliteOpGatherMLA degrades to
    // its serial two-op route internally); large prefill enters when the
    // fused kernel is eligible and the route pays (fusedPays below) --
    // otherwise it stays with the mla family (flash): the serial route's
    // [m, topkWidth, dim] workspace does not fit the pool at
    // chunked-prefill scale. topkWidth is NOT provably <=
    // MAX_TOPK_NUM (the GLM5 kpool runtime packs topk rows to 2176 slots,
    // runtime.cpp), so the explicit ceiling stays. The full eligibility set
    // (incl. blockSize % 32 and the 32B channel alignment) lives in
    // GatherMlaV2FusedEligible and mirrors the op's throw set, so a violating
    // config degrades to the flash route instead of throwing inside the op.
    bool fusedTopkOk = !c8 && GatherMlaV2FusedEligible(topkWidth, nLocalHeads, _c.kvLoraRank,
                                                       _c.ropeHeadDim, _c.blockSizes[0]);
    // Fused-route economics for large prefill (auto_tuner): the cost model and
    // the WALK_EQUIV calibration live in auto_tuner.h/.cpp
    // (GatherMlaLargePrefillFusedPays; the per-part ratio is selected by
    // rt.socName, read once in XRuntime::Init).
    const bool fusedPays = GatherMlaLargePrefillFusedPays(rt.socName, rt._maxQueryLen,
                                                          rt._maxCachedLen, topkWidth, nLocalHeads);
    // Route DSA to the dense (sparse gather) path only when it pays off. Below ~280
    // tokens/seq the gather overhead dominates and the dense path regresses by up to 9%
    // on short-prompt + large-batch cases (see paged vs dense perf sweep).
    // Cond 1 (cached KV > tile): long-seq fallback where dense is consistently faster;
    //   any query length -- a large prefill here rides the fused-eligibility fold
    //   above (fused when eligible and the modeled walk clears the fused
    //   break-even; flash otherwise).
    // Cond 2 (per-seq cached KV > 280 * batch): perf-derived threshold that steers
    //   degenerate short-prompt + large-batch cases back to paged to avoid regression;
    //   small prefill only: a chunked prefill still inside the tile window stays with
    //   the paged mla family -- its early chunks have a small cached base, where the
    //   topk materialization cannot pay off (the pre-refactor chain routed the same
    //   window paged: blocks <= tile was intercepted before the large-prefill route).
    // Decode always qualifies; a non-decode (MTP / small prefill) step also qualifies
    // when its max query length is small enough that the per-query-token dense cache
    // (forced queryTileSize=1) still beats the paged path on long sequences.
    // DSA-only: the dense-gather chain (gather_sparse + dense MLAV2) assumes a
    // full-width topk row with no -1 padding. GLM5's kpool topk pads unused
    // columns (incl. short PKI tail) with -1 by native contract, which would be
    // consumed as raw token positions here — OOB / hang. GLM5 keeps the paged /
    // flash MLAV2 path, where topkIndices feeds the softmax mask and -1 is
    // filtered natively.
    if (_c.attnType == XMODEL_ATTN_DSA && topkIndices != nullptr &&
        ((kvCapacity > rt._tileSizeOfCachedKV &&
          (rt._maxQueryLen <= XLITE_SMALL_PREFILL_THRESHOLD || (fusedTopkOk && fusedPays))) ||
         (rt._maxQueryLen <= XLITE_SMALL_PREFILL_THRESHOLD &&
          kvCapacity > XLITE_MLA_DENSE_THRESHOLD * rt._batch))) {
        // The gather family: DSA sparse-gather attention in one call. Large
        // chunked prefill (flash's QK/SV walk the whole paged KV, device time
        // linear in the cached length -- measured 19->55 ms chunk1->5 on
        // GLM-5.2-w8a8, 60k, chunk 8192) routes to the fused kernel, which
        // keeps per-chunk time flat (2.0x mean / 3.4x chunk7, tile workspace
        // independent of the query length). XliteOpGatherMLA picks fused vs
        // the serial two-op sequence internally (batch economics + workspace
        // contracts documented there).
        XliteOpGatherMLA(rt, qAbsorb, qPe, kCache, peCache, *topkIndices, rt._attnBlockTables[0],
                         rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens, oAbsorb,
                         hiddenState.shape[0], rt._batch, topkWidth, nLocalHeads, _c.ropeHeadDim,
                         _c.kvLoraRank, _c.nKvHeads, _c.blockSizes[0], rt._maxQueryLen,
                         _c.softmaxScale, kScaleCache);
    } else {
        // The mla family: paged when the whole cached KV fits one tile, flash
        // (online softmax) otherwise -- XliteOpMLA picks by the tile fit.
        // topkIndices stays a sparse mask on both routes (-1 filtered
        // natively). Large-DSA chunked prefill lands here when the fused
        // kernel is ineligible or the route does not pay (see the fold
        // above).
        XliteOpMLA(rt, qAbsorb, qPe, kCache, peCache, oAbsorb, _sync, rt._attnQueryStartLoc,
                   rt._attnLens, rt._attnCachedLens, rt._attnBlockTables[0], topkWidth,
                   topkIndices == nullptr ? XTensor() : *topkIndices, nLocalHeads, _c.ropeHeadDim,
                   _c.kvLoraRank, _c.blockSizes[0], rt._batch, kvCapacity, hiddenState.shape[0],
                   rt._tileSizeOfCachedKV, _c.softmaxScale, kScaleCache);
    }
    rt.PutTensor(qPe);
    rt.PutTensor(qAbsorb);

    XTensor &attnOutput =
        rt.GetTensor({hiddenState.shape[0], nLocalHeads * _c.vHeadDim}, hiddenState.dtype, DBG_LOC);
    XliteOpEinsumMhtHtdMhd(rt, oAbsorb, _c.enableDsaCp ? mlaWUVDecodeTp[layer] : mlaWUV[layer],
                           attnOutput, hiddenState.shape[0], nLocalHeads, _c.kvLoraRank,
                           _c.vHeadDim);
    rt.PutTensor(oAbsorb);

    ForwardLinear(rt, layer, attnOutput, _c.enableDsaCp ? attnOutDecodeTp : attnOut, hiddenState);
    if (_c.defTpSize > 1) {
        if (rt.multiTaskParallel) {
            rt.NotifyRecordPeerStream();
        }
        if (rt.enableCommOptimize) {
            XliteOpReduceScatter(rt, rt.hiddenStatePad, rt.hiddenStateSlice, TP, false, DBG_LOC);
        } else {
            DispatchAllReduceSum(rt, hiddenState, TP, DBG_LOC);
        }
    }
    rt.PutTensor(attnOutput);
}

void XModel::ForwardAttnMHA(XRuntime &rt, uint32_t layer,
                            std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
                            XTensor &hiddenState)
{
    XTensor &kCache = kvCache[layer][0];
    XTensor &vCache = kvCache[layer][1];
    uint32_t qHeads = _c.nHeads / _c.defTpSize;
    uint32_t kHeads = std::max(_c.nKvHeads / _c.defTpSize, static_cast<uint32_t>(1));
    const uint32_t maxNumBlocks = rt._attnBlockTables[0].shape[1];
    uint32_t qDim = qHeads * _c.headDim;
    // With output gate: fused mhaQKV layout is [Q | K | V | Gate] so a single
    // SplitCol yields contiguous [Q|K|V] for Rope/Attention (no ConcatCol).
    uint32_t qkvDim = (qHeads + 2 * kHeads) * _c.headDim;
    uint32_t projOutDim = _c.attnOutputGate ? (qkvDim + qDim) : qkvDim;

    XTensor &projOut = rt.GetTensor({hiddenState.shape[0], projOutDim}, hiddenState.dtype, DBG_LOC);
    ForwardLinear(rt, layer, hiddenState, mhaQKV, projOut, mhaQKVBias);

    XTensor *gatePtr = nullptr;
    XTensor *qkvPtr = nullptr;
    if (_c.attnOutputGate) {
        XTensor &qkv = rt.GetTensor({hiddenState.shape[0], qkvDim}, hiddenState.dtype, DBG_LOC);
        XTensor &gate = rt.GetTensor({hiddenState.shape[0], qDim}, hiddenState.dtype, DBG_LOC);
        std::vector<XTensor> splitOut = {qkv, gate};
        XliteOpSplitCol(rt, projOut, splitOut);
        rt.PutTensor(projOut);
        gatePtr = &gate;
        qkvPtr = &qkv;
    } else {
        qkvPtr = &projOut;
    }
    XTensor &qkv = *qkvPtr;

    if (_c.qkNorm && !_c.qkNormFull) {
        XliteOpQkRmsNorm(rt, qkv, mhaQNorm[layer], mhaQNormBias[layer], mhaKNorm[layer],
                         mhaKNormBias[layer], qkv, _c.normEps, _c.headDim, qHeads, _c.headDim,
                         kHeads, qHeads * _c.headDim, true);
    }
    if (_c.qkNormFull) {
        size_t rows = qkv.shape[0];
        size_t bytesPerVar = rows * XDtypeBit(FP32) / 8;
        XTensor &packedVar = rt.GetTensor({rows * 2, 1}, FP32, DBG_LOC);
        XTensor qLocalVariance;
        XTensor kLocalVariance;
        qLocalVariance.Init({rows, 1}, FP32, packedVar.ptr);
        kLocalVariance.Init(
            {rows, 1}, FP32,
            reinterpret_cast<void *>(reinterpret_cast<uint64_t>(packedVar.ptr) + bytesPerVar));
        XliteOpRmsNorm(rt, qkv, XTensor(), qLocalVariance, _c.normEps, _c.headDim * qHeads, false,
                       XTensor());
        XliteOpRmsNorm(rt, qkv, XTensor(), kLocalVariance, _c.normEps, _c.headDim * kHeads, false,
                       XTensor(), 1, qHeads * _c.headDim);
        if (_c.defTpSize > 1) {
            // Single AllReduceSum over the packed buffer reduces both variances in place.
            DispatchAllReduceSum(rt, packedVar, TP, DBG_LOC);
        }
        XliteOpQkRmsNorm(rt, qkv, mhaQNorm[layer], XTensor(), mhaKNorm[layer], XTensor(), qkv,
                         _c.normEps, _c.headDim * qHeads, 1, _c.headDim * kHeads, 1,
                         qHeads * _c.headDim, true, qLocalVariance, kLocalVariance);
        rt.PutTensor(packedVar);
    }
    XliteOpRopeCache(rt, qkv, kCache, vCache, rt._attnPosition, freqsCis, rt._attnSlotMapping[0],
                     _c.nHeads, _c.nKvHeads, _c.headDim, _c.ropeHeadDim, _c.blockSizes[0],
                     _c.ropeType == XMODEL_ROPE_NEOX, _mropeMaskH, _mropeMaskW);

    XTensor &attn =
        rt.GetTensor({hiddenState.shape[0], qHeads * _c.headDim}, hiddenState.dtype, DBG_LOC);
    if (maxNumBlocks * _c.blockSizes[0] <= rt._tileSizeOfCachedKV) {
        XTensor &qk = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, maxNumBlocks * _c.blockSizes[0]},
                                   hiddenState.dtype, DBG_LOC);
        XliteOpAttention(rt, qkv, kCache, vCache, qk, attn, rt._attnQueryStartLoc, rt._attnLens,
                         rt._attnCachedLens, rt._attnBlockTables[0], qHeads, kHeads, _c.headDim,
                         _c.blockSizes[0], rt._batch);
        rt.PutTensor(qk);
    } else {
        XTensor &qk = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, rt._tileSizeOfCachedKV},
                                   hiddenState.dtype, DBG_LOC);
        XTensor &sv =
            rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, _c.headDim}, hiddenState.dtype, DBG_LOC);
        XTensor &max = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
        XTensor &sum = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
        XTensor &lastMax = rt.GetTensor({qkv.shape[0], qHeads}, FP32, DBG_LOC);
        XTensor &lastSum = rt.GetTensor({qkv.shape[0], qHeads}, FP32, DBG_LOC);
        XliteOpFlashAttention(rt, qkv, kCache, vCache, qk, sv, max, sum, lastMax, lastSum, _sync,
                              attn, rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens,
                              rt._attnBlockTables[0], qHeads, kHeads, _c.headDim, _c.blockSizes[0],
                              rt._batch, rt._tileSizeOfCachedKV);
        rt.PutTensor(lastSum);
        rt.PutTensor(lastMax);
        rt.PutTensor(sum);
        rt.PutTensor(max);
        rt.PutTensor(sv);
        rt.PutTensor(qk);
    }

    if (gatePtr != nullptr) {
        XliteOpSigmoidGateMul(rt, attn, *gatePtr, attn);
        rt.PutTensor(*gatePtr);
    }

    ForwardLinear(rt, layer, attn, attnOut, hiddenState);

    if (_c.defTpSize > 1) {
        if (rt.multiTaskParallel) {
            rt.NotifyRecordPeerStream();
        }
        if (rt.enableCommOptimize) {
            XliteOpReduceScatter(rt, rt.hiddenStatePad, rt.hiddenStateSlice, TP, false, DBG_LOC);
        } else {
            DispatchAllReduceSum(rt, hiddenState, TP, DBG_LOC);
        }
    }
    rt.PutTensor(qkv);
    rt.PutTensor(attn);
}

void XModel::ForwardAttnLinear(XRuntime &rt, uint32_t layer,
                               std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
                               XTensor &hiddenState)
{
    (void)freqsCis;
    if (kvCache.size() <= layer || kvCache[layer].size() < 2) {
        throw std::runtime_error(std::string(__func__) +
                                 ": linear-attention state cache missing at layer " +
                                 std::to_string(layer));
    }
    XTensor &convState = kvCache[layer][0];
    XTensor &ssmState = kvCache[layer][1];

    uint32_t m = hiddenState.shape[0];
    uint32_t batch = rt._batch;
    if (batch == 0) {
        throw std::runtime_error("ForwardAttnLinear: empty batch");
    }
    if (rt._hostLens.size() != batch || rt._cachedLensHost.size() != batch) {
        throw std::runtime_error(
            "ForwardAttnLinear: host lens not populated; PrepareAttn must run first");
    }
    // Pure decode = every request has one query token and cached state (host-side
    // _linearDecodeStep). Multi-token steps, including speculative verification, take the
    // packed prefill path; the check below only rejects decode metadata whose token count
    // is not one per request.
    bool prefill = !rt._linearDecodeStep;
    if (!rt.IsDummyRuntime() && !prefill && m != batch) {
        throw std::runtime_error("multi-token native GDN requires prefill metadata");
    }

    uint32_t nLocalKHeads = _c.linearNumKHeads / _c.defTpSize;
    uint32_t nLocalVHeads = _c.linearNumVHeads / _c.defTpSize;
    uint32_t localKeyDim = nLocalKHeads * _c.linearKeyHeadDim;
    uint32_t localValueDim = nLocalVHeads * _c.linearValueHeadDim;
    uint32_t convDim = localKeyDim * 2 + localValueDim;
    uint32_t qkvDim = localKeyDim * 2 + localValueDim;
    uint32_t zDim = localValueDim;
    uint32_t bDim = nLocalVHeads;
    uint32_t aDim = nLocalVHeads;

    // Step 1: Direct per-weight ND projections (no runtime weight concat).
    // The old path Concat'd W_qkv/W_z/W_b/W_a into a 169MB temp W every step
    // (48 layers x 169MB D2D per step) before one fused matmul + SplitCol.
    // Weights are ND here (NZ weights cannot be Concat'd; tiny NZ matmul
    // tiles over-read), so each projection can consume its own weight
    // directly: zero D2D, no temp W, no SplitCol. Numerically identical:
    // same matmul split along N, no summation reordering.
    XTensor &mixQkv = rt.GetTensor({m, qkvDim}, hiddenState.dtype, DBG_LOC);
    XTensor &z = rt.GetTensor({m, zDim}, hiddenState.dtype, DBG_LOC);
    XTensor &b = rt.GetTensor({m, bDim}, hiddenState.dtype, DBG_LOC);
    XTensor &a = rt.GetTensor({m, aDim}, hiddenState.dtype, DBG_LOC);
    XliteOpMatmul(rt, hiddenState, linearInProjQKV[layer].weight, mixQkv);
    XliteOpMatmul(rt, hiddenState, linearInProjZ[layer].weight, z);
    XliteOpMatmul(rt, hiddenState, linearInProjB[layer].weight, b);
    XliteOpMatmul(rt, hiddenState, linearInProjA[layer].weight, a);

    // Step 2: beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
    XTensor &beta = rt.GetTensor({m, nLocalVHeads}, hiddenState.dtype, DBG_LOC);
    XTensor &g = rt.GetTensor({m, nLocalVHeads}, FP32, DBG_LOC);
    XliteOpBetaDecay(rt, b, a, linearALog[layer], linearDtBias[layer], beta, g, m, 1, nLocalVHeads);
    rt.PutTensor(b);
    rt.PutTensor(a);

    // Native pages already contain prefill/restored state. Never clear a batch row.
    XTensor &convPacked = rt.GetTensor({m, convDim}, hiddenState.dtype, DBG_LOC);
    if (!rt.IsDummyRuntime()) {
        if (prefill) {
            XliteOpConv1dAndSiLUPrefillPaged(rt, convState, mixQkv, linearConv1d[layer], convPacked,
                                             rt._gdnConvIndices.at(layer),
                                             rt._gdnQueryStarts.at(layer),
                                             rt._gdnConvInitial.at(layer));
        } else {
            XliteOpConv1dAndSiLUPaged(rt, convState, mixQkv, linearConv1d[layer], convPacked,
                                      rt._gdnConvIndices.at(layer));
        }
    }
    rt.PutTensor(mixQkv);

    // Step 4-7: split / L2 / grouped-head gated delta
    XTensor &query = rt.GetTensor({m, localKeyDim}, hiddenState.dtype, DBG_LOC);
    XTensor &key = rt.GetTensor({m, localKeyDim}, hiddenState.dtype, DBG_LOC);
    XTensor &value = rt.GetTensor({m, localValueDim}, hiddenState.dtype, DBG_LOC);
    XTensor &coreAttn = rt.GetTensor({m, localValueDim}, hiddenState.dtype, DBG_LOC);
    {
        std::vector<XTensor> qkvSplit = {query, key, value};
        XliteOpSplitCol(rt, convPacked, qkvSplit);
        rt.PutTensor(convPacked);

        XliteOpL2Norm(rt, query, query, _c.normEps, _c.linearKeyHeadDim, nLocalKHeads);
        XliteOpL2Norm(rt, key, key, _c.normEps, _c.linearKeyHeadDim, nLocalKHeads);

        if (prefill && !rt.IsDummyRuntime()) {
            XliteOpRecurrentGatedDeltaRulePrefillPaged(
                rt, query, key, value, beta, g, ssmState, coreAttn, rt._gdnSsmIndices.at(layer),
                rt._gdnQueryStarts.at(layer), rt._gdnSsmInitial.at(layer), nLocalKHeads,
                nLocalVHeads, _c.linearKeyHeadDim, _c.linearValueHeadDim);
        } else {
            XliteOpRecurrentGatedDeltaRulePaged(
                rt, query, key, value, beta, g, ssmState, coreAttn,
                rt.IsDummyRuntime() ? nullptr : &rt._gdnSsmIndices.at(layer), batch, nLocalKHeads,
                nLocalVHeads, _c.linearKeyHeadDim, _c.linearValueHeadDim);
        }
        rt.PutTensor(query);
        rt.PutTensor(key);
        rt.PutTensor(beta);
        rt.PutTensor(g);
        rt.PutTensor(value);
    }

    // Step 8: RMSNormGated(core, z) = rmsnorm(core) * silu(z)
    XTensor &gated = rt.GetTensor({m, localValueDim}, hiddenState.dtype, DBG_LOC);
    {
        XTensor &normed = rt.GetTensor({m, localValueDim}, FP32, DBG_LOC);
        XliteOpRmsNorm(rt, coreAttn, linearNorm[layer], normed, _c.normEps, _c.linearValueHeadDim,
                       true, XTensor(), nLocalVHeads);
        XliteOpSiluGateMul(rt, normed, z, gated);
        rt.PutTensor(z);
        rt.PutTensor(normed);
        rt.PutTensor(coreAttn);
    }

    // Step 9: output projection + TP all-reduce
    {
        ForwardLinear(rt, layer, gated, linearOutProj, hiddenState);
        rt.PutTensor(gated);

        if (_c.defTpSize > 1) {
            if (rt.multiTaskParallel) {
                rt.NotifyRecordPeerStream();
            }
            if (rt.enableCommOptimize) {
                XliteOpReduceScatter(rt, rt.hiddenStatePad, rt.hiddenStateSlice, TP, false,
                                     DBG_LOC);
            } else {
                DispatchAllReduceSum(rt, hiddenState, TP, DBG_LOC);
            }
        }
    }
}

// CXA per-layer table access: the layer's own row when populated, else the
// flat default (V1 / DummyRun). An empty (numel==0) row plane is EXACT data
// for this step — it must NOT fall back to flat (which would serve another
// ratio's layout).
static inline XTensor &LayerPlane(std::vector<std::vector<XTensor>> &rows,
                                  std::vector<XTensor> &flat, uint32_t layer, size_t plane)
{
    if (!rows.empty() && layer < rows.size() && plane < rows[layer].size()) {
        return rows[layer][plane];
    }
    return flat[plane];
}

// Paged cache planes carry a per-layer storage block size
// (block_size // tokens_per_state). V4's storage equals _c.blockSizes[plane];
// V4.1's is per-ratio (block_size // compress_ratio), so read the actual
// value from the pool tensor's shape[1]; fall back to the config value when
// the plane is empty (consumer-only / synthetic 1-D pools).
static inline uint32_t StorageBlockSize(const XTensor &cache, uint32_t fallback)
{
    return (cache.ptr != nullptr && cache.shape.size() > 1) ? static_cast<uint32_t>(cache.shape[1])
                                                            : fallback;
}

// Compressor positions for a ratio (layers of one ratio share one buffer).
// Only called for ratio>0; throws if unregistered (V1 / non-CXA — CXA is V2-only).
static inline const XTensor &CompressorPositions(XRuntime &rt, uint32_t ratio)
{
    auto it =
        std::find(rt._distinctCompressRatios.begin(), rt._distinctCompressRatios.end(), ratio);
    if (it == rt._distinctCompressRatios.end()) {
        throw std::runtime_error(std::string(__func__) + ": no compressor positions for ratio " +
                                 std::to_string(ratio));
    }
    return rt._compressorPosBufs[std::distance(rt._distinctCompressRatios.begin(), it)];
}
// Non-const overload for ops that take a mutable position reference.
static inline XTensor &CompressorPositionsRef(XRuntime &rt, uint32_t ratio)
{
    auto it =
        std::find(rt._distinctCompressRatios.begin(), rt._distinctCompressRatios.end(), ratio);
    if (it == rt._distinctCompressRatios.end()) {
        throw std::runtime_error(std::string(__func__) + ": no compressor positions for ratio " +
                                 std::to_string(ratio));
    }
    return rt._compressorPosBufs[std::distance(rt._distinctCompressRatios.begin(), it)];
}

// GLM-5.3-Flash KDA linear-attention layer (paged native mamba pool, 2-tuple
// [convPool, ssmPool]). Differences from the Qwen3.5 ForwardAttnLinear: eight separate
// projections with f_a->f_b / g_a->g_b two-stage chains; no BetaDecay / external L2Norm /
// RMSNormGated+SiluGateMul -the KDA safe-gate kernel takes RAW b/g1 plus fp32 A_log/dt_bias
// and applies sigmoid/gate/decay/L2-norm/scale in-kernel; output goes through o_norm +
// sigmoid(g2) then wo. conv reuses the Qwen paged conv kernels: the merged native pool page
// [K-1, 3*localProj] is viewed per stream via pointer offset + row-pitch stride.
void XModel::ForwardAttnLinearKda(XRuntime &rt, uint32_t layer,
                                  std::vector<std::vector<XTensor>> &kvCache, XTensor &freqsCis,
                                  XTensor &hiddenState)
{
    (void)freqsCis;
    if (kvCache.size() <= layer || kvCache[layer].size() != 2) {
        throw std::runtime_error(std::string(__func__) +
                                 ": KDA state cache must be the 2-tuple [conv, ssm] native mamba "
                                 "pool at layer " +
                                 std::to_string(layer));
    }
    XTensor &convState = kvCache[layer][0];
    XTensor &ssmState = kvCache[layer][1];

    uint32_t m = hiddenState.shape[0];
    uint32_t batch = rt._batch;
    if (batch == 0) {
        throw std::runtime_error("ForwardAttnLinearKda: empty batch");
    }
    if (rt._hostLens.size() != batch || rt._cachedLensHost.size() != batch) {
        throw std::runtime_error(
            "ForwardAttnLinearKda: host lens not populated; PrepareAttn must run first");
    }
    bool prefill = !rt._linearDecodeStep;
    if (!rt.IsDummyRuntime() && !prefill && m != batch) {
        throw std::runtime_error("multi-token native KDA requires prefill metadata");
    }

    // GLM5 KDA: q/k/v share the same head layout; n_k_heads == n_v_heads, so no
    // ExpandLinearHeads (unlike Qwen3.5 ForwardAttnLinear).
    uint32_t nLocalHeads = _c.linearNumKHeads / _c.defTpSize;
    uint32_t headDim = _c.linearKeyHeadDim;  // == linearValueHeadDim
    uint32_t localProj = nLocalHeads * headDim;
    uint32_t convKernelK = _c.linearConvKernelDim;
    if (convKernelK < 2) {
        throw std::runtime_error("ForwardAttnLinearKda: paged conv kernels require kernelDim>=2");
    }

    // Step 1: per-weight projections (q/k/v + b + f_a->f_b + g_a->g_b two-stage chains).
    XTensor &q = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    XTensor &k = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    XTensor &v = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    XTensor &b = rt.GetTensor({m, nLocalHeads}, hiddenState.dtype, DBG_LOC);
    XTensor &fa = rt.GetTensor({m, headDim}, hiddenState.dtype, DBG_LOC);    // f_a replicated
    XTensor &g1 = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);  // f_b column-parallel
    XTensor &ga = rt.GetTensor({m, headDim}, hiddenState.dtype, DBG_LOC);    // g_a replicated
    XTensor &g2 = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);  // g_b column-parallel
    XliteOpMatmul(rt, hiddenState, linearInProjQ[layer].weight, q);
    XliteOpMatmul(rt, hiddenState, linearInProjK[layer].weight, k);
    XliteOpMatmul(rt, hiddenState, linearInProjV[layer].weight, v);
    XliteOpMatmul(rt, hiddenState, linearInProjB[layer].weight, b);
    XliteOpMatmul(rt, hiddenState, linearInProjFA[layer].weight, fa);
    XliteOpMatmul(rt, fa, linearFBProj[layer].weight, g1);
    XliteOpMatmul(rt, hiddenState, linearInProjGA[layer].weight, ga);
    XliteOpMatmul(rt, ga, linearGBProj[layer].weight, g2);
    rt.PutTensor(fa);
    rt.PutTensor(ga);

    // Step 2: causal conv1d + SiLU. The native SD pool page interleaves q|k|v per
    // timestep row ([K-1, 3*localProj] row-major); each stream passes the full page
    // with stateLayout=2 and a channel offset (kernel: r*stateRowStride + c).
    // b/g1 stay RAW -the recurrent kernel applies beta/decay internally.
    XTensor &convQ = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    XTensor &convK = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    XTensor &convV = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    auto conv1dStep = [&](uint32_t chanOff, XTensor &inputRaw, XTensor &weight, XTensor &output) {
        if (prefill) {
            XliteOpConv1dAndSiLUPrefillPaged(
                rt, convState, inputRaw, weight, output, rt._gdnConvIndices.at(layer),
                rt._gdnQueryStarts.at(layer), rt._gdnConvInitial.at(layer), 2, chanOff);
        } else {
            XliteOpConv1dAndSiLUPaged(rt, convState, inputRaw, weight, output,
                                      rt._gdnConvIndices.at(layer), nullptr, 0, false, 2, chanOff);
        }
    };
    if (!rt.IsDummyRuntime()) {
        conv1dStep(0, q, linearQConv1d[layer], convQ);
        conv1dStep(localProj, k, linearKConv1d[layer], convK);
        conv1dStep(2 * localProj, v, linearVConv1d[layer], convV);
    }
    rt.PutTensor(q);
    rt.PutTensor(k);
    rt.PutTensor(v);

    // Step 3: recurrent gated delta rule (decay-first). The kernel L2-norms q/k and applies
    // scale=headDim**-0.5 internally; raw b/g1 are sigmoid'd inside the kernel with the
    // gateLowerBound-bounded safe_gate decay.
    XTensor &core = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    if (prefill && !rt.IsDummyRuntime()) {
        XliteOpRecurrentGatedDeltaRuleKdaPrefillPaged(
            rt, convQ, convK, convV, b, g1, linearALog[layer], linearDtBias[layer], ssmState, core,
            rt._gdnSsmIndices.at(layer), rt._gdnQueryStarts.at(layer), rt._gdnSsmInitial.at(layer),
            nLocalHeads, nLocalHeads, headDim, headDim,
            1.0f / std::sqrt(static_cast<float>(headDim)), _c.gateLowerBound, _c.normEps);
    } else {
        XliteOpRecurrentGatedDeltaRuleKdaPaged(
            rt, convQ, convK, convV, b, g1, linearALog[layer], linearDtBias[layer], ssmState, core,
            rt.IsDummyRuntime() ? nullptr : &rt._gdnSsmIndices.at(layer), batch, nLocalHeads,
            nLocalHeads, headDim, headDim, 1.0f / std::sqrt(static_cast<float>(headDim)),
            _c.gateLowerBound, _c.normEps);
    }
    rt.PutTensor(convQ);
    rt.PutTensor(convK);
    rt.PutTensor(convV);
    rt.PutTensor(b);
    rt.PutTensor(g1);

    // Step 4: o_norm(core) * sigmoid(g2).
    XTensor &gated = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
    {
        XTensor &normed = rt.GetTensor({m, localProj}, hiddenState.dtype, DBG_LOC);
        XliteOpRmsNorm(rt, core, linearNorm[layer], normed, _c.normEps, headDim, true, XTensor(),
                       nLocalHeads);
        XliteOpSigmoidGateMul(rt, normed, g2, gated);
        rt.PutTensor(normed);
        rt.PutTensor(g2);
        rt.PutTensor(core);
    }

    // Step 5: output projection + TP reduction. ReduceScatter only comes from the
    // MHC SP loop; the naive MHC path uses all-reduce.
    {
        ForwardLinear(rt, layer, gated, linearOutProj, hiddenState);
        rt.PutTensor(gated);

        if (_c.defTpSize > 1) {
            if (rt.multiTaskParallel) {
                rt.NotifyRecordPeerStream();
            }
            if (rt.enableCommOptimize) {
                XliteOpReduceScatter(rt, rt.hiddenStatePad, rt.hiddenStateSlice, TP, false,
                                     DBG_LOC);
            } else {
                XliteOpAllReduceSum(rt, hiddenState, hiddenState, TP, false, DBG_LOC);
            }
        }
    }
}

// GLM5 sparse-MLA indexer (kpool-compressed, no RoPE). k path: wk(x) -> k_norm (LayerNorm,
// fp32); gate path: kpool_compress_gate(x) fp32; weights = weights_proj(x) scaled by
// n_heads**-0.5; q = wq_b(qc). On kpool layers the 4-token sliding-window softmax compress
// writes the paged indexer cache + tail-ring spill, then pool-granularity topk fills
// rt.dsaPerLayerTopk with width indexTopK + kpool - 1 (PKI causal tail packed). Short
// sequences take the full-attention path (no sparse selection).
void XModel::ForwardAttnIndexerKpool(XRuntime &rt, uint32_t layer, XTensor &hiddenState,
                                     XTensor &attnNormQc, std::vector<XTensor> &layerCache)
{
    // Cache tuple arity is validated per-layer in CheckForwardParam (hasTail ? 4 : 3);
    // bind the tail ring conditionally so a non-kpool config cannot index out of bounds.
    const bool hasTail = _c.indexKpoolCompress && _c.indexKpool > 1;
    if (layerCache.size() < (hasTail ? 4u : 3u)) {
        throw std::runtime_error(
            "ForwardAttnIndexerKpool: MLA cache tuple must match kpool config (hasTail ? 4 : 3)");
    }
    XTensor &indexKCache = layerCache[2];
    XTensor *tailCache = hasTail ? &layerCache[3] : nullptr;
    uint32_t m = hiddenState.shape[0];
    // Indexer q = wq_b(qr); wq_b is replicated (full nHeads), so no TP shard on heads.
    XTensor &q = rt.GetTensor({m, _c.indexNHeads * _c.indexHeadDim}, hiddenState.dtype, DBG_LOC);
    ForwardLinear(rt, layer, attnNormQc, indexQB, q);
    // k path: wk(x) -> k_norm -> k. Indexer weights are bound fp32 (native
    // process_weights_after_loading casts wk/weights_proj/gate to fp32), so the
    // matmul takes the bf16-in/fp32-weight path with fp32 accumulation;
    // k_norm is a bf16-in/fp32-out LayerNorm (native computes k in fp32).
    XTensor &wkOut = rt.GetTensor({m, _c.indexHeadDim}, hiddenState.dtype, DBG_LOC);
    // Indexer weights are bound fp32/ND (native casts wk/gate/weights_proj to fp32);
    // do NOT forward global weightNZ — it faults on ND fp32 (see ForwardAttnCXACommon).
    XliteOpMatmul(rt, hiddenState, indexWK[layer], wkOut);
    XTensor &k = rt.GetTensor({m, _c.indexHeadDim}, FP32, DBG_LOC);
    XliteOpLayerNorm(rt, wkOut, indexKNorm[layer], indexKNormBias[layer], k, _c.normEps,
                     _c.indexHeadDim);
    rt.PutTensor(wkOut);
    // gate path: kpool_compress_gate(x) in fp32 (native: x.float() @ W_f32).
    XTensor &gate = rt.GetTensor({m, _c.indexHeadDim}, FP32, DBG_LOC);
    XliteOpMatmul(rt, hiddenState, indexKpoolGate[layer], gate);
    // weights = weights_proj(x) cast to the query dtype (native semantics), then
    // scaled by (n_heads ** -0.5).
    XTensor &weights = rt.GetTensor({m, _c.indexNHeads}, hiddenState.dtype, DBG_LOC);
    XliteOpMatmul(rt, hiddenState, indexWeightsProj[layer], weights);
    XliteOpMuls(rt, weights, 1.0f / std::sqrt(static_cast<float>(_c.indexNHeads)), weights);

    // 4-token sliding-window softmax compress into the paged pool cache + tail
    // ring spill. The kernels derive all bookkeeping from standard metadata:
    // pooled write slot = mainSlot/kpool (slotMapping[0] is the main-KV token
    // slot table), spill slot = tailBlock[req]*cap + pos%cap, seqLen from
    // cachedLens + lens (queryStartLoc[l]/lens[l] = layer's request start/length).
    if (hasTail) {
        XliteOpKpoolTailCompressAndSpill(
            rt, *tailCache, indexKCache, k, gate, indexKpoolApe[layer], rt._attnPosition,
            rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens, rt._attnSlotMapping[0],
            rt._attnBlockTables.back(), _c.indexHeadDim, _c.indexKpool, _c.blockSizes[0]);
    }
    rt.PutTensor(k);
    rt.PutTensor(gate);

    // Sparse selection via the shared IndexerTopK in compressed-block (pool) space:
    // kCache rows are kpool-token pooled entries, topK is in pool units, packTail
    // expands each selected pool to its kpool tokens + the PKI causal tail
    // (width = topK + kpool - 1, native glm5_next_lightning_indexer contract).
    // Gate on the actual KV length (cachedLens + lens), not the block table
    // capacity; short sequences take the full-attention path.
    uint32_t maxKvLen = 0;
    if (rt._hostLens.size() != rt._batch || rt._cachedLensHost.size() != rt._batch) {
        throw std::runtime_error(
            "ForwardAttnIndexerKpool: host lens not populated; PrepareAttn must run first");
    }
    for (uint32_t i = 0; i < rt._batch; ++i) {
        maxKvLen = std::max(maxKvLen, rt._hostLens[i] + rt._cachedLensHost[i]);
    }
    bool isLong = maxKvLen > _c.indexTopK;
    if (!isLong || !_c.indexKpoolCompress || _c.indexKpool <= 1) {
        rt.dsaPerLayerTopk = nullptr;
        rt.PutTensor(q);
        rt.PutTensor(weights);
        return;
    }
    // Pack-tail pitch is allocated and pre-filled (-1) in InitAttn.
    uint32_t poolTopK = _c.indexTopK / _c.indexKpool;
    rt._dsaTopkBuffer.View({m, rt._dsaTopkStride});
    rt.dsaPerLayerTopk = &rt._dsaTopkBuffer;
    q.View({m, _c.indexNHeads, _c.indexHeadDim});
    auto &scores = rt.GetTensor({2 * rt.aicNum * MAX_INDEXER_Q_TILE_LEN, MAX_INDEXER_KV_TILE_LEN},
                                hiddenState.dtype, DBG_LOC);
    auto &lastTopk = rt.GetTensor({m, 2 * poolTopK}, INT32, DBG_LOC);
    XliteOpIndexerTopK(rt, q, indexKCache, weights, scores, lastTopk, _dsaSeqPositions,
                       rt._dsaTopkBuffer, rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens,
                       rt._attnBlockTables[0], _sync, _c.indexNHeads, _c.indexHeadDim,
                       _c.blockSizes[1], rt._batch, poolTopK, 0, XTensor(), _c.indexKpool,
                       rt._indexerKvSplit, rt._indexerQTile, /*packTail=*/1, /*reluQk=*/0);
    rt.PutTensor(lastTopk);
    rt.PutTensor(scores);
    rt.PutTensor(q);
    rt.PutTensor(weights);
}

// V4.1 role predicates: empty v41Roles ⇒ V4 ratio-driven path (byte-identical).
// When populated, LayerHasIndexer follows is_index_source, LayerHasCompress
// follows is_kv_source; overlap is always 0 (V4.1 has no second compressor).
// Read-path sites stay ratio-driven: every ratio>0 layer reads compress_kv.
bool XModel::IsV41() const
{
    return !_c.v41Roles.empty();
}

bool XModel::LayerHasIndexer(uint32_t layer) const
{
    if (IsV41()) {
        return layer < _c.v41Roles.size() && _c.v41Roles[layer].isIndexSource;
    }
    uint32_t ratio = _c.compressRatios.empty() ? 0 : _c.compressRatios[layer];
    return ratio == 4;
}

bool XModel::LayerHasCompress(uint32_t layer) const
{
    if (IsV41()) {
        return layer < _c.v41Roles.size() && _c.v41Roles[layer].isKvSource;
    }
    uint32_t ratio = _c.compressRatios.empty() ? 0 : _c.compressRatios[layer];
    return ratio != 0;
}

uint32_t XModel::LayerOverlap(uint32_t layer) const
{
    if (IsV41()) {
        return 0;  // V4.1 has no ratio==4 layers; index-K derives from latent.
    }
    uint32_t ratio = _c.compressRatios.empty() ? 0 : _c.compressRatios[layer];
    return ratio == 4 ? 1 : 0;
}

uint32_t XModel::LayerCoff(uint32_t layer) const
{
    return 1 + LayerOverlap(layer);
}

std::tuple<XTensor &, XTensor &, XTensor *> XModel::ForwardAttnCXACommon(
    XRuntime &rt, uint32_t layer, std::vector<XTensor> &kvCache, XTensor &freqsCis,
    XTensor &hiddenState)
{
    uint32_t nLocalHeads = _c.nHeads / _c.defTpSize;
    XTensor &qr = rt.GetTensor({hiddenState.shape[0], _c.qLoraRank}, hiddenState.dtype, DBG_LOC);
    XTensor &q =
        rt.GetTensor({hiddenState.shape[0], nLocalHeads, _c.headDim}, hiddenState.dtype, DBG_LOC);
    XTensor &kv = rt.GetTensor({hiddenState.shape[0], _c.headDim}, hiddenState.dtype, DBG_LOC);
    // V4.1 kv-source layers thread the pre-rope compressor latent out to the
    // indexer (index-K derives from it). nullptr on V4 and non-kv-source layers.
    XTensor *latent = nullptr;

    ForwardLinear(rt, layer, hiddenState, attnWqA, qr);
    ForwardLinear(rt, layer, hiddenState, attnWKv, kv);

    XliteOpRmsNorm(rt, qr, mlaQNorm[layer], qr, _c.normEps, _c.qLoraRank);
    XliteOpRmsNorm(rt, kv, mlaKVNorm[layer], kv, _c.normEps, _c.headDim);

    XliteOpRopeComplexAndCache(
        rt, 1, _c.headDim, _c.ropeHeadDim, _c.headDim - _c.ropeHeadDim, _c.headDim, kv, freqsCis,
        rt._attnPosition, _c.blockSizes[CXA_SWA_KV], kvCache[CXA_SWA_KV],
        LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_SWA_KV), true);
    // Compressor write gate: V4 writes on every ratio>0 layer; V4.1 only on
    // is_kv_source layers (consumers alias the source plane and skip).
    if (LayerHasCompress(layer)) {
        uint32_t ratio = _c.compressRatios[layer];
        uint32_t batchedTokens = hiddenState.shape[0];
        XTensor &compSlotTensor =
            LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_COMPRESS_KV);

        if (ratio == 1) {
            // V4.1 ratio==1 bypass (compressor-as-identity): norm(wkv(x)) →
            // rope → write cache, no wgate/state. Reuses Matmul + RmsNorm +
            // RopeComplexAndCache (the same paged write as the SWA path above);
            // doRotate=false (no QuaRot scaling). Thread the latent out before
            // the in-place rope scatter (rope never writes back its input).
            latent = &rt.GetTensor({batchedTokens, _c.headDim}, BF16, DBG_LOC);
            XliteOpMatmul(rt, hiddenState, compWKv[layer], *latent);
            XliteOpRmsNorm(rt, *latent, compNorm[layer], *latent, _c.normEps, _c.headDim);
            XliteOpRopeComplexAndCache(
                rt, 1, _c.headDim, _c.ropeHeadDim, _c.headDim - _c.ropeHeadDim, _c.headDim, *latent,
                freqsCis, rt._attnPosition,
                StorageBlockSize(kvCache[CXA_COMPRESS_KV], _c.blockSizes[CXA_COMPRESS_KV]),
                kvCache[CXA_COMPRESS_KV], compSlotTensor, true, false);
            // Indexer consumes latent after Common returns; put it then.
        } else {
            uint32_t overlap = LayerOverlap(layer);
            uint32_t coff = 1 + overlap;
            uint32_t fullDim = coff * _c.headDim;
            uint32_t batch = rt._batch;

            XTensor &compKv = rt.GetTensor({batchedTokens, fullDim}, FP32, DBG_LOC);
            XTensor &compScore = rt.GetTensor({batchedTokens, fullDim}, FP32, DBG_LOC);
            // compWKv/wGate are FP32 (never NZ-converted); matmul_float reads ND, so
            // do NOT forward global weightNZ — it faults on ND fp32.
            XliteOpMatmul(rt, hiddenState, compWKv[layer], compKv);
            XliteOpMatmul(rt, hiddenState, compWGate[layer], compScore);

            const XTensor &compPosTensor = CompressorPositions(rt, ratio);
            uint32_t nTotalBlocks = compPosTensor.shape[0];

            XTensor &weightedSum = rt.GetTensor({nTotalBlocks, _c.headDim}, BF16, DBG_LOC);
            // Per-layer storage block size — see StorageBlockSize above.
            const XTensor &stateCache = kvCache[CXA_STATE];
            uint32_t stateBs = StorageBlockSize(stateCache, _c.blockSizes[CXA_STATE]);
            XliteOpCompressor(
                rt, compKv, compScore, compApe[layer], compNorm[layer], freqsCis, weightedSum,
                rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens, batch, nTotalBlocks, ratio,
                overlap, _c.headDim, _c.ropeHeadDim, _c.normEps, kvCache[CXA_COMPRESS_KV],
                compPosTensor, compSlotTensor,
                StorageBlockSize(kvCache[CXA_COMPRESS_KV], _c.blockSizes[CXA_COMPRESS_KV]),
                kvCache[CXA_STATE],
                LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_STATE),
                LayerPlane(rt._attnBlockTablesPerLayer, rt._attnBlockTables, layer, CXA_STATE),
                stateBs);
            rt.PutTensor(compKv);
            rt.PutTensor(compScore);
            // V4.1 threads the pre-rope weightedSum to the indexer; V4 puts it
            // (the V4 indexer recomputes K from a second idxComp compressor).
            if (IsV41()) {
                latent = &weightedSum;
            } else {
                rt.PutTensor(weightedSum);
            }
        }
    }

    ForwardLinear(rt, layer, qr, mlaQB, q);

    q.View({hiddenState.shape[0], nLocalHeads * _c.headDim});
    // V4 applies a weightless per-head Q RMSNorm after wq_b; V4.1 has no
    // post-wq_b norm — applying one erases q's per-head magnitude.
    if (!IsV41()) {
        XliteOpRmsNorm(rt, q, XTensor(), q, _c.normEps, _c.headDim, true, XTensor(), nLocalHeads);
    }
    q.View({hiddenState.shape[0], nLocalHeads, _c.headDim});

    XliteOpRopeComplex(rt, nLocalHeads, _c.headDim, _c.headDim, _c.ropeHeadDim,
                       _c.headDim - _c.ropeHeadDim, _c.headDim - _c.ropeHeadDim, q, freqsCis,
                       rt._attnPosition, q, false, true);
    rt.PutTensor(kv);
    return {qr, q, latent};
}

XTensor *XModel::ForwardAttnCXAIndexer(XRuntime &rt, uint32_t layer, XTensor &hiddenState,
                                       XTensor &qr, std::vector<XTensor> &kvCache,
                                       XTensor &freqsCis, XTensor *latent)
{
    uint32_t ratio = _c.compressRatios[layer];
    uint32_t indexerHeadDim = _c.indexHeadDim;
    uint32_t batch = rt._batch;
    uint32_t batchedTokens = hiddenState.shape[0];
    // LI-C8 (Path B): compressor ropes weightedSum in place (uniform row scale
    // absorbed by per-row quant scale, so no rotate); Q's rotate factor folds
    // into scaledWeights via quant_q_c8; topk runs its int8 branch.
    const bool c8 = !_c.indexC8Mask.empty() && _c.indexC8Mask[layer];

    // ---- index-K write ----
    // V4: K from a dedicated second idxComp compressor on the raw hiddenState.
    // V4.1: k_norm(wk(latent)) → partial RoPE → int8+scale; a consumer
    // index-source layer aliases the source's k_cache and skips the write.
    const bool isV41 = IsV41();
    if (isV41) {
        if (latent != nullptr) {
            // latent rows = nTotalBlocks (ratio-2 weightedSum) or batchedTokens
            // (ratio-1 bypass, 1:1). wk: [headDim, indexHeadDim] bf16.
            uint32_t nKRows = static_cast<uint32_t>(latent->shape[0]);
            XTensor &k = rt.GetTensor({nKRows, indexerHeadDim}, BF16, DBG_LOC);
            XliteOpMatmul(rt, *latent, idxWK[layer], k);
            XliteOpRmsNorm(rt, k, idxKNorm[layer], k, _c.normEps, indexerHeadDim);
            // Partial RoPE at the compressed source positions (token-pos /
            // ratio); doRotate=false — no 1/sqrt scaling on the write path.
            XTensor &compPos = CompressorPositionsRef(rt, ratio);
            XliteOpRopeComplex(rt, 1, indexerHeadDim, indexerHeadDim, _c.ropeHeadDim,
                               indexerHeadDim - _c.ropeHeadDim, indexerHeadDim - _c.ropeHeadDim, k,
                               freqsCis, compPos, k, false, true, 0, false);
            // Fused int8-K + fp16-scale write into the paged index-K cache;
            // storage block size is per-ratio (see StorageBlockSize above).
            XliteOpQuantCacheC8(
                rt, k,
                LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_INDEXER_K),
                kvCache[CXA_INDEXER_K], kvCache[CXA_INDEXER_K_SCALE],
                StorageBlockSize(kvCache[CXA_INDEXER_K], _c.blockSizes[CXA_INDEXER_K]));
            rt.PutTensor(k);
        }
        // else: consumer index-source layer — skip index-K write (aliased).
    } else {
        // V4: dedicated idxComp compressor (ratio==4 layers).
        uint32_t overlap = LayerOverlap(layer);
        uint32_t coff = 1 + overlap;
        uint32_t fullDim = coff * indexerHeadDim;

        // wkv / wgate GEMMs
        XTensor &idxCompKv = rt.GetTensor({batchedTokens, fullDim}, FP32, DBG_LOC);
        XTensor &idxCompScore = rt.GetTensor({batchedTokens, fullDim}, FP32, DBG_LOC);
        // FP32 ND weights — weightNZ must be false (see ForwardAttnCXACommon).
        XliteOpMatmul(rt, hiddenState, idxCompWKv[layer], idxCompKv);
        XliteOpMatmul(rt, hiddenState, idxCompWGate[layer], idxCompScore);

        // nTotalBlocks from the row's host-computed INDEXER_K slot_mapping length.
        uint32_t nTotalBlocks =
            LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_INDEXER_K)
                .shape[0];

        XTensor &idxWeightedSum = rt.GetTensor({nTotalBlocks, indexerHeadDim}, BF16, DBG_LOC);
        // C8 mode: absent compressKv (nullptr) — in-place rope leaves weightedSum
        // un-rotated for quant_cache_c8.
        XTensor emptyCompressKv;
        XliteOpCompressor(
            rt, idxCompKv, idxCompScore, idxCompApe[layer], idxCompNorm[layer], freqsCis,
            idxWeightedSum, rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens, batch,
            nTotalBlocks, ratio, overlap, indexerHeadDim, _c.ropeHeadDim, _c.normEps,
            c8 ? emptyCompressKv : kvCache[CXA_INDEXER_K], CompressorPositions(rt, ratio),
            LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_INDEXER_K),
            StorageBlockSize(kvCache[CXA_INDEXER_K], _c.blockSizes[CXA_INDEXER_K]),
            kvCache[CXA_INDEXER_STATE],
            LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_INDEXER_STATE),
            LayerPlane(rt._attnBlockTablesPerLayer, rt._attnBlockTables, layer, CXA_INDEXER_STATE),
            _c.blockSizes[CXA_INDEXER_STATE], !c8);
        if (c8) {
            XliteOpQuantCacheC8(
                rt, idxWeightedSum,
                LayerPlane(rt._attnSlotMappingPerLayer, rt._attnSlotMapping, layer, CXA_INDEXER_K),
                kvCache[CXA_INDEXER_K], kvCache[CXA_INDEXER_K_SCALE],
                StorageBlockSize(kvCache[CXA_INDEXER_K], _c.blockSizes[CXA_INDEXER_K]));
        }

        rt.PutTensor(idxWeightedSum);
        rt.PutTensor(idxCompKv);
        rt.PutTensor(idxCompScore);
    }

    const uint32_t idxNHeads = _c.indexNHeads;
    const uint32_t maxNumBlocks =
        LayerPlane(rt._attnBlockTablesPerLayer, rt._attnBlockTables, layer, CXA_INDEXER_K).shape[1];
    // isLong counts compressed positions in the cache: maxNumBlocks * storage.
    const uint32_t indexerBs =
        StorageBlockSize(kvCache[CXA_INDEXER_K], _c.blockSizes[CXA_INDEXER_K]);
    const bool isLong = static_cast<uint64_t>(maxNumBlocks) * indexerBs > _c.indexTopK;
    if (!isLong) {
        // Short seq: nullptr → XliteOpCXA dense branch. Indexer K was still
        // written above (V4) / by the kv-source layer (V4.1).
        // Reset the cross-layer topk carry so short-context consumers fall
        // back to dense instead of reusing a stale carried topk.
        rt.dsaPerLayerTopk = nullptr;
        return nullptr;
    }

    // Indexer Q. C8: un-rotated (doRotate=false, no nope Muls) — the uniform
    // 1/sqrt(head_dim) factor folds into scaledWeights, so int8 scores differ
    // from float only by a per-query constant (ranking/ReLU unaffected).
    XTensor &idxQ =
        rt.GetTensor({batchedTokens, idxNHeads * indexerHeadDim}, hiddenState.dtype, DBG_LOC);
    ForwardLinear(rt, layer, qr, idxWqB, idxQ);
    const float rotateScale = 1.0f / std::sqrt(static_cast<float>(indexerHeadDim));
    XliteOpRopeComplex(rt, idxNHeads, indexerHeadDim, indexerHeadDim, _c.ropeHeadDim,
                       indexerHeadDim - _c.ropeHeadDim, indexerHeadDim - _c.ropeHeadDim, idxQ,
                       freqsCis, rt._attnPosition, idxQ, false, true, 0, !c8);
    idxQ.View({static_cast<size_t>(batchedTokens) * idxNHeads, indexerHeadDim});
    if (!c8) {
        // Scale the nope region; the rope region is scaled by doRotate inside the rope op.
        const uint32_t nopeDim = indexerHeadDim - _c.ropeHeadDim;
        XliteOpMuls(rt, idxQ, rotateScale, idxQ, 0, nopeDim);
        idxQ.View(
            {static_cast<size_t>(batchedTokens), static_cast<size_t>(idxNHeads) * indexerHeadDim});
    }

    // topkIndices: V4.1 uses the persistent _dsaTopkBuffer carry (consumers
    // reuse it via rt.dsaPerLayerTopk); V4 has no sparse consumers and keeps
    // the pooled GetTensor path. View keeps the buffer 2D [bt, indexTopK].
    XTensor &topkIndices = [&]() -> XTensor & {
        if (IsV41()) {
            rt._dsaTopkBuffer.View(static_cast<size_t>(batchedTokens));
            rt.dsaPerLayerTopk = &rt._dsaTopkBuffer;
            return rt._dsaTopkBuffer;
        }
        return rt.GetTensor({batchedTokens, _c.indexTopK}, INT32, DBG_LOC);
    }();
    XTensor &lastTopk = rt.GetTensor({batchedTokens, 2 * _c.indexTopK}, INT32, DBG_LOC);
    XTensor &idxWeight = rt.GetTensor({batchedTokens, idxNHeads}, hiddenState.dtype, DBG_LOC);
    XliteOpMatmul(rt, hiddenState, idxWeightsProj[layer], idxWeight);
    XliteOpMuls(rt, idxWeight, _dsaIndexerScale, idxWeight);

    XTensor *q8 = nullptr;
    XTensor *scaledWeights = nullptr;
    if (c8) {
        // Explicit vector form: View({n}) binds View(size_t, dim=0) and inflates numel.
        idxWeight.View(std::vector<size_t>{static_cast<size_t>(batchedTokens) * idxNHeads});
        q8 = &rt.GetTensor(idxQ.shape, INT8, DBG_LOC);
        scaledWeights = &rt.GetTensor({batchedTokens, idxNHeads}, FP16, DBG_LOC);
        XliteOpQuantQC8(rt, idxQ, idxWeight, *q8, *scaledWeights, rotateScale);
    }

    // The int8 topk branch requires fp32 score workspace.
    XTensor &scores =
        rt.GetTensor({2 * rt.aicNum * MAX_INDEXER_Q_TILE_LEN, MAX_INDEXER_KV_TILE_LEN},
                     c8 ? FP32 : hiddenState.dtype, DBG_LOC);
    // Candidate pre-filter mode: 1 = source (emit candidate block IDs), 2 =
    // filter (mask non-candidate scores to -inf before topk), 0 = off (V4,
    // layers before the source, or feature disabled).
    uint32_t candidateMode = 0;
    if (_c.candidateTopkBlocks > 0 && layer < _c.v41Roles.size()) {
        if (_c.v41Roles[layer].isCandidateSource) {
            candidateMode = 1;
        } else if (_c.v41Roles[layer].usesCandidateFilter) {
            candidateMode = 2;
        }
    }
    // Mode-1 relay workspace: block-level topk ping-pongs through GM across the
    // tile's KV chunks. Only the source layer allocates it; others pass empty.
    XTensor candidateRelayEmpty;
    XTensor *candidateRelay = &candidateRelayEmpty;
    if (candidateMode == 1) {
        candidateRelay = &rt.GetTensor({batchedTokens, 2 * _c.candidateTopkBlocks}, INT32, DBG_LOC);
    }
    // The kernel's paged walk addresses cache pages (blockTable[p/blockSize],
    // kCacheStride clamp), so blockSize must equal the cache's storage page
    // size — per-ratio in V4.1 (block_size // ratio), equal to config in V4.
    XliteOpIndexerTopK(
        rt, c8 ? *q8 : idxQ, kvCache[CXA_INDEXER_K], c8 ? *scaledWeights : idxWeight, scores,
        lastTopk, _dsaSeqPositions, topkIndices, rt._attnQueryStartLoc, rt._attnLens,
        rt._attnCachedLens,
        LayerPlane(rt._attnBlockTablesPerLayer, rt._attnBlockTables, layer, CXA_INDEXER_K), _sync,
        idxNHeads, indexerHeadDim,
        StorageBlockSize(kvCache[CXA_INDEXER_K], _c.blockSizes[CXA_INDEXER_K]), batch, _c.indexTopK,
        0, c8 ? kvCache[CXA_INDEXER_K_SCALE] : XTensor(), ratio, rt._indexerKvSplit,
        rt._indexerQTile, 0, 1, 0, rt._cxaCandidateBuffer, *candidateRelay, candidateMode,
        _c.candidateTopkBlocks, _c.candidateBlockSize);

    rt.PutTensor(idxQ);
    rt.PutTensor(idxWeight);
    rt.PutTensor(scores);
    rt.PutTensor(lastTopk);
    if (candidateMode == 1) {
        rt.PutTensor(*candidateRelay);
    }
    if (q8 != nullptr) {
        rt.PutTensor(*q8);
        rt.PutTensor(*scaledWeights);
    }

    return &topkIndices;
}

void XModel::ForwardAttnCXA(XRuntime &rt, uint32_t layer, std::vector<XTensor> &kvCache,
                            XTensor &freqsCis, XTensor &hiddenState)
{
    uint32_t nLocalHeads = _c.nHeads / _c.defTpSize;
    uint32_t nLocalGroups = _c.oGroups / _c.defTpSize;
    auto [qr, q, latent] = ForwardAttnCXACommon(rt, layer, kvCache, freqsCis, hiddenState);
    XTensor *pTopkIndices = nullptr;
    if (LayerHasIndexer(layer)) {
        pTopkIndices = ForwardAttnCXAIndexer(rt, layer, hiddenState, qr, kvCache, freqsCis, latent);
    } else if (IsV41() && rt.dsaPerLayerTopk != nullptr && _c.compressRatios[layer] > 0) {
        // Consumer layer (ratio>0): reuse the source's carried topk from the
        // persistent buffer; ratio==0 layers are full attention, never sparse.
        pTopkIndices = rt.dsaPerLayerTopk;
    }

    XTensor &o =
        rt.GetTensor({hiddenState.shape[0], nLocalHeads, _c.headDim}, hiddenState.dtype, DBG_LOC);
    uint32_t swaSegWidth = _c.windowSize + XLITE_MAX_M0 + K_BLOCK_SIZE_2B;
    // Compressed-KV read width: the score workspace must hold ALL kvRaw
    // compressed positions (topkIndices index into the full score row; the
    // sparse QK/SV walk is never bounded by indexTopK), not just indexTopK.
    uint32_t ratio = _c.compressRatios[layer];
    uint32_t kvRaw = ratio == 0 ? 0 : rt._maxTotalLens / ratio;
    uint32_t kvsize = kvRaw;
    kvsize = ROUND_UP(kvsize, 4 * CXA_SVCK0);
    XTensor emptyBt;
    // Read path walks the idx2 paged block_table (host-carried, no per-ratio
    // lookup): the kernel bounds its walk by compressRatio, so one padded pool
    // table serves every ratio.
    XTensor *compressBt =
        (_c.compressRatios[layer] > 0)
            ? &LayerPlane(rt._attnBlockTablesPerLayer, rt._attnBlockTables, layer, CXA_COMPRESS_KV)
            : nullptr;
    XTensor &swaBt =
        LayerPlane(rt._attnBlockTablesPerLayer, rt._attnBlockTables, layer, CXA_SWA_KV);
    const uint32_t swaBs = _c.blockSizes[CXA_SWA_KV];
    const uint32_t compBs =
        StorageBlockSize(kvCache[CXA_COMPRESS_KV], _c.blockSizes[CXA_COMPRESS_KV]);
    // Route, in priority order: dense-gather → non-flash → flash.
    const uint32_t scoreRowWidth = swaSegWidth + kvsize;
    static const uint32_t flashThreshold = [] {
        const char *e = std::getenv("XLITE_FLASH_THRESHOLD");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10))
                 : static_cast<uint32_t>(MAX_SOFTMAX_PINGPONG_LEN);
    }();
    const bool useFlash = (ratio != 0 && scoreRowWidth > flashThreshold);
    // Dense-gather: gather the compress top-k into a contiguous cache, then run
    // the dense CXA branch (no block table, no top-k mask, clamped to
    // indexTopK). Needs an indexer selection (long seq), decode/MTP-shaped
    // steps, and the gather/kernel alignment contracts; gates off when kvRaw
    // is too short for the gather copy to pay off (2x indexTopK break-even).
    const uint64_t denseMinCandidates = 2ull * _c.indexTopK;
    const bool useDense =
        pTopkIndices != nullptr && ratio != 0 && _c.indexTopK > 0 &&
        rt._maxQueryLen <= XLITE_SMALL_PREFILL_THRESHOLD && _c.indexTopK % (4 * CXA_SVCK0) == 0 &&
        compBs % GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP == 0 && kvRaw > denseMinCandidates;
    if (useDense) {
        XTensor &kDense = rt.GetTensor({hiddenState.shape[0], _c.indexTopK, _c.headDim},
                                       hiddenState.dtype, DBG_LOC);
        // NoPE gather variant: single compress-K channel, SWA stays paged in CXA.
        XliteOpGatherSparseKVCache(rt, kvCache[CXA_COMPRESS_KV], XTensor(), *compressBt,
                                   *pTopkIndices, rt._attnQueryStartLoc, rt._attnLens,
                                   rt._attnCachedLens, kDense, XTensor(), rt._batch, _c.indexTopK,
                                   compBs, _c.headDim, 0, 1, ratio);
        const uint32_t kvsizeDense = ROUND_UP(_c.indexTopK, 4 * CXA_SVCK0);
        XTensor &scores = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, swaSegWidth + kvsizeDense},
                                       hiddenState.dtype, DBG_LOC);
        XliteOpCXA(rt, q, kvCache[CXA_SWA_KV], kDense, swaBt, *compressBt, swaBs, compBs,
                   attnSink[layer], scores, o, rt._batch, rt._attnQueryStartLoc, rt._attnLens,
                   rt._attnCachedLens, nLocalHeads, _c.headDim, _c.softmaxScale, _c.windowSize,
                   kvsizeDense, ratio, _c.indexTopK, XTensor(), true);
        rt.PutTensor(scores);
        rt.PutTensor(kDense);
    } else if (!useFlash) {
        XTensor &scores =
            rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, scoreRowWidth}, hiddenState.dtype, DBG_LOC);
        XliteOpCXA(rt, q, kvCache[CXA_SWA_KV], kvCache[CXA_COMPRESS_KV], swaBt,
                   compressBt ? *compressBt : emptyBt, swaBs, compBs, attnSink[layer], scores, o,
                   rt._batch, rt._attnQueryStartLoc, rt._attnLens, rt._attnCachedLens, nLocalHeads,
                   _c.headDim, _c.softmaxScale, _c.windowSize, kvsize, ratio, _c.indexTopK,
                   pTopkIndices == nullptr ? XTensor() : *pTopkIndices, false);
        rt.PutTensor(scores);
    } else {
        // Flash (online-softmax) CXA, sparse (paged) only. Score row =
        // [SWA | compress], swaSegWidth + tileSizeOfCachedKV wide; sv is
        // headDim-wide; max/sum = per-tile stats, lastMax/lastSum the
        // cross-tile merge. Carried + freshly-computed topk both pass through.
        const uint32_t flashQkStride = swaSegWidth + rt._tileSizeOfCachedKV;
        XTensor &qk =
            rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, flashQkStride}, hiddenState.dtype, DBG_LOC);
        XTensor &sv =
            rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, _c.headDim}, hiddenState.dtype, DBG_LOC);
        XTensor &max = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
        XTensor &sum = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
        XTensor &lastMax = rt.GetTensor({hiddenState.shape[0], nLocalHeads}, FP32, DBG_LOC);
        XTensor &lastSum = rt.GetTensor({hiddenState.shape[0], nLocalHeads}, FP32, DBG_LOC);
        XliteOpFlashCXA(rt, q, kvCache[CXA_SWA_KV], kvCache[CXA_COMPRESS_KV], swaBt,
                        compressBt ? *compressBt : emptyBt, swaBs, compBs, attnSink[layer], qk, sv,
                        max, sum, lastMax, lastSum, _sync, o, rt._batch, rt._attnQueryStartLoc,
                        rt._attnLens, rt._attnCachedLens, nLocalHeads, _c.headDim, _c.softmaxScale,
                        _c.windowSize, ratio, _c.indexTopK,
                        pTopkIndices == nullptr ? XTensor() : *pTopkIndices,
                        rt._tileSizeOfCachedKV);
        rt.PutTensor(lastSum);
        rt.PutTensor(lastMax);
        rt.PutTensor(sum);
        rt.PutTensor(max);
        rt.PutTensor(sv);
        rt.PutTensor(qk);
    }

    // Never PutTensor the persistent carry buffer (rt._dsaTopkBuffer is not
    // pooled): the next forward's carry would read freed memory. Only recycle
    // pooled locals.
    if (pTopkIndices && pTopkIndices != &rt._dsaTopkBuffer) {
        rt.PutTensor(*pTopkIndices);
    }
    // Common threaded the V4.1 latent out for the indexer; release it now that
    // the indexer (and the CXA read) are done. V4 never threads (nullptr).
    if (latent != nullptr) {
        rt.PutTensor(*latent);
    }
    rt.PutTensor(q);
    rt.PutTensor(qr);

    XliteOpRopeComplex(rt, nLocalHeads, _c.headDim, _c.headDim, _c.ropeHeadDim,
                       _c.headDim - _c.ropeHeadDim, _c.headDim - _c.ropeHeadDim, o, freqsCis,
                       rt._attnPosition, o, true, true);

    o.View({hiddenState.shape[0], nLocalGroups, nLocalHeads * _c.headDim / nLocalGroups});
    XTensor &oa = rt.GetTensor({hiddenState.shape[0], nLocalGroups * _c.oLoraRank},
                               hiddenState.dtype, DBG_LOC);
    // wo_a is block-diagonal over groups (einsum "bsgd,grd->bsgr"): each output
    // block projects only its own group's heads. A flat matmul is correct only
    // at nLocalGroups==1; the einsum "mht,hdt->mhd" batches the groups in one
    // kernel (packed [N*R,W] weight → [N,R,W]=[h,d,t] for the transpose=0 hdt).
    if (nLocalGroups == 1) {
        XliteOpMatmul(rt, o, attnWoA[layer], oa);
    } else {
        const uint32_t width = nLocalHeads * _c.headDim / nLocalGroups;
        attnWoA[layer].View({nLocalGroups, _c.oLoraRank, width});
        XliteOpEinsumMhtHdtMhd(rt, o, attnWoA[layer], oa,
                               static_cast<uint32_t>(hiddenState.shape[0]), nLocalGroups, width,
                               _c.oLoraRank, /*T=*/-1, /*D=*/-1);
        attnWoA[layer].ResetOriginal();
    }
    rt.PutTensor(o);

    XliteOpMatmul(rt, oa, attnWoB[layer], hiddenState);
    rt.PutTensor(oa);

    if (_c.defTpSize > 1) {
        DispatchAllReduceSum(rt, hiddenState, TP, DBG_LOC);
    }
}

void XModel::ForwardAttn(XRuntime &rt, uint32_t layer, std::vector<std::vector<XTensor>> &kvCache,
                         XTensor &freqsCis, XTensor &hiddenState)
{
    if (IsHybridGdn(_c.attnType)) {
        if (_layerTypes[layer] == XMODEL_LAYER_ATTN_FULL) {
            ForwardAttnMHA(rt, layer, kvCache, freqsCis, hiddenState);
        } else {
            ForwardAttnLinear(rt, layer, kvCache, freqsCis, hiddenState);
        }
    } else if (_c.attnType == XMODEL_ATTN_MLA || _c.attnType == XMODEL_ATTN_DSA) {
        ForwardAttnMLAV2(rt, layer, kvCache, freqsCis, hiddenState);
    } else if (_c.attnType == XMODEL_ATTN_MHA) {
        ForwardAttnMHA(rt, layer, kvCache, freqsCis, hiddenState);
    } else if (_c.attnType == XMODEL_ATTN_HYBRID_KDA) {
        // GLM5 attention only dispatches through ForwardLayersMhc; a call here means a
        // naive/CommOptimize layer loop reached a GLM5 model (must never happen);
        // hcMult>0 routes every entry point to ForwardLayersMhc).
        throw std::runtime_error(std::string(__func__) +
                                 ": GLM5 attention must go through ForwardLayersMhc");
    } else {
        throw std::runtime_error(std::string(__func__) + ": TODO");
    }
}

void XModel::ForwardMLP(XRuntime &rt, uint32_t layer, XTensor &hiddenState,
                        std::vector<MatmulWeight> &upGate, std::vector<MatmulWeight> &down,
                        bool withAllReduce)
{
    size_t m = hiddenState.shape[0], k = hiddenState.shape[1];
    std::vector<size_t> &downShape = down[layer].weight.shape;
    size_t localIntermediateSize = (downShape[0] == k) ? downShape[1] : downShape[0];
    XTensor &h13 = rt.GetTensor({m, localIntermediateSize * 2}, hiddenState.dtype, DBG_LOC);
    XTensor &h2 = rt.GetTensor({m, localIntermediateSize}, hiddenState.dtype, DBG_LOC);

    ForwardLinear(rt, layer, hiddenState, upGate, h13);
    XliteOpSiluAndMul(rt, h13, h2, XTensor(), _c.swigluLimit);
    ForwardLinear(rt, layer, h2, down, hiddenState);

    if (withAllReduce && _c.defTpSize > 1) {
        if (rt.multiTaskParallel) {
            rt.NotifyRecordPeerStream();
        }
        if (!rt.enableMoEAllToAll) {
            if (rt.enableCommOptimize) {
                XliteOpReduceScatter(rt, rt.hiddenStatePad, rt.hiddenStateSlice, TP, false,
                                     DBG_LOC);
            } else {
                DispatchAllReduceSum(rt, hiddenState, TP, DBG_LOC);
            }
        }
    }
    rt.PutTensor(h2);
    rt.PutTensor(h13);
}

std::tuple<XTensor &, XTensor &> XModel::ForwardMoEGate(XRuntime &rt, uint32_t layer,
                                                        XTensor &input)
{
    uint32_t m = input.shape[0], M = rt.maxTokensDp;  // input may or may not be padded to match DPs
    // EPLB: a bound routing table makes the gate scatter token row t through table[t % numRows],
    // so its outputs are physical-slot-major at totalPhysicalExperts width; without a table the
    // gate writes logical ids at nRoutedExperts width (zero EPLB overhead).
    const XTensor &table = expertReplicaRoutingTable[layer];
    uint32_t nOut =
        table.ptr != nullptr ? (_c.nRoutedExperts + _c.numRedundantExperts) : _c.nRoutedExperts;
    XTensor &weights = rt.GetTensor({M, nOut}, moeGate[layer].dtype, DBG_LOC).View(m);
    XTensor &routing = rt.GetTensor({M, nOut}, BIT1, DBG_LOC);
    if (!rt.IsDummyRuntime()) {
        (void)routing.Memset(0, rt.stream, m * nOut);
    }
    (void)routing.View(m);
    XTensor &scores = rt.GetTensor({M, _c.nRoutedExperts}, moeGate[layer].dtype, DBG_LOC).View(m);

    XliteOpMatmul(rt, input, moeGate[layer], scores);

    if (_c.scoringFunc == XMODEL_SCORING_FUNC_SQRTSOFTPLUS) {
        uint32_t moELayer = layer - _c.nDenseLayers;
        bool isHash = moELayer < _c.nHashLayers;
        const XTensor &tid2eid = isHash ? moeTid2Eid[moELayer] : XTensor();
        if (!rt.IsDummyRuntime() && isHash && (_inputIds.ptr == nullptr || _inputIds.numel == 0)) {
            throw std::runtime_error(
                std::string(__func__) + ": hash-gated MoE layer " + std::to_string(layer) +
                " requires input_ids (token ids); pass them to forward_with_inputs_embeds[/_v2]");
        }
        XliteOpSqrtsoftplusHashTopK(rt, scores, _gateIndices, moeGateBias[layer], _inputIds,
                                    tid2eid, weights, routing, _c.routeScale, _c.nActExperts,
                                    isHash, table);
    } else if (_c.scoringFunc == XMODEL_SCORING_FUNC_SIGMOID) {
        XliteOpSigmoidTopK(rt, scores, _gateIndices, moeGateBias[layer], _c.routeScale, weights,
                           routing, _c.nExpertGroups, _c.nLimitedGroups, _c.nActExperts,
                           _c.normTopKProb, table);
    } else {
        XliteOpSoftmaxTopK(rt, scores, _gateIndices, weights, routing, _c.nActExperts,
                           _c.normTopKProb, table);
    }

    rt.PutTensor(scores);
    return {weights.View(M), routing.View(M)};
}

std::tuple<XTensor &, XTensor &, XTensor &, XTensor &, XTensor &, XTensor *, MoEAlltoAllMeta>
    XModel::ForwardMoEDispatch(XRuntime &rt, XTensor &tokenSorted, XTensor &weights,
                               XTensor &routing, enum XDtype moeReDtype, const XTensor &expertLoad,
                               const XTensor &recordFlag)
{
    // NOTE: the input XTensor's must already be viewed/padded to match DPs, if needed
    uint32_t m = rt.maxTokensDp;  // should equal to `tokenSorted.shape[0]`
    uint32_t mAllDp = m * _c.defDpSize;
    uint32_t totalPhysicalExperts = _c.nRoutedExperts + _c.numRedundantExperts;
    uint32_t nLocalPhysicalExperts = totalPhysicalExperts / _c.moeEpSize;
    uint32_t start = _c.moeEpSize == 1 ? 0 : _rankId / _c.moeTPSize * nLocalPhysicalExperts;
    uint32_t end = start + nLocalPhysicalExperts;
    bool hoistQuant = (moeReDtype == INT8) && (_c.hiddenSize % 32 == 0) && !rt.disableMoeQuantHoist;
    XTensor *permInput = nullptr, *permRouting = nullptr, *permScale = nullptr;
    XTensor *retWeights = nullptr, *retRouting = nullptr;

    XTensor &unpIdx = rt.GetTensor({totalPhysicalExperts, mAllDp + 1}, INT32, DBG_LOC);
    XTensor &expertsCounts = rt.GetTensor({totalPhysicalExperts}, INT32, DBG_LOC);
    size_t shape0 = mAllDp * _c.nActExperts;
    if (mAllDp >= XLITE_ACTIVE_TOKENS_RATIO_PER_EP_THRESHOLD) {
        shape0 = static_cast<size_t>(mAllDp * _c.nActExperts * rt.activeTokensRatioPerEp);
    }
    enum XDtype sortedDtype = hoistQuant ? INT8 : tokenSorted.dtype;
    XTensor &expertsSorted = rt.GetTensor({shape0, _c.hiddenSize}, sortedDtype, DBG_LOC);

    if (_c.defDpSize > 1) {
        XTensor &inputPerDp = tokenSorted, &weightsPerDp = weights, &routingPerDp = routing;

        XTensor *xInt8PerDp = nullptr;
        XTensor *scalePerDp = nullptr;
        XTensor *scaleAllDp = nullptr;
        if (hoistQuant) {
            xInt8PerDp = &rt.GetTensor(inputPerDp.shape, INT8, DBG_LOC);
            scalePerDp = &rt.GetTensor({inputPerDp.shape[0]}, FP32, DBG_LOC);
            scaleAllDp = &rt.GetTensor({mAllDp}, FP32, DBG_LOC);
            XliteOpQuantDyn(rt, inputPerDp, *scalePerDp, *xInt8PerDp);
        }

        size_t actBytes = hoistQuant ? (xInt8PerDp->bytes + scalePerDp->bytes) : inputPerDp.bytes;
        size_t totalBytes = actBytes + weightsPerDp.bytes + routingPerDp.bytes;
        size_t allTotalBytes = totalBytes * _c.defDpSize;

        enum XDtype actDtypeAllDp = hoistQuant ? INT8 : inputPerDp.dtype;
        XTensor &inputAllDp = rt.GetTensor({mAllDp, _c.hiddenSize}, actDtypeAllDp, DBG_LOC);
        XTensor &weightsAllDp =
            rt.GetTensor({mAllDp, totalPhysicalExperts}, weightsPerDp.dtype, DBG_LOC);
        XTensor &routingAllDp =
            rt.GetTensor({mAllDp, totalPhysicalExperts}, routingPerDp.dtype, DBG_LOC);

        bool inGraph = rt.AllGatherInGraphActive(DP) && (m <= _c.maxBatch);

        // packedSend: graph → bind fixed _agSendBuf; eager → pool GetTensor (returned below).
        XTensor sendFixed;
        XTensor *sendOut = nullptr;
        if (inGraph) {
            sendFixed.Init({totalBytes}, INT8, rt._agSendBuf.ptr);
            sendOut = &sendFixed;
        } else {
            sendOut = &rt.GetTensor({totalBytes}, INT8, DBG_LOC);
        }

        std::vector<XTensor> inputs;
        if (hoistQuant) {
            inputs = {*xInt8PerDp, *scalePerDp, weightsPerDp, routingPerDp};
        } else {
            inputs = {inputPerDp, weightsPerDp, routingPerDp};
        }
        XliteOpConcat(rt, inputs, *sendOut);
        rt.PutTensor(routingPerDp);
        rt.PutTensor(weightsPerDp);
        if (hoistQuant) {
            rt.PutTensor(*xInt8PerDp);
            rt.PutTensor(*scalePerDp);
        }

        // packedRecv: graph → bind fixed _agRecvBuf; eager → pool GetTensor.
        XTensor recvFixed;
        XTensor *recvOut = nullptr;
        if (inGraph) {
            recvFixed.Init({allTotalBytes}, INT8, rt._agRecvBuf.ptr);
            recvOut = &recvFixed;
        } else {
            recvOut = &rt.GetTensor({allTotalBytes}, INT8, DBG_LOC);
        }
        if (inGraph) {
            rt.AllGatherInGraph(sendOut->ptr, recvOut->ptr, m,
                                static_cast<int>(XDtype2HcclDtype(INT8)), DP);
        } else {
            XliteOpAllGather(rt, *sendOut, *recvOut, DP, true, DBG_LOC);
        }

        std::vector<XTensor> outputs;
        std::vector<size_t> sizes;
        if (hoistQuant) {
            outputs = {inputAllDp, *scaleAllDp, weightsAllDp, routingAllDp};
            sizes = {xInt8PerDp->bytes, scalePerDp->bytes, weightsPerDp.bytes, routingPerDp.bytes};
        } else {
            outputs = {inputAllDp, weightsAllDp, routingAllDp};
            sizes = {inputPerDp.bytes, weightsPerDp.bytes, routingPerDp.bytes};
        }
        XliteOpSplit(rt, *recvOut, outputs, sizes, _c.defDpSize);

        if (!inGraph) {
            rt.PutTensor(*sendOut);
            rt.PutTensor(*recvOut);
        }

        permInput = &inputAllDp;
        permRouting = &routingAllDp;
        permScale = scaleAllDp;  // nullptr unless hoistQuant
        retWeights = &weightsAllDp;
        retRouting = &routingAllDp;
    } else {
        if (hoistQuant) {
            XTensor &xInt8 = rt.GetTensor(tokenSorted.shape, INT8, DBG_LOC);
            XTensor &scale = rt.GetTensor({tokenSorted.shape[0]}, FP32, DBG_LOC);
            XliteOpQuantDyn(rt, tokenSorted, scale, xInt8, XTensor());
            permInput = &xInt8;
            permScale = &scale;
        } else {
            permInput = &tokenSorted;
        }
        permRouting = &routing;
        retWeights = &weights;
        retRouting = &routing;
    }

    XTensor *expertsScalePtr = nullptr;
    if (hoistQuant) {
        XTensor &expertsScale = rt.GetTensor({shape0}, FP32, DBG_LOC);
        expertsScalePtr = &expertsScale;
        XliteOpPermutation(rt, *permInput, *permRouting, start, end, expertsSorted, unpIdx,
                           expertsCounts, *permScale, expertsScale, expertLoad, recordFlag);
    } else {
        XliteOpPermutation(rt, *permInput, *permRouting, start, end, expertsSorted, unpIdx,
                           expertsCounts, XTensor(), XTensor(), expertLoad, recordFlag);
    }
    if (hoistQuant || _c.defDpSize > 1) {
        rt.PutTensor(*permInput);
    }
    if (hoistQuant) {
        rt.PutTensor(*permScale);
    }
    return {*retWeights, *retRouting, unpIdx, expertsSorted, expertsCounts, expertsScalePtr, {}};
}

void XModel::ForwardMOECombine(XRuntime &rt, XTensor &tokenSorted, XTensor &weights,
                               XTensor &routing, XTensor &unpIdx, XTensor &expertsSorted,
                               XTensor &expertsCounts)
{
    // NOTE: the input XTensor's must already be viewed/padded to match DPs, if needed
    uint32_t m = rt.maxTokensDp, mAllDp = rt.maxTokensDp * _c.defDpSize;
    uint32_t nLocalPhysicalExperts = (_c.nRoutedExperts + _c.numRedundantExperts) / _c.moeEpSize;
    uint32_t start = _c.moeEpSize == 1 ? 0 : _rankId / _c.moeTPSize * nLocalPhysicalExperts;
    uint32_t end = start + nLocalPhysicalExperts;

    if (_c.defDpSize > 1) {
        bool inGraph = rt.ReduceScatterInGraphActive(DP) && (m <= _c.maxBatch);
        XTensor rsSendFixed;  // graph: bound to _rsSendBuf; eager: unused
        XTensor *sendOut = nullptr;
        if (inGraph) {
            rsSendFixed.Init({mAllDp, _c.hiddenSize}, tokenSorted.dtype, rt._rsSendBuf.ptr);
            sendOut = &rsSendFixed;
        } else {
            sendOut = &rt.GetTensor({mAllDp, _c.hiddenSize}, tokenSorted.dtype, DBG_LOC);
        }
        XliteOpUnpermutation(rt, expertsSorted, unpIdx, routing, weights, start, end, *sendOut);
        if (inGraph) {
            rt.ReduceScatterInGraph(rt._rsSendBuf.ptr, rt._rsRecvBuf.ptr, m,
                                    static_cast<int>(XDtype2HcclDtype(tokenSorted.dtype)), DP);
            size_t recvBytes =
                static_cast<size_t>(m) * _c.hiddenSize * XDtypeBit(tokenSorted.dtype) / 8;
            CHECK_ACL(aclrtMemcpyAsync(tokenSorted.ptr, recvBytes, rt._rsRecvBuf.ptr, recvBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream));
        } else {
            XliteOpReduceScatter(rt, *sendOut, tokenSorted, DP, true, DBG_LOC);
        }
        if (!inGraph) {
            rt.PutTensor(*sendOut);  // eager: return pool tensor; graph: fixed buffer, skip
        }
    } else {
        XliteOpUnpermutation(rt, expertsSorted, unpIdx, routing, weights, start, end, tokenSorted);
    }

    rt.PutTensor(expertsCounts);
    rt.PutTensor(expertsSorted);
    rt.PutTensor(unpIdx);
    rt.PutTensor(routing);
    rt.PutTensor(weights);
}

std::vector<int64_t> ComputePrefixSum(const std::vector<int64_t> &counts)
{
    std::vector<int64_t> displs(counts.size());
    displs[0] = 0;
    for (size_t i = 1; i < counts.size(); i++) {
        displs[i] = displs[i - 1] + counts[i - 1];
    }
    return displs;
}

MoEAlltoAllMeta XModel::MoeComputeAlltoAllVMeta(const int32_t *tokensPerEpGroupAllEpHost,
                                                uint32_t moeEpSize, uint32_t moeTpSize,
                                                uint32_t hiddenSize, uint32_t rankId,
                                                uint32_t nRoutedExperts)
{
    uint32_t currentEp = rankId / moeTpSize;

    std::vector<int64_t> sendCountsData(moeEpSize);
    std::vector<int64_t> recvCountsData(moeEpSize);
    for (uint32_t ep = 0; ep < moeEpSize; ep++) {
        sendCountsData[ep] =
            static_cast<int64_t>(tokensPerEpGroupAllEpHost[currentEp * moeEpSize + ep]) *
            hiddenSize;
        recvCountsData[ep] =
            static_cast<int64_t>(tokensPerEpGroupAllEpHost[ep * moeEpSize + currentEp]) *
            hiddenSize;
    }

    std::vector<int64_t> sdisplsData = ComputePrefixSum(sendCountsData);
    std::vector<int64_t> rdisplsData = ComputePrefixSum(recvCountsData);

    uint64_t totalRecvElements = 0;
    for (auto v : recvCountsData) {
        totalRecvElements += v;
    }

    MoEAlltoAllMeta meta;
    meta.sendCountsData = sendCountsData;
    meta.recvCountsData = recvCountsData;
    meta.sdisplsData = sdisplsData;
    meta.rdisplsData = rdisplsData;
    meta.sendCounts.Init({moeEpSize}, INT64, meta.sendCountsData.data());
    meta.recvCounts.Init({moeEpSize}, INT64, meta.recvCountsData.data());
    meta.sdispls.Init({moeEpSize}, INT64, meta.sdisplsData.data());
    meta.rdispls.Init({moeEpSize}, INT64, meta.rdisplsData.data());
    meta.totalRecvElements = totalRecvElements;
    meta.nRoutedExperts = nRoutedExperts;
    return meta;
}

MoEAlltoAllMeta XModel::MoeComputeReverseAlltoAllVMeta(const MoEAlltoAllMeta &sendMeta,
                                                       uint32_t moeEpSize)
{
    uint64_t totalSendElements = 0;

    for (auto v : sendMeta.sendCountsData) {
        totalSendElements += v;
    }

    MoEAlltoAllMeta meta;
    meta.sendCountsData = sendMeta.recvCountsData;
    meta.recvCountsData = sendMeta.sendCountsData;
    meta.sdisplsData = sendMeta.rdisplsData;
    meta.rdisplsData = sendMeta.sdisplsData;
    meta.sendCounts.Init({moeEpSize}, INT64, meta.sendCountsData.data());
    meta.recvCounts.Init({moeEpSize}, INT64, meta.recvCountsData.data());
    meta.sdispls.Init({moeEpSize}, INT64, meta.sdisplsData.data());
    meta.rdispls.Init({moeEpSize}, INT64, meta.rdisplsData.data());
    meta.totalRecvElements = totalSendElements;
    meta.nRoutedExperts = sendMeta.nRoutedExperts;
    meta.expertsCountsAllEpDevice = sendMeta.expertsCountsAllEpDevice;
    return meta;
}

std::tuple<XTensor &, XTensor &, XTensor &, XTensor &, XTensor &, MoEAlltoAllMeta>
    XModel::ForwardMoEDispatchAllToAll(XRuntime &rt, XTensor &tokenSorted, XTensor &weights,
                                       XTensor &routing)
{
    uint32_t m = tokenSorted.shape[0];
    uint32_t mAllDp = m * _c.defDpSize;
    uint32_t start = 0;
    uint32_t end = start + _c.nRoutedExperts;

    if (_c.defDpSize > 1) {
        // step 1: permutation — route tokens to experts, output expertsCounts per rank
        XTensor &unpIdx = rt.GetTensor({_c.nRoutedExperts, m + 1}, INT32, DBG_LOC);
        XTensor &expertsSorted =
            rt.GetTensor({m * _c.nActExperts, _c.hiddenSize}, tokenSorted.dtype, DBG_LOC);
        XTensor &expertsCounts = rt.GetTensor({_c.nRoutedExperts}, INT32, DBG_LOC);
        XliteOpPermutation(rt, tokenSorted, routing, start, end, expertsSorted, unpIdx,
                           expertsCounts);

        // step 2: allgather expertsCounts across EP ranks — each rank knows all ranks' token counts
        XTensor &expertsCountsAllEp =
            rt.GetTensor({_c.moeEpSize, _c.nRoutedExperts}, INT32, DBG_LOC);
        XliteOpAllGather(rt, expertsCounts, expertsCountsAllEp, EP, false, DBG_LOC);
        rt.PutTensor(expertsCounts);

        // step 3: compute tokensPerEpGroupAllEp[ep][ep] (tokens each EP rank sends to each EP rank)
        //         and tokensPerExperts[expert] (total tokens per expert across all EP ranks)
        XTensor &tokensPerEpGroupAllEp = rt.GetTensor({_c.moeEpSize, _c.moeEpSize}, INT32, DBG_LOC);
        XTensor &tokensPerExperts = rt.GetTensor({_c.nRoutedExperts}, INT32, DBG_LOC);
        XliteOpExpertsCountsSum(rt, expertsCountsAllEp, tokensPerEpGroupAllEp, tokensPerExperts,
                                _c.nRoutedExperts);

        // step 4: copy tokensPerEpGroupAllEp to host, compute meta
        if (rt.IsDummyRuntime()) {
            int32_t *host = static_cast<int32_t *>(rt._tokensPerEpGroupAllEpHost.ptr);
            uint32_t currentEp = _rankId / _c.moeTPSize;
            int32_t perEpUpper = static_cast<int32_t>(m * _c.nActExperts);
            uint32_t moeEp = _c.moeEpSize > 0 ? _c.moeEpSize : 1;
            size_t total = static_cast<size_t>(moeEp) * moeEp;
            for (size_t i = 0; i < total; i++) {
                host[i] = 0;
            }
            for (uint32_t ep = 0; ep < moeEp; ep++) {
                host[ep * moeEp + currentEp] = perEpUpper;
            }
        } else {
            rt.MemcpyD2HAsync(rt._tokensPerEpGroupAllEpHost.ptr, tokensPerEpGroupAllEp.ptr,
                              tokensPerEpGroupAllEp.numel * sizeof(int32_t));
            rt.Synchronize();
        }

        MoEAlltoAllMeta meta = MoeComputeAlltoAllVMeta(
            static_cast<int32_t *>(rt._tokensPerEpGroupAllEpHost.ptr), _c.moeEpSize, _c.moeTPSize,
            _c.hiddenSize, rt.rankId(), _c.nRoutedExperts);
        meta.expertsCountsAllEpDevice = &expertsCountsAllEp;

        uint32_t moeEpSafe = _c.moeEpSize > 0 ? _c.moeEpSize : 1;
        uint32_t nLocalRoutedExperts = _c.nRoutedExperts / moeEpSafe;
        uint32_t localStart = moeEpSafe == 1 ? 0 : _rankId / _c.moeTPSize * nLocalRoutedExperts;
        uint32_t localEnd = localStart + nLocalRoutedExperts;

        // step 5: alltoallv — dispatch token data across EP ranks according to meta
        XTensor &recvBuffer = rt.GetTensor({meta.totalRecvElements / _c.hiddenSize, _c.hiddenSize},
                                           tokenSorted.dtype, DBG_LOC);
        XliteOpAlltoAllV(rt, expertsSorted, recvBuffer, meta.sendCounts, meta.recvCounts,
                         meta.sdispls, meta.rdispls, EP, DBG_LOC);

        // step 6: reorder source-grouped → expert-grouped for GroupMatmul
        XTensor &expertGrouped = rt.GetTensor(
            {meta.totalRecvElements / _c.hiddenSize, _c.hiddenSize}, tokenSorted.dtype, DBG_LOC);
        XliteOpReorderMoE(rt, recvBuffer, expertGrouped, expertsCountsAllEp, _c.hiddenSize,
                          localStart, localEnd, true);
        rt.PutTensor(recvBuffer);
        rt.PutTensor(tokensPerEpGroupAllEp);
        rt.PutTensor(expertsSorted);

        return {weights, routing, unpIdx, expertGrouped, tokensPerExperts, meta};
    } else {
        XTensor &unpIdx = rt.GetTensor({_c.nRoutedExperts, mAllDp + 1}, INT32, DBG_LOC);
        size_t shape0 = mAllDp * _c.nActExperts;
        if (mAllDp >= XLITE_ACTIVE_TOKENS_RATIO_PER_EP_THRESHOLD) {
            shape0 = static_cast<size_t>(mAllDp * _c.nActExperts * rt.activeTokensRatioPerEp);
        }
        XTensor &expertsSorted = rt.GetTensor({shape0, _c.hiddenSize}, tokenSorted.dtype, DBG_LOC);
        XTensor &expertsCounts = rt.GetTensor({_c.nRoutedExperts}, INT32, DBG_LOC);
        XliteOpPermutation(rt, tokenSorted, routing, start, end, expertsSorted, unpIdx,
                           expertsCounts);

        MoEAlltoAllMeta meta;
        return {weights, routing, unpIdx, expertsSorted, expertsCounts, meta};
    }
}

void XModel::ForwardMoECombineAllToAll(XRuntime &rt, XTensor &tokenSorted, XTensor &weights,
                                       XTensor &routing, XTensor &unpIdx, XTensor &expertsSorted,
                                       XTensor &expertsCounts, const MoEAlltoAllMeta &meta)
{
    if (_c.defDpSize > 1) {
        if (!meta.expertsCountsAllEpDevice) {
            throw std::runtime_error(std::string(__func__) +
                                     ": meta.expertsCountsAllEpDevice is nullptr");
        }
        uint32_t moeEpSafe = _c.moeEpSize > 0 ? _c.moeEpSize : 1;
        uint32_t nLocalRoutedExperts = _c.nRoutedExperts / moeEpSafe;
        uint32_t localStart = moeEpSafe == 1 ? 0 : _rankId / _c.moeTPSize * nLocalRoutedExperts;
        uint32_t localEnd = localStart + nLocalRoutedExperts;

        // reorder expert-grouped → source-grouped for reverse AlltoAllV
        XTensor &sourceGrouped = rt.GetTensor({expertsSorted.shape[0], expertsSorted.shape[1]},
                                              expertsSorted.dtype, DBG_LOC);
        XliteOpReorderMoE(rt, expertsSorted, sourceGrouped, *meta.expertsCountsAllEpDevice,
                          _c.hiddenSize, localStart, localEnd, false);
        MoEAlltoAllMeta revMeta = MoeComputeReverseAlltoAllVMeta(meta, _c.moeEpSize);
        XTensor &backBuffer =
            rt.GetTensor({revMeta.totalRecvElements / _c.hiddenSize, _c.hiddenSize},
                         expertsSorted.dtype, DBG_LOC);
        XliteOpAlltoAllV(rt, sourceGrouped, backBuffer, revMeta.sendCounts, revMeta.recvCounts,
                         revMeta.sdispls, revMeta.rdispls, EP, DBG_LOC);
        XliteOpUnpermutation(rt, backBuffer, unpIdx, routing, weights, 0, _c.nRoutedExperts,
                             tokenSorted);

        rt.PutTensor(sourceGrouped);
        rt.PutTensor(backBuffer);
    } else {
        uint32_t nLocalRoutedExperts = _c.nRoutedExperts / _c.moeEpSize;
        uint32_t start = _c.moeEpSize == 1 ? 0 : _rankId / _c.moeTPSize * nLocalRoutedExperts;
        uint32_t end = start + nLocalRoutedExperts;
        XliteOpUnpermutation(rt, expertsSorted, unpIdx, routing, weights, start, end, tokenSorted);
    }

    rt.PutTensor(expertsCounts);
    rt.PutTensor(expertsSorted);
    rt.PutTensor(unpIdx);
    rt.PutTensor(routing);
    rt.PutTensor(weights);
}

void XModel::ForwardMoEMSD(XRuntime &rt, uint32_t layer, XTensor &expertsSorted, XTensor &counts,
                           XTensor &num, uint32_t start, uint32_t end, uint32_t outDim,
                           std::vector<XTensor> &weights, std::vector<XTensor> &deqScales,
                           std::vector<XTensor> &scaleBias, XTensor &output, bool weightNz)
{
    // MSD W4A8 routed-expert three-stage pipeline, group form:
    //   1. QuantDyn  : bf16 activation → xINT8 + perTokenScale[m] (FP32)
    //   2. Unpack    : xINT8 [m, k] → xINT8 [2m, k/2] interleaved (token r → row 2r low, 2r+1 high)
    //   3. GroupMatmul xInt4 [2m, k/2] × w_int4 [k/2, n] (single pass, grouped by 2×counts)
    //      → yMerged [2m, n] FP16, where rows (2r, 2r+1) hold the low/high result pair for token r
    //   4. MergeDequant: (yMerged [2m, n] + scaleBias[m, n]) * perTokenScale[m] → [m, n] BF16
    uint32_t m = expertsSorted.shape[0];
    uint32_t k = expertsSorted.shape[1];

    // Step 1: dynamic per-token quantization bf16 → int8
    XTensor &xInt8 = rt.GetTensor(expertsSorted.shape, INT8, DBG_LOC);
    XTensor &perTokenScale = rt.GetTensor({m}, FP32, DBG_LOC);
    XliteOpQuantDyn(rt, expertsSorted, perTokenScale, xInt8, num);
    rt.PutTensor(expertsSorted);

    // Step 2: unpack INT8 → interleaved double-row INT4-packed layout [2m, k/2]
    // For input token r, row 2r = low nibbles, row 2r+1 = high nibbles
    XTensor &xUnpacked = rt.GetTensor({2 * m, k}, INT4, DBG_LOC);
    XliteOpUnpackActivation(rt, xInt8, xUnpacked);
    rt.PutTensor(xInt8);

    // Step 3: INT4 group_matmul → FP16 mid-stage [2m, outDim] (single pass, interleaved rows)
    XTensor &yMerged = rt.GetTensor({2 * m, outDim}, FP16, DBG_LOC);
    XliteOpGroupMatmul(rt, xUnpacked, weights[layer], deqScales[layer], counts, start, end, INT4,
                       outDim, k, yMerged, weightNz, _c.expertsWeightTrans);
    rt.PutTensor(xUnpacked);

    // Step 4: (yMerged [2m, n] + scaleBias[m, n]) * perTokenScale[m] for target experts
    XliteOpMSDMergeDequant(rt, yMerged, scaleBias[layer], counts, start, end, perTokenScale,
                           output);
    rt.PutTensor(yMerged);
    rt.PutTensor(perTokenScale);
}

void XModel::ForwardMoE(XRuntime &rt, uint32_t layer, XTensor &hiddenState)
{
    // the original shape of hiddenState must not be smaller than (maxTokensDp, hiddenSize)
    size_t m = rt.currTokens, M = rt.maxTokensDp;
    uint32_t intermediateSize = _c.moeIntermediateSize / _c.moeTPSize;
    uint32_t totalPhysicalExperts = _c.nRoutedExperts + _c.numRedundantExperts;
    uint32_t nLocalPhysicalExperts = totalPhysicalExperts / _c.moeEpSize;
    uint32_t start = _c.moeEpSize == 1 ? 0 : _rankId / _c.moeTPSize * nLocalPhysicalExperts;
    uint32_t end = start + nLocalPhysicalExperts;
    enum XDtype moeReDtype = moeREUpGate[layer][start].dtype;

    // EPLB + MoE AllToAll is not yet supported (the AllToAll path is un-adapted for
    // totalPhysicalExperts). Belt-and-braces runtime guard; Model::Init fails earlier when any
    // table is bound and XLITE_MOE_ALLTOALL is set. EPLB + DP>1 (non-AllToAll) is supported.
    if (expertReplicaRoutingTable[layer].ptr != nullptr && rt.enableMoEAllToAll) {
        throw std::runtime_error("EPLB + MoE AllToAll is not yet supported");
    }

    // AllToAll + TP>1 is run in commOptimize mode with row-sliced tokens and no
    // end-of-FFN TP reduction (ConfigRtCommOptimize forces it). Shared experts must
    // then be computed by every TP rank for its own rows, which only full
    // (TP-replicated) shared expert weights allow; TP-sharded shared weights produce
    // partial sums that the skipped TP reduction can no longer combine.
    if (rt.enableMoEAllToAll && _c.defTpSize > 1 && _c.nSharedExperts != 0 &&
        !_isSharedExpertWeightFull) {
        throw std::runtime_error(
            "MoE AllToAll with TP > 1 requires full (TP-replicated) shared expert weights");
    }
    // UseMhcSp excludes AllToAll; that layout is unvalidated for hcMult models.
    if (rt.enableMoEAllToAll && _c.defTpSize > 1 && _c.hcMult != 0) {
        throw std::runtime_error("MoE AllToAll with TP > 1 is not supported for hcMult != 0");
    }

    // The gate remaps logical->physical in place when the layer's routing table is bound (see
    // ForwardMoEGate), so Dispatch consumes physical-slot-major gate outputs directly.
    auto [w, r] = ForwardMoEGate(rt, layer, hiddenState);
    XTensor *wIn = &w, *rIn = &r;
    // expertsScale is nullptr on non-hoist paths (AllToAll / non-INT8 / hiddenSize not a multiple
    // of 32 / graph-comm-enabled / env-disabled); a non-null pointer marks the hoisted per-token
    // scale the caller consumes.
    XTensor *weightsPtr;
    XTensor *routingPtr;
    XTensor *unpIdxPtr;
    XTensor *expertsSortedPtr;
    XTensor *expertsCountsPtr;
    XTensor *expertsScalePtr = nullptr;
    MoEAlltoAllMeta meta;
    if (rt.enableMoEAllToAll) {
        auto [w, r, ui, es, ec, m] = ForwardMoEDispatchAllToAll(rt, hiddenState, *wIn, *rIn);
        weightsPtr = &w;
        routingPtr = &r;
        unpIdxPtr = &ui;
        expertsSortedPtr = &es;
        expertsCountsPtr = &ec;
        meta = m;
    } else {
        auto [w, r, ui, es, ec, sc, m] = ForwardMoEDispatch(
            rt, hiddenState.View(M), *wIn, *rIn, moeReDtype, expertLoad[layer], recordExpertLoad);
        weightsPtr = &w;
        routingPtr = &r;
        unpIdxPtr = &ui;
        expertsSortedPtr = &es;
        expertsCountsPtr = &ec;
        expertsScalePtr = sc;
        meta = m;
    }
    XTensor &weights = *weightsPtr;
    XTensor &routing = *routingPtr;
    XTensor &unpIdx = *unpIdxPtr;
    XTensor &expertsSorted = *expertsSortedPtr;
    XTensor &expertsCounts = *expertsCountsPtr;
    // actual token num for current rank
    XTensor num = rt.enableMoEAllToAll ? XTensor() : XTensor({1}, INT32, unpIdx.ptr);
    bool quantHoisted = (expertsSorted.dtype == INT8) && (expertsScalePtr != nullptr);

    // Host-side expectation of routed rows on this rank, for the fused-vs-serial
    // benefit dispatch in XliteOpGroupMatmulDeQuant: every token (across DP)
    // emits nActExperts routing entries spread over moeEpSize ranks, so the
    // balanced-routing mean of sum(counts[start:end)) is tokens*nAct/ep. The exact
    // sum is device-side only; expertsSorted.shape[0] is the (much larger)
    // worst-case buffer capacity and must not be used as m.
    uint64_t expectedRows = static_cast<uint64_t>(m) * _c.defDpSize * _c.nActExperts / _c.moeEpSize;

    // routed experts
    XTensor *h13Ptr;
    if (moeReDtype == INT4) {
        // MSD W4A8: QuantDyn → Unpack → INT4 group_matmul → merge_dequant
        XTensor &h13 = rt.GetTensor({expertsSorted.shape[0], intermediateSize * 2},
                                    hiddenState.dtype, DBG_LOC);
        // NOTE: expertsSorted is released inside ForwardMoEMSD
        ForwardMoEMSD(rt, layer, expertsSorted, expertsCounts, num, start, end,
                      intermediateSize * 2, _moeREUpGate, _moeREUpGateDeqScale,
                      _moeREUpGateScaleBias, h13, moeREUpGate[layer][start].nz);
        h13Ptr = &h13;
    } else if (moeReDtype == INT8) {
        // quant(x) -> group_matmul(xQuanted * w13 * w13Scale) * perTokenScale -> h13;
        // XliteOpGroupMatmulDeQuant dispatches to the fused (group_matmul +
        // dequant) MIX kernel when its benefit function says the fused kernel
        // wins for (expectedRows, n, k), else to the serial 2-launch chain.
        // Two producers of the INT8 input, mutually exclusive:
        //  - hoisted: ForwardMoEDispatch already quantized during the
        //    permutation (expertsSorted is INT8, per-token scale in
        //    *expertsScalePtr).
        //  - not hoisted: BF16 expertsSorted -> QuantDyn first.
        if (quantHoisted) {
            XTensor &h13 = rt.GetTensor({expertsSorted.shape[0], intermediateSize * 2},
                                        hiddenState.dtype, DBG_LOC);
            XliteOpGroupMatmulDeQuant(
                rt, expertsSorted, _moeREUpGate[layer], _moeREUpGateDeqScale[layer], expertsCounts,
                start, end, moeREUpGate[layer][start].dtype, intermediateSize * 2, _c.hiddenSize,
                h13, *expertsScalePtr, num, moeREUpGate[layer][start].nz, _c.expertsWeightTrans,
                expectedRows);
            rt.PutTensor(expertsSorted);
            rt.PutTensor(*expertsScalePtr);
            h13Ptr = &h13;
        } else {
            XTensor &xQuanted = rt.GetTensor(expertsSorted.shape, moeReDtype, DBG_LOC);
            XTensor &scale = rt.GetTensor({expertsSorted.shape[0]}, FP32, DBG_LOC);
            XliteOpQuantDyn(rt, expertsSorted, scale, xQuanted, num);
            rt.PutTensor(expertsSorted);
            XTensor &h13 = rt.GetTensor({expertsSorted.shape[0], intermediateSize * 2},
                                        hiddenState.dtype, DBG_LOC);
            XliteOpGroupMatmulDeQuant(
                rt, xQuanted, _moeREUpGate[layer], _moeREUpGateDeqScale[layer], expertsCounts,
                start, end, moeREUpGate[layer][start].dtype, intermediateSize * 2, _c.hiddenSize,
                h13, scale, num, moeREUpGate[layer][start].nz, _c.expertsWeightTrans, expectedRows);
            rt.PutTensor(xQuanted);
            rt.PutTensor(scale);
            h13Ptr = &h13;
        }
    } else {
        XTensor &h13 = rt.GetTensor({expertsSorted.shape[0], intermediateSize * 2},
                                    hiddenState.dtype, DBG_LOC);
        XliteOpGroupMatmul(rt, expertsSorted, _moeREUpGate[layer], _moeREUpGateDeqScale[layer],
                           expertsCounts, start, end, moeREUpGate[layer][start].dtype,
                           intermediateSize * 2, _c.hiddenSize, h13, moeREUpGate[layer][start].nz,
                           _c.expertsWeightTrans);
        rt.PutTensor(expertsSorted);
        h13Ptr = &h13;
    }

    XTensor &h2 =
        rt.GetTensor({expertsSorted.shape[0], intermediateSize}, hiddenState.dtype, DBG_LOC);
    XliteOpSiluAndMul(rt, *h13Ptr, h2, num, _c.swigluLimit);
    rt.PutTensor(*h13Ptr);

    XTensor *outPtr;
    if (moeReDtype == INT4) {
        // MSD W4A8: QuantDyn → Unpack → INT4 group_matmul → merge_dequant (w2/down)
        XTensor &out =
            rt.GetTensor({expertsSorted.shape[0], _c.hiddenSize}, hiddenState.dtype, DBG_LOC);
        // NOTE: h2 is released inside ForwardMoEMSD
        ForwardMoEMSD(rt, layer, h2, expertsCounts, num, start, end, _c.hiddenSize, _moeREDown,
                      _moeREDownDeqScale, _moeREDownScaleBias, out, moeREDown[layer][start].nz);
        outPtr = &out;
    } else if (moeReDtype == INT8) {
        // quant(x) -> group_matmul(xQuanted * w2 * w2Scale) * perTokenScale -> out;
        // h2 is always BF16 (fresh from SiluAndMul), never hoisted: QuantDyn
        // first, then the benefit-dispatched group_matmul + dequant.
        XTensor &xQuanted = rt.GetTensor(h2.shape, moeReDtype, DBG_LOC);
        XTensor &scale = rt.GetTensor({h2.shape[0]}, FP32, DBG_LOC);
        XliteOpQuantDyn(rt, h2, scale, xQuanted, num);
        rt.PutTensor(h2);
        XTensor &out =
            rt.GetTensor({expertsSorted.shape[0], _c.hiddenSize}, hiddenState.dtype, DBG_LOC);
        XliteOpGroupMatmulDeQuant(rt, xQuanted, _moeREDown[layer], _moeREDownDeqScale[layer],
                                  expertsCounts, start, end, moeREDown[layer][start].dtype,
                                  _c.hiddenSize, intermediateSize, out, scale, num,
                                  moeREDown[layer][start].nz, _c.expertsWeightTrans, expectedRows);
        rt.PutTensor(xQuanted);
        rt.PutTensor(scale);
        outPtr = &out;
    } else {
        XTensor &out =
            rt.GetTensor({expertsSorted.shape[0], _c.hiddenSize}, hiddenState.dtype, DBG_LOC);
        XliteOpGroupMatmul(rt, h2, _moeREDown[layer], _moeREDownDeqScale[layer], expertsCounts,
                           start, end, moeREDown[layer][start].dtype, _c.hiddenSize,
                           intermediateSize, out, moeREDown[layer][start].nz,
                           _c.expertsWeightTrans);
        rt.PutTensor(h2);
        outPtr = &out;
    }

    // Check if shared experts should be processed on this rank:
    // 1. Shared experts are enabled (nSharedExperts != 0)
    // 2. Either the weight is not full (all ranks process their partial sum, combined by the
    //    end-of-FFN TP reduction), or the weight is full and:
    //    - MoE AllToAll: all ranks process — tokens are row-sliced across TP
    //      (commOptimize mode) and no TP reduction follows, so each rank must compute
    //      the shared expert for its own rows with the replicated weights.
    //    - otherwise: only rank 0 of each TP group processes (all TP ranks hold
    //      identical rows); the end-of-FFN TP reduction spreads the result.
    if (_c.nSharedExperts != 0 &&
        (!_isSharedExpertWeightFull || rt.enableMoEAllToAll || (rt.rankId() % rt.tpSize()) == 0)) {
        XTensor &h = rt.GetTensor(hiddenState.shape, hiddenState.dtype, DBG_LOC);
        if (rt.enableMoEAllToAll) {  // hiddenState holds exactly this rank's token rows
            ForwardMoECombineAllToAll(rt, h, weights, routing, unpIdx, *outPtr, expertsCounts,
                                      meta);
        } else {  // hiddenState of shape (maxTokensDp, hiddenSize)
            ForwardMOECombine(rt, h, weights, routing, unpIdx, *outPtr, expertsCounts);
        }
        // share experts: y = routed + sigmoid(se_gate(x)) * shared(x)
        // ForwardMLP overwrites hiddenState, so compute the scalar gate from x first.
        // Row count of hiddenState: AllToAll mode always feeds exactly this rank's
        // rows (currTokens in the naive layout, the TP row slice in commOptimize
        // mode); otherwise hiddenState is padded to maxTokensDp and must be viewed
        // down to currTokens.
        size_t mShared = rt.enableMoEAllToAll ? hiddenState.shape[0] : m;
        XTensor *seGateLogits = nullptr;
        if (moeSEGate[layer].ptr != nullptr) {
            seGateLogits = &rt.GetTensor({mShared, 1}, hiddenState.dtype, DBG_LOC);
            XliteOpMatmul(rt, hiddenState.View(mShared), moeSEGate[layer], *seGateLogits);
        }
        ForwardMLP(rt, layer, hiddenState.View(mShared), moeSEUpGate, moeSEDown, false);
        if (seGateLogits != nullptr) {
            // Fused tail: hiddenState = hiddenState * sigmoid(se_gate) + routed, one AIV
            // pass instead of sigmoid_gate_mul + add back to back.
            XliteOpSigmoidGateMul(rt, hiddenState, *seGateLogits, hiddenState, &h.View(mShared));
            rt.PutTensor(*seGateLogits);
        } else {
            XliteOpAdd(rt, hiddenState, h.View(mShared), hiddenState);
        }
        rt.PutTensor(h);
    } else {
        if (rt.enableMoEAllToAll) {  // hiddenState holds exactly this rank's token rows
            ForwardMoECombineAllToAll(rt, hiddenState, weights, routing, unpIdx, *outPtr,
                                      expertsCounts, meta);
        } else {  // hiddenState of shape (maxTokensDp, hiddenSize)
            ForwardMOECombine(rt, hiddenState, weights, routing, unpIdx, *outPtr, expertsCounts);
            hiddenState.View(m);
        }
    }

    if (rt.enableMoEAllToAll && meta.expertsCountsAllEpDevice != nullptr) {
        rt.PutTensor(*meta.expertsCountsAllEpDevice);
    }

    if (_c.defTpSize > 1) {
        if (rt.multiTaskParallel) {
            rt.NotifyRecordPeerStream();
        }
        if (!rt.enableMoEAllToAll) {
            if (rt.enableCommOptimize) {
                XliteOpReduceScatter(rt, rt.hiddenStatePad, rt.hiddenStateSlice, TP, false,
                                     DBG_LOC);
            } else {
                DispatchAllReduceSum(rt, hiddenState, TP, DBG_LOC);
            }
        }
    }
}

// Detect FlashComm1-replicated dense-MLP weights (all dense layers must agree,
// else fail-fast) and set spDenseMlpReplicated.
void XModel::DetectSpDenseMlpReplicated()
{
    if (_c.defTpSize == 1 || _c.nDenseLayers == 0) {
        return;
    }
    const uint64_t inter = _c.intermediateSize;
    const uint64_t fused = 2 * inter;
    uint32_t nReplicated = 0;
    for (uint32_t i = 0; i < _c.nDenseLayers; i++) {
        const std::string layerTag = "[" + std::to_string(i) + "]";
        const bool upReplicated =
            IsReplicatedWeight(mlpUpGate[i].weight, _c.hiddenSize, fused, fused / _c.defTpSize,
                               "mlpUpGate.weight" + layerTag);
        const bool downReplicated =
            IsReplicatedWeight(mlpDown[i].weight, _c.hiddenSize, inter, inter / _c.defTpSize,
                               "mlpDown.weight" + layerTag);
        if (upReplicated != downReplicated) {
            throw std::invalid_argument("dense MLP layer " + std::to_string(i) +
                                        ": gate_up and down replicated/shard state mismatch");
        }
        nReplicated += upReplicated ? 1 : 0;
    }
    if (nReplicated != 0 && nReplicated != _c.nDenseLayers) {
        throw std::invalid_argument("dense MLP layers mix replicated and TP-sharded weights (" +
                                    std::to_string(nReplicated) + "/" +
                                    std::to_string(_c.nDenseLayers) + " replicated)");
    }
    spDenseMlpReplicated = nReplicated == _c.nDenseLayers;
}

void XModel::ForwardFFN(XRuntime &rt, uint32_t layer, XTensor &hiddenState)
{
    if (layer < _c.nDenseLayers) {
        if (spDenseMlpReplicated) {
            // Replicated dense: TP-shard views + allreduce.
            ForwardMLP(rt, layer, hiddenState, mlpUpGateSp, mlpDownSp, true);
        } else {
            ForwardMLP(rt, layer, hiddenState, mlpUpGate, mlpDown, true);
        }
    } else {
        ForwardMoE(rt, layer, hiddenState);
    }
}

void XModel::MaybeCaptureAuxHidden(XRuntime &rt, uint32_t layer, XTensor &layerOut)
{
    if (_auxOutputs.empty() || _c.auxLayerIds.empty()) {
        return;
    }
    for (size_t k = 0; k < _c.auxLayerIds.size(); ++k) {
        if (_c.auxLayerIds[k] != layer) {
            continue;
        }
        size_t copyBytes = rt.currTokens * _c.hiddenSize * XDtypeBit(layerOut.dtype) / 8;
        aclrtMemcpyAsync(_auxOutputs[k].ptr, _auxOutputs[k].bytes, layerOut.ptr, copyBytes,
                         ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream);
        break;
    }
}

bool XModel::IsAuxLayer(uint32_t layer) const
{
    return std::any_of(_c.auxLayerIds.begin(), _c.auxLayerIds.end(),
                       [layer](uint32_t id) { return id == layer; });
}

// Binds hiddenStatePad/Slice on a pooled output pad; caller must PutTensor it.
XTensor *XModel::InitCommOptimizeBuffers(XRuntime &rt, size_t mPad, size_t &M)
{
    M = std::max(mPad, rt.maxTokensDp);
    const size_t mPadPerTp = mPad / _c.defTpSize;
    const size_t sizePerTp = mPad * _c.hiddenSize / _c.defTpSize * XDtypeBit(embed.dtype) / 8;
    XTensor &outputPad = rt.GetTensor({M, _c.hiddenSize}, embed.dtype, DBG_LOC);
    rt.hiddenStatePad.Init({M, _c.hiddenSize}, embed.dtype, outputPad.ptr).View(mPad);
    void *slicePtr = reinterpret_cast<void *>(reinterpret_cast<uint64_t>(rt.hiddenStatePad.ptr) +
                                              (rt.rankId() % _c.defTpSize) * sizePerTp);
    rt.hiddenStateSlice.Init({mPadPerTp, _c.hiddenSize}, rt.hiddenStatePad.dtype, slicePtr);
    return &outputPad;
}

void XModel::FinishCommOptimizeOutput(XRuntime &rt, XTensor &output)
{
    XliteOpAllGather(rt, rt.hiddenStateSlice, rt.hiddenStatePad, TP, false, DBG_LOC);
    aclrtMemcpyAsync(output.ptr, output.bytes, rt.hiddenStatePad.ptr, output.bytes,
                     ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream);
}

void XModel::ForwardMhcAttn(XRuntime &rt, uint32_t layer,
                            std::vector<std::vector<XTensor>> &kvCache,
                            std::vector<XTensor> &freqsCis, XTensor &h)
{
    // KDA-linear vs sparse-MLA dispatch; other MHC attn types use ForwardAttnCXA.
    if (_c.attnType == XMODEL_ATTN_HYBRID_KDA) {
        if (_layerTypes[layer] == XMODEL_LAYER_ATTN_LINEAR) {
            ForwardAttnLinearKda(rt, layer, kvCache, freqsCis[layer], h);
        } else {
            ForwardAttnMLAV2(rt, layer, kvCache, freqsCis[layer], h);
        }
    } else {
        ForwardAttnCXA(rt, layer, kvCache[layer], freqsCis[layer], h);
    }
}

// MHC tail: mean collapse, final norm, optional SP output gather.
void XModel::FinishMhcOutput(XRuntime &rt, XTensor &residual, XTensor &hidden, XTensor &output,
                             bool sp)
{
    XliteOpHcMeanCollapse(rt, residual, hidden, hidden.shape[0], _c.hcMult, _c.hiddenSize);
    if (sp) {
        XliteOpRmsNorm(rt, hidden, norm, hidden, _c.normEps, _c.hiddenSize, true, normBias);
        FinishCommOptimizeOutput(rt, output);
    } else {
        XliteOpRmsNorm(rt, hidden, norm, output, _c.normEps, _c.hiddenSize, true, normBias);
    }
}

void XModel::MaybeCaptureAuxHcMean(XRuntime &rt, XTensor &residual, uint32_t layer, uint32_t tokens)
{
    // MHC aux capture (native parity: residual.mean(dim=1) before the layer's
    // updates). The flat-residual loops use MaybeCaptureAuxHidden's memcpy; the
    // MHC residual is [T, hcMult*hidden], so this is a mean-collapse.
    if (_auxOutputs.empty() || tokens == 0) {
        return;
    }
    for (size_t k = 0; k < _c.auxLayerIds.size(); ++k) {
        if (_c.auxLayerIds[k] != layer) {
            continue;
        }
        // Zero-copy row view of the wrapper's aliased [max_m, hidden] buffer.
        XTensor auxView;
        auxView.Init({tokens, _c.hiddenSize}, _auxOutputs[k].dtype, _auxOutputs[k].ptr);
        XliteOpHcMeanCollapse(rt, residual, auxView, tokens, _c.hcMult, _c.hiddenSize);
        break;
    }
}

void XModel::ForwardLayersCommOptimize(XRuntime &rt, XTensor &xPad,
                                       std::vector<std::vector<XTensor>> &kvCache,
                                       std::vector<XTensor> &deepstackInputEmbeds,
                                       XTensor &freqsCis, XTensor &output)
{
    // Token CP completes local tokens; head TP needs complete input activations.
    const size_t m = rt.currTokens;
    const bool useLocalAttnInput = RunDsaCp(rt);
    if (_c.enableDsaCp && !rt.IsDummyRuntime()) {
        xPad.Memset(0, rt.stream, m * _c.hiddenSize);
    }
    size_t M = 0;
    XTensor &outputPad = *InitCommOptimizeBuffers(rt, xPad.shape[0], M);
    const size_t sizePerTp =
        xPad.shape[0] * _c.hiddenSize / _c.defTpSize * XDtypeBit(embed.dtype) / 8;
    XTensor x, h;
    x.Init({m, _c.hiddenSize}, embed.dtype, xPad.ptr);
    h.Init({M, _c.hiddenSize}, embed.dtype, outputPad.ptr).View(m);

    void *slicePtr = reinterpret_cast<void *>(reinterpret_cast<uint64_t>(xPad.ptr) +
                                              (rt.rankId() % _c.defTpSize) * sizePerTp);
    XTensor xSlice;
    xSlice.Init({xPad.shape[0] / _c.defTpSize, _c.hiddenSize}, xPad.dtype, slicePtr);

    XTensor &attnInput = useLocalAttnInput ? rt.hiddenStateSlice : h;
    for (uint32_t i = 0; i < _c.nLayers; i++) {
        if (i == 0) {
            XTensor &normInput = useLocalAttnInput ? xSlice : x;
            XliteOpRmsNorm(rt, normInput, attnNorm[i], attnInput, _c.normEps, _c.hiddenSize, true,
                           attnNormBias[i]);
        }
        if (IsAuxLayer(i)) {
            XliteOpAllGather(rt, xSlice, xPad, TP, false, DBG_LOC);
            MaybeCaptureAuxHidden(rt, i, xPad);
        }
        XDEBUG_SET_STATE(_rankId == 0 && (i == 0 || i == _c.nDenseLayers));
        XDEBUG_PRINT_X(rt, attnInput, ("L" + std::to_string(i) + " in").c_str(), 1e6f);
        if (useLocalAttnInput) {
            ForwardAttnMLAV2DsaCp(rt, i, kvCache, freqsCis, attnInput);
        } else {
            ForwardAttn(rt, i, kvCache, freqsCis, h);
        }
        XDEBUG_PRINT_X(rt, attnInput, ("L" + std::to_string(i) + " after attn").c_str(), 1e6f);
        XliteOpAddAndRmsNorm(rt, rt.hiddenStateSlice, xSlice, mlpNorm[i], _c.normEps,
                             rt.hiddenStateSlice, mlpNormBias[i]);
        if (!rt.enableMoEAllToAll) {
            XliteOpAllGather(rt, rt.hiddenStateSlice, rt.hiddenStatePad, TP, false, DBG_LOC);
        }
        if (rt.multiTaskParallel) {
            rt.NotifyWaitPeerStream();
        }
        ForwardFFN(rt, i, rt.enableMoEAllToAll ? rt.hiddenStateSlice : h);
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " after ffn").c_str(), 1e6f);
        if (i < _c.deepstackNumLevel) {
            XliteOpAdd(rt, h, deepstackInputEmbeds[i], h);
        }
        if (i < (_c.nLayers - 1)) {
            XliteOpAddAndRmsNorm(rt, rt.hiddenStateSlice, xSlice, attnNorm[i + 1], _c.normEps,
                                 rt.hiddenStateSlice, attnNormBias[i + 1]);
            if (!useLocalAttnInput) {
                XliteOpAllGather(rt, rt.hiddenStateSlice, rt.hiddenStatePad, TP, false, DBG_LOC);
            }
        }
        if (rt.multiTaskParallel) {
            rt.NotifyWaitPeerStream();
        }
    }
    XliteOpAddAndRmsNorm(rt, rt.hiddenStateSlice, xSlice, norm, _c.normEps, rt.hiddenStateSlice,
                         normBias);
    if (IsAuxLayer(_c.nLayers)) {
        XliteOpAllGather(rt, xSlice, xPad, TP, false, DBG_LOC);
        MaybeCaptureAuxHidden(rt, _c.nLayers, xPad);
    }
    FinishCommOptimizeOutput(rt, output);
    rt.PutTensor(outputPad);
}

void XModel::ForwardLayersNaive(XRuntime &rt, XTensor &x,
                                std::vector<std::vector<XTensor>> &kvCache,
                                std::vector<XTensor> &deepstackInputEmbeds, XTensor &freqsCis,
                                XTensor &output)
{
    XTensor &h =
        rt.GetTensor({rt.maxTokensDp, _c.hiddenSize}, embed.dtype, DBG_LOC).View(rt.currTokens);
    for (uint32_t i = 0; i < _c.nLayers; i++) {
        if (i == 0) {
            XliteOpRmsNorm(rt, x, attnNorm[i], h, _c.normEps, x.shape[1], true, attnNormBias[i]);
        }
        MaybeCaptureAuxHidden(rt, i, x);
        XDEBUG_SET_STATE(_rankId == 0 && (i == 0 || i == _c.nDenseLayers));
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " in").c_str(), 1e6f);
        ForwardAttn(rt, i, kvCache, freqsCis, h);
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " after attn").c_str(), 1e6f);
        XliteOpAddAndRmsNorm(rt, h, x, mlpNorm[i], _c.normEps, h, mlpNormBias[i]);
        ForwardFFN(rt, i, h);
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " after ffn").c_str(), 1e6f);
        if (i < _c.deepstackNumLevel) {
            XliteOpAdd(rt, h, deepstackInputEmbeds[i], h);
        }
        if (i < (_c.nLayers - 1)) {
            XliteOpAddAndRmsNorm(rt, h, x, attnNorm[i + 1], _c.normEps, h, attnNormBias[i + 1]);
        }
    }
    XliteOpAddAndRmsNorm(rt, h, x, norm, _c.normEps, output, normBias);
    MaybeCaptureAuxHidden(rt, _c.nLayers, x);
    rt.PutTensor(h);
}

void XModel::ForwardHcPre(XRuntime &rt, XTensor &input, XTensor &hcFn, XTensor &hcScale,
                          XTensor &hcBase, XTensor &output, XTensor &post, XTensor &comb,
                          const XTensor &preMix, XTensor *pre)
{
    const uint32_t hcMult = _c.hcMult;
    const uint32_t hiddenSize = _c.hiddenSize;
    const uint32_t hcDim = hcMult * hiddenSize;
    const uint32_t outFeatures = hcFn.shape[0];  // mix_hc for attn/ffn, hc_mult for head
    const bool headOnly = (outFeatures == hcMult);

    XTensor &mixes = rt.GetTensor({input.shape[0], outFeatures}, FP32, DBG_LOC);
    XTensor &xFlat = input.View({input.shape[0], hcDim});
    XTensor &xNorm = rt.GetTensor({input.shape[0], hcDim}, FP32, DBG_LOC);
    XliteOpRmsNorm(rt, xFlat, XTensor(), xNorm, _c.normEps, hcDim, true);
    XliteOpMatmul(rt, xNorm, hcFn, mixes);
    input.ResetView();
    rt.PutTensor(xNorm);
    // preMix empty (V4): the fused hc_act computes pre internally and merges in
    // the same kernel. preMix given (V4.1): the merge weight is external, so
    // split sinkhorn (post/comb) + merge with the external preMix.
    if (preMix.ptr == nullptr) {
        XliteOpHcAct(rt, mixes, hcScale, hcBase, post, comb, hcMult, _c.hcEps, _c.hcSinkhornIters,
                     headOnly, input, output);
        // V4's fused hc_act never writes a separate pre; callers pass pre==nullptr.
    } else {
        // sinkhorn also writes the routing-weight `pre` (threads across layers);
        // a throwaway scratch absorbs it when the caller doesn't need pre.
        XTensor &preSink =
            (pre != nullptr) ? *pre : rt.GetTensor({input.shape[0], hcMult}, FP32, DBG_LOC);
        XliteOpHcSplitSinkhorn(rt, mixes, hcScale, hcBase, preSink, post, comb, hcMult, _c.hcEps,
                               _c.hcSinkhornIters, headOnly);
        XliteOpHcPre(rt, input, preMix, output, input.shape[0], hcMult, hiddenSize);
        if (pre == nullptr) {
            rt.PutTensor(preSink);
        }
    }
    rt.PutTensor(mixes);
}

void XModel::ForwardHcPost(XRuntime &rt, XTensor &input, XTensor &post, XTensor &comb,
                           XTensor &residual, XTensor &output)
{
    const uint32_t m = post.shape[0];
    XliteOpHcPost(rt, input, post, comb, residual, output, m, _c.hcMult, _c.hiddenSize);
}

void XModel::ForwardLayersMhcCommOptimize(XRuntime &rt, XTensor &xPad,
                                          std::vector<std::vector<XTensor>> &kvCache,
                                          std::vector<XTensor> &freqsCis, XTensor &output)
{
    // Token-sliced MHC loop: HC on TP row slices, GEMM on the pad with AG/RS.
    if (xPad.shape.size() != 2) {
        throw std::runtime_error(
            "ForwardLayersMhcCommOptimize: only the 2-D text path is token-sliceable");
    }
    const size_t mPad = xPad.shape[0];
    const size_t mPadPerTp = mPad / _c.defTpSize;
    const uint32_t hcDim = _c.hcMult * _c.hiddenSize;
    const size_t sizePerTp = mPad * _c.hiddenSize / _c.defTpSize * XDtypeBit(embed.dtype) / 8;
    size_t M = 0;
    XTensor &outputPad = *InitCommOptimizeBuffers(rt, mPad, M);
    XTensor h;
    h.Init({M, _c.hiddenSize}, embed.dtype, outputPad.ptr).View(rt.currTokens);

    XTensor &residual = rt.GetTensor({mPadPerTp, hcDim}, embed.dtype, DBG_LOC);
    XTensor &post = rt.GetTensor({mPadPerTp, _c.hcMult}, FP32, DBG_LOC);
    XTensor &comb = rt.GetTensor({mPadPerTp, _c.hcMult * _c.hcMult}, FP32, DBG_LOC);

    // x is replicated; the row slice needs no collective.
    void *xSlicePtr = reinterpret_cast<void *>(reinterpret_cast<uint64_t>(xPad.ptr) +
                                               (rt.rankId() % _c.defTpSize) * sizePerTp);
    XTensor xSlice;
    xSlice.Init({mPadPerTp, _c.hiddenSize}, embed.dtype, xSlicePtr);
    XliteOpConcatCol(rt, std::vector<XTensor>(_c.hcMult, xSlice), residual);

    for (uint32_t i = 0; i < _c.nLayers; i++) {
        XDEBUG_SET_STATE(_rankId == 0 && (i == 0 || i == _c.nDenseLayers));
        XDEBUG_PRINT_X(rt, residual, ("L" + std::to_string(i) + " in").c_str(), 1e6f);
        ForwardHcPre(rt, residual, hcAttnFn[i], hcAttnScale[i], hcAttnBase[i], rt.hiddenStateSlice,
                     post, comb);
        XliteOpRmsNorm(rt, rt.hiddenStateSlice, attnNorm[i], rt.hiddenStateSlice, _c.normEps,
                       _c.hiddenSize, true, attnNormBias[i]);
        // attention on the pad: AG in, CommOptimize RS out.
        XliteOpAllGather(rt, rt.hiddenStateSlice, rt.hiddenStatePad, TP, false, DBG_LOC);
        ForwardMhcAttn(rt, i, kvCache, freqsCis, h);
        XDEBUG_PRINT_X(rt, rt.hiddenStateSlice, ("L" + std::to_string(i) + " after attn").c_str(),
                       1e6f);
        ForwardHcPost(rt, rt.hiddenStateSlice, post, comb, residual, residual);

        ForwardHcPre(rt, residual, hcFfnFn[i], hcFfnScale[i], hcFfnBase[i], rt.hiddenStateSlice,
                     post, comb);
        XliteOpRmsNorm(rt, rt.hiddenStateSlice, mlpNorm[i], rt.hiddenStateSlice, _c.normEps,
                       _c.hiddenSize, true, mlpNormBias[i]);
        if (i < _c.nDenseLayers && spDenseMlpReplicated) {
            // replicated dense: full output on this rank's slice, no collective
            ForwardMLP(rt, i, rt.hiddenStateSlice, mlpUpGate, mlpDown, false);
        } else {
            // FFN on the pad: AG in, CommOptimize RS out.
            XliteOpAllGather(rt, rt.hiddenStateSlice, rt.hiddenStatePad, TP, false, DBG_LOC);
            ForwardFFN(rt, i, h);
        }
        XDEBUG_PRINT_X(rt, rt.hiddenStateSlice, ("L" + std::to_string(i) + " after ffn").c_str(),
                       1e6f);
        ForwardHcPost(rt, rt.hiddenStateSlice, post, comb, residual, residual);
    }
    FinishMhcOutput(rt, residual, rt.hiddenStateSlice, output, true);
    rt.PutTensor(comb);
    rt.PutTensor(post);
    rt.PutTensor(residual);
    rt.PutTensor(outputPad);
}

void XModel::ForwardLayersMhc(XRuntime &rt, XTensor &x, std::vector<std::vector<XTensor>> &kvCache,
                              std::vector<XTensor> &freqsCis, XTensor &output)
{
    XTensor &residual = rt.GetTensor({x.shape[0], _c.hcMult * _c.hiddenSize}, embed.dtype, DBG_LOC);
    XTensor &h =
        rt.GetTensor({rt.maxTokensDp, _c.hiddenSize}, embed.dtype, DBG_LOC).View(rt.currTokens);
    XTensor &post = rt.GetTensor({x.shape[0], _c.hcMult}, FP32, DBG_LOC);
    XTensor &comb = rt.GetTensor({x.shape[0], _c.hcMult * _c.hcMult}, FP32, DBG_LOC);
    if (x.shape.size() == 2) {
        XliteOpConcatCol(rt, std::vector<XTensor>(_c.hcMult, x), residual);
    }
    for (uint32_t i = 0; i < _c.nLayers; i++) {
        XDEBUG_SET_STATE(_rankId == 0 && (i == 0 || i == _c.nDenseLayers));
        XDEBUG_PRINT_X(rt, i == 0 ? x : residual, ("L" + std::to_string(i) + " in").c_str(), 1e6f);
        MaybeCaptureAuxHcMean(rt, residual, i, static_cast<uint32_t>(x.shape[0]));
        ForwardHcPre(rt, residual, hcAttnFn[i], hcAttnScale[i], hcAttnBase[i], h, post, comb);
        XliteOpRmsNorm(rt, h, attnNorm[i], h, _c.normEps, _c.hiddenSize, true, attnNormBias[i]);
        ForwardMhcAttn(rt, i, kvCache, freqsCis, h);
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " after attn").c_str(), 1e6f);
        ForwardHcPost(rt, h, post, comb, residual, residual);

        ForwardHcPre(rt, residual, hcFfnFn[i], hcFfnScale[i], hcFfnBase[i], h, post, comb);
        XliteOpRmsNorm(rt, h, mlpNorm[i], h, _c.normEps, _c.hiddenSize, true, mlpNormBias[i]);
        ForwardFFN(rt, i, h);
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " after ffn").c_str(), 1e6f);
        ForwardHcPost(rt, h, post, comb, residual, residual);
    }
    // auxLayerIds may name nLayers (final-residual capture, pre-collapse).
    MaybeCaptureAuxHcMean(rt, residual, _c.nLayers, static_cast<uint32_t>(x.shape[0]));
    // KDA head: mean collapse; other MHC types use ForwardHcPre(head).
    if (_c.attnType == XMODEL_ATTN_HYBRID_KDA) {
        FinishMhcOutput(rt, residual, h, output, false);
    } else {
        ForwardHcPre(rt, residual, hcHeadFn, hcHeadScale, hcHeadBase, h, post, comb);
        XliteOpRmsNorm(rt, h, norm, output, _c.normEps, _c.hiddenSize, true, normBias);
    }
    rt.PutTensor(comb);
    rt.PutTensor(post);
    rt.PutTensor(h);
    rt.PutTensor(residual);
}

void XModel::ForwardLayersMhcEngram(XRuntime &rt, XTensor &x,
                                    std::vector<std::vector<XTensor>> &kvCache,
                                    std::vector<XTensor> &freqsCis, XTensor &output)
{
    // V4.1 main block loop: per layer, optional engram gate+inject on the
    // residual (before attn hc_pre), then pipelined mHC attn/ffn with preMix
    // threading (this layer's ffn_pre = next layer's attn preMix; identity at
    // layer 0). Output = hc_collapse(residual, preMix) — no hc_head. preMix is
    // an in-function inter-layer state; engram lookups/mask come from the task.
    const uint32_t hcMult = _c.hcMult;
    const uint32_t hiddenSize = _c.hiddenSize;
    const uint32_t hcDim = hcMult * hiddenSize;
    const uint32_t nLayers = _c.nLayers;
    const uint32_t tokens = static_cast<uint32_t>(x.shape[0]);

    XTensor &residual = rt.GetTensor({tokens, hcDim}, embed.dtype, DBG_LOC);
    XTensor &h =
        rt.GetTensor({rt.maxTokensDp, hiddenSize}, embed.dtype, DBG_LOC).View(rt.currTokens);
    XTensor &post = rt.GetTensor({tokens, hcMult}, FP32, DBG_LOC);
    XTensor &comb = rt.GetTensor({tokens, hcMult * hcMult}, FP32, DBG_LOC);
    // preMix/attnPre/ffnPre are pool-backed buffers whose roles rotate each
    // layer. Hold them as pointers and swap the pointers, never the pool
    // objects: swapping XTensor fields desyncs the pool's ascending-address
    // _used order, and a later GetTensor places a new tensor over a live one.
    XTensor *preMix = &rt.GetTensor({tokens, hcMult}, FP32, DBG_LOC);
    XTensor *attnPre = &rt.GetTensor({tokens, hcMult}, FP32, DBG_LOC);
    XTensor *ffnPre = &rt.GetTensor({tokens, hcMult}, FP32, DBG_LOC);
    // hc_collapse = sum_h preMix[h]*residual[h,hidden] — identical math to XliteOpHcPre's merge
    // (y[m,hidden]=Σ_h pre[h]·x[m,h,hidden]), so reuse it with output as the merge target.
    XTensor &collapsed = rt.GetTensor({tokens, hiddenSize}, embed.dtype, DBG_LOC);

    if (x.shape.size() == 2) {
        XliteOpConcatCol(rt, std::vector<XTensor>(hcMult, x), residual);
    }
    // preMix starts as identity routing (slot 0 = 1.0, rest 0); stage the tiny
    // [T, hcMult] fp32 identity on the host and copy, once per step.
    // Skip the H2D copy in DummyRun: the dummy pool's device pointers are not
    // real NPU memory — an unconditional memcpy segfaults.
    if (!rt.IsDummyRuntime()) {
        std::vector<float> hostPreMix(tokens * hcMult, 0.0f);
        for (uint32_t t = 0; t < tokens; ++t) {
            hostPreMix[t * hcMult] = 1.0f;
        }
        const size_t bytes = hostPreMix.size() * sizeof(float);
        CHECK_ACL(aclrtMemcpyAsync(preMix->ptr, preMix->bytes, hostPreMix.data(), bytes,
                                   ACL_MEMCPY_HOST_TO_DEVICE, rt.stream));
    }

    // engram layer lookup: engramLayerIds is small (V4.1 = [1,14]); linear scan per layer.
    auto engramIndex = [this](uint32_t layer) -> int {
        for (size_t i = 0; i < _c.engramLayerIds.size(); ++i) {
            if (_c.engramLayerIds[i] == layer) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    const bool rotated = engramRotation.ptr != nullptr;
    // Un-rotate scratch (only allocated when the checkpoint is rotated); reused each engram
    // layer. View residual as [T*hcMult*nblk, 32] for the block-diagonal matmul.
    XTensor *unRotated = nullptr;
    if (rotated) {
        unRotated = &rt.GetTensor({static_cast<uint64_t>(tokens) * hcDim}, embed.dtype, DBG_LOC);
    }
    const uint32_t rotBlock = 32;
    const uint32_t nblk = hiddenSize / rotBlock;

    for (uint32_t i = 0; i < nLayers; ++i) {
        XDEBUG_SET_STATE(_rankId == 0 && (i == 0 || i == _c.nDenseLayers));
        XDEBUG_PRINT_X(rt, i == 0 ? x : residual, ("L" + std::to_string(i) + " in").c_str(), 1e6f);
        MaybeCaptureAuxHcMean(rt, residual, i, tokens);
        // --- Engram gate+inject (engram layers only, before attn hc_pre). ---
        // wkv(lookups) → [T,(hcMult+1)*hidden], gate+inject on the residual;
        // empty runtime lookups ⇒ the gate is skipped.
        const int engramIdx = engramIndex(i);
        if (engramIdx >= 0 && engramIdx < static_cast<int>(rt._engramRowsVec.size()) &&
            rt._engramRowsVec[engramIdx].ptr != nullptr) {
            // kv = wkv(lookups) → [T, (hcMult+1)*hidden]; lookups are
            // per-engram-layer, indexed by the engram slot.
            XTensor &kv = rt.GetTensor({tokens, (hcMult + 1) * hiddenSize}, BF16, DBG_LOC);
            XliteOpMatmul(rt, rt._engramRowsVec[engramIdx], engramWkv[engramIdx], kv);
            // gate math runs on the un-rotated residual (rotated ckpt) or the residual itself.
            // For the rotated path: hiddenMath = residual @ rotation (block-diagonal [32,32]).
            XTensor *hiddenMath = &residual;
            if (rotated) {
                XTensor &resFlat =
                    residual.View({static_cast<uint64_t>(tokens) * hcMult * nblk, rotBlock});
                XTensor &unFlat =
                    unRotated->View({static_cast<uint64_t>(tokens) * hcMult * nblk, rotBlock});
                XliteOpMatmul(rt, resFlat, engramRotation, unFlat);
                residual.ResetView();
                unRotated->ResetView();
                hiddenMath = unRotated;
            }
            // residual is [T, hcMult, hidden] (3D view for the gate); out written back to residual.
            XTensor &resView = residual.View({tokens, hcMult, hiddenSize});
            XTensor &mathView = hiddenMath->View({tokens, hcMult, hiddenSize});
            XliteOpEngramGate(rt, mathView, resView, kv, engramQWeight[engramIdx],
                              engramKWeight[engramIdx], rt._engramMask, resView, hcMult, hiddenSize,
                              _c.normEps);
            residual.ResetView();
            if (hiddenMath != &residual) {
                hiddenMath->ResetView();
            }
            rt.PutTensor(kv);
        }

        ForwardHcPre(rt, residual, hcAttnFn[i], hcAttnScale[i], hcAttnBase[i], h, post, comb,
                     *preMix, attnPre);
        XliteOpRmsNorm(rt, h, attnNorm[i], h, _c.normEps, _c.hiddenSize, true, attnNormBias[i]);
        ForwardAttnCXA(rt, i, kvCache[i], freqsCis[i], h);
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " after attn").c_str(), 1e6f);
        ForwardHcPost(rt, h, post, comb, residual, residual);

        ForwardHcPre(rt, residual, hcFfnFn[i], hcFfnScale[i], hcFfnBase[i], h, post, comb, *attnPre,
                     ffnPre);
        XliteOpRmsNorm(rt, h, mlpNorm[i], h, _c.normEps, _c.hiddenSize, true, mlpNormBias[i]);
        ForwardFFN(rt, i, h);
        XDEBUG_PRINT_X(rt, h, ("L" + std::to_string(i) + " after ffn").c_str(), 1e6f);
        ForwardHcPost(rt, h, post, comb, residual, residual);

        // Role rotation by pointer swap (see the buffer comment above).
        std::swap(preMix, ffnPre);
        std::swap(attnPre, ffnPre);
        // After both swaps: preMix = this layer's ffn_pre, attnPre and ffnPre
        // point at the two stale slots (overwritten by the next iteration).
    }

    // auxLayerIds may name nLayers (final-residual capture, pre-collapse).
    MaybeCaptureAuxHcMean(rt, residual, _c.nLayers, tokens);
    XTensor &resView = residual.View({tokens, hcMult, hiddenSize});
    XliteOpHcPre(rt, resView, *preMix, collapsed, tokens, hcMult, hiddenSize);
    residual.ResetView();
    XliteOpRmsNorm(rt, collapsed, norm, output, _c.normEps, hiddenSize, true, normBias);

    if (unRotated != nullptr) {
        rt.PutTensor(*unRotated);
    }
    rt.PutTensor(collapsed);
    rt.PutTensor(*ffnPre);
    rt.PutTensor(*attnPre);
    rt.PutTensor(*preMix);
    rt.PutTensor(comb);
    rt.PutTensor(post);
    rt.PutTensor(h);
    rt.PutTensor(residual);
}

void XModel::NormalizeFreqsCis(std::vector<XTensor> &freqsCis) const
{
    // Broadcast a single shared rope table (GLM5/Qwen-VL) to all layers; V4/V4.1
    // pass per-layer tables (YaRN scaling differs with compress_ratio).
    if (freqsCis.empty()) {
        throw std::runtime_error("freqs_cis must not be empty");
    }
    if (freqsCis.size() > 1) {
        if (freqsCis.size() != _c.nLayers) {
            throw std::runtime_error(
                "freqs_cis must hold one shared table or one table per layer (" +
                std::to_string(_c.nLayers) + "), got " + std::to_string(freqsCis.size()));
        }
        if (_c.hcMult == 0) {
            throw std::runtime_error("per-layer freqs_cis requires the MHC path (hc_mult > 0)");
        }
    } else {
        XTensor shared = freqsCis[0];
        freqsCis.assign(_c.nLayers, shared);
    }
}

void XModel::ForwardEmbedAndLayers(XRuntime &rt, XTensor &input,
                                   std::vector<std::vector<XTensor>> &kvCache,
                                   std::vector<XTensor> &deepstackInputEmbeds,
                                   std::vector<XTensor> &freqsCis, XTensor &h)
{
    NormalizeFreqsCis(freqsCis);
    _inputIds.Init(input.shape, input.dtype, input.ptr);
    // NormalizeFreqsCis above already broadcast a shared table or validated
    // per-layer tables, so freqsCis holds exactly nLayers entries here. The MHC
    // paths index per-layer; the non-MHC path below uses freqsCis[0] directly.
    std::vector<XTensor> freqs;
    if (_c.hcMult != 0) {
        freqs = freqsCis;
    }
    if (_c.hcMult == 0) {
        // under DP, different ranks may routed differently with `enableCommOptimize`
        // enabled/disabled;
        // thus, `ForwardFNN` from both paths must be guarded for correct DP communications
        if (rt.enableCommOptimize) {
            size_t m = rt.currTokens, mPad = ROUND_UP(rt.currTokens, _c.defTpSize);
            XTensor &xPad = rt.GetTensor({mPad, _c.hiddenSize}, embed.dtype, DBG_LOC);
            ForwardParallelEmbed(rt, input, embed, xPad.View(m));
            ForwardLayersCommOptimize(rt, xPad.View(mPad), kvCache, deepstackInputEmbeds,
                                      freqsCis[0], h);
            rt.PutTensor(xPad);
        } else {
            XTensor &x = rt.GetTensor({rt.currTokens, _c.hiddenSize}, embed.dtype, DBG_LOC);
            ForwardParallelEmbed(rt, input, embed, x);
            ForwardLayersNaive(rt, x, kvCache, deepstackInputEmbeds, freqsCis[0], h);
            rt.PutTensor(x);
        }
    } else if (UseMhcSp(rt)) {
        // MHC long-prefill SP: token-sliced loop over the padded embed output.
        size_t m = rt.currTokens, mPad = ROUND_UP(m, _c.defTpSize);
        XTensor &xPad = rt.GetTensor({mPad, _c.hiddenSize}, embed.dtype, DBG_LOC);
        ForwardParallelEmbed(rt, input, embed, xPad.View(m));
        // View mutates in place; restore the padded shape for the SP loop.
        xPad.View(mPad);
        ForwardLayersMhcCommOptimize(rt, xPad, kvCache, freqs, h);
        rt.PutTensor(xPad);
    } else {
        // Naive MHC leaves pad buffers uninitialized; keep CommOptimize off.
        rt.enableCommOptimize = false;
        XTensor &x = rt.GetTensor({rt.currTokens, _c.hiddenSize}, embed.dtype, DBG_LOC);
        ForwardParallelEmbed(rt, input, embed, x);
        // V4.1 (engramLayerIds non-empty) dispatches the pipelined-mHC + engram orchestration;
        // V4 (engramLayerIds empty) keeps the original ForwardLayersMhc path (byte-identical).
        if (!_c.engramLayerIds.empty()) {
            ForwardLayersMhcEngram(rt, x, kvCache, freqs, h);
        } else {
            ForwardLayersMhc(rt, x, kvCache, freqs, h);
        }
        rt.PutTensor(x);
    }
}

void XModel::RegisterForwardHandlers(XRuntime &rt)
{
    auto wrap = [this](auto fn) {
        return [this, fn](XRuntime &rt, ForwardTask &t) {
            if (!t.auxOutputs.empty()) {
                SetAuxOutputs(t.auxOutputs);
            }
            fn(rt, t);
            if (!t.auxOutputs.empty()) {
                ClearAuxOutputs();
            }
        };
    };
    rt.RegisterForwardTaskHandler(ForwardTask::FORWARD, wrap([this](XRuntime &rt, ForwardTask &t) {
                                      Forward(rt, t.input, t.attnMeta, t.kvCache,
                                              t.deepstackInputEmbeds, t.freqsCis, t.output);
                                  }));
    rt.RegisterForwardTaskHandler(
        ForwardTask::FORWARD_AND_GET_LOGITS, wrap([this](XRuntime &rt, ForwardTask &t) {
            ForwardAndGetLogits(rt, t.input, t.attnMeta, t.kvCache, t.deepstackInputEmbeds,
                                t.freqsCis, t.indices, t.output);
        }));
    rt.RegisterForwardTaskHandler(
        ForwardTask::FORWARD_WITH_INPUTS_EMBEDS, wrap([this](XRuntime &rt, ForwardTask &t) {
            ForwardWithInputsEmbeds(rt, t.input, t.attnMeta, t.kvCache, t.deepstackInputEmbeds,
                                    t.freqsCis, t.inputIds, t.output);
        }));
    rt.RegisterForwardTaskHandler(ForwardTask::FORWARD_GET_LOGITS,
                                  wrap([this](XRuntime &rt, ForwardTask &t) {
                                      ForwardGetLogits(rt, t.input, t.indices, t.output);
                                  }));
}

void XModel::ForwardGetLogits(XRuntime &rt, XTensor &input, XTensor &indices, XTensor &output)
{
    uint32_t batch = rt._batch;
    XTensor localOutput({output.shape[1], output.shape[2]}, output.dtype, output.ptr);

    if (batch < input.shape[0]) {
        XTensor &x = rt.GetTensor({batch, _c.hiddenSize}, input.dtype, DBG_LOC);
        XliteOpEmbed(rt, indices, input, 0, input.shape[0], x);
        XliteOpMatmul(rt, x, head, localOutput);
        rt.PutTensor(x);
    } else {
        XliteOpMatmul(rt, input, head, localOutput);
    }

    if (_c.defTpSize > 1) {
        XliteOpAllGather(rt, localOutput, output, TP, false, DBG_LOC);
    }
}

void XModel::ForwardWithInputsEmbeds(XRuntime &rt, XTensor &input, XModelAttnMeta &attnMeta,
                                     std::vector<std::vector<XTensor>> &kvCache,
                                     std::vector<XTensor> &deepstackInputEmbeds,
                                     std::vector<XTensor> &freqsCis, XTensor &inputIds,
                                     XTensor &output)
{
    CheckForwardParam(rt, kvCache);
    rt.PrepareAttn(attnMeta, _c.maxBatchedTokens, _c.maxBatch, _c.maxSeqLen, _c.nHeads, _c.nKvHeads,
                   _c.blockSizes, _c.hiddenSize, _c.nRoutedExperts, _c.defDpSize,
                   static_cast<int>(embed.dtype),
                   (_c.nDenseLayers < _c.nLayers) ? static_cast<int>(moeGate[_c.nDenseLayers].dtype)
                                                  : static_cast<int>(embed.dtype),
                   _c.indexTopK, _layerTypes, _c.compressRatios, _c.indexKpool,
                   _c.indexKpoolCompress, _c.candidateTopkBlocks);
    if (rt.batchedTokens < input.shape[0]) {
        input.View(rt.batchedTokens);
        inputIds.View(rt.batchedTokens);
    }
    rt.currTokens = input.shape[0];
    rt.maxTokensDp = PadForDp(rt) ? output.OrigShape()[0] : rt.currTokens;
    output.View(rt.currTokens);

    NormalizeFreqsCis(freqsCis);

    ConfigRtCommOptimize(rt, rt.currTokens);
    if (inputIds.ptr != nullptr && inputIds.numel != 0) {
        _inputIds.Init(inputIds.shape, inputIds.dtype, inputIds.ptr);
    }
    if (UseMhcSp(rt)) {
        // MHC SP over padded embeds; copy to a pooled pad to preserve caller data.
        size_t m = input.shape[0], mPad = ROUND_UP(m, _c.defTpSize);
        XTensor *xPadPtr = &rt.GetTensor({mPad, _c.hiddenSize}, embed.dtype, DBG_LOC);
        aclrtMemcpyAsync(xPadPtr->ptr, input.bytes, input.ptr, input.bytes,
                         ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream);
        ForwardLayersMhcCommOptimize(rt, *xPadPtr, kvCache, freqsCis, output);
        rt.PutTensor(*xPadPtr);
    } else if (_c.hcMult > 0) {
        // MHC models (GLM5, V4, V4.1): the naive/CommOptimize layer loops route
        // attention through ForwardAttn, which has no MHC dispatch; reuse the MHC
        // loop exactly like Forward() does. enableCommOptimize stays off (same
        // rationale as in Forward: ReduceScatter would hit uninitialized MHC pad
        // buffers). vLLM always feeds embeds for multimodal models (even text-only
        // requests), so this is the MHC models' main serving path, not a corner case.
        rt.enableCommOptimize = false;
        // V4.1 (engramLayerIds non-empty) needs the engram-aware loop; same dispatch
        // as the input_ids path (ForwardEmbedAndLayers).
        if (!_c.engramLayerIds.empty()) {
            ForwardLayersMhcEngram(rt, input, kvCache, freqsCis, output);
        } else {
            ForwardLayersMhc(rt, input, kvCache, freqsCis, output);
        }
    } else if (rt.enableCommOptimize) {
        size_t mPad = ROUND_UP(input.shape[0], _c.defTpSize);
        XTensor *xPadPtr, xPad;
        if (input.OrigShape()[0] >= mPad) {
            xPad.Init({mPad, _c.hiddenSize}, embed.dtype, input.ptr);
            xPadPtr = &xPad;
        } else {
            xPadPtr = &rt.GetTensor({mPad, _c.hiddenSize}, embed.dtype, DBG_LOC);
            aclrtMemcpyAsync(xPadPtr->ptr, input.bytes, input.ptr, input.bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream);
        }
        ForwardLayersCommOptimize(rt, *xPadPtr, kvCache, deepstackInputEmbeds, freqsCis[0], output);
        rt.PutTensor(*xPadPtr);
    } else {
        ForwardLayersNaive(rt, input, kvCache, deepstackInputEmbeds, freqsCis[0], output);
    }
}

void XModel::Forward(XRuntime &rt, XTensor &input, XModelAttnMeta &attnMeta,
                     std::vector<std::vector<XTensor>> &kvCache,
                     std::vector<XTensor> &deepstackInputEmbeds, std::vector<XTensor> &freqsCis,
                     XTensor &output)
{
    CheckForwardParam(rt, kvCache);
    rt.PrepareAttn(attnMeta, _c.maxBatchedTokens, _c.maxBatch, _c.maxSeqLen, _c.nHeads, _c.nKvHeads,
                   _c.blockSizes, _c.hiddenSize, _c.nRoutedExperts, _c.defDpSize,
                   static_cast<int>(embed.dtype),
                   (_c.nDenseLayers < _c.nLayers) ? static_cast<int>(moeGate[_c.nDenseLayers].dtype)
                                                  : static_cast<int>(embed.dtype),
                   _c.indexTopK, _layerTypes, _c.compressRatios, _c.indexKpool,
                   _c.indexKpoolCompress, _c.candidateTopkBlocks);
    if (rt.batchedTokens < input.shape[0]) {
        input.View(rt.batchedTokens);
    }
    rt.currTokens = input.shape[0];
    rt.maxTokensDp = PadForDp(rt) ? output.OrigShape()[0] : rt.currTokens;
    output.View(rt.currTokens);

    ConfigRtCommOptimize(rt, rt.currTokens);
    ForwardEmbedAndLayers(rt, input, kvCache, deepstackInputEmbeds, freqsCis, output);
}

void XModel::ForwardAndGetLogits(XRuntime &rt, XTensor &input, XModelAttnMeta &attnMeta,
                                 std::vector<std::vector<XTensor>> &kvCache,
                                 std::vector<XTensor> &deepstackInputEmbeds,
                                 std::vector<XTensor> &freqsCis, XTensor &indices, XTensor &output)
{
    CheckForwardParam(rt, kvCache);
    rt.PrepareAttn(attnMeta, _c.maxBatchedTokens, _c.maxBatch, _c.maxSeqLen, _c.nHeads, _c.nKvHeads,
                   _c.blockSizes, _c.hiddenSize, _c.nRoutedExperts, _c.defDpSize,
                   static_cast<int>(embed.dtype),
                   (_c.nDenseLayers < _c.nLayers) ? static_cast<int>(moeGate[_c.nDenseLayers].dtype)
                                                  : static_cast<int>(embed.dtype),
                   _c.indexTopK, _layerTypes, _c.compressRatios, _c.indexKpool,
                   _c.indexKpoolCompress, _c.candidateTopkBlocks);
    if (rt.batchedTokens < input.shape[0]) {
        input.View(rt.batchedTokens);
    }
    rt.currTokens = input.shape[0];
    // shape of output: world_size, numTokens, vocab_size // world_size (numTokens = maxTokensDp)
    rt.maxTokensDp = PadForDp(rt) ? output.OrigShape()[output.shape.size() - 2] : rt.currTokens;

    ConfigRtCommOptimize(rt, rt.currTokens);
    XTensor &h =
        rt.GetTensor({rt.maxTokensDp, _c.hiddenSize}, embed.dtype, DBG_LOC).View(rt.currTokens);
    ForwardEmbedAndLayers(rt, input, kvCache, deepstackInputEmbeds, freqsCis, h);
    // here, output is not contiguous by `numTokens` dimension, thus we must view `h` instead
    // TODO: change output's shape to be of `numTokens, world_size, vocab_size // world_size`
    ForwardGetLogits(rt, h.View(rt.maxTokensDp), indices, output);
    rt.PutTensor(h);
}

void XModel::CheckForwardParam(XRuntime &rt, std::vector<std::vector<XTensor>> &kvCache)
{
    if (rt.rankId() != _rankId || rt.tpSize() != _c.defTpSize || rt.dpSize() != _c.defDpSize) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": check runtime communication setting failed");
    }

    if (!rt.Inited()) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": xlite runtime not inited");
    }

    if (kvCache.size() != _c.nLayers) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": state cache size must equal nLayers");
    }

    if (IsHybridGdn(_c.attnType)) {
        uint32_t expectedKvHeads = std::max(_c.nKvHeads / _c.defTpSize, static_cast<uint32_t>(1));
        uint32_t nLocalKHeads = _c.linearNumKHeads / _c.defTpSize;
        uint32_t nLocalVHeads = _c.linearNumVHeads / _c.defTpSize;
        if (_c.linearNumKHeads % _c.defTpSize != 0 || _c.linearNumVHeads % _c.defTpSize != 0 ||
            nLocalKHeads == 0 || nLocalVHeads == 0 || nLocalVHeads % nLocalKHeads != 0) {
            throw std::runtime_error("hybrid GDN requires divisible TP and grouped heads");
        }
        uint32_t convDim =
            nLocalKHeads * _c.linearKeyHeadDim * 2 + nLocalVHeads * _c.linearValueHeadDim;
        for (uint32_t i = 0; i < _c.nLayers; i++) {
            if (kvCache[i].size() != 2) {
                throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                         ": each layer must provide two state tensors");
            }
            const XTensor &c0 = kvCache[i][0];
            const XTensor &c1 = kvCache[i][1];
            if (_layerTypes[i] == XMODEL_LAYER_ATTN_FULL) {
                if (c0.shape.size() != 4 || c1.shape.size() != 4 ||
                    c0.shape[1] != _c.blockSizes[0] || c1.shape[1] != _c.blockSizes[0] ||
                    c0.shape[2] != expectedKvHeads || c1.shape[2] != expectedKvHeads ||
                    c0.shape[3] != _c.headDim || c1.shape[3] != _c.headDim) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": full-attention cache shape mismatch at layer " + std::to_string(i));
                }
            } else {
                if (!rt.IsDummyRuntime()) {
                    uint32_t width = _c.linearConvKernelDim;
                    if (width < 2 || width > 4 || convDim % 64 != 0 ||
                        _c.linearKeyHeadDim % 16 != 0 || _c.linearValueHeadDim % 64 != 0 ||
                        _c.linearKeyHeadDim > 128 || _c.linearValueHeadDim > 128 ||
                        c0.shape.size() != 3 || c0.shape[1] < width - 1 || c0.shape[2] != convDim ||
                        c0.stride.size() != 3 || c0.stride[2] != 1 || c0.stride[1] != convDim ||
                        c0.stride[0] < c0.shape[1] * convDim || c1.shape.size() != 4 ||
                        c1.shape[1] != nLocalVHeads || c1.shape[2] != _c.linearValueHeadDim ||
                        c1.shape[3] != _c.linearKeyHeadDim || c1.stride.size() != 4 ||
                        c1.stride[3] != 1 || c1.stride[2] != _c.linearKeyHeadDim ||
                        c1.stride[1] != _c.linearKeyHeadDim * _c.linearValueHeadDim ||
                        c1.stride[0] < nLocalVHeads * _c.linearKeyHeadDim * _c.linearValueHeadDim ||
                        c0.shape[0] < 2 || c1.shape[0] < 2 || c0.dtype != embed.dtype ||
                        (c1.dtype != embed.dtype && c1.dtype != FP32)) {
                        throw std::runtime_error(
                            "unsupported native GDN cache descriptor at layer " +
                            std::to_string(i));
                    }
                }
            }
        }
    } else if (IsHybridKda(_c.attnType)) {
        // GLM-5.3-Flash: per-layer tuples. KDA layers carry the native mamba pool
        // (conv [S, K-1, 3*localProj] + ssm [S, H, headDim, headDim] fp32,
        // glm5next/kda.py); MLA layers carry sparse-MLA + kpool indexer caches
        // (kCache/peCache/indexKCache plus an optional tail ring). See buildKvCache
        // for the C++-internal counterpart.
        uint32_t expectedKvHeads = std::max(_c.nKvHeads / _c.defTpSize, static_cast<uint32_t>(1));
        uint32_t nLocalHeads = _c.linearNumKHeads / _c.defTpSize;
        if (_c.linearNumKHeads % _c.defTpSize != 0 || nLocalHeads == 0 ||
            _c.linearNumKHeads != _c.linearNumVHeads) {
            throw std::runtime_error("hybrid KDA requires divisible TP and q|k|v head parity");
        }
        uint32_t width = _c.linearConvKernelDim;
        uint32_t convDim = 3 * nLocalHeads * _c.linearKeyHeadDim;
        for (uint32_t i = 0; i < _c.nLayers; i++) {
            if (_layerTypes[i] == XMODEL_LAYER_ATTN_LINEAR) {
                if (kvCache[i].size() != 2) {
                    throw std::runtime_error(std::string(__FILE__) + ":" +
                                             std::to_string(__LINE__) +
                                             ": KDA layer must provide a conv+ssm state tuple");
                }
                if (rt.IsDummyRuntime()) {
                    continue;
                }
                const XTensor &c0 = kvCache[i][0];
                const XTensor &c1 = kvCache[i][1];
                if (c0.shape.size() != 3 || c0.shape[0] < 2 || c0.shape[1] < width - 1 ||
                    c0.shape[2] != convDim || c0.stride.size() != 3 || c0.stride[2] != 1 ||
                    c0.stride[1] != convDim ||
                    c0.stride[0] < static_cast<uint64_t>(c0.shape[1]) * convDim ||
                    c0.dtype != embed.dtype || c1.shape.size() != 4 || c1.shape[0] != c0.shape[0] ||
                    c1.shape[1] != nLocalHeads || c1.shape[2] != _c.linearKeyHeadDim ||
                    c1.shape[3] != _c.linearKeyHeadDim || c1.stride.size() != 4 ||
                    c1.stride[3] != 1 || c1.stride[2] != _c.linearKeyHeadDim ||
                    c1.stride[1] !=
                        static_cast<uint64_t>(_c.linearKeyHeadDim) * _c.linearKeyHeadDim ||
                    c1.stride[0] < static_cast<uint64_t>(nLocalHeads) * _c.linearKeyHeadDim *
                                       _c.linearKeyHeadDim ||
                    c1.dtype != FP32) {
                    throw std::runtime_error("unsupported native KDA cache descriptor at layer " +
                                             std::to_string(i));
                }
            } else {
                bool hasTail = _c.indexKpoolCompress && _c.indexKpool > 1;
                if (kvCache[i].size() != (hasTail ? 4u : 3u)) {
                    throw std::runtime_error(std::string(__FILE__) + ":" +
                                             std::to_string(__LINE__) +
                                             ": MLA layer cache tuple must match kpool config");
                }
                const XTensor &kC = kvCache[i][0];
                const XTensor &peC = kvCache[i][1];
                const XTensor &ik = kvCache[i][2];
                if (kC.shape.size() != 4 || kC.shape[1] != _c.blockSizes[0] ||
                    kC.shape[2] != expectedKvHeads || kC.shape[3] != _c.kvLoraRank) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": k nope cache's shape not match [block_num, block_size, kv_head_num, "
                        "kv_lora_rank] at layer " +
                        std::to_string(i));
                }
                if (peC.shape.size() != 4 || peC.shape[1] != _c.blockSizes[0] ||
                    peC.shape[2] != expectedKvHeads || peC.shape[3] != _c.ropeHeadDim) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": pe cache's shape not match [block_num, block_size, kv_head_num, "
                        "rope_head_dim] at layer " +
                        std::to_string(i));
                }
                uint32_t expectIdxBlockSize =
                    _c.blockSizes.size() > 1 ? _c.blockSizes[1] : _c.blockSizes[0];
                if (ik.shape.size() != 4 || ik.shape[1] != expectIdxBlockSize || ik.shape[2] != 1 ||
                    ik.shape[3] != _c.indexHeadDim) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": index k cache's shape not match [block_num, block_size, 1, "
                        "index_head_size] at layer " +
                        std::to_string(i));
                }
                if (hasTail) {
                    // Ring capacity grows under spec decoding; only the lower bound is
                    // validated (matches xlite.py's tail check).
                    const XTensor &tc = kvCache[i][3];
                    if (tc.shape.size() != 3 || tc.shape[0] == 0 || tc.shape[1] < _c.indexKpool ||
                        tc.shape[2] != 2 * _c.indexHeadDim || tc.dtype != FP32) {
                        throw std::runtime_error(
                            "tail ring cache must be [tailBlocks>=1, indexKpool>=kpool, "
                            "2*indexHeadDim] fp32 at layer " +
                            std::to_string(i));
                    }
                }
            }
        }
    } else if (_c.attnType == XMODEL_ATTN_MHA) {
        XTensor &kCache = kvCache[0][0];
        XTensor &vCache = kvCache[0][1];
        uint32_t expectedKvHeads = std::max(_c.nKvHeads / _c.defTpSize, static_cast<uint32_t>(1));
        if (kCache.shape[1] != _c.blockSizes[0] || vCache.shape[1] != _c.blockSizes[0] ||
            kCache.shape[2] != expectedKvHeads || vCache.shape[2] != expectedKvHeads ||
            kCache.shape[3] != _c.headDim || vCache.shape[3] != _c.headDim) {
            throw std::runtime_error(
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                ": kv cache's shape not match [block_num, block_size, kv_head_num, head_size]");
        }
    } else if (_c.attnType == XMODEL_ATTN_MLA || _c.attnType == XMODEL_ATTN_DSA) {
        XTensor &kCache = kvCache[0][0];
        XTensor &vCache = kvCache[0][1];
        uint32_t expectedKvHeads = std::max(_c.nKvHeads / _c.defTpSize, static_cast<uint32_t>(1));
        if (kCache.shape[1] != _c.blockSizes[0] || kCache.shape[2] != expectedKvHeads ||
            kCache.shape[3] != _c.kvLoraRank) {
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                     ": k nope cache's shape not match [block_num, block_size, "
                                     "kv_head_num, kv_lora_rank]");
        }
        if (vCache.shape[1] != _c.blockSizes[0] || vCache.shape[2] != expectedKvHeads ||
            vCache.shape[3] != _c.ropeHeadDim) {
            throw std::runtime_error(
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                ": pe cache's shape not match [block_num, block_size, kv_head_num, rope_head_dim]");
        }
        if (_c.attnType == XMODEL_ATTN_DSA) {
            for (uint32_t i = 0; i < _c.nLayers; ++i) {
                const bool sfaC8 = !_c.sfaC8Mask.empty() && _c.sfaC8Mask[i];
                if (sfaC8) {
                    const XTensor &k = kvCache[i][0];
                    if (kvCache[i].size() != 5 || k.dtype != INT8 || k.shape.size() != 4 ||
                        k.shape[1] != _c.blockSizes[0] || k.shape[2] != 1) {
                        throw std::invalid_argument("SFA-C8 cache shape/dtype mismatch");
                    }
                }
                if (_c.indexC8Mask.empty() || !_c.indexC8Mask[i]) {
                    continue;
                }
                if (kvCache[i].size() != (sfaC8 ? 5u : 4u)) {
                    throw std::invalid_argument("DSA cache tuple must match indexC8Mask");
                }
                if (i < _c.indexFullMask.size() && !_c.indexFullMask[i]) {
                    continue;
                }
                const XTensor &ik = kvCache[i][2];
                if (ik.shape.size() != 4 || ik.shape[1] != _c.blockSizes[0] || ik.shape[2] != 1 ||
                    ik.shape[3] != _c.indexHeadDim || ik.dtype != INT8) {
                    throw std::invalid_argument("DSA index K cache shape/dtype mismatch");
                }
                if (embed.dtype != BF16 || kvCache[i][3].dtype != FP16 ||
                    kvCache[i][3].shape != std::vector<size_t>{ik.shape[0], ik.shape[1], 1, 1}) {
                    throw std::invalid_argument(
                        "LI-C8 requires BF16 input and a paired FP16 scale cache");
                }
            }
            XTensor &indexKCache = kvCache[0][2];
            if (indexKCache.shape[1] != _c.blockSizes[0] || indexKCache.shape[2] != 1 ||
                indexKCache.shape[3] != _c.indexHeadDim) {
                throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                         ": DSA index k cache's shape not match [block_num, "
                                         "block_size, 1, index_head_size]");
            }
        }
    } else if (_c.attnType == XMODEL_ATTN_CXA) {
        // Per-layer tuple (see CxaCacheIndex): indexer_*/compress_kv/state
        // presence is role-driven (V4.1) or ratio-driven (V4); the 6th scale
        // slot is LI-C8 layers only. V4 validates one representative layer;
        // V4.1 validates every layer against its role.
        auto isEmpty = [](XTensor &t) { return t.numel == 0 || t.shape.empty(); };
        auto checkShape = [](XTensor &t, uint32_t blockSize, uint32_t headNum, size_t dim,
                             const char *what) {
            if (t.shape.size() != 4 || t.shape[1] != blockSize || t.shape[2] != headNum ||
                t.shape[3] != dim) {
                throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                         ": CXA " + what +
                                         " shape not match [block_num, "
                                         "block_size, head_num, dim]");
            }
        };

        bool hasC8 = false;
        for (uint32_t i = 0; i < _c.nLayers; ++i) {
            bool c8Layer = !_c.indexC8Mask.empty() && _c.indexC8Mask[i];
            if (kvCache[i].size() != (c8Layer ? 6 : 5)) {
                throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                         ": CXA kv cache tuple size must match indexC8Mask");
            }
            hasC8 = hasC8 || c8Layer;
        }

        if (IsV41()) {
            // V4.1 per-layer role validation: indexer_state always empty (no
            // idxComp). indexer_k written on owns-k kv-source layers, aliased
            // on index-source consumers, empty otherwise. compress_kv written
            // only on kv-source layers but READ by every ratio>0 layer (readers
            // carry the adapter-bound source plane). state is consumed only by
            // the compressor write path — non-empty on ratio-2 kv-source only.
            // candidateSourceLayer is otherwise unread by the engine (the mode
            // derivation consults the role flags); cross-check it here so the
            // adapter-bound field carries real semantics.
            if (_c.candidateSourceLayer >= 0) {
                if (static_cast<uint32_t>(_c.candidateSourceLayer) >= _c.v41Roles.size() ||
                    !_c.v41Roles[_c.candidateSourceLayer].isCandidateSource) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": candidate_source_layer must reference an is_candidate_source role");
                }
            }
            for (uint32_t i = 0; i < _c.nLayers; ++i) {
                bool c8Layer = !_c.indexC8Mask.empty() && _c.indexC8Mask[i];
                bool isIndexSource = LayerHasIndexer(i);
                bool isKvSource = LayerHasCompress(i);
                uint32_t coff = LayerCoff(i);  // 1 for V4.1 (no overlap)
                uint32_t ratio = _c.compressRatios.empty() ? 0 : _c.compressRatios[i];

                XTensor &indexerState = kvCache[i][0];
                if (!isEmpty(indexerState)) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": CXA V4.1 indexer_state must be empty (no idxComp compressor)");
                }
                XTensor &indexerK = kvCache[i][1];
                if (isIndexSource) {
                    if (isEmpty(indexerK)) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 index_k must be non-empty on is_index_source layer");
                    }
                    // Per-ratio storage block size: accept shape[1] (see
                    // StorageBlockSize).
                    if (indexerK.shape.size() != 4 || indexerK.shape[1] == 0 ||
                        indexerK.shape[2] != 1 || indexerK.shape[3] != _c.indexHeadDim) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 indexer k cache shape not match [block_num, "
                            "storage_block_size(per-ratio), 1, index_head_dim]");
                    }
                    if (c8Layer) {
                        const XTensor &indexerKScale = kvCache[i][CXA_INDEXER_K_SCALE];
                        if (indexerK.dtype != INT8 || indexerKScale.dtype != FP16 ||
                            indexerKScale.shape !=
                                std::vector<size_t>{indexerK.shape[0], indexerK.shape[1], 1, 1}) {
                            throw std::runtime_error(
                                std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                ": CXA LI-C8 requires an int8 indexer k cache and a paired fp16 "
                                "scale cache [block_num, block_size, 1, 1]");
                        }
                    } else {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 index-source layers must be C8 (index-K write path is "
                            "unconditionally QuantCacheC8)");
                    }
                } else if (!isEmpty(indexerK)) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": CXA V4.1 index_k must be empty on non-index-source layer");
                }

                XTensor &compressKv = kvCache[i][2];
                XTensor &state = kvCache[i][3];
                if (isKvSource) {
                    if (isEmpty(compressKv)) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 compress_kv must be non-empty on is_kv_source layer");
                    }
                    // Per-ratio storage block size: accept shape[1] (see
                    // StorageBlockSize).
                    if (compressKv.shape.size() != 4 || compressKv.shape[1] == 0 ||
                        compressKv.shape[2] != 1 || compressKv.shape[3] != _c.headDim) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 compress kv cache shape not match [block_num, "
                            "storage_block_size(per-ratio), 1, head_dim]");
                    }
                    // ratio-1 source has no state (bypass path writes no state);
                    // ratio-2 source carries the 32-row ring state.
                    if (ratio == 2) {
                        if (isEmpty(state)) {
                            throw std::runtime_error(
                                std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                ": CXA V4.1 state must be non-empty on ratio-2 kv source");
                        }
                        if (state.shape.size() != 4 || state.shape[1] == 0 || state.shape[2] != 1 ||
                            state.shape[3] != 2 * coff * _c.headDim) {
                            throw std::runtime_error(
                                std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                ": CXA V4.1 state cache shape not match [block_num, "
                                "block_size(per-ratio), 1, 2*coff*head_dim]");
                        }
                    } else if (!isEmpty(state)) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 state must be empty on ratio-1 kv source");
                    }
                } else {
                    // Reader layers carry the adapter-bound source
                    // compress_kv; the bind (extract_kv_cache) has not run
                    // during the DummyRun sizing pass, so gate the reader
                    // compress presence check on !IsDummyRuntime. The
                    // state-empty and ratio==0 checks are phase-invariant.
                    if (!isEmpty(state)) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 state must be empty on non-kv-source layer "
                            "(state is compressor-write-only)");
                    }
                    if (ratio > 0) {
                        if (!rt.IsDummyRuntime()) {
                            if (isEmpty(compressKv)) {
                                throw std::runtime_error(
                                    std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                    ": CXA V4.1 compress_kv must be non-empty on ratio>0 "
                                    "non-kv-source reader at forward (adapter must bind "
                                    "source long_kv_cache)");
                            }
                            if (compressKv.shape.size() != 4 || compressKv.shape[1] == 0 ||
                                compressKv.shape[2] != 1 || compressKv.shape[3] != _c.headDim) {
                                throw std::runtime_error(
                                    std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                    ": CXA V4.1 reader compress kv shape not match [block_num, "
                                    "storage_block_size(per-ratio), 1, head_dim]");
                            }
                        }
                    } else if (!isEmpty(compressKv)) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA V4.1 compress_kv must be empty on ratio==0 layer");
                    }
                }

                XTensor &swaKv = kvCache[i][4];
                if (isEmpty(swaKv)) {
                    throw std::runtime_error(std::string(__FILE__) + ":" +
                                             std::to_string(__LINE__) +
                                             ": CXA swa kv cache must be non-empty");
                }
                checkShape(swaKv, _c.blockSizes[CXA_SWA_KV], 1, _c.headDim, "swa kv cache");
            }
            if (hasC8) {
                // LI-C8 still needs at least one index source layer to host the
                // int8+scale plane; ratio==4 is no longer the trigger.
                bool anyC8IndexSource = false;
                for (uint32_t i = 0; i < _c.nLayers; ++i) {
                    bool c8Layer = !_c.indexC8Mask.empty() && _c.indexC8Mask[i];
                    if (c8Layer && LayerHasIndexer(i)) {
                        anyC8IndexSource = true;
                        break;
                    }
                }
                if (!anyC8IndexSource) {
                    throw std::runtime_error(std::string(__FILE__) + ":" +
                                             std::to_string(__LINE__) +
                                             ": CXA V4.1 LI-C8 requires an is_index_source layer");
                }
            }
        } else {
            // V4: validate one representative layer (ratio-driven, unchanged).
            uint32_t checkLayer = _c.nLayers <= 2 ? 0 : 2;
            uint32_t ratio = _c.compressRatios[checkLayer];
            bool hasIndexer = (ratio == 4);
            bool hasCompress = (ratio != 0);
            uint32_t coff = 1 + (hasIndexer ? 1 : 0);  // overlap == (ratio == 4)
            bool c8CheckLayer = !_c.indexC8Mask.empty() && _c.indexC8Mask[checkLayer];
            if (hasC8 && !hasIndexer) {
                throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                         ": CXA LI-C8 requires a compress_ratio==4 check layer");
            }

            XTensor &indexerState = kvCache[checkLayer][0];
            XTensor &indexerK = kvCache[checkLayer][1];
            if (hasIndexer) {
                if (isEmpty(indexerState) || isEmpty(indexerK)) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": CXA indexer cache must be non-empty on ratio==4 layer");
                }
                checkShape(indexerState, _c.blockSizes[CXA_INDEXER_STATE], 1,
                           2 * coff * _c.indexHeadDim, "indexer state cache");
                checkShape(indexerK, _c.blockSizes[CXA_INDEXER_K], 1, _c.indexHeadDim,
                           "indexer k cache");
                if (c8CheckLayer) {
                    // int8 k + fp16 scale packed into one page (block-strided,
                    // stride[0] >= blockSize*dim).
                    const XTensor &indexerKScale = kvCache[checkLayer][CXA_INDEXER_K_SCALE];
                    if (indexerK.dtype != INT8 || indexerKScale.dtype != FP16 ||
                        indexerKScale.shape !=
                            std::vector<size_t>{indexerK.shape[0], indexerK.shape[1], 1, 1}) {
                        throw std::runtime_error(
                            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            ": CXA LI-C8 requires an int8 indexer k cache and a paired fp16 "
                            "scale cache [block_num, block_size, 1, 1]");
                    }
                } else if (indexerK.dtype != BF16) {
                    throw std::runtime_error(std::string(__FILE__) + ":" +
                                             std::to_string(__LINE__) +
                                             ": CXA non-C8 indexer k cache must be bf16");
                }
            } else {
                if (!isEmpty(indexerState) || !isEmpty(indexerK)) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": CXA indexer cache must be empty on non-ratio==4 layer");
                }
            }

            XTensor &compressKv = kvCache[checkLayer][2];
            XTensor &state = kvCache[checkLayer][3];
            if (hasCompress) {
                if (isEmpty(compressKv) || isEmpty(state)) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": CXA compress cache must be non-empty on ratio!=0 layer");
                }
                checkShape(compressKv, _c.blockSizes[CXA_COMPRESS_KV], 1, _c.headDim,
                           "compress kv cache");
                // State block_size is per-ratio (host-paged), not pinned to
                // _c.blockSizes[CXA_STATE] — validate other dims + non-zero only;
                // the forward reads the actual size from shape[1].
                if (state.shape.size() != 4 || state.shape[1] == 0 || state.shape[2] != 1 ||
                    state.shape[3] != 2 * coff * _c.headDim) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": CXA state cache shape not match [block_num, block_size(per-ratio), 1, "
                        "2*coff*head_dim]");
                }
            } else {
                if (!isEmpty(compressKv) || !isEmpty(state)) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": CXA compress cache must be empty on ratio==0 layer");
                }
            }

            XTensor &swaKv = kvCache[checkLayer][4];
            if (isEmpty(swaKv)) {
                throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                         ": CXA swa kv cache must be non-empty");
            }
            checkShape(swaKv, _c.blockSizes[CXA_SWA_KV], 1, _c.headDim, "swa kv cache");
        }
    }
}

size_t XModel::DummyRun()
{
    XDummyRuntime rt(0, 0, _rankId, _c.defTpSize, _c.defDpSize, _c.moeTPSize, _c.moeEpSize);
    rt.InitDummyRuntime(1ull << 40);
    const bool hasSfaC8 = !_c.sfaC8Mask.empty() &&
                          std::any_of(_c.sfaC8Mask.begin(), _c.sfaC8Mask.begin() + _c.nLayers,
                                      [](bool v) { return v; });

    _c.maxBatchedTokens = ROUND_UP(_c.maxBatchedTokens, _c.defTpSize);

    // Non-null sentinel rows so the engram block executes and its pool
    // tensors get measured. External memory, never pool-allocated (would
    // inflate maxUsedSize) and never dereferenced by dummy ops.
    // Shape[0] = maxBatchedTokens (prefill ceiling); mask stays empty.
    if (!_c.engramLayerIds.empty() && !engramWkv.empty()) {
        rt._engramRowsVec.assign(_c.engramLayerIds.size(), XTensor());
        for (size_t e = 0; e < _c.engramLayerIds.size() && e < engramWkv.size(); ++e) {
            if (engramWkv[e].ptr != nullptr && !engramWkv[e].shape.empty()) {
                // Public Init(shape, dtype, ptr) leaves .type = XTENSOR_STATIC
                // (external/non-pool), so TensorInPool reports false here.
                rt._engramRowsVec[e].Init({_c.maxBatchedTokens, engramWkv[e].shape[0]},
                                          engramWkv[e].dtype, reinterpret_cast<void *>(0x1));
            }
        }
    }

    auto buildKvCache = [&](uint32_t maxNumBlocks) {
        std::vector<std::vector<XTensor>> kvCache(_c.nLayers);
        for (uint32_t i = 0; i < _c.nLayers; i++) {
            uint32_t expectedKvHeads =
                std::max(_c.nKvHeads / _c.defTpSize, static_cast<uint32_t>(1));
            if (IsHybridGdn(_c.attnType)) {
                if (_layerTypes[i] == XMODEL_LAYER_ATTN_FULL) {
                    XTensor kCache(
                        {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.headDim},
                        embed.dtype, nullptr);
                    XTensor vCache(
                        {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.headDim},
                        embed.dtype, nullptr);
                    kvCache[i] = {kCache, vCache};
                } else {
                    uint32_t nLocalKHeads = _c.linearNumKHeads / _c.defTpSize;
                    uint32_t nLocalVHeads = _c.linearNumVHeads / _c.defTpSize;
                    uint32_t convDim = nLocalKHeads * _c.linearKeyHeadDim * 2 +
                                       nLocalVHeads * _c.linearValueHeadDim;
                    XTensor convState({_c.maxBatch + 1, _c.linearConvKernelDim - 1, convDim},
                                      embed.dtype, nullptr);
                    XTensor ssmState(
                        {_c.maxBatch + 1, nLocalVHeads, _c.linearValueHeadDim, _c.linearKeyHeadDim},
                        embed.dtype, nullptr);
                    kvCache[i] = {convState, ssmState};
                }
            } else if (_c.attnType == XMODEL_ATTN_HYBRID_KDA) {
                if (_layerTypes[i] == XMODEL_LAYER_ATTN_LINEAR) {
                    // Native mamba pool (glm5next/kda.py): conv [S, K-1, 3*localProj] merged
                    // q|k|v pages, ssm [S, H, headDim, headDim] v-first.
                    uint32_t nLocalHeads = _c.linearNumKHeads / _c.defTpSize;
                    uint32_t headDim = _c.linearKeyHeadDim;
                    uint32_t convDim = 3 * nLocalHeads * headDim;
                    XTensor convPool({_c.maxBatch + 1, _c.linearConvKernelDim - 1, convDim},
                                     embed.dtype, nullptr);
                    XTensor ssmPool({_c.maxBatch + 1, nLocalHeads, headDim, headDim}, embed.dtype,
                                    nullptr);
                    kvCache[i] = {convPool, ssmPool};
                } else {
                    // Sparse MLA + kpool indexer: [kCache, peCache, indexKCache, tailCache].
                    XTensor kCache({_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads,
                                    _c.kvLoraRank},
                                   embed.dtype, nullptr);
                    XTensor peCache({_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads,
                                     _c.ropeHeadDim},
                                    embed.dtype, nullptr);
                    uint32_t indexBlockSize =
                        _c.blockSizes.size() > 1 ? _c.blockSizes[1] : _c.blockSizes[0];
                    uint32_t poolBlocks =
                        DIV_ROUND_UP(DIV_ROUND_UP(_c.maxSeqLen, _c.indexKpool), indexBlockSize);
                    XTensor indexKCache(
                        {_c.maxBatch * poolBlocks, indexBlockSize, 1, _c.indexHeadDim}, embed.dtype,
                        nullptr);
                    kvCache[i] = {kCache, peCache, indexKCache};
                    if (_c.indexKpoolCompress && _c.indexKpool > 1) {
                        // Tail ring: one block per request, ring capacity = indexKpool
                        // (get_kpool_tail_ring_capacity with no speculative lookahead).
                        kvCache[i].emplace_back(
                            std::vector<size_t>{_c.maxBatch, _c.indexKpool, 2 * _c.indexHeadDim},
                            FP32, nullptr);
                    }
                }
            } else if (_c.attnType == XMODEL_ATTN_MHA) {
                XTensor kCache(
                    {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.headDim},
                    embed.dtype, nullptr);
                XTensor vCache(
                    {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.headDim},
                    embed.dtype, nullptr);
                kvCache[i] = {kCache, vCache};
            } else if (_c.attnType == XMODEL_ATTN_MLA) {
                XTensor kCache(
                    {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.kvLoraRank},
                    embed.dtype, nullptr);
                XTensor vCache(
                    {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.ropeHeadDim},
                    embed.dtype, nullptr);
                kvCache[i] = {kCache, vCache};
            } else if (_c.attnType == XMODEL_ATTN_DSA) {
                const bool sfaC8 = !_c.sfaC8Mask.empty() && _c.sfaC8Mask[i];
                XTensor kCache(
                    {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.kvLoraRank},
                    sfaC8 ? INT8 : embed.dtype, nullptr);
                XTensor vCache(
                    {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], expectedKvHeads, _c.ropeHeadDim},
                    embed.dtype, nullptr);
                XTensor indexKCache(
                    {_c.maxBatch * maxNumBlocks, _c.blockSizes[0], 1, _c.indexHeadDim},
                    !_c.indexC8Mask.empty() && _c.indexC8Mask[i] ? INT8 : embed.dtype, nullptr);
                kvCache[i] = {kCache, vCache, indexKCache};
                if (!_c.indexC8Mask.empty() && _c.indexC8Mask[i]) {
                    kvCache[i].emplace_back(  // Cache for scale
                        std::vector<size_t>{_c.maxBatch * maxNumBlocks, _c.blockSizes[0], 1, 1},
                        FP16, nullptr);
                }
                if (sfaC8) {
                    kvCache[i].resize(4);  // Keep the LI scale slot at index 3.
                    kvCache[i].emplace_back(
                        std::vector<size_t>{_c.maxBatch * maxNumBlocks, _c.blockSizes[0], 1,
                                            _c.kvLoraRank / 128},
                        FP32, nullptr);
                }
            } else if (_c.attnType == XMODEL_ATTN_CXA) {
                uint32_t ratio = _c.compressRatios.empty() ? 0 : _c.compressRatios[i];
                bool hasIndexer = LayerHasIndexer(i);
                bool hasCompress = LayerHasCompress(i);
                uint32_t coff = LayerCoff(i);
                // The pools below size the compressed plane as maxSeqLen / ratio;
                // indexer/compress layers always carry a non-zero ratio by model
                // construction -- guard so a role/ratio config mismatch fails loudly.
                if ((hasIndexer || hasCompress) && ratio == 0) {
                    throw std::runtime_error(std::string(__func__) + ": layer " +
                                             std::to_string(i) +
                                             " owns an indexer/compress pool but ratio is 0");
                }
                uint32_t swaBlocks =
                    _c.maxBatch * DIV_ROUND_UP(_c.maxSeqLen, _c.blockSizes[CXA_SWA_KV]);
                uint32_t compKvBlocks =
                    hasCompress ? _c.maxBatch * DIV_ROUND_UP(_c.maxSeqLen,
                                                             ratio * _c.blockSizes[CXA_COMPRESS_KV])
                                : 0;
                uint32_t idxKvBlocks =
                    hasIndexer ? _c.maxBatch * DIV_ROUND_UP(_c.maxSeqLen,
                                                            ratio * _c.blockSizes[CXA_INDEXER_K])
                               : 0;
                uint32_t compStateBlocks =
                    hasCompress ? _c.maxBatch * DIV_ROUND_UP(_c.maxSeqLen, _c.blockSizes[CXA_STATE])
                                : 0;
                uint32_t idxStateBlocks =
                    hasIndexer
                        ? _c.maxBatch * DIV_ROUND_UP(_c.maxSeqLen, _c.blockSizes[CXA_INDEXER_STATE])
                        : 0;

                auto emptyTensor = [&]() -> XTensor { return XTensor({0}, embed.dtype, nullptr); };

                // LI-C8 layers carry a 6th fp16 scale slot; dummy tuples must
                // match registration (5 vs 6) or the pool-size walk below
                // indexes a missing slot.
                bool c8Layer = !_c.indexC8Mask.empty() && _c.indexC8Mask[i];
                // V4.1 has no dedicated idxComp compressor, so indexer_state is
                // always an empty placeholder; V4 allocates it on ratio==4 layers.
                bool hasIndexerState = hasIndexer && !IsV41();
                XTensor indexerState =
                    hasIndexerState ? XTensor({idxStateBlocks, _c.blockSizes[CXA_INDEXER_STATE], 1,
                                               2 * coff * _c.indexHeadDim},
                                              embed.dtype, nullptr)
                                    : emptyTensor();
                XTensor indexerK =
                    hasIndexer
                        ? XTensor({idxKvBlocks, _c.blockSizes[CXA_INDEXER_K], 1, _c.indexHeadDim},
                                  c8Layer ? INT8 : embed.dtype, nullptr)
                        : emptyTensor();
                XTensor compressKv =
                    hasCompress
                        ? XTensor({compKvBlocks, _c.blockSizes[CXA_COMPRESS_KV], 1, _c.headDim},
                                  embed.dtype, nullptr)
                        : emptyTensor();
                // V4.1 ratio-1 kv source (bypass) writes no state; ratio-2 source
                // carries the 32-row ring. V4 carries state on every ratio!=0 layer.
                bool hasState = hasCompress && (!IsV41() || ratio == 2);
                XTensor state = hasState ? XTensor({compStateBlocks, _c.blockSizes[CXA_STATE], 1,
                                                    2 * coff * _c.headDim},
                                                   embed.dtype, nullptr)
                                         : emptyTensor();
                XTensor swaKv({swaBlocks, _c.blockSizes[CXA_SWA_KV], 1, _c.headDim}, embed.dtype,
                              nullptr);
                kvCache[i] = {indexerState, indexerK, compressKv, state, swaKv};
                if (c8Layer) {
                    kvCache[i].emplace_back(  // Cache for scale
                        std::vector<size_t>{idxKvBlocks, _c.blockSizes[CXA_INDEXER_K], 1, 1}, FP16,
                        nullptr);
                }
            }
        }
        return kvCache;
    };

    // v2 attnMeta for DummyRun: device tensors only need shape to pass CheckAttnMetaV2
    // (dummy runtime never dereferences their nullptr payloads). Family slots: one main-KV
    // block table + single slot mapping, plus a mamba state-index table for hybrid models.
    // Query lens fill the token budget as the scheduler would: queryLen per seq with a
    // clamped tail; zero-length seqs are dropped, so the batch may shrink.
    auto buildV2AttnMeta = [&](uint32_t batchSize, uint32_t queryLen, uint32_t cachedLen,
                               uint64_t tokenBudget = 0, uint32_t minFirstQueryLen = 0) {
        tokenBudget = tokenBudget == 0 ? _c.maxBatchedTokens : tokenBudget;
        XModelAttnMeta attnMeta;
        attnMeta.version = 2;
        attnMeta.attnType = _c.attnType;
        uint64_t batchedTokens = 0;
        uint32_t totalLens = queryLen + cachedLen;
        for (uint32_t i = 0; i < batchSize; i++) {
            uint32_t len = 0;
            if (batchedTokens < tokenBudget) {
                uint64_t requested = queryLen;
                if (minFirstQueryLen != 0) {
                    requested = DIV_ROUND_UP(tokenBudget - batchedTokens, batchSize - i);
                    if (i == 0) {
                        requested = std::max<uint64_t>(requested, minFirstQueryLen);
                    }
                }
                len = static_cast<uint32_t>(std::min(requested, tokenBudget - batchedTokens));
            }
            if (len == 0) {
                break;
            }
            attnMeta.lensCpu.push_back(len);
            uint32_t history = cachedLen;
            if (minFirstQueryLen != 0) {
                history = totalLens > len ? totalLens - len : 0;
            }
            attnMeta.cachedLensCpu.push_back(history);
            batchedTokens += len;
        }
        uint32_t batch = static_cast<uint32_t>(attnMeta.lensCpu.size());
        attnMeta.lens.Init({batch}, INT32, nullptr);
        attnMeta.cachedLens.Init({batch}, INT32, nullptr);
        attnMeta.queryStartLoc.Init({batch + 1}, INT32, nullptr);
        attnMeta.position.Init({batchedTokens}, INT64, nullptr);
        for (uint32_t bs : _c.blockSizes) {
            uint32_t maxNumBlocks = DIV_ROUND_UP(totalLens, bs);
            attnMeta.blockTables.emplace_back(std::vector<size_t>{batch, maxNumBlocks}, INT32,
                                              nullptr);
        }
        if (IsHybridAttn(_c.attnType) && attnMeta.blockTables.size() < 2) {
            attnMeta.blockTables.emplace_back(std::vector<size_t>{batch, 1}, INT32, nullptr);
        }
        // slotMapping: one per blockSizes entry (per-cache) for non-hybrid; hybrid
        // carries one main-KV table (family slots live in blockTables[1..]).
        const size_t nSlotMappings = IsHybridAttn(_c.attnType) ? 1 : _c.blockSizes.size();
        for (size_t s = 0; s < nSlotMappings; s++) {
            attnMeta.slotMapping.emplace_back(std::vector<size_t>{batchedTokens}, INT32, nullptr);
        }
        // CXA DummyRun (shapes only): override Indexer-K — the generic loop
        // sizes it per-token, but it's a per-block cache. Size it at the
        // first indexer layer's ratio so pool sizing matches real forward
        // (V4: the ratio==4 layer; V4.1: the first is_index_source layer).
        if (_c.attnType == XMODEL_ATTN_CXA) {
            uint32_t indexerRatio = 0;
            if (IsV41()) {
                for (uint32_t i = 0; i < _c.nLayers; ++i) {
                    if (LayerHasIndexer(i)) {
                        indexerRatio = _c.compressRatios.empty() ? 0 : _c.compressRatios[i];
                        break;
                    }
                }
            } else {
                auto it = std::find(_c.compressRatios.begin(), _c.compressRatios.end(), 4u);
                if (it != _c.compressRatios.end()) {
                    indexerRatio = 4;
                }
            }
            if (indexerRatio > 0) {
                const uint32_t compBs = _c.blockSizes[CXA_COMPRESS_KV];
                uint32_t rowsPerReq = _c.maxSeqLen / indexerRatio;
                uint32_t compBlocksPerReq = DIV_ROUND_UP(rowsPerReq, compBs);
                uint32_t nBlocksPerReq =
                    ((cachedLen + queryLen) / indexerRatio) - (cachedLen / indexerRatio);
                size_t nBlocks = static_cast<size_t>(batchSize) * nBlocksPerReq;
                attnMeta.slotMapping[CXA_INDEXER_K].Init(std::vector<size_t>{nBlocks}, INT32,
                                                         nullptr);
                attnMeta.blockTables[CXA_INDEXER_K].Init(
                    std::vector<size_t>{batchSize, compBlocksPerReq}, INT32, nullptr);
            }
        }
        return attnMeta;
    };
    uint32_t spanMax =
        static_cast<uint32_t>(DIV_ROUND_UP(_c.maxSeqLen, _c.blockSizes[0]) * _c.blockSizes[0]);

    // Prefill pool sizing: the scheduler packs up to maxBatch concurrent
    // requests into one forward until MNT is filled, so the pool peak
    // depends on both patterns: (1) one MNT-sized single-seq prompt and
    // (2) maxBatch concurrent short prompts (ceil(MNT/maxBatch) each,
    // per-seq tensors coexisting). Measure both and take the max.
    auto runPrefillAs = [&](uint32_t batchSize, uint32_t queryLen,
                            uint32_t minFirstQueryLen = 0) -> size_t {
        uint32_t cachedLen = _c.maxSeqLen > queryLen ? _c.maxSeqLen - queryLen : 0;
        auto attnMeta = buildV2AttnMeta(batchSize, queryLen, cachedLen, 0, minFirstQueryLen);
        uint32_t batchedTokens = static_cast<uint32_t>(attnMeta.position.shape[0]);
        // kvCache is sized off blockSizes[0] (matches _attnBlockTables[0].shape[1]).
        uint32_t maxNumBlocks = DIV_ROUND_UP(queryLen + cachedLen, _c.blockSizes[0]);
        auto kvCache = buildKvCache(maxNumBlocks);
        std::vector<XTensor> deepstackInputEmbeds(_c.deepstackNumLevel);
        for (uint32_t i = 0; i < _c.deepstackNumLevel; i++) {
            XTensor deepstackEmbed({batchedTokens, _c.hiddenSize}, embed.dtype, nullptr);
            deepstackInputEmbeds[i] = deepstackEmbed;
        }
        XTensor freqsCis({batchedTokens, _c.ropeHeadDim}, embed.dtype, nullptr);
        std::vector<XTensor> freqsCisVec = {freqsCis};
        XTensor input({batchedTokens}, INT32, nullptr);
        XTensor output({batchedTokens, _c.hiddenSize}, embed.dtype, nullptr);
        XTensor logits({_c.defTpSize, _c.maxBatch, _c.vocabSize / _c.defTpSize}, embed.dtype,
                       nullptr);
        rt.PrepareAttn(attnMeta, _c.maxBatchedTokens, _c.maxBatch, _c.maxSeqLen, _c.nHeads,
                       _c.nKvHeads, _c.blockSizes, _c.hiddenSize, _c.nRoutedExperts, _c.defDpSize,
                       static_cast<int>(embed.dtype),
                       (_c.nDenseLayers < _c.nLayers)
                           ? static_cast<int>(moeGate[_c.nDenseLayers].dtype)
                           : static_cast<int>(embed.dtype),
                       _c.indexTopK, _layerTypes, _c.compressRatios, _c.indexKpool,
                       _c.indexKpoolCompress, _c.candidateTopkBlocks);
        Forward(rt, input, attnMeta, kvCache, deepstackInputEmbeds, freqsCisVec, output);
        XTensor indices;
        indices.Init({batchSize}, INT32, nullptr);
        ForwardGetLogits(rt, output, indices, logits);
        return rt.maxUsedSize();
    };

    auto runPrefill = [&]() -> size_t {
        size_t single = runPrefillAs(1u, _c.maxBatchedTokens);
        // Probe SP and the largest sub-threshold fallback pool profile.
        if (_c.hcMult > 0 && _c.defTpSize > 1 && rt.mhcCommOptimizeLen > 1 &&
            rt.mhcCommOptimizeLen - 1 < _c.maxBatchedTokens) {
            single = std::max(single, runPrefillAs(1u, rt.mhcCommOptimizeLen - 1));
        }
        // Multi-seq concurrent prefill: maxBatch seqs each sized to their equal
        // share of MNT (buildV2AttnMeta clamps the tail so the total stays <= MNT).
        // Guard maxBatch==0 (e.g. decode-only configs) and queryLen==0 (MNT<maxBatch).
        if (_c.maxBatch > 0 && _c.maxBatchedTokens > 0) {
            uint32_t qPerSeq = DIV_ROUND_UP(_c.maxBatchedTokens, _c.maxBatch);
            if (qPerSeq > 0) {
                size_t multi = runPrefillAs(static_cast<uint32_t>(_c.maxBatch), qPerSeq);
                return std::max(single, multi);
            }
        }
        return single;
    };

    auto runDecodeAs = [&](uint32_t batchSize, uint32_t queryLen,
                           uint64_t tokenBudget = 0) -> size_t {
        uint32_t cachedLen =
            _c.maxSeqLen > queryLen ? static_cast<uint32_t>(_c.maxSeqLen - queryLen) : 0;
        auto attnMeta = buildV2AttnMeta(batchSize, queryLen, cachedLen, tokenBudget);
        uint32_t batchedTokens = static_cast<uint32_t>(attnMeta.position.shape[0]);
        uint32_t batch = static_cast<uint32_t>(attnMeta.lens.shape[0]);
        // kvCache is sized off blockSizes[0] (matches _attnBlockTables[0].shape[1]).
        uint32_t maxNumBlocks = DIV_ROUND_UP(queryLen + cachedLen, _c.blockSizes[0]);
        auto kvCache = buildKvCache(maxNumBlocks);
        std::vector<XTensor> deepstackInputEmbeds(_c.deepstackNumLevel);
        for (uint32_t i = 0; i < _c.deepstackNumLevel; i++) {
            XTensor deepstackEmbed({batchedTokens, _c.hiddenSize}, embed.dtype, nullptr);
            deepstackInputEmbeds[i] = deepstackEmbed;
        }
        XTensor freqsCis({batchedTokens, _c.ropeHeadDim}, embed.dtype, nullptr);
        std::vector<XTensor> freqsCisVec = {freqsCis};
        XTensor input({batchedTokens}, INT32, nullptr);
        XTensor output({batchedTokens, _c.hiddenSize}, embed.dtype, nullptr);
        XTensor logits({_c.defTpSize, _c.maxBatch, _c.vocabSize / _c.defTpSize}, embed.dtype,
                       nullptr);
        rt.PrepareAttn(attnMeta, _c.maxBatchedTokens, _c.maxBatch, _c.maxSeqLen, _c.nHeads,
                       _c.nKvHeads, _c.blockSizes, _c.hiddenSize, _c.nRoutedExperts, _c.defDpSize,
                       static_cast<int>(embed.dtype),
                       (_c.nDenseLayers < _c.nLayers)
                           ? static_cast<int>(moeGate[_c.nDenseLayers].dtype)
                           : static_cast<int>(embed.dtype),
                       _c.indexTopK, _layerTypes, _c.compressRatios, _c.indexKpool,
                       _c.indexKpoolCompress, _c.candidateTopkBlocks);
        Forward(rt, input, attnMeta, kvCache, deepstackInputEmbeds, freqsCisVec, output);
        XTensor indices;
        indices.Init({batch}, INT32, nullptr);
        ForwardGetLogits(rt, output, indices, logits);
        return rt.maxUsedSize();
    };

    auto runDecode = [&]() -> size_t {
        if (_c.maxBatch == 0) {
            return 0;
        }
        // Unset (-1): budget-derived worst case, kept inside the dense-path query gate.
        uint32_t queryLen = 1u;
        if (_c.numSpecTokens >= 0) {
            queryLen = static_cast<uint32_t>(_c.numSpecTokens) + 1;
        } else if (_c.maxBatchedTokens >= _c.maxBatch) {
            queryLen = static_cast<uint32_t>(std::min<uint64_t>(XLITE_SMALL_PREFILL_THRESHOLD,
                                                                _c.maxBatchedTokens / _c.maxBatch));
        }
        return runDecodeAs(static_cast<uint32_t>(_c.maxBatch), queryLen);
    };

    auto runDecodeDense = [&]() -> size_t {
        if (_c.maxBatch == 0 || _c.attnType != XMODEL_ATTN_DSA) {
            return 0;
        }
        if (!_c.enableDsaCp && !hasSfaC8 && _c.numSpecTokens >= XLITE_SMALL_PREFILL_THRESHOLD) {
            return 0;
        }
        bool hasFullIndexer =
            _c.indexFullMask.empty() ||
            std::any_of(_c.indexFullMask.begin(), _c.indexFullMask.end(), [](bool v) { return v; });
        if (!hasFullIndexer || spanMax <= _c.indexTopK || spanMax <= XLITE_MLA_DENSE_THRESHOLD) {
            return 0;
        }
        uint32_t batch0 = static_cast<uint32_t>(
            std::min<uint64_t>(_c.maxBatch, DIV_ROUND_UP(spanMax, XLITE_MLA_DENSE_THRESHOLD) - 1));
        if (_c.enableDsaCp || hasSfaC8) {
            // Probe each dense query width at its largest eligible TP batch.
            // MTP may exceed the small-batch threshold; other queries may not.
            size_t size = 0;
            if (spanMax > rt._tileSizeOfCachedKV) {
                batch0 = static_cast<uint32_t>(_c.maxBatch);
            }
            const uint32_t verifyQueryLen =
                static_cast<uint32_t>(std::max(_c.numSpecTokens, 0)) + 1;
            for (uint32_t queryLen = 1; queryLen <= XLITE_SMALL_PREFILL_THRESHOLD; queryLen++) {
                if (queryLen > _c.maxSeqLen || queryLen > _c.maxBatchedTokens) {
                    break;
                }
                uint64_t tokenBudget = _c.maxBatchedTokens;
                if (_c.enableDsaCp && queryLen > verifyQueryLen) {
                    tokenBudget = std::min<uint64_t>(tokenBudget, XLITE_DSA_CP_TP_TOKEN_THRESHOLD);
                }
                uint32_t batch = std::min<uint64_t>(batch0, DIV_ROUND_UP(tokenBudget, queryLen));
                if (batch > 0) {
                    size = std::max(size, runDecodeAs(batch, queryLen, tokenBudget));
                }
            }
            return size;
        }
        uint32_t queryLen = _c.numSpecTokens >= 0
                                ? static_cast<uint32_t>(_c.numSpecTokens) + 1
                                : static_cast<uint32_t>(std::max<uint64_t>(
                                      std::min<uint64_t>(XLITE_SMALL_PREFILL_THRESHOLD,
                                                         _c.maxBatchedTokens / batch0),
                                      1));
        return runDecodeAs(batch0, queryLen);
    };

    size_t maxSize = std::max<size_t>({runPrefill(), runDecode(), runDecodeDense()});
    if (hasSfaC8 && _c.maxBatch > 0) {
        if (_c.numSpecTokens > 0 ||
            (_c.numSpecTokens < 0 && _c.maxBatchedTokens / _c.maxBatch > 1)) {
            maxSize = std::max(maxSize, runDecodeAs(static_cast<uint32_t>(_c.maxBatch), 1));
        }
        if (_c.maxBatchedTokens > XLITE_SMALL_PREFILL_THRESHOLD &&
            _c.maxSeqLen > XLITE_SMALL_PREFILL_THRESHOLD) {
            // One long query selects full BF16 expansion for every request in the batch.
            uint32_t batch = static_cast<uint32_t>(
                std::min(_c.maxBatch, _c.maxBatchedTokens - XLITE_SMALL_PREFILL_THRESHOLD));
            uint32_t queryLen = DIV_ROUND_UP(_c.maxBatchedTokens, batch);
            maxSize =
                std::max(maxSize, runPrefillAs(batch, queryLen, XLITE_SMALL_PREFILL_THRESHOLD + 1));
        }
    }
    if (_c.enableDsaCp && _c.maxBatch > 0) {
        // The largest prefill probe may take CP. Also cover head TP at the
        // small-batch boundary, with long history for paged/flash workspaces.
        const uint32_t queryLen =
            std::min<uint64_t>({static_cast<uint64_t>(XLITE_DSA_CP_TP_TOKEN_THRESHOLD),
                                _c.maxBatchedTokens, _c.maxSeqLen});
        if (queryLen > 0) {
            maxSize = std::max(maxSize, runDecodeAs(1, queryLen));
        }
        maxSize = std::max(maxSize, runDecodeAs(static_cast<uint32_t>(_c.maxBatch), 1));
    }
    return maxSize;
}

size_t XModel::GetTensorPoolSize(int dbg)
{
    size_t size = DummyRun();

    if (_rankId == 0 && dbg) {
        XDebugStream s(_rankId, __func__);
        s << "calculated size: " << size << " bytes (" << DIV_ROUND_UP(size, 1ull << MB_BIT)
          << " MB)" << std::endl;
    }
    return DIV_ROUND_UP(size, 1ull << MB_BIT);
}

std::vector<int64_t> ComputeCollectiveMsgBytes(uint64_t tokens, uint64_t hiddenSize,
                                               uint64_t nRoutedExperts, uint64_t nActExperts,
                                               uint64_t moeEpSize, uint64_t defDpSize,
                                               uint64_t elemBytes)
{
    const uint64_t actBytes = tokens * hiddenSize * elemBytes;

    // MoE all-to-all: each token is dispatched to its topK experts.
    const uint64_t epBytes = (nActExperts > 0 && moeEpSize > 1) ? actBytes * nActExperts : 0;
    // DP all-gather packs activations, the per-expert gate weights and the routing mask, then
    // replicates the whole payload once per DP rank. Keep the three terms separate: the mask is
    // BIT1 (one bit per expert), so it must not be sized like an activation element.
    const uint64_t weightsBytes = tokens * nRoutedExperts * elemBytes;
    const uint64_t routingBytes = tokens * nRoutedExperts / 8;  // BIT1: 1 bit per expert
    const uint64_t dpBytes =
        defDpSize > 1 ? (actBytes + weightsBytes + routingBytes) * defDpSize : 0;

    return {static_cast<int64_t>(actBytes), static_cast<int64_t>(dpBytes),
            static_cast<int64_t>(epBytes)};
}

std::vector<int64_t> XModel::GetCollectiveMsgBytes() const
{
    // Hidden states are what travels between ranks, so the element size follows the embedding
    // dtype rather than the (possibly quantised) weight dtype.
    const uint64_t elemBytes = XDtypeBit(embed.dtype) / 8;
    // Mirror DummyRun(): the token budget is rounded up to whole TP ranks, and that rounded
    // value is the widest batch the runtime can ever be handed.
    const uint64_t tokens = ROUND_UP(_c.maxBatchedTokens, _c.defTpSize);
    return ComputeCollectiveMsgBytes(tokens, _c.hiddenSize, _c.nRoutedExperts, _c.nActExperts,
                                     _c.moeEpSize, _c.defDpSize, elemBytes);
}
