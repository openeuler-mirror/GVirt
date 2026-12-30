/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_RUNTIME_H_
#define _XLITE_RUNTIME_H_

#include <cstdint>
#include <atomic>
#include <array>
#include <functional>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "base.h"

#define XLITE_DEFAULT_PORT 10266
#define XLITE_DEFAULT_COMM_OPTIMIZE_LEN 6144
// Default token threshold for the MHC SP loop.
#define XLITE_DEFAULT_MHC_COMM_OPTIMIZE_LEN 512
#define XLITE_ACTIVE_TOKENS_RATIO_PER_EP_THRESHOLD 1024
#define XLITE_FWD_POOL_SIZE 8

// Per-communicator HCCL buffer sizing (MB). Exposed so unit tests can validate the
// sizing policy without initialising a device.
uint32_t XliteHcclBufferMb(uint64_t msgBytes, uint32_t nRanks);

typedef void *aclrtContext;
typedef void *aclrtNotify;
typedef void *aclrtStream;
typedef void *aclrtEvent;
typedef void *aclmdlRI;
typedef void *HcclComm;

// Host-side capacities of the visible device, set once in XRuntime::Init: the C220/2201
// column by default, the widened C310/3510 one for "Ascend950*" SoC names.
struct hwCap {
    uint32_t aicNum;        // AIC block count (aclGetDeviceCapability)
    uint64_t l1Bytes;       // L1 staging budget (512KB both generations)
    uint64_t l0aBytes;      // L0A budget (64KB both)
    uint64_t l0bBytes;      // L0B budget (64KB both)
    uint64_t l0cBytes;      // L0C accumulate budget (2201: 128KB; 3510: 256KB)
    uint64_t biasBufBytes;  // C2 BiasTable window (1KB; 4KB)
    uint64_t deqBufBytes;   // fixpipe FB deqTensor window (2KB; 4KB, A5-measured)
    uint64_t ubSize;  // unified-buffer budget (2201: 192KB; 3510: 248KB) — host UB guards' mirror
                      // of the device UB_SIZE
};

class XTensorPool;
class XcclComm;

enum XModelAttnType {
    XMODEL_ATTN_MHA,
    XMODEL_ATTN_MLA,
    XMODEL_ATTN_DSA,
    XMODEL_ATTN_HYBRID_GDN,  // GDN linear attention + full attention
    XMODEL_ATTN_HYBRID_KDA,  // KDA linear attention + sparse MLA
    XMODEL_ATTN_CXA,
    XMODEL_ATTN_MAX_TYPE,
};

inline bool IsHybridGdn(XModelAttnType type)
{
    return type == XMODEL_ATTN_HYBRID_GDN;
}

inline bool IsHybridKda(XModelAttnType type)
{
    return type == XMODEL_ATTN_HYBRID_KDA;
}

// Family-level predicate: true for every hybrid-attention model. ONLY use for logic
// genuinely shared by all hybrid families (e.g. the blockTables family-slot layout);
// GDN- or KDA-specific logic must use IsHybridGdn/IsHybridKda, else a new hybrid family
// silently falls into the first branch of an if/else-if chain and its branch goes dead.
inline bool IsHybridAttn(XModelAttnType type)
{
    return IsHybridGdn(type) || IsHybridKda(type);
}

enum XModelLayerAttnType {
    XMODEL_LAYER_ATTN_FULL = 0,
    XMODEL_LAYER_ATTN_LINEAR = 1,
};

// CXA 5/6-tuple block-size indices: (indexer_state, indexer_k, compress_kv,
// state, swa_kv, [indexer_k_scale]). 6th slot: LI-C8 layers only (fp16 int8-k scale pool).
enum CxaCacheIndex {
    CXA_INDEXER_STATE = 0,
    CXA_INDEXER_K = 1,
    CXA_COMPRESS_KV = 2,
    CXA_STATE = 3,
    CXA_SWA_KV = 4,
    CXA_INDEXER_K_SCALE = 5,
};

struct XModelAttnMeta {
    int version = 0;
    enum XModelAttnType attnType = XMODEL_ATTN_MHA;

    std::vector<uint32_t> lensCpu;
    std::vector<uint32_t> cachedLensCpu;

    /* for version 0/1 */
    std::vector<std::vector<uint32_t>> blockTablesCpu;

    /* for version 1/2 */
    XTensor position;

    /* only for version 2 */
    std::vector<XTensor>
        blockTables;  // family slots: [0]=main KV, [1]=mamba state descriptors
                      // [batch, C] (hybrid; C==1 legacy or C>=5 MTP, col C-3 = conv page,
                      // see hybrid_mtp_state_contract.md), [2]=tail ring (GLM, hasTailRing)
    std::vector<XTensor> slotMapping;  // single main-KV token slot table
    XTensor queryStartLoc;
    XTensor lens;
    XTensor cachedLens;

    /* CXA per-layer block_tables/slot_mapping (v2): one [5]-plane row per layer */
    std::vector<std::vector<XTensor>> blockTablesPerLayer;
    std::vector<std::vector<XTensor>> slotMappingPerLayer;
};

struct ForwardTask {
    enum Kind : uint8_t {
        FORWARD,
        FORWARD_AND_GET_LOGITS,
        FORWARD_WITH_INPUTS_EMBEDS,
        FORWARD_GET_LOGITS,
    } kind;
    XTensor input;
    XModelAttnMeta attnMeta;
    std::vector<std::vector<XTensor>> kvCache;
    std::vector<XTensor> deepstackInputEmbeds;
    std::vector<XTensor> freqsCis;
    XTensor inputIds;
    XTensor indices;
    XTensor output;
    std::vector<XTensor> auxOutputs;
    // V4.1 engram per-request inputs; legacy entry surface — the live path
    // reads the runtime-side _engramRowsVec/_engramMask.
    XTensor engramRows;
    XTensor engramMask;
    uint64_t seq = 0;
};

class XRuntime;
using ForwardTaskHandler = std::function<void(XRuntime &, ForwardTask &)>;

enum commType {
    TP,
    EP,
    DP,
    MAX_COMM_TYPE,
};

struct IndexerKpoolShardPlan {
    bool shardQueries = false;
    uint32_t rank = 0;
    uint32_t queryBegin = 0;
    uint32_t queryEnd = 0;
    uint32_t queryRows = 0;
    uint32_t capacity = 0;
};

class XRuntime
{
public:
    XRuntime(uint32_t devid, size_t sizeMB = 0, uint32_t rankId = 0, uint32_t tpSize = 1,
             uint32_t dpSize = 1, uint32_t moeTpSize = 1, uint32_t moeEpSize = 1);
    virtual ~XRuntime(void);
    // Process-level opt-in switches captured by XRuntime construction. Model
    // binding consumes the QB snapshot because it can run before pool init.
    static bool IndexerTpShardEnabled(void);
    static bool IndexerQbBf16Enabled(void);
    void Init(size_t sizeMB);
    void InitAttn(XModelAttnMeta &attnMeta, uint64_t maxBatchedTokens, uint64_t maxBatch,
                  uint64_t maxSeqLen, const std::vector<uint32_t> &blockSizes, uint32_t indexTopK,
                  const std::vector<uint32_t> &compressRatios = {}, uint32_t indexKpool = 1,
                  bool indexKpoolCompress = false, uint32_t candidateTopkBlocks = 0);
    void PrepareAttn(XModelAttnMeta &attnMeta, uint64_t maxBatchedTokens, uint64_t maxBatch,
                     uint64_t maxSeqLen, uint32_t nHeads, uint32_t nKVheads,
                     std::vector<uint32_t> blockSizes, uint32_t hiddenSize, uint32_t nRoutedExperts,
                     uint32_t defDpSize, int inputDtype, int weightsDtype, uint32_t indexTopK,
                     const std::vector<uint32_t> &layerTypes,
                     const std::vector<uint32_t> &compressRatios = {}, uint32_t indexKpool = 1,
                     bool indexKpoolCompress = false, uint32_t candidateTopkBlocks = 0,
                     bool enableDsaCp = false);
    void Synchronize(void);
    void EventWaitCurrStream(aclrtStream currStream);
    void EventRecordCurrStream(aclrtStream currStream);

    // Async forward contract: one caller thread per Runtime, same caller stream,
    // sequential submit (AcquireFwdSlot -> SubmitForward).
    uint64_t AllocFwdSeq();
    void ReleaseFwdSlot(uint64_t seq);
    void AcquireFwdSlot(aclrtStream currStream, uint64_t &seq);
    void RecordInputEvent(aclrtStream currStream, uint64_t seq);
    void WaitInputEvent(uint64_t seq);
    void RecordOutputEvent(uint64_t seq);
    void WaitOutputEvent(aclrtStream currStream, uint64_t seq);
    void MemcpyH2D(void *dst, void *src, size_t size);
    void MemcpyD2H(void *dst, void *src, size_t size);
    void MemcpyD2HAsync(void *dst, void *src, size_t size);
    void UpdateCoreNum(float blockDimUtilization);
#ifdef XLITE_DEBUG_ON
    void VerifyAttnMetaV2(const XModelAttnMeta &attnMeta, std::vector<uint32_t> blockSizes);
#endif

    void SetCurrentContext();
    void NotifyWaitPeerStream();
    void NotifyRecordPeerStream();

    void StartForwardThread();
    void StopForwardThread();
    [[nodiscard]] bool ForwardThreadEnabled() const
    {
        return _fwdThread.joinable();
    }
    void SubmitForward(ForwardTask &&task);

    void RegisterForwardTaskHandler(ForwardTask::Kind kind, ForwardTaskHandler handler);
    [[nodiscard]] bool ForwardTaskHandlersReady() const;

    void PrepareCommBuffers(uint64_t maxBatch, uint32_t hiddenSize, uint32_t nRoutedExperts,
                            uint32_t defDpSize, int inputDtype, int weightsDtype);
    void CaptureHcclAllGather(void *send, void *recv, uint32_t m, int hcclDtype,
                              enum commType type);
    void RunHcclAllGatherInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                 enum commType type);
    void AllGatherInGraph(void *send, void *recv, uint32_t m, int hcclDtype, enum commType type);
    [[nodiscard]] bool AllGatherInGraphActive(enum commType type) const;

    void CaptureHcclAllReduce(void *send, void *recv, uint32_t m, int hcclDtype,
                              enum commType type);
    void RunHcclAllReduceInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                 enum commType type);
    void AllReduceSumInGraph(void *in, void *out, uint32_t m, int hcclDtype, enum commType type);
    [[nodiscard]] bool AllReduceSumInGraphActive(enum commType type) const;
    [[nodiscard]] bool AllReduceSumInGraphMatch(enum commType type, enum XDtype dtype,
                                                uint64_t numel, uint32_t *mOut) const;

    void CaptureHcclReduceScatter(void *send, void *recv, uint32_t m, int hcclDtype,
                                  enum commType type);
    void RunHcclReduceScatterInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                     enum commType type);
    void ReduceScatterInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                              enum commType type);
    [[nodiscard]] bool ReduceScatterInGraphActive(enum commType type) const;

    // Largest payload (bytes) each collective kind will ever issue, used to size the
    // per-communicator HCCL buffers. A zero field falls back to `tp`.
    struct CommMsgBytes {
        uint64_t tp = 0;
        uint64_t dp = 0;
        uint64_t ep = 0;
    };
    int InitTensorPool(size_t sizeMB);  // legacy: fixed default buffer size
    int InitTensorPool(size_t sizeMB, const CommMsgBytes &msgBytes);
    XTensor &GetTensor(std::vector<size_t> shape, enum XDtype dtype, DebugSrcLoc loc);
    // Standalone indexer binding cache; model forwards already own their identity table.
    XTensor &GetIndexerSeqPositions(size_t minEntries);
    void InitIndexerHadamard();
    void PutTensor(XTensor &t);
    bool TensorInPool(XTensor &t);
    int64_t GetTensorOffset(XTensor &t);

    void ConfigureSwizzle(uint32_t swizzle, bool useSwizzleTable);

    [[nodiscard]] virtual bool IsDummyRuntime() const
    {
        return false;
    }
    bool Inited(void)
    {
        return _inited;
    };
    uint32_t rankId(void)
    {
        return _rankId;
    };
    uint32_t tpSize(void)
    {
        return _tpSize;
    };
    uint32_t dpSize(void)
    {
        return _dpSize;
    };
    uint32_t moeTpSize(void)
    {
        return _moeTpSize;
    };
    uint32_t moeEpSize(void)
    {
        return _moeEpSize;
    };
    aclrtStream stream = nullptr;
    aclrtStream hcclSideStream = nullptr;
    aclrtEvent hcclStartEv = nullptr;
    aclrtEvent hcclEndEv = nullptr;
    struct GraphCaptureEntry {
        aclmdlRI modelRI = nullptr;
        void *sendAddr = nullptr;
        void *recvAddr = nullptr;
    };
    std::vector<GraphCaptureEntry> _agGraphs;
    XTensor _agSendBuf;
    XTensor _agRecvBuf;
    uint64_t _agPerTokenBytes = 0;
    std::vector<GraphCaptureEntry> _rsGraphs;
    XTensor _rsSendBuf;
    XTensor _rsRecvBuf;
    uint64_t _rsPerTokenBytes = 0;
    uint32_t _rsHiddenSize = 0;
    std::vector<GraphCaptureEntry> _arGraphs;
    XTensor _arBuf;  // single in-place buffer: HCCL AllReduce supports send==recv (captured at this
                     // fixed address)
    uint64_t _arPerTokenBytes = 0;  // hiddenSize * dtypeBytes(_arDtype)
    CommMsgBytes _cclMsgBytes{};    // resolved at pool init, consumed when comms are created
    uint32_t _arHiddenSize = 0;     // per-token element count captured
    enum XDtype _arDtype = BF16;    // captured dtype (== inputDtype)
    uint32_t aicNum;
    uint32_t aivNum;
    uint32_t originAicNum;
    uint32_t originAivNum;
    // SoC name from aclrtGetSocName(), read once in Init (consumed by
    // GatherMlaLargePrefillFusedPays's part-specific WALK_EQUIV: only
    // 910B4 "Ascend910B4" has its own reduced-bandwidth ratio).
    std::string socName;
    // Matmul data-path capacities (see hwCap above): C220 defaults set in
    // Init, widened for "Ascend950*" — the arch input of PickMatmulTiling.
    hwCap hw{};
    HcclComm _tpComm = nullptr;
    HcclComm _dpComm = nullptr;
    HcclComm _epComm = nullptr;
    uint32_t commOptimizeLen = XLITE_DEFAULT_COMM_OPTIMIZE_LEN;
    // MHC SP threshold (env XLITE_MHC_COMM_OPTIMIZE_LEN)
    uint32_t mhcCommOptimizeLen = XLITE_DEFAULT_MHC_COMM_OPTIMIZE_LEN;
    bool enableCommOptimize;
    XTensor hiddenStatePad;
    XTensor hiddenStateSlice;
    uint32_t batchedTokens;
    uint32_t defaultMatmulSwizzle = 0x600;
    bool disableSwizzleTable = false;
    bool enableMoEAllToAll = false;
    bool disableMoeQuantHoist = false;
    // MoE routed-expert SwiGLU fusion defaults OFF: the dtype-only gate (w8a8
    // + bf16 hidden) and the groupmatmul-dequant exclusion (m >= 4096) leave
    // small-m decode steps on the fused chain with no shape-based avoidance.
    // The 26.12.22 daily regressed 512/512 decode-only TPOT/thr ~5-7% vs rc7
    // (910B4 GLM-5.2-w8a8) right after the fusion landed, while on-box A/B on
    // the same build with the fusion disabled sat back at the rc7 water level.
    // Opt back in via XLITE_ENABLE_MOE_SWIGLU_FUSION until the fusion is
    // shape-gated for decode.
    bool disableMoeSwiGLUFusion = true;
    // RDMA CCL policy (env XLITE_RDMA_CCL / XLITE_RDMA_FORCE_INTRA), resolved
    // in ParseRuntimeEnv before comm creation: cross-node groups mount the
    // RoCE transport; rdmaForceIntra extends mount + dispatch to intra-node
    // groups (single-host validation).
    bool rdmaCclEnabled = false;
    bool rdmaForceIntra = false;
    double activeTokensRatioPerEp = 1.0f;

    // cross-layer buffer
    XTensor _indexerHadamard;
    XTensor _dsaTopkBuffer;  // int32, buffer for storing topk results, allocated via aclrtMalloc
    uint32_t _dsaTopkWidth = 0;          // logical topk width (outWidth / top_k)
    uint32_t _dsaTopkStride = 0;         // physical row stride for topk buffer allocation
    XTensor *dsaPerLayerTopk = nullptr;  // ptr to the **current** layer's topk result, either a
                                         // nullptr (no topk needed) or a ptr to _dsaTopkBuffer
    XTensor _cxaCandidateBuffer;  // int32 [maxBatchedTokens, candidateTopkBlocks] candidate block
                                  // IDs (two-level top-k level 1): source layer writes, filter
                                  // layers read. Empty = no candidate source.
    XTensor _attnZeroBuffer;

    XcclComm *_tpXcclComm = nullptr;
    XcclComm *_dpXcclComm = nullptr;
    XcclComm *_epXcclComm = nullptr;

    // for multi-task parallel
    bool multiTaskParallel = false;
    uint32_t taskId = 0;
    aclrtNotify peerNotify = nullptr;
    aclrtNotify notify = nullptr;

    // ATTN
    bool _attnInitialized = false;
    // Host-side: true when this step is decode (seqlen==1 and all cached_lens>0).
    // Avoids D2H sync via GetFirstAttnPosition in every linear layer.
    bool _linearDecodeStep = false;
    // Optional cost-balanced GLM indexer query slices; shared by all layers of
    // this step. Cache writes still use full-batch attention metadata.
    std::vector<uint32_t> _indexerQueryRowBounds;
    // Final per-step GLM indexer query partition, built once in PrepareAttn.
    IndexerKpoolShardPlan _indexerKpoolShardPlan;
    // Per-layer GDN kernel operands, derived zero-copy in XRuntime::PrepareAttn from the
    // family metadata (blockTables[1..] state pages, queryStartLoc, cachedLens); full-attention
    // layer entries stay default-constructed. Indexed by model layer.
    std::vector<XTensor> _gdnConvIndices;
    std::vector<XTensor> _gdnSsmIndices;
    std::vector<XTensor> _gdnQueryStarts;
    std::vector<XTensor> _gdnConvInitial;
    std::vector<XTensor> _gdnSsmInitial;

    // Host copy from PrepareAttn, used to distinguish initialized decode queries.
    std::vector<uint32_t> _cachedLensHost;
    uint32_t _batch;
    uint32_t _maxTotalLens;
    uint32_t _maxQueryLen;   // max query length across the batch this step (1 = pure decode)
    uint32_t _maxCachedLen;  // max cached KV length across the batch this step
    // Large-prefill fused-vs-flash verdict for this step, computed in PrepareAttn from
    // the per-entry walk (GatherMlaLargePrefillWalkMax) and the part/context split
    // ratio (GatherMlaFusedWalkEquiv). Consumed by ForwardAttnMLAV2's family gate --
    // only read for DSA steps whose per-layer topk rows exist, so a stale verdict
    // from a step without topk is never consulted.
    bool _fusedPays = false;
    uint32_t _tileSizeOfCachedKV;
    // indexer_topk partitioning mode for this step (PickIndexerKvSplit):
    // 0 = serial (batch, query tile) tasks, 1 = (tile, chunk) with cross-core relay.
    uint8_t _indexerKvSplit = 0;
    // indexer_topk query-tile length for this step (PickIndexerQTile);
    // 0 = the compile-time macro default until the first PrepareAttn.
    uint32_t _indexerQTile = 0;
    XTensor _attnPosition;  // [batchedTokens] or [num_dims, batchedTokens] (mrope) int64, ref:
                            // v0/1 -> _position, v2 -> attnMeta.position
    std::vector<XTensor> _attnBlockTables;  // int32 2-D, per-kv-cache; v0/1 -> compact pack,
                                            // v2 -> persistent (narrowed, pitched) view
    std::vector<XTensor> _attnSlotMapping;  // [batchedTokens] int32, per-kv-cache, ref: v0/1 ->
                                            // {_slotMapping}, v2 -> attnMeta.slotMapping
    std::vector<std::vector<XTensor>> _attnBlockTablesPerLayer;
    std::vector<std::vector<XTensor>> _attnSlotMappingPerLayer;
    XTensor _attnLens;        // [batch] int32, ref: v0/1 -> _lens, v2 -> attnMeta.lens
    XTensor _attnCachedLens;  // [batch] int32, ref: v0/1 -> _cachedLens, v2 -> attnMeta.cachedLens
    XTensor _attnQueryStartLoc;  // [batch] (v0/1 exclusive prefix) / [batch+1] (v2, 0-prefixed)
                                 // int32, ref: v0/1 -> _queryStartLoc, v2 -> attnMeta.queryStartLoc
    std::vector<uint32_t> _distinctCompressRatios;  // [nGroups] sorted unique non-zero ratios
    std::vector<XTensor> _compressorPosBufs;  // [nGroups][maxNBlocks_r] int64, owning device bufs
    // FLAT per-block write slots derived on device by the compressor_slot
    // kernel, replacing the host-blocking python aclnnCompressorMetadata
    // feed. PrepareAttn fills them row-major (2 per row, indexed row*2+plane),
    // deduped across layers sharing a source; V4 keeps its python feed.
    // [<= nRows*2][maxBatchedTokens/r + maxBatch + 2] int32.
    std::vector<XTensor> _compressorSlotBufs;
    XTensor _position;     // [maxBatchedTokens] int64, internal buffer (malloc+free in dtor)
    XTensor _blockTables;  // [maxBatch * DIV_ROUND_UP(maxSeqLen, blockSize)] int32, internal buffer
    XTensor _slotMapping;  // [maxBatchedTokens] int32, internal buffer
    XTensor _cachedLens;   // [maxBatch] int32, internal buffer
    XTensor _lens;         // [maxBatch] int32, internal buffer
    XTensor _queryStartLoc;  // [maxBatch] int32, internal buffer
    // Host copy of per-request query lengths from PrepareAttn (mixed-length linear attn).
    std::vector<uint32_t> _hostLens;

    // V4.1 engram per-request inputs: per-engram-layer [T, ngram_cols] bf16
    // lookup rows (indexed by engram slot) plus a shared [T] int32 token mask.
    // Consumed by ForwardLayersMhcEngram; an empty vec disables the gate.
    std::vector<XTensor> _engramRowsVec;
    XTensor _engramMask;

    // for MoE
    XTensor _tokensPerEpGroupAllEpHost;

    // DP metadata
    uint64_t currTokens = 1;
    // maxTokensDp: initialized as max tokens across DP ranks; updated to the token number
    // to pad to for MoE when _dpSize > 1 and _nRoutedExperts > 0 and !enableMoEAllToAll
    uint64_t maxTokensDp = 1;

protected:
    int GetNodeIps(void);
    int InitHcclComm(void);
    int InitXcclComm(void);
    void FiniXcclComm(void);
    [[nodiscard]] std::string MyNodeIp(void) const;
    void ParseRuntimeEnv(void);
    void PrepareHybridMetadata(const std::vector<uint32_t> &layerTypes,
                               const XModelAttnMeta &attnMeta);
    uint32_t _devid;
    std::vector<aclrtEvent> _inEvents;
    std::vector<aclrtNotify> _outNotifies;
    std::atomic<uint64_t> _fwdSeq{0};
    aclrtContext context = nullptr;
    bool _initOutside = false;
    bool _inited = false;
    bool _graphCommEnabled = false;
    XTensorPool *_pool = nullptr;
    uint32_t _rankId;
    uint32_t _tpSize;
    uint32_t _dpSize;
    uint32_t _moeTpSize;
    uint32_t _moeEpSize;
    // From InitAttn's indexKpool/indexKpoolCompress. HYBRID_KDA only carries a
    // tail-ring block table when kpool compression is on
    // (indexKpoolCompress && indexKpool > 1); see PrepareHybridMetadata.
    uint32_t _indexKpool = 1;
    bool _indexKpoolCompress = false;
    uint32_t _rankSize;
    uint32_t _nDevPerNode = 0;
    uint32_t _port = XLITE_DEFAULT_PORT;
    std::vector<std::string> _ips;

    void ForwardThreadMain();
    void ForwardThreadLoop();
    std::thread _fwdThread;
    std::mutex _fwdMtx;
    std::condition_variable _fwdHasWork;
    // Signals "queue empty and worker idle" so StopForwardThread can drain
    // already-submitted tasks instead of dropping their completion notifies.
    std::condition_variable _fwdDrained;
    // Bounds in-flight tasks to the single-use slot pool (seq % XLITE_FWD_POOL_SIZE):
    // a slot is not reused until its previous task completes.
    std::condition_variable _fwdSlotFree;
    uint32_t _fwdInFlight = 0;
    aclrtStream _fwdCallerStream = nullptr;
    enum { FWD_IDLE, FWD_RUNNING, FWD_STOP } _fwdState = FWD_IDLE;
    std::queue<ForwardTask> _fwdQueue;
    std::array<ForwardTaskHandler, 4> _fwdHandlers;  // indexed by ForwardTask::Kind
    std::exception_ptr _fwdEx;
    // Cleared by StopForwardThread so teardown cannot race new submissions
    // (guarded by _fwdMtx).
    bool _fwdAccepting = true;
    bool _fwdEnabled = false;
    bool _fwdSubscribed = false;

private:
    XTensor _indexerSeqPositions;
};

class XDummyRuntime : public XRuntime
{
public:
    using XRuntime::XRuntime;

    [[nodiscard]] bool IsDummyRuntime() const override
    {
        return true;
    }
    void InitDummyRuntime(size_t sizeMB);
    size_t maxUsedSize(void);

private:
    int InitDummyXcclComm(void);
};
#endif
