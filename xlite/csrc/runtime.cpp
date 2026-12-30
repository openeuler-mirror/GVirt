/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <tuple>
#include <unistd.h>
#include <sys/syscall.h>
#include "ascend.h"
#include "base.h"
#include "runtime.h"
#include "debug.h"
#include "op.h"
#include "rdma_transport.h"
#include "sock.h"
#include "ccl.h"
#include "auto_tuner.h"
#include "aclrtlaunch_all.h"

#include <dlfcn.h>

// Per-communicator HCCL buffer in MB: sized from the largest collective (msgBytes/nRanks, doubled
// for both directions, min 1 MB); msgBytes==0 means unknown and yields 0. Avoids the process-wide
// HCCL_BUFFSIZE env, which would also shrink vLLM's prefill-path buffers.
uint32_t XliteHcclBufferMb(uint64_t msgBytes, uint32_t nRanks)
{
    if (msgBytes == 0) {
        return 0;
    }
    const uint64_t ranks = nRanks == 0 ? 1 : nRanks;
    const uint64_t perRank = msgBytes / ranks;
    const uint64_t needMb = (perRank * 2 + ((1ULL << 20) - 1)) >> 20;
    // hcclBufferSize is a uint32 MB field; saturate there rather than wrap.
    const uint64_t saturatedMb = std::min<uint64_t>(needMb, UINT32_MAX);
    const uint64_t cappedMb = saturatedMb < 1 ? 1 : saturatedMb;
    return static_cast<uint32_t>(cappedMb);
}
namespace
{

// HcclCommInitRootInfoConfig is newer than HcclCommInitRootInfo and is resolved with dlsym
// so that a CANN build without it still loads; XliteInitComm then falls back to the plain init.
using XliteInitRootInfoCfgFn = HcclResult (*)(uint32_t, const HcclRootInfo *, uint32_t,
                                              const HcclCommConfig *, HcclComm *);
using XliteInitRootInfoFn = HcclResult (*)(uint32_t, const HcclRootInfo *, uint32_t, HcclComm *);

HcclResult XliteInitComm(uint32_t nRanks, const HcclRootInfo *rootInfo, uint32_t rank,
                         HcclComm *comm, uint64_t msgBytes)
{
    static auto cfgFn =
        reinterpret_cast<XliteInitRootInfoCfgFn>(dlsym(RTLD_DEFAULT, "HcclCommInitRootInfoConfig"));
    static auto plainFn =
        reinterpret_cast<XliteInitRootInfoFn>(dlsym(RTLD_DEFAULT, "HcclCommInitRootInfo"));
    const uint32_t bufMb = XliteHcclBufferMb(msgBytes, nRanks);
    if (cfgFn != nullptr && bufMb > 0) {
        // Zero-init first: HcclCommConfigInit() fills the documented fields, this keeps any
        // reserved/padding bytes deterministic.
        HcclCommConfig cfg{};
        HcclCommConfigInit(&cfg);
        cfg.hcclBufferSize = bufMb;
        HcclResult ret = cfgFn(nRanks, rootInfo, rank, &cfg, comm);
        if (ret == HCCL_SUCCESS) {
            // One line per communicator: ranks/msgBytes make TP vs DP/EP sizing auditable.
            std::cout << "Xlite per-comm HCCL buffer: " << bufMb << " MB (ranks=" << nRanks
                      << ", msgBytes=" << msgBytes << ")" << std::endl;
            return ret;
        }
        std::cout << "Xlite per-comm HCCL config failed (ret=" << ret << "), retrying with default"
                  << std::endl;
    }
    if (plainFn != nullptr) {
        return plainFn(nRanks, rootInfo, rank, comm);
    }
    return HCCL_E_NOT_SUPPORT;
}
}  // namespace

#define XLITE_DEFAULT_IP "127.0.0.1"
#define XLITE_DP_PORT_OFFSET 200
#define XLITE_EP_PORT_OFFSET 300
#define XLITE_CCL_PORT_OFFSET 400

namespace
{
bool gIndexerTpShardEnabled = false;
bool gIndexerQbBf16Enabled = false;
}  // namespace

bool XRuntime::IndexerTpShardEnabled(void)
{
    return gIndexerTpShardEnabled;
}

bool XRuntime::IndexerQbBf16Enabled(void)
{
    return gIndexerQbBf16Enabled;
}

XRuntime::XRuntime(uint32_t devid, size_t sizeMB, uint32_t rankId, uint32_t tpSize, uint32_t dpSize,
                   uint32_t moeTpSize, uint32_t moeEpSize)
    : _devid(devid), _rankId(rankId), _tpSize(tpSize), _dpSize(dpSize), _moeTpSize(moeTpSize),
      _moeEpSize(moeEpSize)
{
    if (sizeMB != 0) {
        Init(sizeMB);
    } else {
        // Model.init can bind weights before init_tensor_pool(); publish the
        // process environment snapshot from runtime construction already.
        ParseRuntimeEnv();
    }
}

void XRuntime::Init(size_t sizeMB)
{
    if (_inited) {
        return;
    }
    aclError initRet = aclInit(nullptr);
    uint32_t count;
    if (initRet == ACL_ERROR_REPEAT_INITIALIZE) {
        _initOutside = true;
    } else {
        CHECK_ACL(initRet);
    }
    CHECK_ACL(aclrtSetDevice(_devid));
    CHECK_ACL(aclrtCreateStream(&stream));
    CHECK_ACL(aclrtGetDeviceCount(&count));
    _nDevPerNode = count;

    if (sizeMB != 0) {
        _pool = new XTensorPool(sizeMB << MB_BIT, _rankId);
        if (_pool->Init()) {
            throw std::runtime_error("XRuntime: tensor pool initialization failed");
        }
    }

    _rankSize = _tpSize * _dpSize;

    // Env config resolves before any subsystem init: comm creation consumes the
    // RDMA mount policy parsed here.
    ParseRuntimeEnv();

    if (InitHcclComm()) {
        delete _pool;
        throw std::runtime_error("XRuntime: HCCL initialization failed");
    }

    if (sizeMB != 0) {
        if (InitXcclComm()) {
            delete _pool;
            throw std::runtime_error("XRuntime: XCCL initialization failed");
        }
    }

    int64_t val;
    CHECK_ACL(aclGetDeviceCapability(_devid, ACL_DEVICE_INFO_AI_CORE_NUM, &val));
    aicNum = static_cast<uint32_t>(val);
    CHECK_ACL(aclGetDeviceCapability(_devid, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &val));
    aivNum = static_cast<uint32_t>(val);
    originAicNum = aicNum;
    originAivNum = aivNum;

    // SoC name once per runtime: classifier input for the per-part
    // WALK_EQUIV (GatherMlaLargePrefillFusedPays) and the matmul capacity
    // defaults below; no per-op queries.
    const char *soc = aclrtGetSocName();
    socName = soc != nullptr ? soc : "";

    // Matmul capacities (hwCap in runtime.h): conservative C220 defaults, the
    // widened C310/3510 column for "Ascend950*" — one host binary serves both
    // generations.
    hw =
        hwCap{aicNum, 512 * 1024, 64 * 1024, 64 * 1024, 128 * 1024, 1 * 1024, 2 * 1024, 192 * 1024};
    if (socName.rfind("Ascend950", 0) == 0) {
        hw.l0cBytes = 256 * 1024;
        hw.biasBufBytes = 4 * 1024;
        hw.deqBufBytes = 4 * 1024;
        hw.ubSize = 253952;
    }

    CHECK_ACL(aclrtCreateStream(&hcclSideStream));
    CHECK_ACL(aclrtCreateEventExWithFlag(&hcclStartEv, ACL_EVENT_SYNC));
    CHECK_ACL(aclrtCreateEventExWithFlag(&hcclEndEv, ACL_EVENT_SYNC));
    CHECK_ACL(aclrtCreateNotify(&notify, 0));
    CHECK_ACL(aclrtGetCurrentContext(&context));
    _inEvents.resize(XLITE_FWD_POOL_SIZE);
    _outNotifies.resize(XLITE_FWD_POOL_SIZE);
    for (uint32_t i = 0; i < XLITE_FWD_POOL_SIZE; i++) {
        CHECK_ACL(aclrtCreateEvent(&_inEvents[i]));
        CHECK_ACL(aclrtCreateNotify(&_outNotifies[i], 0));
    }

    uint64_t zeroSize = 1ull << 20;  // 1M bytes, enough for 128*512*2=131072 bytes (bf16) or
                                     // 128*512*4=262144 bytes (fp16)
    void *zeroPtr = nullptr;
    CHECK_ACL(aclrtMalloc(&zeroPtr, zeroSize, ACL_MEM_MALLOC_NORMAL_ONLY));
    _attnZeroBuffer.Init({zeroSize / sizeof(BF16)}, BF16, zeroPtr);
    CHECK_ACL(aclrtMemset(zeroPtr, zeroSize, 0, zeroSize));

    _fwdEnabled =
        !IsDummyRuntime() && !isEnvironmentVariableFalse(std::getenv("XLITE_FORWARD_THREAD"));
    if (_fwdEnabled) {
        StartForwardThread();
    }

    _inited = true;
}

void XRuntime::ParseRuntimeEnv(void)
{
    const char *envCommOptimizeLen = std::getenv("XLITE_COMM_OPTIMIZE_LEN");
    if (envCommOptimizeLen) {
        char *endPtr = nullptr;
        long val = strtol(envCommOptimizeLen, &endPtr, 10);
        if (endPtr != envCommOptimizeLen && *endPtr == '\0' && val >= 0) {
            commOptimizeLen = static_cast<uint32_t>(val);
        }
    }

    const char *envMhcCommOptimizeLen = std::getenv("XLITE_MHC_COMM_OPTIMIZE_LEN");
    if (envMhcCommOptimizeLen) {
        char *endPtr = nullptr;
        long val = strtol(envMhcCommOptimizeLen, &endPtr, 10);
        if (endPtr != envMhcCommOptimizeLen && *endPtr == '\0' && val >= 0) {
            mhcCommOptimizeLen = static_cast<uint32_t>(val);
        }
    }

    const char *envMoEAllToAll = std::getenv("XLITE_MOE_ALLTOALL");
    if (isEnvironmentVariableTrue(envMoEAllToAll)) {
        enableMoEAllToAll = true;
        if (_rankId == 0) {
            std::cout << "Xlite MoE AllToAll Enabled!" << std::endl;
        }
    }

    const char *ratioPerEPEnv = std::getenv("XLITE_ACTIVE_TOKENS_RATIO_PER_EP");
    if (ratioPerEPEnv) {
        char *endPtr = nullptr;
        double val = strtod(ratioPerEPEnv, &endPtr);
        double min = 1 / static_cast<double>(_moeEpSize);
        double max = 1.0f;
        if (endPtr != ratioPerEPEnv && *endPtr == '\0' && std::isfinite(val)) {
            activeTokensRatioPerEp = val;
        }
        if (activeTokensRatioPerEp < min) {
            activeTokensRatioPerEp = min;
        }
        if (activeTokensRatioPerEp > max) {
            activeTokensRatioPerEp = max;
        }
    }

    if (isEnvironmentVariableTrue(std::getenv("XLITE_ENABLE_GRAPH_COMM"))) {
        _graphCommEnabled = true;
    }

    if (enableMoEAllToAll || _graphCommEnabled ||
        isEnvironmentVariableTrue(std::getenv("XLITE_DISABLE_MOE_QUANT_HOIST"))) {
        disableMoeQuantHoist = true;
    }
    // Opt-in switch (default off); see the runtime.h field for rationale.
    disableMoeSwiGLUFusion =
        !isEnvironmentVariableTrue(std::getenv("XLITE_ENABLE_MOE_SWIGLU_FUSION"));

    rdmaCclEnabled = isEnvironmentVariableTrue(std::getenv("XLITE_RDMA_CCL"));
    rdmaForceIntra = isEnvironmentVariableTrue(std::getenv("XLITE_RDMA_FORCE_INTRA"));

    gIndexerTpShardEnabled = isEnvironmentVariableTrue(std::getenv("XLITE_INDEXER_TP_SHARD"));
    gIndexerQbBf16Enabled = isEnvironmentVariableTrue(std::getenv("XLITE_INDEXER_QB_BF16"));
}

XTensor &XRuntime::GetIndexerSeqPositions(size_t minEntries)
{
    if (_indexerSeqPositions.ptr && _indexerSeqPositions.shape[0] >= minEntries) {
        return _indexerSeqPositions;
    }
    if (minEntries == 0 || minEntries > UINT32_MAX) {
        throw std::invalid_argument("indexer identity table length must fit uint32");
    }
    // Runtime operations are serialized. Drain prior users before growing the cache.
    if (_indexerSeqPositions.ptr) {
        Synchronize();
    }
    std::vector<uint32_t> host(minEntries);
    std::iota(host.begin(), host.end(), 0u);
    size_t bytes = minEntries * sizeof(uint32_t);
    void *ptr = nullptr;
    CHECK_ACL(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    XTensor replacement;
    try {
        CHECK_ACL(aclrtMemcpy(ptr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        replacement.Init({minEntries}, INT32, ptr);
    } catch (...) {
        (void)aclrtFree(ptr);
        throw;
    }
    std::swap(_indexerSeqPositions, replacement);
    if (replacement.ptr) {
        (void)aclrtFree(replacement.ptr);
    }
    return _indexerSeqPositions;
}

XRuntime::~XRuntime(void)
{
    // A size=0 runtime can exist only to expose the environment snapshot before
    // model binding; it owns no device resources and must not reset the device.
    if (!_inited) {
        return;
    }
    StopForwardThread();

    // Kernels already launched by the forward thread may still be running on the device:
    // drain the stream before releasing the pool memory and the sync primitives they
    // reference. Teardown follows reverse construction order.
    if (stream != nullptr) {
        aclError drainRet = aclrtSynchronizeStream(stream);
        if (drainRet != XLITE_ACL_OK) {
            std::cerr << "XRuntime: stream drain failed during teardown: " << drainRet << std::endl;
        }
    }

    FiniXcclComm();

    if (_tpSize > 1 && _tpComm) {
        HcclCommDestroy(_tpComm);
    }
    if (_dpSize > 1 && _dpComm) {
        HcclCommDestroy(_dpComm);
    }
    if (_moeEpSize > 1 && _epComm) {
        HcclCommDestroy(_epComm);
    }

    delete _pool;
    for (auto &e : _inEvents) {
        if (e) {
            (void)aclrtDestroyEvent(e);
        }
    }
    for (auto &n : _outNotifies) {
        if (n) {
            (void)aclrtDestroyNotify(n);
        }
    }
    for (auto &e : _agGraphs) {
        if (e.modelRI) {
            (void)aclmdlRIDestroy(e.modelRI);
            e.modelRI = nullptr;
        }
    }
    _agGraphs.clear();
    for (auto &e : _rsGraphs) {
        if (e.modelRI) {
            (void)aclmdlRIDestroy(e.modelRI);
            e.modelRI = nullptr;
        }
    }
    _rsGraphs.clear();
    for (auto &e : _arGraphs) {
        if (e.modelRI) {
            (void)aclmdlRIDestroy(e.modelRI);
            e.modelRI = nullptr;
        }
    }
    _arGraphs.clear();
    if (notify) {
        (void)aclrtDestroyNotify(notify);
    }
    if (_indexerHadamard.ptr) {
        (void)aclrtFree(_indexerHadamard.ptr);
    }
    if (_indexerSeqPositions.ptr) {
        (void)aclrtFree(_indexerSeqPositions.ptr);
    }
    if (hcclEndEv) {
        (void)aclrtDestroyEvent(hcclEndEv);
    }
    if (hcclStartEv) {
        (void)aclrtDestroyEvent(hcclStartEv);
    }
    if (hcclSideStream) {
        (void)aclrtDestroyStream(hcclSideStream);
    }
    if (_position.ptr) {
        (void)aclrtFree(_position.ptr);
    }
    if (_slotMapping.ptr) {
        (void)aclrtFree(_slotMapping.ptr);
    }
    if (_cachedLens.ptr) {
        (void)aclrtFree(_cachedLens.ptr);
    }
    if (_lens.ptr) {
        (void)aclrtFree(_lens.ptr);
    }
    if (_queryStartLoc.ptr) {
        (void)aclrtFree(_queryStartLoc.ptr);
    }
    if (_blockTables.ptr) {
        (void)aclrtFree(_blockTables.ptr);
    }
    for (auto &t : _compressorPosBufs) {
        if (t.ptr) {
            (void)aclrtFree(t.ptr);
        }
    }
    for (auto &t : _compressorSlotBufs) {
        if (t.ptr) {
            (void)aclrtFree(t.ptr);
        }
    }
    if (_tokensPerEpGroupAllEpHost.ptr) {
        (void)aclrtFreeHost(_tokensPerEpGroupAllEpHost.ptr);
    }
    if (_agSendBuf.ptr) {
        (void)aclrtFree(_agSendBuf.ptr);
    }
    if (_agRecvBuf.ptr) {
        (void)aclrtFree(_agRecvBuf.ptr);
    }
    if (_arBuf.ptr) {
        (void)aclrtFree(_arBuf.ptr);
    }
    if (_dsaTopkBuffer.ptr) {
        (void)aclrtFree(_dsaTopkBuffer.ptr);
    }
    if (_cxaCandidateBuffer.ptr) {
        (void)aclrtFree(_cxaCandidateBuffer.ptr);
    }
    if (_attnZeroBuffer.ptr) {
        (void)aclrtFree(_attnZeroBuffer.ptr);
    }

    // Only the real runtime acquires a device and creates a stream. DummyRun
    // must not reset the caller's device when its sizing pass ends.
    if (stream) {
        (void)aclrtDestroyStream(stream);
        (void)aclrtResetDevice(static_cast<int32_t>(_devid));
    }
    if (_inited && !_initOutside) {
        (void)aclFinalize();
    }
}

int XRuntime::GetNodeIps(void)
{
    const char *envDevs = std::getenv("XLITE_DEVS_PER_NODE");
    const char *envIps = std::getenv("XLITE_NODE_IPS");
    const char *envPort = std::getenv("XLITE_PORT");

    if (envDevs) {
        char *endPtr = nullptr;
        long val = strtol(envDevs, &endPtr, 10);
        if (endPtr != envDevs && *endPtr == '\0' && val >= 0) {
            _nDevPerNode = static_cast<uint32_t>(val);
        }
    }

    if (envPort) {
        char *endPtr = nullptr;
        long val = strtol(envPort, &endPtr, 10);
        if (endPtr != envPort && *endPtr == '\0' && val >= 0) {
            _port = static_cast<uint32_t>(val);
        }
    }

    if (_rankSize <= _nDevPerNode) {
        _ips.push_back(std::string(XLITE_DEFAULT_IP));
        return 0;
    }

    if (!envIps) {
        throw std::runtime_error(std::string(__func__) +
                                 ": please set XLITE_NODE_IPS in multi-node environment.");
    }

    std::string ipsStr(envIps);
    std::istringstream iss(ipsStr);
    std::string ip;
    while (std::getline(iss, ip, ',')) {
        _ips.push_back(ip);
    }

    if (_ips.size() != DIV_ROUND_UP(_rankSize, _nDevPerNode)) {
        throw std::runtime_error(std::string(__func__) + ": XLITE_NODE_IPS not match " +
                                 std::to_string(_rankSize) + " / " + std::to_string(_nDevPerNode));
    }
    return 0;
}

void XRuntime::FiniXcclComm(void)
{
    delete _tpXcclComm;
    delete _dpXcclComm;
}

// This process's host IP (node-major rank layout; GetNodeIps ran earlier via
// InitHcclComm, so _ips/_nDevPerNode are final here).
std::string XRuntime::MyNodeIp(void) const
{
    if (_ips.empty() || _nDevPerNode == 0) {
        return "";
    }
    const size_t node = std::min<size_t>(_rankId / _nDevPerNode, _ips.size() - 1);
    return _ips.at(node);
}

int XRuntime::InitXcclComm(void)
{
    std::string ip;
    uint32_t port;
    const char *envDisableXccl = std::getenv("XLITE_DISABLE_XCCL");
    const char *envDeterministic = std::getenv("HCCL_DETERMINISTIC");
    void *myXTensorPtr = _pool->Ptr();
    size_t myXTensorSize = _pool->Size();
    char ipcXTensorKey[EXPORT_KEY_LEN];

    if (_rankSize == 1 || _rankSize > XLITE_CCL_MAX_RANK_SIZE) {
        return 0;
    }

    if (isEnvironmentVariableTrue(envDisableXccl) || isEnvironmentVariableTrue(envDeterministic)) {
        return 0;
    }

    // XCCL comm creation: intra-node groups use the IPC self-kernel path as
    // before. Cross-node groups can only be served by the RDMA transport —
    // create the comm for them only when it is enabled (XLITE_RDMA_CCL=1);
    // without RDMA the old intra-node-only gates keep HCCL on the direct path.
    const bool rdmaEnabled = rdmaCclEnabled;
    bool enableTpXccl = (_tpSize > 1) && (_tpSize <= _nDevPerNode || rdmaEnabled);
    // graph-comm captures DP ag/rs into ACL graphs; xccl self-kernels can't be captured, so
    // suppress DP xccl when graph-comm is on (TP ar stays eager-xccl). XLITE_DISABLE_XCCL still
    // forces both off via the global early-return above.
    bool enableDpXccl = (_dpSize > 1) && (_rankSize <= _nDevPerNode || rdmaEnabled) &&
                        !isEnvironmentVariableTrue(std::getenv("XLITE_ENABLE_GRAPH_COMM"));

    if (!enableTpXccl && !enableDpXccl) {
        return 0;
    }

    CHECK_ACL(aclrtIpcMemGetExportKey(myXTensorPtr, myXTensorSize, ipcXTensorKey, EXPORT_KEY_LEN,
                                      ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION));

    static uint32_t portOffset = 0;
    if (enableTpXccl) {
        ip = _ips.at(ROUND_DOWN(_rankId, _tpSize) / _nDevPerNode);
        port = _port + XLITE_CCL_PORT_OFFSET + _rankId / _tpSize + portOffset;
        _tpXcclComm = new XcclComm(_rankId % _tpSize, _tpSize);
        if (_tpXcclComm->Init(ip, port, myXTensorPtr, ipcXTensorKey, MyNodeIp(), rdmaEnabled,
                              rdmaForceIntra)) {
            delete _tpXcclComm;
            _tpXcclComm = nullptr;
            return -EFAULT;
        }
    }

    if (enableDpXccl) {
        ip = _ips.at(_rankId % _tpSize / _nDevPerNode);
        port =
            _port + XLITE_CCL_PORT_OFFSET + XLITE_DP_PORT_OFFSET + _rankId % _tpSize + portOffset;
        _dpXcclComm = new XcclComm(_rankId / _tpSize, _dpSize);
        if (_dpXcclComm->Init(ip, port, myXTensorPtr, ipcXTensorKey, MyNodeIp(), rdmaEnabled,
                              rdmaForceIntra)) {
            delete _dpXcclComm;
            _dpXcclComm = nullptr;
            return -EFAULT;
        }
    }
    portOffset += 500;

    return 0;
}

int XRuntime::InitHcclComm(void)
{
    std::string ip;
    uint32_t port;
    HcclRootInfo rootInfo = {};

    int ret = GetNodeIps();
    if (ret) {
        return ret;
    }

    // Bounds-checked lookups: _ips holds one entry per node, and a silent OOB here would hand a
    // garbage std::string to XSock, looking like a network fault rather than a topology error.
    static uint32_t portOffset = 0;
    if (_tpSize > 1) {
        ip = _ips.at(ROUND_DOWN(_rankId, _tpSize) / _nDevPerNode);
        port = _port + _rankId / _tpSize + portOffset;

        if (_rankId % _tpSize == 0) {
            CHECK_HCCL(HcclGetRootInfo(&rootInfo));
        }
        auto sock = std::make_unique<XSock>(_rankId % _tpSize, _tpSize, ip, port);
        ret = sock->Broadcast(&rootInfo, sizeof(rootInfo));
        if (ret != 0) {
            return ret;
        }
        CHECK_HCCL(XliteInitComm(_tpSize, &rootInfo, _rankId % _tpSize, &_tpComm, _cclMsgBytes.tp));
    }

    if (_dpSize > 1) {
        ip = _ips.at(_rankId % _tpSize / _nDevPerNode);
        port = _port + XLITE_DP_PORT_OFFSET + _rankId % _tpSize + portOffset;

        if (_rankId / _tpSize == 0) {
            CHECK_HCCL(HcclGetRootInfo(&rootInfo));
        }
        auto sock = std::make_unique<XSock>(_rankId / _tpSize, _dpSize, ip, port);
        ret = sock->Broadcast(&rootInfo, sizeof(rootInfo));
        if (ret != 0) {
            return ret;
        }
        CHECK_HCCL(XliteInitComm(_dpSize, &rootInfo, _rankId / _tpSize, &_dpComm,
                                 _cclMsgBytes.dp != 0 ? _cclMsgBytes.dp : _cclMsgBytes.tp));
    }

    if (_moeEpSize > 1) {
        ip = _ips.at((_rankId % _moeTpSize) / _nDevPerNode);
        port = _port + XLITE_EP_PORT_OFFSET + _rankId % _moeTpSize + portOffset;

        if (_rankId / _moeTpSize == 0) {
            CHECK_HCCL(HcclGetRootInfo(&rootInfo));
        }
        auto sock = std::make_unique<XSock>(_rankId / _moeTpSize, _moeEpSize, ip, port);
        ret = sock->Broadcast(&rootInfo, sizeof(rootInfo));
        if (ret != 0) {
            return ret;
        }
        CHECK_HCCL(XliteInitComm(_moeEpSize, &rootInfo, _rankId / _moeTpSize, &_epComm,
                                 _cclMsgBytes.ep != 0 ? _cclMsgBytes.ep : _cclMsgBytes.tp));
    }
    portOffset += 500;

    return 0;
}

void XRuntime::InitAttn(XModelAttnMeta &attnMeta, uint64_t maxBatchedTokens, uint64_t maxBatch,
                        uint64_t maxSeqLen, const std::vector<uint32_t> &blockSizes,
                        uint32_t indexTopK, const std::vector<uint32_t> &compressRatios,
                        uint32_t indexKpool, bool indexKpoolCompress, uint32_t candidateTopkBlocks)
{
    _indexKpool = indexKpool;
    _indexKpoolCompress = indexKpoolCompress;
    std::vector<uint32_t> vgatherIndices;
    size_t size;
    void *ptr;

    switch (attnMeta.version) {
        case 0:
            size = maxBatchedTokens * XDtypeBit(INT64) / 8;
            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            _position.Init({maxBatchedTokens}, INT64, ptr);
        case 1:
            size = maxBatchedTokens * XDtypeBit(INT32) / 8;
            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            _slotMapping.Init({maxBatchedTokens}, INT32, ptr);

            size = maxBatch * XDtypeBit(INT32) / 8;
            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            _cachedLens.Init({maxBatch}, INT32, ptr);

            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            _lens.Init({maxBatch}, INT32, ptr);

            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            _queryStartLoc.Init({maxBatch}, INT32, ptr);

            size = maxBatch * DIV_ROUND_UP(maxSeqLen, blockSizes[0]) * XDtypeBit(INT32) / 8;
            CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
            _blockTables.Init({maxBatch, DIV_ROUND_UP(maxSeqLen, blockSizes[0])}, INT32, ptr);
            break;
        case 2:
            // V2 device tensors alias attnMeta in PrepareAttn; here we only
            // pre-allocate (once) the per-ratio compressor positions buffers.
            if (attnMeta.attnType == XMODEL_ATTN_CXA) {
                _distinctCompressRatios.clear();
                for (uint32_t r : compressRatios) {
                    if (r != 0 &&
                        std::find(_distinctCompressRatios.begin(), _distinctCompressRatios.end(),
                                  r) == _distinctCompressRatios.end()) {
                        _distinctCompressRatios.push_back(r);
                    }
                }
                std::sort(_distinctCompressRatios.begin(), _distinctCompressRatios.end());
                for (uint32_t r : _distinctCompressRatios) {
                    const uint32_t perSeqBlocks =
                        static_cast<uint32_t>(maxBatch * DIV_ROUND_UP(maxSeqLen, r));
                    const uint32_t budgetBlocks =
                        static_cast<uint32_t>(DIV_ROUND_UP(maxBatchedTokens, r));
                    uint32_t maxNBlocks = std::max(perSeqBlocks, budgetBlocks);
                    void *posPtr = nullptr;
                    if (!IsDummyRuntime()) {
                        size_t posSz = static_cast<size_t>(maxNBlocks) * XDtypeBit(INT64) / 8;
                        CHECK_ACL(aclrtMalloc(&posPtr, posSz, ACL_MEM_MALLOC_NORMAL_ONLY));
                    }
                    XTensor posT;
                    posT.Init({static_cast<size_t>(maxNBlocks)}, INT64, posPtr);
                    _compressorPosBufs.push_back(std::move(posT));
                }
                // Per-(row × plane) FLAT slot buffers, consumed sequentially by
                // PrepareAttn's derivation (one per derived source plane, <= 2 per
                // source row). Bound: Σ_b nB <= maxBatchedTokens/r + maxBatch. Allocated
                // for every row (r==0 rows never gate; cap uses max(r,1)).
                _compressorSlotBufs.clear();
                for (size_t row = 0; row < compressRatios.size(); row++) {
                    const uint32_t r = std::max<uint32_t>(compressRatios[row], 1);
                    const uint32_t cap = static_cast<uint32_t>(DIV_ROUND_UP(maxBatchedTokens, r)) +
                                         static_cast<uint32_t>(maxBatch) + 2;
                    for (uint32_t plane = 0; plane < 2; plane++) {
                        void *slotPtr = nullptr;
                        if (!IsDummyRuntime()) {
                            const size_t slotSz = static_cast<size_t>(cap) * XDtypeBit(INT32) / 8;
                            CHECK_ACL(aclrtMalloc(&slotPtr, slotSz, ACL_MEM_MALLOC_NORMAL_ONLY));
                        }
                        XTensor slotT;
                        slotT.Init({static_cast<size_t>(cap)}, INT32, slotPtr);
                        _compressorSlotBufs.push_back(std::move(slotT));
                    }
                }
            }
            break;
        default:
            throw std::runtime_error(std::string(__func__) +
                                     ": unsupported attention meta version " +
                                     std::to_string(attnMeta.version));
    }

    size = _moeEpSize * _moeEpSize * XDtypeBit(INT32) / 8;
    CHECK_ACL(aclrtMallocHost(&ptr, size));
    _tokensPerEpGroupAllEpHost.Init({_moeEpSize * _moeEpSize}, INT32, ptr);

    if (indexTopK > 0) {
        // kpool packTail adds the causal tail and pads rows to a 128-slot pitch;
        // non-kpool rows keep width == stride == indexTopK.
        bool pitchAligned = indexKpool > 1;
        if (pitchAligned) {
            uint32_t poolTopK = indexTopK / indexKpool;
            _dsaTopkWidth = poolTopK * indexKpool + indexKpool - 1;
            _dsaTopkStride = DIV_ROUND_UP(_dsaTopkWidth, TOPK_RUN_ALIGN) * TOPK_RUN_ALIGN;
        } else {
            _dsaTopkWidth = indexTopK;
            _dsaTopkStride = indexTopK;
        }
        size = maxBatchedTokens * _dsaTopkStride * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
        _dsaTopkBuffer.Init({maxBatchedTokens, _dsaTopkStride}, INT32, ptr);
        if (pitchAligned) {
            CHECK_ACL(aclrtMemset(ptr, size, 0xFF, size));
        }
    } else {
        _dsaTopkWidth = 0;
        _dsaTopkStride = 0;
    }

    // Candidate pre-filter block IDs (two-level top-k level 1), one row per
    // token: source layer writes, filter layers read.
    if (candidateTopkBlocks > 0) {
        size = maxBatchedTokens * candidateTopkBlocks * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
        _cxaCandidateBuffer.Init({maxBatchedTokens, candidateTopkBlocks}, INT32, ptr);
    }
}

void XRuntime::PrepareCommBuffers(uint64_t maxBatch, uint32_t hiddenSize, uint32_t nRoutedExperts,
                                  uint32_t defDpSize, int inputDtype, int weightsDtype)
{
    enum XDtype inDtype = static_cast<enum XDtype>(inputDtype);
    enum XDtype wDtype = static_cast<enum XDtype>(weightsDtype);
    uint64_t perTokenInput = hiddenSize * XDtypeBit(inDtype) / 8;
    uint64_t perTokenWeights = static_cast<uint64_t>(nRoutedExperts) * XDtypeBit(wDtype) / 8;
    uint64_t perTokenRouting = static_cast<uint64_t>(nRoutedExperts) / 8;  // BIT1: 1 bit/expert
    _agPerTokenBytes =
        perTokenInput + perTokenWeights + perTokenRouting;  // needed by Select fallback
    // AG buffers serve in-graph path (m <= maxBatch); eager uses pool tensors.
    uint64_t agSendBytes = maxBatch * _agPerTokenBytes;
    uint64_t agRecvBytes = agSendBytes * defDpSize;

    // RS aliases AG buffers; AG and RS per-token costs differ (INT8-packed vs
    // inputDtype hidden), so size each to the max to keep the alias from overflowing.
    enum XDtype rsDtype = inDtype;  // RS dtype == inputDtype (embed.dtype)
    _rsPerTokenBytes = static_cast<uint64_t>(hiddenSize) * XDtypeBit(rsDtype) / 8;
    _rsHiddenSize = hiddenSize;
    uint64_t rsSendBytes = maxBatch * defDpSize * _rsPerTokenBytes;
    uint64_t rsRecvBytes = maxBatch * _rsPerTokenBytes;

    uint64_t sendBytes = std::max(agSendBytes, rsSendBytes);
    uint64_t recvBytes = std::max(agRecvBytes, rsRecvBytes);
    void *sendPtr = nullptr;
    void *recvPtr = nullptr;
    CHECK_ACL(aclrtMalloc(&sendPtr, sendBytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&recvPtr, recvBytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    _agSendBuf.Init({sendBytes}, INT8, sendPtr);
    _agRecvBuf.Init({recvBytes}, INT8, recvPtr);
    // RS alias wrappers: each views only its own logical slice of the oversized buffer.
    _rsSendBuf.Init({rsSendBytes}, INT8, _agSendBuf.ptr);  // alias, no extra malloc
    _rsRecvBuf.Init({rsRecvBytes}, INT8, _agRecvBuf.ptr);  // alias, no extra malloc

    // TP allreduce in-graph buffer (HCCL path only; separate from DP ag/rs buffers).
    if (_tpSize > 1 && AllReduceSumInGraphActive(TP)) {
        _arHiddenSize = hiddenSize;
        _arDtype = inDtype;
        _arPerTokenBytes = static_cast<uint64_t>(hiddenSize) * XDtypeBit(inDtype) / 8;
        uint64_t arBytes = maxBatch * _arPerTokenBytes;  // in-place: HCCL AllReduce send==recv
        void *arPtr = nullptr;
        CHECK_ACL(aclrtMalloc(&arPtr, arBytes, ACL_MEM_MALLOC_NORMAL_ONLY));
        _arBuf.Init({arBytes}, INT8, arPtr);
    }
}

static void CheckAttnMetaV2(const XModelAttnMeta &attnMeta, uint32_t batch, uint32_t batchedTokens,
                            std::vector<uint32_t> blockSizes, uint32_t maxTotalLens)
{
    if (attnMeta.lens.shape.size() != 1 || attnMeta.lens.shape[0] < batch) {
        throw std::runtime_error(
            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
            ": lens shape mismatch, expect 1D len >= " + std::to_string(batch));
    }
    if (attnMeta.cachedLens.shape.size() != 1 || attnMeta.cachedLens.shape[0] < batch) {
        throw std::runtime_error(
            std::string(__FILE__) + ":" + std::to_string(__LINE__) +
            ": cachedLens shape mismatch, expect 1D len >= " + std::to_string(batch));
    }
    if (attnMeta.queryStartLoc.shape.size() != 1 || attnMeta.queryStartLoc.shape[0] < batch) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": queryStartLoc shape mismatch, got dim " +
                                 std::to_string(attnMeta.queryStartLoc.shape.size()) + " len " +
                                 std::to_string(attnMeta.queryStartLoc.shape.empty()
                                                    ? 0
                                                    : attnMeta.queryStartLoc.shape[0]) +
                                 ", expect 1D len >= " + std::to_string(batch));
    }
    if ((attnMeta.position.shape.size() != 1 && attnMeta.position.shape.size() != 2) ||
        attnMeta.position.shape.back() < batchedTokens) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": position shape mismatch, expect 1D len or 2D cols >= " +
                                 std::to_string(batchedTokens));
    }
    // HYBRID_GDN/KDA: one main-KV slot table, family slots in blockTables[1..].
    // Other types: one slot table and one block table per blockSizes entry.
    const bool familySlots = IsHybridAttn(attnMeta.attnType);
    const size_t expectedSlotMappings = familySlots ? 1 : blockSizes.size();
    if (attnMeta.slotMapping.size() != expectedSlotMappings) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": slotMapping size mismatch, expect " +
                                 std::to_string(expectedSlotMappings) + " got " +
                                 std::to_string(attnMeta.slotMapping.size()));
    }
    if (familySlots) {
        if (attnMeta.blockTables.empty()) {
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                     ": blockTables must carry at least the main KV table");
        }
    } else if (attnMeta.blockTables.size() != blockSizes.size()) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": blockTables size mismatch, expect " +
                                 std::to_string(blockSizes.size()) + " got " +
                                 std::to_string(attnMeta.blockTables.size()));
    }
    for (size_t i = 0; i < attnMeta.slotMapping.size(); i++) {
        // CXA INDEXER_K / COMPRESS_KV are per-block caches (host-provided paged
        // block_table; write-path slots are not per-token), so relax the
        // per-token slot_mapping check for them.
        bool isPerBlockCache =
            (attnMeta.attnType == XMODEL_ATTN_CXA && (i == CXA_INDEXER_K || i == CXA_COMPRESS_KV));
        // An empty slot_mapping is a valid placeholder for an absent plane.
        if (attnMeta.slotMapping[i].shape.size() != 1 ||
            (attnMeta.slotMapping[i].shape[0] != 0 && !isPerBlockCache &&
             attnMeta.slotMapping[i].shape[0] < batchedTokens)) {
            throw std::runtime_error(
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                ": slotMapping shape mismatch, expect 1D len >= " + std::to_string(batchedTokens));
        }
    }
    for (size_t i = 0; i < attnMeta.blockTables.size(); i++) {
        const uint32_t minNumBlocks =
            (familySlots && i > 0) ? 1 : DIV_ROUND_UP(maxTotalLens, blockSizes[i]);
        const bool isPerBlockCache =
            (attnMeta.attnType == XMODEL_ATTN_CXA &&
             (i == CXA_INDEXER_K || i == CXA_COMPRESS_KV || i == CXA_STATE));
        // An empty block_table is a valid placeholder for absent planes.
        if (attnMeta.blockTables[i].shape.size() == 1 && attnMeta.blockTables[i].shape[0] == 0) {
            continue;
        }
        if (attnMeta.attnType == XMODEL_ATTN_CXA && i == CXA_COMPRESS_KV) {
            // block_tables[2] is the compress_kv pool's flat paged table from the ratio==4
            // layer (ratio==128 uses its own shape[1] in PrepareAttn); blocks =
            // DIV_ROUND_UP(maxTotalLens, ratio * compBs), compBs being tokens/block.
            uint32_t compBs = blockSizes[i];
            const uint32_t flatCompressRatio = 4;
            uint32_t compMaxBlocks = DIV_ROUND_UP(maxTotalLens, flatCompressRatio * compBs);
            if (attnMeta.blockTables[i].shape.size() != 2 ||
                attnMeta.blockTables[i].shape[0] < batch ||
                attnMeta.blockTables[i].shape[1] < compMaxBlocks) {
                throw std::runtime_error(
                    std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                    ": blockTables[COMPRESS_KV] shape mismatch, expect 2D [batch, >= " +
                    std::to_string(compMaxBlocks) + "]");
            }
        } else if (attnMeta.blockTables[i].shape.size() != 2 ||
                   attnMeta.blockTables[i].shape[0] < batch ||
                   (!isPerBlockCache && attnMeta.blockTables[i].shape[1] < minNumBlocks)) {
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                     ": blockTables shape mismatch, expect 2D [batch, >= " +
                                     std::to_string(minNumBlocks) + "]");
        }
    }
}

#ifdef XLITE_DEBUG_ON
// Verify v2 device tensors equal what v1's host-side algorithm would produce.
void XRuntime::VerifyAttnMetaV2(const XModelAttnMeta &attnMeta, std::vector<uint32_t> blockSizes)
{
    if (IsDummyRuntime()) {
        return;
    }
    const uint32_t batch = _batch;
    const uint32_t batchedTokens = this->batchedTokens;
    aclrtStream stream = this->stream;
    uint32_t rankId = this->rankId();
    const auto fail = [&](const char *field, uint32_t idx, uint64_t device, uint64_t expected,
                          int line) {
        std::stringstream ss;
        ss << std::string(__FILE__) << ":" << std::to_string(line)
           << ": VerifyAttnMetaV2: " << field << " mismatch (R" << rankId << ") idx=" << idx
           << " device=" << device << " expected=" << expected;
        throw std::runtime_error(ss.str());
    };

    // lens / cachedLens
    {
        std::vector<uint32_t> host(batch);
        size_t bytes = batch * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMemcpyAsync(host.data(), bytes, attnMeta.lens.ptr, bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        for (uint32_t i = 0; i < batch; i++) {
            if (host[i] != attnMeta.lensCpu[i]) {
                fail("lens", i, host[i], attnMeta.lensCpu[i], __LINE__);
            }
        }
    }
    {
        std::vector<uint32_t> host(batch);
        size_t bytes = batch * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMemcpyAsync(host.data(), bytes, attnMeta.cachedLens.ptr, bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        for (uint32_t i = 0; i < batch; i++) {
            if (host[i] != attnMeta.cachedLensCpu[i]) {
                fail("cachedLens", i, host[i], attnMeta.cachedLensCpu[i], __LINE__);
            }
        }
    }

    // queryStartLoc
    {
        const uint32_t qslLen = attnMeta.queryStartLoc.shape[0];
        const uint32_t nCheck = qslLen > batch + 1 ? batch + 1 : qslLen;
        std::vector<uint32_t> host(nCheck);
        size_t bytes = nCheck * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMemcpyAsync(host.data(), bytes, attnMeta.queryStartLoc.ptr, bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        uint32_t acc = 0;
        for (uint32_t i = 0; i < batch; i++) {
            if (host[i] != acc) {
                fail("queryStartLoc", i, host[i], acc, __LINE__);
            }
            acc += attnMeta.lensCpu[i];
        }
        if (nCheck > batch && host[batch] != acc) {
            fail("queryStartLoc", batch, host[batch], acc, __LINE__);
        }
    }

    // Per-cache layouts verify every table; family layouts only the main table.
    const bool familySlots = IsHybridAttn(attnMeta.attnType);
    const size_t nTableChecks = familySlots ? 1 : blockSizes.size();
    for (size_t t = 0; t < nTableChecks; ++t) {
        // Skip empty placeholder planes like the forward path does; a null-ptr
        // memcpy would throw.
        if (attnMeta.blockTables[t].shape.size() < 2 || attnMeta.blockTables[t].numel == 0) {
            continue;
        }
        const uint32_t tableBlocks = attnMeta.blockTables[t].shape[1];
        std::vector<uint32_t> blockTablesHost(batch * tableBlocks);
        size_t btBytes = blockTablesHost.size() * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMemcpyAsync(blockTablesHost.data(), btBytes, attnMeta.blockTables[t].ptr,
                                   btBytes, ACL_MEMCPY_DEVICE_TO_HOST, stream));

        std::vector<uint32_t> host(batchedTokens);
        size_t smBytes = batchedTokens * XDtypeBit(INT32) / 8;
        CHECK_ACL(aclrtMemcpyAsync(host.data(), smBytes, attnMeta.slotMapping[t].ptr, smBytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));

        uint32_t k = 0;
        for (uint32_t i = 0; i < batch; i++) {
            for (uint32_t j = 0; j < attnMeta.lensCpu[i]; j++) {
                uint32_t pos = attnMeta.cachedLensCpu[i] + j;
                uint32_t blockId = pos / blockSizes[t];
                uint32_t id = pos % blockSizes[t];
                uint32_t expect = blockTablesHost[i * tableBlocks + blockId] * blockSizes[t] + id;
                if (host[k] != expect) {
                    fail("slotMapping", k, host[k], expect, __LINE__);
                }
                k++;
            }
        }
    }

    // position
    {
        std::vector<uint64_t> host(batchedTokens);
        size_t bytes = batchedTokens * XDtypeBit(INT64) / 8;
        CHECK_ACL(aclrtMemcpyAsync(host.data(), bytes, attnMeta.position.ptr, bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        uint32_t k = 0;
        for (uint32_t i = 0; i < batch; i++) {
            for (uint32_t j = 0; j < attnMeta.lensCpu[i]; j++) {
                uint64_t expect = static_cast<uint64_t>(attnMeta.cachedLensCpu[i]) + j;
                if (host[k] != expect) {
                    fail("position", k, host[k], expect, __LINE__);
                }
                k++;
            }
        }
    }
}
#endif  // XLITE_DEBUG_ON

void XRuntime::PrepareHybridMetadata(const std::vector<uint32_t> &layerTypes,
                                     const XModelAttnMeta &attnMeta)
{
    _gdnConvIndices.clear();
    _gdnSsmIndices.clear();
    _gdnQueryStarts.clear();
    _gdnConvInitial.clear();
    _gdnSsmInitial.clear();
    if (!IsHybridAttn(attnMeta.attnType) || IsDummyRuntime()) {
        return;
    }
    const size_t batch = attnMeta.lensCpu.size();
    if (batch == 0 || batch != attnMeta.cachedLensCpu.size()) {
        throw std::runtime_error("hybrid forward requires resolved lens/cachedLens");
    }
    // Family slots: [0]=main KV, [1..1+nMambaTables)=mamba state indices; HYBRID_KDA with kpool
    // compression appends a tail-ring table. hasTail must stay in sync with model.cpp's hasTail
    // (indexKpoolCompress && indexKpool > 1): non-compressing configs pass no tail.
    const bool hasTail =
        attnMeta.attnType == XMODEL_ATTN_HYBRID_KDA && _indexKpoolCompress && _indexKpool > 1;
    const size_t minBlockTables = 2 + (hasTail ? 1 : 0);
    if (attnMeta.blockTables.size() < minBlockTables) {
        throw std::runtime_error(
            "hybrid forward requires family blockTables (main + mamba [+ tail])");
    }
    const size_t nMambaTables = attnMeta.blockTables.size() - 1 - (hasTail ? 1 : 0);
    if (nMambaTables == 0) {
        throw std::runtime_error("hybrid forward requires at least one mamba state table");
    }
    // Widened mamba state descriptors [rows >= batch, C] int32: C==1 live-page table; C>=5 MTP
    // (col 0 read page, cols 1..C-4 snapshot writes, col C-3 conv live, cols C-2/C-1 conv
    // readRow/writeRows). C in {2,3,4} cannot address a snapshot column beside the conv page.
    for (size_t g = 0; g < nMambaTables; ++g) {
        const XTensor &tbl = attnMeta.blockTables[1 + g];
        const size_t cols = tbl.shape.size() == 2 ? tbl.shape[1] : 0;
        if (tbl.dtype != INT32 || tbl.shape.size() != 2 || tbl.shape[0] < batch ||
            tbl.ptr == nullptr || cols > UINT32_MAX || tbl.stride.size() != 2 ||
            tbl.stride[1] != 1 || tbl.stride[0] != cols || (cols != 1 && cols < 5)) {
            throw std::runtime_error(
                std::string("hybrid forward requires blockTables[") + std::to_string(1 + g) +
                "] mamba state descriptors [batch, C] int32, C == 1 (non-speculative) or "
                "C >= 5 (MTP: read page + C-4 snapshot columns + conv page + "
                "conv readRow/writeRows), contiguous rows");
        }
    }
    if (attnMeta.queryStartLoc.dtype != INT32 || attnMeta.queryStartLoc.shape.size() != 1 ||
        attnMeta.queryStartLoc.shape[0] < batch + 1 || attnMeta.queryStartLoc.ptr == nullptr) {
        throw std::runtime_error(
            "hybrid forward requires queryStartLoc [batch+1] int32 (0-prefixed)");
    }
    if (attnMeta.cachedLens.dtype != INT32 || attnMeta.cachedLens.shape.size() != 1 ||
        attnMeta.cachedLens.shape[0] < batch || attnMeta.cachedLens.ptr == nullptr) {
        throw std::runtime_error("hybrid forward requires cachedLens [batch] int32");
    }
    // Kernels resolve the columns themselves; pass each widened [batch, C] table intact.
    size_t linearPos = 0;
    for (size_t i = 0; i < layerTypes.size(); ++i) {
        if (layerTypes[i] == XMODEL_LAYER_ATTN_FULL) {
            _gdnConvIndices.emplace_back();
            _gdnSsmIndices.emplace_back();
            _gdnQueryStarts.emplace_back();
            _gdnConvInitial.emplace_back();
            _gdnSsmInitial.emplace_back();
            continue;
        }
        _gdnConvIndices.push_back(attnMeta.blockTables[1 + linearPos % nMambaTables]);
        _gdnSsmIndices.push_back(attnMeta.blockTables[1 + linearPos % nMambaTables]);
        _gdnQueryStarts.push_back(attnMeta.queryStartLoc);
        _gdnConvInitial.push_back(attnMeta.cachedLens);
        _gdnSsmInitial.push_back(attnMeta.cachedLens);
        ++linearPos;
    }
}

void XRuntime::PrepareAttn(XModelAttnMeta &attnMeta, uint64_t maxBatchedTokens, uint64_t maxBatch,
                           uint64_t maxSeqLen, uint32_t nHeads, uint32_t nKVHeads,
                           std::vector<uint32_t> blockSizes, uint32_t hiddenSize,
                           uint32_t nRoutedExperts, uint32_t defDpSize, int inputDtype,
                           int weightsDtype, uint32_t indexTopK,
                           const std::vector<uint32_t> &layerTypes,
                           const std::vector<uint32_t> &compressRatios, uint32_t indexKpool,
                           bool indexKpoolCompress, uint32_t candidateTopkBlocks, bool enableDsaCp)
{
    if (!_attnInitialized) {
        InitAttn(attnMeta, maxBatchedTokens, maxBatch, maxSeqLen, blockSizes, indexTopK,
                 compressRatios, indexKpool, indexKpoolCompress, candidateTopkBlocks);
        bool agInGraph = defDpSize > 1 && AllGatherInGraphActive(DP);
        bool rsInGraph = defDpSize > 1 && ReduceScatterInGraphActive(DP);
        bool arInGraph = _tpSize > 1 && AllReduceSumInGraphActive(TP);
        if ((defDpSize > 1 && (agInGraph || rsInGraph)) || arInGraph) {
            PrepareCommBuffers(maxBatch, hiddenSize, nRoutedExperts, defDpSize, inputDtype,
                               weightsDtype);
            if (agInGraph && maxBatch > 0 && _agPerTokenBytes != 0) {
                int hcclDtypeInt = static_cast<int>(XDtype2HcclDtype(INT8));
                _agGraphs.assign(maxBatch + 1, GraphCaptureEntry{});  // index 0 unused, 1..maxBatch
                for (uint32_t m = 1; m <= static_cast<uint32_t>(maxBatch); m++) {
                    CaptureHcclAllGather(_agSendBuf.ptr, _agRecvBuf.ptr, m, hcclDtypeInt, DP);
                }
            }
            if (rsInGraph && maxBatch > 0 && hiddenSize > 0) {
                int rsHcclDtype =
                    static_cast<int>(XDtype2HcclDtype(static_cast<enum XDtype>(inputDtype)));
                _rsGraphs.assign(maxBatch + 1, GraphCaptureEntry{});  // index 0 unused, 1..maxBatch
                for (uint32_t m = 1; m <= static_cast<uint32_t>(maxBatch); m++) {
                    CaptureHcclReduceScatter(_rsSendBuf.ptr, _rsRecvBuf.ptr, m, rsHcclDtype, DP);
                }
            }
            if (arInGraph && maxBatch > 0 && hiddenSize > 0 && _arPerTokenBytes != 0) {
                int arHcclDtype =
                    static_cast<int>(XDtype2HcclDtype(static_cast<enum XDtype>(inputDtype)));
                _arGraphs.assign(maxBatch + 1, GraphCaptureEntry{});  // index 0 unused, 1..maxBatch
                for (uint32_t m = 1; m <= static_cast<uint32_t>(maxBatch); m++) {
                    CaptureHcclAllReduce(_arBuf.ptr, _arBuf.ptr, m, arHcclDtype, TP);
                }
            }
        }
        _attnInitialized = true;
    }
    uint32_t batch = attnMeta.lensCpu.size();
    std::vector<uint32_t> lens(batch);
    std::vector<uint32_t> cachedLens(batch);
    std::vector<uint32_t> queryStartLoc(batch);
    std::vector<uint32_t> totalLens(batch);
    std::vector<uint32_t> slotMapping, blockTables;
    std::vector<uint64_t> position;
    uint32_t queryStart, blockId, id, k;
    size_t size;

    if (batch == 0) {
        throw std::runtime_error(std::string(__func__) + ":" + std::to_string(__LINE__) +
                                 ": invalid batchSize: " + std::to_string(batch));
    }

    if (attnMeta.attnType == XMODEL_ATTN_CXA && blockSizes.size() < CXA_SWA_KV + 1) {
        throw std::runtime_error(
            std::string(__func__) + ":" + std::to_string(__LINE__) +
            ": invalid blockSizes for CXA, expect size >= " + std::to_string(CXA_SWA_KV + 1));
    }

    batchedTokens = 0;
    dsaPerLayerTopk = nullptr;
    _maxTotalLens = 0;
    _maxQueryLen = 0;
    _maxCachedLen = 0;
    _batch = batch;
    queryStart = 0;
    bool allCached = true;
    bool anyMultiToken = false;
    for (uint32_t i = 0; i < batch; i++) {
        lens[i] = attnMeta.lensCpu[i];
        cachedLens[i] = attnMeta.cachedLensCpu[i];
        totalLens[i] = lens[i] + cachedLens[i];
        queryStartLoc[i] = queryStart;
        queryStart += lens[i];
        _maxTotalLens = totalLens[i] > _maxTotalLens ? totalLens[i] : _maxTotalLens;
        _maxQueryLen = lens[i] > _maxQueryLen ? lens[i] : _maxQueryLen;
        _maxCachedLen = cachedLens[i] > _maxCachedLen ? cachedLens[i] : _maxCachedLen;
        batchedTokens += lens[i];
        if (cachedLens[i] == 0) {
            allCached = false;
        }
        if (lens[i] != 1) {
            anyMultiToken = true;
        }
    }
    _hostLens = lens;
    // Decode only when every request has cache and this step is a single token.
    _linearDecodeStep = allCached && !anyMultiToken && batch > 0;
    _cachedLensHost = cachedLens;

    _indexerQueryRowBounds.clear();
    _indexerKpoolShardPlan = IndexerKpoolShardPlan{};
    const uint32_t tpRanks = _tpSize;
    // Replicated-path fallback: every query row is projected/scored locally.
    // Sharding below replaces this with the rank's balanced slice when enabled.
    if (tpRanks == 0) {
        throw std::invalid_argument("PrepareAttn requires a positive TP size");
    }
    _indexerKpoolShardPlan.rank = _rankId % tpRanks;
    _indexerKpoolShardPlan.queryBegin = 0;
    _indexerKpoolShardPlan.queryEnd = batchedTokens;
    _indexerKpoolShardPlan.queryRows = batchedTokens;
    _indexerKpoolShardPlan.capacity = batchedTokens;
    const bool hasIndexerTail = indexKpoolCompress && indexKpool > 1;
    const bool pureTpIndexer = defDpSize == 1 && !enableDsaCp && tpRanks > 1 && tpRanks <= 8 &&
                               indexKpool == 4 && indexTopK == 2048;
    if (XRuntime::IndexerTpShardEnabled() && pureTpIndexer && hasIndexerTail) {
        if (IsDummyRuntime()) {
            // Reserve the future long-context exchange in the allocator dry run.
            if (batchedTokens >= 1024ull * tpRanks) {
                uint32_t cap =
                    std::min(batchedTokens, 2 * ((batchedTokens + tpRanks - 1) / tpRanks));
                auto &send = GetTensor({cap, 512}, INT32, DBG_LOC);
                auto &gathered = GetTensor({cap * tpRanks, 512}, INT32, DBG_LOC);
                PutTensor(gathered);
                PutTensor(send);
            }
        } else if (!_linearDecodeStep && _maxTotalLens > indexTopK) {
            _indexerQueryRowBounds = PlanIndexerQueryRows(lens, cachedLens, tpRanks, indexKpool);
        }
    }
    if (_indexerQueryRowBounds.size() == tpRanks + 1 &&
        _indexerQueryRowBounds.back() == batchedTokens) {
        auto &plan = _indexerKpoolShardPlan;
        plan.shardQueries = true;
        plan.queryBegin = _indexerQueryRowBounds[plan.rank];
        plan.queryEnd = _indexerQueryRowBounds[plan.rank + 1];
        plan.queryRows = plan.queryEnd - plan.queryBegin;
        plan.capacity = plan.queryRows;
        for (uint32_t r = 0; r < tpRanks; ++r) {
            plan.capacity =
                std::max(plan.capacity, _indexerQueryRowBounds[r + 1] - _indexerQueryRowBounds[r]);
        }
    }

    // Large-prefill fused-vs-flash verdict for the family gate (ForwardAttnMLAV2
    // reads _fusedPays). The walk inputs are per-entry (GatherMlaLargePrefillWalkMax):
    // the batch maxima would pair a decoder's cached with a chunker's query in mixed
    // decode+chunk steps and over-fuse chunks whose real walk is tiny. mixedStep: a
    // decode entry (q <= SMALL_PREFILL, cached > 0) co-batched with a chunk changes
    // the fused-route economics -- the step serves the decode entries too, and the
    // on-line A/B measured the fused route slower than flash across the chunk-3/4
    // walk band; mixed steps use the part's mixed ratio (910B4: 200) while pure
    // large-prefill steps keep the offline anchor (910B4: 78). topkWidth mirrors
    // ForwardAttnMLAV2's consumed value (_dsaTopkWidth, a model-level constant set
    // during pool shaping); the verdict is only consulted when the per-layer topk
    // rows exist, so models without an indexer (indexTopK == 0) never read it.
    // nLocalHeads = nHeads / tpSize: the runtime's TP is the model's defTpSize (the
    // caller passes _c.nHeads and builds this runtime with _c.defTpSize).
    _fusedPays = false;
    if (indexTopK > 0) {
        bool mixedStep = false;
        for (uint32_t i = 0; i < batch; i++) {
            if (lens[i] <= XLITE_SMALL_PREFILL_THRESHOLD && cachedLens[i] > 0) {
                mixedStep = true;
                break;
            }
        }
        const auto [walkQuery, walkCached] =
            GatherMlaLargePrefillWalkMax(lens, cachedLens, batch, XLITE_SMALL_PREFILL_THRESHOLD);
        _fusedPays = GatherMlaLargePrefillFusedPays(socName, walkQuery, walkCached, _dsaTopkWidth,
                                                    nHeads / tpRanks, mixedStep);
#ifdef XLITE_DEBUG_ON
        if (walkQuery > 0) {
            XDebugStream s(_rankId, "PrepareAttn");
            s << "large-prefill verdict: mixedStep=" << mixedStep << " walkQuery=" << walkQuery
              << " walkCached=" << walkCached << " fusedPays=" << _fusedPays;
        }
#endif
    }

    if (batchedTokens == 0 || batchedTokens > maxBatchedTokens) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                 ": invalid attnMeta batched tokens(" +
                                 std::to_string(batchedTokens) + ") > maxBatchedTokens(" +
                                 std::to_string(maxBatchedTokens) + ")");
    }

    if (IsDummyRuntime() || _maxTotalLens <= MAX_KV_TILE_SIZE) {
        _tileSizeOfCachedKV = MAX_KV_TILE_SIZE;
    } else {
        uint32_t localHeads = std::max(nHeads / tpRanks, static_cast<uint32_t>(1));
        uint32_t localKvHeads = std::max(nKVHeads / tpRanks, static_cast<uint32_t>(1));
        _tileSizeOfCachedKV = GetTileSizeOfCachedKV(
            cachedLens, lens, localHeads / localKvHeads, localKvHeads,
            attnMeta.attnType == XMODEL_ATTN_CXA ? blockSizes[CXA_COMPRESS_KV] : blockSizes[0],
            aicNum);
    }

    // indexer_topk query-tile length and partitioning mode, decided once per forward from host
    // lens. Block-space KV (CXA indexer layers and HYBRID_KDA kpool, compress_ratio==4) counts
    // topK in blocks; the tile feeds the kv-split sparse-tile count.
    bool kdaBlockSpaceKv =
        attnMeta.attnType == XMODEL_ATTN_HYBRID_KDA && indexKpoolCompress && indexKpool > 1;
    bool blockSpaceKv = attnMeta.attnType == XMODEL_ATTN_CXA || kdaBlockSpaceKv;
    uint32_t indexerRatio = blockSpaceKv ? 4 : 1;
    uint32_t indexerTopK = kdaBlockSpaceKv ? DIV_ROUND_UP(indexTopK, indexKpool) : indexTopK;
    _indexerQTile = PickIndexerQTile(_cachedLensHost, _hostLens, indexerTopK, indexerRatio);
    _indexerKvSplit = PickIndexerKvSplit(_cachedLensHost, _hostLens, aicNum, indexerTopK,
                                         indexerRatio, _indexerQTile);

    size = batch * XDtypeBit(INT32) / 8;

    if (attnMeta.version != 2 && IsHybridAttn(attnMeta.attnType)) {
        throw std::runtime_error("hybrid attention requires V2 metadata");
    }

    switch (attnMeta.version) {
        case 0:
        case 1: {
            uint32_t maxNumBlocks = DIV_ROUND_UP(_maxTotalLens, blockSizes[0]);
            CHECK_ACL(aclrtMemcpyAsync(_lens.ptr, size, lens.data(), size,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
            CHECK_ACL(aclrtMemcpyAsync(_cachedLens.ptr, size, cachedLens.data(), size,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
            CHECK_ACL(aclrtMemcpyAsync(_queryStartLoc.ptr, size, queryStartLoc.data(), size,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
            _attnLens = _lens;
            _attnCachedLens = _cachedLens;
            _attnQueryStartLoc = _queryStartLoc;
            // v0/1 is non-CXA: clear so a prior v2 forward's groups don't leak in.
            _distinctCompressRatios.clear();

            position.resize(batchedTokens);
            slotMapping.resize(batchedTokens);
            k = 0;
            if (attnMeta.blockTablesCpu.size() < batch) {
                throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                         ": invalid blocktable(" +
                                         std::to_string(attnMeta.blockTablesCpu.size()) + ")");
            }
            for (uint32_t i = 0; i < batch; i++) {
                if (attnMeta.blockTablesCpu[i].size() < DIV_ROUND_UP(totalLens[i], blockSizes[0])) {
                    throw std::runtime_error(
                        std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                        ": block table too small (" +
                        std::to_string(attnMeta.blockTablesCpu[i].size()) + " < " +
                        std::to_string(DIV_ROUND_UP(totalLens[i], blockSizes[0])) + ")");
                }
                for (uint32_t j = 0; j < lens[i]; j++) {
                    position[k] = cachedLens[i] + j;
                    blockId = position[k] / blockSizes[0];
                    id = position[k] % blockSizes[0];
                    slotMapping[k++] = attnMeta.blockTablesCpu[i][blockId] * blockSizes[0] + id;
                }
            }
            size = batchedTokens * XDtypeBit(INT32) / 8;
            CHECK_ACL(aclrtMemcpyAsync(_slotMapping.ptr, size, slotMapping.data(), size,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
            _attnSlotMapping = {_slotMapping};

            blockTables.resize(batch * maxNumBlocks);
            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < DIV_ROUND_UP(totalLens[i], blockSizes[0]); j++) {
                    blockTables[i * maxNumBlocks + j] = attnMeta.blockTablesCpu[i][j];
                }
            }
            size = batch * maxNumBlocks * XDtypeBit(INT32) / 8;
            CHECK_ACL(aclrtMemcpyAsync(_blockTables.ptr, size, blockTables.data(), size,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
            _attnBlockTables = {_blockTables};
            _attnBlockTables[0].View({batch, maxNumBlocks});
            if (attnMeta.version == 0) {
                size = batchedTokens * XDtypeBit(INT64) / 8;
                CHECK_ACL(aclrtMemcpyAsync(_position.ptr, size, position.data(), size,
                                           ACL_MEMCPY_HOST_TO_DEVICE, stream));
                _attnPosition = _position;
            } else {
                _attnPosition = attnMeta.position;
            }
            break;
        }
        case 2: {
            // Version 2: lens / cachedLens / queryStartLoc / slotMapping / blockTables are
            // pre-built on the Python side as device tensors; shape-check and alias (zero copy).
            CheckAttnMetaV2(attnMeta, batch, batchedTokens, blockSizes, _maxTotalLens);
#ifdef XLITE_DEBUG_ON
            VerifyAttnMetaV2(attnMeta, blockSizes);
#endif
            _attnLens = attnMeta.lens;
            _attnCachedLens = attnMeta.cachedLens;
            _attnQueryStartLoc = attnMeta.queryStartLoc;
            _attnSlotMapping = attnMeta.slotMapping;
            _attnBlockTables = attnMeta.blockTables;
            const size_t nKvTables = IsHybridAttn(attnMeta.attnType) ? 1 : _attnBlockTables.size();
            for (size_t i = 0; i < nKvTables; i++) {
                // Empty placeholder = absent plane; skip the SliceView, which
                // would throw on a rank-1 tensor.
                if (_attnBlockTables[i].shape.size() < 2 || _attnBlockTables[i].numel == 0) {
                    continue;
                }
                _attnBlockTables[i].SliceView(0, DIV_ROUND_UP(_maxTotalLens, blockSizes[i]), 1);
            }
            _attnPosition = attnMeta.position;
            PrepareHybridMetadata(layerTypes, attnMeta);
            _attnBlockTablesPerLayer = attnMeta.blockTablesPerLayer;
            _attnSlotMappingPerLayer = attnMeta.slotMappingPerLayer;
            // Per-ratio compressor positions: rope pos of block j = (cl/r + j) * r,
            // pure lens arithmetic (no block table). View + H2D each group's owning
            // buffer to this step's nTotalBlocks.
            for (size_t g = 0; g < _compressorPosBufs.size(); g++) {
                uint32_t r = _distinctCompressRatios[g];
                uint32_t nTotalBlocks = 0;
                std::vector<int64_t> posHost;
                if (!IsDummyRuntime()) {
                    posHost.reserve(batch);
                    for (uint32_t b = 0; b < batch; b++) {
                        uint32_t cl = attnMeta.cachedLensCpu[b];
                        uint32_t nB = ((cl + attnMeta.lensCpu[b]) / r) - (cl / r);
                        for (uint32_t j = 0; j < nB; j++) {
                            posHost.push_back(static_cast<int64_t>((cl / r + j) * r));
                        }
                        nTotalBlocks += nB;
                    }
                } else {
                    for (uint32_t b = 0; b < batch; b++) {
                        uint32_t cl = attnMeta.cachedLensCpu[b];
                        nTotalBlocks += ((cl + attnMeta.lensCpu[b]) / r) - (cl / r);
                    }
                }
                // Explicit vector form: View({n}) binds the View(size_t, dim=0)
                // overload and inflates numel.
                _compressorPosBufs[g].View(std::vector<size_t>{static_cast<size_t>(nTotalBlocks)});
                if (!IsDummyRuntime() && nTotalBlocks > 0) {
                    size_t sz = static_cast<size_t>(nTotalBlocks) * XDtypeBit(INT64) / 8;
                    CHECK_ACL(aclrtMemcpyAsync(_compressorPosBufs[g].ptr, sz, posHost.data(), sz,
                                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
                }
            }

            // C++-derived FLAT compressor slots replace the python
            // aclnnCompressorMetadata feed. Gate is data-driven: a compress/indexer row whose
            // python slot entry arrived EMPTY while its block table is present is a source row to
            // derive (V4 feeds the rows its ops consume; those arrive non-empty and are skipped —
            // V4's gated indexer rows may still trigger an unconsumed derivation).
            // Layers sharing a source alias one python row, so dedup on
            // (bt ptr, ratio, storageBs) keeps one kernel launch per distinct
            // source plane; every layer of the source then views the same buffer.
            if (attnMeta.attnType == XMODEL_ATTN_CXA && !IsDummyRuntime()) {
                // InitAttn allocates 2 buffers per slot-mapping row; with fewer, python's
                // empty rows would silently stay unfilled and the ops would read empty
                // slot tensors — fail loud instead.
                if (_compressorSlotBufs.size() < _attnSlotMappingPerLayer.size() * 2) {
                    throw std::runtime_error(
                        std::string(__func__) + ": compressor-slot buffers (" +
                        std::to_string(_compressorSlotBufs.size()) + ") < slot-mapping rows*2 (" +
                        std::to_string(_attnSlotMappingPerLayer.size() * 2) + ")");
                }
                std::vector<std::pair<std::tuple<const void *, uint32_t, uint32_t>, size_t>>
                    derived;
                const size_t nRows =
                    std::min(_attnSlotMappingPerLayer.size(), compressRatios.size());
                for (size_t row = 0; row < nRows; row++) {
                    const uint32_t r = compressRatios[row];
                    if (r == 0) {
                        continue;
                    }
                    for (size_t planeIdx = 0; planeIdx < 2; planeIdx++) {
                        const uint32_t plane = planeIdx == 0
                                                   ? static_cast<uint32_t>(CXA_INDEXER_K)
                                                   : static_cast<uint32_t>(CXA_COMPRESS_KV);
                        // Short row without this plane: skip, mirroring LayerPlane's
                        // tolerance (indexing [plane] on a short row would be UB).
                        if (plane >= _attnBlockTablesPerLayer[row].size() ||
                            plane >= _attnSlotMappingPerLayer[row].size()) {
                            continue;
                        }
                        // Buffer index is (row, plane): its InitAttn cap is sized for THIS
                        // row's ratio. A derived.size() counter drifts off that row-major
                        // grid whenever one plane of an earlier row is python-fed and the
                        // other derives, landing on a smaller-cap buffer.
                        const size_t idx = row * 2 + planeIdx;
                        XTensor &btT = _attnBlockTablesPerLayer[row][plane];
                        XTensor &smT = _attnSlotMappingPerLayer[row][plane];
                        if (btT.ptr == nullptr || btT.numel == 0 || btT.shape.size() < 2 ||
                            smT.numel != 0) {
                            continue;
                        }
                        if (btT.shape[0] < batch) {
                            throw std::runtime_error(std::string(__func__) +
                                                     ": derived-slot block table rows (" +
                                                     std::to_string(btT.shape[0]) + ") < batch (" +
                                                     std::to_string(batch) + ")");
                        }
                        // python _cxa_plane_slot_args parity: blockSizes[plane] // ratio.
                        const uint32_t storageBs = blockSizes[plane] / r;
                        const auto key = std::make_tuple(btT.ptr, r, storageBs);
                        size_t hit = derived.size();
                        for (size_t i = 0; i < derived.size(); i++) {
                            if (derived[i].first == key) {
                                hit = i;
                                break;
                            }
                        }
                        if (hit != derived.size()) {
                            // Same key implies same ratio, so the earlier row's buffer
                            // has the same cap as this row's would.
                            smT = _compressorSlotBufs[derived[hit].second];
                            continue;
                        }
                        uint32_t nTotalBlocks = 0;
                        for (uint32_t b = 0; b < batch; b++) {
                            const uint32_t cl = attnMeta.cachedLensCpu[b];
                            nTotalBlocks += ((cl + attnMeta.lensCpu[b]) / r) - (cl / r);
                        }
                        // Explicit vector form: View({n}) binds the View(size_t, dim=0)
                        // overload and inflates numel.
                        _compressorSlotBufs[idx].View(
                            std::vector<size_t>{static_cast<size_t>(nTotalBlocks)});
                        if (nTotalBlocks > 0) {
                            CHECK_ACL(aclrtlaunch_compressor_slot_int32(
                                aivNum, stream, btT.ptr, static_cast<uint32_t>(btT.stride[0]),
                                attnMeta.cachedLens.ptr, attnMeta.lens.ptr,
                                _compressorSlotBufs[idx].ptr, batch, r, storageBs));
                        }
                        derived.emplace_back(key, idx);
                        smT = _compressorSlotBufs[idx];
                    }
                }
            }
            break;
        }
        default:
            throw std::runtime_error(
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                ": invalid attnMeta version: " + std::to_string(attnMeta.version));
    }
}

void XRuntime::Synchronize(void)
{
    CHECK_ACL(aclrtSynchronizeStream(stream));
}

void XRuntime::EventWaitCurrStream(aclrtStream currStream)
{
    aclrtEvent ev = _inEvents[0];
    CHECK_ACL(aclrtRecordEvent(ev, currStream));
    CHECK_ACL(aclrtStreamWaitEvent(stream, ev));
    CHECK_ACL(aclrtResetEvent(ev, stream));
}

void XRuntime::EventRecordCurrStream(aclrtStream currStream)
{
    aclrtEvent ev = _inEvents[0];
    CHECK_ACL(aclrtRecordEvent(ev, stream));
    CHECK_ACL(aclrtStreamWaitEvent(currStream, ev));
    CHECK_ACL(aclrtResetEvent(ev, currStream));
}

// ---- forward-thread async split (see runtime.h for the rationale) ----

// Event/notify slots are single-use; block until a slot's prior task completed
// (at most XLITE_FWD_POOL_SIZE tasks in flight). Caller ordering contract is
// single-threaded, same caller stream, sequential submit.
uint64_t XRuntime::AllocFwdSeq()
{
    std::unique_lock<std::mutex> lk(_fwdMtx);
    _fwdSlotFree.wait(lk, [this] { return !_fwdAccepting || _fwdInFlight < XLITE_FWD_POOL_SIZE; });
    if (!_fwdAccepting) {
        throw std::runtime_error(std::string(__func__) +
                                 ": runtime is shutting down; forward task rejected");
    }
    _fwdInFlight++;
    return _fwdSeq.fetch_add(1, std::memory_order_relaxed);
}

// Caller thread: return a slot whose task never reached the forward thread.
void XRuntime::ReleaseFwdSlot(uint64_t seq)
{
    std::scoped_lock lk(_fwdMtx);
    _fwdInFlight--;
    if (_fwdCallerStream != nullptr) {
        (void)aclrtResetEvent(_inEvents[seq % XLITE_FWD_POOL_SIZE], _fwdCallerStream);
    }
    _fwdSlotFree.notify_one();
}

// Caller thread: reserve a slot and queue its input-done event + output wait on currStream.
void XRuntime::AcquireFwdSlot(aclrtStream currStream, uint64_t &seq)
{
    seq = AllocFwdSeq();
    {
        std::scoped_lock lk(_fwdMtx);
        _fwdCallerStream = currStream;
    }
    try {
        RecordInputEvent(currStream, seq);
        WaitOutputEvent(currStream, seq);
    } catch (...) {
        ReleaseFwdSlot(seq);
        throw;
    }
}

// Caller thread, at SubmitForward: record the slot's input-done event on currStream.
void XRuntime::RecordInputEvent(aclrtStream currStream, uint64_t seq)
{
    CHECK_ACL(aclrtRecordEvent(_inEvents[seq % XLITE_FWD_POOL_SIZE], currStream));
}

// Forward thread, before Forward*: wait for the slot's event (currStream finished
// writing the input), then reset it on rt.stream so the slot reuses cleanly.
void XRuntime::WaitInputEvent(uint64_t seq)
{
    aclrtEvent ev = _inEvents[seq % XLITE_FWD_POOL_SIZE];
    CHECK_ACL(aclrtStreamWaitEvent(stream, ev));
    CHECK_ACL(aclrtResetEvent(ev, stream));
}

// Forward thread, after Forward*: signal the slot's notify. A notify (not RecordEvent)
// because the caller must wait before this record exists — wait-before-signal.
void XRuntime::RecordOutputEvent(uint64_t seq)
{
    CHECK_ACL(aclrtRecordNotify(_outNotifies[seq % XLITE_FWD_POOL_SIZE], stream));
}

// Caller thread, at SubmitForward: queue a wait on currStream for the slot's notify. The
// wait-before-signal order means the wait must be queued BEFORE submit, so the forward thread
// cannot signal before the wait is pending.
void XRuntime::WaitOutputEvent(aclrtStream currStream, uint64_t seq)
{
    CHECK_ACL(aclrtWaitAndResetNotify(_outNotifies[seq % XLITE_FWD_POOL_SIZE], currStream, 0));
}

void XRuntime::ForwardThreadMain()
{
    CHECK_ACL(aclrtSetDevice(_devid));
    SetCurrentContext();
    // Subscribe this thread to rt.stream so HCCL host callbacks land here and get drained; ACL
    // routes a stream's callbacks to its creating/subscribing thread. Without this, forward-thread
    // HCCL collectives enqueue callbacks no thread drains and hang.
    _fwdSubscribed =
        (aclrtSubscribeReport(static_cast<uint64_t>(syscall(SYS_gettid)), stream) == XLITE_ACL_OK);
    ForwardThreadLoop();
    if (_fwdSubscribed) {
        (void)aclrtUnSubscribeReport(static_cast<uint64_t>(syscall(SYS_gettid)), stream);
        _fwdSubscribed = false;
    }
}

void XRuntime::StartForwardThread()
{
    _fwdThread = std::thread(&XRuntime::ForwardThreadMain, this);
}

// Best-effort description of a captured exception. Used by the forward thread and
// by teardown, neither of which may propagate exceptions.
static std::string DescribeException(const std::exception_ptr &ep)
{
    if (!ep) {
        return "(none)";
    }
    try {
        std::rethrow_exception(ep);
    } catch (const std::exception &e) {
        return e.what();
    } catch (...) {
        return "(non-standard exception)";
    }
}

void XRuntime::ForwardThreadLoop()
{
    for (;;) {
        ForwardTask task;
        {
            std::unique_lock<std::mutex> lk(_fwdMtx);
            _fwdHasWork.wait(lk, [this] { return _fwdState != FWD_IDLE; });
            if (_fwdState == FWD_STOP) {
                return;
            }
            task = std::move(_fwdQueue.front());
            _fwdQueue.pop();
        }
        try {
            WaitInputEvent(task.seq);
            _fwdHandlers[task.kind](*this, task);
            RecordOutputEvent(task.seq);
        } catch (...) {
            (void)fprintf(stderr, "XFWD rank=%u fwd-thread exception\n", rankId());
            // The caller queued a wait on this slot's notify before submitting
            // (wait-before-signal). Signal completion even on failure, otherwise that
            // stream blocks forever and the error never surfaces.
            try {
                RecordOutputEvent(task.seq);
            } catch (...) {
                std::cerr << "XRuntime: failed to signal completion for forward task " << task.seq
                          << std::endl;
            }
            std::scoped_lock lk(_fwdMtx);
            if (!_fwdEx) {
                // Keep the first failure: later tasks often fail for a derived reason.
                _fwdEx = std::current_exception();
            }
            // Surface the failure now; the host would otherwise deadlock on
            // the post-forward Synchronize().
            try {
                std::rethrow_exception(_fwdEx);
            } catch (const std::exception &e) {
                (void)fprintf(stderr, "xlite forward thread rank=%u (seq=%" PRIu64 "): %s\n",
                              rankId(), task.seq, e.what());
            } catch (...) {
                (void)fprintf(stderr,
                              "xlite forward thread rank=%u (seq=%" PRIu64 "): unknown exception\n",
                              rankId(), task.seq);
            }
            (void)fflush(stderr);
        }
        {
            std::scoped_lock lk(_fwdMtx);
            _fwdInFlight--;
            _fwdSlotFree.notify_one();
            if (_fwdState != FWD_STOP && _fwdQueue.empty()) {
                _fwdState = FWD_IDLE;
                _fwdDrained.notify_all();
            }
        }
    }
}

void XRuntime::RegisterForwardTaskHandler(ForwardTask::Kind kind, ForwardTaskHandler handler)
{
    _fwdHandlers[static_cast<size_t>(kind)] = std::move(handler);
}

bool XRuntime::ForwardTaskHandlersReady() const
{
    return std::all_of(_fwdHandlers.begin(), _fwdHandlers.end(),
                       [](const auto &h) { return static_cast<bool>(h); });
}

void XRuntime::SubmitForward(ForwardTask &&task)
{
    std::scoped_lock lk(_fwdMtx);
    auto releaseSlot = [this](uint64_t seq) {
        _fwdInFlight--;
        if (_fwdCallerStream != nullptr) {
            (void)aclrtResetEvent(_inEvents[seq % XLITE_FWD_POOL_SIZE], _fwdCallerStream);
        }
        _fwdSlotFree.notify_all();
    };
    auto backfillCompletion = [this](uint64_t seq) {
        try {
            RecordOutputEvent(seq);
        } catch (...) {
            std::cerr << "XRuntime: failed to signal completion for rejected task " << seq
                      << std::endl;
        }
    };
    // Propagate any exception captured by the forward thread on a prior task before queuing
    // the next one — otherwise the error is silently swallowed and later tasks run on a
    // corrupted state.
    if (_fwdEx) {
        auto e = _fwdEx;
        _fwdEx = nullptr;
        backfillCompletion(task.seq);
        releaseSlot(task.seq);
        std::rethrow_exception(e);
    }
    if (!_fwdAccepting) {
        backfillCompletion(task.seq);
        releaseSlot(task.seq);
        throw std::runtime_error(std::string(__func__) +
                                 ": runtime is shutting down; forward task rejected");
    }
    _fwdQueue.push(std::move(task));
    _fwdState = FWD_RUNNING;
    _fwdHasWork.notify_one();
}

void XRuntime::StopForwardThread()
{
    if (!_fwdThread.joinable()) {
        return;
    }
    {
        std::unique_lock<std::mutex> lk(_fwdMtx);
        _fwdAccepting = false;
        // Wake callers blocked in AllocFwdSeq so they reject on shutdown.
        _fwdSlotFree.notify_all();
        // Drain what is already queued. Every queued task has a caller waiting on its
        // output notify, so dropping it would leave that stream blocked forever.
        constexpr auto kDrainTimeout = std::chrono::seconds(10);
        if (!_fwdDrained.wait_for(lk, kDrainTimeout, [this]() -> bool {
                return _fwdQueue.empty() && _fwdState == FWD_IDLE;
            })) {
            std::cerr << "XRuntime: forward thread did not drain within " << kDrainTimeout.count()
                      << "s; a queued task may be left without a completion signal" << std::endl;
        }
        _fwdState = FWD_STOP;
        if (_fwdEx) {
            // Cannot rethrow from a destructor (would terminate); report and clear.
            std::cerr << "XRuntime: forward thread had an uncaught exception: "
                      << DescribeException(_fwdEx) << std::endl;
            _fwdEx = nullptr;
        }
    }
    _fwdHasWork.notify_all();
    _fwdThread.join();
}

static inline HcclComm HcclCommFor(XRuntime &rt, enum commType type)
{
    switch (type) {
        case TP:
            return rt._tpComm;
        case DP:
            return rt._dpComm;
        case EP:
            return rt._epComm;
        default:
            return nullptr;
    }
}

static inline bool XcclActiveFor(const XRuntime &rt, enum commType type, enum XDtype dtype)
{
    XcclComm *xccl = nullptr;
    switch (type) {
        case TP:
            xccl = rt._tpXcclComm;
            break;
        case DP:
            xccl = rt._dpXcclComm;
            break;
        case EP:
            xccl = rt._epXcclComm;
            break;
        default:
            return false;
    }
    return xccl != nullptr && dtype != INT64;
}

bool XRuntime::AllGatherInGraphActive(enum commType type) const
{
    return !IsDummyRuntime() && _graphCommEnabled && !XcclActiveFor(*this, type, INT8);
}

bool XRuntime::ReduceScatterInGraphActive(enum commType type) const
{
    return !IsDummyRuntime() && _graphCommEnabled && !XcclActiveFor(*this, type, BF16);
}

void XRuntime::CaptureHcclAllGather(void *send, void *recv, uint32_t m, int hcclDtype,
                                    enum commType type)
{
    uint64_t sendBytes = static_cast<uint64_t>(m) * _agPerTokenBytes;
    if (m == 0 || m >= _agGraphs.size() || _agPerTokenBytes == 0) {
        throw std::runtime_error(
            std::string(__func__) + ": invalid m=" + std::to_string(m) +
            " (need 1<=m<=" + std::to_string(_agGraphs.size() - 1) +
            " and _agPerTokenBytes>0; PrepareAttn pre-captures m=1..maxBatch)");
    }
    if (_agGraphs[m].modelRI != nullptr) {
        return;  // already captured for this m
    }
    HcclComm comm = HcclCommFor(*this, type);
    if (comm == nullptr) {
        throw std::runtime_error(std::string(__func__) + ": HCCL comm is null for commType=" +
                                 std::to_string(static_cast<int>(type)) +
                                 " (need XLITE_DISABLE_XCCL and the matching size>1)");
    }
    HcclDataType dtype = static_cast<HcclDataType>(hcclDtype);
    aclmdlRI modelRI = nullptr;
    CHECK_ACL(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
    CHECK_ACL(aclrtRecordEvent(hcclStartEv, stream));
    CHECK_ACL(aclrtStreamWaitEvent(hcclSideStream, hcclStartEv));
    CHECK_HCCL(HcclAllGather(send, recv, sendBytes, dtype, comm, hcclSideStream));
    CHECK_ACL(aclrtRecordEvent(hcclEndEv, hcclSideStream));
    CHECK_ACL(aclrtStreamWaitEvent(stream, hcclEndEv));
    CHECK_ACL(aclmdlRICaptureEnd(stream, &modelRI));
    _agGraphs[m] = GraphCaptureEntry{modelRI, send, recv};
}

void XRuntime::RunHcclAllGatherInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                       enum commType type)
{
    if (m == 0 || m >= _agGraphs.size()) {
        throw std::runtime_error(std::string(__func__) + ": invalid m=" + std::to_string(m) +
                                 " (need 1<=m<=" + std::to_string(_agGraphs.size() - 1) + ")");
    }
    const GraphCaptureEntry &e = _agGraphs[m];
    if (e.modelRI == nullptr) {
        throw std::runtime_error(std::string(__func__) + ": no captured graph for m=" +
                                 std::to_string(m) + "; call CaptureHcclAllGather first");
    }
    if (send != e.sendAddr || recv != e.recvAddr) {
        std::stringstream ss;
        ss << __func__ << ": FIXED-ADDRESS VIOLATION for m=" << m << " dtype=" << hcclDtype
           << " commType=" << static_cast<int>(type) << " rank=" << _rankId
           << " : replay send=" << send << " recv=" << recv << " but captured send=" << e.sendAddr
           << " recv=" << e.recvAddr
           << ". The pool's bump pointer drifted (call sequence changed before AllGather) — "
           << "re-capture or fix the Get/Put ordering of packedSend/packedRecv.";
        throw std::runtime_error(ss.str());
    }
    CHECK_ACL(aclmdlRIExecuteAsync(e.modelRI, stream));
}

void XRuntime::AllGatherInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                enum commType type)
{
    if (IsDummyRuntime()) {
        return;
    }
    RunHcclAllGatherInGraph(send, recv, m, hcclDtype, type);
}

void XRuntime::CaptureHcclReduceScatter(void *send, void *recv, uint32_t m, int hcclDtype,
                                        enum commType type)
{
    if (m == 0 || m >= _rsGraphs.size() || _rsHiddenSize == 0) {
        throw std::runtime_error(std::string(__func__) + ": invalid m=" + std::to_string(m) +
                                 " (need 1<=m<=" + std::to_string(_rsGraphs.size() - 1) +
                                 " and _rsHiddenSize>0; PrepareAttn pre-captures m=1..maxBatch)");
    }
    if (_rsGraphs[m].modelRI != nullptr) {
        return;  // already captured for this m
    }
    HcclComm comm = HcclCommFor(*this, type);
    if (comm == nullptr) {
        throw std::runtime_error(std::string(__func__) + ": HCCL comm is null for commType=" +
                                 std::to_string(static_cast<int>(type)) +
                                 " (need XLITE_DISABLE_XCCL and the matching size>1)");
    }
    HcclDataType dtype = static_cast<HcclDataType>(hcclDtype);
    uint64_t recvCount =
        static_cast<uint64_t>(m) * _rsHiddenSize;  // element count (dtype-agnostic)
    aclmdlRI modelRI = nullptr;
    CHECK_ACL(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
    CHECK_ACL(aclrtRecordEvent(hcclStartEv, stream));
    CHECK_ACL(aclrtStreamWaitEvent(hcclSideStream, hcclStartEv));
    CHECK_HCCL(
        HcclReduceScatter(send, recv, recvCount, dtype, HCCL_REDUCE_SUM, comm, hcclSideStream));
    CHECK_ACL(aclrtRecordEvent(hcclEndEv, hcclSideStream));
    CHECK_ACL(aclrtStreamWaitEvent(stream, hcclEndEv));
    CHECK_ACL(aclmdlRICaptureEnd(stream, &modelRI));
    _rsGraphs[m] = GraphCaptureEntry{modelRI, send, recv};
}

void XRuntime::RunHcclReduceScatterInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                           enum commType type)
{
    if (m == 0 || m >= _rsGraphs.size()) {
        throw std::runtime_error(std::string(__func__) + ": invalid m=" + std::to_string(m) +
                                 " (need 1<=m<=" + std::to_string(_rsGraphs.size() - 1) + ")");
    }
    const GraphCaptureEntry &e = _rsGraphs[m];
    if (e.modelRI == nullptr) {
        throw std::runtime_error(std::string(__func__) + ": no captured RS graph for m=" +
                                 std::to_string(m) + "; call CaptureHcclReduceScatter first");
    }
    if (send != e.sendAddr || recv != e.recvAddr) {
        std::stringstream ss;
        ss << __func__ << ": FIXED-ADDRESS VIOLATION for m=" << m << " dtype=" << hcclDtype
           << " commType=" << static_cast<int>(type) << " rank=" << _rankId
           << " : replay send=" << send << " recv=" << recv << " but captured send=" << e.sendAddr
           << " recv=" << e.recvAddr;
        throw std::runtime_error(ss.str());
    }
    CHECK_ACL(aclmdlRIExecuteAsync(e.modelRI, stream));
}

void XRuntime::ReduceScatterInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                    enum commType type)
{
    if (IsDummyRuntime()) {
        return;
    }
    RunHcclReduceScatterInGraph(send, recv, m, hcclDtype, type);
}

void XRuntime::InitIndexerHadamard()
{
    if (_indexerHadamard.ptr == nullptr) {
        constexpr uint32_t dim = 128;
        std::vector<uint16_t> matrix(dim * dim);
        for (uint32_t i = 0; i < dim; ++i) {
            for (uint32_t j = 0; j < dim; ++j) {
                // BF16 coefficients of the normalized Sylvester matrix.
                matrix[i * dim + j] = __builtin_parity(i & j) ? 0xbdb5 : 0x3db5;
            }
        }
        size_t size = matrix.size() * sizeof(uint16_t);
        void *ptr;
        CHECK_ACL(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
        _indexerHadamard.Init({dim, dim}, BF16, ptr);
        MemcpyH2D(ptr, matrix.data(), size);
    }
}

bool XRuntime::AllReduceSumInGraphActive(enum commType type) const
{
    return !IsDummyRuntime() && _graphCommEnabled && !XcclActiveFor(*this, type, BF16);
}

void XRuntime::CaptureHcclAllReduce(void *send, void *recv, uint32_t m, int hcclDtype,
                                    enum commType type)
{
    if (m == 0 || m >= _arGraphs.size() || _arHiddenSize == 0) {
        throw std::runtime_error(std::string(__func__) + ": invalid m=" + std::to_string(m) +
                                 " (need 1<=m<=" + std::to_string(_arGraphs.size() - 1) +
                                 " and _arHiddenSize>0; PrepareAttn pre-captures m=1..maxBatch)");
    }
    if (_arGraphs[m].modelRI != nullptr) {
        return;  // already captured for this m
    }
    HcclComm comm = HcclCommFor(*this, type);
    if (comm == nullptr) {
        throw std::runtime_error(std::string(__func__) + ": HCCL comm is null for commType=" +
                                 std::to_string(static_cast<int>(type)) +
                                 " (need XLITE_DISABLE_XCCL and the matching size>1)");
    }
    HcclDataType dtype = static_cast<HcclDataType>(hcclDtype);
    uint64_t count = static_cast<uint64_t>(m) * _arHiddenSize;  // element count (dtype-agnostic)
    aclmdlRI modelRI = nullptr;
    CHECK_ACL(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
    CHECK_ACL(aclrtRecordEvent(hcclStartEv, stream));
    CHECK_ACL(aclrtStreamWaitEvent(hcclSideStream, hcclStartEv));
    CHECK_HCCL(HcclAllReduce(send, recv, count, dtype, HCCL_REDUCE_SUM, comm, hcclSideStream));
    CHECK_ACL(aclrtRecordEvent(hcclEndEv, hcclSideStream));
    CHECK_ACL(aclrtStreamWaitEvent(stream, hcclEndEv));
    CHECK_ACL(aclmdlRICaptureEnd(stream, &modelRI));
    _arGraphs[m] = GraphCaptureEntry{modelRI, send, recv};
}

void XRuntime::RunHcclAllReduceInGraph(void *send, void *recv, uint32_t m, int hcclDtype,
                                       enum commType type)
{
    if (m == 0 || m >= _arGraphs.size()) {
        throw std::runtime_error(std::string(__func__) + ": invalid m=" + std::to_string(m) +
                                 " (need 1<=m<=" + std::to_string(_arGraphs.size() - 1) + ")");
    }
    const GraphCaptureEntry &e = _arGraphs[m];
    if (e.modelRI == nullptr) {
        throw std::runtime_error(std::string(__func__) + ": no captured AR graph for m=" +
                                 std::to_string(m) + "; call CaptureHcclAllReduce first");
    }
    if (send != e.sendAddr || recv != e.recvAddr) {
        std::stringstream ss;
        ss << __func__ << ": FIXED-ADDRESS VIOLATION for m=" << m << " dtype=" << hcclDtype
           << " commType=" << static_cast<int>(type) << " rank=" << _rankId
           << " : replay send=" << send << " recv=" << recv << " but captured send=" << e.sendAddr
           << " recv=" << e.recvAddr;
        throw std::runtime_error(ss.str());
    }
    CHECK_ACL(aclmdlRIExecuteAsync(e.modelRI, stream));
}

void XRuntime::AllReduceSumInGraph(void *in, void *out, uint32_t m, int hcclDtype,
                                   enum commType type)
{
    if (IsDummyRuntime()) {
        return;
    }
    if (m == 0 || m >= _arGraphs.size() || _arPerTokenBytes == 0) {
        throw std::runtime_error(std::string(__func__) + ": invalid m=" + std::to_string(m) +
                                 " (need 1<=m<=" + std::to_string(_arGraphs.size() - 1) +
                                 " and _arPerTokenBytes>0)");
    }
    uint64_t bytes = static_cast<uint64_t>(m) * _arPerTokenBytes;
    CHECK_ACL(aclrtMemcpyAsync(_arBuf.ptr, bytes, in, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
    RunHcclAllReduceInGraph(_arBuf.ptr, _arBuf.ptr, m, hcclDtype, type);
    CHECK_ACL(aclrtMemcpyAsync(out, bytes, _arBuf.ptr, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
}

bool XRuntime::AllReduceSumInGraphMatch(enum commType type, enum XDtype dtype, uint64_t numel,
                                        uint32_t *mOut) const
{
    if (type != TP || _arHiddenSize == 0 || dtype != _arDtype || numel == 0) {
        return false;
    }
    if (numel % _arHiddenSize != 0) {
        return false;
    }
    uint32_t m = static_cast<uint32_t>(numel / _arHiddenSize);
    if (m == 0 || m >= _arGraphs.size() || _arGraphs[m].modelRI == nullptr) {
        return false;
    }
    if (mOut != nullptr) {
        *mOut = m;
    }
    return true;
}

void XRuntime::MemcpyH2D(void *dst, void *src, size_t size)
{
    CHECK_ACL(aclrtMemcpy(dst, size, src, size, ACL_MEMCPY_HOST_TO_DEVICE));
}

void XRuntime::MemcpyD2H(void *dst, void *src, size_t size)
{
    CHECK_ACL(aclrtMemcpy(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_HOST));
}

void XRuntime::MemcpyD2HAsync(void *dst, void *src, size_t size)
{
    CHECK_ACL(aclrtMemcpyAsync(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_HOST, stream));
}

void XRuntime::UpdateCoreNum(float blockDimUtilization)
{
    aicNum =
        static_cast<uint32_t>(std::round(static_cast<float>(originAicNum) * blockDimUtilization));
    aivNum =
        static_cast<uint32_t>(std::round(static_cast<float>(originAivNum) * blockDimUtilization));
}

void XRuntime::SetCurrentContext()
{
    CHECK_ACL(aclrtSetCurrentContext(context));
}

void XRuntime::NotifyWaitPeerStream()
{
    CHECK_ACL(aclrtWaitAndResetNotify(notify, stream, 0));
}

void XRuntime::NotifyRecordPeerStream()
{
    CHECK_ACL(aclrtRecordNotify(peerNotify, stream));
}

int XRuntime::InitTensorPool(size_t sizeMB)
{
    return InitTensorPool(sizeMB, CommMsgBytes{});
}

int XRuntime::InitTensorPool(size_t sizeMB, const CommMsgBytes &msgBytes)
{
    _cclMsgBytes = msgBytes;
    if (sizeMB != 0) {
        Init(sizeMB);
    }
    return 0;
}

XTensor &XRuntime::GetTensor(std::vector<size_t> shape, enum XDtype dtype, DebugSrcLoc loc)
{
    return _pool->GetTensor(std::move(shape), dtype, loc);
}

void XRuntime::PutTensor(XTensor &t)
{
    _pool->PutTensor(t);
}

bool XRuntime::TensorInPool(XTensor &t)
{
    return _pool->TensorInPool(t);
}

int64_t XRuntime::GetTensorOffset(XTensor &t)
{
    if (!_pool->TensorInPool(t)) {
        return -1;
    }
    uint64_t poolStart = reinterpret_cast<uint64_t>(_pool->Ptr());
    uint64_t tensorStart = reinterpret_cast<uint64_t>(t.ptr);
    return static_cast<int64_t>(tensorStart - poolStart);
}

void XRuntime::ConfigureSwizzle(uint32_t swizzle, bool useSwizzleTable)
{
    defaultMatmulSwizzle = swizzle;
    disableSwizzleTable = !useSwizzleTable;
}

void XDummyRuntime::InitDummyRuntime(size_t sizeMB)
{
    if (_inited) {
        return;
    }
    aclError initRet = aclInit(nullptr);
    uint32_t count;
    if (initRet == ACL_ERROR_REPEAT_INITIALIZE) {
        _initOutside = true;
    } else {
        CHECK_ACL(initRet);
    }
    CHECK_ACL(aclrtGetDeviceCount(&count));
    _nDevPerNode = count;

    _pool = new XDummyTensorPool(sizeMB << MB_BIT, _rankId);
    if (_pool->Init()) {
        throw std::runtime_error("XDummyRuntime: tensor pool initialization failed");
    }
    _rankSize = _tpSize * _dpSize;

    // Env config before comm creation: InitDummyXcclComm consumes the RDMA
    // mount policy parsed here.
    ParseRuntimeEnv();

    (void)InitDummyXcclComm();

    int64_t val;
    CHECK_ACL(aclGetDeviceCapability(_devid, ACL_DEVICE_INFO_AI_CORE_NUM, &val));
    aicNum = static_cast<uint32_t>(val);
    CHECK_ACL(aclGetDeviceCapability(_devid, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &val));
    aivNum = static_cast<uint32_t>(val);
    originAicNum = aicNum;
    originAivNum = aivNum;

    // Same classifier input as XRuntime::Init (no stream/device context is
    // held by the dummy pool; aclrtGetSocName works without one).
    const char *soc = aclrtGetSocName();
    socName = soc != nullptr ? soc : "";

    // Same capacity defaults as XRuntime::Init: the dummy pool's op walk
    // reaches PickMatmulTiling, whose derivation divides by these.
    hw =
        hwCap{aicNum, 512 * 1024, 64 * 1024, 64 * 1024, 128 * 1024, 1 * 1024, 2 * 1024, 192 * 1024};
    if (socName.rfind("Ascend950", 0) == 0) {
        hw.l0cBytes = 256 * 1024;
        hw.biasBufBytes = 4 * 1024;
        hw.deqBufBytes = 4 * 1024;
        hw.ubSize = 253952;
    }

    _inited = true;
}

int XDummyRuntime::InitDummyXcclComm(void)
{
    const char *envDisableXccl = std::getenv("XLITE_DISABLE_XCCL");
    const char *envDeterministic = std::getenv("HCCL_DETERMINISTIC");

    if (_rankSize == 1 || _rankSize > XLITE_CCL_MAX_RANK_SIZE) {
        return 0;
    }

    if (isEnvironmentVariableTrue(envDisableXccl) || isEnvironmentVariableTrue(envDeterministic)) {
        return 0;
    }

    // XCCL comm creation: intra-node groups use the IPC self-kernel path as
    // before. Cross-node groups can only be served by the RDMA transport —
    // create the comm for them only when it is enabled (XLITE_RDMA_CCL=1);
    // without RDMA the old intra-node-only gates keep HCCL on the direct path.
    const bool rdmaEnabled = rdmaCclEnabled;
    bool enableTpXccl = (_tpSize > 1) && (_tpSize <= _nDevPerNode || rdmaEnabled);
    // graph-comm captures DP ag/rs into ACL graphs; xccl self-kernels can't be captured, so
    // suppress DP xccl when graph-comm is on (TP ar stays eager-xccl). XLITE_DISABLE_XCCL still
    // forces both off via the global early-return above.
    bool enableDpXccl = (_dpSize > 1) && (_rankSize <= _nDevPerNode || rdmaEnabled) &&
                        !isEnvironmentVariableTrue(std::getenv("XLITE_ENABLE_GRAPH_COMM"));

    if (!enableTpXccl && !enableDpXccl) {
        return 0;
    }

    if (enableTpXccl) {
        _tpXcclComm = new XcclComm(_rankId % _tpSize, _tpSize);
    }

    if (enableDpXccl) {
        _dpXcclComm = new XcclComm(_rankId / _tpSize, _dpSize);
    }
    return 0;
}

size_t XDummyRuntime::maxUsedSize(void)
{
    auto *dummyPool = dynamic_cast<XDummyTensorPool *>(_pool);
    return dummyPool ? dummyPool->maxUsedSize : 0;
}
