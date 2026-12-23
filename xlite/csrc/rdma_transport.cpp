/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * HCCP (libra.so) RoCE transport host side. dlopen libra.so, establish
 * full-mesh RaAiQp links (both endpoints of each edge create a QP), register the
 * scratch MR on every QP, exchange (addr, rkey) over the comm's XSock, build the
 * persistent RdmaParam. Sequence mirrors the out-of-repo rdma-probe harness
 * (validated on-box): TsdOpen → RaInit → RaRdevInitV2 → RaSocketInit →
 * (server) RaSocketListenStart + RaSocketWhiteListAdd / (client) RaSocketBatchConnect
 * → RaGetSockets → RaQpAiCreate → RaMrReg → RaQpConnectAsync → RaGetQpStatus.
 */
#include "rdma_transport.h"
#include "rdma_env_parse.h"

#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <mutex>
#include <vector>
#include <arpa/inet.h>
#include <dlfcn.h>

#include "ascend.h"
#include "debug.h"
#include "sock.h"

// ── libra.so function pointer types (signatures per shmem dl_hccp_api.h) ──
using raInitFunc = int (*)(const HccpRaInitConfig *);
using raDeinitFunc = int (*)(const HccpRaInitConfig *);
using raRdevInitV2Func = int (*)(HccpRdevInitInfo, HccpRdev, void **);
using raSocketInitFunc = int (*)(HccpNetworkMode, HccpRdev, void **);
using raSocketDeinitFunc = int (*)(void *);
using raSocketListenStartFunc = int (*)(HccpSocketListenInfo[], uint32_t);
using raSocketListenStopFunc = int (*)(HccpSocketListenInfo[], uint32_t);
using raSocketBatchConnectFunc = int (*)(HccpSocketConnectInfo[], uint32_t);
using raGetSocketsFunc = int (*)(uint32_t, HccpSocketInfo[], uint32_t, uint32_t *);
using raQpAiCreateFunc = int (*)(void *, const HccpQpExtAttrs *, HccpAiQpInfo *, void **);
using raQpDestroyFunc = int (*)(void *);
using raGetQpStatusFunc = int (*)(void *, int *);
using raQpConnectAsyncFunc = int (*)(void *, const void *);
using raMrRegFunc = int (*)(void *, HccpMrInfo *);
using raSetQpAttrQosFunc = int (*)(void *, HccpQosAttr *);
using raSocketWhiteListAddFunc = int (*)(void *, const HccpSocketWhiteListInfo[], uint32_t);
using tsdOpenFunc = uint32_t (*)(uint32_t, uint32_t);

struct RaApi {
    raInitFunc RaInit;
    raDeinitFunc RaDeinit;
    raRdevInitV2Func RaRdevInitV2;
    raSocketInitFunc RaSocketInit;
    raSocketDeinitFunc RaSocketDeinit;
    raSocketListenStartFunc RaSocketListenStart;
    raSocketListenStopFunc RaSocketListenStop;
    raSocketBatchConnectFunc RaSocketBatchConnect;
    raGetSocketsFunc RaGetSockets;
    raQpAiCreateFunc RaQpAiCreate;
    raQpDestroyFunc RaQpDestroy;
    raGetQpStatusFunc RaGetQpStatus;
    raQpConnectAsyncFunc RaQpConnectAsync;
    raMrRegFunc RaMrReg;
    raSetQpAttrQosFunc RaSetQpAttrQos;
    raSocketWhiteListAddFunc RaSocketWhiteListAdd;
    tsdOpenFunc TsdOpen;
    void *ra;
    void *tsd;
};

static RaApi g_ra = {};
static bool g_raLoaded = false;
static uint32_t g_raUsers = 0;  // live transports sharing libra's process-global device state
static std::mutex g_raMutex;

#define LOAD_SYM(field, sym)                                                      \
    do {                                                                          \
        g_ra.field = reinterpret_cast<decltype(g_ra.field)>(dlsym(g_ra.ra, sym)); \
        if (g_ra.field == nullptr) {                                              \
            XDebugStream s(_rankId, std::string("rdma:") + __func__);             \
            s << "dlsym " << (sym) << " failed: " << dlerror() << std::endl;      \
            return -EFAULT;                                                       \
        }                                                                         \
    } while (0)

bool XcclRdmaTransport::Enabled(void)
{
    const char *env = std::getenv("XLITE_RDMA_CCL");
    return env != nullptr && env[0] == '1';
}

int XcclRdmaTransport::LoadLibra(void)
{
    std::scoped_lock<std::mutex> lock(g_raMutex);
    if (g_raLoaded) {
        return 0;
    }
    // dlopen's static initializers reset the calling thread's current device
    // (see the SetupScratchAndParam note) — save it here and restore on EVERY
    // exit, including symbol-resolution failure, or the caller's torch/CANN
    // streams lose their context ("stream is not in current context").
    int32_t savedDev = -1;
    (void)aclrtGetDevice(&savedDev);
    const int rc = [this]() {
        g_ra.ra = dlopen("libra.so", RTLD_NOW);
        if (g_ra.ra == nullptr) {
            XDebugStream s(_rankId, std::string("rdma:") + __func__);
            s << "dlopen libra.so failed: " << dlerror() << std::endl;
            return -EFAULT;
        }
        g_ra.tsd = dlopen("libtsdclient.so", RTLD_NOW);
        LOAD_SYM(RaInit, "RaInit");
        LOAD_SYM(RaDeinit, "RaDeinit");
        LOAD_SYM(RaRdevInitV2, "RaRdevInitV2");
        LOAD_SYM(RaSocketInit, "RaSocketInit");
        LOAD_SYM(RaSocketDeinit, "RaSocketDeinit");
        LOAD_SYM(RaSocketListenStart, "RaSocketListenStart");
        LOAD_SYM(RaSocketListenStop, "RaSocketListenStop");
        LOAD_SYM(RaSocketBatchConnect, "RaSocketBatchConnect");
        LOAD_SYM(RaGetSockets, "RaGetSockets");
        LOAD_SYM(RaQpAiCreate, "RaAiQpCreate");
        LOAD_SYM(RaQpDestroy, "RaQpDestroy");
        LOAD_SYM(RaGetQpStatus, "RaGetQpStatus");
        LOAD_SYM(RaQpConnectAsync, "RaQpConnectAsync");
        LOAD_SYM(RaMrReg, "RaMrReg");
        LOAD_SYM(RaSetQpAttrQos, "RaSetQpAttrQos");
        LOAD_SYM(RaSocketWhiteListAdd, "RaSocketWhiteListAdd");
        if (g_ra.tsd != nullptr) {
            g_ra.TsdOpen = reinterpret_cast<tsdOpenFunc>(dlsym(g_ra.tsd, "TsdOpen"));
        }
        g_raLoaded = true;
        return 0;
    }();
    if (savedDev >= 0) {
        (void)aclrtSetDevice(savedDev);
    }
    return rc;
}

// Discover the local die's RoCE IP via hccn_tool (canonical on-box interface).
// Returns "" on failure — the caller fails loud with guidance.
static std::string DiscoverDieIp(uint32_t die)
{
    char cmd[128];
    int sn = snprintf(cmd, sizeof(cmd), "timeout 15 hccn_tool -i %u -ip -g 2>/dev/null", die);
    if (sn < 0 || sn >= static_cast<int>(sizeof(cmd))) {
        return "";
    }
    // hccn_tool is the canonical on-box RoCE query interface; no library
    // alternative exists.
    // NOLINTNEXTLINE(cert-env33-c,bugprone-command-processor)
    FILE *f = popen(cmd, "r");
    if (f == nullptr) {
        return "";
    }
    char buf[1024] = {0};
    const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    (void)pclose(f);
    return ParseFirstIpv4(buf, n);
}

int XcclRdmaTransport::Init(XSock *sock)
{
    // env: XLITE_RDMA_DEV_IPS="0=ip0,1=ip1,..." (rank→RoCE IP). OPTIONAL — when
    // unset, every rank discovers its own die's IP via hccn_tool and the table
    // is built by exchanging them over the rendezvous (cross-machine safe).
    const char *envIps = std::getenv("XLITE_RDMA_DEV_IPS");
    if (envIps == nullptr) {
        _autoIps = true;
    }
    std::vector<std::pair<uint32_t, std::string>> devIp = ParseDevIps(envIps);
    if (_autoIps) {
        devIp.clear();
    }
    // Query the device BEFORE dlopen(libra): its static initializers reset the
    // calling thread's current device to 0 (LoadLibra restores it on every
    // exit; this query also pins _myDevId for the phyId calls).
    std::sort(devIp.begin(), devIp.end());
    int32_t myDev = 0;
    CHECK_ACL(aclrtGetDevice(&myDev));
    _myDevId = static_cast<uint32_t>(myDev);
    // Keys are RANK ids (0..rankSize-1) — cross-machine safe: die indices
    // collide across hosts, ranks don't. My own IP is entry _rankId; the local
    // die id is only fed to libra's phyId calls.
    if (!_autoIps) {
        const std::string ipsErr = DevIpsError(devIp, _rankSize);
        if (!ipsErr.empty()) {
            XDebugStream s(_rankId, std::string("rdma:") + __func__);
            s << ipsErr << std::endl;
            return -EFAULT;
        }
        for (uint32_t i = 0; i < devIp.size(); i++) {
            _rankIps[i] = devIp[i].second;
        }
    } else {
        // auto mode: discover MY die's IP now — RaRdevInitV2/RaSocketInit bind
        // to it below; the peers' entries complete in SetupLinks Round-1.
        const std::string ip = DiscoverDieIp(_myDevId);
        if (ip.empty()) {
            XDebugStream s(_rankId, std::string("rdma:") + __func__);
            s << "hccn_tool discovery failed for die " << _myDevId
              << " — set XLITE_RDMA_DEV_IPS explicitly" << std::endl;
            return -EFAULT;
        }
        _rankIps[_rankId] = ip;
    }

    if (LoadLibra()) {
        return -EFAULT;
    }
    // re-assert the device context after dlopen (see comment above)
    CHECK_ACL(aclrtSetDevice((int32_t)_myDevId));

    // scratch capacity: XLITE_RDMA_SCRATCH_MB (default 96MB); chunkCap must be
    // 32B-aligned (host-enforced for the kernel's atomic-add reduce).
    uint64_t scratchMb = 96;
    const char *envScratch = std::getenv("XLITE_RDMA_SCRATCH_MB");
    if (envScratch != nullptr) {
        scratchMb = strtoull(envScratch, nullptr, 10);
        if (scratchMb == 0ULL) {
            // 0 (or garbage) underflows _scratchBytes - SLOTS_BYTES into a huge
            // capBytes that the dispatch gate would honor — fail loud here.
            XDebugStream s(_rankId, std::string("rdma:") + __func__);
            s << "XLITE_RDMA_SCRATCH_MB must be >= 1" << std::endl;
            return -EFAULT;
        }
    }
    // Multi-QP is a recorded negative result (QPS>1 degraded the QP0 main path
    // 2-4x) and the kernel's QpUseCount is clamped to 1 — one QP per edge, fixed.
    uint32_t qps = 1;
    _qps = qps;
    _scratchBytes = scratchMb * 1024ULL * 1024ULL;
    // regions: sendArea(1x) + rsRecv(2x, parity) + agRecv(2x, parity)
    _capBytes = (_scratchBytes - XLITE_RDMA_SLOTS_BYTES) / 5ULL;
    const uint64_t chunkCap = _capBytes / _rankSize;
    _capBytes = chunkCap / 32ULL * 32ULL * _rankSize;

    if (SetupLinks(sock)) {
        return -EFAULT;
    }
    if (SetupScratchAndParam(sock)) {
        return -EFAULT;
    }
    XDebugStream s(_rankId, std::string("rdma:") + __func__);
    s << "rdma transport ready: rank=" << _rankId << "/" << _rankSize << " dev=" << _myDevId
      << " capBytes=" << _capBytes << std::endl;
    return 0;
}

static int WaitSocketReady(uint32_t rankId, void *socketHandle, bool serverRole, void **fdOut,
                           const char *peerIp)
{
    HccpSocketInfo si[1] = {};
    si[0].handle = socketHandle;
    si[0].status = 0;
    inet_pton(AF_INET, peerIp, &si[0].remoteIp.addr);
    uint32_t cnt = 0;
    // libra role codes: 0 = server (listen side of the per-edge socket), 1 =
    // client (connect side). serverRole is per-edge (lower rank listens), so
    // the mapping is identity, not per-process rank parity.
    uint32_t role = serverRole ? 0 : 1;
    for (int i = 0; i < 600; ++i) {  // 60s
        if (g_ra.RaGetSockets(role, si, 1, &cnt) == 0 && cnt > 0 && si[0].status == 1) {
            *fdOut = si[0].fd;
            return 0;
        }
        usleep(100 * 1000);
    }
    XDebugStream s(rankId, "rdma:WaitSocketReady");
    s << "socket never ready" << std::endl;
    return -EFAULT;
}

static int WaitQpReady(uint32_t rankId, void *qp)
{
    int status = 0;
    for (int i = 0; i < 600; ++i) {  // 60s
        if (g_ra.RaGetQpStatus(qp, &status) == 0 && status == 1) {
            return 0;
        }
        if (status == 2 || status == 4) {
            break;
        }
        usleep(100 * 1000);
    }
    XDebugStream s(rankId, "rdma:WaitQpReady");
    s << "QP not READY, status=" << status << std::endl;
    return -EFAULT;
}

int XcclRdmaTransport::SetupLinks(XSock *sock)
{
    if (g_ra.TsdOpen != nullptr) {
        (void)g_ra.TsdOpen(_myDevId, _rankSize);
    }
    {
        HccpRaInitConfig cfg = {};
        cfg.phyId = _myDevId;
        cfg.nicPosition = NETWORK_OFFLINE;
        cfg.hdcType = 6;  // HDC_SERVICE_TYPE_RDMA
        sleep(3);         // shmem: avoid hccl-init conflict
        if (g_ra.RaInit(&cfg) != 0) {
            XDebugStream s(_rankId, std::string("rdma:") + __func__);
            s << "RaInit nonzero (tolerated — may be hccl-initialized)" << std::endl;
        }
    }
    {
        HccpRdevInitInfo info = {};
        info.mode = NETWORK_OFFLINE;
        info.notifyType = 1;  // NOTIFY
        info.enabled2mbLite = true;
        HccpRdev rdev = {};
        rdev.phyId = _myDevId;
        rdev.family = AF_INET;
        inet_pton(AF_INET, _rankIps[_rankId].c_str(), &rdev.localIp.addr);
        if (g_ra.RaRdevInitV2(info, rdev, &_rdmaHandle) != 0 || _rdmaHandle == nullptr) {
            XDebugStream s(_rankId, std::string("rdma:") + __func__);
            s << "RaRdevInitV2 failed" << std::endl;
            return -EFAULT;
        }
        g_raUsers++;
    }
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId) {
            continue;
        }
        for (uint32_t q = 0; q < _qps; q++) {
            HccpRdev rdev = {};
            rdev.phyId = _myDevId;
            rdev.family = AF_INET;
            inet_pton(AF_INET, _rankIps[_rankId].c_str(), &rdev.localIp.addr);
            void *&sh = _sockEdge[p * XLITE_RDMA_QPS_MAX + q];
            if (g_ra.RaSocketInit(NETWORK_OFFLINE, rdev, &sh) != 0 || sh == nullptr) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "RaSocketInit for peer " << p << " qp " << q << " failed" << std::endl;
                return -EFAULT;
            }
        }
    }

    // Round 1: rank→IP table build + normalization check — also the barrier
    // before listening. Auto mode: each rank discovers its own die's IP via
    // hccn_tool and the gathered values ARE the table (cross-machine safe, no
    // config). Static mode can only catch normalization mismatches (e.g.
    // hostnames or misordered octets) — the table's semantic correctness is
    // the operator's responsibility.
    {
        uint32_t ips[XLITE_CCL_MAX_RANK_SIZE] = {0};
        uint32_t myIp = 0;
        inet_pton(AF_INET, _rankIps[_rankId].c_str(), &myIp);
        if (sock->AllGather(&myIp, sizeof(myIp), ips)) {
            return -EFAULT;
        }
        for (uint32_t p = 0; p < _rankSize; p++) {
            char got[16];
            int sn = snprintf(got, sizeof(got), "%u.%u.%u.%u", ips[p] & 0xFF, (ips[p] >> 8) & 0xFF,
                              (ips[p] >> 16) & 0xFF, (ips[p] >> 24) & 0xFF);
            if (sn < 0 || sn >= static_cast<int>(sizeof(got))) {
                continue;
            }
            if (_autoIps) {
                _rankIps[p] = got;
            } else if (_rankIps[p] != got) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "rank " << p << " ip mismatch: map=" << _rankIps[p] << " actual=" << got
                  << " — rank/IP map misaligned" << std::endl;
                return -EFAULT;
            }
        }
    }

    // servers listen + whitelist (I am the server of edges where I'm the lower
    // rank); ONE SOCKET PER EDGE-QP (libra rejects >2 QPs sharing one CM fd)
    const char *portEnv = std::getenv("XLITE_RDMA_PORT_BASE");
    uint64_t portBase = 31000U;
    if (portEnv != nullptr && portEnv[0] != '\0') {
        char *end = nullptr;
        const unsigned long long v = strtoul(portEnv, &end, 10);
        if (end == portEnv || *end != '\0') {
            XDebugStream s(_rankId, std::string("rdma:") + __func__);
            s << "XLITE_RDMA_PORT_BASE '" << portEnv << "' is not a number" << std::endl;
            return -EFAULT;
        }
        portBase = v;
    }
    if (portBase + 4096ULL > 65535ULL) {
        XDebugStream s(_rankId, std::string("rdma:") + __func__);
        s << "XLITE_RDMA_PORT_BASE too high: base+4096 must stay under 65536" << std::endl;
        return -EFAULT;
    }
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId || p < _rankId) {
            continue;
        }
        for (uint32_t q = 0; q < _qps; q++) {
            void *sh = _sockEdge[p * XLITE_RDMA_QPS_MAX + q];
            HccpSocketListenInfo li = {};
            li.handle = sh;
            li.port = portBase + _rankId * (XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX) +
                      p * XLITE_RDMA_QPS_MAX + q;
            if (g_ra.RaSocketListenStart(&li, 1) != 0) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "listen for peer " << p << " qp " << q << " failed" << std::endl;
                return -EFAULT;
            }
            HccpSocketWhiteListInfo wl = {};
            inet_pton(AF_INET, _rankIps[p].c_str(), &wl.remoteIp.addr);
            wl.connLimit = _rankSize;
            if (g_ra.RaSocketWhiteListAdd(sh, &wl, 1) != 0) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "whitelist for peer " << p << " qp " << q << " failed" << std::endl;
                return -EFAULT;
            }
        }
    }
    // Round 2: listening barrier — past this, every rank's servers are up.
    {
        uint8_t seed = 1;
        uint8_t all[XLITE_CCL_MAX_RANK_SIZE];
        if (sock->AllGather(&seed, sizeof(seed), all)) {
            return -EFAULT;
        }
    }
    // clients connect (to each higher-ranked server, one socket per edge-QP)
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId || p > _rankId) {
            continue;
        }
        for (uint32_t q = 0; q < _qps; q++) {
            HccpSocketConnectInfo ci = {};
            ci.handle = _sockEdge[p * XLITE_RDMA_QPS_MAX + q];
            inet_pton(AF_INET, _rankIps[p].c_str(), &ci.remoteIp.addr);
            ci.port = portBase + p * (XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX) +
                      _rankId * XLITE_RDMA_QPS_MAX + q;
            if (g_ra.RaSocketBatchConnect(&ci, 1) != 0) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "connect to peer " << p << " qp " << q << " failed" << std::endl;
                return -EFAULT;
            }
        }
    }

    // wait sockets + create/connect QPs (one per edge; BOTH endpoints create)
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId) {
            continue;
        }
        const bool serverRole = _rankId < p;
        HccpQpExtAttrs attr;
        memset(&attr, 0, sizeof(attr));  // HccpIbvQpType has no zero enumerator — no {} init
        attr.qpMode = NETWORK_OFFLINE;
        attr.version = 1;
        // Depth 8192 for SQ/CQ is load-bearing: a single descriptor above the
        // NIC fetch budget wedges the queue (hence the <=8MB per-WQE split),
        // and drain accounting assumes the CQ never overruns these depths
        // (consumed-count semantics in QuietOne).
        attr.cqAttr.sendCqDepth = 8192;
        attr.cqAttr.recvDqDepth = 128;
        attr.qp_attr.cap.max_send_wr = 8192;
        attr.qp_attr.cap.max_recv_wr = 128;
        attr.qp_attr.cap.max_send_sge = 1;
        attr.qp_attr.cap.max_recv_sge = 1;
        attr.qp_attr.qp_type = HCCP_IBV_QPT_RC;
        attr.data_plane_flag.bs.cq_cstm = 1;
        for (uint32_t q = 0; q < _qps; q++) {
            const uint32_t idx = p * XLITE_RDMA_QPS_MAX + q;
            void *fd = nullptr;
            if (WaitSocketReady(_rankId, _sockEdge[idx], serverRole, &fd, _rankIps[p].c_str())) {
                return -EFAULT;
            }
            HccpAiQpInfo ai = {};
            void *qp = nullptr;
            if (g_ra.RaQpAiCreate(_rdmaHandle, &attr, &ai, &qp) != 0 || qp == nullptr) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "RaQpAiCreate for peer " << p << " qp " << q << " failed" << std::endl;
                return -EFAULT;
            }
            _qpEdge[idx] = qp;
            _aiEdge[idx] = ai;
            HccpQosAttr qos = {};
            // Pinned constants: the SL/TC env knobs measured as all-noise and
            // were removed; these values are what the QP mesh was validated
            // with. Captured once — qos.sl is loop-invariant.
            qos.tc = 132;
            qos.sl = 4;
            _qosSl = qos.sl;
            (void)g_ra.RaSetQpAttrQos(qp, &qos);
            if (g_ra.RaQpConnectAsync(qp, fd) != 0) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "RaQpConnectAsync for peer " << p << " qp " << q << " failed" << std::endl;
                return -EFAULT;
            }
        }
    }
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId) {
            continue;
        }
        for (uint32_t q = 0; q < _qps; q++) {
            if (WaitQpReady(_rankId, _qpEdge[p * XLITE_RDMA_QPS_MAX + q])) {
                return -EFAULT;
            }
        }
    }
    return 0;
}

int XcclRdmaTransport::SetupScratchAndParam(XSock *sock)
{
    // one allocation = slots + sendArea + rsRecv + agRecv; register on EVERY QP
    CHECK_ACL(aclrtMalloc(&_scratch, _scratchBytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemset(_scratch, _scratchBytes, 0, _scratchBytes));

    HccpMrInfo myMr = {};
    myMr.addr = _scratch;
    myMr.size = _scratchBytes;
    myMr.access = 7;  // LOCAL_WRITE | REMOTE_WRITE | REMOTE_READ
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId) {
            continue;
        }
        for (uint32_t q = 0; q < _qps; q++) {
            HccpMrInfo mrQ = myMr;
            if (g_ra.RaMrReg(_qpEdge[p * XLITE_RDMA_QPS_MAX + q], &mrQ) != 0) {
                XDebugStream s(_rankId, std::string("rdma:") + __func__);
                s << "RaMrReg on QP " << p << "." << q << " failed" << std::endl;
                return -EFAULT;
            }
            // libra keys are per (MR, QP): capture each QP's own lkey/rkey
            _myLkeyQp[p * XLITE_RDMA_QPS_MAX + q] = mrQ.lkey;
            _myRkeyQp[p * XLITE_RDMA_QPS_MAX + q] = mrQ.rkey;
        }
    }

    // exchange (addr, rkey per my QP q) via the comm's rendezvous socket —
    // remote rkeys are per (peer, qp) because libra keys MRs per QP
    struct MrExchange {
        uint64_t addr;
        uint32_t rkey;
        uint32_t pad;
    };
    // rank r sends rkey[dest*QPS+q] = rkey of R'S QP toward dest, slot q — the
    // QP paired with dest's sending QP, so dest uses it to write to r.
    MrExchange mine[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {};
    for (uint32_t dest = 0; dest < _rankSize; dest++) {
        for (uint32_t q = 0; q < _qps; q++) {
            mine[dest * XLITE_RDMA_QPS_MAX + q].addr = reinterpret_cast<uint64_t>(_scratch);
            mine[dest * XLITE_RDMA_QPS_MAX + q].rkey = _myRkeyQp[dest * XLITE_RDMA_QPS_MAX + q];
            mine[dest * XLITE_RDMA_QPS_MAX + q].pad = 0;
        }
    }
    MrExchange all[XLITE_CCL_MAX_RANK_SIZE * XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {};
    if (sock->AllGather(mine, sizeof(mine), all)) {
        return -EFAULT;
    }
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId) {
            continue;
        }
        const MrExchange *peerBlock =
            all + static_cast<uint64_t>(p) * XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX;
        _peerAddrQp[p * XLITE_RDMA_QPS_MAX] = peerBlock[0].addr;
        for (uint32_t q = 0; q < _qps; q++) {
            _peerRkeyQp[p * XLITE_RDMA_QPS_MAX + q] =
                peerBlock[_rankId * XLITE_RDMA_QPS_MAX + q].rkey;
        }
    }

    // build the persistent RdmaParam (ai info was host-filled by RaQpAiCreate)
    struct RdmaParam hParam = {};
    hParam.myRankId = _rankId;
    hParam.rankSize = _rankSize;
    hParam.capBytes = _capBytes;
    hParam.qps = _qps;
    hParam.localMr.addr = reinterpret_cast<uint64_t>(_scratch);
    _scratchBase = hParam.localMr.addr;  // host-visible copy for the post-launch check
    hParam.localMr.size = _scratchBytes;
    hParam.localMr.lkey = myMr.lkey;
    hParam.localMr.rkey = myMr.rkey;
    for (uint32_t i = 0; i < _rankSize * XLITE_RDMA_QPS_MAX; i++) {
        hParam.localLkeyQp[i] = _myLkeyQp[i];
    }
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId) {
            continue;
        }
        hParam.remoteMr[p].addr =
            reinterpret_cast<uint64_t>(_scratch);  // placeholder (kernel uses remoteMrQp)
        hParam.remoteMr[p].rkey = 0;
        for (uint32_t q = 0; q < _qps; q++) {
            const uint32_t idx = p * XLITE_RDMA_QPS_MAX + q;
            hParam.remoteMrQp[idx].addr = _peerAddrQp[p * XLITE_RDMA_QPS_MAX];
            hParam.remoteMrQp[idx].rkey = _peerRkeyQp[idx];
            const ai_data_plane_info &dp = _aiEdge[idx].data_plane_info;
            hParam.sq[idx].wqn = dp.sq.wqn;
            hParam.sq[idx].bufAddr = dp.sq.buf_addr;
            hParam.sq[idx].wqeSize = dp.sq.wqebb_size;
            hParam.sq[idx].depth = dp.sq.depth;
            hParam.sq[idx].headAddr = dp.sq.head_addr;
            hParam.sq[idx].tailAddr = dp.sq.tail_addr;
            hParam.sq[idx].dbHwVa = dp.sq.db_reg;
            hParam.sq[idx].sl = _qosSl;
            hParam.cq[idx].cqn = dp.scq.cqn;
            hParam.cq[idx].bufAddr = dp.scq.buf_addr;
            hParam.cq[idx].cqeSize = dp.scq.cqe_size;
            hParam.cq[idx].depth = dp.scq.depth;
            hParam.cq[idx].cqTailAddr = dp.scq.tail_addr;
            hParam.cq[idx].dbHwVa = dp.scq.db_reg;
        }
    }
    CHECK_ACL(aclrtMalloc((void **)&dParam, sizeof(struct RdmaParam), ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(dParam, sizeof(struct RdmaParam), &hParam, sizeof(hParam),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    return 0;
}

void XcclRdmaTransport::DestroyLink(uint32_t peer)
{
    for (uint32_t q = 0; q < XLITE_RDMA_QPS_MAX; q++) {
        const uint32_t idx = peer * XLITE_RDMA_QPS_MAX + q;
        if (_qpEdge[idx] != nullptr) {
            (void)g_ra.RaQpDestroy(_qpEdge[idx]);
            _qpEdge[idx] = nullptr;
        }
        if (_sockEdge[idx] != nullptr) {
            HccpSocketListenInfo li = {};
            li.handle = _sockEdge[idx];
            (void)g_ra.RaSocketListenStop(&li, 1);
            (void)g_ra.RaSocketDeinit(_sockEdge[idx]);
            _sockEdge[idx] = nullptr;
        }
    }
}

XcclRdmaTransport::~XcclRdmaTransport(void)
{
    Fini();
}

void XcclRdmaTransport::Fini(void)
{
    // Teardown order: QPs first (their WQE rings reference the scratch MR),
    // then libra, then the registered memory, then the host-side state.
    for (uint32_t p = 0; p < _rankSize; p++) {
        if (p == _rankId) {
            continue;
        }
        DestroyLink(p);
    }
    if (_rdmaHandle != nullptr && g_raLoaded) {
        _rdmaHandle = nullptr;
        // libra's device state is process-global: RaDeinit pairs with the
        // LAST transport's teardown — an earlier comm's cleanup must not pull
        // the NIC out from under a sibling transport (TP + DP hold separate
        // instances).
        if (g_raUsers > 0) {
            g_raUsers--;
        }
        if (g_raUsers == 0) {
            HccpRaInitConfig dc = {};
            dc.phyId = _myDevId;
            dc.nicPosition = NETWORK_OFFLINE;
            dc.hdcType = 6;
            (void)g_ra.RaDeinit(&dc);
        }
    }
    for (uint32_t i = 0; i < 2; i++) {
        if (postLaunchEvent[i] != nullptr) {
            (void)aclrtDestroyEvent(postLaunchEvent[i]);
            postLaunchEvent[i] = nullptr;
        }
        if (postLaunchHead[i] != nullptr) {
            (void)aclrtFreeHost(postLaunchHead[i]);
            postLaunchHead[i] = nullptr;
        }
    }
    if (dParam != nullptr) {
        (void)aclrtFree(dParam);
        dParam = nullptr;
    }
    if (_scratch != nullptr) {
        (void)aclrtFree(_scratch);
        _scratch = nullptr;
    }
}
