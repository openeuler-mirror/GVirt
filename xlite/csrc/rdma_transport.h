/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_RDMA_TRANSPORT_H_
#define _XLITE_RDMA_TRANSPORT_H_

#include <cstdint>
#include <string>
#include <arpa/inet.h>
#include "acl/acl.h"
#include "kernels/kernel_param.h"

class XSock;

// ── HCCP structs: minimal copies from shmem dl_hccp_def.h (read-only ABI
//    contract reference; layout pinned by libra.so, not by this file) ──
constexpr uint32_t HCCP_SOCK_CONN_TAG_SIZE = 192;
enum HccpNetworkMode { NETWORK_PEER_ONLINE = 0, NETWORK_OFFLINE = 1, NETWORK_ONLINE = 2 };
union HccpIpAddr {
    struct in_addr addr;
    struct in6_addr addr6;
};
struct HccpRaInitConfig {
    uint32_t phyId;
    uint32_t nicPosition;
    int hdcType;
};
struct HccpRdevInitInfo {
    int mode;
    uint32_t notifyType;
    bool enabled910aLite;
    bool disabledLiteThread;
    bool enabled2mbLite;
};
struct HccpRdev {
    uint32_t phyId;
    int family;
    HccpIpAddr localIp;
};
struct HccpMrInfo {
    void *addr;
    unsigned long long size;
    int access;
    unsigned int lkey;
    unsigned int rkey;
};
struct HccpCqExtAttr {
    int sendCqDepth;
    int recvDqDepth;
    int sendCqCompVector;
    int recvCqCompVector;
};
enum HccpIbvQpType { HCCP_IBV_QPT_RC = 2 };
struct HccpIbvQpCap {
    uint32_t max_send_wr, max_recv_wr, max_send_sge, max_recv_sge, max_inline_data;
};
struct HccpIbvQpInitAttr {
    void *qp_context;
    void *send_cq;
    void *recv_cq;
    void *srq;
    HccpIbvQpCap cap;
    HccpIbvQpType qp_type;
    int sq_sig_all;
};
union ai_data_plane_cstm_flag {
    struct {
        uint32_t cq_cstm : 1;
        uint32_t reserved : 31;
    } bs;
    uint32_t value;
};
struct HccpQpExtAttrs {
    int qpMode;
    HccpCqExtAttr cqAttr;
    HccpIbvQpInitAttr qp_attr;
    int version;
    int mem_align;
    uint32_t udp_sport;
    ai_data_plane_cstm_flag data_plane_flag;
    uint32_t reserved[29];
};
struct ai_data_plane_wq {
    unsigned wqn;
    unsigned long long buf_addr;
    unsigned int wqebb_size;
    unsigned int depth;
    unsigned long long head_addr, tail_addr, swdb_addr, db_reg;
    unsigned int reserved[8];
};
struct ai_data_plane_cq {
    unsigned int cqn;
    unsigned long long buf_addr;
    unsigned int cqe_size, depth;
    unsigned long long head_addr, tail_addr, swdb_addr, db_reg;
    unsigned int reserved[2];
};
struct ai_data_plane_info {
    ai_data_plane_wq sq, rq;
    ai_data_plane_cq scq, rcq;
    unsigned int reserved[8];
};
struct HccpAiQpInfo {
    unsigned long long aiQpAddr;
    unsigned int sqIndex, dbIndex;
    unsigned long long ai_scq_addr, ai_rcq_addr;
    ai_data_plane_info data_plane_info;
};
struct HccpSocketListenInfo {
    void *handle;
    unsigned int port;
    unsigned int phase;
    unsigned int err;
};
struct HccpSocketConnectInfo {
    void *handle;
    HccpIpAddr remoteIp;
    unsigned int port;
    char tag[HCCP_SOCK_CONN_TAG_SIZE];
};
struct HccpSocketInfo {
    void *handle;
    void *fd;
    HccpIpAddr remoteIp;
    int status;
    char tag[HCCP_SOCK_CONN_TAG_SIZE];
};
struct HccpSocketWhiteListInfo {
    HccpIpAddr remoteIp;
    uint32_t connLimit;
    char tag[HCCP_SOCK_CONN_TAG_SIZE];
};
struct HccpQosAttr {
    unsigned char tc, sl;
    unsigned char reserved[6];
};

// HCCP (libra.so) RoCE transport for the standalone ccl kernels (the RDMA
// path behind XLITE_RDMA_CCL=1).
// Correctness-first full mesh: one socket per edge, one ACTIVE QP per rank per
// edge (both endpoints create a QP — CM handshake needs both), one pre-registered
// scratch MR per rank (slots + sendArea + rsRecv + agRecv), (addr, rkey) exchanged
// over the comm's XSock rendezvous. No per-call host registration; per-call host
// work = one launch (same shape as the existing xccl kernel path).
//
// Configuration (env, set identically on every rank by the launcher):
//   XLITE_RDMA_CCL=1                  enable this transport (default off)
//   XLITE_RDMA_DEV_IPS="0=ip0,1=ip1,..."  OPTIONAL rank→RoCE-IP override (key =
//                                     GLOBAL rank id, exactly 0..rankSize-1
//                                     ascending). Default: auto — each rank
//                                     discovers its own die's IP via hccn_tool
//                                     and the table is built over the rendezvous
//                                     (cross-machine safe, zero config).
//   XLITE_RDMA_PORT_BASE=31000        HCCP socket edge ports (base + min*N + max)
//   XLITE_RDMA_SCRATCH_MB=96          per-rank scratch MB (send capacity = (MB-256B)/5
//                                     per call, before the 32B chunk alignment)
class XcclRdmaTransport
{
public:
    XcclRdmaTransport(uint32_t rankId, uint32_t rankSize) : _rankId(rankId), _rankSize(rankSize) {};
    ~XcclRdmaTransport(void);
    // sock = the comm's rendezvous socket (already connected; reused for the
    // seed/listening-barrier/MR exchanges).
    int Init(XSock *sock);
    void Fini(void);

    static bool Enabled(void);
    [[nodiscard]] uint64_t Capacity(void) const
    {
        return _capBytes;
    }
    // Host copy of the scratch base captured at SetupScratchAndParam: the
    // post-launch check must read this value, never dereference the device
    // pointer on the host (device VA is not host-mapped in general).
    [[nodiscard]] uint64_t ScratchBase(void) const
    {
        return _scratchBase;
    }
    // Monotone poison set by the post-launch check when the kernel fail flag is
    // observed: the RDMA path on this group is finished — further calls fail
    // fast (see RdmaPostLaunchCheck; no latch-to-HCCL conversion, which would
    // let ranks split between backends and hang the collective).
    bool failLatched = false;
    // Per-transport double-buffered pinned scratch-head snapshots for the
    // async post-launch check, each gated by its own completion event (the
    // host only reads a snapshot whose D2H has landed — no torn reads).
    // MUST be per-transport, not a function static: a process can hold several
    // RDMA comms (TP + DP + ...), and shared buffers would let one group's
    // fail flag latch another group (false poison).
    uint32_t *postLaunchHead[2] = {nullptr, nullptr};
    aclrtEvent postLaunchEvent[2] = {nullptr, nullptr};
    uint32_t postLaunchSlot = 0;
    struct RdmaParam *dParam = nullptr;

private:
    int LoadLibra(void);
    int SetupLinks(XSock *sock);
    int SetupScratchAndParam(XSock *sock);
    void DestroyLink(uint32_t peer);

    uint32_t _rankId;
    uint32_t _rankSize;
    uint32_t _myDevId = 0;
    std::string _rankIps[XLITE_CCL_MAX_RANK_SIZE];
    uint64_t _capBytes = 0;
    // libra handles (per peer; index = peer rank)
    void *_rdmaHandle = nullptr;
    void *_sockEdge[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {nullptr};
    void *_qpEdge[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {nullptr};
    HccpAiQpInfo _aiEdge[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {};
    uint32_t _qps = 1;
    bool _autoIps = false;  // no XLITE_RDMA_DEV_IPS: discover via hccn_tool + AllGather
    uint32_t _myLkeyQp[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {0};
    uint32_t _myRkeyQp[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {0};
    uint32_t _peerRkeyQp[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {0};
    uint64_t _peerAddrQp[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX] = {0};
    void *_scratch = nullptr;
    uint64_t _scratchBytes = 0;
    uint64_t _scratchBase = 0;
    unsigned char _qosSl = 4;
};

#endif
