
/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_CCL_H_
#define _XLITE_CCL_H_

#include <cstdint>
#include <cstring>
#include <string>

#include "rdma_transport.h"

#define XLITE_CCL_MAX_RANK_SIZE 32
#define EXPORT_KEY_LEN 65

class XcclComm
{
public:
    XcclComm(uint32_t rankId, uint32_t rankSize) : _rankId(rankId), _rankSize(rankSize) {};
    ~XcclComm(void);
    // myNodeIp = this process's host IP (ETH) — gathered across the group so the
    // comm knows whether it spans nodes (dispatch: intra-node -> original xccl
    // self-kernels, cross-node -> RDMA transport, per-call fallback HCCL).
    // rdmaCclEnabled/rdmaForceIntra carry the runtime's parsed XLITE_RDMA_CCL /
    // XLITE_RDMA_FORCE_INTRA policy; together they gate the transport mount.
    int Init(const std::string &ip, uint32_t port, void *myXTensorPtr, char *myXTensorKey,
             const std::string &myNodeIp, bool rdmaCclEnabled, bool rdmaForceIntra);
    struct XcclParam *dParam = nullptr;  // device param pointer
    uint64_t generation = 1;
    // HCCP RoCE transport (env XLITE_RDMA_CCL=1); null when disabled.
    XcclRdmaTransport *_rdma = nullptr;
    [[nodiscard]] uint32_t RankSize(void) const
    {
        return _rankSize;
    }
    // True when every peer's IPC memory imported successfully (intra-node
    // groups). The xccl self-kernel path requires it; cross-node peers cannot
    // IPC-import, and per-call dispatch must fall through to HCCL for them.
    [[nodiscard]] bool IpcReady(void) const
    {
        return _ipcReady;
    }
    // True when the group spans hosts (some peer reported a different node IP).
    [[nodiscard]] bool CrossNode(void) const
    {
        return _crossNode;
    }
    // CCL capacity in bytes per chunk (bytes/rankSize) for the rdma path; 0 = off.
    [[nodiscard]] uint64_t RdmaChunkCap(void) const
    {
        return _rdma != nullptr ? _rdma->Capacity() / _rankSize : 0;
    }

private:
    uint32_t _rankId;
    uint32_t _rankSize;
    bool _ipcReady = false;
    bool _crossNode = false;
    void *_ipcXTensorMems[XLITE_CCL_MAX_RANK_SIZE] = {nullptr};
    char _ipcXTensorKeys[XLITE_CCL_MAX_RANK_SIZE][EXPORT_KEY_LEN];
    void *_ipcMems[XLITE_CCL_MAX_RANK_SIZE] = {nullptr};
    char _ipcKeys[XLITE_CCL_MAX_RANK_SIZE][EXPORT_KEY_LEN];
};

#endif
