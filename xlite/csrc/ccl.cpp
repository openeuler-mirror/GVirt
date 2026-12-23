/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include <cstdio>
#include <iostream>
#include <cstring>
#include <cstdio>
#include <memory>
#include "ascend.h"
#include "ccl.h"
#include "kernels/kernel_param.h"
#include "debug.h"
#include "sock.h"

#define XLITE_CCL_IPC_MEM_SIZE 2465792  // 2M

XcclComm::~XcclComm(void)
{
    if (_rdma != nullptr) {
        delete _rdma;
        _rdma = nullptr;
    }
    for (uint32_t rank = 0; rank < _rankSize; rank++) {
        if (rank == _rankId || _ipcXTensorMems[rank] == nullptr) {
            continue;
        }
        (void)aclrtIpcMemClose(_ipcXTensorKeys[rank]);
    }
    for (uint32_t rank = 0; rank < _rankSize; rank++) {
        if (rank == _rankId || _ipcMems[rank] == nullptr) {
            continue;
        }
        (void)aclrtIpcMemClose(_ipcKeys[rank]);
    }
    (void)aclrtFree(_ipcMems[_rankId]);
    (void)aclrtFree(dParam);
}

int XcclComm::Init(const std::string &ip, uint32_t port, void *myXTensorPtr, char *myXTensorKey,
                   const std::string &myNodeIp)
{
    int32_t pids[XLITE_CCL_MAX_RANK_SIZE];

    if (_rankSize == 1 || _rankSize > XLITE_CCL_MAX_RANK_SIZE) {
        return 0;
    }

    auto sock = std::make_unique<XSock>(_rankId, _rankSize, ip, port);

    // topology discovery: gather every member's host IP; any difference marks a
    // cross-node group (device IPC is host-local, so the self-kernel path is
    // out and per-call dispatch routes cross-node traffic to RDMA / HCCL)
    {
        uint32_t nodeIps[XLITE_CCL_MAX_RANK_SIZE] = {0};
        uint32_t myIp = 0;
        inet_pton(AF_INET, myNodeIp.c_str(), &myIp);
        sock->AllGather(&myIp, sizeof(myIp), nodeIps);
        char myStr[16];
        snprintf(myStr, sizeof(myStr), "%u.%u.%u.%u", myIp & 0xFF, (myIp >> 8) & 0xFF,
                 (myIp >> 16) & 0xFF, (myIp >> 24) & 0xFF);
        for (uint32_t rank = 0; rank < _rankSize; rank++) {
            if (nodeIps[rank] != myIp) {
                _crossNode = true;
            }
        }
        if (_crossNode) {
            XDebugStream s(_rankId, "ccl:Init");
            s << "group spans nodes (my host " << myStr << ") — intra-node peers use xccl "
              << "self-kernels, cross-node traffic uses RDMA/HCCL" << std::endl;
        }
    }

    _ipcXTensorMems[_rankId] = myXTensorPtr;
    memcpy(_ipcXTensorKeys[_rankId], myXTensorKey, EXPORT_KEY_LEN);
    sock->AllGather(_ipcXTensorKeys[_rankId], EXPORT_KEY_LEN, _ipcXTensorKeys);
    // Cross-node peers cannot IPC-import (device IPC is host-local) — skip the
    // doomed imports entirely and track via IpcReady().
    bool allIpc = true;
    if (_crossNode) {
        allIpc = false;
    } else {
        for (uint32_t rank = 0; rank < _rankSize; rank++) {
            if (rank == _rankId) {
                continue;
            }
            if (aclrtIpcMemImportByKey(&_ipcXTensorMems[rank], _ipcXTensorKeys[rank],
                                       ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS) !=
                ACL_SUCCESS) {
                XDebugStream s(_rankId, "ccl:Init");
                s << "IPC import of XTensor mem from rank " << rank << " failed" << std::endl;
                allIpc = false;
            }
        }
    }

    CHECK_ACL(aclrtMalloc(&_ipcMems[_rankId], XLITE_CCL_IPC_MEM_SIZE, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemset(_ipcMems[_rankId], XLITE_CCL_IPC_MEM_SIZE, 0, XLITE_CCL_IPC_MEM_SIZE));
    CHECK_ACL(aclrtIpcMemGetExportKey(_ipcMems[_rankId], XLITE_CCL_IPC_MEM_SIZE, _ipcKeys[_rankId],
                                      EXPORT_KEY_LEN, ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT));

    CHECK_ACL(aclrtDeviceGetBareTgid(&pids[_rankId]));
    sock->AllGather(&pids[_rankId], sizeof(int32_t), pids);
    CHECK_ACL(aclrtIpcMemSetImportPid(_ipcKeys[_rankId], pids, _rankSize));

    if (!_crossNode) {
        sock->AllGather(&_ipcKeys[_rankId], EXPORT_KEY_LEN, _ipcKeys);
        for (uint32_t rank = 0; rank < _rankSize; rank++) {
            if (rank == _rankId) {
                continue;
            }
            if (aclrtIpcMemImportByKey(&_ipcMems[rank], _ipcKeys[rank],
                                       ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS) !=
                ACL_SUCCESS) {
                XDebugStream s(_rankId, "ccl:Init");
                s << "IPC import of mem from rank " << rank << " failed" << std::endl;
                allIpc = false;
            }
        }
    }
    _ipcReady = allIpc;
    if (!allIpc && !_crossNode) {
        // Make the degradation diagnosable: an intra-node group whose IPC
        // imports failed silently loses every xccl self-kernel to HCCL
        // fallback — without this line the only symptom is slower collectives.
        XDebugStream s(_rankId, "ccl:Init");
        s << "IPC import failed on an intra-node group: xccl self-kernels "
          << "disabled, collectives fall back to HCCL" << std::endl;
    }

    struct XcclParam hParam;
    for (uint32_t rank = 0; rank < _rankSize; rank++) {
        hParam.ipcMems[rank] = reinterpret_cast<uint64_t>(_ipcMems[rank]);
        hParam.ipcXTensorMems[rank] = reinterpret_cast<uint64_t>(_ipcXTensorMems[rank]);
    }
    CHECK_ACL(aclrtMalloc((void **)&dParam, sizeof(struct XcclParam), ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(dParam, sizeof(struct XcclParam), &hParam, sizeof(struct XcclParam),
                          ACL_MEMCPY_HOST_TO_DEVICE));

    // Optional HCCP RoCE transport (env XLITE_RDMA_CCL=1). Uses the same
    // rendezvous socket while it is still alive; failure degrades to IPC-only.
    // Mount only for groups that can actually route RDMA: cross-node groups, or
    // XLITE_RDMA_FORCE_INTRA=1 validation runs. An intra-node group without the
    // override always policy-skips at dispatch (IpcReady), so mounting it would
    // strand 96MB of registered scratch + QP resources per rank per group.
    static const bool forceIntra = [] {
        const char *e = std::getenv("XLITE_RDMA_FORCE_INTRA");
        return e != nullptr && e[0] == '1';
    }();
    if (XcclRdmaTransport::Enabled() && (_crossNode || forceIntra)) {
        _rdma = new XcclRdmaTransport(_rankId, _rankSize);
        if (_rdma->Init(sock.get())) {
            XDebugStream s(_rankId, "ccl:Init");
            s << "rdma transport init failed" << std::endl;
            delete _rdma;
            _rdma = nullptr;
            if (_crossNode) {
                // A cross-node group with a half-mounted transport wedges on the
                // first collective: this side dispatches HCCL while peers
                // dispatch RDMA (stamps never arrive on either side). Fail loud
                // instead of silently degrading.
                throw std::runtime_error(
                    "rdma transport init failed on a cross-node group (env must be "
                    "consistent across all hosts)");
            }
        }
    }
    return 0;
}
