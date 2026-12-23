/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */

#include <cstdio>
#include <iostream>
#include <cstring>
#include <cerrno>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <netinet/in.h>
#include "sock.h"
#include "debug.h"

#define ERRNO_NEED_RETYR(errno) ((errno) == EAGAIN || (errno) == EINTR || (errno) == EWOULDBLOCK)

XSock::~XSock(void)
{
    if (_fd >= 0) {
        close(_fd);
    }

    if (_clientFds.empty()) {
        return;
    }

    for (uint32_t i = 1; i < _rankSize; i++) {
        if (_clientFds[i] >= 0) {
            close(_clientFds[i]);
        }
    }
}

int XSock::InitServer(void)
{
    _clientFds.resize(_rankSize, -1);
    _fd = socket(AF_INET, SOCK_STREAM, 0);
    if (_fd < 0) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "server socket create failed: " << strerror(errno) << std::endl;
        return -errno;
    }

    int reuse = 1;
    if (setsockopt(_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)) < 0) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "failed to set socket option: " << strerror(errno) << std::endl;
        return -errno;
    }

    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = inet_addr(_ip.c_str());
    addr.sin_port = htons(_port);
    if (bind(_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(sockaddr)) < 0) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "failed to bind server socket: " << strerror(errno) << std::endl;
        return -errno;
    }

    if (listen(_fd, static_cast<int>(_rankSize - 1)) == -1) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "failed to listen on server socket: " << strerror(errno) << std::endl;
        return -errno;
    }

    for (uint32_t i = 1; i < _rankSize; i++) {
        int clientFd = -1;
        int ret = 0;
        do {
            sockaddr_in clientAddr{};
            socklen_t clientAddrLen = sizeof(clientAddr);
            clientFd = accept(_fd, reinterpret_cast<sockaddr *>(&clientAddr), &clientAddrLen);
            ret = errno;
        } while (clientFd < 0 && ERRNO_NEED_RETYR(ret));

        if (clientFd < 0) {
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "accept failed: " << strerror(errno) << std::endl;
            return -ret;
        }

        uint32_t rank = 0;
        ret = Recv(clientFd, &rank, sizeof(rank));
        if (ret < 0) {
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "recv rank id failed" << std::endl;
            close(clientFd);
            return ret;
        }

        if (rank >= _rankSize || rank == 0 || _clientFds[rank] >= 0) {
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "recv invalid rank id" << std::endl;
            close(clientFd);
            return -EFAULT;
        }

        _clientFds[rank] = clientFd;
    }

    _inited = true;
    return 0;
}

int XSock::InitClient(void)
{
    _fd = socket(AF_INET, SOCK_STREAM, 0);
    if (_fd < 0) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "client socket create failed: " << strerror(errno) << std::endl;
        return -errno;
    }

    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = inet_addr(_ip.c_str());
    addr.sin_port = htons(_port);
    int retry = 0;
    bool success = false;
    while (retry < 100) {
        if (connect(_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(sockaddr)) < 0) {
            if (errno == ECONNREFUSED) {
                retry++;
                sleep(1);
                continue;
            }
            if (errno == EINTR) {
                continue;
            }
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "client connect failed: " << strerror(errno) << std::endl;
            break;
        }
        success = true;
        break;
    }
    if (!success) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "client connect timeout" << std::endl;
        return -EFAULT;
    }

    int ret = Send(_fd, &_rankId, sizeof(_rankId));
    if (ret < 0) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "client send rank id failed" << std::endl;
        return ret;
    }

    _inited = true;
    return 0;
}

int XSock::Init(void)
{
    if (_rankId != 0) {
        return InitClient();
    } else {
        return InitServer();
    }
}

int XSock::Recv(int fd, void *buf, uint32_t size)
{
    int ret = 0;
    uint32_t len = 0;
    uint32_t need_len = size;
    char *temp = static_cast<char *>(buf);

    while (len < size) {
        ret = static_cast<int>(recv(fd, temp + len, need_len, 0));
        if (ret < 0) {
            if (ERRNO_NEED_RETYR(errno)) {
                continue;
            }
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "recv failed: " << strerror(errno) << std::endl;
            return -errno;
        } else if (ret == 0) {
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "recv failed, connect reset by peer" << std::endl;
            return -ECONNRESET;
        }
        len += static_cast<uint32_t>(ret);
        need_len -= static_cast<uint32_t>(ret);
    }

    if (len != size) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "recv failed: size not match, got " << len << ", expected " << size << std::endl;
        return -EFAULT;
    }
    return 0;
}

int XSock::Send(int fd, void *buf, uint32_t size)
{
    int ret = 0;
    uint32_t len = 0;
    uint32_t need_len = size;
    char *temp = static_cast<char *>(buf);

    while (len < size) {
        ret = static_cast<int>(send(fd, temp + len, need_len, 0));
        if (ret < 0) {
            if (ERRNO_NEED_RETYR(errno)) {
                continue;
            }
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "send failed: " << strerror(errno) << std::endl;
            return -errno;
        } else if (ret == 0) {
            XDebugStream s(_rankId, std::string("sock:") + __func__);
            s << "send failed, connect reset by peer" << std::endl;
            return -ECONNRESET;
        }
        len += static_cast<uint32_t>(ret);
        need_len -= static_cast<uint32_t>(ret);
    }

    if (len != size) {
        XDebugStream s(_rankId, std::string("sock:") + __func__);
        s << "send failed: size not match, got " << len << ", expected " << size << std::endl;
        return -EFAULT;
    }
    return 0;
}

int XSock::Broadcast(void *buf, uint32_t size)
{
    if (!_inited && Init()) {
        return -EFAULT;
    }
    if (_rankId != 0) {
        return Recv(_fd, buf, size);
    } else {
        for (uint32_t rank = 1; rank < _rankSize; rank++) {
            if (Send(_clientFds[rank], buf, size) < 0) {
                return -EFAULT;
            }
        }
    }
    return 0;
}

int XSock::AllGather(void *buf, uint32_t size, void *allBuf)
{
    if (!_inited && Init()) {
        return -EFAULT;
    }
    if (_rankId != 0) {
        int ret = Send(_fd, buf, size);
        if (ret < 0) {
            return ret;
        }
        ret = Recv(_fd, allBuf, size * _rankSize);
        if (ret < 0) {
            return ret;
        }
    } else {
        // rank 0 must contribute its own value — callers may pass a recv buffer
        // that is not pre-seeded with their slot (guard the self-alias case).
        if (buf != allBuf) {
            memcpy(allBuf, buf, size);
        }
        for (uint32_t rank = 1; rank < _rankSize; rank++) {
            uint64_t offset = static_cast<uint64_t>(size) * rank;
            int ret =
                Recv(_clientFds[rank],
                     reinterpret_cast<void *>(reinterpret_cast<uint64_t>(allBuf) + offset), size);
            if (ret < 0) {
                return ret;
            }
        }
        for (uint32_t rank = 1; rank < _rankSize; rank++) {
            int ret = Send(_clientFds[rank], allBuf, size * _rankSize);
            if (ret < 0) {
                return ret;
            }
        }
    }
    return 0;
}
