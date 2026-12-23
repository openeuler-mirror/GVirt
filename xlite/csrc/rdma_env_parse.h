/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Pure host-side parsers for the RDMA transport's environment/discovery
 * inputs, extracted so they can be unit-tested without a device (see
 * tests/hosts/test_rdma_env_parse.cpp). Header-only; no NPU/ACL headers.
 */
#ifndef _XLITE_RDMA_ENV_PARSE_H_
#define _XLITE_RDMA_ENV_PARSE_H_

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// Parse "rank=ip,rank=ip,..." (XLITE_RDMA_DEV_IPS). Entries keep file order;
// malformed prefixes stop the parse (strtoul semantics: a non-numeric rank or
// a missing '=' ends the loop). Returns {} for unset/empty/garbage input.
inline std::vector<std::pair<uint32_t, std::string>> ParseDevIps(const char *env)
{
    std::vector<std::pair<uint32_t, std::string>> entries;
    const char *p = env != nullptr ? env : "";
    while (*p != '\0') {
        char *end = nullptr;
        unsigned long dev = strtoul(p, &end, 10);
        if (end == p || *end != '=') {
            break;
        }
        p = end + 1;
        const char *comma = strchr(p, ',');
        std::string ip(p, comma != nullptr ? static_cast<size_t>(comma - p) : strlen(p));
        entries.emplace_back(static_cast<uint32_t>(dev), ip);
        if (comma == nullptr) {
            break;
        }
        p = comma + 1;
    }
    return entries;
}

// Validate a parsed DEV_IPS table against the group size: the entry count must
// match rankSize and the keys must be exactly 0..rankSize-1 in ascending order
// (keys are rank ids, not die ids — die indices collide across hosts).
// Returns "" when valid, else a human-readable reason.
inline std::string DevIpsError(const std::vector<std::pair<uint32_t, std::string>> &entries,
                               uint32_t rankSize)
{
    if (entries.size() != static_cast<size_t>(rankSize)) {
        return "XLITE_RDMA_DEV_IPS entries=" + std::to_string(entries.size()) +
               ", rankSize=" + std::to_string(rankSize);
    }
    for (size_t i = 0; i < entries.size(); i++) {
        if (entries[i].first != i) {
            return "XLITE_RDMA_DEV_IPS keys must be rank ids 0.." + std::to_string(rankSize - 1) +
                   " in ascending order (got key " + std::to_string(entries[i].first) +
                   " at position " + std::to_string(i) + ")";
        }
    }
    return "";
}

// Scan text for the first plausible dotted-quad IPv4 address (hccn_tool output
// carries labels/whitespace around the address). Each octet: 1-3 digits,
// value <= 255; the address must terminate at end/whitespace/comma — "1.2.3.4"
// inside "1.2.3.4.5" does not count. Returns "" when nothing matches.
inline std::string ParseFirstIpv4(const char *buf, size_t n)
{
    const char *p = buf;
    while (static_cast<size_t>(p - buf) < n) {
        if (isdigit(static_cast<unsigned char>(*p)) != 0) {
            unsigned v[4] = {0};
            const char *q = p;
            int ok = 1;
            for (int i = 0; i < 4; i++) {
                int d = 0;
                while (isdigit(static_cast<unsigned char>(*q)) != 0 && d < 3) {
                    v[i] = v[i] * 10U + static_cast<unsigned>(*q - '0');
                    q++;
                    d++;
                }
                if (v[i] > 255U || d == 0) {
                    ok = 0;
                    break;
                }
                if (i < 3) {
                    if (*q != '.') {
                        ok = 0;
                        break;
                    }
                    q++;
                }
            }
            if (ok != 0 && (*q == '\0' || *q == ' ' || *q == '\n' || *q == '\r' || *q == ',')) {
                char ip[16];
                int sn = snprintf(ip, sizeof(ip), "%u.%u.%u.%u", v[0], v[1], v[2], v[3]);
                if (sn < 0 || sn >= static_cast<int>(sizeof(ip))) {
                    return "";
                }
                return {ip};
            }
        }
        p++;
    }
    return "";
}

#endif  // _XLITE_RDMA_ENV_PARSE_H_
