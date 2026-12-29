/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Host-only unit tests for csrc/rdma_env_parse.h (pure parsers, no NPU).
 * Build & run:  cmake --build build --target rdma_env_parse_test
 * (the target compiles and executes this file; exit code 0 = all pass)
 */
#include "rdma_env_parse.h"

#include <cstdio>
#include <cstring>

static int g_failures = 0;

#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                     \
            g_failures++;                                                                              \
        }                                                                                              \
    } while (0)

static void TestParseDevIps()
{
    auto v = ParseDevIps("0=1.2.3.4,1=5.6.7.8");
    CHECK(v.size() == 2);
    CHECK(v[0].first == 0 && v[0].second == "1.2.3.4");
    CHECK(v[1].first == 1 && v[1].second == "5.6.7.8");

    CHECK(ParseDevIps("0=4.130.5.92,").size() == 1);          // trailing comma tolerated
    CHECK(ParseDevIps("0=4.130.5.92").size() == 1);           // no trailing comma
    CHECK(ParseDevIps(nullptr).empty());                      // unset env
    CHECK(ParseDevIps("").empty());                           // empty env
    CHECK(ParseDevIps("garbage").empty());                    // no '=' after rank
    CHECK(ParseDevIps("=1.2.3.4").empty());                   // empty rank
    CHECK(ParseDevIps("x1=1.2.3.4").empty());                 // non-numeric rank
    auto w = ParseDevIps("0=");
    CHECK(w.size() == 1 && w[0].second.empty());              // empty ip tolerated by parse
}

static void TestDevIpsError()
{
    std::vector<std::pair<uint32_t, std::string>> ok8;
    for (uint32_t i = 0; i < 8; i++) {
        ok8.emplace_back(i, "4.130.0." + std::to_string(i));
    }
    CHECK(DevIpsError(ok8, 8).empty());                       // keys 0..7 ascending: valid

    CHECK(!DevIpsError(ok8, 16).empty());                     // count mismatch

    std::vector<std::pair<uint32_t, std::string>> dieKeys;
    for (uint32_t i = 0; i < 8; i++) {
        dieKeys.emplace_back(i + 8, "4.130.0." + std::to_string(i));  // die-id keys (historic bug)
    }
    std::string err = DevIpsError(dieKeys, 8);
    CHECK(err.find("rank ids") != std::string::npos);         // rejected with guidance

    std::vector<std::pair<uint32_t, std::string>> swapped;
    swapped.emplace_back(1, "1.1.1.1");
    swapped.emplace_back(0, "2.2.2.2");
    CHECK(!DevIpsError(swapped, 2).empty());                  // out of order
}

static void TestParseFirstIpv4()
{
    // hccn_tool-style output with labels and whitespace
    char noisy[128];
    snprintf(noisy, sizeof(noisy), "ip : %s\nnetdev : xxx\n", "192.168.0.122");
    CHECK(ParseFirstIpv4(noisy, strlen(noisy)) == "192.168.0.122");

    CHECK(ParseFirstIpv4("4.130.5.92", 9) == "4.130.5.92");   // bare address, exact length
    // Octet overflow / non-terminating candidates make the scanner SHIFT one
    // character and retry — a valid address may still be found further in
    // (original DiscoverDieIp semantics, preserved verbatim):
    CHECK(ParseFirstIpv4("256.1.1.1", 9) == "56.1.1.1");
    CHECK(ParseFirstIpv4("1.2.3.4.5", 9) == "2.3.4.5");
    CHECK(ParseFirstIpv4("1.2.3", 5).empty());                // three octets only
    CHECK(ParseFirstIpv4("..1.2.3.4", 8) == "1.2.3.4");       // leading junk skipped
    CHECK(ParseFirstIpv4("ip,10.0.0.1,more", 16) == "10.0.0.1");  // comma-terminated
    CHECK(ParseFirstIpv4("no ip here", 10).empty());
    CHECK(ParseFirstIpv4("", 0).empty());
}

int main()
{
    TestParseDevIps();
    TestDevIpsError();
    TestParseFirstIpv4();
    if (g_failures != 0) {
        printf("rdma_env_parse_test: %d FAILURES\n", g_failures);
        return 1;
    }
    printf("rdma_env_parse_test: ALL PASS\n");
    return 0;
}
