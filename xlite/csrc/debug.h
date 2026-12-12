/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Centralized debug module for xlite.
 *
 * Responsibilities:
 *   1. Provide rank-aware, color-coded, single-flush (atomic) printing so that
 *      multi-rank / multi-thread output never interleaves mid-line.
 *   2. Host the XDEBUG_* tensor inspection ops so they can consult
 *      Runtime.debug at run time.
 */
#ifndef _XLITE_DEBUG_H_
#define _XLITE_DEBUG_H_

#ifdef XLITE_DEBUG_ON_ALL
#ifndef XLITE_DEBUG_ON
#define XLITE_DEBUG_ON
#endif
#ifndef XLITE_DEBUG_ON_FORWARD
#define XLITE_DEBUG_ON_FORWARD
#endif
#ifndef XLITE_DEBUG_ON_TUNER
#define XLITE_DEBUG_ON_TUNER
#endif
#ifndef XLITE_DEBUG_ON_GETTENSOR
#define XLITE_DEBUG_ON_GETTENSOR
#endif
#ifndef XLITE_DEBUG_ON_MISC
#define XLITE_DEBUG_ON_MISC
#endif
#endif

#ifdef XLITE_DEBUG_ON_BASE
#ifndef XLITE_DEBUG_ON
#define XLITE_DEBUG_ON
#endif
#endif

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "base.h"
#ifdef XLITE_DEBUG_ON
#include "runtime.h"
#endif

/* ---- color helpers ------------------------------------------------------- */

// Each non-Reset enumerator's underlying value IS its xterm 256-color palette index
// (a light shade chosen to read well on a black background); AnsiColor builds the
// escape from that value directly, so the index lives only in the enum definition.
enum class XDebugColor {
    Red = 210,      // light red
    Orange = 215,   // light orange
    Yellow = 221,   // light yellow
    Green = 156,    // light green
    Cyan = 153,     // light cyan
    Blue = 117,     // light blue (brighter than the old ANSI 34)
    Magenta = 183,  // light magenta
    Pink = 218,     // light pink
    Reset = 0,      // terminal reset; not a rank color
};

// Ordered palette of the real rank colors (every enumerator except Reset).
// This is the single source of truth for the rank-color set and its size.
inline constexpr XDebugColor kXDebugPalette[] = {
    XDebugColor::Red,  XDebugColor::Orange, XDebugColor::Yellow,  XDebugColor::Green,
    XDebugColor::Cyan, XDebugColor::Blue,   XDebugColor::Magenta, XDebugColor::Pink};

// Derived from kXDebugPalette so adding/removing a color needs no manual count sync.
constexpr size_t XDebugColorCount()
{
    return sizeof(kXDebugPalette) / sizeof(kXDebugPalette[0]);
}

// The static thread_local buffer makes returning a const char* safe.
inline const char *AnsiColor(XDebugColor c)
{
    if (c == XDebugColor::Reset) {
        return "\033[0m";
    }
    // 256-color foreground: "\033[38;5;<idx>m" -- idx is the enum value (0..255).
    static thread_local char buf[16];
    int idx = static_cast<int>(c);
    int n = std::snprintf(buf, sizeof(buf), "\033[38;5;%dm", idx);
    return (n > 0) ? buf : "";
}

// The divisor XDebugColorCount() is derived from kXDebugPalette, so it tracks palette edits.
inline XDebugColor RankColor(uint32_t rankId)
{
    return kXDebugPalette[rankId % XDebugColorCount()];
}

/* "R<rank>" tag (no color codes). */
inline std::string RankTag(uint32_t rankId)
{
    return "(R" + std::to_string(rankId) + ")";
}

/* ---- atomic print primitives -------------------------------------------- */

// Emit one debug line atomically (single write + flush, process-wide mutex) so
// concurrent threads/ranks never interleave; a trailing newline is ensured.
// hasRank prefixes "R<rank> <info>: " colored by RankColor, or overrideColor when
// set (not Reset) — handy to force, say, red for errors regardless of rank.
void XDebugLog(bool hasRank, uint32_t rankId, const std::string &info, const std::string &body,
               XDebugColor overrideColor = XDebugColor::Reset);

// RAII stream: accumulate with <<, flush atomically on destruction (rank tag + color
// included); an empty stream emits nothing. rankId is optional — use the no-rank
// constructor where no runtime context exists; .color(...) overrides the rank color
// (Reset is the "no override" sentinel, so passing it is a no-op).
class XDebugStream
{
public:
    // Rank-aware: output prefixed with colored "R<rank> <info>: ".
    XDebugStream(uint32_t rankId, std::string info = "", bool condition = true)
        : _hasRank(true), _rankId(rankId), _info(std::move(info)), _condition(condition)
    {
    }
    // No rank available: output prefixed with "<info>: " (no color, no R-tag).
    explicit XDebugStream(std::string info = "", bool condition = true)
        : _hasRank(false), _rankId(0), _info(std::move(info)), _condition(condition)
    {
    }
    ~XDebugStream()
    {
        if (_condition && !_oss.str().empty()) {
            XDebugLog(_hasRank, _rankId, _info, _oss.str(), _overrideColor);
        }
    }

    // non-copyable, non-movable (flushes mutex-protected output on destruction)
    XDebugStream(const XDebugStream &) = delete;
    XDebugStream &operator=(const XDebugStream &) = delete;
    XDebugStream(XDebugStream &&) = delete;
    XDebugStream &operator=(XDebugStream &&) = delete;

    // Override the rank-derived color. `c` must not be Reset (Reset is the
    // "no override" sentinel; passing it is a no-op).
    XDebugStream &color(XDebugColor c)
    {
        if (c != XDebugColor::Reset) {
            _overrideColor = c;
        }
        return *this;
    }

    template <typename T>
    std::ostringstream &operator<<(const T &v)
    {
        _oss << v;
        return _oss;
    }

    // Access the underlying stream for functions taking std::ostream& (e.g.
    // XTensor::Print); output written this way still flushes atomically on destruction.
    std::ostringstream &stream()
    {
        return _oss;
    }

private:
    bool _hasRank;
    uint32_t _rankId;
    std::string _info;
    bool _condition = true;                           // default: print
    XDebugColor _overrideColor = XDebugColor::Reset;  // Reset => use rank color
    std::ostringstream _oss;
};

/* ---------- debug tensor ops -------------------------------- */
// Debug inspection entry points, used across model.cpp/op.cpp via the XDEBUG_* macros
// below. Each op, when active: gates on a process-wide debug flag (defaulted OFF; set
// per-call with XDebugSetState / XDEBUG_SET_STATE to fold in a dynamic condition, e.g.
// rank/layer narrowing), synchronizes the runtime stream before reading device memory,
// and runs the inspection (Print / PrintPtr / Save) plus a CheckNanInf pass into the
// SAME stream so they flush together as one atomic, rank-tagged, colored line. The
// optional threshold (forwarded to CheckNanInf; -1.0 disables the large-value check)
// is a default argument on the XDebug* functions, so each macro has a single form.
// Categorized control — the XLITE_DEBUG_ON env var is parsed into macros by
// CMakeLists.txt (env grammar lives there):
//   XLITE_DEBUG_ON            shared debug infra (XDebugStream/XDebugLog, the
//                            XDebug* impls in debug.cpp, torch include, Save in
//                            base.*); every category needs it.
//   XLITE_DEBUG_ON_FORWARD    XDEBUG_PRINT* / XDEBUG_SET_STATE macros are real
//                            (else empty); model.cpp's live forward prints compile
//                            to nothing without it, keeping forward independent
//                            of tuner/gettensor.
//   XLITE_DEBUG_ON_TUNER / _GETTENSOR / _MISC    #ifdef blocks in auto_tuner.cpp /
//                            base.cpp / _C.cpp.
#ifdef XLITE_DEBUG_ON
void XDebugSetState(bool condition);
void XDebugPrintLog(XRuntime &rt, const char *header, const char *str);
void XDebugPrintOffset(XRuntime &rt, XTensor &h, const char *header);
void XDebugPrint(XRuntime &rt, XTensor &h, const char *header, float threshold = -1.0f);
void XDebugPrintRowsCols(XRuntime &rt, XTensor &h, const char *header, uint32_t rows, uint32_t cols,
                         float threshold = -1.0f);
void XDebugPrintPtr(XRuntime &rt, XTensor &h, const char *header, std::vector<size_t> &subShape,
                    enum XDtype subDtype, float threshold = -1.0f);
void XDebugCheckNanInf(XRuntime &rt, XTensor &h, const char *header, float threshold = -1.0f);
void XDebugDumpXTensor(XRuntime &rt, XTensor &h, const std::string &path);
#define XDEBUG_LOG(rt, str) XDebugLog(true, (rt).rankId(), "", (str))
#else
#define XDEBUG_LOG(rt, str)
#endif

/* ---- forward category: print/inspect macros ----------------------------- */
// Real only when BOTH XLITE_DEBUG_ON (base, for the XDebug* impls they call) and
// XLITE_DEBUG_ON_FORWARD are defined; otherwise they compile to nothing.
#if defined(XLITE_DEBUG_ON) && defined(XLITE_DEBUG_ON_FORWARD)
#define XDEBUG_SET_STATE(condition) XDebugSetState((condition))
#define XDEBUG_PRINT_LOG(rt, header, str) XDebugPrintLog((rt), (header), (str))
#define XDEBUG_PRINT_OFFSET(rt, h, header) XDebugPrintOffset((rt), (h), (header))
#define XDEBUG_PRINT(rt, h, header) XDebugPrint((rt), (h), (header))
#define XDEBUG_PRINT_X(rt, h, header, threshold) XDebugPrint((rt), (h), (header), (threshold))
#define XDEBUG_PRINT_ROWS_COLS(rt, h, header, rows, cols) \
    XDebugPrintRowsCols((rt), (h), (header), (rows), (cols))
#define XDEBUG_PRINT_ROWS_COLS_X(rt, h, header, rows, cols, threshold) \
    XDebugPrintRowsCols((rt), (h), (header), (rows), (cols), (threshold))
#define XDEBUG_PRINT_PTR(rt, h, header, subShape, subDtype) \
    XDebugPrintPtr((rt), (h), (header), (subShape), (subDtype))
#define XDEBUG_PRINT_PTR_X(rt, h, header, subShape, subDtype, threshold) \
    XDebugPrintPtr((rt), (h), (header), (subShape), (subDtype), (threshold))
#define XDEBUG_CHECK_NAN_INF(rt, h, header) XDebugCheckNanInf((rt), (h), (header))
#define XDEBUG_CHECK_NAN_INF_X(rt, h, header, threshold) \
    XDebugCheckNanInf((rt), (h), (header), (threshold))
#define XDEBUG_DUMP_XTENSOR(rt, h, path) XDebugDumpXTensor((rt), (h), (path))
#else
#define XDEBUG_SET_STATE(condition)
#define XDEBUG_PRINT_LOG(rt, header, str)
#define XDEBUG_PRINT_OFFSET(rt, h, header)
#define XDEBUG_PRINT(rt, h, header)
#define XDEBUG_PRINT_X(rt, h, header, threshold)
#define XDEBUG_PRINT_ROWS_COLS(rt, h, header, rows, cols)
#define XDEBUG_PRINT_ROWS_COLS_X(rt, h, header, rows, cols, threshold)
#define XDEBUG_PRINT_PTR(rt, h, header, subShape, subDtype)
#define XDEBUG_PRINT_PTR_X(rt, h, header, subShape, subDtype, threshold)
#define XDEBUG_CHECK_NAN_INF(rt, h, header)
#define XDEBUG_CHECK_NAN_INF_X(rt, h, header, threshold)
#define XDEBUG_DUMP_XTENSOR(rt, h, path)
#endif

#endif
