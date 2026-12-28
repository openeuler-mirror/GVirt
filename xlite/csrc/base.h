/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_BASE_H_
#define _XLITE_BASE_H_

#ifdef XLITE_DEBUG_ON
#include <torch/torch.h>
#endif
#include <cstdio>
#include <iostream>
#include <vector>
#include <string>
#include <functional>
#include <numeric>
#include <list>
#include <optional>
#include <cstdint>
#include <complex>
#include <algorithm>

#define ROUND_UP(x, y) ((((x) + ((y) - 1)) / (y)) * (y))
#define DIV_ROUND_UP(x, y) (((x) + ((y) - 1)) / (y))
#define ROUND_DOWN(x, y) (((x) / (y)) * (y))

#define MB_BIT 20
// Dynamic-tensor slot cap; exhaustion throws "dynamic tensor too many". Keep
// above DummyRun's peak: real serving interleave (mixed-lens prefill + MoE
// dispatch is the known peak) holds more live tensors than probes measure.
#define XLITE_MAX_NUM_DYNAMIC_TENSOR 256
#define XLITE_TENSOR_ALIGN 1024
#define XLITE_TENSOR_ALIGN_BIT 8192  // XLITE_TENSOR_ALIGN * 8

#define DBG_LOC            \
    DebugSrcLoc            \
    {                      \
        __func__, __LINE__ \
    }
#define UNKNOWN_DBG_LOC DebugSrcLoc{"unknown", -1}

#define DBG_PREFIX (std::string(__func__) + ": ")
#define XT_STR(x) ((x).ToStr(#x) + ", ")

typedef void *aclrtStream;

enum XDtype {
    BIT1,
    INT4,
    INT8,
    INT32,
    INT64,
    FP16,
    BF16,
    FP32,
    CPLXF,
    // Append-only: XDtype values reach traces/saved metadata. FP8_E4M3 = fp8_e4m3fn_t
    // (dav_3510-only cube dtype, issue #47 T5); E8M0 = MXFP8 e8m0 scale codes (Phase B1).
    FP8_E4M3,
    UINT8,
    E8M0,
    MAX_XDTYPE,
};

enum XTensorType {
    XTENSOR_STATIC,
    XTENSOR_DYNAMIC,
    MAX_XTENSOR_TYPE,
};

enum XRopeType {
    NORMAL,
    INPLACE,
    MIX,
};

enum QuantType {
    UNKNOWN_QUANT,
    NO_QUANT,
    STATIC_QUANT,
    DYNAMIC_QUANT,
};

typedef struct DebugSrcLoc {
    const char *func;
    int line;

    [[nodiscard]] std::string ToStr() const
    {
        return line >= 0 ? std::string(func) + ":" + std::to_string(line) + ":" : std::string("");
    }
} DebugSrcLoc;

inline const char *XDtypeStr(enum XDtype dtype)
{
    switch (dtype) {
        case BIT1:
            return "BIT1";
        case INT4:
            return "INT4";
        case INT8:
            return "INT8";
        case INT32:
            return "INT32";
        case INT64:
            return "INT64";
        case FP16:
            return "FP16";
        case BF16:
            return "BF16";
        case FP32:
            return "FP32";
        case CPLXF:
            return "CPLXF";
        case FP8_E4M3:
            return "FP8_E4M3";
        case UINT8:
            return "UINT8";
        case E8M0:
            return "E8M0";
        default:
            return "unknown";
    }
}

inline const char *XTensorTypeStr(enum XTensorType type)
{
    switch (type) {
        case XTENSOR_STATIC:
            return "static";
        case XTENSOR_DYNAMIC:
            return "dynamic";
        default:
            return "unknown";
    }
}

size_t inline XDtypeBit(enum XDtype dtype)
{
    switch (dtype) {
        case BIT1:
            return 1;
        case INT4:
            return 4;
        case INT8:
        case FP8_E4M3:
        case UINT8:
        case E8M0:
            return 8;
        case FP16:
        case BF16:
            return 16;
        case INT32:
        case FP32:
            return 32;
        case INT64:
        case CPLXF:
            return 64;
        default:
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                     ": unknown data type " + std::to_string(dtype));
    }
}

inline std::string ToSizeStr(size_t size)
{
    if (size < (1 << 10)) {
        return std::to_string(size) + "B";
    } else if (size < (1 << 20)) {
        return std::to_string(size >> 10) + "KB";
    } else {
        return std::to_string(size >> 20) + "MB";
    }
}

// Deduce the row-major contiguous stride for a shape: stride[i] = product of shape[i+1:],
// last dim 1. An empty shape yields an empty stride.
inline std::vector<size_t> ContiguousStride(const std::vector<size_t> &shape)
{
    if (shape.empty()) {
        return {};
    }
    std::vector<size_t> stride(shape.size(), 1);
    for (size_t i = shape.size() - 1; i > 0; i--) {
        stride[i - 1] = stride[i] * shape[i];
    }
    return stride;
}

#ifdef XLITE_DEBUG_ON
at::ScalarType inline ToScalarType(enum XDtype dtype)
{
    switch (dtype) {
        case BIT1:
            return at::ScalarType::Bool;
        case INT8:
            return at::ScalarType::Char;
        case FP8_E4M3:
            return at::ScalarType::Float8_e4m3fn;
        case UINT8:
        case E8M0:
            return at::ScalarType::Byte;
        case FP16:
            return at::ScalarType::Half;
        case BF16:
            return at::ScalarType::BFloat16;
        case FP32:
            return at::ScalarType::Float;
        case INT32:
            return at::ScalarType::Int;
        case INT64:
        case CPLXF:
            return at::ScalarType::Long;
        default:
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                     ": unsupported data type " + std::to_string(dtype));
    }
}
#endif

bool inline isEnvironmentVariableTrue(const char *env_value_cstr)
{
    if (env_value_cstr == nullptr) {
        return false;
    }

    std::string env_value = env_value_cstr;
    for (size_t i = 0; i < env_value.size(); ++i) {
        env_value[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(env_value[i])));
    }

    return env_value == "true" || env_value == "1" || env_value == "yes" || env_value == "on";
}

bool inline isEnvironmentVariableFalse(const char *env_value_cstr)
{
    if (env_value_cstr == nullptr) {
        return false;
    }

    std::string env_value = env_value_cstr;
    for (size_t i = 0; i < env_value.size(); ++i) {
        env_value[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(env_value[i])));
    }

    return env_value == "false" || env_value == "0" || env_value == "no" || env_value == "off";
}

class XTensorPool;
class XTensor
{
public:
    XTensor() {};
    XTensor(std::vector<size_t> shape, enum XDtype dtype, void *ptr,
            std::optional<std::vector<size_t>> stride = std::nullopt);
    XTensor &Init(std::vector<size_t> shape, enum XDtype dtype, void *ptr,
                  std::optional<std::vector<size_t>> stride = std::nullopt);
    // The os parameter lets callers (e.g. the debug module) capture the output into a
    // stream so it can be flushed atomically with a rank/color prefix. Defaults to
    // std::cout to keep legacy direct callers unchanged.
    void Print(const char *name = "", uint32_t nRow = 6, uint32_t nCol = 6,
               std::ostream &os = std::cout, const char *endingNote = "");
    void PrintPtr(const char *name, std::vector<size_t> &subShape, enum XDtype subDtype,
                  uint32_t nRow = 6, uint32_t nCol = 6, std::ostream &os = std::cout,
                  const char *endingNote = "");
    XTensor &Memset(int32_t value, aclrtStream stream = nullptr, size_t offset = 0,
                    bool roundUp = false);
    std::string ToStr(const char *name = "") const;
    XTensor &View(std::vector<size_t> shape);
    XTensor &View(enum XDtype type);
    XTensor &View(size_t newDim, uint32_t dim = 0);
    XTensor &SliceView(size_t start, std::optional<size_t> end = std::nullopt,
                       size_t dim = 0);  // python-style [start, end) view on one dim
    XTensor &AtLeast2D();                // view a 1-D tensor as a single row [1, numel]
    XTensor &ResetOriginal();  // undo all views: restore shape/stride/numel/dtype/bytes/ptr
    XTensor &ResetView(bool resetShape = true, bool resetDtype = true);
    XTensor &MakeOriginal();  // update origShape, origNumel, origDtype, origBytes, etc. to current
    void Save(const std::string &path);
    bool CheckNanInf(const char *name = "", float threshold = -1.0f, std::ostream &os = std::cout,
                     const char *endingNote = "");
    friend std::ostream &operator<<(std::ostream &os, const XTensor &p);
    [[nodiscard]] const std::vector<size_t> &OrigShape() const
    {
        return origShape;
    }
    [[nodiscard]] size_t OrigNumel() const
    {
        return origNumel;
    }
    [[nodiscard]] XDtype OrigDtype() const
    {
        return origDtype;
    }
    [[nodiscard]] size_t OrigBytes() const
    {
        return origBytes;
    }
    enum XTensorType GetType()
    {
        return type;
    };
    [[nodiscard]] bool IsContiguous() const
    {
        return contiguity;
    };
    std::vector<size_t> shape;   // DO NOT MODIFY shape directly, use View() to change shape
    std::vector<size_t> stride;  // DO NOT MODIFY stride directly, in elements; matches the
                                 // contiguous layout unless IsContiguous() is false (dim-0 pitch)
    size_t numel = 0;            // DO NOT MODIFY numel directly, use View() to change shape
    enum XDtype dtype = BIT1;    // DO NOT MODIFY dtype directly, use View() to change dtype
    size_t bytes = 0;            // DO NOT MODIFY bytes directly, use View() to change shape/dtype
    void *ptr = nullptr;         // DO NOT MODIFY ptr directly unless you know what you are doing
    bool nz = false;  // FRACTAL_NZ storage layout, detected by InitXTensor, reset by Init()

private:
    XTensor &Init(std::vector<size_t> shape, enum XDtype dtype, void *ptr, enum XTensorType type,
                  std::optional<std::vector<size_t>> stride = std::nullopt);
    void PrintMemoryVal(void *p, uint64_t off, XDtype dtype, std::ostream &os = std::cout);
    // True iff the memory layout is dense row-major: every dim > 1 must match
    // ContiguousStride; a single-row dim-0 pitch stays contiguous. Views keep it
    // up to date directly (SliceView reasons per case).
    bool contiguity = true;
    bool origContiguity = true;  // restored by ResetOriginal
    // Shared guard for layout-restricted operations (View/ResetView/MakeOriginal/Memset):
    // non-contiguous tensors must be consumed via shape + stride instead of being re-viewed.
    void CheckContiguous(const char *op) const
    {
        if (!contiguity) {
            throw std::runtime_error(std::string(op) +
                                     ": Operation not supported for non-contiguous tensors.");
        }
    };
    // Elements spanned in memory between the first and the last element (for debug printing)
    [[nodiscard]] size_t SpanNumel() const
    {
        if (numel == 0 || contiguity) {
            return numel;
        }
        return (shape[0] - 1) * stride[0] + numel / shape[0];
    };
    enum XTensorType type = XTENSOR_STATIC;
    std::vector<size_t> origShape;   // original shape, unaffected by view operation
    std::vector<size_t> origStride;  // original stride, unaffected by view operation
    size_t origNumel = 0;            // original numel, unaffected by view operation
    enum XDtype origDtype = BIT1;    // original dtype, unaffected by view operation
    size_t origBytes = 0;            // original bytes, unaffected by view operation
    void *origPtr = nullptr;         // original base ptr, restored by ResetOriginal
#ifdef XLITE_DEBUG_ON
    DebugSrcLoc allocLoc{UNKNOWN_DBG_LOC};  // alloc site loc, for dummy-pool used-list layout dump
#endif
    friend class XTensorPool;
    friend class XDummyTensorPool;
};

class XTensorPool
{
public:
    XTensorPool(size_t size, uint32_t rankId) : _size(size), _rankId(rankId) {};
    virtual ~XTensorPool(void);
    virtual int Init(void);
    virtual XTensor &GetTensor(std::vector<size_t> shape, enum XDtype dtype, DebugSrcLoc loc);
    virtual void PutTensor(XTensor &t);
    virtual bool TensorInPool(XTensor &t);
    void *Ptr()
    {
        return _ptr;
    };
    size_t Size()
    {
        return _size;
    };

protected:
    void *_ptr = nullptr;
    size_t _size;
    uint32_t _rankId;
    XTensor _t[XLITE_MAX_NUM_DYNAMIC_TENSOR];
    std::list<std::reference_wrapper<XTensor>> _free;
    std::list<std::reference_wrapper<XTensor>> _used;
};

class XDummyTensorPool : public XTensorPool
{
public:
    using XTensorPool::XTensorPool;

    int Init(void) override;
    XTensor &GetTensor(std::vector<size_t> shape, enum XDtype dtype, DebugSrcLoc loc) override;
    bool TensorInPool(XTensor &t) override;
    size_t maxUsedSize = 0;
    size_t currUsedSize = 0;
};

class MatmulWeight
{
public:
    std::string name;
    XTensor weight;
    XTensor inputScale;   // for static quantization
    XTensor inputOffset;  // for static quantization
    XTensor quantBias;    // for static and dynamic quantization
    XTensor deqScale;     // for static and dynamic quantization

    enum QuantType GetQuantType();
    bool IsQuanted();

private:
    enum QuantType quantType = UNKNOWN_QUANT;
};

#endif
