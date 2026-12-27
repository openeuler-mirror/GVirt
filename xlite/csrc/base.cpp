/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include "base.h"
#include "ascend.h"
#include "debug.h"

// Decode IEEE 754 binary16 bits to float without any platform-specific half type:
// __fp16 only exists on ARM/AArch64 compilers and breaks the build on x86 GCC.
// Layout mapping: sign(1) exp(5, bias 15) mantissa(10) -> sign(1) exp(8, bias 127) mantissa(23).
static inline float Fp16BitsToFp32(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;  // +-0
        } else {
            // Subnormal binary16: value = mant * 2^-24. Shift the leading 1 up to bit 10
            // to renormalize; every shift removes one exponent step, so the fp32 biased
            // exponent is (10 - shift) + (127 - 24) = 113 - shift.
            uint32_t shift = 0;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                shift++;
            }
            bits = sign | ((113u - shift) << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 0x1Fu) {
        // +-Inf / NaN: exponent saturates to 0xFF, fraction carries over.
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);  // 127 - 15 = 112
    }
    float val;
    std::memcpy(&val, &bits, sizeof(val));
    return val;
}

XTensor &XTensor::Init(std::vector<size_t> shape, enum XDtype dtype, void *ptr,
                       enum XTensorType type, std::optional<std::vector<size_t>> stride)
{
    if (shape.empty()) {
        throw std::invalid_argument(DBG_PREFIX + "shape is empty");
    }

    const std::vector<size_t> contigStride = ContiguousStride(shape);
    bool contig = true;
    if (!stride.has_value()) {
        // Absent stride: the caller guarantees the contiguous layout.
        this->stride = contigStride;
    } else {
        if (stride->size() != shape.size()) {
            throw std::invalid_argument(
                DBG_PREFIX + "stride dim " + std::to_string(stride->size()) +
                " does not match shape dim " + std::to_string(shape.size()));
        }
        // Only a dim-0 stride deviation from the contiguous layout is supported: higher
        // dimensions must stay contiguous so every dim-0 slice is a contiguous run, and
        // the dim-0 pitch must cover the full row so rows never overlap.
        for (size_t i = 1; i < shape.size(); i++) {
            if ((*stride)[i] != contigStride[i]) {
                std::string msg = DBG_PREFIX + "only dim-0 stride mismatch is supported, but dim " +
                                  std::to_string(i) + " stride " + std::to_string((*stride)[i]) +
                                  " != contiguous " + std::to_string(contigStride[i]);
                throw std::invalid_argument(msg);
            }
        }
        // A single (or zero) row cannot overlap itself, so its dim-0 stride is unconstrained.
        if (shape[0] > 1 && (*stride)[0] < contigStride[0]) {
            throw std::invalid_argument(DBG_PREFIX + "dim-0 stride " +
                                        std::to_string((*stride)[0]) +
                                        " is smaller than the row length " +
                                        std::to_string(contigStride[0]) + " (overlapping rows)");
        }
        this->stride = *stride;
        // dims >= 1 are validated contiguous above; a single row makes the dim-0
        // stride inert, otherwise dim 0 decides
        contig = (shape[0] == 1) || ((*stride)[0] == contigStride[0]);
    }
    this->contiguity = contig;
    this->origContiguity = contig;

    size_t numel = shape[0] * contigStride[0];
    this->origNumel = numel;
    this->origBytes = DIV_ROUND_UP(numel * XDtypeBit(dtype), 8);
    this->origShape = shape;
    this->origStride = this->stride;
    this->origDtype = dtype;
    this->numel = numel;
    this->bytes = DIV_ROUND_UP(numel * XDtypeBit(dtype), 8);
    this->shape = shape;
    this->dtype = dtype;
    this->ptr = ptr;
    this->origPtr = ptr;
    this->type = type;
    this->nz = false;
    return *this;
}

XTensor::XTensor(std::vector<size_t> shape, enum XDtype dtype, void *ptr,
                 std::optional<std::vector<size_t>> stride)
{
    Init(std::move(shape), dtype, ptr, XTENSOR_STATIC, std::move(stride));
}

XTensor &XTensor::Init(std::vector<size_t> shape, enum XDtype dtype, void *ptr,
                       std::optional<std::vector<size_t>> stride)
{
    return Init(std::move(shape), dtype, ptr, XTENSOR_STATIC, std::move(stride));
}

void XTensor::PrintMemoryVal(void *p, uint64_t off, XDtype dtype, std::ostream &os)
{
    std::ostringstream oss;
    switch (dtype) {
        case BIT1: {
            uint64_t *raw = static_cast<uint64_t *>(p) + off / 64;
            uint32_t val = ((*raw) & (1ull << (off % 64))) ? 1 : 0;
            oss << val;
            break;
        }
        case INT4: {
            uint8_t *raw = static_cast<uint8_t *>(p) + off / 2;
            int32_t val = (off % 2 == 0) ? (*raw & 0x0F) : ((*raw >> 4) & 0x0F);
            val = (val ^ 0x8) - 0x8;
            if (val >= 0) {
                oss << " ";
            }
            oss << val;
            break;
        }
        case INT8: {
            int32_t val = (static_cast<int8_t *>(p))[off];
            if (val >= 0) {
                oss << " ";
            }
            oss << val;
            break;
        }
        case INT32: {
            int32_t val = (static_cast<int32_t *>(p))[off];
            if (val >= 0) {
                oss << " ";
            }
            oss << val;
            break;
        }
        case INT64: {
            int64_t val = (static_cast<int64_t *>(p))[off];
            if (val >= 0) {
                oss << " ";
            }
            oss << val;
            break;
        }
        case FP16: {
            uint16_t bits = (static_cast<uint16_t *>(p))[off];
            float val = Fp16BitsToFp32(bits);
            if (val >= 0) {
                oss << " ";
            }
            oss << std::scientific << std::setprecision(4);
            oss << val;
            oss.unsetf(std::ios::scientific);
            break;
        }
        case BF16: {
            uint16_t data = (static_cast<uint16_t *>(p))[off];
            uint32_t float32Data = (static_cast<uint32_t>(data) << 16);
            float val;
            std::memcpy(&val, &float32Data, sizeof(float));
            if (val >= 0) {
                oss << " ";
            }
            oss << std::scientific << std::setprecision(4);
            oss << val;
            oss.unsetf(std::ios::scientific);
            break;
        }
        case FP32: {
            float val = (static_cast<float *>(p))[off];
            if (val >= 0) {
                oss << " ";
            }
            oss << std::scientific << std::setprecision(4);
            oss << val;
            oss.unsetf(std::ios::scientific);
            break;
        }
        case CPLXF: {
            std::complex<float> val = (static_cast<std::complex<float> *>(p))[off];
            if (val.real() >= 0 && val.imag() >= 0) {
                oss << " ";
            }
            oss << std::scientific << std::setprecision(4);
            oss << val.real();
            if (val.imag() >= 0) {
                oss << " + ";
            } else {
                oss << " - ";
            }
            oss << std::abs(val.imag()) << "j";
            oss.unsetf(std::ios::scientific);
            break;
        }
        case E8M0: {
            // e8m0 scale code: value = 2^(byte-127); byte 255 is the NaN encoding.
            uint8_t val = (static_cast<uint8_t *>(p))[off];
            float f = (val == 255) ? std::nanf("") : std::ldexp(1.0f, static_cast<int>(val) - 127);
            if (f >= 0) {
                oss << " ";
            }
            oss << std::scientific << std::setprecision(4);
            oss << f;
            oss.unsetf(std::ios::scientific);
            break;
        }
        default:
            break;
    }
    os << oss.str();
}

void XTensor::PrintPtr(const char *name, std::vector<size_t> &subShape, enum XDtype subDtype,
                       uint32_t nRow, uint32_t nCol, std::ostream &os, const char *endingNote)
{
    aclError err;
    std::vector<XTensor> tensorVec;
    uint32_t printRows = nRow > numel ? numel : nRow;
    uint32_t hRow = DIV_ROUND_UP(printRows, 2);
    std::string endingNoteStr;
    if (endingNote != nullptr && endingNote[0] != '\0') {
        endingNoteStr = " <" + std::string(endingNote) + ">";
    }

    std::ostringstream oss;
    if (name != nullptr && name[0] != '\0') {
        oss << name << ": ";
    }

    if (XDtypeBit(dtype) / 8 != sizeof(void *)) {
        oss << "invalid ptr size" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return;
    }

    size_t size = numel * sizeof(void *);
    if (size == 0) {
        oss << "empty tensor" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return;
    }

    void *p = malloc(size);
    if (!p) {
        oss << "failed to allocate memory" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return;
    }

    err = aclrtMemcpy(p, size, ptr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (err != XLITE_ACL_OK) {
        free(p);
        oss << "failed to copy data from device to host" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return;
    }

    uint64_t addr;
    for (size_t i = 0; i < hRow; i++) {
        std::string subName = std::string(name) + "[" + std::to_string(i) + "]";
        addr = *(static_cast<uint64_t *>(p) + i);
        XTensor(subShape, subDtype, reinterpret_cast<void *>(addr))
            .Print(subName.c_str(), nRow, nCol, oss);
    }

    for (size_t i = numel - hRow; i < numel; i++) {
        std::string subName = std::string(name) + "[" + std::to_string(i) + "]";
        addr = *(static_cast<uint64_t *>(p) + i);
        XTensor(subShape, subDtype, reinterpret_cast<void *>(addr))
            .Print(subName.c_str(), nRow, nCol, oss);
    }
    if (endingNote != nullptr && endingNote[0] != '\0') {
        oss << endingNoteStr << std::endl;
    }
    os << oss.str() << std::flush;

    free(p);
}

void XTensor::Print(const char *name, uint32_t nRow, uint32_t nCol, std::ostream &os,
                    const char *endingNote)
{
    uint32_t i, j;
    uint32_t hRow = DIV_ROUND_UP(nRow, 2);
    uint32_t hCol = DIV_ROUND_UP(nCol, 2);
    aclError err;
    std::string endingNoteStr;
    if (endingNote != nullptr && endingNote[0] != '\0') {
        endingNoteStr = " <" + std::string(endingNote) + ">";
    }

    std::ostringstream oss;
    if (name != nullptr && name[0] != '\0') {
        oss << name << ": ";
    }

    size_t spanBytes = DIV_ROUND_UP(SpanNumel() * XDtypeBit(dtype), 8);
    if (spanBytes == 0) {
        oss << "empty tensor" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return;
    }

    void *p = malloc(spanBytes);
    if (!p) {
        oss << "failed to allocate memory" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return;
    }

    err = aclrtMemcpy(p, spanBytes, ptr, spanBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (err != XLITE_ACL_OK) {
        free(p);
        oss << "failed to copy data from device to host" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return;
    }

    oss << "XTensor(";
    for (uint32_t i = 0; i < shape.size(); i++) {
        oss << "[";
    }

    size_t col = shape[shape.size() - 1];
    size_t row = numel / col;
    // Offset of element (j, i) in the 2D flattening below. Dims >= 1 are contiguous, so only
    // dim 0 contributes a row pitch; for 1-D tensors dim 0 is the last dim itself.
    size_t inner = (shape.size() == 1) ? 0 : row / shape[0];
    auto elemOff = [&](size_t j, size_t i) -> size_t {
        if (shape.size() == 1) {
            return i * stride[0];
        }
        return (j / inner) * stride[0] + (j % inner) * col + i;
    };
    for (j = 0; j < row && j < hRow; j++) {
        for (i = 0; i < col && i < hCol; i++) {
            PrintMemoryVal(p, elemOff(j, i), dtype, oss);
            if (i != col - 1) {
                oss << ", ";
            }
        }

        if (col > hCol && i < col - hCol) {
            oss << " ..., ";
            i = col - hCol;
        }

        for (; i < col; i++) {
            PrintMemoryVal(p, elemOff(j, i), dtype, oss);
            if (i != col - 1) {
                oss << ", ";
            }
        }
        if (j != row - 1) {
            oss << "]," << std::endl << "        ";
            for (uint32_t i = 0; i < shape.size() - 1; i++) {
                oss << " ";
            }
            if (j != hRow - 1 || j >= row - hRow - 1) {
                oss << "[";
            }
        }
    }

    if (row > hRow && j < row - hRow) {
        oss << "...," << std::endl << "        ";
        for (uint32_t i = 0; i < shape.size() - 1; i++) {
            oss << " ";
        }
        oss << "[";
        j = row - hRow;
    }

    for (; j < row; j++) {
        for (i = 0; i < col && i < hCol; i++) {
            PrintMemoryVal(p, elemOff(j, i), dtype, oss);
            if (i != col - 1) {
                oss << ", ";
            }
        }

        if (col > hCol && i < col - hCol) {
            oss << " ..., ";
            i = col - hCol;
        }

        for (; i < col; i++) {
            PrintMemoryVal(p, elemOff(j, i), dtype, oss);
            if (i != col - 1) {
                oss << ", ";
            }
        }
        if (j != row - 1) {
            oss << "]," << std::endl << "        ";
            for (uint32_t i = 0; i < shape.size() - 1; i++) {
                oss << " ";
            }
            oss << "[";
        }
    }

    for (uint32_t i = 0; i < shape.size(); i++) {
        oss << "]";
    }
    oss << ", shape=(";
    for (uint32_t i = 0; i < shape.size(); i++) {
        oss << shape[i];
        if (i != shape.size() - 1) {
            oss << ", ";
        }
    }
    oss << "), dtype=" << XDtypeStr(dtype) << ")" << endingNoteStr << std::endl;
    os << oss.str() << std::flush;

    free(p);
}

bool XTensor::CheckNanInf(const char *name, float threshold, std::ostream &os,
                          const char *endingNote)
{
    std::string endingNoteStr;
    if (endingNote != nullptr && endingNote[0] != '\0') {
        endingNoteStr = " <" + std::string(endingNote) + ">";
    }

    std::ostringstream oss;
    if (name != nullptr && name[0] != '\0') {
        oss << name << ": ";
    }

    if (bytes == 0) {
        oss << "empty tensor" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return false;
    }

    // Only float-like dtypes can have NaN/Inf/large values
    if (dtype != FP16 && dtype != BF16 && dtype != FP32 && dtype != CPLXF) {
        oss << "dtype " << XDtypeStr(dtype) << " does not support NaN/Inf/large value checks"
            << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return false;
    }

    size_t spanBytes = DIV_ROUND_UP(SpanNumel() * XDtypeBit(dtype), 8);
    void *p = malloc(spanBytes);
    if (!p) {
        oss << "failed to allocate memory" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return false;
    }

    aclError err = aclrtMemcpy(p, spanBytes, ptr, spanBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (err != XLITE_ACL_OK) {
        free(p);
        oss << "failed to copy data from device to host" << endingNoteStr << std::endl;
        os << oss.str() << std::flush;
        return false;
    }

    size_t nanCount = 0, infCount = 0, largeCount = 0;
    size_t firstNanIdx = 0, firstInfIdx = 0, firstLargeIdx = 0;
    // Dims >= 1 are contiguous, so dim 0 only contributes a row pitch to the element offset;
    // the reported first-anomaly indices stay logical (element order) positions.
    size_t rowElems = numel / shape[0];
    size_t pitch = stride[0];

    for (size_t i = 0; i < numel; i++) {
        size_t off = (i / rowElems) * pitch + i % rowElems;
        float val;
        switch (dtype) {
            case FP16: {
                uint16_t bits = (static_cast<uint16_t *>(p))[off];
                val = Fp16BitsToFp32(bits);
                break;
            }
            case BF16: {
                uint16_t data = (static_cast<uint16_t *>(p))[off];
                uint32_t float32Data = static_cast<uint32_t>(data) << 16;
                std::memcpy(&val, &float32Data, sizeof(float));
                break;
            }
            case FP32: {
                val = (static_cast<float *>(p))[off];
                break;
            }
            case CPLXF: {
                // Check both real and imaginary parts
                std::complex<float> cval = (static_cast<std::complex<float> *>(p))[off];
                if (std::isnan(cval.real()) || std::isnan(cval.imag())) {
                    nanCount++;
                    firstNanIdx = (nanCount == 1) ? i : firstNanIdx;
                }
                if (std::isinf(cval.real()) || std::isinf(cval.imag())) {
                    infCount++;
                    firstInfIdx = (infCount == 1) ? i : firstInfIdx;
                }
                if (threshold > 0.0f &&
                    (std::abs(cval.real()) > threshold || std::abs(cval.imag()) > threshold)) {
                    largeCount++;
                    firstLargeIdx = (largeCount == 1) ? i : firstLargeIdx;
                }
                continue;  // skip the shared check below
            }
            default:
                continue;
        }

        if (std::isnan(val)) {
            nanCount++;
            firstNanIdx = (nanCount == 1) ? i : firstNanIdx;
        }
        if (std::isinf(val)) {
            infCount++;
            firstInfIdx = (infCount == 1) ? i : firstInfIdx;
        }
        if (threshold > 0.0f && std::abs(val) > threshold) {
            largeCount++;
            firstLargeIdx = (largeCount == 1) ? i : firstLargeIdx;
        }
    }

    bool hasAnomaly = (nanCount > 0 || infCount > 0 || largeCount > 0);

    if (!hasAnomaly) {
        oss << "no NaN/Inf/large number anomalies found";
    } else {
        size_t col = shape[shape.size() - 1];
        if (nanCount > 0) {
            oss << nanCount << " NaN (first at [" << firstNanIdx / col << "," << firstNanIdx % col
                << "])";
        }
        if (infCount > 0) {
            if (nanCount > 0) {
                oss << ", ";
            }
            oss << infCount << " Inf (first at [" << firstInfIdx / col << "," << firstInfIdx % col
                << "])";
        }
        if (largeCount > 0) {
            if (nanCount > 0 || infCount > 0) {
                oss << ", ";
            }
            oss << largeCount << " values >" << threshold << " (first at [" << firstLargeIdx / col
                << "," << firstLargeIdx % col << "])";
        }
    }

    oss << ", shape=(";
    for (size_t i = 0; i < shape.size(); i++) {
        oss << shape[i];
        if (i != shape.size() - 1) {
            oss << ", ";
        }
    }
    oss << "), dtype=" << XDtypeStr(dtype) << endingNoteStr << std::endl;
    os << oss.str() << std::flush;

    free(p);
    return hasAnomaly;
}

XTensor &XTensor::Memset(int32_t value, aclrtStream stream, size_t offset, bool roundUp)
{
    CheckContiguous(__func__);
    if (!ptr || offset >= numel) {
        return *this;
    }
    if (!roundUp) {
        offset = offset * XDtypeBit(dtype) / 8;
    } else {
        offset = DIV_ROUND_UP(offset * XDtypeBit(dtype), 8);
    }
    if (bytes <= offset) {
        return *this;
    }
    size_t setBytes = bytes - offset;
    if (stream == nullptr) {
        CHECK_ACL(aclrtMemset(static_cast<char *>(ptr) + offset, setBytes, value, setBytes));
    } else {
        CHECK_ACL(
            aclrtMemsetAsync(static_cast<char *>(ptr) + offset, setBytes, value, setBytes, stream));
    }
    return *this;
}

std::string XTensor::ToStr(const char *name) const
{
    size_t dims = shape.size();
    if (dims <= 0) {
        return std::string(name) + "(empty)";
    }
    std::ostringstream oss;
    oss << name << "(" << XDtypeStr(dtype) << "): [";
    for (size_t i = 0; i < dims; i++) {
        oss << (i ? ", " : "") << shape[i];
    }
    oss << "]";
    if (!contiguity) {
        oss << " stride=[";
        for (size_t i = 0; i < dims; i++) {
            oss << (i ? ", " : "") << stride[i];
        }
        oss << "]";
    }
    if (ptr == nullptr) {
        oss << "(null)";
    }
    return oss.str();
}

XTensor &XTensor::View(std::vector<size_t> shape)
{
    CheckContiguous(__func__);
    size_t newNumel = shape.empty() ? 0 : 1;
    for (uint64_t i = 0; i < shape.size(); i++) {
        newNumel *= shape[i];
    }
    size_t newBytes = DIV_ROUND_UP(newNumel * XDtypeBit(dtype), 8);
    if (newBytes > origBytes) {
        throw std::runtime_error("Does not support performing the view operation on a tensor to "
                                 "reshape it into a larger size than the original.");
    }
    this->shape = shape;
    this->numel = newNumel;
    this->bytes = newBytes;
    this->stride = ContiguousStride(this->shape);
    return *this;
}

XTensor &XTensor::SliceView(size_t start, std::optional<size_t> end, size_t dim)
{
    if (dim >= shape.size()) {
        throw std::runtime_error(std::string(__func__) + ": dim " + std::to_string(dim) +
                                 " >= rank " + std::to_string(shape.size()));
    }
    if (dim > 1) {
        // slicing an inner dim (>= 2) would pitch dims 1..dim-1, breaking the
        // "only dim 0 may be pitched" invariant
        throw std::runtime_error(std::string(__func__) +
                                 ": only dim 0/1 slicing is supported, got dim " +
                                 std::to_string(dim));
    }
    start = std::min(start, shape[dim]);
    size_t stop = std::min(end.value_or(shape[dim]), shape[dim]);
    if (start >= stop) {
        throw std::runtime_error(std::string(__func__) + ": empty slice");
    }
    size_t oldDim = shape[dim];
    ptr = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(ptr) +
                                   start * stride[dim] * XDtypeBit(dtype) / 8);
    shape[dim] = stop - start;
    numel = 1;
    for (size_t d : shape) {
        numel *= d;
    }
    bytes = DIV_ROUND_UP(numel * XDtypeBit(dtype), 8);
    if (dim == 0) {
        // row subsetting never changes the row-pitch match; a single row makes the
        // dim-0 stride inert (only dim 0 may deviate)
        if (shape[0] == 1) {
            contiguity = true;
        }
    } else if (start != 0 || stop != oldDim) {
        // narrowing dim 1 turns stride[0] into a pitch, inert for a single row
        contiguity = (shape[0] == 1);
    }
    return *this;
}

XTensor &XTensor::AtLeast2D()
{
    if (shape.size() == 1) {
        // single row: the new dim-0 stride is inert, dim-1 keeps the element step,
        // so contiguity is unchanged
        shape.insert(shape.begin(), 1);
        stride.insert(stride.begin(), stride[0]);
    }
    return *this;
}

XTensor &XTensor::ResetOriginal()
{
    shape = origShape;
    stride = origStride;
    numel = origNumel;
    dtype = origDtype;
    bytes = origBytes;
    ptr = origPtr;
    contiguity = origContiguity;
    return *this;
}

XTensor &XTensor::View(enum XDtype type)
{
    CheckContiguous(__func__);
    size_t oldBit = XDtypeBit(dtype);
    size_t newBit = XDtypeBit(type);

    if (!this->shape.empty() && oldBit != newBit) {
        size_t lastIdx = this->shape.size() - 1;
        uint64_t lastBit = static_cast<uint64_t>(this->shape[lastIdx]) * oldBit;
        if (lastBit % newBit != 0) {
            std::string err_str = "View(XDtype) failed: last dim of " + ToStr("Tensor") +
                                  " is not divisible by " + std::to_string(newBit) +
                                  " Bits, cannot reinterpret as " + XDtypeStr(type);
            throw std::runtime_error(err_str);
        }
        this->shape[lastIdx] = lastBit / newBit;
        this->numel = this->numel * oldBit / newBit;
    }
    this->dtype = type;
    this->stride = ContiguousStride(this->shape);
    return *this;
}

// Change the size of a specific dimension while keeping the other dimensions unchanged
XTensor &XTensor::View(size_t newDim, uint32_t dim)
{
    CheckContiguous(__func__);
    if (shape.size() <= dim) {
        throw std::runtime_error("Invalid dimension index for View operation.");
    }

    if (newDim == shape[dim]) {
        return *this;
    }

    size_t newNumel = newDim;
    for (auto it = shape.begin(); it != shape.end(); ++it) {
        if (it - shape.begin() != dim) {
            newNumel *= *it;
        }
    }
    size_t newBytes = DIV_ROUND_UP(newNumel * XDtypeBit(dtype), 8);
    if (newBytes > origBytes) {
        throw std::runtime_error("Does not support performing the view operation on a tensor to "
                                 "reshape it into a larger size than the original.");
    }
    this->shape[dim] = newDim;
    this->numel = newNumel;
    this->bytes = newBytes;
    this->stride = ContiguousStride(this->shape);
    return *this;
}

XTensor &XTensor::ResetView(bool resetShape, bool resetDtype)
{
    CheckContiguous(__func__);
    if (resetShape) {
        View(origShape);
    }
    if (resetDtype) {
        View(origDtype);
    }
    return *this;
}

XTensor &XTensor::MakeOriginal()
{
    this->origNumel = this->numel;
    this->origBytes = this->bytes;
    this->origShape = this->shape;
    this->origStride = this->stride;
    this->origDtype = this->dtype;
    this->origPtr = this->ptr;
    this->origContiguity = this->contiguity;
    return *this;
}

void XTensor::Save(const std::string &path)
{
#ifdef XLITE_DEBUG_ON
    auto options = at::TensorOptions().dtype(ToScalarType(dtype)).device(at::Device("npu"));
    // from_blob takes the layout as-is; torch's own .cpu().contiguous() adapts the
    // stride, so no custom device-side gather is needed for pitched tensors.
    at::Tensor t = at::from_blob(ptr, std::vector<int64_t>(shape.begin(), shape.end()),
                                 std::vector<int64_t>(stride.begin(), stride.end()), options);
    torch::save(t.cpu().contiguous(), path);
#endif
}

std::ostream &operator<<(std::ostream &os, const XTensor &p)
{
    os << "[(";
    for (size_t i = 0; i < p.shape.size(); i++) {
        os << p.shape[i];
        if (i != p.shape.size() - 1) {
            os << ", ";
        }
    }
    os << ") " << XDtypeStr(p.dtype) << " (" << XTensorTypeStr(p.type) << ")]";
    return os;
}

int XTensorPool::Init(void)
{
    CHECK_ACL(aclrtMalloc(&_ptr, _size, ACL_MEM_MALLOC_HUGE_FIRST));
    for (int i = 0; i < XLITE_MAX_NUM_DYNAMIC_TENSOR; i++) {
        _free.push_back(this->_t[i]);
    }
    return 0;
}

XTensorPool::~XTensorPool(void)
{
    if (_ptr != nullptr) {
        (void)aclrtFree(_ptr);
    }
}

XTensor &XTensorPool::GetTensor(std::vector<size_t> shape, enum XDtype dtype, DebugSrcLoc loc)
{
    size_t numel = 1, size, free;
    void *ptr = _ptr;

    if (shape.empty()) {
        XDebugStream s(_rankId, __func__);
        s << loc.func << ":" << loc.line << ": size is 0" << std::endl;
        throw std::invalid_argument("get tensor shape size is 0");
    }

    if (_free.empty()) {
        XDebugStream s(_rankId, __func__);
        s << loc.func << ":" << loc.line << ": dynamic tensor too many, please put after use"
          << std::endl;
        throw std::runtime_error("dynamic tensor too many, please put after use");
    }
    XTensor &t = _free.front();

    for (uint64_t i = 0; i < shape.size(); i++) {
        numel *= shape[i];
    }
    size = ROUND_UP(numel * XDtypeBit(dtype), XLITE_TENSOR_ALIGN_BIT) / 8;

    for (auto it = _used.begin(); it != _used.end(); it++) {
        XTensor &use = it->get();
        free = reinterpret_cast<uintptr_t>(use.ptr) - reinterpret_cast<uintptr_t>(ptr);
        if (free >= size) {
            t.Init(shape, dtype, ptr, XTENSOR_DYNAMIC);
            _free.pop_front();
            _used.insert(it, t);
            return t;
        }
        // use the true tensor size (original size at Init) to calculate the next free pointer
        ptr = reinterpret_cast<void *>(reinterpret_cast<uint64_t>(use.ptr) +
                                       ROUND_UP(use.origBytes, XLITE_TENSOR_ALIGN));
    }
    if (reinterpret_cast<uint64_t>(_ptr) + _size - reinterpret_cast<uint64_t>(ptr) >= size) {
        t.Init(shape, dtype, ptr, XTENSOR_DYNAMIC);
        _free.pop_front();
        _used.push_back(t);
        return t;
    }

    {
        XDebugStream s(_rankId, __func__);
        s << loc.func << ":" << loc.line << ": get " << size << " B failed, no free tensor"
          << ", shape=(";
        for (uint32_t i = 0; i < shape.size(); i++) {
            s << shape[i];
            if (i != shape.size() - 1) {
                s << ", ";
            }
        }
        s << "), dtype=" << XDtypeStr(dtype) << std::endl;
    }
    throw std::runtime_error("no free tensor");
}

void XTensorPool::PutTensor(XTensor &t)
{
    if (t.type != XTENSOR_DYNAMIC) {
        return;
    }
    for (auto it = _used.begin(); it != _used.end(); ++it) {
        if (&it->get() == &t) {
            _used.erase(it);
            _free.push_back(t);
            break;
        }
    }
}

bool XTensorPool::TensorInPool(XTensor &t)
{
    return t.ptr >= _ptr &&
           t.ptr < reinterpret_cast<void *>(reinterpret_cast<uint64_t>(_ptr) + _size);
}

int XDummyTensorPool::Init(void)
{
    for (int i = 0; i < XLITE_MAX_NUM_DYNAMIC_TENSOR; i++) {
        _free.push_back(this->_t[i]);
    }
    return 0;
}

XTensor &XDummyTensorPool::GetTensor(std::vector<size_t> shape, enum XDtype dtype, DebugSrcLoc loc)
{
    size_t numel = 1, size, free;
    void *ptr = _ptr;

    if (shape.empty()) {
        XDebugStream s(_rankId, __func__);
        s << loc.func << ":" << loc.line << ": size is 0" << std::endl;
        throw std::invalid_argument("get tensor shape size is 0");
    }

    if (_free.empty()) {
        XDebugStream s(_rankId, __func__);
        s << loc.func << ":" << loc.line << ": dynamic tensor too many, please put after use"
          << std::endl;
        throw std::runtime_error("dynamic tensor too many, please put after use");
    }
    XTensor &t = _free.front();

    for (uint64_t i = 0; i < shape.size(); i++) {
        numel *= shape[i];
    }
    size = ROUND_UP(numel * XDtypeBit(dtype), XLITE_TENSOR_ALIGN_BIT) / 8;

#ifdef XLITE_DEBUG_ON_GETTENSOR
    // Visualize the pool as contiguous |size@loc| blocks, inserting a (size free) hole
    // wherever two used tensors leave a gap. rank-0 only: every rank's dummy pool is laid
    // out identically, so one copy keeps the log readable.
    auto dumpLayout = [&](const char *from) {
        XDebugStream s(_rankId, __func__, _rankId == 0);
        s << loc.func << ":" << loc.line << ": allocate " << ToSizeStr(size) << " (" << from
          << "), max: " << ToSizeStr(maxUsedSize) << ", layout[";
        size_t cursor = 0;
        for (auto it = _used.begin(); it != _used.end(); ++it) {
            XTensor &u = it->get();
            size_t off = reinterpret_cast<uintptr_t>(u.ptr) - reinterpret_cast<uintptr_t>(_ptr);
            size_t asize = ROUND_UP(u.origBytes, XLITE_TENSOR_ALIGN);
            if (off > cursor) {
                s << "|" << ToSizeStr(off - cursor) << "(free)";
            }
            s << "|" << ToSizeStr(asize) << "@" << u.allocLoc.func << ":" << u.allocLoc.line;
            cursor = off + asize;
        }
        s << "|]" << std::endl;
    };
#endif

    for (auto it = _used.begin(); it != _used.end(); it++) {
        XTensor &use = it->get();
        free = reinterpret_cast<uintptr_t>(use.ptr) - reinterpret_cast<uintptr_t>(ptr);
        if (free >= size) {
            t.Init(shape, dtype, ptr, XTENSOR_DYNAMIC);
#ifdef XLITE_DEBUG_ON
            t.allocLoc = loc;
#endif
            _free.pop_front();
            _used.insert(it, t);
#ifdef XLITE_DEBUG_ON_GETTENSOR
            dumpLayout("reuse");
#endif
            return t;
        }
        // use the true tensor size (original size at Init) to calculate the next free pointer
        ptr = reinterpret_cast<void *>(reinterpret_cast<uint64_t>(use.ptr) +
                                       ROUND_UP(use.origBytes, XLITE_TENSOR_ALIGN));
    }
    t.Init(shape, dtype, ptr, XTENSOR_DYNAMIC);
#ifdef XLITE_DEBUG_ON
    t.allocLoc = loc;
#endif
    _free.pop_front();
    _used.push_back(t);
    currUsedSize = reinterpret_cast<uint64_t>(ptr) + size;
    if (currUsedSize > maxUsedSize) {
        maxUsedSize = currUsedSize;
    }

#ifdef XLITE_DEBUG_ON_GETTENSOR
    dumpLayout("append");
#endif

    return t;
}

bool XDummyTensorPool::TensorInPool(XTensor &t)
{
    return t.type == XTENSOR_DYNAMIC;
}

enum QuantType MatmulWeight::GetQuantType()
{
    if (quantType != UNKNOWN_QUANT) {
        return quantType;
    }

    // Note: some ranks may not have quantBias
    if (weight.dtype != INT8) {
        quantType = NO_QUANT;
    } else if (inputScale.ptr && inputOffset.ptr && deqScale.ptr) {
        quantType = STATIC_QUANT;
    } else if (!inputScale.ptr && !inputOffset.ptr && deqScale.ptr) {
        quantType = DYNAMIC_QUANT;
    } else {
        std::string errStr = DBG_PREFIX + name + " gets invalid matmul weights: " + XT_STR(weight) +
                             XT_STR(quantBias) + XT_STR(deqScale) + XT_STR(inputScale) +
                             XT_STR(inputOffset);
        throw std::invalid_argument(errStr);
    }
    return quantType;
}

bool MatmulWeight::IsQuanted()
{
    return GetQuantType() >= STATIC_QUANT;
}
