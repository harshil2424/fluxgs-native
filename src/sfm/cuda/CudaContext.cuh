// Drop-in CUDA replacement for spirula-studio's src/sfm/vk/VkContext.h.
// Phase 1: complete API surface with real CUDA memory/device ops and a stub
// kernel launcher registry (populated in Phases 2-6 as .cu kernels land).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/VulkanDeviceSelection.h"
#include "core/VulkanMemoryBudget.h"
#include "i18n/catalog/Sfm.h"
#include "sfm/core/Log.h"

using VkDeviceRecord = spirula::vkselect::DeviceRecord;
using VkDeviceSize = uint64_t;
using VkBuffer = void*;
using VkBufferUsageFlags = uint32_t;
using VkCommandBuffer = cudaStream_t;
using VkPipelineStageFlags = uint32_t;
static constexpr VkBufferUsageFlags VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT = 0;
static constexpr VkPipelineStageFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0;
static constexpr VkPipelineStageFlags VK_PIPELINE_STAGE_TRANSFER_BIT = 0;
static constexpr VkPipelineStageFlags VK_PIPELINE_STAGE_ALL_COMMANDS_BIT = 0;
static constexpr std::nullptr_t VK_NULL_HANDLE = nullptr;
static constexpr int VK_ERROR_DEVICE_LOST = static_cast<int>(cudaErrorLaunchTimeout);
static constexpr int VK_ERROR_OUT_OF_DEVICE_MEMORY = static_cast<int>(cudaErrorMemoryAllocation);

inline std::string& lastVkSelectError() {
    static thread_local std::string e;
    return e;
}

struct VkError : std::runtime_error {
    VkError(int r, const std::string& what) : std::runtime_error(what), result(r) {}
    int result;
};

inline bool vkErrorIsResourceFailure(int r) {
    return r == static_cast<int>(cudaErrorMemoryAllocation) ||
           r == static_cast<int>(cudaErrorLaunchTimeout) ||
           r == static_cast<int>(cudaErrorDevicesUnavailable);
}

inline std::string cudaErrText(cudaError_t r, const char* file, int line) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error %d (%s) at %s:%d",
                  static_cast<int>(r), cudaGetErrorString(r), file, line);
    return buf;
}

#define SFM_CUDA_CHECK(x)                                                      \
    do {                                                                       \
        cudaError_t _r = (x);                                                  \
        if (_r != cudaSuccess)                                                 \
            throw VkError(static_cast<int>(_r),                                \
                          cudaErrText(_r, __FILE__, __LINE__));                \
    } while (0)

struct Push {
    uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    uint32_t u4 = 0, u5 = 0, u6 = 0, u7 = 0;
};

static constexpr size_t kSfmMaxBindings = 80;
struct BindingTable {
    void* ptr[kSfmMaxBindings] = {};
    uint32_t spec[5] = {};  // kJac32, kJcChunk, kJpChunk, kObs32, kObsIdentity
};

namespace sfm {
struct DeviceMemoryTally {
    std::atomic<uint64_t> bytes{0}, capacity{0}, others{0};
    std::atomic<int64_t> refreshed_ms{0};
    static DeviceMemoryTally& get() {
        static DeviceMemoryTally t;
        return t;
    }
};
}  // namespace sfm

struct GpuBuffer {
    VkBuffer buf = nullptr;
    VkDeviceSize size = 0;
};

struct VkContextOptions {
    bool needFloat64 = false;
    bool needFloatAtomics = false;
    bool needInt64Atomics = false;
    bool needIntDotProduct = false;
    int deviceIndex = -1;
    std::string selector;
    bool validate = false;
    bool profile = false;
};

struct VkDeviceCaps {
    bool float64 = false;
    bool float32AtomicAdd = false;
    bool float64AtomicAdd = false;
    bool int64Atomics = false;
    bool intDotProduct = false;
    bool intDotProductFast = false;
};

inline VkContextOptions deviceOnlyOpt(int deviceIndex, const std::string& selector) {
    VkContextOptions o;
    o.deviceIndex = deviceIndex;
    o.selector = selector;
    return o;
}

class VkContext;
namespace sfm_cuda {
void registerSiftLaunchers(VkContext& ctx);
void registerMatchLaunchers(VkContext& ctx, int descWords);
void registerBaLaunchers(VkContext& ctx, const char* blobName);
void* createMatchRowsBatcher(int descWords);
void destroyMatchRowsBatcher(void* ptr);
bool enqueueMatchRows(void* ptr, cudaStream_t s, const BindingTable& b,
                      uint32_t gx, const Push& p);
void flushMatchRows(void* ptr, cudaStream_t s);
}  // namespace sfm_cuda

class VkContext {
public:
    using KernelLauncher = std::function<void(
        cudaStream_t, const BindingTable&, uint32_t gx, uint32_t gy, const Push&)>;

    VkContext() = default;
    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    ~VkContext() {
        if (!initialized_) return;
        cudaSetDevice(deviceIndex_);
        if (stream_) cudaStreamSynchronize(stream_);
        if (matchBatcher_) {
            sfm_cuda::destroyMatchRowsBatcher(matchBatcher_);
            matchBatcher_ = nullptr;
        }
        for (auto& p : allocations_) cudaFree(p.first);
        allocations_.clear();
        tally(totalAllocated_, false);
        totalAllocated_ = 0;
        if (staging_) {
            cudaFreeHost(staging_);
            staging_ = nullptr;
        }
        if (stagingDl_) {
            cudaFreeHost(stagingDl_);
            stagingDl_ = nullptr;
        }
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        initialized_ = false;
    }

    const VkDeviceCaps& caps() const { return caps_; }
    const std::string& selector() const { return selector_; }
    const std::string& deviceName() const { return deviceName_; }
    bool initialized() const { return initialized_; }
    int device() const { return deviceIndex_; }
    VkDeviceSize maxBufferBytes() const { return maxBufferBytes_; }
    static constexpr VkDeviceSize stagingCapacity() { return 64ull * 1024ull * 1024ull; }

    static VkDeviceCaps probeCaps(const VkContextOptions& opt) {
        VkDeviceCaps c;
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return c;
        int dev = resolveDeviceIndex(opt, count);
        if (dev < 0) return c;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return c;
        const int cc = prop.major * 10 + prop.minor;
        c.float64 = true;
        c.float32AtomicAdd = true;
        c.float64AtomicAdd = (cc >= 60);
        c.int64Atomics = (cc >= 35);
        c.intDotProduct = (cc >= 61);
        c.intDotProductFast = (cc >= 61);
        return c;
    }

    static VkDeviceCaps probeCaps(int deviceIndex) {
        return probeCaps(deviceOnlyOpt(deviceIndex, std::string()));
    }

    static std::vector<VkDeviceRecord> listDevices() {
        std::vector<VkDeviceRecord> out;
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) return out;
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
            VkDeviceRecord rec;
            rec.index = i;
            rec.name = prop.name;
            rec.type = prop.integrated ? "integrated" : "discrete";
            rec.vram_bytes = prop.totalGlobalMem;
            rec.usable = true;
            std::memcpy(rec.uuid, prop.uuid.bytes, 16);
            out.push_back(rec);
        }
        return out;
    }

    static spirula::vkselect::Resolution resolveSelector(
        const spirula::vkselect::Request& req) {
        return spirula::vkselect::resolveRequest(req, listDevices());
    }

    static const spirula::vkselect::Resolution& cachedSelector(
        const spirula::vkselect::Request& req) {
        static std::mutex m;
        static std::map<std::string, spirula::vkselect::Resolution> cache;
        const std::string key = std::to_string((int)req.kind) + "|" + req.text;
        std::lock_guard<std::mutex> g(m);
        auto it = cache.find(key);
        if (it == cache.end()) it = cache.emplace(key, resolveSelector(req)).first;
        return it->second;
    }

    static const spirula::vkselect::Resolution& cachedResolution(const VkContextOptions& opt) {
        spirula::vkselect::Request req;
        if (!opt.selector.empty()) {
            req = spirula::vkselect::parseRequest(opt.selector);
        } else if (opt.deviceIndex >= 0) {
            req = spirula::vkselect::parseRequest(std::to_string(opt.deviceIndex));
            req.explicit_request = true;
        } else {
            req = spirula::vkselect::requestFrom("", false);
        }
        return cachedSelector(req);
    }

    void init(const VkContextOptions& opt) {
        if (initialized_) return;
        int count = 0;
        SFM_CUDA_CHECK(cudaGetDeviceCount(&count));
        if (count <= 0) throw VkError(-1, "No CUDA devices found");
        deviceIndex_ = resolveDeviceIndex(opt, count);
        if (deviceIndex_ < 0) deviceIndex_ = 0;
        SFM_CUDA_CHECK(cudaSetDevice(deviceIndex_));
        cudaDeviceProp prop{};
        SFM_CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceIndex_));
        deviceName_ = prop.name;
        selector_ = "uuid:" + formatUuid(prop.uuid);
        maxBufferBytes_ = prop.totalGlobalMem;
        caps_ = probeCaps(opt);
        SFM_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        ensureDownloadStaging(stagingCapacity());
        profiling_ = opt.profile;
        initialized_ = true;
    }

    GpuBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlags /*extraUsage*/ = 0) {
        GpuBuffer b;
        b.size = size;
        if (size == 0) return b;
        SFM_CUDA_CHECK(cudaSetDevice(deviceIndex_));
        void* p = nullptr;
        SFM_CUDA_CHECK(cudaMalloc(&p, size));
        b.buf = p;
        allocations_.emplace_back(p, size);
        totalAllocated_ += size;
        tally(size, true);
        return b;
    }

    void destroyBuffer(GpuBuffer& b) {
        if (!b.buf) return;
        SFM_CUDA_CHECK(cudaSetDevice(deviceIndex_));
        cudaFree(b.buf);
        for (auto it = allocations_.begin(); it != allocations_.end(); ++it) {
            if (it->first == b.buf) {
                totalAllocated_ -= it->second;
                tally(it->second, false);
                allocations_.erase(it);
                break;
            }
        }
        b.buf = nullptr;
        b.size = 0;
    }

    void setSpecialization(std::vector<uint32_t> v) {
        spec_ = std::move(v);
        if (!spec_.empty()) {
            for (size_t i = 0; i < 5; ++i)
                bindings_.spec[i] = (i < spec_.size()) ? spec_[i] : 0u;
        }
    }

    bool hasPipeline(const std::string& name) const {
        return launchers_.count(name) != 0;
    }

    void loadPipelines(const std::string& /*spvPath*/,
                       const std::vector<std::string>& /*entries*/) {
        // Phase 2-6 register native CUDA launchers by kernel name.
    }

    void loadPipelines(const uint32_t* code, size_t /*codeBytes*/,
                       const std::vector<std::string>& /*entries*/) {
        if (!code) return;
        const char* name = reinterpret_cast<const char*>(code);
        if (std::strcmp(name, "sift") == 0) {
            sfm_cuda::registerSiftLaunchers(*this);
        } else if (std::strcmp(name, "match") == 0 ||
                   std::strcmp(name, "match_nodot") == 0) {
            sfm_cuda::registerMatchLaunchers(*this, 32);
        } else if (std::strcmp(name, "match_d256") == 0 ||
                   std::strcmp(name, "match_nodot_d256") == 0) {
            sfm_cuda::registerMatchLaunchers(*this, 64);
        } else if (std::strncmp(name, "ba_", 3) == 0) {
            for (size_t i = 0; i < 5; ++i)
                bindings_.spec[i] = (i < spec_.size()) ? spec_[i] : 0u;
            sfm_cuda::registerBaLaunchers(*this, name);
        }
    }

    void registerLauncher(const std::string& name, KernelLauncher fn) {
        launchers_[name] = std::move(fn);
    }

    void setMatchDescWords(int descWords) {
        if (matchBatcher_) {
            sfm_cuda::flushMatchRows(matchBatcher_, stream_);
            sfm_cuda::destroyMatchRowsBatcher(matchBatcher_);
            matchBatcher_ = nullptr;
        }
        matchBatcher_ = sfm_cuda::createMatchRowsBatcher(descWords);
        matchBatchDirty_ = false;
    }

    struct UploadItem {
        const GpuBuffer* dst = nullptr;
        const void* src = nullptr;
        VkDeviceSize size = 0;
        VkDeviceSize dstOff = 0;
    };

    void upload(const GpuBuffer& dst, const void* src, VkDeviceSize size,
                VkDeviceSize dstOff = 0) {
        if (!size || !dst.buf || !src) return;
        SFM_CUDA_CHECK(cudaSetDevice(deviceIndex_));
        SFM_CUDA_CHECK(cudaMemcpyAsync(
            static_cast<uint8_t*>(dst.buf) + dstOff, src, size,
            cudaMemcpyHostToDevice, stream_));
        SFM_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void uploadMany(const UploadItem* items, size_t n) {
        if (!n) return;
        SFM_CUDA_CHECK(cudaSetDevice(deviceIndex_));
        for (size_t i = 0; i < n; ++i) {
            if (!items[i].dst || !items[i].dst->buf || !items[i].src || !items[i].size)
                continue;
            SFM_CUDA_CHECK(cudaMemcpyAsync(
                static_cast<uint8_t*>(items[i].dst->buf) + items[i].dstOff,
                items[i].src, items[i].size, cudaMemcpyHostToDevice, stream_));
        }
        SFM_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void download(const GpuBuffer& src, void* dst, VkDeviceSize size,
                  VkDeviceSize srcOff = 0) {
        if (!size || !src.buf || !dst) return;
        SFM_CUDA_CHECK(cudaSetDevice(deviceIndex_));
        SFM_CUDA_CHECK(cudaMemcpyAsync(
            dst, static_cast<const uint8_t*>(src.buf) + srcOff, size,
            cudaMemcpyDeviceToHost, stream_));
        SFM_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void recordUpload(VkCommandBuffer cb, const GpuBuffer& dst, const void* src,
                      VkDeviceSize size) {
        if (!size || !dst.buf || !src) return;
        SFM_CUDA_CHECK(cudaMemcpyAsync(dst.buf, src, size, cudaMemcpyHostToDevice, cb));
    }

    void recordDownload(VkCommandBuffer cb, const GpuBuffer& src, VkDeviceSize size,
                        VkDeviceSize srcOff = 0, VkDeviceSize dstOff = 0) {
        if (matchBatchDirty_) flushMatchRowsNow(cb);
        if (!size || !src.buf) return;
        ensureDownloadStaging(dstOff + size);
        SFM_CUDA_CHECK(cudaMemcpyAsync(
            static_cast<uint8_t*>(stagingDl_) + dstOff,
            static_cast<const uint8_t*>(src.buf) + srcOff, size,
            cudaMemcpyDeviceToHost, cb));
    }

    void* downloadStagingPtr() const { return stagingDl_; }
    void* stagingDownloadPtr() const { return stagingDl_; }
    double totalAllocatedMB() const {
        return static_cast<double>(totalAllocated_) / (1024.0 * 1024.0);
    }
    double deviceLocalHeapMB() const {
        return static_cast<double>(maxBufferBytes_) / (1024.0 * 1024.0);
    }

    void createDescriptors(const std::vector<VkBuffer>& buffers) {
        writeDescriptors(buffers);
    }

    void writeDescriptors(const std::vector<VkBuffer>& buffers) {
        if (matchBatchDirty_) flushMatchRowsNow(stream_);
        std::memset(bindings_.ptr, 0, sizeof(bindings_.ptr));
        const size_t n = std::min(buffers.size(), kSfmMaxBindings);
        for (size_t i = 0; i < n; ++i) bindings_.ptr[i] = buffers[i];
    }

    VkCommandBuffer begin() {
        SFM_CUDA_CHECK(cudaSetDevice(deviceIndex_));
        return stream_;
    }

    void dispatch(VkCommandBuffer cb, const std::string& name, uint32_t gx,
                  const Push& push, uint32_t gy = 1) {
        if (name == "match_rows" && matchBatcher_ && gy == 1) {
            if (sfm_cuda::enqueueMatchRows(matchBatcher_, cb, bindings_, gx, push)) {
                matchBatchDirty_ = true;
                return;
            }
        }
        if (matchBatchDirty_) flushMatchRowsNow(cb);
        auto it = launchers_.find(name);
        if (it == launchers_.end()) {
            throw VkError(-1, "CUDA kernel launcher not yet implemented: " + name);
        }
        it->second(cb, bindings_, gx, gy, push);
    }

    void dispatchIndirect(VkCommandBuffer cb, const std::string& name,
                          const GpuBuffer& /*commands*/, VkDeviceSize /*offset*/,
                          const Push& push) {
        dispatch(cb, name, 1, push, 1);
    }

    void barrier(VkCommandBuffer cb,
                 VkPipelineStageFlags /*src*/ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VkPipelineStageFlags /*dst*/ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        if (matchBatchDirty_) flushMatchRowsNow(cb);
    }

    void indirectBarrier(VkCommandBuffer /*cb*/) {}

    void fillZero(VkCommandBuffer cb, const GpuBuffer& b) {
        if (matchBatchDirty_) flushMatchRowsNow(cb);
        if (!b.buf || !b.size) return;
        SFM_CUDA_CHECK(cudaMemsetAsync(b.buf, 0, b.size, cb));
    }

    void fillZero(VkCommandBuffer cb, const GpuBuffer& b, VkDeviceSize offset,
                  VkDeviceSize size) {
        if (matchBatchDirty_) flushMatchRowsNow(cb);
        if (!b.buf || !size) return;
        SFM_CUDA_CHECK(cudaMemsetAsync(static_cast<uint8_t*>(b.buf) + offset, 0, size, cb));
    }

    void copy(VkCommandBuffer cb, const GpuBuffer& src, const GpuBuffer& dst,
              VkDeviceSize size) {
        if (matchBatchDirty_) flushMatchRowsNow(cb);
        if (!size || !src.buf || !dst.buf) return;
        SFM_CUDA_CHECK(cudaMemcpyAsync(dst.buf, src.buf, size, cudaMemcpyDeviceToDevice, cb));
    }

    void submit(VkCommandBuffer cb) {
        if (matchBatchDirty_) flushMatchRowsNow(cb);
        SFM_CUDA_CHECK(cudaStreamSynchronize(cb));
    }

    void submitAsync(VkCommandBuffer cb) {
        if (matchBatchDirty_) flushMatchRowsNow(cb);
    }

    void waitPending() {
        if (matchBatchDirty_) flushMatchRowsNow(stream_);
        if (stream_) SFM_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void printProfile(FILE* /*f*/ = stderr) const {}

private:
    static std::string formatUuid(const cudaUUID_t& u) {
        char buf[33];
        for (int i = 0; i < 16; ++i)
            std::snprintf(buf + i * 2, 3, "%02x", static_cast<unsigned char>(u.bytes[i]));
        buf[32] = '\0';
        return std::string(buf);
    }

    static int resolveDeviceIndex(const VkContextOptions& opt, int count) {
        if (count <= 0) return -1;
        if (!opt.selector.empty() && opt.selector.rfind("uuid:", 0) == 0) {
            const std::string target = opt.selector.substr(5);
            for (int i = 0; i < count; ++i) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, i) == cudaSuccess &&
                    formatUuid(prop.uuid) == target) {
                    return i;
                }
            }
        }
        if (opt.deviceIndex >= 0 && opt.deviceIndex < count) return opt.deviceIndex;
        return 0;
    }

    void ensureDownloadStaging(VkDeviceSize needed) {
        if (needed <= stagingDlSize_) return;
        if (stream_) cudaStreamSynchronize(stream_);
        void* newBuf = nullptr;
        SFM_CUDA_CHECK(cudaMallocHost(&newBuf, needed));
        if (stagingDl_ && stagingDlSize_) {
            std::memcpy(newBuf, stagingDl_, stagingDlSize_);
            cudaFreeHost(stagingDl_);
        }
        stagingDl_ = newBuf;
        stagingDlSize_ = needed;
    }

    static void tally(VkDeviceSize size, bool add) {
        auto& t = sfm::DeviceMemoryTally::get();
        if (add)
            t.bytes.fetch_add(size, std::memory_order_relaxed);
        else
            t.bytes.fetch_sub(size, std::memory_order_relaxed);
    }

    bool initialized_ = false;
    bool profiling_ = false;
    int deviceIndex_ = 0;
    cudaStream_t stream_ = nullptr;
    VkDeviceCaps caps_{};
    std::string selector_;
    std::string deviceName_;
    VkDeviceSize maxBufferBytes_ = 0;
    VkDeviceSize totalAllocated_ = 0;
    std::vector<std::pair<void*, VkDeviceSize>> allocations_;
    void* staging_ = nullptr;
    void* stagingDl_ = nullptr;
    VkDeviceSize stagingDlSize_ = 0;
    void flushMatchRowsNow(cudaStream_t cb) {
        matchBatchDirty_ = false;
        if (matchBatcher_) sfm_cuda::flushMatchRows(matchBatcher_, cb);
    }

    std::vector<uint32_t> spec_;
    BindingTable bindings_{};
    std::unordered_map<std::string, KernelLauncher> launchers_;
    void* matchBatcher_ = nullptr;
    bool matchBatchDirty_ = false;
};
