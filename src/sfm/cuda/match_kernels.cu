// Native CUDA port of src/sfm/shaders/match/bruteforce.slang (all 4 kernels).
// Uses unsigned hardware PTX dp4a.u32.u32 on sm_61+ (exact uint8x4 dot product,
// zero sign-extension bug on descriptor bytes 128..255).
//
// Optimizations vs initial Phase 4 port:
//  1. Compact MatchArgs (32 B) + scalar params instead of 660 B BindingTable.
//  2. Shared-memory caching of train descriptor norms (sNorm[TT]).
//  3. Vectorized uint4 loads into sTrain with (dT + t0) * DW + e indexing (no div/mod).
//  4. Batched match_rows launch: consecutive barrier-free match_rows dispatches
//     (pair selection: ~324 tiny 2-block pairs/chunk) are fused into ONE kernel
//     launch spanning all 40 SMs instead of 57,514 serialized 2-block launches.
#include "sfm/cuda/CudaContext.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace sfm_cuda {
namespace {

__device__ __forceinline__ uint32_t udot4add(uint32_t a, uint32_t b, uint32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    uint32_t res;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(acc));
    return res;
#else
    #pragma unroll
    for (uint32_t s = 0; s < 32u; s += 8u)
        acc += ((a >> s) & 0xffu) * ((b >> s) & 0xffu);
    return acc;
#endif
}

static constexpr uint32_t kTQ = 64;   // match_pair queries/block (6-bit localQuery)
static constexpr uint32_t kTQR = 256; // match_rows queries/block

struct MatchArgs {
    const uint32_t* __restrict__ desc;
    const uint32_t* __restrict__ norm;
    uint4* __restrict__ result;
    uint32_t* __restrict__ colPartial;
};

struct MatchRowJob {
    uint32_t dQ;
    uint32_t nQuery;
    uint32_t dT;
    uint32_t nTrain;
    uint32_t outA;
};

__forceinline__ MatchArgs makeMatchArgs(const BindingTable& b) {
    return MatchArgs{
        static_cast<const uint32_t*>(b.ptr[0]),
        static_cast<const uint32_t*>(b.ptr[1]),
        static_cast<uint4*>(b.ptr[2]),
        static_cast<uint32_t*>(b.ptr[3]),
    };
}

template <int DW>
__global__ void descriptor_norms_kernel(
    const uint32_t* __restrict__ desc, uint32_t* __restrict__ norm,
    uint32_t dQ, uint32_t nCount) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= nCount) return;
    const uint32_t idx = dQ + d;
    const uint32_t base = idx * uint32_t(DW);
    uint32_t s = 0;
    #pragma unroll
    for (int k = 0; k < DW; ++k) {
        const uint32_t w = desc[base + uint32_t(k)];
        s = udot4add(w, w, s);
    }
    norm[idx] = s;
}

template <int DW, bool WITH_COLS, uint32_t NQ>
__device__ __forceinline__ void match_pair_body(
    const uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ norm,
    uint4* __restrict__ result,
    uint32_t* __restrict__ colPartial,
    uint32_t dQ, uint32_t nQuery, uint32_t dT, uint32_t nTrain,
    uint32_t outA, uint32_t colBase, uint32_t qBlock) {
    constexpr uint32_t TT = (DW >= 64) ? 32u : 64u;
    constexpr uint32_t DW4 = uint32_t(DW) / 4u;
    __shared__ __align__(16) uint32_t sTrain[TT * uint32_t(DW)];  // 8 KiB
    __shared__ int sNorm[TT];                                     // 128-256 B
    __shared__ uint32_t sCol[WITH_COLS ? TT : 1u];

    const uint32_t lq = threadIdx.x;
    const uint32_t q = qBlock * NQ + lq;
    const bool active = (q < nQuery);

    uint32_t qd[DW];
    #pragma unroll
    for (int k = 0; k < DW; ++k) qd[k] = 0;
    int nq = 0;
    if (active) {
        const uint32_t qbase = (dQ + q) * uint32_t(DW);
        const uint4* q4 = reinterpret_cast<const uint4*>(desc + qbase);
        #pragma unroll
        for (uint32_t k4 = 0; k4 < DW4; ++k4) {
            const uint4 v = q4[k4];
            qd[k4 * 4u + 0u] = v.x;
            qd[k4 * 4u + 1u] = v.y;
            qd[k4 * 4u + 2u] = v.z;
            qd[k4 * 4u + 3u] = v.w;
        }
        nq = static_cast<int>(norm[dQ + q]);
    }

    uint32_t best = 0xffffffffu, second = 0xffffffffu, bestIdx = 0xffffffffu;

    uint4* sTrain4 = reinterpret_cast<uint4*>(sTrain);
    for (uint32_t t0 = 0; t0 < nTrain; t0 += TT) {
        const uint32_t cnt = min(TT, nTrain - t0);
        const uint32_t cnt4 = cnt * DW4;
        const uint4* src4 = reinterpret_cast<const uint4*>(desc + (dT + t0) * uint32_t(DW));
        __syncthreads();
        for (uint32_t e4 = lq; e4 < cnt4; e4 += NQ) {
            sTrain4[e4] = src4[e4];
        }
        for (uint32_t c = lq; c < cnt; c += NQ) {
            sNorm[c] = static_cast<int>(norm[dT + t0 + c]);
            if constexpr (WITH_COLS) sCol[c] = 0xffffffffu;
        }
        __syncthreads();

        for (uint32_t c = 0; c < cnt; ++c) {
            uint32_t packed = 0xffffffffu;
            if (active) {
                const uint32_t* tPtr = sTrain + c * uint32_t(DW);
                uint32_t dot = 0;
                #pragma unroll
                for (int k = 0; k < DW; ++k) {
                    dot = udot4add(qd[k], tPtr[k], dot);
                }
                const uint32_t d2 = static_cast<uint32_t>(
                    nq + sNorm[c] - 2 * static_cast<int>(dot));
                const uint32_t j = t0 + c;
                if (d2 < best) {
                    second = best;
                    best = d2;
                    bestIdx = j;
                } else if (d2 < second) {
                    second = d2;
                }
                packed = (d2 << 6) | lq;
            }
            if constexpr (WITH_COLS) {
                if (packed != 0xffffffffu) atomicMin(&sCol[c], packed);
            }
        }

        if constexpr (WITH_COLS) {
            __syncthreads();
            for (uint32_t c = lq; c < cnt; c += NQ) {
                colPartial[colBase + qBlock * nTrain + t0 + c] = sCol[c];
            }
        }
    }

    if (active) {
        result[outA + q] = make_uint4(bestIdx, best, second, 0u);
    }
}

template <int DW, bool WITH_COLS, uint32_t NQ>
__global__ void match_impl_kernel(
    MatchArgs args,
    uint32_t dQ, uint32_t nQuery, uint32_t dT, uint32_t nTrain,
    uint32_t outA, uint32_t colBase) {
    match_pair_body<DW, WITH_COLS, NQ>(
        args.desc, args.norm, args.result, args.colPartial,
        dQ, nQuery, dT, nTrain, outA, colBase, blockIdx.x);
}

template <int DW>
__global__ void match_rows_batched_kernel(
    MatchArgs args,
    const MatchRowJob* __restrict__ jobs,
    const uint32_t* __restrict__ blockToJob) {
    const uint32_t packed = blockToJob[blockIdx.x];
    const uint32_t jobIdx = packed >> 8;
    const uint32_t qBlock = packed & 0xffu;
    const MatchRowJob j = jobs[jobIdx];
    match_pair_body<DW, false, kTQR>(
        args.desc, args.norm, args.result, nullptr,
        j.dQ, j.nQuery, j.dT, j.nTrain, j.outA, 0u, qBlock);
}

__global__ void reduce_cols_kernel(
    MatchArgs args, uint32_t nTrain, uint32_t outB, uint32_t numWG, uint32_t colBase) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nTrain) return;

    uint32_t bestD2 = 0xffffffffu, bestIdx = 0xffffffffu;
    for (uint32_t w = 0; w < numWG; ++w) {
        const uint32_t packed = args.colPartial[colBase + w * nTrain + j];
        if (packed == 0xffffffffu) continue;
        const uint32_t d2 = packed >> 6;
        const uint32_t gi = w * kTQ + (packed & 63u);
        if (d2 < bestD2 || (d2 == bestD2 && gi < bestIdx)) {
            bestD2 = d2;
            bestIdx = gi;
        }
    }
    args.result[outB + j] = make_uint4(bestIdx, bestD2, 0xffffffffu, 0u);
}

struct MatchRowsBatcherState {
    int descWords = 32;
    MatchArgs args{};
    std::vector<MatchRowJob> jobs;
    std::vector<uint32_t> blockToJob;
    MatchRowJob* dJobs = nullptr;
    size_t dJobsCap = 0;
    uint32_t* dBlockToJob = nullptr;
    size_t dBlockToJobCap = 0;

    ~MatchRowsBatcherState() {
        if (dJobs) cudaFree(dJobs);
        if (dBlockToJob) cudaFree(dBlockToJob);
    }

    void ensureDevice(size_t nJobs, size_t nBlocks) {
        if (nJobs > dJobsCap) {
            if (dJobs) cudaFree(dJobs);
            dJobsCap = (nJobs < 512) ? 512 : nJobs * 2;
            SFM_CUDA_CHECK(cudaMalloc(&dJobs, dJobsCap * sizeof(MatchRowJob)));
        }
        if (nBlocks > dBlockToJobCap) {
            if (dBlockToJob) cudaFree(dBlockToJob);
            dBlockToJobCap = (nBlocks < 1024) ? 1024 : nBlocks * 2;
            SFM_CUDA_CHECK(cudaMalloc(&dBlockToJob, dBlockToJobCap * sizeof(uint32_t)));
        }
    }
};

template <int DW>
void registerMatchImpl(VkContext& ctx) {
    ctx.registerLauncher("descriptor_norms",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            const auto* desc = static_cast<const uint32_t*>(b.ptr[0]);
            auto* norm = static_cast<uint32_t*>(b.ptr[1]);
            descriptor_norms_kernel<DW><<<gx, 64, 0, s>>>(desc, norm, p.u0, p.u1);
        });
    ctx.registerLauncher("match_pair",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            match_impl_kernel<DW, true, kTQ><<<gx, kTQ, 0, s>>>(
                makeMatchArgs(b), p.u0, p.u1, p.u2, p.u3, p.u4, p.u7);
        });
    ctx.registerLauncher("match_rows",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            match_impl_kernel<DW, false, kTQR><<<gx, kTQR, 0, s>>>(
                makeMatchArgs(b), p.u0, p.u1, p.u2, p.u3, p.u4, 0u);
        });
    ctx.registerLauncher("reduce_cols",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            reduce_cols_kernel<<<gx, 64, 0, s>>>(
                makeMatchArgs(b), p.u3, p.u5, p.u6, p.u7);
        });
}

}  // namespace

void registerMatchLaunchers(VkContext& ctx, int descWords) {
    ctx.setMatchDescWords(descWords);
    if (descWords >= 64) {
        registerMatchImpl<64>(ctx);
    } else {
        registerMatchImpl<32>(ctx);
    }
}

void* createMatchRowsBatcher(int descWords) {
    auto* st = new MatchRowsBatcherState();
    st->descWords = descWords;
    return st;
}

void destroyMatchRowsBatcher(void* ptr) {
    delete static_cast<MatchRowsBatcherState*>(ptr);
}

bool enqueueMatchRows(void* ptr, cudaStream_t s, const BindingTable& b,
                      uint32_t gx, const Push& p) {
    if (!ptr || gx == 0 || gx > 255u) return false;
    auto* st = static_cast<MatchRowsBatcherState*>(ptr);
    const MatchArgs args = makeMatchArgs(b);
    if (!st->jobs.empty() &&
        (st->args.desc != args.desc || st->args.norm != args.norm ||
         st->args.result != args.result)) {
        flushMatchRows(ptr, s);
    }
    st->args = args;
    const uint32_t jobIdx = static_cast<uint32_t>(st->jobs.size());
    st->jobs.push_back(MatchRowJob{p.u0, p.u1, p.u2, p.u3, p.u4});
    for (uint32_t lb = 0; lb < gx; ++lb) {
        st->blockToJob.push_back((jobIdx << 8) | lb);
    }
    return true;
}

void flushMatchRows(void* ptr, cudaStream_t s) {
    if (!ptr) return;
    auto* st = static_cast<MatchRowsBatcherState*>(ptr);
    const size_t nJobs = st->jobs.size();
    if (nJobs == 0) return;

    if (nJobs == 1) {
        const MatchRowJob& j = st->jobs[0];
        const uint32_t gx = static_cast<uint32_t>(st->blockToJob.size());
        if (st->descWords >= 64) {
            match_impl_kernel<64, false, kTQR><<<gx, kTQR, 0, s>>>(
                st->args, j.dQ, j.nQuery, j.dT, j.nTrain, j.outA, 0u);
        } else {
            match_impl_kernel<32, false, kTQR><<<gx, kTQR, 0, s>>>(
                st->args, j.dQ, j.nQuery, j.dT, j.nTrain, j.outA, 0u);
        }
    } else {
        const size_t nBlocks = st->blockToJob.size();
        st->ensureDevice(nJobs, nBlocks);
        SFM_CUDA_CHECK(cudaMemcpyAsync(
            st->dJobs, st->jobs.data(), nJobs * sizeof(MatchRowJob),
            cudaMemcpyHostToDevice, s));
        SFM_CUDA_CHECK(cudaMemcpyAsync(
            st->dBlockToJob, st->blockToJob.data(), nBlocks * sizeof(uint32_t),
            cudaMemcpyHostToDevice, s));
        if (st->descWords >= 64) {
            match_rows_batched_kernel<64><<<static_cast<uint32_t>(nBlocks), kTQR, 0, s>>>(
                st->args, st->dJobs, st->dBlockToJob);
        } else {
            match_rows_batched_kernel<32><<<static_cast<uint32_t>(nBlocks), kTQR, 0, s>>>(
                st->args, st->dJobs, st->dBlockToJob);
        }
    }
    st->jobs.clear();
    st->blockToJob.clear();
}

}  // namespace sfm_cuda
