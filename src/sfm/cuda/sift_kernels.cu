// Native CUDA port of src/sfm/shaders/sift/sift.slang (all 8 kernels).
// Bit-compatible with spirula-studio's SiftExtractor (sfm/feature/Sift.h).
#include "sfm/cuda/CudaContext.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace sfm_cuda {
namespace {

static constexpr int kS = 3;
static constexpr int kGaussPerOct = kS + 3;  // 6
static constexpr float kSigma0 = 1.6f;
static constexpr int kFirstOctave = -1;
static constexpr float kPi2 = 6.2831853071795864f;

static constexpr int kNbp = 4;
static constexpr int kNbo = 8;
static constexpr int kNori = 36;
static constexpr float kMagnif = 3.0f;

static constexpr int kKpStride = 6;
static constexpr int kOkpStride = 8;

static constexpr int kBT = 32;
static constexpr int kBTR = 13;
static constexpr int kBTIn = kBT + 2 * kBTR;  // 58

static constexpr int kDescKpPerGroup = 2;
static constexpr int kNSq = kNbp + 1;  // 5

struct SiftPush {
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
};

__device__ __forceinline__ SiftPush unpackPush(const Push& p) {
    SiftPush sp;
    sp.p0 = p.u0;
    sp.p1 = p.u1;
    sp.p2 = p.u2;
    sp.p3 = p.u3;
    sp.p4 = __float_as_uint(p.f0);
    sp.p5 = __float_as_uint(p.f1);
    sp.p6 = __float_as_uint(p.f2);
    sp.p7 = __float_as_uint(p.f3);
    return sp;
}

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return max(lo, min(hi, v));
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fmaxf(lo, fminf(hi, v));
}

// =====================================================================
// Pyramid construction
// =====================================================================

__global__ void sift_upsample_kernel(BindingTable b, Push raw) {
    const SiftPush sp = unpackPush(raw);
    const uint32_t ox = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= sp.p3 || oy >= sp.p4) return;
    const auto* img_in = static_cast<const float*>(b.ptr[0]);
    auto* tmpH = static_cast<float*>(b.ptr[3]);
    const int inW = static_cast<int>(sp.p1);
    const int inH = static_cast<int>(sp.p2);
    const float fx = 0.5f * float(ox) - 0.25f;
    const float fy = 0.5f * float(oy) - 0.25f;
    const int x0 = static_cast<int>(floorf(fx));
    const int y0 = static_cast<int>(floorf(fy));
    const float wx = fx - float(x0);
    const float wy = fy - float(y0);
    const int x0c = clampi(x0, 0, inW - 1), x1c = clampi(x0 + 1, 0, inW - 1);
    const int y0c = clampi(y0, 0, inH - 1), y1c = clampi(y0 + 1, 0, inH - 1);
    const float a = img_in[y0c * inW + x0c], c_v = img_in[y0c * inW + x1c];
    const float d = img_in[y1c * inW + x0c], e = img_in[y1c * inW + x1c];
    const float top = a + (c_v - a) * wx;
    const float bot = d + (e - d) * wx;
    tmpH[oy * sp.p3 + ox] = top + (bot - top) * wy;
}

template <int R>
__device__ __forceinline__ void blurTile(
    const SiftPush& sp, const float* __restrict__ tmpH,
    float* __restrict__ gauss, float* __restrict__ dog,
    const float* __restrict__ weights,
    float* __restrict__ btIn, float* __restrict__ btMid) {
    const int W = static_cast<int>(sp.p2);
    const int H = static_cast<int>(sp.p3);
    const int x0 = static_cast<int>(blockIdx.x) * kBT;
    const int y0 = static_cast<int>(blockIdx.y) * kBT;
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    constexpr int N = kBT + 2 * R;
    float w[2 * R + 1];
    #pragma unroll
    for (int k = 0; k <= 2 * R; ++k) w[k] = weights[sp.p4 + uint32_t(k)];

    for (int ly = ty; ly < N; ly += 8) {
        const uint32_t row = uint32_t(clampi(y0 - R + ly, 0, H - 1)) * uint32_t(W);
        for (int lx = tx; lx < N; lx += 32) {
            const uint32_t si = row + uint32_t(clampi(x0 - R + lx, 0, W - 1));
            btIn[ly * kBTIn + lx] = (sp.p7 != 0u) ? tmpH[si] : gauss[sp.p0 + si];
        }
    }
    __syncthreads();

    for (int ly = ty; ly < N; ly += 8) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k <= 2 * R; ++k)
            acc += w[k] * btIn[ly * kBTIn + tx + k];
        btMid[ly * kBT + tx] = acc;
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int r0 = 4 * ty;
    #pragma unroll
    for (int m = 0; m <= 2 * R + 3; ++m) {
        const float v = btMid[(r0 + m) * kBT + tx];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (m - j >= 0 && m - j <= 2 * R) acc[j] += w[m - j] * v;
        }
    }
    const int x = x0 + tx;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int y = y0 + r0 + j;
        if (x < W && y < H) {
            const uint32_t o = uint32_t(y) * uint32_t(W) + uint32_t(x);
            gauss[sp.p1 + o] = acc[j];
            if (sp.p6 != 0xffffffffu)
                dog[sp.p6 + o] = acc[j] - btIn[(r0 + j + R) * kBTIn + tx + R];
        }
    }
}

__global__ void sift_blur_dog_kernel(BindingTable b, Push raw) {
    __shared__ float btIn[kBTIn * kBTIn];
    __shared__ float btMid[kBTIn * kBT];
    const SiftPush sp = unpackPush(raw);
    auto* gauss = static_cast<float*>(b.ptr[1]);
    auto* dog = static_cast<float*>(b.ptr[2]);
    const auto* tmpH = static_cast<const float*>(b.ptr[3]);
    const auto* weights = static_cast<const float*>(b.ptr[4]);
    switch (sp.p5) {
        case 5: blurTile<5>(sp, tmpH, gauss, dog, weights, btIn, btMid); break;
        case 7: blurTile<7>(sp, tmpH, gauss, dog, weights, btIn, btMid); break;
        case 8: blurTile<8>(sp, tmpH, gauss, dog, weights, btIn, btMid); break;
        case 10: blurTile<10>(sp, tmpH, gauss, dog, weights, btIn, btMid); break;
        case 13: blurTile<13>(sp, tmpH, gauss, dog, weights, btIn, btMid); break;
    }
}

__global__ void sift_downsample_kernel(BindingTable b, Push raw) {
    const SiftPush sp = unpackPush(raw);
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= sp.p3 || y >= sp.p4) return;
    auto* gauss = static_cast<float*>(b.ptr[1]);
    gauss[sp.p1 + y * sp.p3 + x] = gauss[sp.p0 + (2u * y) * sp.p2 + (2u * x)];
}

// =====================================================================
// Extrema detection + subpixel refinement
// =====================================================================

__device__ __forceinline__ float dogAt(const float* dog, uint32_t off, uint32_t W, int x, int y) {
    return dog[off + uint32_t(y) * W + uint32_t(x)];
}

__global__ void sift_extrema_kernel(BindingTable b, Push raw) {
    const SiftPush sp = unpackPush(raw);
    const int W = static_cast<int>(sp.p3);
    const int H = static_cast<int>(sp.p4);
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x < 1 || y < 1 || x >= W - 1 || y >= H - 1) return;

    const auto* dog = static_cast<const float*>(b.ptr[2]);
    auto* kp = static_cast<float*>(b.ptr[7]);
    auto* kpcount = static_cast<uint32_t*>(b.ptr[8]);

    const float peakThresh = __uint_as_float(sp.p6);
    const float edgeThresh = __uint_as_float(sp.p7);
    const uint32_t layer = sp.p3 * sp.p4;
    const uint32_t offC = sp.p2 + sp.p1 * layer;
    const uint32_t offL = offC - layer;
    const uint32_t offU = offC + layer;

    const float v = dogAt(dog, offC, sp.p3, x, y);
    if (fabsf(v) < 0.8f * peakThresh) return;

    bool isMax = true, isMin = true;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const float n0 = dogAt(dog, offL, sp.p3, x + dx, y + dy);
            const float n1 = dogAt(dog, offC, sp.p3, x + dx, y + dy);
            const float n2 = dogAt(dog, offU, sp.p3, x + dx, y + dy);
            if (!(dx == 0 && dy == 0)) {
                if (n1 >= v) isMax = false;
                if (n1 <= v) isMin = false;
            }
            if (n0 >= v) isMax = false;
            if (n0 <= v) isMin = false;
            if (n2 >= v) isMax = false;
            if (n2 <= v) isMin = false;
        }
    }
    if (!isMax && !isMin) return;

    int xi = x, yi = y, si = static_cast<int>(sp.p1);
    float ox = 0.0f, oy = 0.0f, os = 0.0f;
    float Dval = v;
    bool ok = false;
    for (int it = 0; it < 5; ++it) {
        const uint32_t oC = sp.p2 + uint32_t(si) * layer;
        const uint32_t oL = oC - layer;
        const uint32_t oU = oC + layer;
        const float c = dogAt(dog, oC, sp.p3, xi, yi);
        const float dx = 0.5f * (dogAt(dog, oC, sp.p3, xi + 1, yi) - dogAt(dog, oC, sp.p3, xi - 1, yi));
        const float dy = 0.5f * (dogAt(dog, oC, sp.p3, xi, yi + 1) - dogAt(dog, oC, sp.p3, xi, yi - 1));
        const float ds = 0.5f * (dogAt(dog, oU, sp.p3, xi, yi) - dogAt(dog, oL, sp.p3, xi, yi));
        const float dxx = dogAt(dog, oC, sp.p3, xi + 1, yi) + dogAt(dog, oC, sp.p3, xi - 1, yi) - 2.0f * c;
        const float dyy = dogAt(dog, oC, sp.p3, xi, yi + 1) + dogAt(dog, oC, sp.p3, xi, yi - 1) - 2.0f * c;
        const float dss = dogAt(dog, oU, sp.p3, xi, yi) + dogAt(dog, oL, sp.p3, xi, yi) - 2.0f * c;
        const float dxy = 0.25f * (dogAt(dog, oC, sp.p3, xi + 1, yi + 1) - dogAt(dog, oC, sp.p3, xi - 1, yi + 1) -
                                   dogAt(dog, oC, sp.p3, xi + 1, yi - 1) + dogAt(dog, oC, sp.p3, xi - 1, yi - 1));
        const float dxs = 0.25f * (dogAt(dog, oU, sp.p3, xi + 1, yi) - dogAt(dog, oU, sp.p3, xi - 1, yi) -
                                   dogAt(dog, oL, sp.p3, xi + 1, yi) + dogAt(dog, oL, sp.p3, xi - 1, yi));
        const float dys = 0.25f * (dogAt(dog, oU, sp.p3, xi, yi + 1) - dogAt(dog, oU, sp.p3, xi, yi - 1) -
                                   dogAt(dog, oL, sp.p3, xi, yi + 1) + dogAt(dog, oL, sp.p3, xi, yi - 1));
        const float c00 = dyy * dss - dys * dys;
        const float c01 = dxs * dys - dxy * dss;
        const float c02 = dxy * dys - dxs * dyy;
        const float det = dxx * c00 + dxy * c01 + dxs * c02;
        if (fabsf(det) < 1e-18f) return;
        const float idet = 1.0f / det;
        const float c11 = dxx * dss - dxs * dxs;
        const float c12 = dxs * dxy - dxx * dys;
        const float c22 = dxx * dyy - dxy * dxy;
        ox = -idet * (c00 * dx + c01 * dy + c02 * ds);
        oy = -idet * (c01 * dx + c11 * dy + c12 * ds);
        os = -idet * (c02 * dx + c12 * dy + c22 * ds);
        Dval = c + 0.5f * (dx * ox + dy * oy + ds * os);
        if (fabsf(ox) < 0.5f && fabsf(oy) < 0.5f && fabsf(os) < 0.5f) {
            ok = true;
            break;
        }
        xi += static_cast<int>(rintf(clampf(ox, -1.0f, 1.0f)));
        yi += static_cast<int>(rintf(clampf(oy, -1.0f, 1.0f)));
        si += static_cast<int>(rintf(clampf(os, -1.0f, 1.0f)));
        if (xi < 1 || yi < 1 || xi >= W - 1 || yi >= H - 1 || si < 1 || si > kS) return;
    }
    if (!ok || fabsf(Dval) < peakThresh) return;

    {
        const uint32_t oC = sp.p2 + uint32_t(si) * layer;
        const float c = dogAt(dog, oC, sp.p3, xi, yi);
        const float dxx = dogAt(dog, oC, sp.p3, xi + 1, yi) + dogAt(dog, oC, sp.p3, xi - 1, yi) - 2.0f * c;
        const float dyy = dogAt(dog, oC, sp.p3, xi, yi + 1) + dogAt(dog, oC, sp.p3, xi, yi - 1) - 2.0f * c;
        const float dxy = 0.25f * (dogAt(dog, oC, sp.p3, xi + 1, yi + 1) - dogAt(dog, oC, sp.p3, xi - 1, yi + 1) -
                                   dogAt(dog, oC, sp.p3, xi + 1, yi - 1) + dogAt(dog, oC, sp.p3, xi - 1, yi - 1));
        const float tr = dxx + dyy;
        const float det = dxx * dyy - dxy * dxy;
        if (det <= 0.0f) return;
        if (tr * tr * edgeThresh >= (edgeThresh + 1.0f) * (edgeThresh + 1.0f) * det) return;
    }

    const float s_cont = float(si) + os;
    const uint32_t slot = atomicAdd(&kpcount[0], 1u);
    if (slot >= sp.p5) return;
    const uint32_t kb = slot * uint32_t(kKpStride);
    kp[kb + 0] = float(xi) + ox;
    kp[kb + 1] = float(yi) + oy;
    kp[kb + 2] = float(sp.p0);
    kp[kb + 3] = s_cont;
    kp[kb + 4] = kSigma0 * exp2f(s_cont / float(kS));
    kp[kb + 5] = fabsf(Dval);
}

// =====================================================================
// Gradient sampling & orientation assignment
// =====================================================================

__device__ __forceinline__ void gradAt(
    const float* gauss, uint32_t off, int W, int H, int x, int y, float& mag, float& ang) {
    const int xa = clampi(x + 1, 0, W - 1), xb = clampi(x - 1, 0, W - 1);
    const int ya = clampi(y + 1, 0, H - 1), yb = clampi(y - 1, 0, H - 1);
    const float gx = 0.5f * (gauss[off + uint32_t(y) * W + xa] - gauss[off + uint32_t(y) * W + xb]);
    const float gy = 0.5f * (gauss[off + uint32_t(ya) * W + x] - gauss[off + uint32_t(yb) * W + x]);
    mag = sqrtf(gx * gx + gy * gy);
    float a = atan2f(gy, gx);
    if (a < 0.0f) a += kPi2;
    ang = a;
}

__device__ __forceinline__ uint32_t gaussLevelIndex(uint32_t oct, float s_cont) {
    const int s = clampi(static_cast<int>(rintf(s_cont)), 0, kGaussPerOct - 1);
    return oct * uint32_t(kGaussPerOct) + uint32_t(s);
}

__global__ void sift_orient_kernel(BindingTable b, Push raw) {
    const SiftPush sp = unpackPush(raw);
    const uint32_t ki = (blockIdx.x * blockDim.x + threadIdx.x) + sp.p3;
    if (ki >= sp.p0) return;

    const auto* gauss = static_cast<const float*>(b.ptr[1]);
    const auto* glev = static_cast<const uint4*>(b.ptr[5]);
    const auto* kp = static_cast<const float*>(b.ptr[7]);
    auto* okp = static_cast<float*>(b.ptr[9]);
    auto* okpcount = static_cast<uint32_t*>(b.ptr[10]);

    const uint32_t kb = ki * uint32_t(kKpStride);
    const float x_oct = kp[kb + 0], y_oct = kp[kb + 1];
    const uint32_t oct = static_cast<uint32_t>(kp[kb + 2]);
    const float s_cont = kp[kb + 3], sigma_oct = kp[kb + 4];

    const uint32_t gi = gaussLevelIndex(oct, s_cont);
    const uint4 L = glev[gi];
    const uint32_t off = L.x;
    const int W = static_cast<int>(L.y), H = static_cast<int>(L.z);

    const float sigmaw = 1.5f * sigma_oct;
    const int R = static_cast<int>(floorf(3.0f * sigmaw));
    const int xi = static_cast<int>(rintf(x_oct));
    const int yi = static_cast<int>(rintf(y_oct));

    float hist[kNori];
    #pragma unroll
    for (int i = 0; i < kNori; ++i) hist[i] = 0.0f;
    const float inv2s2 = 1.0f / (2.0f * sigmaw * sigmaw);
    for (int dy = -R; dy <= R; ++dy) {
        for (int dx = -R; dx <= R; ++dx) {
            const int px = xi + dx, py = yi + dy;
            if (px < 0 || py < 0 || px >= W || py >= H) continue;
            const float r2 = float(dx * dx + dy * dy);
            if (r2 > float(R * R) + 0.5f) continue;
            float mag, ang;
            gradAt(gauss, off, W, H, px, py, mag, ang);
            const float w = expf(-r2 * inv2s2) * mag;
            int bin = static_cast<int>(floorf(ang / kPi2 * float(kNori))) % kNori;
            if (bin < 0) bin += kNori;
            hist[bin] += w;
        }
    }

    for (int pass = 0; pass < 6; ++pass) {
        float prev = hist[kNori - 1];
        const float first = hist[0];
        #pragma unroll
        for (int i = 0; i < kNori; ++i) {
            const float next = (i + 1 < kNori) ? hist[i + 1] : first;
            const float cur = hist[i];
            hist[i] = (prev + cur + next) / 3.0f;
            prev = cur;
        }
    }

    float maxh = 0.0f;
    #pragma unroll
    for (int i = 0; i < kNori; ++i) maxh = fmaxf(maxh, hist[i]);
    if (maxh <= 0.0f) return;
    const float thresh = 0.8f * maxh;

    float bestVal[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float bestAng[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int nbest = 0;
    const int cap = static_cast<int>(min(sp.p1, 4u));
    for (int i = 0; i < kNori; ++i) {
        const float h0 = hist[(i + kNori - 1) % kNori];
        const float h1 = hist[i];
        const float h2 = hist[(i + 1) % kNori];
        if (h1 <= h0 || h1 <= h2 || h1 < thresh) continue;
        const float di = 0.5f * (h0 - h2) / (h0 - 2.0f * h1 + h2);
        float ang = kPi2 * (float(i) + di) / float(kNori);
        if (ang < 0.0f) ang += kPi2;
        if (ang >= kPi2) ang -= kPi2;
        int pos = nbest;
        while (pos > 0 && bestVal[pos - 1] < h1) {
            if (pos < cap) {
                bestVal[pos] = bestVal[pos - 1];
                bestAng[pos] = bestAng[pos - 1];
            }
            --pos;
        }
        if (pos < cap) {
            bestVal[pos] = h1;
            bestAng[pos] = ang;
            if (nbest < cap) ++nbest;
        }
    }

    const float octSize = exp2f(float(static_cast<int>(oct) + kFirstOctave));
    for (int i = 0; i < nbest; ++i) {
        const uint32_t slot = atomicAdd(&okpcount[0], 1u);
        if (slot >= sp.p2) return;
        const uint32_t ob = slot * uint32_t(kOkpStride);
        okp[ob + 0] = x_oct * octSize;
        okp[ob + 1] = y_oct * octSize;
        okp[ob + 2] = sigma_oct * octSize;
        okp[ob + 3] = bestAng[i];
        okp[ob + 4] = x_oct;
        okp[ob + 5] = y_oct;
        okp[ob + 6] = sigma_oct;
        okp[ob + 7] = float(oct);
    }
}

// =====================================================================
// Top-K selection by scale
// =====================================================================

__global__ void sift_scale_hist_kernel(BindingTable b, Push raw) {
    const SiftPush sp = unpackPush(raw);
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sp.p0) return;
    const auto* okp = static_cast<const float*>(b.ptr[9]);
    auto* scalehist = static_cast<uint32_t*>(b.ptr[12]);
    const float scale = okp[i * uint32_t(kOkpStride) + 2];
    int bin = static_cast<int>(
        floorf((log2f(fmaxf(scale, 1e-8f)) - __uint_as_float(sp.p2)) *
               __uint_as_float(sp.p3) * float(sp.p1)));
    bin = clampi(bin, 0, static_cast<int>(sp.p1) - 1);
    atomicAdd(&scalehist[uint32_t(bin)], 1u);
}

__global__ void sift_select_topk_kernel(BindingTable b, Push raw) {
    const SiftPush sp = unpackPush(raw);
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sp.p0) return;
    const auto* okp = static_cast<const float*>(b.ptr[9]);
    auto* fokp = static_cast<float*>(b.ptr[13]);
    auto* selcount = static_cast<uint32_t*>(b.ptr[14]);
    const uint32_t ib = i * uint32_t(kOkpStride);
    if (okp[ib + 2] < __uint_as_float(sp.p1)) return;
    const uint32_t slot = atomicAdd(&selcount[0], 1u);
    if (slot >= sp.p2) return;
    const uint32_t ob = slot * uint32_t(kOkpStride);
    #pragma unroll
    for (int k = 0; k < kOkpStride; ++k) fokp[ob + k] = okp[ib + k];
}

// =====================================================================
// 128-D RootSIFT descriptor
// =====================================================================

__global__ void sift_descriptor_kernel(BindingTable b, Push raw) {
    __shared__ float descPart[kDescKpPerGroup * kNSq * kNSq * 4 * kNbo];
    __shared__ float descSh[kDescKpPerGroup * 128];
    __shared__ float descScal[kDescKpPerGroup * 3];

    const SiftPush sp = unpackPush(raw);
    const auto* gauss = static_cast<const float*>(b.ptr[1]);
    const auto* glev = static_cast<const uint4*>(b.ptr[5]);
    auto* desc = static_cast<uint32_t*>(b.ptr[11]);
    const auto* fokp = static_cast<const float*>(b.ptr[13]);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = threadIdx.x >> 5;
    const uint32_t ki = (blockIdx.x * blockDim.x + threadIdx.x) / 32u + sp.p1;
    const bool valid = (ki < sp.p0);

    float h[4 * kNbo];
    #pragma unroll
    for (int i = 0; i < 4 * kNbo; ++i) h[i] = 0.0f;

    if (valid && lane < uint32_t(kNSq * kNSq)) {
        const uint32_t ob = ki * uint32_t(kOkpStride);
        const float theta = fokp[ob + 3];
        const float x_oct = fokp[ob + 4], y_oct = fokp[ob + 5], sigma_oct = fokp[ob + 6];
        const uint32_t oct = static_cast<uint32_t>(fokp[ob + 7]);
        const float s_cont = float(kS) * log2f(sigma_oct / kSigma0);
        const uint32_t gi = gaussLevelIndex(oct, s_cont);
        const uint4 L = glev[gi];
        const uint32_t off = L.x;
        const int W = static_cast<int>(L.y), H = static_cast<int>(L.z);

        const float binSize = kMagnif * sigma_oct;
        const int R = static_cast<int>(floorf(1.41421356f * binSize * float(kNbp + 1) * 0.5f + 0.5f));
        const float ct = cosf(theta), st = sinf(theta);
        const int xi = static_cast<int>(rintf(x_oct));
        const int yi = static_cast<int>(rintf(y_oct));
        const float sigScale = float(kNbp) * 0.5f;
        const float inv2s2 = 1.0f / (2.0f * sigScale * sigScale);

        const int qx = static_cast<int>(lane % uint32_t(kNSq));
        const int qy = static_cast<int>(lane / uint32_t(kNSq));
        const float rxc = (float(qx) - 2.0f) * binSize;
        const float ryc = (float(qy) - 2.0f) * binSize;
        const float ccx = ct * rxc - st * ryc;
        const float ccy = st * rxc + ct * ryc;
        const float ext = 0.5f * binSize * (fabsf(ct) + fabsf(st)) + 1.0f;
        const int x0 = max(max(-R, -xi), static_cast<int>(floorf(ccx - ext)));
        const int x1 = min(min(R, W - 1 - xi), static_cast<int>(ceilf(ccx + ext)));
        const int y0 = max(max(-R, -yi), static_cast<int>(floorf(ccy - ext)));
        const int y1 = min(min(R, H - 1 - yi), static_cast<int>(ceilf(ccy + ext)));

        for (int iy = 0; iy < static_cast<int>(sp.p2); ++iy) {
            for (int ix = 0; ix < static_cast<int>(sp.p2); ++ix) {
                const int dx = x0 + ix, dy = y0 + iy;
                if (dx > x1 || dy > y1) continue;
                const float rx = (ct * float(dx) + st * float(dy)) / binSize;
                const float ry = (-st * float(dx) + ct * float(dy)) / binSize;
                const float bx = rx + float(kNbp) * 0.5f - 0.5f;
                const float by = ry + float(kNbp) * 0.5f - 0.5f;
                if (bx <= -1.0f || bx >= float(kNbp) || by <= -1.0f || by >= float(kNbp)) continue;
                const int bx0 = static_cast<int>(floorf(bx));
                const int by0 = static_cast<int>(floorf(by));
                if (bx0 != qx - 1 || by0 != qy - 1) continue;

                float mag, ang;
                gradAt(gauss, off, W, H, xi + dx, yi + dy, mag, ang);
                const float w = expf(-(rx * rx + ry * ry) * inv2s2) * mag;
                float ro = ang - theta;
                if (ro < 0.0f) ro += kPi2;
                if (ro >= kPi2) ro -= kPi2;
                const float ob_c = ro / kPi2 * float(kNbo);
                const int ob0 = static_cast<int>(floorf(ob_c));
                const float fx = bx - float(bx0), fy = by - float(by0), fo = ob_c - float(ob0);
                const int o0 = ((ob0 % kNbo) + kNbo) % kNbo;
                const int o1 = (o0 + 1) % kNbo;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float wx = ((c & 1) == 0) ? (1.0f - fx) : fx;
                    const float wy = ((c & 2) == 0) ? (1.0f - fy) : fy;
                    const float a = w * wx * wy;
                    const float v0 = a * (1.0f - fo), v1 = a * fo;
                    #pragma unroll
                    for (int k = 0; k < kNbo; ++k) {
                        if (k == o0) h[c * kNbo + k] += v0;
                        if (k == o1) h[c * kNbo + k] += v1;
                    }
                }
            }
        }
    }

    const uint32_t pb = slot * uint32_t(kNSq * kNSq * 4 * kNbo);
    if (lane < uint32_t(kNSq * kNSq)) {
        #pragma unroll
        for (int i = 0; i < 4 * kNbo; ++i)
            descPart[pb + lane * uint32_t(4 * kNbo) + uint32_t(i)] = h[i];
    }
    __syncthreads();

    const uint32_t sb = slot * 128u;
    if (lane < uint32_t(kNbp * kNbp)) {
        const int cx = static_cast<int>(lane) % kNbp;
        const int cy = static_cast<int>(lane) / kNbp;
        #pragma unroll
        for (int k = 0; k < kNbo; ++k) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qx = cx + 1 - (j & 1);
                const int qy = cy + 1 - (j >> 1);
                sum += descPart[pb + uint32_t((qy * kNSq + qx) * 4 * kNbo + j * kNbo + k)];
            }
            descSh[sb + lane * uint32_t(kNbo) + uint32_t(k)] = sum;
        }
    }
    __syncthreads();

    if (lane == 0u) {
        float norm = 0.0f;
        for (int i = 0; i < 128; ++i) norm += descSh[sb + i] * descSh[sb + i];
        norm = sqrtf(norm) + 1e-12f;
        const float clip = 0.2f * norm;
        float norm2 = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float v = fminf(descSh[sb + i], clip);
            norm2 += v * v;
        }
        norm2 = sqrtf(norm2) + 1e-12f;
        float l1 = 0.0f;
        for (int i = 0; i < 128; ++i) l1 += fminf(descSh[sb + i], clip) / norm2;
        descScal[slot * 3 + 0] = clip;
        descScal[slot * 3 + 1] = norm2;
        descScal[slot * 3 + 2] = l1 + 1e-12f;
    }
    __syncthreads();

    if (!valid || lane >= uint32_t(kNbp * kNbp)) return;
    const float clip = descScal[slot * 3 + 0];
    const float norm2 = descScal[slot * 3 + 1];
    const float l1 = descScal[slot * 3 + 2];
    const uint32_t base = ki * 32u + lane * 2u;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t packed = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = sqrtf(fminf(descSh[sb + lane * 8u + uint32_t(j * 4 + k)], clip) / norm2 / l1);
            int q = clampi(static_cast<int>(rintf(512.0f * v)), 0, 255);
            packed |= uint32_t(q) << (8 * k);
        }
        desc[base + uint32_t(j)] = packed;
    }
}

}  // namespace

void registerSiftLaunchers(VkContext& ctx) {
    ctx.registerLauncher("upsample",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t gy, const Push& p) {
            sift_upsample_kernel<<<dim3(gx, gy, 1), dim3(16, 16, 1), 0, s>>>(b, p);
        });
    ctx.registerLauncher("blur_dog",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t gy, const Push& p) {
            sift_blur_dog_kernel<<<dim3(gx, gy, 1), dim3(32, 8, 1), 0, s>>>(b, p);
        });
    ctx.registerLauncher("downsample",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t gy, const Push& p) {
            sift_downsample_kernel<<<dim3(gx, gy, 1), dim3(16, 16, 1), 0, s>>>(b, p);
        });
    ctx.registerLauncher("extrema",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t gy, const Push& p) {
            sift_extrema_kernel<<<dim3(gx, gy, 1), dim3(16, 16, 1), 0, s>>>(b, p);
        });
    ctx.registerLauncher("orient",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            sift_orient_kernel<<<gx, 64, 0, s>>>(b, p);
        });
    ctx.registerLauncher("scale_hist",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            sift_scale_hist_kernel<<<gx, 64, 0, s>>>(b, p);
        });
    ctx.registerLauncher("select_topk",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            sift_select_topk_kernel<<<gx, 64, 0, s>>>(b, p);
        });
    ctx.registerLauncher("descriptor",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            sift_descriptor_kernel<<<gx, 64, 0, s>>>(b, p);
        });
}

}  // namespace sfm_cuda
