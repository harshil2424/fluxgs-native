// CUDA BA core solver kernels: Schur complement, blocked Cholesky, triangular
// solves, implicit-Schur PCG, two-level coarse preconditioner, camera priors,
// and parameter updates. Mirrors ba.slang + cholesky.slang + cg.slang + prior.slang.
#pragma once

#include "sfm/cuda/ba_common.cuh"

namespace sfm_cuda {

// ---- point_prep, y_prep, updates ----

template <typename Real>
__global__ void ba_point_prep_kernel(BindingTable b, Push p) {
    const uint32_t pt = blockIdx.x * blockDim.x + threadIdx.x;
    if (pt >= p.u0) return;
    Real A[9];
    const Real* App = B_R<Real>(b, 16);
    #pragma unroll
    for (int i = 0; i < 9; ++i) A[i] = App[9 * pt + i];
    const Real lam = Real(1.0) + Real(p.f0);
    A[0] *= lam;
    A[4] *= lam;
    A[8] *= lam;
    Real Ai[9];
    inverse3(A, Ai);
    Real* W = B_RW<Real>(b, 24);
    #pragma unroll
    for (int i = 0; i < 9; ++i) W[9 * pt + i] = Ai[i];
}

template <typename Real>
__global__ void ba_y_prep_kernel(BindingTable b, Push p) {
    const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x + p.u4;
    if (o >= p.u0) return;
    const uint32_t pt = B_U(b, 2)[o];
    const Real* W = B_R<Real>(b, 24);
    Real Wm[9], Jp[6];
    #pragma unroll
    for (int i = 0; i < 9; ++i) Wm[i] = W[9 * pt + i];
    #pragma unroll
    for (int i = 0; i < 6; ++i) Jp[i] = jpAt<Real>(b, 6 * o + i);
    Real* Y = B_RW<Real>(b, 25);
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        #pragma unroll
        for (int row = 0; row < 2; ++row)
            Y[6 * o + 2 * j + row] =
                Jp[row] * Wm[j] + Jp[2 + row] * Wm[3 + j] + Jp[4 + row] * Wm[6 + j];
}

template <typename Real, int MD>
__global__ void ba_schur_obs_kernel(BindingTable b, Push p) {
    const uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x + p.u4;
    if (ti >= p.u0) return;
    const uint32_t pt = B_U(b, 2)[ti];
    const Real* Wm = B_R<Real>(b, 24);
    const Real* Bp = B_R<Real>(b, 18);
    Real* S = B_RW<Real>(b, 12);
    Real* g = B_RW<Real>(b, 14);

    Real W[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) W[i] = Wm[9 * pt + i];

    uint32_t dof_i, jb_i, cols_i[MD];
    obsCamCols<MD>(b, ti, dof_i, jb_i, cols_i);
    Real Jci[2 * MD];
    for (uint32_t a = 0; a < 2 * dof_i; ++a) Jci[a] = jcAt<Real>(b, jb_i + a);

    Real Y[6];
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        #pragma unroll
        for (int row = 0; row < 2; ++row)
            Y[2 * j + row] = jpAt<Real>(b, 6 * ti + row) * W[j] +
                             jpAt<Real>(b, 6 * ti + 2 + row) * W[3 + j] +
                             jpAt<Real>(b, 6 * ti + 4 + row) * W[6 + j];

    const Real yb0 = Y[0] * Bp[3 * pt] + Y[2] * Bp[3 * pt + 1] + Y[4] * Bp[3 * pt + 2];
    const Real yb1 = Y[1] * Bp[3 * pt] + Y[3] * Bp[3 * pt + 1] + Y[5] * Bp[3 * pt + 2];
    const Real r0 = resAt<Real>(b, 2 * ti), r1 = resAt<Real>(b, 2 * ti + 1);
    for (uint32_t a = 0; a < dof_i; ++a) {
        for (uint32_t c = 0; c <= a; ++c) {
            Real v = Jci[2 * a] * Jci[2 * c] + Jci[2 * a + 1] * Jci[2 * c + 1];
            if (a == c) v *= (Real(1.0) + Real(p.f0));
            if (isFiniteR(v)) atomicAccum(S, pidx(cols_i[a], cols_i[c]), v);
        }
        const Real gv = Jci[2 * a] * (r0 - yb0) + Jci[2 * a + 1] * (r1 - yb1);
        if (isFiniteR(gv)) atomicAccum(g, cols_i[a], gv);
    }

    const uint32_t t0 = B_U(b, 8)[pt];
    const uint32_t t1 = B_U(b, 8)[pt + 1];
    for (uint32_t tj = t0; tj < t1; ++tj) {
        uint32_t dof_j, jb_j, cols_j[MD];
        obsCamCols<MD>(b, tj, dof_j, jb_j, cols_j);
        Real q00 = 0, q01 = 0, q10 = 0, q11 = 0;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const Real b0 = jpAt<Real>(b, 6 * tj + 2 * j);
            const Real b1 = jpAt<Real>(b, 6 * tj + 2 * j + 1);
            q00 += Y[2 * j] * b0;
            q01 += Y[2 * j] * b1;
            q10 += Y[2 * j + 1] * b0;
            q11 += Y[2 * j + 1] * b1;
        }
        for (uint32_t a = 0; a < dof_i; ++a) {
            const uint32_t row = cols_i[a];
            const Real z0 = Jci[2 * a] * q00 + Jci[2 * a + 1] * q10;
            const Real z1 = Jci[2 * a] * q01 + Jci[2 * a + 1] * q11;
            for (uint32_t c = 0; c < dof_j; ++c) {
                const uint32_t col = cols_j[c];
                if (row < col) continue;
                const Real v = z0 * jcAt<Real>(b, jb_j + 2 * c) +
                               z1 * jcAt<Real>(b, jb_j + 2 * c + 1);
                if (isFiniteR(v)) atomicAccum(S, pidx(row, col), -v);
            }
        }
    }
}

template <typename Real, int MD>
__global__ void ba_schur_pair_kernel(BindingTable b, Push p) {
    __shared__ Real g_pair[6 * kPrB + 4 * kPrB * kPrecDof];
    constexpr uint32_t kEl = (MD * MD + kPairWg - 1) / kPairWg;
    const uint32_t wgx = blockIdx.x + p.u4;
    const uint32_t gi = threadIdx.x;
    if (wgx >= p.u0) return;

    const uint2 ck = B_U2(b, 23)[wgx];
    const uint32_t off = ck.x;
    const uint32_t count = ck.y & 0x7FFFFFFFu;
    const bool useAtomic = (ck.y & 0x80000000u) != 0u;

    const uint2 e0 = B_U2(b, 22)[off];
    uint32_t dof_i, base0_i, dof_j, base0_j, cols_i[MD], cols_j[MD];
    obsCamCols<MD>(b, e0.x, dof_i, base0_i, cols_i);
    obsCamCols<MD>(b, e0.y, dof_j, base0_j, cols_j);
    const bool diag = (e0.x == e0.y);

    const uint32_t nel = dof_i * dof_j;
    Real acc[kEl], acc2[kEl];
    uint32_t elr[kEl], elc[kEl];
    #pragma unroll
    for (uint32_t k = 0; k < kEl; ++k) {
        acc[k] = Real(0);
        acc2[k] = Real(0);
        const uint32_t el = gi + kPairWg * k;
        elr[k] = el / dof_j;
        elc[k] = el - elr[k] * dof_j;
    }
    Real gacc = Real(0);

    const Real* Y = B_R<Real>(b, 25);
    const Real* Bp = B_R<Real>(b, 18);
    Real* S = B_RW<Real>(b, 12);
    Real* g = B_RW<Real>(b, 14);
    const uint2* entries = B_U2(b, 22);
    const uint32_t* jc_off = B_U(b, 10);
    const uint32_t* obs_pt = B_U(b, 2);

    const uint32_t kZs = 2 * MD;
    const uint32_t kPrJ = kPrZ + kPrB * kZs;
    for (uint32_t t0 = 0; t0 < count; t0 += kPrB) {
        const uint32_t nb = min(kPrB, count - t0);
        __syncthreads();
        for (uint32_t i = gi; i < nb * 6; i += kPairWg) {
            const uint32_t bi = i / 6, m = i - 6 * bi;
            const uint2 e = entries[off + t0 + bi];
            Real v;
            if (m < 4) {
                const uint32_t qr = m >> 1, qs = m & 1;
                v = Y[6 * e.x + qr] * jpAt<Real>(b, 6 * e.y + qs) +
                    Y[6 * e.x + 2 + qr] * jpAt<Real>(b, 6 * e.y + 2 + qs) +
                    Y[6 * e.x + 4 + qr] * jpAt<Real>(b, 6 * e.y + 4 + qs);
            } else if (diag) {
                const uint32_t row = m - 4;
                const uint32_t pt = obs_pt[e.x];
                v = Y[6 * e.x + row] * Bp[3 * pt] + Y[6 * e.x + 2 + row] * Bp[3 * pt + 1] +
                    Y[6 * e.x + 4 + row] * Bp[3 * pt + 2];
            } else {
                continue;
            }
            g_pair[kPrQ + 6 * bi + m] = v;
        }
        for (uint32_t i = gi; i < nb * 2 * dof_j; i += kPairWg) {
            const uint32_t bi = i / (2 * dof_j), m = i - bi * 2 * dof_j;
            g_pair[kPrJ + kZs * bi + m] = jcAt<Real>(b, jc_off[entries[off + t0 + bi].y] + m);
        }
        __syncthreads();
        for (uint32_t i = gi; i < nb * 2 * dof_i; i += kPairWg) {
            const uint32_t bi = i / (2 * dof_i), m = i - bi * 2 * dof_i;
            const uint32_t a = m >> 1, s = m & 1;
            const uint32_t jbi = jc_off[entries[off + t0 + bi].x];
            g_pair[kPrZ + kZs * bi + m] =
                jcAt<Real>(b, jbi + 2 * a) * g_pair[kPrQ + 6 * bi + s] +
                jcAt<Real>(b, jbi + 2 * a + 1) * g_pair[kPrQ + 6 * bi + 2 + s];
        }
        __syncthreads();
        for (uint32_t bi = 0; bi < nb; ++bi) {
            const uint32_t zb = kPrZ + kZs * bi, jb = kPrJ + kZs * bi;
            const uint32_t ox = entries[off + t0 + bi].x;
            const uint32_t jbi = jc_off[ox];
            #pragma unroll
            for (uint32_t k = 0; k < kEl; ++k) {
                const uint32_t el = gi + kPairWg * k;
                if (el >= nel) continue;
                const uint32_t r = elr[k], c = elc[k];
                if (diag && r < c) continue;
                acc[k] += g_pair[zb + 2 * r] * g_pair[jb + 2 * c] +
                          g_pair[zb + 2 * r + 1] * g_pair[jb + 2 * c + 1];
                if (diag) {
                    acc2[k] += jcAt<Real>(b, jbi + 2 * r) * jcAt<Real>(b, jbi + 2 * c) +
                               jcAt<Real>(b, jbi + 2 * r + 1) * jcAt<Real>(b, jbi + 2 * c + 1);
                }
            }
            if (diag && gi < dof_i) {
                gacc += jcAt<Real>(b, jbi + 2 * gi) * (g_pair[kPrQ + 6 * bi + 4] - resAt<Real>(b, 2 * ox)) +
                        jcAt<Real>(b, jbi + 2 * gi + 1) * (g_pair[kPrQ + 6 * bi + 5] - resAt<Real>(b, 2 * ox + 1));
            }
        }
    }

    #pragma unroll
    for (uint32_t k = 0; k < kEl; ++k) {
        const uint32_t el = gi + kPairWg * k;
        if (el >= nel) continue;
        const uint32_t r = elr[k], c = elc[k];
        if (diag && r < c) continue;
        Real v = -acc[k];
        if (diag) {
            Real jj = acc2[k];
            if (r == c) jj *= (Real(1.0) + Real(p.f0));
            v += jj;
        }
        if (!isFiniteR(v)) continue;
        const uint32_t R = cols_i[r], C = cols_j[c];
        const uint32_t idx = (R >= C) ? pidx(R, C) : pidx(C, R);
        if (useAtomic) atomicAccum(S, idx, v);
        else S[idx] += v;
    }
    if (diag && gi < dof_i && isFiniteR(gacc)) {
        const uint32_t col = cols_i[gi];
        if (useAtomic) atomicAccum(g, col, -gacc);
        else g[col] -= gacc;
    }
}

template <typename Real, int MD>
__global__ void ba_dp_accum_kernel(BindingTable b, Push p) {
    const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x + p.u4;
    if (o >= p.u0) return;
    uint32_t dof, base, cols[MD];
    obsCamCols<MD>(b, o, dof, base, cols);
    const uint32_t pt = B_U(b, 2)[o];
    const Real* g = B_R<Real>(b, 14);
    Real* Bp = B_RW<Real>(b, 18);
    Real d0 = 0, d1 = 0;
    for (uint32_t a = 0; a < dof; ++a) {
        const Real x = g[cols[a]];
        d0 += jcAt<Real>(b, base + 2 * a) * x;
        d1 += jcAt<Real>(b, base + 2 * a + 1) * x;
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const Real v = jpAt<Real>(b, 6 * o + 2 * j) * d0 + jpAt<Real>(b, 6 * o + 2 * j + 1) * d1;
        if (isFiniteR(v)) atomicAccum(Bp, 3 * pt + uint32_t(j), -v);
    }
}

template <typename Real, int MD>
__global__ void ba_grad_cam_kernel(BindingTable b, Push p) {
    const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x + p.u4;
    if (o >= p.u0) return;
    uint32_t dof, base, cols[MD];
    obsCamCols<MD>(b, o, dof, base, cols);
    Real* gcam = B_RW<Real>(b, 52);
    const Real r0 = resAt<Real>(b, 2 * o), r1 = resAt<Real>(b, 2 * o + 1);
    for (uint32_t a = 0; a < dof; ++a) {
        const Real v = jcAt<Real>(b, base + 2 * a) * r0 + jcAt<Real>(b, base + 2 * a + 1) * r1;
        if (isFiniteR(v)) atomicAccum(gcam, cols[a], v);
    }
}

template <typename Real>
__global__ void ba_grad_point_max_kernel(BindingTable b, Push p) {
    const uint32_t pt = blockIdx.x * blockDim.x + threadIdx.x;
    if (pt >= p.u0) return;
    const Real* Bp = B_R<Real>(b, 18);
    uint32_t* out = B_UW(b, 54);
    float m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const float a = fabsf(static_cast<float>(Bp[3 * pt + i]));
        m = fmaxf(m, isfinite(a) ? a : __uint_as_float(0x7f800000u));
    }
    atomicMax(&out[0], __float_as_uint(m));
}

template <typename Real>
__global__ void ba_point_update_kernel(BindingTable b, Push p) {
    const uint32_t pt = blockIdx.x * blockDim.x + threadIdx.x;
    if (pt >= p.u0) return;
    const Real* W = B_R<Real>(b, 24);
    const Real* Bp = B_R<Real>(b, 18);
    Real* pts = B_RW<Real>(b, 7);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const Real d = W[9 * pt + 3 * i] * Bp[3 * pt] +
                       W[9 * pt + 3 * i + 1] * Bp[3 * pt + 1] +
                       W[9 * pt + 3 * i + 2] * Bp[3 * pt + 2];
        if (isFiniteR(d)) pts[3 * pt + i] -= d;
    }
}

template <typename Real>
__global__ void ba_cam_update_kernel(BindingTable b, Push p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    const Real d = B_R<Real>(b, 14)[i];
    if (!isFiniteR(d)) return;
    B_RW<Real>(b, 5)[i] -= d;
}

template <typename Real>
__global__ void ba_ext_update_kernel(BindingTable b, Push p) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= p.u0) return;
    const uint4 mi = B_U4(b, 45)[m];
    if (mi.z == 0u) return;
    const Real* g = B_R<Real>(b, 14);
    Real* exts = B_RW<Real>(b, 46);
    uint32_t j = 0;
    for (uint32_t i = 0; i < 6; ++i) {
        if (((mi.w >> i) & 1u) == 0u) continue;
        const Real d = g[mi.y + j++];
        if (isFiniteR(d)) exts[mi.x + i] -= d;
    }
}

template <typename Real>
__global__ void ba_intr_update_kernel(BindingTable b, Push p) {
    const uint32_t gr = blockIdx.x * blockDim.x + threadIdx.x;
    if (gr >= p.u0) return;
    const uint4 gi = B_U4(b, 4)[gr];
    const Real* g = B_R<Real>(b, 14);
    Real* intr = B_RW<Real>(b, 6);
    for (uint32_t j = 0; j < gi.z; ++j) {
        const Real d = g[gi.y + j];
        if (isFiniteR(d)) intr[gi.x + j] -= d;
    }
}

// ---- blocked Cholesky + triangular solves (cholesky.slang) ----

template <typename Real>
__device__ __forceinline__ Real cholPivot(const BindingTable& b, const Push& p, Real x, uint32_t row) {
    if (p.u3 == 0u) return r_sqrt(x > Real(1e-30) ? x : Real(1e-30));
    const Real d = B_R<Real>(b, 26)[row];
    const Real floor_v = Real(p.f0) * d;
    return r_sqrt(x > floor_v ? x : (d > Real(1e-30) ? d : Real(1e-30)));
}

template <typename Real>
__global__ void ba_chol_diag_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t r = threadIdx.x;
    const uint32_t n = p.u0, base = p.u1 * kBs;
    const uint32_t m = min(kBs, n - base);
    Real* S = B_RW<Real>(b, 12);
    if (r < m) {
        for (uint32_t c = 0; c <= r; ++c) g_chol[r * kPitch + c] = S[pidx(base + r, base + c)];
    }
    for (uint32_t j = 0; j < m; ++j) {
        __syncthreads();
        if (r == j) g_chol[j * kPitch + j] = cholPivot<Real>(b, p, g_chol[j * kPitch + j], base + j);
        __syncthreads();
        if (r > j && r < m) g_chol[r * kPitch + j] /= g_chol[j * kPitch + j];
        __syncthreads();
        if (r > j && r < m) {
            for (uint32_t c = j + 1; c <= r; ++c)
                g_chol[r * kPitch + c] -= g_chol[r * kPitch + j] * g_chol[c * kPitch + j];
        }
    }
    __syncthreads();
    if (r < m) {
        for (uint32_t c = 0; c <= r; ++c) S[pidx(base + r, base + c)] = g_chol[r * kPitch + c];
    }
}

template <typename Real>
__global__ void ba_chol_panel_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t n = p.u0, k = p.u1, r = threadIdx.x;
    const uint32_t base = k * kBs;
    const uint32_t gr = (k + 1 + blockIdx.x + p.u4) * kBs + r;
    const bool valid = (gr < n);
    Real* S = B_RW<Real>(b, 12);

    for (uint32_t c = 0; c <= r; ++c) g_chol[r * kBs + c] = S[pidx(base + r, base + c)];
    for (uint32_t c = 0; c < kBs; ++c) g_chol[kSh2 + r * kPitch + c] = valid ? S[pidx(gr, base + c)] : Real(0);
    __syncthreads();

    for (uint32_t j = 0; j < kBs; ++j) {
        Real v = g_chol[kSh2 + r * kPitch + j];
        for (uint32_t mm = 0; mm < j; ++mm) v -= g_chol[kSh2 + r * kPitch + mm] * g_chol[j * kBs + mm];
        g_chol[kSh2 + r * kPitch + j] = v / g_chol[j * kBs + j];
    }
    if (valid) {
        for (uint32_t c = 0; c < kBs; ++c) S[pidx(gr, base + c)] = g_chol[kSh2 + r * kPitch + c];
    }
}

template <typename Real>
__global__ void ba_chol_update_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t tid = blockIdx.x + p.u4;
    if (tid >= p.u2) return;
    const uint32_t n = p.u0, k = p.u1;
    uint32_t ii = static_cast<uint32_t>((sqrtf(8.0f * float(tid) + 1.0f) - 1.0f) * 0.5f);
    while ((ii + 1) * (ii + 2) / 2 <= tid) ++ii;
    while (ii * (ii + 1) / 2 > tid) --ii;
    const uint32_t jj = tid - ii * (ii + 1) / 2;
    const uint32_t bi = (k + 1 + ii) * kBs, bj = (k + 1 + jj) * kBs, bk = k * kBs;
    const uint32_t r = threadIdx.y, c = threadIdx.x;
    Real* S = B_RW<Real>(b, 12);

    g_chol[r * kBs + c] = (bi + r < n) ? S[pidx(bi + r, bk + c)] : Real(0);
    g_chol[kSh2 + r * kPitch + c] = (bj + r < n) ? S[pidx(bj + r, bk + c)] : Real(0);
    __syncthreads();

    const uint32_t gr = bi + r, gc = bj + c;
    const bool live = (gr < n && gc <= gr);
    Real acc = Real(0);
    if (live) {
        for (uint32_t m = 0; m < kBs; ++m)
            acc += g_chol[r * kBs + m] * g_chol[kSh2 + c * kPitch + m];
    }
    if (tid != 0u) {
        if (live) S[pidx(gr, gc)] -= acc;
        return;
    }

    const uint32_t m2 = min(kBs, n - bi);
    __syncthreads();
    if (live) g_chol[r * kPitch + c] = S[pidx(gr, gc)] - acc;
    for (uint32_t j = 0; j < m2; ++j) {
        __syncthreads();
        if (r == j && c == j) g_chol[j * kPitch + j] = cholPivot<Real>(b, p, g_chol[j * kPitch + j], bi + j);
        __syncthreads();
        if (c == j && r > j && r < m2) g_chol[r * kPitch + j] /= g_chol[j * kPitch + j];
        __syncthreads();
        if (c > j && c <= r && r < m2)
            g_chol[r * kPitch + c] -= g_chol[r * kPitch + j] * g_chol[c * kPitch + j];
    }
    __syncthreads();
    if (live) S[pidx(gr, gc)] = g_chol[r * kPitch + c];
}

template <typename Real>
__global__ void ba_tri_fwd_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t n = p.u0, base = p.u1 * kBs;
    const uint32_t m = min(kBs, n - base), r = threadIdx.x;
    const Real* S = B_R<Real>(b, 12);
    Real* g = B_RW<Real>(b, 14);
    Real* y = B_RW<Real>(b, 26);
    if (r < m) {
        for (uint32_t c = 0; c <= r; ++c) g_chol[r * kPitch + c] = S[pidx(base + r, base + c)];
        g_chol[kShV + r] = g[base + r];
    }
    for (uint32_t j = 0; j < m; ++j) {
        __syncthreads();
        if (r == j) g_chol[kShV + j] /= g_chol[j * kPitch + j];
        __syncthreads();
        if (r > j && r < m) g_chol[kShV + r] -= g_chol[r * kPitch + j] * g_chol[kShV + j];
    }
    __syncthreads();
    if (blockIdx.x == 0u && r < m) y[base + r] = g_chol[kShV + r];
    const uint32_t row = blockIdx.x * kTriWg + r;
    if (row < p.u2) {
        const uint32_t gr = base + kBs + row;
        Real acc = Real(0);
        for (uint32_t j = 0; j < kBs; ++j) acc += S[pidx(gr, base + j)] * g_chol[kShV + j];
        g[gr] -= acc;
    }
}

template <typename Real>
__global__ void ba_tri_bwd_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t n = p.u0, base = p.u1 * kBs;
    const uint32_t m = min(kBs, n - base), r = threadIdx.x;
    const Real* S = B_R<Real>(b, 12);
    Real* g = B_RW<Real>(b, 14);
    Real* y = B_RW<Real>(b, 26);
    if (r < m) {
        for (uint32_t c = 0; c <= r; ++c) g_chol[r * kPitch + c] = S[pidx(base + r, base + c)];
        g_chol[kShV + r] = y[base + r];
    }
    for (int j = static_cast<int>(m) - 1; j >= 0; --j) {
        __syncthreads();
        if (static_cast<int>(r) == j) g_chol[kShV + j] /= g_chol[j * kPitch + j];
        __syncthreads();
        if (static_cast<int>(r) < j && r < m)
            g_chol[kShV + r] -= g_chol[uint32_t(j) * kPitch + r] * g_chol[kShV + j];
    }
    __syncthreads();
    if (blockIdx.x == 0u && r < m) g[base + r] = g_chol[kShV + r];
    const uint32_t gr = blockIdx.x * kTriWg + r;
    if (gr < p.u2) {
        Real acc = Real(0);
        for (uint32_t j = 0; j < m; ++j) acc += S[pidx(base + j, gr)] * g_chol[kShV + j];
        y[gr] -= acc;
    }
}

// ---- implicit-Schur PCG (cg.slang) ----

__device__ __forceinline__ void precCols(const BindingTable& b, uint32_t blk_i,
                                         uint32_t& dof, uint32_t cols[kPrecDof]) {
    const uint4 blk = B_U4(b, 44)[blk_i];
    dof = blk.y + blk.w;
    for (uint32_t i = 0; i < blk.y; ++i) cols[i] = blk.x + i;
    for (uint32_t i = 0; i < blk.w; ++i) cols[blk.y + i] = blk.z + i;
}

template <typename Real, int MD>
__global__ void ba_cg_cam_diag_kernel(BindingTable b, Push p) {
    __shared__ Real g_sh[512];
    constexpr uint32_t kEl = (MD * MD + kPairWg - 1) / kPairWg;
    const uint32_t wgx = blockIdx.x + p.u4, gi = threadIdx.x;
    if (wgx >= p.u0) return;

    const uint32_t* chunks = B_U(b, 43);
    const uint32_t img = chunks[3 * wgx];
    const uint32_t t0 = chunks[3 * wgx + 1];
    const uint32_t t1 = t0 + chunks[3 * wgx + 2];
    uint32_t dof, cols[MD];
    camCols<MD>(b, img, dof, cols);
    const uint32_t nel = dof * dof;
    const uint4 ii = B_U4(b, 3)[img];
    const uint32_t mfree = (ii.y != kNoMember) ? B_U4(b, 45)[ii.y].z : 0u;

    Real accB[kEl], accM[kEl];
    uint32_t elr[kEl], elc[kEl];
    #pragma unroll
    for (uint32_t k = 0; k < kEl; ++k) {
        accB[k] = Real(0);
        accM[k] = Real(0);
        const uint32_t el = gi + kPairWg * k;
        elr[k] = el / dof;
        elc[k] = el - elr[k] * dof;
    }
    Real gacc = Real(0);
    const uint32_t* cam_obs = B_U(b, 30);
    const uint32_t* obs_pt = B_U(b, 2);
    const uint32_t* jc_off = B_U(b, 10);
    const Real* Bp = B_R<Real>(b, 18);
    const Real* W = B_R<Real>(b, 24);

    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t o = cam_obs[t];
        const uint32_t pt = obs_pt[o];
        const uint32_t jb = jc_off[o];
        __syncthreads();
        for (uint32_t i = gi; i < 2 * dof; i += kPairWg) g_sh[kShcJ + i] = jcAt<Real>(b, jb + i);
        if (gi < 6) g_sh[kShcP + gi] = jpAt<Real>(b, 6 * o + gi);
        if (gi < 2) g_sh[kShcR + gi] = resAt<Real>(b, 2 * o + gi);
        if (gi < 3) g_sh[kShcB + gi] = Bp[3 * pt + gi];
        if (gi < 6) {
            const uint32_t j = gi >> 1, row = gi & 1;
            g_sh[kShcY + gi] = jpAt<Real>(b, 6 * o + row) * W[9 * pt + j] +
                               jpAt<Real>(b, 6 * o + 2 + row) * W[9 * pt + 3 + j] +
                               jpAt<Real>(b, 6 * o + 4 + row) * W[9 * pt + 6 + j];
        }
        __syncthreads();
        if (gi < 4) {
            const uint32_t qr = gi >> 1, qs = gi & 1;
            g_sh[kShcQ + gi] = g_sh[kShcY + qr] * g_sh[kShcP + qs] +
                               g_sh[kShcY + 2 + qr] * g_sh[kShcP + 2 + qs] +
                               g_sh[kShcY + 4 + qr] * g_sh[kShcP + 4 + qs];
        }
        __syncthreads();
        for (uint32_t i = gi; i < 2 * dof; i += kPairWg) {
            const uint32_t a = i >> 1, s = i & 1;
            g_sh[kShcZ + i] = g_sh[kShcJ + 2 * a] * g_sh[kShcQ + s] +
                              g_sh[kShcJ + 2 * a + 1] * g_sh[kShcQ + 2 + s];
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < kEl; ++k) {
            const uint32_t el = gi + kPairWg * k;
            if (el >= nel) continue;
            const uint32_t r = elr[k], c = elc[k];
            if (r < c) continue;
            accM[k] += g_sh[kShcZ + 2 * r] * g_sh[kShcJ + 2 * c] +
                       g_sh[kShcZ + 2 * r + 1] * g_sh[kShcJ + 2 * c + 1];
            accB[k] += g_sh[kShcJ + 2 * r] * g_sh[kShcJ + 2 * c] +
                       g_sh[kShcJ + 2 * r + 1] * g_sh[kShcJ + 2 * c + 1];
        }
        if (gi < dof) {
            const Real yb0 = g_sh[kShcY] * g_sh[kShcB] + g_sh[kShcY + 2] * g_sh[kShcB + 1] +
                             g_sh[kShcY + 4] * g_sh[kShcB + 2];
            const Real yb1 = g_sh[kShcY + 1] * g_sh[kShcB] + g_sh[kShcY + 3] * g_sh[kShcB + 1] +
                             g_sh[kShcY + 5] * g_sh[kShcB + 2];
            gacc += g_sh[kShcJ + 2 * gi] * (yb0 - g_sh[kShcR]) +
                    g_sh[kShcJ + 2 * gi + 1] * (yb1 - g_sh[kShcR + 1]);
        }
    }

    Real* B = B_RW<Real>(b, 36);
    Real* M = B_RW<Real>(b, 37);
    Real* g = B_RW<Real>(b, 14);
    const uint32_t bb = bblk<MD>() * img;
    const uint32_t fb = kCamBlk * ii.x;
    const uint32_t mb = kCamBlk * (p.u2 + ii.y);
    const uint32_t gb = kCamBlk * (p.u3 + ii.z);
    #pragma unroll
    for (uint32_t k = 0; k < kEl; ++k) {
        const uint32_t el = gi + kPairWg * k;
        if (el >= nel) continue;
        const uint32_t r = elr[k], c = elc[k];
        if (r < c) continue;
        Real jj = accB[k];
        if (r == c) jj *= (Real(1.0) + Real(p.f0));
        const Real m = jj - accM[k];
        if (isFiniteR(jj)) atomicAccum(B, bb + pidx(r, c), jj);
        if (!isFiniteR(m)) continue;
        if (p.u1 != 0u) atomicAccum(M, kCamBlk * img + pidx(r, c), m);
        else if (r < 6) atomicAccum(M, fb + pidx(r, c), m);
        else if (r < 6 + mfree) {
            if (c >= 6) atomicAccum(M, mb + pidx(r - 6, c - 6), m);
        } else if (c >= 6 + mfree) {
            atomicAccum(M, gb + pidx(r - 6 - mfree, c - 6 - mfree), m);
        }
    }
    if (gi < dof && isFiniteR(gacc)) atomicAccum(g, cols[gi], -gacc);
}

template <typename Real>
__global__ void ba_cg_prec_fact_kernel(BindingTable b, Push p) {
    const uint32_t bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= p.u0) return;
    const uint4 blk = B_U4(b, 44)[bi];
    const uint32_t dof = blk.y + blk.w;
    if (dof == 0u) return;
    Real* M = B_RW<Real>(b, 37);
    const uint32_t cb = kCamBlk * bi;
    Real L[kCamBlk];
    for (uint32_t i = 0; i < dof * (dof + 1) / 2; ++i) L[i] = M[cb + i];
    Real f = Real(1e-30);
    for (uint32_t j = 0; j < dof; ++j) if (L[pidx(j, j)] > f) f = L[pidx(j, j)];
    f = (Real(1e-10) * f > Real(1e-30)) ? (Real(1e-10) * f) : Real(1e-30);
    for (uint32_t j = 0; j < dof; ++j) {
        const bool ok = (L[pidx(j, j)] > f);
        const Real d = r_sqrt(ok ? L[pidx(j, j)] : f);
        L[pidx(j, j)] = d;
        for (uint32_t i = j + 1; i < dof; ++i) L[pidx(i, j)] = ok ? (L[pidx(i, j)] / d) : Real(0);
        for (uint32_t c = j + 1; c < dof; ++c)
            for (uint32_t i = c; i < dof; ++i)
                L[pidx(i, c)] -= L[pidx(i, j)] * L[pidx(c, j)];
    }
    for (uint32_t i = 0; i < dof * (dof + 1) / 2; ++i) M[cb + i] = L[i];
}

template <typename Real>
__global__ void ba_cg_prec_apply_kernel(BindingTable b, Push p) {
    if (p.u1 != 0u && cgDone<Real>(b)) return;
    const uint32_t bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= p.u0) return;
    uint32_t dof, cols[kPrecDof];
    precCols(b, bi, dof, cols);
    if (dof == 0u) return;
    const Real* M = B_R<Real>(b, 37);
    const Real* r = B_R<Real>(b, 31);
    Real* z = B_RW<Real>(b, 32);
    const uint32_t cb = kCamBlk * bi;
    Real y[kPrecDof];
    #pragma unroll
    for (uint32_t i = 0; i < kPrecDof; ++i) y[i] = Real(0);
    for (uint32_t i = 0; i < dof; ++i) {
        Real v = r[cols[i]];
        for (uint32_t j = 0; j < i; ++j) v -= M[cb + pidx(i, j)] * y[j];
        y[i] = v / M[cb + pidx(i, i)];
    }
    for (int i = static_cast<int>(dof) - 1; i >= 0; --i) {
        const uint32_t ui = uint32_t(i);
        Real v = y[ui];
        for (uint32_t j = ui + 1; j < dof; ++j) v -= M[cb + pidx(j, ui)] * y[j];
        y[ui] = v / M[cb + pidx(ui, ui)];
    }
    for (uint32_t i = 0; i < dof; ++i) z[cols[i]] = y[i];
}

template <typename Real>
__global__ void ba_cg_init_kernel(BindingTable b, Push p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 8u) B_RW<Real>(b, 38)[i] = Real(0);
    if (i >= p.u0) return;
    B_RW<Real>(b, 31)[i] = B_R<Real>(b, 14)[i];
    B_RW<Real>(b, 14)[i] = Real(0);
}

template <typename Real>
__global__ void ba_cg_copy_kernel(BindingTable b, Push p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    B_RW<Real>(b, 33)[i] = B_R<Real>(b, 32)[i];
}

template <typename Real, int MD>
__global__ void ba_cg_gather_kernel(BindingTable b, Push p) {
    if (cgDone<Real>(b)) return;
    const uint32_t pt = blockIdx.x * blockDim.x + threadIdx.x + p.u4;
    if (pt >= p.u0) return;
    Real u0v = 0, u1v = 0, u2v = 0;
    const uint32_t t0 = B_U(b, 8)[pt], t1 = B_U(b, 8)[pt + 1];
    const Real* cp = B_R<Real>(b, 33);
    const Real* W = B_R<Real>(b, 24);
    for (uint32_t oi = t0; oi < t1; ++oi) {
        uint32_t dof, base, cols[MD];
        obsCamCols<MD>(b, oi, dof, base, cols);
        Real d0 = 0, d1 = 0;
        for (uint32_t a = 0; a < dof; ++a) {
            const Real xa = cp[cols[a]];
            d0 += jcAt<Real>(b, base + 2 * a) * xa;
            d1 += jcAt<Real>(b, base + 2 * a + 1) * xa;
        }
        u0v += jpAt<Real>(b, 6 * oi) * d0 + jpAt<Real>(b, 6 * oi + 1) * d1;
        u1v += jpAt<Real>(b, 6 * oi + 2) * d0 + jpAt<Real>(b, 6 * oi + 3) * d1;
        u2v += jpAt<Real>(b, 6 * oi + 4) * d0 + jpAt<Real>(b, 6 * oi + 5) * d1;
    }
    Real* v = B_RW<Real>(b, 35);
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        v[3 * pt + i] = W[9 * pt + 3 * i] * u0v + W[9 * pt + 3 * i + 1] * u1v +
                        W[9 * pt + 3 * i + 2] * u2v;
}

template <typename Real, int MD>
__global__ void ba_cg_bmul_kernel(BindingTable b, Push p) {
    if (cgDone<Real>(b)) return;
    const uint32_t img = blockIdx.x, gi = threadIdx.x;
    if (img >= p.u0) return;
    uint32_t dof, cols[MD];
    camCols<MD>(b, img, dof, cols);
    if (gi >= dof) return;
    const Real* B = B_R<Real>(b, 36);
    const Real* cp = B_R<Real>(b, 33);
    Real* sp = B_RW<Real>(b, 34);
    const uint32_t cb = bblk<MD>() * img;
    Real acc = Real(0);
    for (uint32_t j = 0; j < dof; ++j) {
        const uint32_t idx = (gi >= j) ? pidx(gi, j) : pidx(j, gi);
        acc += B[cb + idx] * cp[cols[j]];
    }
    const bool own = (p.u1 != 0u) || (gi < 6 && (B_U4(b, 3)[img].w & 1u) == 0u);
    if (own) sp[cols[gi]] = acc;
    else if (isFiniteR(acc)) atomicAccum(sp, cols[gi], acc);
}

template <typename Real, int MD>
__global__ void ba_cg_scatter_kernel(BindingTable b, Push p) {
    __shared__ Real g_sh[64];
    if (cgDone<Real>(b)) return;
    const uint32_t wgx = blockIdx.x + p.u4, gi = threadIdx.x;
    if (wgx >= p.u0) return;
    const uint32_t* chunks = B_U(b, 43);
    const uint32_t img = chunks[3 * wgx];
    const uint32_t t0 = chunks[3 * wgx + 1], t1 = t0 + chunks[3 * wgx + 2];
    uint32_t dof, cols[MD];
    camCols<MD>(b, img, dof, cols);
    const uint32_t gi2 = gi + kPairWg;
    const uint32_t row = gi & 1, row2 = gi2 & 1;
    Real pacc = 0, pacc2 = 0;
    const bool live = (gi < 2 * dof), live2 = (gi2 < 2 * dof);
    const uint32_t* cam_obs = B_U(b, 30);
    const uint32_t* obs_pt = B_U(b, 2);
    const uint32_t* jc_off = B_U(b, 10);
    const Real* cv = B_R<Real>(b, 35);
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t o = cam_obs[t], pt = obs_pt[o], base = jc_off[o];
        const Real d0 = jpAt<Real>(b, 6 * o) * cv[3 * pt] +
                        jpAt<Real>(b, 6 * o + 2) * cv[3 * pt + 1] +
                        jpAt<Real>(b, 6 * o + 4) * cv[3 * pt + 2];
        const Real d1 = jpAt<Real>(b, 6 * o + 1) * cv[3 * pt] +
                        jpAt<Real>(b, 6 * o + 3) * cv[3 * pt + 1] +
                        jpAt<Real>(b, 6 * o + 5) * cv[3 * pt + 2];
        if (live) pacc += jcAt<Real>(b, base + gi) * (row == 0 ? d0 : d1);
        if (live2) pacc2 += jcAt<Real>(b, base + gi2) * (row2 == 0 ? d0 : d1);
    }
    g_sh[gi] = pacc;
    g_sh[gi2] = pacc2;
    __syncthreads();
    if (gi < dof) {
        const Real v = g_sh[2 * gi] + g_sh[2 * gi + 1];
        if (isFiniteR(v)) atomicAccum(B_RW<Real>(b, 34), cols[gi], -v);
    }
}

template <typename Real>
__global__ void ba_cg_red2_kernel(BindingTable b, Push p) {
    __shared__ Real g_sh[512];
    if (p.u3 != 0u && cgDone<Real>(b)) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, gi = threadIdx.x;
    Real a = 0, bv = 0;
    if (i < p.u0) {
        if (p.u1 == 0u) a = B_R<Real>(b, 33)[i] * B_R<Real>(b, 34)[i];
        else {
            const Real r = B_R<Real>(b, 31)[i];
            a = r * B_R<Real>(b, 32)[i];
            bv = r * r;
        }
    }
    g_sh[gi] = a;
    g_sh[256 + gi] = bv;
    __syncthreads();
    #pragma unroll
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (gi < s) {
            g_sh[gi] += g_sh[gi + s];
            g_sh[256 + gi] += g_sh[256 + gi + s];
        }
        __syncthreads();
    }
    if (gi == 0u) {
        Real* part = B_RW<Real>(b, 39);
        part[blockIdx.x] = g_sh[0];
        if (p.u1 != 0u) part[p.u2 + blockIdx.x] = g_sh[256];
    }
}

template <typename Real>
__global__ void ba_cg_fin_kernel(BindingTable b, Push p) {
    __shared__ Real g_sh[512];
    if (p.u1 != 0u && cgDone<Real>(b)) return;
    const uint32_t gi = threadIdx.x;
    const Real* part = B_R<Real>(b, 39);
    Real a = 0, bv = 0;
    for (uint32_t i = gi; i < p.u0; i += 256) {
        a += part[i];
        if (p.u1 != 1u) bv += part[p.u2 + i];
    }
    g_sh[gi] = a;
    g_sh[256 + gi] = bv;
    __syncthreads();
    #pragma unroll
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (gi < s) {
            g_sh[gi] += g_sh[gi + s];
            g_sh[256 + gi] += g_sh[256 + gi + s];
        }
        __syncthreads();
    }
    if (gi != 0u) return;
    Real* scal = B_RW<Real>(b, 38);
    const Real A = g_sh[0], B = g_sh[256];
    if (p.u1 == 0u) {
        scal[kCgRho] = A;
        scal[kCgRR] = B;
        scal[kCgTol2] = Real(p.f0) * Real(p.f0) * B;
        scal[kCgIters] = Real(0);
        scal[kCgQ] = Real(0);
        scal[kCgConv] = (isFiniteR(A) && A > Real(0)) ? Real(0) : Real(1);
    } else if (p.u1 == 1u) {
        const Real rho = scal[kCgRho];
        const bool ok = isFiniteR(A) && A > Real(0);
        scal[kCgPAp] = A;
        scal[kCgAlpha] = ok ? (rho / A) : Real(0);
        const Real dq = ok ? (Real(-0.5) * rho * rho / A) : Real(0);
        scal[kCgDQ] = dq;
        scal[kCgQ] += dq;
        if (!ok) scal[kCgConv] = Real(1);
    } else {
        const Real rho = scal[kCgRho];
        scal[kCgBeta] = A / rho;
        scal[kCgRho] = A;
        scal[kCgRR] = B;
        scal[kCgIters] += Real(1);
        if (!(B > scal[kCgTol2]) || !isFiniteR(A) || !(A > Real(0))) scal[kCgConv] = Real(1);
        const Real q = scal[kCgQ];
        if (p.f1 > 0.0f && q < Real(0) && scal[kCgIters] * scal[kCgDQ] / q < Real(p.f1)) {
            scal[kCgConv] = Real(1);
            scal[kCgTol2] = B;
        }
    }
}

template <typename Real>
__global__ void ba_cg_axpy_kernel(BindingTable b, Push p) {
    if (cgDone<Real>(b)) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    const Real alpha = B_R<Real>(b, 38)[kCgAlpha];
    B_RW<Real>(b, 14)[i] += alpha * B_R<Real>(b, 33)[i];
    B_RW<Real>(b, 31)[i] -= alpha * B_R<Real>(b, 34)[i];
}

template <typename Real>
__global__ void ba_cg_updp_kernel(BindingTable b, Push p) {
    if (cgDone<Real>(b)) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    B_RW<Real>(b, 33)[i] = B_R<Real>(b, 32)[i] + B_R<Real>(b, 38)[kCgBeta] * B_R<Real>(b, 33)[i];
}

// ---- two-level coarse preconditioner (cg.slang) ----

__device__ __forceinline__ uint32_t tcCluster(const BindingTable& b, const Push& p, uint32_t o) {
    return B_U4(b, 3)[B_U(b, 1)[o]].x / p.u2;
}

template <typename Real>
__global__ void ba_tc_basis_kernel(BindingTable b, Push p) {
    const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= p.u0) return;
    const Real* poses = B_R<Real>(b, 5);
    float a[3], tr[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        a[i] = static_cast<float>(poses[6 * f + i]);
        tr[i] = static_cast<float>(poses[6 * f + 3 + i]);
    }
    const float th2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2], th = sqrtf(th2);
    const float K[9] = {0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0};
    float K2[9];
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            K2[3 * i + j] = K[3 * i] * K[j] + K[3 * i + 1] * K[3 + j] + K[3 * i + 2] * K[6 + j];
    const bool nearZero = (th < 1e-3f);
    const float s1 = nearZero ? 1.0f : sinf(th) / th;
    const float c1 = nearZero ? 0.5f : (1.0f - cosf(th)) / th2;
    const float c2 = nearZero ? (1.0f / 12.0f) : (1.0f / th2 - (1.0f + cosf(th)) / (2.0f * th * sinf(th)));
    Real* S = B_RW<Real>(b, 12);
    const uint32_t base = p.u3 + 42 * f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 7; ++j) {
            const float rot = (j < 3) ? -(float(i == j) + 0.5f * K[3 * i + j] + c2 * K2[3 * i + j]) : 0.0f;
            const float R = (j >= 3 && j < 6) ? (float(i == j - 3) + s1 * K[3 * i + j - 3] + c1 * K2[3 * i + j - 3]) : 0.0f;
            S[base + 7 * i + j] = Real(rot);
            S[base + 7 * (3 + i) + j] = Real(j == 6 ? tr[i] : -R);
        }
    }
}

template <typename Real, int MD>
__global__ void ba_tc_bpart_kernel(BindingTable b, Push p) {
    const uint32_t img = blockIdx.x * blockDim.x + threadIdx.x;
    if (img >= p.u0) return;
    const uint32_t f = B_U4(b, 3)[img].x, c = f / p.u2;
    const uint32_t cb = bblk<MD>() * img, pb = p.u3 + 42 * f;
    const Real* B = B_R<Real>(b, 36);
    Real* S = B_RW<Real>(b, 12);
    Real BP[42];
    for (uint32_t r = 0; r < 6; ++r)
        for (uint32_t j = 0; j < 7; ++j) {
            Real s = 0;
            for (uint32_t l = 0; l < 6; ++l)
                s += B[cb + (r >= l ? pidx(r, l) : pidx(l, r))] * S[pb + 7 * l + j];
            BP[7 * r + j] = s;
        }
    for (uint32_t i = 0; i < 7; ++i)
        for (uint32_t j = 0; j <= i; ++j) {
            Real s = 0;
            for (uint32_t l = 0; l < 6; ++l) s += S[pb + 7 * l + i] * BP[7 * l + j];
            if (isFiniteR(s)) atomicAccum(S, pidx(kTcDof * c + i, kTcDof * c + j), s);
        }
}

template <typename Real>
__device__ __forceinline__ void tcRunG(const BindingTable& b, const Push& p,
                                       uint32_t o, uint32_t t1, Real G[21]) {
    for (int i = 0; i < 21; ++i) G[i] = Real(0);
    const uint32_t c = tcCluster(b, p, o);
    const Real* S = B_R<Real>(b, 12);
    for (; o < t1 && tcCluster(b, p, o) == c; ++o) {
        const uint32_t pb = p.u3 + 42 * B_U4(b, 3)[B_U(b, 1)[o]].x;
        const uint32_t jb = B_U(b, 10)[o];
        for (uint32_t i = 0; i < 7; ++i) {
            Real q0 = 0, q1 = 0;
            for (uint32_t a = 0; a < 6; ++a) {
                q0 += S[pb + 7 * a + i] * jcAt<Real>(b, jb + 2 * a);
                q1 += S[pb + 7 * a + i] * jcAt<Real>(b, jb + 2 * a + 1);
            }
            for (uint32_t j = 0; j < 3; ++j)
                G[3 * i + j] += q0 * jpAt<Real>(b, 6 * o + 2 * j) +
                                q1 * jpAt<Real>(b, 6 * o + 2 * j + 1);
        }
    }
}

template <typename Real>
__global__ void ba_tc_schur_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t wgx = blockIdx.x + p.u4, gi = threadIdx.x;
    if (wgx >= p.u0) return;
    const uint2 ck = B_U2(b, 23)[p.u1 + wgx];
    const uint2* entries = B_U2(b, 22);
    const uint2 e0 = entries[ck.x];
    const uint32_t cu = tcCluster(b, p, e0.x), cv = tcCluster(b, p, e0.y);
    Real acc0 = 0, acc1 = 0;
    const Real* W = B_R<Real>(b, 24);
    Real* S = B_RW<Real>(b, 12);
    for (uint32_t b0 = 0; b0 < ck.y; b0 += kPairWg) {
        __syncthreads();
        if (b0 + gi < ck.y) {
            const uint2 e = entries[ck.x + b0 + gi];
            const uint32_t pt = B_U(b, 2)[e.x], t1 = B_U(b, 8)[pt + 1];
            Real G[21], GW[21];
            tcRunG<Real>(b, p, e.x, t1, G);
            for (uint32_t j = 0; j < 3; ++j) {
                const Real w0 = W[9 * pt + j], w1 = W[9 * pt + 3 + j], w2 = W[9 * pt + 6 + j];
                for (uint32_t i = 0; i < 7; ++i)
                    GW[3 * i + j] = G[3 * i] * w0 + G[3 * i + 1] * w1 + G[3 * i + 2] * w2;
            }
            if (e.y != e.x) tcRunG<Real>(b, p, e.y, t1, G);
            for (uint32_t i = 0; i < 7; ++i)
                for (uint32_t j = 0; j < 7; ++j) {
                    const Real v = GW[3 * i] * G[3 * j] + GW[3 * i + 1] * G[3 * j + 1] +
                                   GW[3 * i + 2] * G[3 * j + 2];
                    g_chol[49 * gi + 7 * i + j] = isFiniteR(v) ? v : Real(0);
                }
        } else {
            for (uint32_t i = 0; i < 49; ++i) g_chol[49 * gi + i] = Real(0);
        }
        __syncthreads();
        const uint32_t nl = min(kPairWg, ck.y - b0);
        for (uint32_t l = 0; l < nl; ++l) {
            acc0 += g_chol[49 * l + gi];
            if (gi + kPairWg < 49) acc1 += g_chol[49 * l + gi + kPairWg];
        }
    }
    for (uint32_t k = 0; k < 2; ++k) {
        const uint32_t el = gi + kPairWg * k;
        if (el >= 49) continue;
        const uint32_t R = kTcDof * cu + el / 7, C = kTcDof * cv + el % 7;
        if (R >= C) atomicAccum(S, pidx(R, C), -(k == 0 ? acc0 : acc1));
    }
}

template <typename Real>
__global__ void ba_tc_reg_kernel(BindingTable b, Push p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    Real* S = B_RW<Real>(b, 12);
    const Real d = S[pidx(i, i)];
    B_RW<Real>(b, 26)[i] = d;
    S[pidx(i, i)] = d * (Real(1.0) + Real(p.f0));
}

template <typename Real>
__global__ void ba_tc_dinv_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t base = blockIdx.x * kBs, m = min(kBs, p.u0 - base), c = threadIdx.x;
    Real* S = B_RW<Real>(b, 12);
    for (uint32_t r = c; r < m; r++) g_chol[r * kBs + c] = S[pidx(base + r, base + c)];
    __syncthreads();
    if (c < m) {
        g_chol[kSh2 + c * kPitch + c] = Real(1.0) / g_chol[c * kBs + c];
        for (uint32_t r = c + 1; r < m; ++r) {
            Real s = 0;
            for (uint32_t k = c; k < r; ++k) s += g_chol[r * kBs + k] * g_chol[kSh2 + k * kPitch + c];
            g_chol[kSh2 + r * kPitch + c] = -s / g_chol[r * kBs + r];
        }
    }
    __syncthreads();
    for (uint32_t r = c; r < m; ++r) S[pidx(base + r, base + c)] = g_chol[kSh2 + r * kPitch + c];
}

template <typename Real>
__global__ void ba_tc_inv_row_kernel(BindingTable b, Push p) {
    __shared__ Real g_chol[kShPool];
    const uint32_t n = p.u0, i = p.u1, j = blockIdx.x;
    const uint32_t r = threadIdx.y, c = threadIdx.x;
    const uint32_t bi = i * kBs, bj = j * kBs;
    const Real* S = B_R<Real>(b, 12);
    Real* y = B_RW<Real>(b, 26);
    Real acc = 0;
    for (uint32_t k = j; k < i; ++k) {
        const uint32_t bk = k * kBs;
        __syncthreads();
        g_chol[r * kBs + c] = (bi + r < n) ? S[pidx(bi + r, bk + c)] : Real(0);
        g_chol[kSh2 + r * kPitch + c] = (bk + r >= bj + c) ? S[pidx(bk + r, bj + c)] : Real(0);
        __syncthreads();
        for (uint32_t m = 0; m < kBs; ++m) acc += g_chol[r * kBs + m] * g_chol[kSh2 + m * kPitch + c];
    }
    __syncthreads();
    g_chol[kSh2 + r * kPitch + c] = acc;
    g_chol[r * kBs + c] = (bi + r < n && c <= r) ? S[pidx(bi + r, bi + c)] : Real(0);
    __syncthreads();
    Real x = 0;
    for (uint32_t m = 0; m <= r; ++m) x += g_chol[r * kBs + m] * g_chol[kSh2 + m * kPitch + c];
    if (bi + r < n) y[p.u2 + r * n + bj + c] = -x;
}

template <typename Real>
__global__ void ba_tc_inv_copy_kernel(BindingTable b, Push p) {
    const uint32_t n = p.u0, bi = p.u1 * kBs;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = idx / bi, col = idx - r * bi;
    if (r >= kBs || bi + r >= n) return;
    B_RW<Real>(b, 12)[pidx(bi + r, col)] = B_R<Real>(b, 26)[p.u2 + r * n + col];
}

template <typename Real>
__global__ void ba_tc_restrict_kernel(BindingTable b, Push p) {
    if (cgDone<Real>(b)) return;
    const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= p.u0) return;
    const uint32_t c = q / kTcDof, j = q - kTcDof * c;
    const uint32_t fend = min(p.u1, (c + 1) * p.u2);
    const Real* S = B_R<Real>(b, 12);
    const Real* r = B_R<Real>(b, 31);
    Real s = 0;
    for (uint32_t f = c * p.u2; f < fend; ++f)
        for (uint32_t a = 0; a < 6; ++a) s += S[p.u3 + 42 * f + 7 * a + j] * r[6 * f + a];
    B_RW<Real>(b, 26)[q] = s;
}

template <typename Real>
__global__ void ba_tc_lmul_kernel(BindingTable b, Push p) {
    __shared__ Real g_sh[256];
    if (cgDone<Real>(b)) return;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, gi = threadIdx.x;
    const uint32_t row = tid / 32, lane = gi % 32, w = gi / 32;
    const Real* S = B_R<Real>(b, 12);
    Real* y = B_RW<Real>(b, 26);
    Real s = 0;
    if (row < p.u0)
        for (uint32_t j = lane; j <= row; j += 32) s += S[pidx(row, j)] * y[j];
    g_sh[gi] = s;
    __syncthreads();
    for (uint32_t h = 16; h > 0; h >>= 1) {
        if (lane < h) g_sh[gi] += g_sh[gi + h];
        __syncthreads();
    }
    if (lane == 0u && row < p.u0) y[p.u0 + row] = g_sh[32 * w];
}

template <typename Real>
__global__ void ba_tc_ltmul_kernel(BindingTable b, Push p) {
    __shared__ Real g_sh[256];
    if (cgDone<Real>(b)) return;
    const uint32_t gi = threadIdx.x;
    const uint32_t cc = gi % 32, rl = gi / 32;
    const uint32_t col = blockIdx.x * 32 + cc;
    const Real* S = B_R<Real>(b, 12);
    Real* y = B_RW<Real>(b, 26);
    Real s = 0;
    if (col < p.u0)
        for (uint32_t r = blockIdx.x * 32 + rl; r < p.u0; r += 8)
            if (r >= col) s += S[pidx(r, col)] * y[p.u0 + r];
    g_sh[gi] = s;
    __syncthreads();
    if (rl == 0u && col < p.u0) {
        Real z = 0;
        for (uint32_t k = 0; k < 8; ++k) z += g_sh[32 * k + cc];
        y[col] = z;
    }
}

template <typename Real>
__global__ void ba_tc_prolong_kernel(BindingTable b, Push p) {
    if (cgDone<Real>(b)) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    const uint32_t f = i / 6, a = i - 6 * f, c = f / p.u2;
    const Real* S = B_R<Real>(b, 12);
    const Real* y = B_R<Real>(b, 26);
    Real s = 0;
    for (uint32_t j = 0; j < 7; ++j) s += S[p.u3 + 42 * f + 7 * a + j] * y[kTcDof * c + j];
    B_RW<Real>(b, 32)[i] += s;
}

// ---- camera-side priors (prior.slang) ----

template <typename Real>
__global__ void ba_prior_add_s_kernel(BindingTable b, Push p) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= p.u0) return;
    const uint32_t r = B_U(b, 49)[e], c = B_U(b, 48)[e];
    if (r < c) return;
    const Real* blk = B_R<Real>(b, 50);
    Real* S = B_RW<Real>(b, 12);
    for (uint32_t a = 0; a < 6; ++a)
        for (uint32_t j = 0; j < 6; ++j) {
            if (r == c && j > a) continue;
            S[pidx(6 * r + a, 6 * c + j)] += blk[36 * e + 6 * a + j];
        }
}

template <typename Real>
__global__ void ba_prior_add_g_kernel(BindingTable b, Push p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    B_RW<Real>(b, 14)[i] += B_R<Real>(b, 51)[i];
}

template <typename Real>
__global__ void ba_prior_add_m_kernel(BindingTable b, Push p) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= p.u0) return;
    const uint32_t r = B_U(b, 49)[e];
    if (B_U(b, 48)[e] != r) return;
    const Real* blk = B_R<Real>(b, 50);
    Real* M = B_RW<Real>(b, 37);
    const uint32_t cb = kCamBlk * r;
    for (uint32_t a = 0; a < 6; ++a)
        for (uint32_t j = 0; j <= a; ++j)
            M[cb + pidx(a, j)] += blk[36 * e + 6 * a + j];
}

template <typename Real>
__global__ void ba_prior_matvec_kernel(BindingTable b, Push p) {
    if (cgDone<Real>(b)) return;
    const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= p.u0) return;
    const uint32_t* rows = B_U(b, 47);
    const uint32_t e0 = rows[f], e1 = rows[f + 1];
    if (e0 == e1) return;
    const uint32_t* cols = B_U(b, 48);
    const Real* blk = B_R<Real>(b, 50);
    const Real* cp = B_R<Real>(b, 33);
    Real acc[6] = {0, 0, 0, 0, 0, 0};
    for (uint32_t e = e0; e < e1; ++e) {
        const uint32_t c = 6 * cols[e];
        for (uint32_t a = 0; a < 6; ++a)
            for (uint32_t j = 0; j < 6; ++j)
                acc[a] += blk[36 * e + 6 * a + j] * cp[c + j];
    }
    Real* sp = B_RW<Real>(b, 34);
    for (uint32_t a = 0; a < 6; ++a) sp[6 * f + a] += acc[a];
}

template <typename Real>
void registerBaCoreLaunchers(VkContext& ctx) {
    auto reg1 = [&](const char* name, auto fn, uint32_t block) {
        ctx.registerLauncher(name, [fn, block](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t, const Push& p) {
            fn<<<gx, block, 0, s>>>(b, p);
        });
    };
    reg1("point_prep", ba_point_prep_kernel<Real>, 256);
    reg1("y_prep", ba_y_prep_kernel<Real>, 256);
    reg1("grad_point_max", ba_grad_point_max_kernel<Real>, 256);
    reg1("point_update", ba_point_update_kernel<Real>, 256);
    reg1("cam_update", ba_cam_update_kernel<Real>, 256);
    reg1("ext_update", ba_ext_update_kernel<Real>, 64);
    reg1("intr_update", ba_intr_update_kernel<Real>, 64);

    reg1("schur_obs_c", ba_schur_obs_kernel<Real, kDofCompact>, 128);
    reg1("schur_obs_m", ba_schur_obs_kernel<Real, kDofMid>, 128);
    reg1("schur_obs_w", ba_schur_obs_kernel<Real, kDofWide>, 128);
    reg1("schur_obs_x", ba_schur_obs_kernel<Real, kDofRig>, 128);
    reg1("schur_pair_c", ba_schur_pair_kernel<Real, kDofCompact>, kPairWg);
    reg1("schur_pair_m", ba_schur_pair_kernel<Real, kDofMid>, kPairWg);
    reg1("schur_pair_w", ba_schur_pair_kernel<Real, kDofWide>, kPairWg);
    reg1("dp_accum_c", ba_dp_accum_kernel<Real, kDofCompact>, 256);
    reg1("dp_accum_m", ba_dp_accum_kernel<Real, kDofMid>, 256);
    reg1("dp_accum_w", ba_dp_accum_kernel<Real, kDofWide>, 256);
    reg1("dp_accum_x", ba_dp_accum_kernel<Real, kDofRig>, 256);
    reg1("grad_cam_c", ba_grad_cam_kernel<Real, kDofCompact>, 256);
    reg1("grad_cam_m", ba_grad_cam_kernel<Real, kDofMid>, 256);
    reg1("grad_cam_w", ba_grad_cam_kernel<Real, kDofWide>, 256);
    reg1("grad_cam_x", ba_grad_cam_kernel<Real, kDofRig>, 256);

    reg1("chol_diag", ba_chol_diag_kernel<Real>, kBs);
    reg1("chol_panel", ba_chol_panel_kernel<Real>, kBs);
    ctx.registerLauncher("chol_update", [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t, const Push& p) {
        ba_chol_update_kernel<Real><<<gx, dim3(kBs, kBs, 1), 0, s>>>(b, p);
    });
    reg1("tri_fwd", ba_tri_fwd_kernel<Real>, kTriWg);
    reg1("tri_bwd", ba_tri_bwd_kernel<Real>, kTriWg);

    reg1("cg_cam_diag_w", ba_cg_cam_diag_kernel<Real, kDofWide>, kPairWg);
    reg1("cg_cam_diag_x", ba_cg_cam_diag_kernel<Real, kDofRig>, kPairWg);
    reg1("cg_prec_fact", ba_cg_prec_fact_kernel<Real>, 256);
    reg1("cg_prec_apply", ba_cg_prec_apply_kernel<Real>, 256);
    reg1("cg_init", ba_cg_init_kernel<Real>, 256);
    reg1("cg_copy", ba_cg_copy_kernel<Real>, 256);
    reg1("cg_gather_w", ba_cg_gather_kernel<Real, kDofWide>, 256);
    reg1("cg_gather_x", ba_cg_gather_kernel<Real, kDofRig>, 256);
    reg1("cg_bmul_w", ba_cg_bmul_kernel<Real, kDofWide>, kPairWg);
    reg1("cg_bmul_x", ba_cg_bmul_kernel<Real, kDofRig>, kPairWg);
    reg1("cg_scatter_w", ba_cg_scatter_kernel<Real, kDofWide>, kPairWg);
    reg1("cg_scatter_x", ba_cg_scatter_kernel<Real, kDofRig>, kPairWg);
    reg1("cg_red2", ba_cg_red2_kernel<Real>, 256);
    reg1("cg_fin", ba_cg_fin_kernel<Real>, 256);
    reg1("cg_axpy", ba_cg_axpy_kernel<Real>, 256);
    reg1("cg_updp", ba_cg_updp_kernel<Real>, 256);

    reg1("tc_basis", ba_tc_basis_kernel<Real>, 64);
    reg1("tc_bpart_w", ba_tc_bpart_kernel<Real, kDofWide>, 64);
    reg1("tc_bpart_x", ba_tc_bpart_kernel<Real, kDofRig>, 64);
    reg1("tc_schur", ba_tc_schur_kernel<Real>, kPairWg);
    reg1("tc_reg", ba_tc_reg_kernel<Real>, 256);
    reg1("tc_dinv", ba_tc_dinv_kernel<Real>, kBs);
    ctx.registerLauncher("tc_inv_row", [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t, const Push& p) {
        ba_tc_inv_row_kernel<Real><<<gx, dim3(kBs, kBs, 1), 0, s>>>(b, p);
    });
    reg1("tc_inv_copy", ba_tc_inv_copy_kernel<Real>, 256);
    reg1("tc_restrict", ba_tc_restrict_kernel<Real>, 256);
    reg1("tc_lmul", ba_tc_lmul_kernel<Real>, 256);
    reg1("tc_ltmul", ba_tc_ltmul_kernel<Real>, 256);
    reg1("tc_prolong", ba_tc_prolong_kernel<Real>, 256);

    reg1("prior_add_s", ba_prior_add_s_kernel<Real>, 256);
    reg1("prior_add_g", ba_prior_add_g_kernel<Real>, 256);
    reg1("prior_add_m", ba_prior_add_m_kernel<Real>, 256);
    reg1("prior_matvec", ba_prior_matvec_kernel<Real>, 256);
}

}  // namespace sfm_cuda
