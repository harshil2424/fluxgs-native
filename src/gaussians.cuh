#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                    \
    do {                                                                                    \
        cudaError_t err__ = (call);                                                         \
        if (err__ != cudaSuccess) {                                                         \
            char buf__[512];                                                                \
            std::snprintf(buf__, sizeof(buf__), "CUDA error at %s:%d in %s: %s",            \
                          __FILE__, __LINE__, #call, cudaGetErrorString(err__));            \
            throw std::runtime_error(buf__);                                                \
        }                                                                                   \
    } while (0)

#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

namespace fluxgs {

// Spherical harmonic DC normalization constant: 1 / (2 * sqrt(pi)).
constexpr float kSH_C0 = 0.28209479177387814f;

// Number of SH coefficients per RGB channel:
// - Degree 0 (DC): 1 coeff/ch (3 floats/Gaussian)
// - Degree 1 (L1): 3 coeffs/ch (9 floats/Gaussian)
// - Degrees 2 & 3 (L23): 12 coeffs/ch (36 floats/Gaussian)
constexpr size_t kSH_L1_PER_CH = 3;
constexpr size_t kSH_L23_PER_CH = 12;
constexpr size_t kSH_L1_FLOATS = 3 * kSH_L1_PER_CH;   // 9
constexpr size_t kSH_L23_FLOATS = 3 * kSH_L23_PER_CH; // 36

// Simple RAII device array wrapper with explicit byte tracking.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { free(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void allocate(size_t n) {
        free();
        if (n == 0) return;
        CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(T)));
        count_ = n;
    }

    void allocate_zero(size_t n) {
        allocate(n);
        zero();
    }

    void zero() {
        if (ptr_ && count_ > 0) {
            CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
        }
    }

    void free() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    // Reallocate to new_n, copying min(count_, new_n) elements from old buffer and zeroing tail.
    void resize_preserve(size_t new_n, size_t copy_n) {
        if (new_n == 0) {
            free();
            return;
        }
        T* next = nullptr;
        CUDA_CHECK(cudaMalloc(&next, new_n * sizeof(T)));
        const size_t to_copy = std::min({copy_n, count_, new_n});
        if (ptr_ && to_copy > 0) {
            CUDA_CHECK(cudaMemcpy(next, ptr_, to_copy * sizeof(T), cudaMemcpyDeviceToDevice));
        }
        if (new_n > to_copy) {
            CUDA_CHECK(cudaMemset(next + to_copy, 0, (new_n - to_copy) * sizeof(T)));
        }
        free();
        ptr_ = next;
        count_ = new_n;
    }

    void upload(const T* host_src, size_t n, size_t dst_offset = 0) {
        if (n == 0) return;
        if (dst_offset + n > count_) {
            throw std::runtime_error("DeviceBuffer::upload out of bounds");
        }
        CUDA_CHECK(cudaMemcpy(ptr_ + dst_offset, host_src, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(T* host_dst, size_t n, size_t src_offset = 0) const {
        if (n == 0) return;
        if (src_offset + n > count_) {
            throw std::runtime_error("DeviceBuffer::download out of bounds");
        }
        CUDA_CHECK(cudaMemcpy(host_dst, ptr_ + src_offset, n * sizeof(T), cudaMemcpyDeviceToHost));
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t bytes() const noexcept { return count_ * sizeof(T); }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// Lightweight POD view passed by value into CUDA kernels.
// SH layout (SoA across Gaussians for coalesced warp loads):
//   sh_l1[(ch * 3 + k) * capacity + gid]     ch in 0..2, k in 0..2 (SH basis 1..3)
//   sh_l23[(ch * 12 + k) * capacity + gid]   ch in 0..2, k in 0..11 (SH basis 4..15)
struct GaussianDeviceView {
    size_t count;
    size_t capacity;
    int active_sh_degree;
    bool has_sh_l23;

    // Parameters
    float* pos_x;
    float* pos_y;
    float* pos_z;
    float* scale_x;
    float* scale_y;
    float* scale_z;
    float* rot_w;
    float* rot_x;
    float* rot_y;
    float* rot_z;
    float* opacity;
    float* sh_dc_r;
    float* sh_dc_g;
    float* sh_dc_b;
    float* sh_l1;
    float* sh_l23; // nullptr after step-3000 Flux-GS SH3->SH1 aggregation

    // Gradients
    float* g_pos_x;
    float* g_pos_y;
    float* g_pos_z;
    float* g_scale_x;
    float* g_scale_y;
    float* g_scale_z;
    float* g_rot_w;
    float* g_rot_x;
    float* g_rot_y;
    float* g_rot_z;
    float* g_opacity;
    float* g_sh_dc_r;
    float* g_sh_dc_g;
    float* g_sh_dc_b;
    float* g_sh_l1;
    float* g_sh_l23;

    // Adam 1st and 2nd moments
    float* m_pos_x;     float* v_pos_x;
    float* m_pos_y;     float* v_pos_y;
    float* m_pos_z;     float* v_pos_z;
    float* m_scale_x;   float* v_scale_x;
    float* m_scale_y;   float* v_scale_y;
    float* m_scale_z;   float* v_scale_z;
    float* m_rot_w;     float* v_rot_w;
    float* m_rot_x;     float* v_rot_x;
    float* m_rot_y;     float* v_rot_y;
    float* m_rot_z;     float* v_rot_z;
    float* m_opacity;   float* v_opacity;
    float* m_sh_dc_r;   float* v_sh_dc_r;
    float* m_sh_dc_g;   float* v_sh_dc_g;
    float* m_sh_dc_b;   float* v_sh_dc_b;
    float* m_sh_l1;     float* v_sh_l1;
    float* m_sh_l23;    float* v_sh_l23;

    // Densification / Flux-GS statistics
    float* xyz_grad_accum;
    uint32_t* xyz_grad_denom;
    float* max_radii2d;
    float* flux_view_err_accum; // Reserved for Phase 2: 6-view alpha-weighted error
};

// Host-owned SoA Gaussian model with independent SH2/SH3 allocations so Flux-GS
// can immediately cudaFree() high-order SH buffers and their Adam m/v state at step 3,000.
struct GaussianModel {
    size_t count = 0;
    size_t capacity = 0;
    int max_sh_degree = 3;
    int active_sh_degree = 0;
    bool has_sh_l23 = true;

    // Parameters
    DeviceBuffer<float> pos_x, pos_y, pos_z;
    DeviceBuffer<float> scale_x, scale_y, scale_z;
    DeviceBuffer<float> rot_w, rot_x, rot_y, rot_z;
    DeviceBuffer<float> opacity;
    DeviceBuffer<float> sh_dc_r, sh_dc_g, sh_dc_b;
    DeviceBuffer<float> sh_l1;  // 9 * capacity
    DeviceBuffer<float> sh_l23; // 36 * capacity (freed at step 3,000 in Phase 2)

    // Gradients
    DeviceBuffer<float> g_pos_x, g_pos_y, g_pos_z;
    DeviceBuffer<float> g_scale_x, g_scale_y, g_scale_z;
    DeviceBuffer<float> g_rot_w, g_rot_x, g_rot_y, g_rot_z;
    DeviceBuffer<float> g_opacity;
    DeviceBuffer<float> g_sh_dc_r, g_sh_dc_g, g_sh_dc_b;
    DeviceBuffer<float> g_sh_l1;
    DeviceBuffer<float> g_sh_l23;

    // Adam state
    DeviceBuffer<float> m_pos_x, m_pos_y, m_pos_z;
    DeviceBuffer<float> v_pos_x, v_pos_y, v_pos_z;
    DeviceBuffer<float> m_scale_x, m_scale_y, m_scale_z;
    DeviceBuffer<float> v_scale_x, v_scale_y, v_scale_z;
    DeviceBuffer<float> m_rot_w, m_rot_x, m_rot_y, m_rot_z;
    DeviceBuffer<float> v_rot_w, v_rot_x, v_rot_y, v_rot_z;
    DeviceBuffer<float> m_opacity, v_opacity;
    DeviceBuffer<float> m_sh_dc_r, m_sh_dc_g, m_sh_dc_b;
    DeviceBuffer<float> v_sh_dc_r, v_sh_dc_g, v_sh_dc_b;
    DeviceBuffer<float> m_sh_l1, v_sh_l1;
    DeviceBuffer<float> m_sh_l23, v_sh_l23;

    // Densification / Flux-GS statistics
    DeviceBuffer<float> xyz_grad_accum;
    DeviceBuffer<uint32_t> xyz_grad_denom;
    DeviceBuffer<float> max_radii2d;
    DeviceBuffer<float> flux_view_err_accum;

    void allocate(size_t init_capacity, bool with_sh_l23 = true) {
        free_all();
        capacity = init_capacity;
        count = 0;
        has_sh_l23 = with_sh_l23;
        max_sh_degree = with_sh_l23 ? 3 : 1;
        active_sh_degree = 0;

        pos_x.allocate_zero(capacity);
        pos_y.allocate_zero(capacity);
        pos_z.allocate_zero(capacity);
        scale_x.allocate_zero(capacity);
        scale_y.allocate_zero(capacity);
        scale_z.allocate_zero(capacity);
        rot_w.allocate_zero(capacity);
        rot_x.allocate_zero(capacity);
        rot_y.allocate_zero(capacity);
        rot_z.allocate_zero(capacity);
        opacity.allocate_zero(capacity);
        sh_dc_r.allocate_zero(capacity);
        sh_dc_g.allocate_zero(capacity);
        sh_dc_b.allocate_zero(capacity);
        sh_l1.allocate_zero(kSH_L1_FLOATS * capacity);
        if (has_sh_l23) {
            sh_l23.allocate_zero(kSH_L23_FLOATS * capacity);
        }

        g_pos_x.allocate_zero(capacity);
        g_pos_y.allocate_zero(capacity);
        g_pos_z.allocate_zero(capacity);
        g_scale_x.allocate_zero(capacity);
        g_scale_y.allocate_zero(capacity);
        g_scale_z.allocate_zero(capacity);
        g_rot_w.allocate_zero(capacity);
        g_rot_x.allocate_zero(capacity);
        g_rot_y.allocate_zero(capacity);
        g_rot_z.allocate_zero(capacity);
        g_opacity.allocate_zero(capacity);
        g_sh_dc_r.allocate_zero(capacity);
        g_sh_dc_g.allocate_zero(capacity);
        g_sh_dc_b.allocate_zero(capacity);
        g_sh_l1.allocate_zero(kSH_L1_FLOATS * capacity);
        if (has_sh_l23) {
            g_sh_l23.allocate_zero(kSH_L23_FLOATS * capacity);
        }

        m_pos_x.allocate_zero(capacity); v_pos_x.allocate_zero(capacity);
        m_pos_y.allocate_zero(capacity); v_pos_y.allocate_zero(capacity);
        m_pos_z.allocate_zero(capacity); v_pos_z.allocate_zero(capacity);
        m_scale_x.allocate_zero(capacity); v_scale_x.allocate_zero(capacity);
        m_scale_y.allocate_zero(capacity); v_scale_y.allocate_zero(capacity);
        m_scale_z.allocate_zero(capacity); v_scale_z.allocate_zero(capacity);
        m_rot_w.allocate_zero(capacity); v_rot_w.allocate_zero(capacity);
        m_rot_x.allocate_zero(capacity); v_rot_x.allocate_zero(capacity);
        m_rot_y.allocate_zero(capacity); v_rot_y.allocate_zero(capacity);
        m_rot_z.allocate_zero(capacity); v_rot_z.allocate_zero(capacity);
        m_opacity.allocate_zero(capacity); v_opacity.allocate_zero(capacity);
        m_sh_dc_r.allocate_zero(capacity); v_sh_dc_r.allocate_zero(capacity);
        m_sh_dc_g.allocate_zero(capacity); v_sh_dc_g.allocate_zero(capacity);
        m_sh_dc_b.allocate_zero(capacity); v_sh_dc_b.allocate_zero(capacity);
        m_sh_l1.allocate_zero(kSH_L1_FLOATS * capacity);
        v_sh_l1.allocate_zero(kSH_L1_FLOATS * capacity);
        if (has_sh_l23) {
            m_sh_l23.allocate_zero(kSH_L23_FLOATS * capacity);
            v_sh_l23.allocate_zero(kSH_L23_FLOATS * capacity);
        }

        xyz_grad_accum.allocate_zero(capacity);
        xyz_grad_denom.allocate_zero(capacity);
        max_radii2d.allocate_zero(capacity);
        flux_view_err_accum.allocate_zero(capacity);
    }

    // Repacks planar SH arrays ([slot * old_cap + gid]) into [slot * new_cap + gid].
    static void resize_sh_planar(
        DeviceBuffer<float>& buf,
        size_t num_slots,
        size_t old_cap,
        size_t new_cap,
        size_t live_count
    ) {
        if (!buf) {
            if (new_cap > 0) buf.allocate_zero(num_slots * new_cap);
            return;
        }
        DeviceBuffer<float> next;
        next.allocate_zero(num_slots * new_cap);
        const size_t to_copy = std::min({live_count, old_cap, new_cap});
        if (to_copy > 0) {
            for (size_t s = 0; s < num_slots; ++s) {
                CUDA_CHECK(cudaMemcpy(
                    next.data() + s * new_cap,
                    buf.data() + s * old_cap,
                    to_copy * sizeof(float),
                    cudaMemcpyDeviceToDevice
                ));
            }
        }
        buf = std::move(next);
    }

    void reserve(size_t new_capacity) {
        if (new_capacity <= capacity) return;
        const size_t old_cap = capacity;

        pos_x.resize_preserve(new_capacity, count);
        pos_y.resize_preserve(new_capacity, count);
        pos_z.resize_preserve(new_capacity, count);
        scale_x.resize_preserve(new_capacity, count);
        scale_y.resize_preserve(new_capacity, count);
        scale_z.resize_preserve(new_capacity, count);
        rot_w.resize_preserve(new_capacity, count);
        rot_x.resize_preserve(new_capacity, count);
        rot_y.resize_preserve(new_capacity, count);
        rot_z.resize_preserve(new_capacity, count);
        opacity.resize_preserve(new_capacity, count);
        sh_dc_r.resize_preserve(new_capacity, count);
        sh_dc_g.resize_preserve(new_capacity, count);
        sh_dc_b.resize_preserve(new_capacity, count);
        resize_sh_planar(sh_l1, kSH_L1_FLOATS, old_cap, new_capacity, count);
        if (has_sh_l23) {
            resize_sh_planar(sh_l23, kSH_L23_FLOATS, old_cap, new_capacity, count);
        }

        g_pos_x.allocate_zero(new_capacity);
        g_pos_y.allocate_zero(new_capacity);
        g_pos_z.allocate_zero(new_capacity);
        g_scale_x.allocate_zero(new_capacity);
        g_scale_y.allocate_zero(new_capacity);
        g_scale_z.allocate_zero(new_capacity);
        g_rot_w.allocate_zero(new_capacity);
        g_rot_x.allocate_zero(new_capacity);
        g_rot_y.allocate_zero(new_capacity);
        g_rot_z.allocate_zero(new_capacity);
        g_opacity.allocate_zero(new_capacity);
        g_sh_dc_r.allocate_zero(new_capacity);
        g_sh_dc_g.allocate_zero(new_capacity);
        g_sh_dc_b.allocate_zero(new_capacity);
        g_sh_l1.allocate_zero(kSH_L1_FLOATS * new_capacity);
        if (has_sh_l23) {
            g_sh_l23.allocate_zero(kSH_L23_FLOATS * new_capacity);
        }

        m_pos_x.resize_preserve(new_capacity, count); v_pos_x.resize_preserve(new_capacity, count);
        m_pos_y.resize_preserve(new_capacity, count); v_pos_y.resize_preserve(new_capacity, count);
        m_pos_z.resize_preserve(new_capacity, count); v_pos_z.resize_preserve(new_capacity, count);
        m_scale_x.resize_preserve(new_capacity, count); v_scale_x.resize_preserve(new_capacity, count);
        m_scale_y.resize_preserve(new_capacity, count); v_scale_y.resize_preserve(new_capacity, count);
        m_scale_z.resize_preserve(new_capacity, count); v_scale_z.resize_preserve(new_capacity, count);
        m_rot_w.resize_preserve(new_capacity, count); v_rot_w.resize_preserve(new_capacity, count);
        m_rot_x.resize_preserve(new_capacity, count); v_rot_x.resize_preserve(new_capacity, count);
        m_rot_y.resize_preserve(new_capacity, count); v_rot_y.resize_preserve(new_capacity, count);
        m_rot_z.resize_preserve(new_capacity, count); v_rot_z.resize_preserve(new_capacity, count);
        m_opacity.resize_preserve(new_capacity, count); v_opacity.resize_preserve(new_capacity, count);
        m_sh_dc_r.resize_preserve(new_capacity, count); v_sh_dc_r.resize_preserve(new_capacity, count);
        m_sh_dc_g.resize_preserve(new_capacity, count); v_sh_dc_g.resize_preserve(new_capacity, count);
        m_sh_dc_b.resize_preserve(new_capacity, count); v_sh_dc_b.resize_preserve(new_capacity, count);
        resize_sh_planar(m_sh_l1, kSH_L1_FLOATS, old_cap, new_capacity, count);
        resize_sh_planar(v_sh_l1, kSH_L1_FLOATS, old_cap, new_capacity, count);
        if (has_sh_l23) {
            resize_sh_planar(m_sh_l23, kSH_L23_FLOATS, old_cap, new_capacity, count);
            resize_sh_planar(v_sh_l23, kSH_L23_FLOATS, old_cap, new_capacity, count);
        }

        xyz_grad_accum.resize_preserve(new_capacity, count);
        xyz_grad_denom.resize_preserve(new_capacity, count);
        max_radii2d.resize_preserve(new_capacity, count);
        flux_view_err_accum.resize_preserve(new_capacity, count);

        capacity = new_capacity;
    }

    // Frees SH2/SH3 parameter, gradient, and Adam m/v buffers immediately.
    // Returns bytes freed.
    size_t free_high_order_sh() {
        const size_t freed = sh_l23_bytes();
        sh_l23.free();
        g_sh_l23.free();
        m_sh_l23.free();
        v_sh_l23.free();
        has_sh_l23 = false;
        max_sh_degree = 1;
        if (active_sh_degree > 1) {
            active_sh_degree = 1;
        }
        return freed;
    }

    void zero_grads() {
        g_pos_x.zero(); g_pos_y.zero(); g_pos_z.zero();
        g_scale_x.zero(); g_scale_y.zero(); g_scale_z.zero();
        g_rot_w.zero(); g_rot_x.zero(); g_rot_y.zero(); g_rot_z.zero();
        g_opacity.zero();
        g_sh_dc_r.zero(); g_sh_dc_g.zero(); g_sh_dc_b.zero();
        g_sh_l1.zero();
        if (has_sh_l23) {
            g_sh_l23.zero();
        }
    }

    void reset_densify_stats() {
        xyz_grad_accum.zero();
        xyz_grad_denom.zero();
        max_radii2d.zero();
    }

    void reset_flux_view_errors() {
        flux_view_err_accum.zero();
    }

    void free_all() {
        pos_x.free(); pos_y.free(); pos_z.free();
        scale_x.free(); scale_y.free(); scale_z.free();
        rot_w.free(); rot_x.free(); rot_y.free(); rot_z.free();
        opacity.free();
        sh_dc_r.free(); sh_dc_g.free(); sh_dc_b.free();
        sh_l1.free(); sh_l23.free();

        g_pos_x.free(); g_pos_y.free(); g_pos_z.free();
        g_scale_x.free(); g_scale_y.free(); g_scale_z.free();
        g_rot_w.free(); g_rot_x.free(); g_rot_y.free(); g_rot_z.free();
        g_opacity.free();
        g_sh_dc_r.free(); g_sh_dc_g.free(); g_sh_dc_b.free();
        g_sh_l1.free(); g_sh_l23.free();

        m_pos_x.free(); v_pos_x.free();
        m_pos_y.free(); v_pos_y.free();
        m_pos_z.free(); v_pos_z.free();
        m_scale_x.free(); v_scale_x.free();
        m_scale_y.free(); v_scale_y.free();
        m_scale_z.free(); v_scale_z.free();
        m_rot_w.free(); v_rot_w.free();
        m_rot_x.free(); v_rot_x.free();
        m_rot_y.free(); v_rot_y.free();
        m_rot_z.free(); v_rot_z.free();
        m_opacity.free(); v_opacity.free();
        m_sh_dc_r.free(); v_sh_dc_r.free();
        m_sh_dc_g.free(); v_sh_dc_g.free();
        m_sh_dc_b.free(); v_sh_dc_b.free();
        m_sh_l1.free(); v_sh_l1.free();
        m_sh_l23.free(); v_sh_l23.free();

        xyz_grad_accum.free();
        xyz_grad_denom.free();
        max_radii2d.free();
        flux_view_err_accum.free();

        count = 0;
        capacity = 0;
    }

    size_t sh_l23_bytes() const noexcept {
        return sh_l23.bytes() + g_sh_l23.bytes() + m_sh_l23.bytes() + v_sh_l23.bytes();
    }

    size_t total_bytes() const noexcept {
        return pos_x.bytes() + pos_y.bytes() + pos_z.bytes() +
               scale_x.bytes() + scale_y.bytes() + scale_z.bytes() +
               rot_w.bytes() + rot_x.bytes() + rot_y.bytes() + rot_z.bytes() +
               opacity.bytes() +
               sh_dc_r.bytes() + sh_dc_g.bytes() + sh_dc_b.bytes() +
               sh_l1.bytes() + sh_l23.bytes() +
               g_pos_x.bytes() + g_pos_y.bytes() + g_pos_z.bytes() +
               g_scale_x.bytes() + g_scale_y.bytes() + g_scale_z.bytes() +
               g_rot_w.bytes() + g_rot_x.bytes() + g_rot_y.bytes() + g_rot_z.bytes() +
               g_opacity.bytes() +
               g_sh_dc_r.bytes() + g_sh_dc_g.bytes() + g_sh_dc_b.bytes() +
               g_sh_l1.bytes() + g_sh_l23.bytes() +
               m_pos_x.bytes() + v_pos_x.bytes() +
               m_pos_y.bytes() + v_pos_y.bytes() +
               m_pos_z.bytes() + v_pos_z.bytes() +
               m_scale_x.bytes() + v_scale_x.bytes() +
               m_scale_y.bytes() + v_scale_y.bytes() +
               m_scale_z.bytes() + v_scale_z.bytes() +
               m_rot_w.bytes() + v_rot_w.bytes() +
               m_rot_x.bytes() + v_rot_x.bytes() +
               m_rot_y.bytes() + v_rot_y.bytes() +
               m_rot_z.bytes() + v_rot_z.bytes() +
               m_opacity.bytes() + v_opacity.bytes() +
               m_sh_dc_r.bytes() + v_sh_dc_r.bytes() +
               m_sh_dc_g.bytes() + v_sh_dc_g.bytes() +
               m_sh_dc_b.bytes() + v_sh_dc_b.bytes() +
               m_sh_l1.bytes() + v_sh_l1.bytes() +
               m_sh_l23.bytes() + v_sh_l23.bytes() +
               xyz_grad_accum.bytes() + xyz_grad_denom.bytes() +
               max_radii2d.bytes() + flux_view_err_accum.bytes();
    }

    GaussianDeviceView view() noexcept {
        GaussianDeviceView v{};
        v.count = count;
        v.capacity = capacity;
        v.active_sh_degree = active_sh_degree;
        v.has_sh_l23 = has_sh_l23;

        v.pos_x = pos_x.data(); v.pos_y = pos_y.data(); v.pos_z = pos_z.data();
        v.scale_x = scale_x.data(); v.scale_y = scale_y.data(); v.scale_z = scale_z.data();
        v.rot_w = rot_w.data(); v.rot_x = rot_x.data(); v.rot_y = rot_y.data(); v.rot_z = rot_z.data();
        v.opacity = opacity.data();
        v.sh_dc_r = sh_dc_r.data(); v.sh_dc_g = sh_dc_g.data(); v.sh_dc_b = sh_dc_b.data();
        v.sh_l1 = sh_l1.data();
        v.sh_l23 = sh_l23.data();

        v.g_pos_x = g_pos_x.data(); v.g_pos_y = g_pos_y.data(); v.g_pos_z = g_pos_z.data();
        v.g_scale_x = g_scale_x.data(); v.g_scale_y = g_scale_y.data(); v.g_scale_z = g_scale_z.data();
        v.g_rot_w = g_rot_w.data(); v.g_rot_x = g_rot_x.data(); v.g_rot_y = g_rot_y.data(); v.g_rot_z = g_rot_z.data();
        v.g_opacity = g_opacity.data();
        v.g_sh_dc_r = g_sh_dc_r.data(); v.g_sh_dc_g = g_sh_dc_g.data(); v.g_sh_dc_b = g_sh_dc_b.data();
        v.g_sh_l1 = g_sh_l1.data();
        v.g_sh_l23 = g_sh_l23.data();

        v.m_pos_x = m_pos_x.data(); v.v_pos_x = v_pos_x.data();
        v.m_pos_y = m_pos_y.data(); v.v_pos_y = v_pos_y.data();
        v.m_pos_z = m_pos_z.data(); v.v_pos_z = v_pos_z.data();
        v.m_scale_x = m_scale_x.data(); v.v_scale_x = v_scale_x.data();
        v.m_scale_y = m_scale_y.data(); v.v_scale_y = v_scale_y.data();
        v.m_scale_z = m_scale_z.data(); v.v_scale_z = v_scale_z.data();
        v.m_rot_w = m_rot_w.data(); v.v_rot_w = v_rot_w.data();
        v.m_rot_x = m_rot_x.data(); v.v_rot_x = v_rot_x.data();
        v.m_rot_y = m_rot_y.data(); v.v_rot_y = v_rot_y.data();
        v.m_rot_z = m_rot_z.data(); v.v_rot_z = v_rot_z.data();
        v.m_opacity = m_opacity.data(); v.v_opacity = v_opacity.data();
        v.m_sh_dc_r = m_sh_dc_r.data(); v.v_sh_dc_r = v_sh_dc_r.data();
        v.m_sh_dc_g = m_sh_dc_g.data(); v.v_sh_dc_g = v_sh_dc_g.data();
        v.m_sh_dc_b = m_sh_dc_b.data(); v.v_sh_dc_b = v_sh_dc_b.data();
        v.m_sh_l1 = m_sh_l1.data(); v.v_sh_l1 = v_sh_l1.data();
        v.m_sh_l23 = m_sh_l23.data(); v.v_sh_l23 = v_sh_l23.data();

        v.xyz_grad_accum = xyz_grad_accum.data();
        v.xyz_grad_denom = xyz_grad_denom.data();
        v.max_radii2d = max_radii2d.data();
        v.flux_view_err_accum = flux_view_err_accum.data();
        return v;
    }

    // Uploads initial SoA arrays from host vectors and sets initial count.
    void init_from_host(
        const std::vector<float>& h_px,
        const std::vector<float>& h_py,
        const std::vector<float>& h_pz,
        const std::vector<float>& h_log_scale,
        const std::vector<float>& h_rgb_r,
        const std::vector<float>& h_rgb_g,
        const std::vector<float>& h_rgb_b,
        float init_opacity = 0.1f,
        size_t extra_capacity_factor_num = 3,
        size_t extra_capacity_factor_den = 2
    ) {
        const size_t n = h_px.size();
        const size_t cap = std::max<size_t>(
            n + 1024, (n * extra_capacity_factor_num) / std::max<size_t>(1, extra_capacity_factor_den)
        );
        allocate(cap, true);
        count = n;

        const float clamped_op = std::clamp(init_opacity, 1e-4f, 1.0f - 1e-4f);
        const float logit_op = std::log(clamped_op / (1.0f - clamped_op));

        std::vector<float> h_rw(n, 1.0f);
        std::vector<float> h_zero(n, 0.0f);
        std::vector<float> h_op(n, logit_op);
        std::vector<float> h_dc_r(n), h_dc_g(n), h_dc_b(n);
        for (size_t i = 0; i < n; ++i) {
            h_dc_r[i] = (h_rgb_r[i] - 0.5f) / kSH_C0;
            h_dc_g[i] = (h_rgb_g[i] - 0.5f) / kSH_C0;
            h_dc_b[i] = (h_rgb_b[i] - 0.5f) / kSH_C0;
        }

        pos_x.upload(h_px.data(), n);
        pos_y.upload(h_py.data(), n);
        pos_z.upload(h_pz.data(), n);
        scale_x.upload(h_log_scale.data(), n);
        scale_y.upload(h_log_scale.data(), n);
        scale_z.upload(h_log_scale.data(), n);
        rot_w.upload(h_rw.data(), n);
        rot_x.upload(h_zero.data(), n);
        rot_y.upload(h_zero.data(), n);
        rot_z.upload(h_zero.data(), n);
        opacity.upload(h_op.data(), n);
        sh_dc_r.upload(h_dc_r.data(), n);
        sh_dc_g.upload(h_dc_g.data(), n);
        sh_dc_b.upload(h_dc_b.data(), n);
    }
};

} // namespace fluxgs
