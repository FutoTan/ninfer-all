#include "core/fast_decode_exchange.h"

#include "core/device_poll.cuh"
#include "core/device_wait.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

constexpr std::size_t kAlignBytes       = 256;
constexpr unsigned long long kTimeoutNs = 15'000'000'000ULL;
constexpr int kDownThreads              = 512;
constexpr int kUpThreads                = 256;

constexpr std::size_t round_up_bytes(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1) / a * a;
}

// Cache-line isolated (128B per flag) header in mapped pinned host memory.
struct FastHostHeader {
    alignas(128) std::uint64_t down_flag[2][16];
    alignas(128) std::uint64_t drained_flag[2][FastDecodeExchange::kMaxRanks][16];
    alignas(128)
        std::uint64_t up_flag[2][FastDecodeExchange::kMaxRanks][FastDecodeExchange::kUpBlocks][16];
    alignas(128) std::uint64_t collect_flag[2][FastDecodeExchange::kUpBlocks][16];
};

__device__ __forceinline__ unsigned long long fast_clock() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ void await_u64(const volatile std::uint64_t* flag, std::uint64_t target,
                                          const char* tag) {
    if (*flag >= target) { return; }
    const unsigned long long begun = fast_clock();
    for (std::uint32_t spins = 0; *flag < target;) {
        core::device_poll_pause(50);
        if ((++spins & 4095U) == 0 && fast_clock() - begun > kTimeoutNs) {
            printf("ninfer: FastDecodeExchange %s timed out waiting for epoch %llu (saw %llu)\n",
                   tag, static_cast<unsigned long long>(target),
                   static_cast<unsigned long long>(*flag));
            __trap();
        }
    }
}

struct SendDownArgs {
    FastDecodeExchange::DownPiece pieces[FastDecodeExchange::kMaxDownPieces];
    int piece_count;
    std::uint32_t active_peer_mask;
    std::uint8_t* host_base;
    std::size_t down_buf_offset;
    std::size_t down_stride;
    std::uint64_t* dev_epoch;
};

__global__ void __launch_bounds__(kDownThreads) fast_send_down_kernel(SendDownArgs a) {
    auto* hdr             = reinterpret_cast<FastHostHeader*>(a.host_base);
    const std::uint64_t e = a.dev_epoch[0] + 1ULL;
    const int slot        = static_cast<int>(e & 1ULL);

    // Wait for all active peers to finish draining this slot from epoch e - 2.
    if (e > 2ULL) {
        const unsigned r = threadIdx.x;
        if (r >= 1U && r < FastDecodeExchange::kMaxRanks &&
            ((a.active_peer_mask >> r) & 1U) != 0U) {
            await_u64(
                reinterpret_cast<const volatile std::uint64_t*>(&hdr->drained_flag[slot][r][0]),
                e - 2ULL, "send_down/drained");
        }
        __syncthreads();
    }

    std::uint8_t* dst_base =
        a.host_base + a.down_buf_offset + static_cast<std::size_t>(slot) * a.down_stride;
    for (int p = 0; p < a.piece_count; ++p) {
        const auto* src         = static_cast<const std::uint8_t*>(a.pieces[p].src);
        std::uint8_t* dst       = dst_base + a.pieces[p].dst_offset;
        const std::size_t bytes = a.pieces[p].bytes;
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) &
             15U) == 0U;
        std::size_t tail = 0;
        if (vec16) {
            const std::size_t quads = bytes / 16U;
            for (std::size_t i = threadIdx.x; i < quads; i += blockDim.x) {
                reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
            tail = quads * 16U;
        }
        const std::size_t words = (bytes - tail) / 4U;
        for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
            reinterpret_cast<std::uint32_t*>(dst + tail)[i] =
                reinterpret_cast<const std::uint32_t*>(src + tail)[i];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile std::uint64_t*>(&hdr->down_flag[slot][0]) = e;
        a.dev_epoch[0]                                                       = e;
    }
}

__global__ void __launch_bounds__(kDownThreads)
    fast_recv_down_kernel(std::uint8_t* __restrict__ host_base, std::size_t down_buf_offset,
                          std::size_t down_stride, std::uint8_t* __restrict__ dst,
                          std::size_t total_bytes, int rank,
                          std::uint64_t* __restrict__ dev_epoch) {
    auto* hdr             = reinterpret_cast<FastHostHeader*>(host_base);
    const std::uint64_t e = dev_epoch[0] + 1ULL;
    const int slot        = static_cast<int>(e & 1ULL);

    if (threadIdx.x == 0) {
        await_u64(reinterpret_cast<const volatile std::uint64_t*>(&hdr->down_flag[slot][0]), e,
                  "recv_down");
        __threadfence_system();
    }
    __syncthreads();

    const std::uint8_t* src =
        host_base + down_buf_offset + static_cast<std::size_t>(slot) * down_stride;
    const std::size_t quads = total_bytes / 16U;
    for (std::size_t i = threadIdx.x; i < quads; i += blockDim.x) {
        reinterpret_cast<uint4*>(dst)[i] = __ldcv(reinterpret_cast<const uint4*>(src) + i);
    }
    const std::size_t tail  = quads * 16U;
    const std::size_t words = (total_bytes - tail) / 4U;
    for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
        reinterpret_cast<std::uint32_t*>(dst + tail)[i] =
            __ldcv(reinterpret_cast<const std::uint32_t*>(src + tail) + i);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile std::uint64_t*>(&hdr->drained_flag[slot][rank][0]) = e;
        dev_epoch[0]                                                                  = e;
    }
}

__global__ void __launch_bounds__(kUpThreads)
    fast_reply_fixed_kernel(std::uint8_t* __restrict__ host_base, std::size_t up_buf_offset,
                            std::size_t up_stride, const unsigned long long* __restrict__ fixed,
                            const float* __restrict__ extra_f32, std::size_t count, int rank,
                            std::uint64_t* __restrict__ dev_epoch) {
    auto* hdr             = reinterpret_cast<FastHostHeader*>(host_base);
    const int b           = static_cast<int>(blockIdx.x);
    const std::uint64_t e = dev_epoch[1 + b] + 1ULL;
    const int slot        = static_cast<int>(e & 1ULL);

    if (e > 2ULL) {
        if (threadIdx.x == 0) {
            await_u64(
                reinterpret_cast<const volatile std::uint64_t*>(&hdr->collect_flag[slot][b][0]),
                e - 2ULL, "reply_fixed/collect");
        }
        __syncthreads();
    }

    auto* dst =
        reinterpret_cast<float4*>(host_base + up_buf_offset +
                                  (static_cast<std::size_t>(slot) * FastDecodeExchange::kMaxRanks +
                                   static_cast<std::size_t>(rank)) *
                                      up_stride);
    const std::size_t quads = count / 4U;
    const std::size_t q_lo  = (quads * static_cast<std::size_t>(b)) / FastDecodeExchange::kUpBlocks;
    const std::size_t q_hi =
        (quads * static_cast<std::size_t>(b + 1)) / FastDecodeExchange::kUpBlocks;
    constexpr float kScale = 1.0f / 4294967296.0f;

    const auto* f2 = reinterpret_cast<const ulonglong2*>(fixed);
    if (extra_f32 != nullptr) {
        const auto* e4 = reinterpret_cast<const float4*>(extra_f32);
        for (std::size_t q = q_lo + threadIdx.x; q < q_hi; q += blockDim.x) {
            const ulonglong2 lo = f2[2 * q];
            const ulonglong2 hi = f2[2 * q + 1];
            const float4 ex     = e4[q];
            dst[q] =
                make_float4(static_cast<float>(static_cast<std::int64_t>(lo.x)) * kScale + ex.x,
                            static_cast<float>(static_cast<std::int64_t>(lo.y)) * kScale + ex.y,
                            static_cast<float>(static_cast<std::int64_t>(hi.x)) * kScale + ex.z,
                            static_cast<float>(static_cast<std::int64_t>(hi.y)) * kScale + ex.w);
        }
    } else {
        for (std::size_t q = q_lo + threadIdx.x; q < q_hi; q += blockDim.x) {
            const ulonglong2 lo = f2[2 * q];
            const ulonglong2 hi = f2[2 * q + 1];
            dst[q] = make_float4(static_cast<float>(static_cast<std::int64_t>(lo.x)) * kScale,
                                 static_cast<float>(static_cast<std::int64_t>(lo.y)) * kScale,
                                 static_cast<float>(static_cast<std::int64_t>(hi.x)) * kScale,
                                 static_cast<float>(static_cast<std::int64_t>(hi.y)) * kScale);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile std::uint64_t*>(&hdr->up_flag[slot][rank][b][0]) = e;
        dev_epoch[1 + b]                                                            = e;
    }
}

__global__ void __launch_bounds__(kUpThreads)
    fast_reply_f32_kernel(std::uint8_t* __restrict__ host_base, std::size_t up_buf_offset,
                          std::size_t up_stride, const float* __restrict__ src, std::size_t count,
                          int rank, std::uint64_t* __restrict__ dev_epoch) {
    auto* hdr             = reinterpret_cast<FastHostHeader*>(host_base);
    const int b           = static_cast<int>(blockIdx.x);
    const std::uint64_t e = dev_epoch[1 + b] + 1ULL;
    const int slot        = static_cast<int>(e & 1ULL);

    if (e > 2ULL) {
        if (threadIdx.x == 0) {
            await_u64(
                reinterpret_cast<const volatile std::uint64_t*>(&hdr->collect_flag[slot][b][0]),
                e - 2ULL, "reply_f32/collect");
        }
        __syncthreads();
    }

    auto* dst =
        reinterpret_cast<float4*>(host_base + up_buf_offset +
                                  (static_cast<std::size_t>(slot) * FastDecodeExchange::kMaxRanks +
                                   static_cast<std::size_t>(rank)) *
                                      up_stride);
    const auto* s4          = reinterpret_cast<const float4*>(src);
    const std::size_t quads = count / 4U;
    const std::size_t q_lo  = (quads * static_cast<std::size_t>(b)) / FastDecodeExchange::kUpBlocks;
    const std::size_t q_hi =
        (quads * static_cast<std::size_t>(b + 1)) / FastDecodeExchange::kUpBlocks;
    for (std::size_t q = q_lo + threadIdx.x; q < q_hi; q += blockDim.x) { dst[q] = s4[q]; }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile std::uint64_t*>(&hdr->up_flag[slot][rank][b][0]) = e;
        dev_epoch[1 + b]                                                            = e;
    }
}

__global__ void __launch_bounds__(kUpThreads)
    fast_collect_add_f32_kernel(std::uint8_t* __restrict__ host_base, std::size_t up_buf_offset,
                                std::size_t up_stride, float* __restrict__ y, std::size_t count,
                                std::uint32_t active_peer_mask,
                                std::uint64_t* __restrict__ dev_epoch) {
    auto* hdr             = reinterpret_cast<FastHostHeader*>(host_base);
    const int b           = static_cast<int>(blockIdx.x);
    const std::uint64_t e = dev_epoch[1 + b] + 1ULL;
    const int slot        = static_cast<int>(e & 1ULL);

    const unsigned r_thr = threadIdx.x;
    if (r_thr >= 1U && r_thr < FastDecodeExchange::kMaxRanks &&
        ((active_peer_mask >> r_thr) & 1U) != 0U) {
        await_u64(reinterpret_cast<const volatile std::uint64_t*>(&hdr->up_flag[slot][r_thr][b][0]),
                  e, "collect_add");
        __threadfence_system();
    }
    __syncthreads();

    const uint4* sources[FastDecodeExchange::kMaxRanks];
    int n_src = 0;
#pragma unroll
    for (int r = 1; r < static_cast<int>(FastDecodeExchange::kMaxRanks); ++r) {
        if (((active_peer_mask >> r) & 1U) != 0U) {
            sources[n_src++] = reinterpret_cast<const uint4*>(
                host_base + up_buf_offset +
                (static_cast<std::size_t>(slot) * FastDecodeExchange::kMaxRanks +
                 static_cast<std::size_t>(r)) *
                    up_stride);
        }
    }

    auto* y4                = reinterpret_cast<float4*>(y);
    const std::size_t quads = count / 4U;
    const std::size_t q_lo  = (quads * static_cast<std::size_t>(b)) / FastDecodeExchange::kUpBlocks;
    const std::size_t q_hi =
        (quads * static_cast<std::size_t>(b + 1)) / FastDecodeExchange::kUpBlocks;

    for (std::size_t q = q_lo + threadIdx.x; q < q_hi; q += blockDim.x) {
        float4 acc = y4[q];
        for (int s = 0; s < n_src; ++s) {
            const uint4 raw = __ldcv(sources[s] + q);
            acc.x += __uint_as_float(raw.x);
            acc.y += __uint_as_float(raw.y);
            acc.z += __uint_as_float(raw.z);
            acc.w += __uint_as_float(raw.w);
        }
        y4[q] = acc;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile std::uint64_t*>(&hdr->collect_flag[slot][b][0]) = e;
        dev_epoch[1 + b]                                                           = e;
    }
}

void destroy_event(cudaEvent_t& ev) noexcept {
    if (ev != nullptr) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
    }
}

} // namespace

FastDecodeExchange::FastDecodeExchange(const DeviceContext& context, std::size_t max_down_bytes,
                                       std::size_t max_up_floats)
    : ranks_(context.size()), max_down_bytes_(round_up_bytes(max_down_bytes, kAlignBytes)),
      max_up_floats_(max_up_floats) {
    if (ranks_ < 2 || ranks_ > kMaxRanks) {
        throw std::invalid_argument("FastDecodeExchange: rank count must be 2..8");
    }
    if (max_down_bytes_ == 0 || max_up_floats_ == 0 || (max_up_floats_ % 4) != 0) {
        throw std::invalid_argument("FastDecodeExchange: invalid buffer dimensions");
    }
    down_buf_offset_ = round_up_bytes(sizeof(FastHostHeader), kAlignBytes);
    down_stride_     = max_down_bytes_;
    up_buf_offset_   = down_buf_offset_ + 2U * down_stride_;
    up_stride_       = round_up_bytes(max_up_floats_ * sizeof(float), kAlignBytes);
    const std::size_t total_host_bytes = up_buf_offset_ + 2U * kMaxRanks * up_stride_;

    CUDA_CHECK(
        cudaHostAlloc(&host_mem_, total_host_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    std::memset(host_mem_, 0, total_host_bytes);

    for (std::size_t r = 0; r < ranks_; ++r) {
        devices_[r] = context.rank(r).device;
        DeviceBinding bind(devices_[r]);
        CUDA_CHECK(cudaHostGetDevicePointer(&dev_mem_[r], host_mem_, 0));
        epochs_[r] = DeviceBuffer((1U + kUpBlocks) * sizeof(std::uint64_t));
        epochs_[r].fill(0);
        if (r == 0) {
            CUDA_CHECK(cudaEventCreateWithFlags(&fork_event_, cudaEventDisableTiming));
        } else {
            peer_down_[r] = DeviceBuffer(max_down_bytes_);
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events_[r], cudaEventDisableTiming));
        }
    }
}

FastDecodeExchange::~FastDecodeExchange() {
    for (std::size_t r = 0; r < ranks_; ++r) {
        DeviceBinding bind(devices_[r]);
        if (r == 0) {
            destroy_event(fork_event_);
        } else {
            destroy_event(join_events_[r]);
        }
    }
    if (host_mem_ != nullptr) {
        (void)cudaFreeHost(host_mem_);
        host_mem_ = nullptr;
    }
}

void* FastDecodeExchange::peer_down_buffer(std::size_t rank) const {
    if (rank == 0 || rank >= ranks_) {
        throw std::out_of_range("FastDecodeExchange: invalid peer rank");
    }
    return peer_down_[rank].p;
}

void FastDecodeExchange::begin_pass(cudaStream_t root_stream,
                                    std::span<const cudaStream_t> peer_streams,
                                    std::uint32_t active_peer_mask) {
    {
        DeviceBinding bind(devices_[0]);
        CUDA_CHECK(cudaEventRecord(fork_event_, root_stream));
    }
    for (std::size_t r = 1; r < ranks_; ++r) {
        if (((active_peer_mask >> r) & 1U) == 0U) { continue; }
        DeviceBinding bind(devices_[r]);
        CUDA_CHECK(cudaStreamWaitEvent(peer_streams[r], fork_event_, 0));
    }
}

void FastDecodeExchange::end_pass(cudaStream_t root_stream,
                                  std::span<const cudaStream_t> peer_streams,
                                  std::uint32_t active_peer_mask) {
    for (std::size_t r = 1; r < ranks_; ++r) {
        if (((active_peer_mask >> r) & 1U) == 0U) { continue; }
        DeviceBinding bind(devices_[r]);
        CUDA_CHECK(cudaEventRecord(join_events_[r], peer_streams[r]));
    }
    {
        DeviceBinding bind(devices_[0]);
        for (std::size_t r = 1; r < ranks_; ++r) {
            if (((active_peer_mask >> r) & 1U) == 0U) { continue; }
            CUDA_CHECK(cudaStreamWaitEvent(root_stream, join_events_[r], 0));
        }
    }
}

void FastDecodeExchange::send_down(std::span<const DownPiece> pieces,
                                   std::uint32_t active_peer_mask, cudaStream_t root_stream) {
    if (pieces.empty() || pieces.size() > kMaxDownPieces) {
        throw std::invalid_argument("FastDecodeExchange::send_down: invalid piece count");
    }
    SendDownArgs args{};
    args.piece_count      = static_cast<int>(pieces.size());
    args.active_peer_mask = active_peer_mask;
    args.host_base        = static_cast<std::uint8_t*>(dev_mem_[0]);
    args.down_buf_offset  = down_buf_offset_;
    args.down_stride      = down_stride_;
    args.dev_epoch        = static_cast<std::uint64_t*>(epochs_[0].p);
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].dst_offset + pieces[i].bytes > max_down_bytes_ ||
            (pieces[i].bytes % 4) != 0) {
            throw std::invalid_argument("FastDecodeExchange::send_down: piece out of range");
        }
        args.pieces[i] = pieces[i];
    }
    DeviceBinding bind(devices_[0]);
    fast_send_down_kernel<<<1, kDownThreads, 0, root_stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void* FastDecodeExchange::recv_down(std::size_t rank, std::size_t total_bytes,
                                    cudaStream_t peer_stream) {
    if (rank == 0 || rank >= ranks_ || total_bytes > max_down_bytes_ || (total_bytes % 4) != 0) {
        throw std::invalid_argument("FastDecodeExchange::recv_down: invalid arguments");
    }
    DeviceBinding bind(devices_[rank]);
    fast_recv_down_kernel<<<1, kDownThreads, 0, peer_stream>>>(
        static_cast<std::uint8_t*>(dev_mem_[rank]), down_buf_offset_, down_stride_,
        static_cast<std::uint8_t*>(peer_down_[rank].p), total_bytes, static_cast<int>(rank),
        static_cast<std::uint64_t*>(epochs_[rank].p));
    CUDA_CHECK(cudaGetLastError());
    return peer_down_[rank].p;
}

void FastDecodeExchange::reply_fixed_and_f32(std::size_t rank, const unsigned long long* fixed,
                                             const float* extra_f32, std::size_t count,
                                             cudaStream_t peer_stream) {
    if (rank == 0 || rank >= ranks_ || count > max_up_floats_ || (count % 4) != 0) {
        throw std::invalid_argument("FastDecodeExchange::reply_fixed_and_f32: invalid arguments");
    }
    DeviceBinding bind(devices_[rank]);
    fast_reply_fixed_kernel<<<kUpBlocks, kUpThreads, 0, peer_stream>>>(
        static_cast<std::uint8_t*>(dev_mem_[rank]), up_buf_offset_, up_stride_, fixed, extra_f32,
        count, static_cast<int>(rank), static_cast<std::uint64_t*>(epochs_[rank].p));
    CUDA_CHECK(cudaGetLastError());
}

void FastDecodeExchange::reply_f32(std::size_t rank, const float* src, std::size_t count,
                                   cudaStream_t peer_stream) {
    if (rank == 0 || rank >= ranks_ || count > max_up_floats_ || (count % 4) != 0) {
        throw std::invalid_argument("FastDecodeExchange::reply_f32: invalid arguments");
    }
    DeviceBinding bind(devices_[rank]);
    fast_reply_f32_kernel<<<kUpBlocks, kUpThreads, 0, peer_stream>>>(
        static_cast<std::uint8_t*>(dev_mem_[rank]), up_buf_offset_, up_stride_, src, count,
        static_cast<int>(rank), static_cast<std::uint64_t*>(epochs_[rank].p));
    CUDA_CHECK(cudaGetLastError());
}

void FastDecodeExchange::collect_add_f32(float* y, std::size_t count,
                                         std::uint32_t active_peer_mask, cudaStream_t root_stream) {
    if (count > max_up_floats_ || (count % 4) != 0) {
        throw std::invalid_argument("FastDecodeExchange::collect_add_f32: invalid count");
    }
    DeviceBinding bind(devices_[0]);
    fast_collect_add_f32_kernel<<<kUpBlocks, kUpThreads, 0, root_stream>>>(
        static_cast<std::uint8_t*>(dev_mem_[0]), up_buf_offset_, up_stride_, y, count,
        active_peer_mask, static_cast<std::uint64_t*>(epochs_[0].p));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
