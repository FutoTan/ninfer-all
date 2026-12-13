#pragma once

#include "core/device.h"
#include "core/device_buffer.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {

// Low-latency mapped-host broadcast + reduce exchange for multi-GPU decode steps (t <= 8) on
// non-P2P (e.g. DMA-FQ) hosts. Synchronizes strictly via device-side monotonic 64-bit epochs and
// mapped pinned host flags, so an entire multi-layer pass captures into ONE CUDA graph with a
// single fork event at pass start and a single join event at pass end.
class FastDecodeExchange {
public:
    static constexpr std::size_t kMaxRanks      = 8;
    static constexpr std::size_t kMaxDownPieces = 4;
    static constexpr int kUpBlocks              = 2;

    struct DownPiece {
        const void* src        = nullptr;
        std::size_t dst_offset = 0; // 16-byte aligned offset inside peer's down buffer
        std::size_t bytes      = 0; // multiple of 4
    };

    FastDecodeExchange(const DeviceContext& context, std::size_t max_down_bytes,
                       std::size_t max_up_floats);
    ~FastDecodeExchange();

    FastDecodeExchange(const FastDecodeExchange&)            = delete;
    FastDecodeExchange& operator=(const FastDecodeExchange&) = delete;

    [[nodiscard]] std::size_t ranks() const noexcept { return ranks_; }
    [[nodiscard]] void* peer_down_buffer(std::size_t rank) const;

    // Fork peer streams from root_stream once at pass start, and join them once at pass end.
    void begin_pass(cudaStream_t root_stream, std::span<const cudaStream_t> peer_streams,
                    std::uint32_t active_peer_mask);
    void end_pass(cudaStream_t root_stream, std::span<const cudaStream_t> peer_streams,
                  std::uint32_t active_peer_mask);

    // Rank 0: pack up to 4 device buffers directly into mapped host down slot & publish epoch.
    void send_down(std::span<const DownPiece> pieces, std::uint32_t active_peer_mask,
                   cudaStream_t root_stream);

    // Peer rank r (> 0): wait for down epoch, copy `total_bytes` into peer's device down buffer,
    // and signal drained. Returns peer's device down buffer pointer.
    void* recv_down(std::size_t rank, std::size_t total_bytes, cudaStream_t peer_stream);

    // Peer rank r (> 0): convert `count` fixed-point uint64 values (scale 2^-32) + optional FP32
    // addend (`extra_f32`, may be nullptr) to FP32 directly into mapped host up slot & publish.
    void reply_fixed_and_f32(std::size_t rank, const unsigned long long* fixed,
                             const float* extra_f32, std::size_t count, cudaStream_t peer_stream);

    // Peer rank r (> 0): publish `count` FP32 values directly into mapped host up slot.
    void reply_f32(std::size_t rank, const float* src, std::size_t count, cudaStream_t peer_stream);

    // Rank 0: wait for all peers in `active_peer_mask`, read their FP32 replies via __ldcv, and
    // add them directly into `y` (`y[i] += sum_{r} up[r][i]`).
    void collect_add_f32(float* y, std::size_t count, std::uint32_t active_peer_mask,
                         cudaStream_t root_stream);

private:
    std::size_t ranks_           = 0;
    std::size_t max_down_bytes_  = 0;
    std::size_t max_up_floats_   = 0;
    std::size_t down_buf_offset_ = 0;
    std::size_t down_stride_     = 0;
    std::size_t up_buf_offset_   = 0;
    std::size_t up_stride_       = 0;
    std::array<int, kMaxRanks> devices_{};
    void* host_mem_              = nullptr;
    std::array<void*, kMaxRanks> dev_mem_{};
    cudaEvent_t fork_event_      = nullptr;
    std::array<cudaEvent_t, kMaxRanks> join_events_{};

    // Per-rank device-side monotonic 64-bit epoch counters:
    // [0]: down epoch (1 block)
    // [1..kUpBlocks]: up epochs (1 per block, no cross-block sync needed)
    std::array<DeviceBuffer, kMaxRanks> epochs_;
    std::array<DeviceBuffer, kMaxRanks> peer_down_;
};

} // namespace ninfer
