// src/models/qwen4exp/kernels/qsa_select_entry.cuh - the entry points of qsa_select.cu's scorers and top-k: the
// reference, tensor-core, BF16, segmented and cluster launches and the device checks behind them.
#pragma once

#include "qsa_select_cluster.cuh"
#include "qsa_select_common.cuh"
#include "qsa_select_scores.cuh"
#include "qsa_select_seg.cuh"
#include "qsa_select_topk.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace basalt::kernels {

namespace {
int score_grid_ctas() {
    static std::atomic<int> grid_of[64];   // two CTAs per multiprocessor
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
    int gx = grid_of[dev].load(std::memory_order_acquire);
    if (gx == 0) {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        gx = 2 * (sms > 0 ? sms : 64);
        grid_of[dev].store(gx, std::memory_order_release);
    }
    return gx;
}
}  // namespace

void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool skip_identity, const uint8_t* pooled_fp8) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {   // Qwen4-MoE's indexer head: the wide kernel (qsa_select_wide.cu)
        qsa_block_scores_wide(pooled, pooled_stride, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks,
                              pooled_fp8);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 || pooled_stride < IDX_DIM) {
        basalt::log::error("basalt", "qsa_block_scores: unsupported indexer geometry or pooled row stride");
        core::end_engine(1);
    }
    // Captured decode has no host count of live blocks. Keep the grid bounded at every solo width and
    // read the extent from steps on device. A grid sized for max_blocks would launch work for unused KV.
    if (active_blocks <= 0 && nq <= kVerifySegMaxT) {
        const dim3 g((unsigned) score_grid_ctas());
        const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
        const auto go = [&](auto kernel, dim3 grid) {
            launch_pdl(kernel, grid, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pk, pooled_stride, dead, q_idx, steps,
                       (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        };
        if (nq == 1) {
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<1, 0, true>, g);
            else go(block_scores_rg_kernel<1, 0>, g);
        } else if (nq <= 2) {
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<2, 0, true>, g);
            else go(block_scores_rg_kernel<2, 0>, g);
        } else if (nq <= 4) {
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<4, 0, true>, g);
            else go(block_scores_rg_kernel<4, 0>, g);
        } else {   // rows of four queries side by side, the grid's CTAs split between them, reading the same key rows: each
                   // lane keeps four rows in flight
            const unsigned rows = (unsigned) ((nq + 3) / 4);
            const dim3 gg(g.x / rows > 0 ? g.x / rows : 1u, rows);
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<4, 4, true>, gg);
            else go(block_scores_rg_kernel<4, 4>, gg);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores rg: %s", cudaGetErrorString(e)); core::end_engine(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
    if (pooled_fp8 != nullptr)
        block_scores_kernel<true><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pk, pooled_stride, dead, q_idx,
                                                                                        steps, max_blocks, scores);
    else
        block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pk, pooled_stride, dead, q_idx, steps,
                                                                                  max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity, const uint8_t* pooled_fp8) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {
        qsa_block_scores_seg_wide(t, q_idx, steps, nq, max_blocks, s, scores, stream, pooled_fp8);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * 16 || t.n_rows < nq ||
        (reinterpret_cast<uintptr_t>(q_idx) & 15u) != 0) {
        basalt::log::error("basalt", "qsa_block_scores_seg: unsupported indexer geometry, row count or alignment");
        core::end_engine(1);
    }
    if (max_blocks <= 0) return;
    const unsigned gx = (unsigned) score_grid_ctas();
    for (int64_t off = 0; off < nq; off += kSegPlanMax) {
        QsaSegTable sub = t;
        sub.rows = t.rows + off;
        sub.n_rows = t.n_rows - (int) off;
        const int chunk = (int) (nq - off < kSegPlanMax ? nq - off : kSegPlanMax);
        if (pooled_fp8 != nullptr)
            launch_pdl(block_scores_seg_kernel<true>, dim3(gx), dim3(SEG_WARPS * 32), 0, (cudaStream_t) stream, sub,
                       q_idx + (size_t) off * IDX_HEADS * IDX_DIM, steps + (size_t) off * kStepCount, chunk, max_blocks,
                       scores + (size_t) off * max_blocks, skip_identity ? 1 : 0);
        else
            launch_pdl(block_scores_seg_kernel<false>, dim3(gx), dim3(SEG_WARPS * 32), 0, (cudaStream_t) stream, sub,
                       q_idx + (size_t) off * IDX_HEADS * IDX_DIM, steps + (size_t) off * kStepCount, chunk, max_blocks,
                       scores + (size_t) off * max_blocks, skip_identity ? 1 : 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

namespace {
// This card runs block_scores_tc_kernel: TF32 MMA needs a recent card (an older one keeps the warp kernel), and the
// kernel's shared memory is opted in per device (a layer split runs it on several).
bool tc_device_ok() {
    static std::atomic<int> cc_major[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int major = cc_major[dev].load(std::memory_order_acquire);
    if (major == 0) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc_major[dev].store(major, std::memory_order_release);
    }
    if (major < 8) return false;
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!attr[dev].load(std::memory_order_relaxed)) {
            // both instantiations opt in: the FP32 one and the E4M3-pooled one (--indexer-fp8), whichever launches
            const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
            if (cudaFuncSetAttribute(block_scores_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
                    cudaSuccess ||
                cudaFuncSetAttribute(block_scores_tc_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
                    cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            attr[dev].store(true, std::memory_order_release);
        }
    }
    return true;
}
}  // namespace

bool qsa_block_scores_tc(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         const uint8_t* pooled_fp8) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    if (!tc_device_ok()) return false;
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
    if (pooled_fp8 != nullptr)
        block_scores_tc_kernel<true><<<grid, 128, bytes, (cudaStream_t) stream>>>(pk, pooled_stride, q_idx, steps, nq,
                                                                                  max_blocks, reach, scores);
    else
        block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pk, pooled_stride, q_idx, steps, nq,
                                                                            max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_tc: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

bool qsa_block_scores_bf16_ready(const QsaShapes& s) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || !tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        // both instantiations opt in: the FP32 one and the E4M3-pooled one (--indexer-fp8), whichever launches
        if (cudaFuncSetAttribute(block_scores_bf16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess ||
            cudaFuncSetAttribute(block_scores_bf16_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           const uint8_t* pooled_fp8) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * BF_QT) return false;
    if (!tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        // both instantiations opt in: the FP32 one and the E4M3-pooled one (--indexer-fp8), whichever launches
        if (cudaFuncSetAttribute(block_scores_bf16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess ||
            cudaFuncSetAttribute(block_scores_bf16_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    // stripes of key stages per query tile: about four CTAs an SM over the call (NInfer's worker count)
    const int64_t tiles = (nq + BF_QT - 1) / BF_QT, stages = (reach + BF_NB - 1) / BF_NB;
    int64_t stripes = (4 * (int64_t) sms + tiles - 1) / tiles;
    if (stripes > stages / 8) stripes = stages / 8;   // at least eight stages a CTA: its queries' fragments amortized
    if (stripes < 1) stripes = 1;
    const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
    if (pooled_fp8 != nullptr)
        block_scores_bf16_kernel<true><<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (cudaStream_t) stream>>>(
            pk, pooled_stride, q_idx, steps, nq, max_blocks, reach, scores);
    else
        block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (cudaStream_t) stream>>>(
            pk, pooled_stride, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        const auto& p = core::progress();
        basalt::log::error("basalt", "qsa_block_scores_bf16: %s at %s (%lld), chunk %lld, queries %lld, blocks %lld/%lld",
                           cudaGetErrorString(e), p.where.load(), (long long) p.detail.load(), (long long) p.chunk.load(),
                           (long long) nq, (long long) reach, (long long) max_blocks);
        core::end_engine(1);
    }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

namespace {
struct ClusterCaps {
    int cap8 = 0;
    int cap4 = 0;
    int cap2 = 0;
    int max_cap() const {
        const int m = cap8 > cap4 ? cap8 : cap4;
        return m > cap2 ? m : cap2;
    }
};

enum class ClusterProbe { kOk, kUnsupported, kTransientError };

// Caller must ensure the target device is the current CUDA device.
template <int CL_N>
ClusterProbe query_active_clusters(int& out_cap) {
    out_cap = 0;
    cudaFuncAttributes fa{};
    const auto kern = block_topk_cluster_kernel<CL_N>;
    const cudaError_t ae = cudaFuncGetAttributes(&fa, kern);
    if (ae != cudaSuccess) {
        if (ae == cudaErrorNoKernelImageForDevice || ae == cudaErrorInvalidDeviceFunction) {
            (void) cudaGetLastError();
            return ClusterProbe::kUnsupported;
        }
        return ClusterProbe::kTransientError;
    }
    if (fa.ptxVersion < 90 || fa.binaryVersion < 90) return ClusterProbe::kUnsupported;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, 1, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int max_cl = 0;
    const cudaError_t oe = cudaOccupancyMaxActiveClusters(&max_cl, kern, &cfg);
    if (oe != cudaSuccess) {
        if (oe == cudaErrorInvalidClusterSize || oe == cudaErrorNotSupported) {
            (void) cudaGetLastError();
            return ClusterProbe::kUnsupported;
        }
        return ClusterProbe::kTransientError;
    }
    if (max_cl <= 0) return ClusterProbe::kUnsupported;
    out_cap = max_cl > 65535 ? 65535 : max_cl;
    return ClusterProbe::kOk;
}

// Per device (a layer split runs on several): packs state (bits 0..1: 0=uninit, 1=ok, 2=unsupported) and the
// one-wave cluster capacities for CL_N=8, 4, 2 (16 bits each). Needs thread-block clusters (major >= 9) AND code
// compiled for sm_90+ (a build with only older code JIT-compiles PTX whose copy of the kernel is a trap).
// Transient CUDA errors are never permanently cached; definitive results are published once via CAS.
ClusterCaps cluster_caps_for_device(int dev) {
    static std::atomic<uint64_t> packed[64];
    uint64_t v = packed[dev].load(std::memory_order_acquire);
    if ((v & 3ull) == 0ull) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return {};
        int c8 = 0, c4 = 0, c2 = 0;
        if (major >= 9) {
            const ClusterProbe p8 = query_active_clusters<8>(c8);
            const ClusterProbe p4 = query_active_clusters<4>(c4);
            const ClusterProbe p2 = query_active_clusters<2>(c2);
            if (p8 == ClusterProbe::kTransientError || p4 == ClusterProbe::kTransientError ||
                p2 == ClusterProbe::kTransientError)
                return {};
        }
        const uint64_t state = (c8 > 0 || c4 > 0 || c2 > 0) ? 1ull : 2ull;
        const uint64_t next = state | ((uint64_t) (uint16_t) c8 << 2) | ((uint64_t) (uint16_t) c4 << 18) |
                              ((uint64_t) (uint16_t) c2 << 34);
        uint64_t expected = 0ull;
        if (packed[dev].compare_exchange_strong(expected, next, std::memory_order_release, std::memory_order_acquire))
            v = next;
        else
            v = expected;
    }
    if ((v & 3ull) != 1ull) return {};
    return ClusterCaps{(int) ((v >> 2) & 0xffffu), (int) ((v >> 18) & 0xffffu), (int) ((v >> 34) & 0xffffu)};
}

// Pure reach- and occupancy-aware cluster size selection (0 = no eligible cluster).
int select_cluster_size(int64_t nq, int64_t max_blocks, ClusterCaps cc, int cluster_size, bool one_wave_only) {
    const bool ok8 = cc.cap8 > 0 && max_blocks <= cluster_max_blocks<8>();
    const bool ok4 = cc.cap4 > 0 && max_blocks <= cluster_max_blocks<4>();
    const bool ok2 = cc.cap2 > 0 && max_blocks <= cluster_max_blocks<2>();
    if (cluster_size != 0) {
        if (cluster_size == 8) return ok8 ? 8 : 0;
        if (cluster_size == 4) return ok4 ? 4 : 0;
        if (cluster_size == 2) return ok2 ? 2 : 0;
        return 0;
    }
    if (ok8 && nq <= cc.cap8) return 8;
    if (ok4 && nq <= cc.cap4) return 4;
    if (ok2 && nq <= cc.cap2) return 2;
    if (one_wave_only) return 0;
    return ok2 ? 2 : (ok4 ? 4 : (ok8 ? 8 : 0));
}

template <int CL_N>
bool launch_cluster_size(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         int32_t* ids, void* stream) {
    if (max_blocks > cluster_max_blocks<CL_N>()) return false;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (pdl_launch_wanted()) {   // a dependent of the scores kernel
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_cluster_kernel<CL_N>, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk cluster: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

bool topk_cluster_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int cluster_size, bool one_wave_only) {
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    const ClusterCaps cc = cluster_caps_for_device(dev);
    if (cc.max_cap() == 0) return false;
    const int pick = select_cluster_size(nq, max_blocks, cc, cluster_size, one_wave_only);
    if (pick == 8) return launch_cluster_size<8>(scores, steps, nq, max_blocks, cap, ids, stream);
    if (pick == 4) return launch_cluster_size<4>(scores, steps, nq, max_blocks, cap, ids, stream);
    if (pick == 2) return launch_cluster_size<2>(scores, steps, nq, max_blocks, cap, ids, stream);
    return false;
}
}  // namespace

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream, int cluster_size) {
    return topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream, cluster_size, false);
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else the same threads reading
    // them from memory; the same ids
    if (nq <= 0) return;
    // a thread-block cluster of 8, 4 or 2 CTAs per query while the call fits in one active wave on this card; the same ids
    if (topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream, 0, true)) return;
    const int64_t reach = max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    constexpr int64_t kWideMinBlocks = 4608;   // a prompt batch below ~18K cells is faster on the reference kernel
    if (reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    if (reach > fit)   // past the register kernel's reach
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

// ==== The selection watch (--diag-qsa-watch): see qsa_select.hpp.  The kernel re-reads what the
// scorer and the selection of the same call wrote - the scores row, the step counts, the ids - and derives
// the watched block's rank and the cut from them; it writes nothing but its own mapped pinned rows. ====
namespace {

constexpr int WATCH_ROWS = (int) kQsaWatchPrefillSlot + 1, WATCH_LAYERS = 64, WATCH_SLOTS = WATCH_ROWS * WATCH_LAYERS;

__device__ __forceinline__ float order_key_value(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__global__ void __launch_bounds__(TOPK_T) block_watch_kernel(const float* __restrict__ scores,
                                                             const int32_t* __restrict__ steps,
                                                             const int32_t* __restrict__ ids, int64_t max_blocks,
                                                             int64_t cap, int64_t watch, int64_t layer,
                                                             int64_t slot0, int64_t nrows,
                                                             QsaWatchOut* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    if (qi >= nrows) return;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const float* sc = scores + qi * max_blocks;
    const int32_t* row_ids = ids + qi * cap;
    __shared__ float s_watch;
    __shared__ unsigned s_cut;
    __shared__ int s_gt, s_eqlo, s_hit, s_nsel;
    if (t == 0) {
        s_watch = 0.0f;
        s_cut = 0xffffffffu;   // the order key of "nothing selected yet"
        s_gt = 0;
        s_eqlo = 0;
        s_hit = 0;
        s_nsel = 0;
    }
    __syncthreads();
    // the watched block's rank among the completed blocks [0, n_bid): its cells are the width-th through
    // width+3rd when 4*rank + ties fit the budget; the spare row n_bid (the tail cells' block) is not a rival
    if (watch >= 0 && watch < n_bid) {
        if (t == 0) s_watch = sc[watch];
        const unsigned wk = order_key(sc[watch]);
        int gt = 0, eqlo = 0;
        for (int64_t b = t; b < n_bid; b += TOPK_T) {
            if (b == watch) continue;
            const unsigned k = order_key(sc[b]);
            if (k > wk) ++gt;
            else if (k == wk && b < watch) ++eqlo;   // ties go to the lowest index: only lower ones rank ahead
        }
        atomicAdd(&s_gt, gt);
        atomicAdd(&s_eqlo, eqlo);
    }
    // the cut and the membership from the selection's own ids: the lowest full-block score among the selected
    // cells' blocks (the tail cells' block n_bid is the spare, never a full block)
    for (int64_t j = t; j < width; j += TOPK_T) {
        const int64_t cell = row_ids[j];
        const int64_t b = cell / R;
        if (b != n_bid) {
            atomicMin(&s_cut, order_key(sc[b]));
            if (b == watch) s_hit = 1;
            if (j == 0 || row_ids[j - 1] / R != b) atomicAdd(&s_nsel, 1);
        }
    }
    __syncthreads();
    if (t != 0) return;
    QsaWatchOut& o = out[slot0 + qi];
    o.watch_score = watch >= 0 && watch < n_bid ? s_watch : __uint_as_float(0x7fffffffu);
    o.cut_score = s_cut == 0xffffffffu ? __int_as_float(0x7f800000) : order_key_value(s_cut);
    o.rank = s_gt;
    o.tied_below = s_eqlo;
    o.sel_blocks = s_nsel;
    o.watch_sel = s_hit;
    o.n_bid = (int32_t) n_bid;
    o.n_kv = (int32_t) n_kv;
    o.width = (int32_t) width;
    o.pos = st[kStepPos];
    o.layer = (int32_t) layer;
    o.row = (int32_t) qi;
}

struct WatchState {
    QsaWatchOut* host = nullptr;   // mapped pinned: the device writes, the host reads after the window's sync
    QsaWatchOut* dev = nullptr;
    int64_t block = -1;
    bool tried = false;            // the allocation attempted once
    bool configured = false;       // qsa_watch_configure ran (a negative block keeps the watch off)
    bool said_refused = false;     // the too-wide window logged its refusal once
    bool refused = false;          // this window's decode range was refused; its flush must not re-log stale rows
    bool prefill_pending = false;  // the prompt path wrote slot kQsaWatchPrefillSlot; the next flush logs it once
    bool verbose = false;          // --diag-qsa-watch-scores: every row, not the last one per layer
};

WatchState& watch_state() {
    static WatchState w;
    return w;
}

}  // namespace

void qsa_watch_configure(int64_t block, bool verbose) {
    WatchState& w = watch_state();
    w.block = block;
    w.verbose = verbose;
    w.configured = true;
}

bool qsa_watch_on() {
    WatchState& w = watch_state();
    if (w.tried) return w.host != nullptr;
    w.tried = true;
    if (!w.configured || w.block < 0) return false;
    if (cudaHostAlloc((void**) &w.host, (size_t) WATCH_SLOTS * sizeof(QsaWatchOut),
                      cudaHostAllocMapped | (basalt::core::peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &w.dev, w.host, 0) != cudaSuccess) {
        basalt::log::error("basalt qsa watch", "the mapped watch rows failed: %s", cudaGetErrorString(cudaGetLastError()));
        w.host = nullptr;
        return false;
    }
    std::memset(w.host, 0, (size_t) WATCH_SLOTS * sizeof(QsaWatchOut));
    basalt::log::info("basalt qsa watch", "watching block %lld (cell %lld) of every qsa layer, rows %d, verbose %d",
                      (long long) w.block, (long long) (w.block * R), WATCH_ROWS, (int) w.verbose);
    return true;
}

int64_t qsa_watch_block() {
    WatchState& w = watch_state();
    return w.host != nullptr ? w.block : -1;
}

void qsa_block_watch(int64_t layer, int64_t slot0, const float* scores, const int32_t* steps, const int32_t* ids,
                     int64_t nq, int64_t max_blocks, int64_t cap, void* stream) {
    if (!qsa_watch_on()) return;
    WatchState& w = watch_state();
    const bool hits_prefill = slot0 < kQsaWatchPrefillSlot && slot0 + nq > kQsaWatchPrefillSlot;
    if (scores == nullptr || ids == nullptr || nq <= 0 || nq > WATCH_ROWS || layer < 0 || layer >= WATCH_LAYERS ||
        slot0 < 0 || slot0 + nq > WATCH_ROWS || hits_prefill) {
        w.refused = true;
        // the prompt path's slot sits inside the row file: a window that would reach it (or one wider than
        // the watch's rows) goes unwatched, and says so once
        if (hits_prefill && !w.said_refused) {
            w.said_refused = true;
            basalt::log::info("basalt qsa watch", "a window of %lld rows does not fit the watch's rows [0, %d): its windows go unwatched",
                              (long long) nq, (int) kQsaWatchPrefillSlot);
        }
        return;
    }
    block_watch_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, ids, max_blocks, cap,
                                                                            w.block, layer, slot0, nq,
                                                                            w.dev + (std::size_t) layer * WATCH_ROWS);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::log::error("basalt qsa watch", "layer %lld: %s", (long long) layer, cudaGetErrorString(e));
    else if (slot0 == kQsaWatchPrefillSlot) w.prefill_pending = true;
}

void qsa_watch_flush(int rows, const char* tag) {
    static unsigned long long windows = 0;
    WatchState& w = watch_state();
    if (!qsa_watch_on() || rows <= 0) return;
    ++windows;
    // the prompt path's last-row rows (slot kQsaWatchPrefillSlot of every layer) go out once, at the first
    // decode flush after the prompt: the first window's own rows overwrite only [0, rows)
    if (w.prefill_pending) {
        w.prefill_pending = false;
        for (int64_t l = 0; l < WATCH_LAYERS; ++l) {
            const QsaWatchOut& o = w.host[(std::size_t) l * WATCH_ROWS + kQsaWatchPrefillSlot];
            if (o.n_kv > 0)
                basalt::log::raw("basalt qsa watch: %s w0 prefill l%lld pos %d/%d rank %d tie %d of %d blocks, "
                                 "width %d cells, score %.6g cut %.6g, sel %d (%d blocks)\n",
                                 tag, (long long) l, o.pos, o.n_kv, o.rank, o.tied_below, o.n_bid, o.width,
                                 (double) o.watch_score, (double) o.cut_score, o.watch_sel, o.sel_blocks);
        }
    }
    if (w.refused) {   // this window's decode calls wrote nothing: its rows are the previous window's
        w.refused = false;
        return;
    }
    const int nrows = rows > (int) kQsaWatchPrefillSlot ? (int) kQsaWatchPrefillSlot : rows;
    for (int64_t l = 0; l < WATCH_LAYERS; ++l) {
        const QsaWatchOut* base = w.host + (std::size_t) l * WATCH_ROWS;
        const int last = nrows - 1;   // the call's last row: the position whose forward emits the next token
        for (int r = 0; r < nrows; ++r) {
            const QsaWatchOut& o = base[r];
            if (o.n_kv <= 0) break;   // a layer that wrote nothing (not a qsa layer, or a stale row past its call)
            if (!w.verbose && r != last) continue;
            basalt::log::raw("basalt qsa watch: %s w%llu l%lld r%d pos %d/%d rank %d tie %d of %d blocks, "
                             "width %d cells, score %.6g cut %.6g, sel %d (%d blocks)\n",
                             tag, windows, (long long) l, r, o.pos, o.n_kv, o.rank, o.tied_below, o.n_bid,
                             o.width, (double) o.watch_score, (double) o.cut_score, o.watch_sel, o.sel_blocks);
        }
    }
}



}  // namespace basalt::kernels
