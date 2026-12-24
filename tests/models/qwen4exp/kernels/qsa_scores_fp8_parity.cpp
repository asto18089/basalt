// tests/models/qwen4exp/kernels/qsa_scores_fp8_parity.cpp - the QSA indexer's E4M3 pooled keys (`--indexer-fp8`): the
// FP8 scorers (decode entry, generic, segment, BF16 MMA, TC 3xTF32, two-pass and wide) bitwise against the FP32
// readers over the decoded values and within the double-precision CPU bound, including keys in E4M3's subnormal range
// and the 32-row solo window across the selection threshold.
//   qsa_scores_fp8_parity
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "nvfp4_oracle.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
const k::QsaShapes S_ = k::qsa_real_shapes();
const int IQ = (int) S_.idx_n_head, ID = (int) S_.idx_dim, R = (int) S_.idx_block;
int g_fail = 0;
const int64_t MAXB = 32769;   // 131,076 cells
constexpr int solo_rows = k::kVerifySegMaxT;
}  // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> pooled((size_t) MAXB * ID), dead(ID);
    for (auto& x : pooled) x = nd(rng);
    for (auto& x : dead) x = nd(rng);
    float *d_pooled = dalloc<float>(pooled.size()), *d_dead = dalloc<float>(dead.size());
    up(d_pooled, pooled);
    up(d_dead, dead);
    float* d_q = dalloc<float>((size_t) solo_rows * IQ * ID);
    int32_t* d_steps = dalloc<int32_t>(solo_rows * k::kStepCount);
    float *d_a = dalloc<float>((size_t) solo_rows * MAXB), *d_b = dalloc<float>((size_t) solo_rows * MAXB);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    struct Case { const char* label; int nq; std::vector<int> nbid; std::vector<int> nkv; };
    std::vector<Case> cases = {
        {"1 row, 12.5k blocks, tail", 1, {12500}, {50003}},
        {"3 rows, tail and none", 3, {12500, 12501, 12501}, {50003, 50004, 50006}},
        {"8 rows, mixed lengths", 8, {16000, 100, 31, 32, 33, 8000, 12500, 1}, {64001, 401, 126, 129, 134, 32002, 50000, 4}},
        {"2 rows, n_bid 0 and 1", 2, {0, 1}, {1, 5}},
        {"5 rows, 63..65 blocks", 5, {63, 64, 65, 95, 96}, {253, 257, 261, 383, 386}},
        {"5 rows at 131K", 5, {32763, 32764, 32764, 32765, 32766}, {131055, 131057, 131058, 131063, 131066}},
        {"6 rows at 131K, tails", 6, {32760, 32761, 32762, 32763, 32764, 32765}, {131040, 131045, 131050, 131053, 131059, 131063}},
        {"7 rows at 131K and short", 7, {32766, 32766, 1000, 32767, 0, 32767, 32768}, {131064, 131065, 4001, 131068, 2, 131071, 131072}},
        {"8 rows at 131K", 8, {32761, 32762, 32763, 32764, 32765, 32766, 32767, 32768}, {131044, 131049, 131053, 131058, 131061, 131066, 131070, 131072}},
    };
    // Span the selection threshold at the 32-row solo width (upstream's wide-window case, in FP8 too).
    Case& wide = cases.emplace_back(Case{"wide, selection threshold", solo_rows, {}, {}});
    for (int i = 0; i < solo_rows; ++i) {
        const int cells = (int) S_.idx_top_k - solo_rows / 2 + i;
        wide.nkv.push_back(cells);
        wide.nbid.push_back(cells / R);
    }

    {   // --indexer-fp8: the pooled keys as plain E4M3 codes (kv4_e4m3_code, SATFINITE +-448 - not the NVFP4
        // per-16-scale format; one byte per pooled value, no scale).  The FP8 readers decode first
        // (qsa_pooled_row4<true>: kv4_e4m3_value per byte) and the arithmetic is untouched - so against an FP32
        // pool holding the decoded values both template instantiations must come out bit for bit the same, the
        // decode entry (rg kernel <NQ, true>) and the generic kernel (<true>) alike, and within the same double
        // bound of a CPU reference over the decoded values.  The tail `dead` key stays FP32 throughout.
        std::vector<uint8_t> pooled8((size_t) MAXB * ID);
        std::vector<float> recoded((size_t) MAXB * ID);
        for (size_t i = 0; i < pooled.size(); ++i) {
            const uint32_t cd = nvfp4::e4m3_magnitude_code(pooled[i]) | (std::signbit(pooled[i]) ? 0x80u : 0u);
            pooled8[i] = (uint8_t) cd;
            recoded[i] = (float) nvfp4::e4m3_value(cd);   // exact, and what the intrinsic decodes the byte back to
        }
        uint8_t* d_pooled8 = dalloc<uint8_t>(pooled8.size());
        float* d_recoded = dalloc<float>(recoded.size());
        float* d_c = dalloc<float>((size_t) solo_rows * MAXB);
        up(d_pooled8, pooled8);
        up(d_recoded, recoded);
        for (const Case& c : cases) {
            std::vector<float> q((size_t) c.nq * IQ * ID);
            for (auto& x : q) x = nd(rng);
            std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
            for (int i = 0; i < c.nq; ++i) {
                steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
                steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
                steps[i * k::kStepCount + k::kStepWidth] = c.nq == solo_rows ? (int) k::qsa_selection_width(c.nkv[i], S_) : 1;
            }
            up(d_q, q);
            up(d_steps, steps);
            const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
            ck(cudaMemset(d_a, 0, (size_t) c.nq * MAXB * 4), "z");
            ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
            ck(cudaMemset(d_c, 0, (size_t) c.nq * MAXB * 4), "z");
            k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_a, st, -1, true,
                                d_pooled8);   // the decode entry's FP8 instantiation (block_scores_rg_kernel<NQ, true>)
            k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_b, st, active, false,
                                d_pooled8);   // the generic kernel's FP8 instantiation
            k::qsa_block_scores(d_recoded, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_c, st, active, false);
            ck(cudaStreamSynchronize(st), "sync");
            const auto fp8_rg = down(d_a, (size_t) c.nq * MAXB), fp8 = down(d_b, (size_t) c.nq * MAXB),
                       fp32 = down(d_c, (size_t) c.nq * MAXB);
            const bool rg_same = std::memcmp(fp8_rg.data(), fp8.data(), fp8.size() * 4) == 0;
            const bool fp32_same = std::memcmp(fp8.data(), fp32.data(), fp32.size() * 4) == 0;
            double max_abs = 0, max_rel = 0;
            for (int i = 0; i < c.nq; ++i)
                for (int b = 0; b <= c.nbid[i]; ++b) {
                    const float* key = b == c.nbid[i] ? dead.data() : recoded.data() + (size_t) b * ID;
                    double sc = 0;
                    for (int h = 0; h < IQ; ++h) {
                        double d = 0;
                        for (int j = 0; j < ID; ++j) d += (double) key[j] * q[((size_t) i * IQ + h) * ID + j];
                        sc += d > 0 ? d : 0;
                    }
                    if (b == c.nbid[i] && c.nkv[i] % R != 0) sc += 1e9;
                    const double got = fp8[(size_t) i * MAXB + b];
                    max_abs = std::max(max_abs, std::fabs(got - sc));
                    max_rel = std::max(max_rel, std::fabs(got - sc) / std::max(1.0, std::fabs(sc)));
                }
            const bool ok = rg_same && fp32_same && max_rel < 1e-5;
            g_fail += !ok;
            std::printf("%-30s fp8 keys: decode entry vs generic %s, FP8 vs FP32 reader on the decoded values %s; "
                        "vs CPU double over the decoded rows: max |d| %.3g, max rel %.3g  %s\n", c.label,
                        rg_same ? "bitwise" : "DIFFERS", fp32_same ? "bitwise" : "DIFFERS", max_abs, max_rel,
                        ok ? "ok" : "FAIL");
        }
        cudaFree(d_c);
        cudaFree(d_pooled8);
        cudaFree(d_recoded);
    }

    {   // the other score readers over the same codes: the BF16 MMA scorer, the TC 3xTF32 scorer, the
        // two-pass scores' selection against the 3xTF32 row, and the 256-wide warp scorer.  These had no
        // fp8 coverage (the audit's gap): the bf16 reader rounds the decoded row and the query to bf16 and
        // accumulates in fp32, so it is exact only against a CPU reference over the bf16 operands (its
        // distance to the fp32 reader is the operand rounding, ~2^-8 relative - bounded loosely); the
        // 3xTF32 reader claims FP32-level accuracy, the existing double bound; the wide reader is the warp
        // arithmetic at another geometry, the same bound.  Three magnitudes: unit-RMS-like keys, keys in
        // E4M3's subnormal range (all |k| < 2^-6) and a mix of the two - the subnormal codes must decode
        // exactly and score as their decoded values everywhere.
        const int nq_cap = solo_rows;
        auto codes_of = [](const std::vector<float>& x) {
            std::vector<uint8_t> c(x.size());
            for (size_t i = 0; i < x.size(); ++i)
                c[i] = (uint8_t) (nvfp4::e4m3_magnitude_code(x[i]) | (std::signbit(x[i]) ? 0x80u : 0u));
            return c;
        };
        auto decoded_of = [](const std::vector<uint8_t>& c) {
            std::vector<float> x(c.size());
            for (size_t i = 0; i < c.size(); ++i) x[i] = nvfp4::e4m3_value(c[i]);
            return x;
        };
        const float scales[3] = {1.0f, 0x1p-7f, 0x1p-5f};   // normal, subnormal (|k| < 2^-6), mixed
        const char* scale_names[3] = {"unit", "sub", "mix"};
        struct Reader { const char* name; bool ran; };
        Reader readers[3] = {{"bf16", false}, {"3xtf32", false}, {"wide", false}};
        int cc_major = 0;
        ck(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0), "cc");
        const bool tc_card = cc_major >= 8;
        const bool bf_ready = k::qsa_block_scores_bf16_ready(S_);
        const bool tc_expected = tc_card && ID == 128;
        for (int sc_i = 0; sc_i < 3; ++sc_i) {
            std::vector<float> pooled_s(pooled.size());
            for (size_t i = 0; i < pooled.size(); ++i) pooled_s[i] = pooled[i] * scales[sc_i];
            const auto codes = codes_of(pooled_s);
            const auto recoded = decoded_of(codes);
            uint8_t* d_pc = dalloc<uint8_t>(codes.size());
            float* d_pr = dalloc<float>(recoded.size());
            up(d_pc, codes);
            up(d_pr, recoded);
            for (const Case& c : cases) {
                std::vector<float> q((size_t) c.nq * IQ * ID);
                for (auto& x : q) x = nd(rng);
                std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
                for (int i = 0; i < c.nq; ++i) {
                    steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
                    steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
                    steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(c.nkv[i], S_);
                }
                up(d_q, q);
                up(d_steps, steps);
                const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
                float* d_fp8 = dalloc<float>((size_t) c.nq * MAXB);      // the reader under test
                float* d_f32 = dalloc<float>((size_t) c.nq * MAXB);      // the fp32 reader on the decoded rows
                float* d_tc = dalloc<float>((size_t) c.nq * MAXB);       // the 3xTF32 reader (the two-pass reference row)
                k::qsa_block_scores(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_f32, st, active, false);
                const bool bf_ok = bf_ready && k::qsa_block_scores_bf16(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq,
                                                                        MAXB, S_, d_fp8, st, active, d_pc);
                if (sc_i == 0) readers[0].ran = readers[0].ran || bf_ready;
                bool tc_ok = false;
                if (tc_expected)
                    tc_ok = k::qsa_block_scores_tc(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_tc,
                                                   st, active, d_pc);
                if (sc_i == 0) readers[1].ran = readers[1].ran || tc_expected;
                ck(cudaStreamSynchronize(st), "sync");
                const auto bf = down(d_fp8, (size_t) c.nq * MAXB), f32 = down(d_f32, (size_t) c.nq * MAXB),
                           tc = down(d_tc, (size_t) c.nq * MAXB);
                // the CPU references, in double: the bf16 reader's own operands (keys and queries rounded
                // to bf16), and the decoded rows the fp32-level readers must score as written
                std::vector<float> qb(q);
                for (auto& x : qb) x = k::f32_from_bf16(k::bf16_from_f32(x));
                double bf_dev = 0, bf_far = 0, tc_dev = 0;
                for (int i = 0; i < c.nq; ++i)
                    for (int b = 0; b <= c.nbid[i]; ++b) {
                        const bool tail = b == c.nbid[i];
                        const float* key = tail ? dead.data() : recoded.data() + (size_t) b * ID;
                        double sc = 0, scb = 0;
                        for (int h = 0; h < IQ; ++h) {
                            double d = 0, db = 0;
                            for (int j = 0; j < ID; ++j) {
                                const float kv = key[j];
                                d += (double) kv * q[((size_t) i * IQ + h) * ID + j];
                                db += (double) (tail ? kv : k::f32_from_bf16(k::bf16_from_f32(kv))) *
                                      (double) qb[((size_t) i * IQ + h) * ID + j];
                            }
                            sc += d > 0 ? d : 0;
                            scb += db > 0 ? db : 0;
                        }
                        if (tail && c.nkv[i] % R != 0) sc += 1e9;
                        const double denom = std::max(1.0, std::fabs(sc));
                        if (bf_ok && !tail) {
                            bf_dev = std::max(bf_dev, std::fabs((double) bf[(size_t) i * MAXB + b] - scb) / denom);
                            bf_far = std::max(bf_far, std::fabs((double) bf[(size_t) i * MAXB + b] - sc) / denom);
                        }
                        if (tc_ok)
                            tc_dev = std::max(tc_dev, std::fabs((double) tc[(size_t) i * MAXB + b] - sc) / denom);
                    }
                // the bf16 reader's tail block is the fp32 warp kernel's arithmetic: bitwise the fp32
                // reader's tail on the same rows
                bool bf_tail = true;
                if (bf_ok)
                    for (int i = 0; i < c.nq; ++i)
                        bf_tail = bf_tail && std::memcmp(bf.data() + (size_t) i * MAXB + c.nbid[i],
                                                         f32.data() + (size_t) i * MAXB + c.nbid[i], 4) == 0;
                // the fence on the fp32 reference is loose on purpose: a head whose dot sits near zero flips
                // to the other relu side under the operand rounding and moves the score by a whole head's
                // dot, so a percent-level fence would assert luck, not arithmetic
                const bool bf_pass = !bf_ready || (bf_ok && bf_dev < 2e-4 && bf_far < 0.15 && bf_tail);
                const bool tc_pass = !tc_expected || (tc_ok && tc_dev < 5e-5);
                g_fail += !bf_pass + !tc_pass;
                std::printf("%-30s keys %-4s: bf16 vs cpu(bf16 operands) %.3g, vs cpu(fp32) %.3g, tail %s; "
                            "3xtf32 vs cpu %.3g  %s\n", c.label, scale_names[sc_i], bf_dev, bf_far,
                            bf_tail ? "bitwise" : "DIFFERS", tc_dev,
                            bf_pass && tc_pass ? "ok" : "FAIL");
                // the two-pass scores: the selection they give qsa_block_topk must be the 3xTF32 row's
                if (tc_ok && active >= k::two_pass::kMinBlocks) {
                    static char* d_scratch = nullptr;
                    static uint64_t scratch_bytes = 0;
                    if (d_scratch == nullptr) {
                        scratch_bytes = k::qsa_two_pass_scratch_bytes(nq_cap, MAXB);
                        d_scratch = dalloc<char>(scratch_bytes);
                    }
                    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_);
                    float* d_tp = dalloc<float>((size_t) c.nq * MAXB);
                    int32_t *d_ids_tp = dalloc<int32_t>((size_t) c.nq * cap), *d_ids_tc = dalloc<int32_t>((size_t) c.nq * cap);
                    const bool keys_ok = k::qsa_two_pass_keys(d_pr, (int64_t) ID, active - 1, nq_cap, MAXB, d_scratch,
                                                              scratch_bytes, st, d_pc);
                    const bool tp_ok = keys_ok &&
                                       k::qsa_block_scores_two_pass(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq,
                                                                    nq_cap, MAXB, S_, d_tp, d_scratch,
                                                                    scratch_bytes, st, active, d_pc);
                    if (tp_ok) {
                        k::qsa_block_topk((const float*) d_tp, d_steps, c.nq, MAXB, cap, S_, d_ids_tp, st);
                        k::qsa_block_topk(d_tc, d_steps, c.nq, MAXB, cap, S_, d_ids_tc, st);
                        ck(cudaStreamSynchronize(st), "sync");
                        const auto ids_tp = down(d_ids_tp, (size_t) c.nq * cap), ids_tc = down(d_ids_tc, (size_t) c.nq * cap);
                        long long same = 0, tot = 0;
                        for (int i = 0; i < c.nq; ++i) {
                            const int w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
                            ++tot;
                            same += std::equal(ids_tp.begin() + (size_t) i * cap, ids_tp.begin() + (size_t) i * cap + w,
                                               ids_tc.begin() + (size_t) i * cap);
                        }
                        g_fail += same != tot;
                        std::printf("%-30s keys %-4s: two-pass selection %lld / %lld rows the 3xtf32 row's  %s\n",
                                    c.label, scale_names[sc_i], same, tot, same == tot ? "ok" : "FAIL");
                    } else {
                        g_fail += 1;
                        std::printf("%-30s keys %-4s: two-pass declined to run  FAIL\n", c.label, scale_names[sc_i]);
                    }
                    cudaFree(d_tp);
                    cudaFree(d_ids_tp);
                    cudaFree(d_ids_tc);
                }
                cudaFree(d_fp8);
                cudaFree(d_f32);
                cudaFree(d_tc);
            }
            cudaFree(d_pc);
            cudaFree(d_pr);
        }
        // the 256-wide warp scorer (Qwen4-MoE's geometry): the same scores at idx_dim 256, fp8 rows and fp32
        // rows, vs the CPU double over the decoded rows
        {
            k::QsaShapes sw = S_;
            sw.idx_dim = 256;
            const int W = 256;
            const int64_t mbw = 8192;   // blocks: the wide kernel is per-(query, block); 8k blocks keep this quick
            std::vector<float> pooled_w((size_t) mbw * W), dead_w(W);
            for (auto& x : pooled_w) x = nd(rng) * 0x1p-5f;   // the mixed magnitude: normals and subnormals
            for (auto& x : dead_w) x = nd(rng);
            const auto codes_w = codes_of(pooled_w);
            const auto recoded_w = decoded_of(codes_w);
            float* d_pw = dalloc<float>(pooled_w.size());
            float* d_rw = dalloc<float>(recoded_w.size());
            uint8_t* d_cw = dalloc<uint8_t>(codes_w.size());
            float* d_dw = dalloc<float>(dead_w.size());
            up(d_pw, pooled_w);
            up(d_rw, recoded_w);
            up(d_cw, codes_w);
            up(d_dw, dead_w);
            for (int fp8_rows = 0; fp8_rows < 2; ++fp8_rows) {
                const int nq = 3;
                std::vector<float> qw((size_t) nq * 4 * W);
                for (auto& x : qw) x = nd(rng);
                std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
                const int nkv[3] = {32701, 32702, 32705};
                for (int i = 0; i < nq; ++i) {
                    steps[i * k::kStepCount + k::kStepNKv] = nkv[i];
                    steps[i * k::kStepCount + k::kStepNBid] = nkv[i] / R;
                    steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(nkv[i], sw);
                }
                float* d_qw = dalloc<float>(qw.size());
                up(d_qw, qw);   // the wide reader reads 4 * 256 floats a row: its own buffer, not d_q
                up(d_steps, steps);
                float* d_out = dalloc<float>((size_t) nq * mbw);
                k::qsa_block_scores_wide(fp8_rows ? (const float*) d_cw : d_pw, (int64_t) W, d_dw, d_qw, d_steps,
                                         nq, mbw, sw, d_out, st, nkv[nq - 1] / R + 1, fp8_rows ? d_cw : nullptr);
                ck(cudaStreamSynchronize(st), "sync");
                const auto got = down(d_out, (size_t) nq * mbw);
                double dev = 0;
                const auto& keys = fp8_rows ? recoded_w : pooled_w;   // what the reader's rows actually hold
                for (int i = 0; i < nq; ++i)
                    for (int b = 0; b <= nkv[i] / R; ++b) {
                        const float* key = b == nkv[i] / R ? dead_w.data() : keys.data() + (size_t) b * W;
                        double sc = 0;
                        for (int h = 0; h < 4; ++h) {
                            double d = 0;
                            for (int j = 0; j < W; ++j) d += (double) key[j] * qw[((size_t) i * 4 + h) * W + j];
                            sc += d > 0 ? d : 0;
                        }
                        if (b == nkv[i] / R && nkv[i] % R != 0) sc += 1e9;
                        dev = std::max(dev, std::fabs((double) got[(size_t) i * mbw + b] - sc) /
                                                std::max(1.0, std::fabs(sc)));
                    }
                readers[2].ran = true;
                g_fail += dev >= 1e-5;
                std::printf("%-30s wide %-4s rows vs cpu double: %.3g  %s\n", "3 rows at 32k blocks",
                            fp8_rows ? "fp8" : "fp32", dev, dev < 1e-5 ? "ok" : "FAIL");
                cudaFree(d_out);
                cudaFree(d_qw);
            }
            cudaFree(d_pw);
            cudaFree(d_rw);
            cudaFree(d_cw);
            cudaFree(d_dw);
        }
        for (const Reader& r : readers) {
            if (!r.ran) std::printf("%-30s reader did not run on this card  %s\n", r.name, "SKIP");
        }
    }


    {   // FP8 segment scorer: one slot of 8 queries (score_seg_run<8, true>) over interleaved byte rows
        constexpr int nq = 8;
        const int64_t ps2 = 2 * (int64_t) ID;
        std::vector<uint8_t> p8s((size_t) MAXB * ps2, 0);
        for (int64_t r = 0; r < MAXB; ++r)
            for (int d = 0; d < ID; ++d) {
                const float v = pooled[(size_t) (r * ID + d)];
                p8s[(size_t) (r * ps2 + d)] = (uint8_t) (nvfp4::e4m3_magnitude_code(v) | (std::signbit(v) ? 0x80u : 0u));
            }
        uint8_t* d_p8s = dalloc<uint8_t>(p8s.size());
        up(d_p8s, p8s);
        k::QsaSegSlot slot;
        slot.pooled = d_pooled;
        slot.pooled_fp8 = d_p8s;
        slot.dead = d_dead;
        slot.pooled_stride = (int32_t) ps2;
        slot.max_cells = (int32_t) (MAXB * R);
        k::QsaSegSlot* d_slot = dalloc<k::QsaSegSlot>(1);
        ck(cudaMemcpy(d_slot, &slot, sizeof slot, cudaMemcpyHostToDevice), "seg slot");
        std::vector<k::QsaSeg> rows(nq);
        for (int i = 0; i < nq; ++i) rows[(size_t) i] = {0, 0, nq, 0};
        k::QsaSeg* d_rows = dalloc<k::QsaSeg>(nq);
        up(d_rows, rows);
        const k::QsaSegTable tab{d_slot, d_rows, d_rows, nq, 1};
        const int nkv_s[nq] = {31, 32, 33, 511, 512, 513, 50003, 50004};
        std::vector<float> qs((size_t) nq * IQ * ID);
        for (auto& x : qs) x = nd(rng);
        std::vector<int32_t> sts((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) {
            sts[(size_t) i * k::kStepCount + k::kStepNKv] = nkv_s[i];
            sts[(size_t) i * k::kStepCount + k::kStepNBid] = nkv_s[i] / R;
            sts[(size_t) i * k::kStepCount + k::kStepWidth] = 1;
        }
        up(d_q, qs);
        up(d_steps, sts);
        ck(cudaMemset(d_a, 0, (size_t) nq * MAXB * 4), "z");
        k::qsa_block_scores_seg(tab, d_q, d_steps, nq, MAXB, S_, d_a, st, true, d_p8s);
        ck(cudaStreamSynchronize(st), "seg fp8 sync");
        const auto got = down(d_a, (size_t) nq * MAXB);
        bool same = true;
        for (int i = 0; i < nq; ++i) {
            ck(cudaMemset(d_b, 0, (size_t) MAXB * 4), "z");
            k::qsa_block_scores(d_pooled, ps2, d_dead, d_q + (size_t) i * IQ * ID,
                                d_steps + (size_t) i * k::kStepCount, 1, MAXB, S_, d_b, st, nkv_s[i] / R + 1,
                                false, d_p8s);
            ck(cudaStreamSynchronize(st), "seg fp8 ref sync");
            const auto ref = down(d_b, (size_t) MAXB);
            same = same && std::memcmp(got.data() + (size_t) i * MAXB, ref.data(), (size_t) MAXB * 4) == 0;
        }
        g_fail += !same;
        std::printf("%-30s segment fp8 (8 rows, interleaved byte stride): %s  %s\n", "NQ=8 FP8 instantiation",
                    same ? "bitwise" : "DIFFERS", same ? "ok" : "FAIL");
        cudaFree(d_slot);
        cudaFree(d_rows);
        cudaFree(d_p8s);
    }

    std::printf("qsa_scores_fp8_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
