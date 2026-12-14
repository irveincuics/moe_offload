#pragma once
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace moe_exp1 {
constexpr unsigned raw=9441280, blocks=raw/64, tags=blocks/4, count=6144, prefix=102400;
constexpr unsigned align(unsigned n) { return (n+4095)&~4095u; }
struct record { char magic[4]; uint32_t bytes, compressed, nblocks; uint8_t lut[16]; };
struct index { uint64_t offset; uint32_t aligned, compressed; };
struct directory { char magic[8]; uint32_t layers, experts, bytes, alignment; index entries[count]; };
static_assert(sizeof(record)==32 && sizeof(index)==16 && sizeof(directory)<=prefix,"EXP1 layout");

inline bool valid(const directory & d, uint64_t bytes) {
    if (memcmp(d.magic,"MOEEXP1",8)||d.layers!=48||d.experts!=128||d.bytes!=raw||d.alignment!=4096) return false;
    uint64_t pos=prefix;
    for (auto e:d.entries) {
        if (e.offset!=pos || e.compressed<32+tags+raw/2+blocks*12 || e.compressed>32+tags+raw || e.aligned!=align(e.compressed)) return false;
        pos+=e.aligned;
    }
    return pos==bytes;
}

#ifdef __aarch64__
static inline void store_bf16_32(uint8x16_t e0, uint8x16_t e1, const uint8_t * sm, uint16_t * out) {
    const uint8x16_t mask80 = vdupq_n_u8(0x80);
    const uint8x16_t mask7f = vdupq_n_u8(0x7f);
    uint8x16_t s0 = vld1q_u8(sm);
    uint8x16_t s1 = vld1q_u8(sm + 16);
    uint8x16_t sg0 = vandq_u8(s0, mask80), mn0 = vandq_u8(s0, mask7f);
    uint8x16_t sg1 = vandq_u8(s1, mask80), mn1 = vandq_u8(s1, mask7f);
    vst1q_u16(out,      vorrq_u16(vshll_n_u8(vget_low_u8(e0), 7),  vorrq_u16(vshll_n_u8(vget_low_u8(sg0), 8),  vmovl_u8(vget_low_u8(mn0)))));
    vst1q_u16(out + 8,  vorrq_u16(vshll_high_n_u8(e0, 7),          vorrq_u16(vshll_high_n_u8(sg0, 8),          vmovl_high_u8(mn0))));
    vst1q_u16(out + 16, vorrq_u16(vshll_n_u8(vget_low_u8(e1), 7),  vorrq_u16(vshll_n_u8(vget_low_u8(sg1), 8),  vmovl_u8(vget_low_u8(mn1)))));
    vst1q_u16(out + 24, vorrq_u16(vshll_high_n_u8(e1, 7),          vorrq_u16(vshll_high_n_u8(sg1, 8),          vmovl_high_u8(mn1))));
}
#endif

inline void decode_range(const uint8_t * tag, const uint8_t * sm, const uint8_t * p,
                         uint16_t * out, const uint8_t lut_bytes[16],
                         unsigned b_begin, unsigned b_end) {
#ifdef __aarch64__
    const uint8x16_t lut = vld1q_u8(lut_bytes);
    const uint8x16_t mask7 = vdupq_n_u8(7);
    const uint8x16_t mask15 = vdupq_n_u8(15);
    static constexpr uint8_t lo0_arr[16] = {0,0,0,1,1,1,2,2, 3,3,3,4,4,4,5,5};
    static constexpr uint8_t hi0_arr[16] = {1,1,1,2,2,2,3,3, 4,4,4,5,5,5,6,6};
    static constexpr uint8_t lo1_arr[16] = {6,6,6,7,7,7,8,8, 9,9,9,10,10,10,11,11};
    static constexpr uint8_t hi1_arr[16] = {7,7,7,8,8,8,9,9, 10,10,10,11,11,11,12,12};
    static constexpr int8_t  sh_lo_arr[16] = {0,-3,-6,-1,-4,-7,-2,-5, 0,-3,-6,-1,-4,-7,-2,-5};
    static constexpr int8_t  sh_hi_arr[16] = {8,5,2,7,4,1,6,3, 8,5,2,7,4,1,6,3};
    const uint8x16_t idx_lo0 = vld1q_u8(lo0_arr);
    const uint8x16_t idx_hi0 = vld1q_u8(hi0_arr);
    const uint8x16_t idx_lo1 = vld1q_u8(lo1_arr);
    const uint8x16_t idx_hi1 = vld1q_u8(hi1_arr);
    const int8x16_t  sh_lo   = vld1q_s8(sh_lo_arr);
    const int8x16_t  sh_hi   = vld1q_s8(sh_hi_arr);
#endif
    sm  += size_t(b_begin) * 32;
    out += size_t(b_begin) * 32;
    for (unsigned b = b_begin; b < b_end; ++b) {
        const unsigned t = (tag[b >> 2] >> ((b & 3) * 2)) & 3;
#ifdef __aarch64__
        if (t == 0) {
            const uint8x16_t raw16 = vld1q_u8(p);
            const uint8x16_t q0 = vandq_u8(vorrq_u8(
                vshlq_u8(vqtbl1q_u8(raw16, idx_lo0), sh_lo),
                vshlq_u8(vqtbl1q_u8(raw16, idx_hi0), sh_hi)), mask7);
            const uint8x16_t q1 = vandq_u8(vorrq_u8(
                vshlq_u8(vqtbl1q_u8(raw16, idx_lo1), sh_lo),
                vshlq_u8(vqtbl1q_u8(raw16, idx_hi1), sh_hi)), mask7);
            store_bf16_32(vqtbl1q_u8(lut, q0), vqtbl1q_u8(lut, q1), sm, out);
            p += 12;
        } else if (t == 1) {
            const uint8x16_t raw16 = vld1q_u8(p);
            const uint8x16_t lo = vandq_u8(raw16, mask15);
            const uint8x16_t hi = vshrq_n_u8(raw16, 4);
            store_bf16_32(vqtbl1q_u8(lut, vzip1q_u8(lo, hi)), vqtbl1q_u8(lut, vzip2q_u8(lo, hi)), sm, out);
            p += 16;
        } else {
            store_bf16_32(vld1q_u8(p), vld1q_u8(p + 16), sm, out);
            p += 32;
        }
#else
        const unsigned n = t == 0 ? 12 : (t == 1 ? 16 : 32);
        for (unsigned k = 0; k < 32; ++k) {
            unsigned e = p[k * (t == 2)];
            if (t == 0) { uint32_t z = 0; memcpy(&z, p + 3 * (k / 8), 3); e = lut_bytes[(z >> (3 * (k % 8))) & 7]; }
            else if (t == 1) { e = lut_bytes[(p[k / 2] >> (4 * (k % 2))) & 15]; }
            out[k] = ((sm[k] & 128) << 8) | (e << 7) | (sm[k] & 127);
        }
        p += n;
#endif
        sm += 32;
        out += 32;
    }
}

struct parallel_decoder {
    static constexpr int N_HELPERS = 3;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> busy{false};
    bool stop = false;
    const uint8_t * j_tag = nullptr;
    const uint8_t * j_sm = nullptr;
    const uint8_t * j_p[4] = {};
    uint16_t * j_out = nullptr;
    uint8_t j_lut[16] = {};
    unsigned j_b[5] = {0, blocks/4, blocks/2, 3*blocks/4, blocks};
    std::thread helpers[N_HELPERS];

    parallel_decoder() {
        for (int i = 0; i < N_HELPERS; ++i) {
            helpers[i] = std::thread([this, i] {
                uint64_t seen = 0;
                for (;;) {
                    uint64_t cur = gen.load(std::memory_order_acquire);
                    if (cur == seen) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || gen.load(std::memory_order_acquire) != seen; });
                        if (stop) return;
                        cur = gen.load(std::memory_order_acquire);
                    }
                    seen = cur;
                    const int q = i + 1;
                    decode_range(j_tag, j_sm, j_p[q], j_out, j_lut, j_b[q], j_b[q + 1]);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~parallel_decoder() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        for (auto & t : helpers) { if (t.joinable()) t.join(); }
    }

    bool try_decode(const uint8_t * tag, const uint8_t * sm, const uint8_t * p_base,
                    uint32_t exp_bytes, uint16_t * out, const uint8_t lut_bytes[16]) {
        bool expected = false;
        if (!busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
            return false;
        }
        // Fast scan of 36,880 tag bytes (4 blocks per byte) to find exact quarter offsets.
        static uint8_t len_lut[256];
        static bool lut_ready = [] {
            for (int v = 0; v < 256; ++v) {
                int s = 0;
                bool bad = false;
                for (int k = 0; k < 4; ++k) {
                    int t = (v >> (2 * k)) & 3;
                    if (t == 3) { bad = true; break; }
                    s += (t == 0 ? 12 : (t == 1 ? 16 : 32));
                }
                len_lut[v] = bad ? 255 : uint8_t(s);
            }
            return true;
        }();
        (void) lut_ready;
        constexpr unsigned qtags = tags / 4;
        uint32_t off[5] = {0, 0, 0, 0, 0};
        uint32_t acc = 0;
        for (int q = 0; q < 4; ++q) {
            const uint8_t * tp = tag + q * qtags;
            for (unsigned i = 0; i < qtags; ++i) {
                uint8_t l = len_lut[tp[i]];
                if (l == 255) { busy.store(false, std::memory_order_release); return false; }
                acc += l;
            }
            off[q + 1] = acc;
        }
        if (acc != exp_bytes) {
            busy.store(false, std::memory_order_release);
            return false;
        }
        j_tag = tag; j_sm = sm; j_out = out;
        memcpy(j_lut, lut_bytes, 16);
        for (int q = 0; q < 4; ++q) { j_p[q] = p_base + off[q]; }
        done.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        decode_range(j_tag, j_sm, j_p[0], j_out, j_lut, j_b[0], j_b[1]);
        while (done.load(std::memory_order_acquire) < N_HELPERS) {
            std::this_thread::yield();
        }
        busy.store(false, std::memory_order_release);
        return true;
    }
};

inline bool decode(const uint8_t * buf, uint32_t size, uint16_t * out) {
    record h; memcpy(&h, buf, sizeof(h));
    if (memcmp(h.magic, "EXP1", 4) || h.bytes != raw || h.nblocks != blocks || h.compressed != size) return false;
    const uint8_t * tag = buf + 32;
    const uint8_t * sm  = tag + tags;
    const uint8_t * p   = sm + raw / 2;
    const uint32_t exp_bytes = size - (32 + tags + raw / 2);
    static parallel_decoder pool;
    if (pool.try_decode(tag, sm, p, exp_bytes, out, h.lut)) {
        return true;
    }
    // Fallback when another worker is currently using the helper pool (e.g., high-concurrency Prefill).
    // Validate total length via tag scan first.
    static uint8_t len_lut[256];
    static bool lut_ready = [] {
        for (int v = 0; v < 256; ++v) {
            int s = 0; bool bad = false;
            for (int k = 0; k < 4; ++k) {
                int t = (v >> (2 * k)) & 3;
                if (t == 3) { bad = true; break; }
                s += (t == 0 ? 12 : (t == 1 ? 16 : 32));
            }
            len_lut[v] = bad ? 255 : uint8_t(s);
        }
        return true;
    }();
    (void) lut_ready;
    uint32_t acc = 0;
    for (unsigned i = 0; i < tags; ++i) {
        uint8_t l = len_lut[tag[i]];
        if (l == 255) return false;
        acc += l;
    }
    if (acc != exp_bytes) return false;
    decode_range(tag, sm, p, out, h.lut, 0, blocks);
    return true;
}
}
