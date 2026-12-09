// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

#ifdef STRATA_KERNELS_BUILDING_DLL
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include <cuda_runtime.h>
#endif

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  ifdef far
#    undef far
#  endif
#  ifdef near
#    undef near
#  endif
#  ifdef OUT
#    undef OUT
#  endif
#  ifdef IN
#    undef IN
#  endif
#endif

namespace strata::poly {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsPerDownTask = 16;
// About a millisecond of pause instructions before a worker sleeps; STRATA_WORKER_SPINS=N for another count (a
// laptop whose CPU is not the lane that matters cools down with a few hundred).
std::atomic<int> g_spins_before_sleep{[] {
    const char* v = std::getenv("STRATA_WORKER_SPINS");
    return v && std::atoi(v) >= 0 ? std::atoi(v) : 20000;
}()};

bool env_flag(const char* name, bool def = false) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return std::atoi(v) != 0;
}

const bool g_fused_tiles = env_flag("STRATA_CPU_FUSED_TILES", false);
const bool g_spin_yield = env_flag("STRATA_CPU_SPIN_YIELD", g_fused_tiles);
const int g_ccd_local = [] {
    const char* v = std::getenv("STRATA_CPU_CCD_LOCAL");
    return v && *v ? std::atoi(v) : 0;
}();
const bool g_tickets = env_flag("STRATA_CPU_TICKETS", false);

constexpr int kTicketGuRows = 16;
constexpr int kTicketDownRows = 8;

constexpr int kShortSpins = 512;
constexpr int kRunShortSpins = 256;

#ifdef _WIN32
struct WinCpuSetInfo {
    ULONG Size;
    ULONG Type;
    ULONG Id;
    WORD Group;
    BYTE LogicalProcessorIndex;
    BYTE CoreIndex;
    BYTE LastLevelCacheIndex;
    BYTE NumaNodeIndex;
    BYTE EfficiencyClass;
    BYTE AllFlags;
    BYTE Reserved[2];
    uint64_t AllocationTag;
};
static_assert(sizeof(WinCpuSetInfo) == 32, "SYSTEM_CPU_SET_INFORMATION size");

using FnGetSystemCpuSetInfo = BOOL(WINAPI*)(void*, ULONG, PULONG, HANDLE, ULONG);
using FnSetProcessDefaultCpuSets = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);
using FnSetThreadSelectedCpuSets = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);

struct WinCpuSetApi {
    FnGetSystemCpuSetInfo get_sys = nullptr;
    FnSetProcessDefaultCpuSets set_proc = nullptr;
    FnSetThreadSelectedCpuSets set_thread = nullptr;
    bool ok = false;
};

const WinCpuSetApi& win_cpu_set_api() {
    static const WinCpuSetApi api = [] {
        WinCpuSetApi a{};
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        if (k32) {
            a.get_sys = reinterpret_cast<FnGetSystemCpuSetInfo>(GetProcAddress(k32, "GetSystemCpuSetInformation"));
            a.set_proc =
                reinterpret_cast<FnSetProcessDefaultCpuSets>(GetProcAddress(k32, "SetProcessDefaultCpuSets"));
            a.set_thread =
                reinterpret_cast<FnSetThreadSelectedCpuSets>(GetProcAddress(k32, "SetThreadSelectedCpuSets"));
            a.ok = a.get_sys && a.set_proc && a.set_thread;
        }
        return a;
    }();
    return api;
}

struct CcdLayout {
    bool ok = false;
    std::vector<ULONG> main_ids;
    std::vector<ULONG> worker_ids;
};

CcdLayout discover_ccd_layout() {
    CcdLayout out{};
    const WinCpuSetApi& api = win_cpu_set_api();
    if (!api.ok) return out;
    ULONG needed = 0;
    std::vector<uint8_t> buf(8192);
    if (!api.get_sys(buf.data(), (ULONG) buf.size(), &needed, nullptr, 0)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || needed == 0) return out;
        buf.resize(needed);
        if (!api.get_sys(buf.data(), needed, &needed, nullptr, 0)) return out;
    }
    struct Group {
        WORD grp;
        BYTE llc;
        std::vector<ULONG> ids;
    };
    std::vector<Group> groups;
    for (ULONG off = 0; off + sizeof(WinCpuSetInfo) <= needed;) {
        WinCpuSetInfo info{};
        std::memcpy(&info, buf.data() + off, sizeof(info));
        if (info.Size < sizeof(WinCpuSetInfo) || off + info.Size > needed) break;
        if (info.Type == 0) {
            auto it = std::find_if(groups.begin(), groups.end(),
                                   [&](const Group& g) { return g.grp == info.Group && g.llc == info.LastLevelCacheIndex; });
            if (it == groups.end()) {
                groups.push_back(Group{info.Group, info.LastLevelCacheIndex, {info.Id}});
            } else {
                it->ids.push_back(info.Id);
            }
        }
        off += info.Size;
    }
    std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
        return a.grp != b.grp ? a.grp < b.grp : a.llc < b.llc;
    });
    std::vector<Group> ccds;
    for (auto& g : groups) {
        if (g.ids.size() >= 4) ccds.push_back(std::move(g));
    }
    if (ccds.size() < 2) return out;
    out.main_ids = std::move(ccds[0].ids);
    out.worker_ids = std::move(ccds[1].ids);
    out.ok = true;
    return out;
}

const CcdLayout& ccd_layout() {
    static const CcdLayout layout = discover_ccd_layout();
    return layout;
}

std::atomic<int> g_ccd_active_pools{0};
#endif

thread_local const std::function<void()>* tls_meanwhile = nullptr;

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

thread_local bool in_task = false;   // this thread is running a task of a batch

}  // namespace

void set_worker_spins(int spins) {
    if (spins >= 0) {
        g_spins_before_sleep.store(spins, std::memory_order_relaxed);
    }
}

Workers::Workers(int threads) {
    int spawn = std::max(0, threads - 1);
#ifdef _WIN32
    const bool use_ccd = g_ccd_local > 0 && threads > 1 && ccd_layout().ok;
    const CcdLayout& lay = ccd_layout();
    const WinCpuSetApi& api = win_cpu_set_api();
    if (use_ccd) {
        if (g_ccd_local == 1) {
            spawn = std::min(threads, (int) lay.worker_ids.size());
        } else {
            spawn = std::min(std::max(1, threads - 1), (int) lay.worker_ids.size());
        }
        if (g_ccd_local == 1 || g_ccd_local == 2) {
            api.set_proc(GetCurrentProcess(), lay.main_ids.data(), (ULONG) lay.main_ids.size());
            api.set_thread(GetCurrentThread(), lay.main_ids.data(), (ULONG) lay.main_ids.size());
            g_ccd_active_pools.fetch_add(1, std::memory_order_relaxed);
        }
    }
#endif
    try {
        for (int i = 0; i < spawn; ++i) {
            th_.emplace_back([this] { loop(); });
#ifdef _WIN32
            if (use_ccd) {
                const auto& wids =
                    (g_ccd_local == 3 && (i & 1) == 0) ? lay.main_ids : lay.worker_ids;
                api.set_thread((HANDLE) th_.back().native_handle(), wids.data(), (ULONG) wids.size());
            }
#endif
        }
    } catch (...) {
        quit_.store(true);
        posted_.fetch_add(1);
        posted_.notify_all();
        for (auto& t : th_) {
            if (t.joinable()) t.join();
        }
#ifdef _WIN32
        if (use_ccd && (g_ccd_local == 1 || g_ccd_local == 2) &&
            g_ccd_active_pools.fetch_sub(1, std::memory_order_relaxed) == 1) {
            api.set_thread(GetCurrentThread(), nullptr, 0);
            api.set_proc(GetCurrentProcess(), nullptr, 0);
        }
#endif
        throw;
    }
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
#ifdef _WIN32
    if ((g_ccd_local == 1 || g_ccd_local == 2) && !th_.empty() && ccd_layout().ok &&
        g_ccd_active_pools.fetch_sub(1, std::memory_order_relaxed) == 1) {
        const WinCpuSetApi& api = win_cpu_set_api();
        api.set_thread(GetCurrentThread(), nullptr, 0);
        api.set_proc(GetCurrentProcess(), nullptr, 0);
    }
#endif
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.
bool Workers::drain(Batch& b) {
    bool ran = false;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        b.left.fetch_sub(1, std::memory_order_release);
        ran = true;
    }
    return ran;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing users_ at zero for long.  When a batch has been posted since the worker last looked, it counts itself
// in users_ and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop() {
    int idle = 0;
    int yield_ticks = 0;
    std::chrono::steady_clock::time_point yield_start{};
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                users_.fetch_add(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                users_.fetch_sub(1);
            }
            if (ran) {
                idle = 0;
                yield_ticks = 0;
                continue;
            }
            seen = now;
        }
        const int max_spins = g_spins_before_sleep.load(std::memory_order_relaxed);
        if (g_spin_yield) {
            if (idle < std::min(max_spins, kShortSpins)) {
                ++idle;
                _mm_pause();
                continue;
            }
            if (max_spins > kShortSpins) {
                if (yield_ticks == 0) yield_start = std::chrono::steady_clock::now();
                std::this_thread::yield();
                ++yield_ticks;
                if ((yield_ticks & 63) != 0) continue;
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - yield_start)
                                    .count();
                if (us < 1000) continue;
            }
        } else {
            if (++idle < max_spins) {
                _mm_pause();
                continue;
            }
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
        yield_ticks = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) {
        if (tls_meanwhile) (*tls_meanwhile)();
        return;
    }
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task || th_.empty()) {
        if (tls_meanwhile) (*tls_meanwhile)();
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    const bool skip_caller_drain =
#ifdef _WIN32
        (g_ccd_local == 1 && ccd_layout().ok);
#else
        false;
#endif
    auto wait_done = [&](bool clear_cur_first) {
        if (clear_cur_first) {
            cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
        }
        if (g_spin_yield) {
            for (int s = 0; b.left.load(std::memory_order_acquire) != 0; ++s) {
                if (s < kRunShortSpins) _mm_pause();
                else std::this_thread::yield();
            }
            if (!clear_cur_first) cur_.store(nullptr);
            for (int s = 0; users_.load(std::memory_order_acquire) != 0; ++s) {
                if (s < kRunShortSpins) _mm_pause();
                else std::this_thread::yield();
            }
        } else {
            while (b.left.load(std::memory_order_acquire) != 0) _mm_pause();
            if (!clear_cur_first) cur_.store(nullptr);
            while (users_.load() != 0) _mm_pause();
        }
    };
    if (skip_caller_drain) {
        if (tls_meanwhile) {
            try {
                (*tls_meanwhile)();
            } catch (...) {
                wait_done(false);
                throw;
            }
        }
        wait_done(false);
    } else {
        if (tls_meanwhile) (*tls_meanwhile)();
        drain(b);
        wait_done(true);
    }
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    init_once();
    for (const int type : {gu_type, d_type}) {
        const ggml_type_traits_cpu* t = traits(type);
        const ggml_type_traits_cpu* a = t && t->vec_dot ? traits(t->vec_dot_type) : nullptr;
        if (a == nullptr || a->from_float == nullptr) {
            err = "ggml-cpu has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % ggml_blck_size((ggml_type) type) || n % ggml_blck_size(t->vec_dot_type)) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int d_type, int n_embd,
                 int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile) {
    init_once();
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    const size_t gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    const size_t d_row = ggml_row_size((ggml_type) d_type, n_ff);
    const size_t a_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    const size_t h_bytes = ggml_row_size(td->vec_dot_type, n_ff);

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run, run_ord;
    act.resize((size_t) rows * a_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    // ggml's quantizers for the activations are scalar: microseconds a row, which on one thread kept the others
    // waiting, here and before the down products
    uint8_t* actp = act.data();
    const auto act_from = traits(tg->vec_dot_type)->from_float;
    if (g_fused_tiles && rows <= 8) {
        for (int t = 0; t < rows; ++t) act_from(x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd);
    } else {
        workers.run(rows, [&](int t) { act_from(x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd); });
    }

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    run_ord.resize((size_t) n_run);
    std::iota(run_ord.begin(), run_ord.end(), 0);
    if (g_tickets && n_run > 1) {
        const int* rp = run.data();
        std::stable_sort(run_ord.begin(), run_ord.end(), [rp](int a, int b) {
            return (rp[a + 1] - rp[a]) > (rp[b + 1] - rp[b]);
        });
    }

    float* hp = h.data();
    uint8_t* hqp = hq.data();
    const auto hq_from = traits(td->vec_dot_type)->from_float;
    const int* byp = by.data();
    const int* runp = run.data();
    const int* run_ordp = run_ord.data();
    const int gu_tile_rows = g_tickets ? kTicketGuRows : kRowsPerTask;
    const int gu_tasks = (n_ff + gu_tile_rows - 1) / gu_tile_rows;
    const bool caller_meanwhile =
#ifdef _WIN32
        (g_ccd_local == 1 && ccd_layout().ok && meanwhile != nullptr);
#else
        false;
#endif
    const int first = (meanwhile && !caller_meanwhile) ? 1 : 0;   // task 0, so it is taken at once

    const int qk_d = (int) ggml_blck_size(td->vec_dot_type);
    const size_t d_blk_bytes = ggml_type_size(td->vec_dot_type);
    const bool fuse_direct = g_fused_tiles && qk_d > 0 && (gu_tile_rows % qk_d == 0);
    const bool fuse_blk_atomic = g_fused_tiles && !fuse_direct && qk_d > gu_tile_rows && (qk_d % gu_tile_rows == 0);
    const bool fuse_q8 = fuse_direct || fuse_blk_atomic;
    const int n_d_blks = fuse_blk_atomic ? (n_ff / qk_d) : 0;
    const int tiles_per_blk = fuse_blk_atomic ? (qk_d / gu_tile_rows) : 0;
    static thread_local std::unique_ptr<std::atomic<int>[]> blk_done;
    static thread_local size_t blk_done_cap = 0;
    std::atomic<int>* blk_done_p = nullptr;
    if (fuse_blk_atomic) {
        const size_t need = (size_t) n_run * (size_t) n_d_blks;
        if (blk_done_cap < need) {
            blk_done = std::make_unique<std::atomic<int>[]>(need);
            blk_done_cap = need;
        }
        blk_done_p = blk_done.get();
        for (size_t k = 0; k < need; ++k) blk_done_p[k].store(0, std::memory_order_relaxed);
    }

    auto run_gu_tile = [&](int u, int rt) {
        const int i0 = runp[u], i1 = runp[u + 1];
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = rt * gu_tile_rows, r1 = std::min(n_ff, r0 + gu_tile_rows);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gate = e.gate + (size_t) r * gu_row;
            const uint8_t* up = e.up + (size_t) r * gu_row;
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                const uint8_t* a = actp + (size_t) experts[j].row * a_bytes;
                float g = 0.f, uval = 0.f;
                tg->vec_dot(n_embd, &g, 0, gate, 0, a, 0, 1);
                tg->vec_dot(n_embd, &uval, 0, up, 0, a, 0, 1);
                if (gelu) {
                    hp[(size_t) j * n_ff + r] =
                        0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uval;
                    continue;
                }
                g = std::min(g, limit);
                uval = std::clamp(uval, -limit, limit);
                hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * uval;
            }
        }
        if (fuse_direct) {
            const size_t h_off = (size_t) r0;
            const size_t hq_off = (size_t) (r0 / qk_d) * d_blk_bytes;
            const int cnt = r1 - r0;
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                hq_from(hp + (size_t) j * n_ff + h_off, hqp + (size_t) j * h_bytes + hq_off, cnt);
            }
        } else if (fuse_blk_atomic) {
            const int blk = r0 / qk_d;
            if (blk_done_p[(size_t) u * (size_t) n_d_blks + (size_t) blk].fetch_add(1, std::memory_order_acq_rel) + 1 ==
                tiles_per_blk) {
                const size_t h_off = (size_t) blk * (size_t) qk_d;
                const size_t hq_off = (size_t) blk * d_blk_bytes;
                for (int i = i0; i < i1; ++i) {
                    const int j = byp[i];
                    hq_from(hp + (size_t) j * n_ff + h_off, hqp + (size_t) j * h_bytes + hq_off, qk_d);
                }
            }
        }
    };

    struct MeanwhileGuard {
        explicit MeanwhileGuard(const std::function<void()>* m) { tls_meanwhile = m; }
        ~MeanwhileGuard() { tls_meanwhile = nullptr; }
    };
    {
        const MeanwhileGuard mw_guard(caller_meanwhile ? meanwhile : nullptr);
        if (g_tickets) {
            const int total_gu = n_run * gu_tasks;
            if (total_gu == 0) {
                if (meanwhile && !caller_meanwhile) {
                    (*meanwhile)();
                } else if (caller_meanwhile) {
                    workers.run(0, [&](int) {});
                }
            } else {
                alignas(64) std::atomic<int> gu_ticket{0};
                const int n_gu_workers = caller_meanwhile
                    ? std::min(std::max(1, workers.threads()), total_gu)
                    : std::min(workers.threads() + first, first + total_gu);
                workers.run(n_gu_workers, [&](int wt) {
                    if (wt < first) (*meanwhile)();
                    for (;;) {
                        const int t = gu_ticket.fetch_add(1, std::memory_order_relaxed);
                        if (t >= total_gu) break;
                        run_gu_tile(run_ordp[t / gu_tasks], t % gu_tasks);
                    }
                });
            }
        } else {
            workers.run(first + n_run * gu_tasks, [&](int t) {
                if (t < first) return (*meanwhile)();
                t -= first;
                run_gu_tile(t / gu_tasks, t % gu_tasks);
            });
        }
    }
    if (!fuse_q8) {
        if (g_tickets && qk_d > 0 && (n_ff % qk_d == 0)) {
            const int n_h_blks = n_ff / qk_d;
            const int total_hq = n * n_h_blks;
            if (total_hq > 0) {
                alignas(64) std::atomic<int> hq_ticket{0};
                const int n_hq_workers = std::min(workers.threads(), total_hq);
                workers.run(n_hq_workers, [&](int) {
                    for (;;) {
                        const int t = hq_ticket.fetch_add(1, std::memory_order_relaxed);
                        if (t >= total_hq) break;
                        const int j = t / n_h_blks;
                        const int blk = t % n_h_blks;
                        hq_from(hp + (size_t) j * n_ff + (size_t) blk * qk_d,
                                hqp + (size_t) j * h_bytes + (size_t) blk * d_blk_bytes,
                                qk_d);
                    }
                });
            }
        } else {
            workers.run(n, [&](int j) { hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff); });
        }
    }

    const int d_tile_rows = g_tickets ? kTicketDownRows : kRowsPerDownTask;
    const int d_tasks = (n_embd + d_tile_rows - 1) / d_tile_rows;
    auto run_down_tile = [&](int t, float* s) {
        const int r0 = t * d_tile_rows, r1 = std::min(n_embd, r0 + d_tile_rows);
        for (int r = r0; r < r1; ++r) {
            for (int u = 0; u < n_run; ++u) {
                const uint8_t* down = experts[byp[runp[u]]].down + (size_t) r * d_row;
                for (int i = runp[u]; i < runp[u + 1]; ++i)
                    td->vec_dot(n_ff, s + byp[i], 0, down, 0, hqp + (size_t) byp[i] * h_bytes, 0, 1);
            }
            // a token's sum in the order its experts were given: the order it has in a call of its own
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + r] = acc;
            }
        }
    };
    if (g_tickets) {
        if (d_tasks > 0) {
            alignas(64) std::atomic<int> d_ticket{0};
            const int n_d_workers = std::min(workers.threads(), d_tasks);
            workers.run(n_d_workers, [&](int) {
                static thread_local std::vector<float> one;   // an output value of every use
                one.resize((size_t) n);
                float* s = one.data();
                for (;;) {
                    const int t = d_ticket.fetch_add(1, std::memory_order_relaxed);
                    if (t >= d_tasks) break;
                    run_down_tile(t, s);
                }
            });
        }
    } else {
        workers.run(d_tasks, [&](int t) {
            static thread_local std::vector<float> one;   // an output value of every use
            one.resize((size_t) n);
            run_down_tile(t, one.data());
        });
    }
}

#ifdef STRATA_KERNELS_BUILDING_DLL
namespace {

void launch_gpu_cached_batch(const GpuCachedBatch& b) {
    if (b.n_cached <= 0) return;
    if (b.n_embd <= 0 || b.n_ff_exp <= 0 || !b.slots || !b.weights || !b.rows || !b.xq || !b.g || !b.h || !b.q8 ||
        !b.d || !b.fo)
        throw std::invalid_argument("strata_gpu_cached_batch_t: invalid pointer or dimension");
    constexpr int kSlots = 8;
    constexpr int kSumRows = 32;
    const size_t e_row = (size_t) b.n_embd;
    const size_t ff = (size_t) b.n_ff_exp;
    const size_t xq_row = b.xq_row ? b.xq_row : kernels::native_q8_1_bytes(b.n_embd);
    const size_t q8_row = kernels::native_q8_1_bytes(b.n_ff_exp);
    const int per = b.per >= kSlots ? kSlots : 1;
    ScaledRows sum{};
    for (int i0 = 0; i0 < b.n_cached; i0 += per) {
        const int m = std::min(per, b.n_cached - i0);
        kernels::MmvqSlots gate_up{}, down{};
        for (int j = 0; j < m; ++j) {
            const uint8_t* slot = b.slots[i0 + j];
            const int32_t row = b.rows[i0 + j];
            gate_up.w[j] = slot;
            gate_up.x[j] = static_cast<const uint8_t*>(b.xq) + (size_t) row * xq_row;
            gate_up.y[j] = b.g + (size_t) j * 2 * ff;
            down.w[j] = slot + 2 * b.gu_bytes;
            down.x[j] = static_cast<const uint8_t*>(b.q8) + (size_t) j * q8_row;
            down.y[j] = b.d + (size_t) ((i0 + j) % kSumRows) * e_row;
        }
        const bool one = m > 1 && kernels::native_mmvq_slots(b.gu_type, gate_up, m, b.n_embd, 2 * b.n_ff_exp, b.stream);
        for (int j = 0; j < m && !one; ++j)
            kernels::native_mmvq(b.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], b.n_embd, 2 * b.n_ff_exp, 1,
                                 b.stream);
        if (b.gelu) geglu_rows(b.g, b.h, b.n_ff_exp, m, b.stream);
        else swiglu_clamp_rows(b.g, b.h, b.n_ff_exp, m, b.limit, b.stream);
        kernels::native_quantize_q8_1(b.h, b.q8, b.n_ff_exp, m, b.stream);
        if (!(m > 1 && kernels::native_mmvq_slots(b.d_type, down, m, b.n_ff_exp, b.n_embd, b.stream)))
            for (int j = 0; j < m; ++j)
                kernels::native_mmvq(b.d_type, down.w[j], down.x[j], down.y[j], b.n_ff_exp, b.n_embd, 1, b.stream);
        for (int j = 0; j < m; ++j) {
            const int32_t row = b.rows[i0 + j];
            const int k = (i0 + j) % kSumRows;
            sum.x[k] = down.y[j];
            sum.acc[k] = b.fo + (size_t) row * e_row;
            sum.w[k] = b.weights[i0 + j];
            if (k == kSumRows - 1 || i0 + j == b.n_cached - 1) add_scaled(sum, k + 1, b.n_embd, b.stream);
        }
    }
}

}  // namespace

void cpu_experts_run_with_gpu(Workers* workers, const CpuExpert* experts, int n_host, int rows, int gu_type, int d_type,
                              int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                              const GpuCachedBatch* gpu_batch, CpuNoexceptFn first_fn, void* first_ctx) {
    if (rows <= 0 || n_embd <= 0 || n_ff <= 0 || n_host < 0 || (gpu_batch && gpu_batch->n_cached < 0))
        throw std::invalid_argument("strata_cpu_experts_run: invalid shape");
    const bool has_gpu = gpu_batch && gpu_batch->n_cached > 0;
    const bool has_task0 = has_gpu || first_fn != nullptr;
    const auto launch = [&] {
        if (gpu_batch && (gpu_batch->split || gpu_batch->device != 0)) {
            const cudaError_t e = cudaSetDevice(gpu_batch->device);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cudaSetDevice: ") + cudaGetErrorString(e));
        }
        if (first_fn && first_fn(first_ctx) != 0)
            throw std::runtime_error("strata_cpu_experts_run: first_fn callback returned error");
        if (has_gpu) launch_gpu_cached_batch(*gpu_batch);
    };
    if (n_host == 0) {
        if (has_task0) launch();
        if (out) std::fill(out, out + (size_t) rows * (size_t) n_embd, 0.f);
        return;
    }
    if (!workers || !experts || !x || !out)
        throw std::invalid_argument("strata_cpu_experts_run: null pointer");
    std::exception_ptr task0_err;
    const std::function<void()> meanwhile = [&] {
        try {
            launch();
        } catch (...) {
            task0_err = std::current_exception();
        }
    };
    cpu_experts(*workers, experts, n_host, rows, gu_type, d_type, n_embd, n_ff, x, limit, gelu, out,
                has_task0 ? &meanwhile : nullptr);
    if (task0_err) std::rethrow_exception(task0_err);
}
#endif

}  // namespace strata::poly
