// src/poly/poly_c_api.cpp - Additive C ABI implementation wrapping strata::poly::Engine.
#include "poly_c_api.h"
#include "engine.hpp"

#include <cuda_runtime.h>

#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct strata_poly_engine {
    std::unique_ptr<strata::poly::Engine> inner;
    int device = 0;
    int32_t last_window_t = 0;
    int32_t last_picks_n = 0;
    bool pending_picks = false;
    bool unfrozen_by_caller = false;
};

namespace {

thread_local std::string g_last_error;

void clear_error() noexcept {
    g_last_error.clear();
}

void set_error(const char* msg) noexcept {
    try {
        g_last_error = msg ? msg : "unknown error";
    } catch (...) {
    }
}

void set_error(const std::exception& ex) noexcept {
    try {
        g_last_error = ex.what() ? ex.what() : "std::exception";
    } catch (...) {
    }
}

struct DeviceGuard {
    int prev = -1;

    explicit DeviceGuard(int target) noexcept {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != target) {
            if (cudaSetDevice(target) == cudaSuccess) {
                prev = cur;
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    ~DeviceGuard() {
        if (prev >= 0) {
            if (cudaSetDevice(prev) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

template <class Fn>
int32_t run_checked(Fn&& fn) noexcept {
    clear_error();
    try {
        fn();
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex);
        return -1;
    } catch (...) {
        set_error("unknown C++ exception");
        return -1;
    }
}

template <class T, class Fn>
T get_checked(const strata_poly_engine_t* engine, T fallback, Fn&& fn) noexcept {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return fallback;
    }
    try {
        return fn(*engine->inner);
    } catch (const std::exception& ex) {
        set_error(ex);
        return fallback;
    } catch (...) {
        set_error("unknown C++ exception");
        return fallback;
    }
}

strata::poly::KvFmt to_kv_fmt(int32_t v) noexcept {
    switch (v) {
        case 1: return strata::poly::KvFmt::kQ8_0;
        case 2: return strata::poly::KvFmt::kQ4_0;
        case 3: return strata::poly::KvFmt::kIQ4_NL;
        default: return strata::poly::KvFmt::kFp16;
    }
}

bool fill_options(const strata_poly_options_t* opts, strata::poly::Options& o) {
    if (!opts) {
        set_error("strata_poly_open: opts is NULL");
        return false;
    }
    if (opts->abi_version != 0 && opts->abi_version != STRATA_POLY_ABI_VERSION) {
        set_error("strata_poly_open: unsupported abi_version");
        return false;
    }
    if (!opts->model || opts->model[0] == '\0') {
        set_error("strata_poly_open: opts->model is required");
        return false;
    }
    o.model = opts->model;
    if (opts->profile) o.profile = opts->profile;
    if (opts->draft_model) o.draft_model = opts->draft_model;
    if (opts->layer_split) o.layer_split = opts->layer_split;
    o.max_context = opts->max_context;
    o.threads = opts->threads;
    o.vram_reserve_mib = opts->vram_reserve_mib;
    o.gpu_experts = opts->gpu_experts != 0;
    o.dump = opts->dump != 0;
    o.prompt_batch = opts->prompt_batch;
    o.stage_mib = opts->stage_mib;
    o.stage_ahead = opts->stage_ahead;
    o.cpu_share = opts->cpu_share;
    o.stage_rows = opts->stage_rows;
    o.stage_overlap = opts->stage_overlap != 0;
    o.mmq_tab = opts->mmq_tab != 0;
    o.expert_swaps = opts->expert_swaps;
    o.stay_near = opts->stay_near != 0;
    o.graphs = opts->graphs != 0;
    o.kv_grow = opts->kv_grow != 0;
    o.kv_format = to_kv_fmt(opts->kv_format);
    o.window = opts->window;
    o.draft = opts->draft != 0;
    o.draft_vocab = opts->draft_vocab;
    o.tail_skip = opts->tail_skip;
    o.batch = opts->batch;
    o.loop_count = opts->loop_count;
    return true;
}

}  // namespace

extern "C" {

void strata_poly_options_default(strata_poly_options_t* out) {
    if (!out) return;
    const strata::poly::Options def;
    out->model = nullptr;
    out->profile = nullptr;
    out->draft_model = nullptr;
    out->layer_split = nullptr;
    out->max_context = def.max_context;
    out->threads = def.threads;
    out->vram_reserve_mib = def.vram_reserve_mib;
    out->gpu_experts = def.gpu_experts ? 1 : 0;
    out->dump = def.dump ? 1 : 0;
    out->prompt_batch = def.prompt_batch;
    out->stage_mib = def.stage_mib;
    out->stage_ahead = def.stage_ahead;
    out->cpu_share = def.cpu_share;
    out->stage_rows = def.stage_rows;
    out->stage_overlap = def.stage_overlap ? 1 : 0;
    out->mmq_tab = def.mmq_tab ? 1 : 0;
    out->expert_swaps = def.expert_swaps;
    out->stay_near = def.stay_near ? 1 : 0;
    out->graphs = def.graphs ? 1 : 0;
    out->kv_grow = def.kv_grow ? 1 : 0;
    out->kv_format = static_cast<int32_t>(def.kv_format);
    out->window = def.window;
    out->draft = def.draft ? 1 : 0;
    out->draft_vocab = def.draft_vocab;
    out->tail_skip = def.tail_skip;
    out->batch = def.batch;
    out->loop_count = def.loop_count;
    out->abi_version = STRATA_POLY_ABI_VERSION;
}

const char* strata_poly_last_error(void) {
    return g_last_error.c_str();
}

strata_poly_engine_t* strata_poly_open(const strata_poly_options_t* opts) {
    return strata_poly_open_ex(opts, nullptr, nullptr, 0);
}

strata_poly_engine_t* strata_poly_open_ex(
    const strata_poly_options_t* opts,
    const char* const* keys,
    const char* const* vals,
    int32_t n_kv) {
    clear_error();
    if (n_kv < 0) {
        set_error("strata_poly_open_ex: negative n_kv");
        return nullptr;
    }
    if (n_kv > 0 && (!keys || !vals)) {
        set_error("strata_poly_open_ex: keys and vals are required when n_kv > 0");
        return nullptr;
    }
    try {
        strata::poly::Options o;
        if (!fill_options(opts, o)) return nullptr;
        for (int32_t i = 0; i < n_kv; ++i) {
            std::string err;
            if (!strata::poly::apply_option_kv(o, keys[i], vals[i], &err)) {
                set_error(err.c_str());
                return nullptr;
            }
        }
        int dev = 0;
        if (o.layer_split.empty()) {
            if (cudaGetDevice(&dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = 0;
            }
        }
        auto eng = strata::poly::Engine::open(o);
        return new strata_poly_engine{std::move(eng), dev, 0, 0, false, false};
    } catch (const std::exception& ex) {
        set_error(ex);
        return nullptr;
    } catch (...) {
        set_error("unknown C++ exception in strata_poly_open_ex");
        return nullptr;
    }
}

void strata_poly_close(strata_poly_engine_t* engine) {
    clear_error();
    if (!engine) return;
    try {
        DeviceGuard dev(engine->device);
        delete engine;
    } catch (...) {
        // Never unwind across FFI on close.
    }
}

int32_t strata_poly_reset(strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    engine->last_window_t = 0;
    engine->last_picks_n = 0;
    engine->pending_picks = false;
    return run_checked([&] { engine->inner->reset(); });
}

int32_t strata_poly_n_vocab(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.n_vocab(); });
}

int32_t strata_poly_n_embd(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.n_embd(); });
}

int32_t strata_poly_max_context(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.max_context(); });
}

int64_t strata_poly_pos(const strata_poly_engine_t* engine) {
    return get_checked<int64_t>(engine, 0, [](const strata::poly::Engine& e) { return e.pos(); });
}

int32_t strata_poly_max_rows(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.max_rows(); });
}

int32_t strata_poly_eval(strata_poly_engine_t* engine, const int32_t* tokens, int32_t n, int32_t want_logits) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (n < 0 || (n > 0 && !tokens)) {
        set_error("invalid tokens buffer");
        return -1;
    }
    DeviceGuard dev(engine->device);
    const bool use_picks = engine->pending_picks && want_logits != 0 && n == 1;
    engine->pending_picks = false;
    engine->last_window_t = 0;
    engine->last_picks_n = 0;
    const int32_t rc = run_checked([&] { engine->inner->eval(tokens, n, want_logits != 0); });
    if (rc == 0 && use_picks) {
        engine->last_picks_n = 1;
    }
    return rc;
}

int32_t strata_poly_eval_picks(strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    const int32_t rc = run_checked([&] { engine->inner->eval_picks(); });
    if (rc == 0) engine->pending_picks = true;
    return rc;
}

int32_t strata_poly_picked(const strata_poly_engine_t* engine, int32_t i) {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (i < 0 || i >= engine->last_picks_n) {
        set_error("picked row index out of range");
        return -1;
    }
    try {
        DeviceGuard dev(engine->device);
        return engine->inner->picked(i);
    } catch (const std::exception& ex) {
        set_error(ex);
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in strata_poly_picked");
        return -1;
    }
}

const float* strata_poly_logits(const strata_poly_engine_t* engine) {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return nullptr;
    }
    try {
        DeviceGuard dev(engine->device);
        return engine->inner->logits();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown error");
        return nullptr;
    }
}

int32_t strata_poly_max_window(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.max_window(); });
}

int32_t strata_poly_window(strata_poly_engine_t* engine, const int32_t* tokens, int32_t t) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (t < 0 || (t > 0 && !tokens)) {
        set_error("invalid window tokens buffer");
        return -1;
    }
    DeviceGuard dev(engine->device);
    const bool use_picks = engine->pending_picks;
    engine->pending_picks = false;
    engine->last_window_t = 0;
    engine->last_picks_n = 0;
    const int32_t rc = run_checked([&] { engine->inner->window(tokens, t); });
    if (rc == 0) {
        engine->last_window_t = t;
        if (use_picks) engine->last_picks_n = t;
    }
    return rc;
}

const float* strata_poly_logits_of(const strata_poly_engine_t* engine, int32_t i) {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return nullptr;
    }
    if (i < 0 || i >= engine->last_window_t) {
        set_error("logit row index out of range");
        return nullptr;
    }
    try {
        DeviceGuard dev(engine->device);
        return engine->inner->logits_of(i);
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    } catch (...) {
        set_error("unknown error");
        return nullptr;
    }
}

int32_t strata_poly_keep(strata_poly_engine_t* engine, int32_t n) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] { engine->inner->keep(n); });
}

int32_t strata_poly_max_read(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.max_read(); });
}

int32_t strata_poly_read(
    strata_poly_engine_t* engine,
    const int32_t* tokens,
    int32_t n,
    const strata_poly_mark_t* marks,
    int32_t n_marks,
    strata_poly_progress_fn cb,
    void* user_data) {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (n <= 0 || !tokens) {
        set_error("invalid tokens for strata_poly_read");
        return -1;
    }
    if (n_marks < 0 || (n_marks > 0 && !marks)) {
        set_error("invalid marks for strata_poly_read");
        return -1;
    }
    DeviceGuard dev(engine->device);
    engine->last_window_t = 0;
    engine->last_picks_n = 0;
    engine->pending_picks = false;
    try {
        std::vector<strata::poly::Engine::Mark> cpp_marks;
        cpp_marks.reserve(static_cast<size_t>(n_marks));
        for (int32_t i = 0; i < n_marks; ++i) {
            cpp_marks.push_back({marks[i].at, marks[i].state});
        }
        std::function<bool(int, int)> turn;
        if (cb) {
            turn = [cb, user_data](int done, int of) -> bool {
                return cb(static_cast<int32_t>(done), static_cast<int32_t>(of), user_data) != 0;
            };
        }
        const bool ok = engine->inner->read(
            tokens, n,
            cpp_marks.empty() ? nullptr : cpp_marks.data(),
            n_marks,
            cb ? &turn : nullptr);
        return ok ? 1 : 0;
    } catch (const std::exception& ex) {
        set_error(ex);
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in strata_poly_read");
        return -1;
    }
}

int32_t strata_poly_sees(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.sees() ? 1 : 0; });
}

int64_t strata_poly_whole(const strata_poly_engine_t* engine, int64_t at, int64_t m) {
    return get_checked<int64_t>(engine, 0, [at, m](const strata::poly::Engine& e) { return e.whole(at, m); });
}

int32_t strata_poly_images(strata_poly_engine_t* engine, const strata_poly_image_t* images, int32_t n) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (n < 0 || (n > 0 && !images)) {
        set_error("invalid images buffer");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] {
        std::vector<strata::poly::Image> cpp_images;
        cpp_images.reserve(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            cpp_images.push_back({images[i].at, images[i].n, images[i].nx, images[i].rows});
        }
        engine->inner->images(cpp_images.empty() ? nullptr : cpp_images.data(), n);
    });
}

int32_t strata_poly_bind(strata_poly_engine_t* engine, int32_t seq) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    engine->last_window_t = 0;
    engine->last_picks_n = 0;
    engine->pending_picks = false;
    return run_checked([&] { engine->inner->bind(seq); });
}

int32_t strata_poly_sequences(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.sequences(); });
}

int32_t strata_poly_step(strata_poly_engine_t* engine, const int32_t* seqs, const int32_t* tokens, int32_t n) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (n <= 0 || !seqs || !tokens) {
        set_error("invalid seqs or tokens for strata_poly_step");
        return -1;
    }
    DeviceGuard dev(engine->device);
    engine->last_window_t = 0;
    engine->last_picks_n = 0;
    engine->pending_picks = false;
    const int32_t rc = run_checked([&] { engine->inner->step(seqs, tokens, n); });
    if (rc == 0) engine->last_window_t = n;
    return rc;
}

int32_t strata_poly_copy_seq(strata_poly_engine_t* engine, int32_t from, int32_t to) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] { engine->inner->copy_seq(from, to); });
}

int32_t strata_poly_unfreeze_experts(strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    const int32_t rc = run_checked([&] { engine->inner->unfreeze_experts(); });
    if (rc == 0) engine->unfrozen_by_caller = true;
    return rc;
}

int32_t strata_poly_refreeze_experts(strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    const int32_t rc = run_checked([&] { engine->inner->refreeze_experts(); });
    if (rc == 0) engine->unfrozen_by_caller = false;
    return rc;
}

int32_t strata_poly_drafts(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.drafts() ? 1 : 0; });
}

int32_t strata_poly_draft_window(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.draft_window(); });
}

int32_t strata_poly_draft_parallel(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.draft_parallel() ? 1 : 0; });
}

int32_t strata_poly_draft(strata_poly_engine_t* engine, int32_t token, int32_t i,
                          int32_t* out_token, float* out_prob) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (!out_token && !out_prob) {
        set_error("null output pointers");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] {
        float prob = 0.0f;
        const int32_t tok = engine->inner->draft(token, i, &prob);
        if (out_token) *out_token = tok;
        if (out_prob) *out_prob = prob;
    });
}

int32_t strata_poly_took_record(strata_poly_engine_t* engine) {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return 0;
    }
    try {
        DeviceGuard dev(engine->device);
        return engine->inner->took_record() ? 1 : 0;
    } catch (const std::exception& ex) {
        set_error(ex);
        return 0;
    } catch (...) {
        set_error("unknown C++ exception in strata_poly_took_record");
        return 0;
    }
}

size_t strata_poly_state_bytes(const strata_poly_engine_t* engine) {
    return get_checked<size_t>(engine, 0, [](const strata::poly::Engine& e) { return e.state_bytes(); });
}

size_t strata_poly_row_bytes(const strata_poly_engine_t* engine) {
    return get_checked<size_t>(engine, 0, [](const strata::poly::Engine& e) { return e.row_bytes(); });
}

int32_t strata_poly_save_state(strata_poly_engine_t* engine, uint8_t* dst) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (!dst) {
        set_error("null dst buffer");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] { engine->inner->save_state(dst); });
}

int32_t strata_poly_load_state(strata_poly_engine_t* engine, const uint8_t* src, int64_t pos) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (!src) {
        set_error("null src buffer");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] { engine->inner->load_state(src, pos); });
}

int32_t strata_poly_save_rows(strata_poly_engine_t* engine, int64_t first, int64_t n, uint8_t* dst) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (n < 0 || (n > 0 && !dst)) {
        set_error("invalid save_rows buffer");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] { engine->inner->save_rows(first, n, dst); });
}

int32_t strata_poly_load_rows(strata_poly_engine_t* engine, const uint8_t* src,
                              int64_t from, int64_t count, int64_t first, int64_t n) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    if (count < 0 || n < 0 || (count > 0 && !src)) {
        set_error("invalid load_rows buffer");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] { engine->inner->load_rows(src, from, count, first, n); });
}

int32_t strata_poly_resize_cache(strata_poly_engine_t* engine, int32_t mib) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    if (engine->unfrozen_by_caller) {
        return run_checked([&] { engine->inner->resize_cache(mib); });
    }
    return run_checked([&] {
        engine->inner->unfreeze_experts();
        try {
            engine->inner->resize_cache(mib);
        } catch (...) {
            engine->inner->refreeze_experts();
            throw;
        }
        engine->inner->refreeze_experts();
    });
}

int32_t strata_poly_mind_vram(strata_poly_engine_t* engine) {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    try {
        DeviceGuard dev(engine->device);
        return engine->inner->mind_vram() ? 1 : 0;
    } catch (const std::exception& ex) {
        set_error(ex);
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in strata_poly_mind_vram");
        return -1;
    }
}

int32_t strata_poly_trim_kv(strata_poly_engine_t* engine, int64_t end, size_t* out_freed) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    DeviceGuard dev(engine->device);
    return run_checked([&] {
        const size_t freed = engine->inner->trim_kv(end);
        if (out_freed) *out_freed = freed;
    });
}

int32_t strata_poly_save_profile(const strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->save_profile(); });
}

int64_t strata_poly_vram_free_mib(const strata_poly_engine_t* engine) {
    clear_error();
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    try {
        DeviceGuard dev(engine->device);
        return engine->inner->vram_free_mib();
    } catch (const std::exception& ex) {
        set_error(ex);
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in strata_poly_vram_free_mib");
        return -1;
    }
}

int32_t strata_poly_cached_experts(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.cached_experts(); });
}

int32_t strata_poly_total_experts(const strata_poly_engine_t* engine) {
    return get_checked<int32_t>(engine, 0, [](const strata::poly::Engine& e) { return e.total_experts(); });
}

}  // extern "C"
