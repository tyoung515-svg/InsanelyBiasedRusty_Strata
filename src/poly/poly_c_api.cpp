// src/poly/poly_c_api.cpp - Additive C ABI implementation wrapping strata::poly::Engine.
#include "poly_c_api.h"
#include "engine.hpp"

#include <exception>
#include <memory>
#include <string>

struct strata_poly_engine {
    std::unique_ptr<strata::poly::Engine> inner;
};

namespace {

thread_local std::string g_last_error;

void clear_error() {
    g_last_error.clear();
}

void set_error(const char* msg) {
    g_last_error = msg ? msg : "unknown error";
}

void set_error(const std::exception& ex) {
    g_last_error = ex.what() ? ex.what() : "std::exception";
}

template <class Fn>
int32_t run_checked(Fn&& fn) {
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

strata::poly::KvFmt to_kv_fmt(int32_t v) {
    switch (v) {
        case 1: return strata::poly::KvFmt::kQ8_0;
        case 2: return strata::poly::KvFmt::kQ4_0;
        case 3: return strata::poly::KvFmt::kIQ4_NL;
        default: return strata::poly::KvFmt::kFp16;
    }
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
    out->_reserved = 0;
}

const char* strata_poly_last_error(void) {
    return g_last_error.c_str();
}

strata_poly_engine_t* strata_poly_open(const strata_poly_options_t* opts) {
    clear_error();
    if (!opts || !opts->model || opts->model[0] == '\0') {
        set_error("strata_poly_open: opts->model is required");
        return nullptr;
    }
    try {
        strata::poly::Options o;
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

        auto eng = strata::poly::Engine::open(o);
        auto* handle = new strata_poly_engine{std::move(eng)};
        return handle;
    } catch (const std::exception& ex) {
        set_error(ex);
        return nullptr;
    } catch (...) {
        set_error("unknown C++ exception in strata_poly_open");
        return nullptr;
    }
}

void strata_poly_close(strata_poly_engine_t* engine) {
    delete engine;
}

int32_t strata_poly_reset(strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->reset(); });
}

int32_t strata_poly_n_vocab(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->n_vocab() : 0;
}

int32_t strata_poly_n_embd(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->n_embd() : 0;
}

int32_t strata_poly_max_context(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->max_context() : 0;
}

int64_t strata_poly_pos(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->pos() : 0;
}

int32_t strata_poly_max_rows(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->max_rows() : 0;
}

int32_t strata_poly_eval(strata_poly_engine_t* engine, const int32_t* tokens, int32_t n, int32_t want_logits) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->eval(tokens, n, want_logits != 0); });
}

const float* strata_poly_logits(const strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return nullptr;
    }
    try {
        return engine->inner->logits();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unknown error");
        return nullptr;
    }
}

int32_t strata_poly_max_window(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->max_window() : 0;
}

int32_t strata_poly_window(strata_poly_engine_t* engine, const int32_t* tokens, int32_t t) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->window(tokens, t); });
}

const float* strata_poly_logits_of(const strata_poly_engine_t* engine, int32_t i) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return nullptr;
    }
    if (i < 0) {
        set_error("negative logit row index");
        return nullptr;
    }
    try {
        return engine->inner->logits_of(i);
    } catch (const std::exception& e) {
        set_error(e.what());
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
    return run_checked([&] { engine->inner->keep(n); });
}

int32_t strata_poly_drafts(const strata_poly_engine_t* engine) {
    return (engine && engine->inner && engine->inner->drafts()) ? 1 : 0;
}

int32_t strata_poly_draft_window(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->draft_window() : 0;
}

int32_t strata_poly_draft_parallel(const strata_poly_engine_t* engine) {
    return (engine && engine->inner && engine->inner->draft_parallel()) ? 1 : 0;
}

int32_t strata_poly_draft(strata_poly_engine_t* engine, int32_t token, int32_t i,
                          int32_t* out_token, float* out_prob) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] {
        float prob = 0.0f;
        const int32_t tok = engine->inner->draft(token, i, &prob);
        if (out_token) *out_token = tok;
        if (out_prob) *out_prob = prob;
    });
}

int32_t strata_poly_took_record(strata_poly_engine_t* engine) {
    return (engine && engine->inner && engine->inner->took_record()) ? 1 : 0;
}

size_t strata_poly_state_bytes(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->state_bytes() : 0;
}

size_t strata_poly_row_bytes(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->row_bytes() : 0;
}

int32_t strata_poly_save_state(strata_poly_engine_t* engine, uint8_t* dst) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->save_state(dst); });
}

int32_t strata_poly_load_state(strata_poly_engine_t* engine, const uint8_t* src, int64_t pos) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->load_state(src, pos); });
}

int32_t strata_poly_save_rows(strata_poly_engine_t* engine, int64_t first, int64_t n, uint8_t* dst) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->save_rows(first, n, dst); });
}

int32_t strata_poly_load_rows(strata_poly_engine_t* engine, const uint8_t* src,
                              int64_t from, int64_t count, int64_t first, int64_t n) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->load_rows(src, from, count, first, n); });
}

int32_t strata_poly_resize_cache(strata_poly_engine_t* engine, int32_t mib) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    return run_checked([&] { engine->inner->resize_cache(mib); });
}

int32_t strata_poly_mind_vram(strata_poly_engine_t* engine) {
    if (!engine || !engine->inner) {
        set_error("null engine");
        return -1;
    }
    clear_error();
    try {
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
    return (engine && engine->inner) ? engine->inner->vram_free_mib() : 0;
}

int32_t strata_poly_cached_experts(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->cached_experts() : 0;
}

int32_t strata_poly_total_experts(const strata_poly_engine_t* engine) {
    return (engine && engine->inner) ? engine->inner->total_experts() : 0;
}

}  // extern "C"
