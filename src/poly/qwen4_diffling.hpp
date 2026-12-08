// src/poly/qwen4_diffling.hpp - Minimal zero-dependency .safetensors + .gguf DiffLing adapter loader.
//
// Supports loading unified DiffLing self-drafting & DraftExpert adapters saved by InsanelyBiased-Strata-Trainer
// (.safetensors: F32, BF16, F16) or converted to .gguf (via Engine::Shards).
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

class SafetensorsFile {
public:
    struct Entry {
        std::string dtype;  ///< "F32", "BF16", "F16"
        std::vector<int64_t> shape;
        uint64_t begin = 0;
        uint64_t end = 0;

        int64_t numel() const {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            return n;
        }
    };

    SafetensorsFile() = default;
    explicit SafetensorsFile(const std::string& path) { open(path); }

    void open(const std::string& path) {
        path_ = path;
        meta_.clear();
        tensors_.clear();
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("safetensors: cannot open " + path);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (uint64_t(128) << 20))
            throw std::runtime_error("safetensors: invalid header length in " + path);
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!f) throw std::runtime_error("safetensors: truncated header in " + path);
        data_offset_ = 8u + hdr_len;
        parse_header(hdr);
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    const Entry& entry(const std::string& name) const { return tensors_.at(name); }
    const std::map<std::string, Entry>& tensors() const { return tensors_; }

    std::string meta(const std::string& key, const std::string& def = "") const {
        auto it = meta_.find(key);
        return it == meta_.end() ? def : it->second;
    }

    static uint16_t f32_to_bf16(float x) {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        u += 0x7fffu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }

    static float bf16_to_f32(uint16_t h) {
        const uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f;
        std::memcpy(&x, &u, 4);
        return x;
    }

    static float f16_to_f32(uint16_t h) {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1fu;
        const uint32_t mant = h & 0x03ffu;
        uint32_t u = 0;
        if (exp == 0) {
            if (mant == 0) {
                u = sign;
            } else {
                float v = std::ldexp(static_cast<float>(mant), -24);
                return sign ? -v : v;
            }
        } else if (exp == 31) {
            u = sign | 0x7f800000u | (mant << 13);
        } else {
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &u, 4);
        return out;
    }

    void read_raw(const std::string& name, std::vector<uint8_t>& out) const {
        const Entry& e = entry(name);
        if (e.end < e.begin) throw std::runtime_error("safetensors: bad offsets for " + name);
        const uint64_t nbytes = e.end - e.begin;
        out.resize(static_cast<size_t>(nbytes));
        std::ifstream f(path_, std::ios::binary);
        if (!f) throw std::runtime_error("safetensors: cannot reopen " + path_);
        f.seekg(static_cast<std::streamoff>(data_offset_ + e.begin), std::ios::beg);
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
        if (!f) throw std::runtime_error("safetensors: truncated tensor " + name);
    }

    void read_f32(const std::string& name, std::vector<float>& out) const {
        const Entry& e = entry(name);
        std::vector<uint8_t> raw;
        read_raw(name, raw);
        const int64_t n = e.numel();
        out.resize(static_cast<size_t>(n));
        if (e.dtype == "F32") {
            if (raw.size() != static_cast<size_t>(n) * 4) throw std::runtime_error("safetensors: size mismatch " + name);
            std::memcpy(out.data(), raw.data(), raw.size());
        } else if (e.dtype == "BF16") {
            if (raw.size() != static_cast<size_t>(n) * 2) throw std::runtime_error("safetensors: size mismatch " + name);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(src[i]);
        } else if (e.dtype == "F16") {
            if (raw.size() != static_cast<size_t>(n) * 2) throw std::runtime_error("safetensors: size mismatch " + name);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f16_to_f32(src[i]);
        } else {
            throw std::runtime_error("safetensors: unsupported dtype " + e.dtype + " for " + name);
        }
    }

    void read_bf16(const std::string& name, std::vector<uint16_t>& out) const {
        const Entry& e = entry(name);
        std::vector<uint8_t> raw;
        read_raw(name, raw);
        const int64_t n = e.numel();
        out.resize(static_cast<size_t>(n));
        if (e.dtype == "BF16") {
            if (raw.size() != static_cast<size_t>(n) * 2) throw std::runtime_error("safetensors: size mismatch " + name);
            std::memcpy(out.data(), raw.data(), raw.size());
        } else if (e.dtype == "F32") {
            if (raw.size() != static_cast<size_t>(n) * 4) throw std::runtime_error("safetensors: size mismatch " + name);
            const auto* src = reinterpret_cast<const float*>(raw.data());
            for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(src[i]);
        } else if (e.dtype == "F16") {
            if (raw.size() != static_cast<size_t>(n) * 2) throw std::runtime_error("safetensors: size mismatch " + name);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(f16_to_f32(src[i]));
        } else {
            throw std::runtime_error("safetensors: unsupported dtype " + e.dtype + " for " + name);
        }
    }

private:
    struct Parser {
        const std::string& s;
        size_t p = 0;

        void ws() {
            while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        }
        void expect(char c) {
            ws();
            if (p >= s.size() || s[p] != c)
                throw std::runtime_error(std::string("safetensors: JSON expected '") + c + "'");
            ++p;
        }
        std::string parse_string() {
            expect('"');
            std::string out;
            while (p < s.size() && s[p] != '"') {
                if (s[p] == '\\') {
                    ++p;
                    if (p >= s.size()) throw std::runtime_error("safetensors: unterminated escape");
                    const char c = s[p++];
                    if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                    else if (c == 'n') out.push_back('\n');
                    else if (c == 'r') out.push_back('\r');
                    else if (c == 't') out.push_back('\t');
                    else out.push_back(c);
                } else {
                    out.push_back(s[p++]);
                }
            }
            expect('"');
            return out;
        }
        int64_t parse_int() {
            ws();
            size_t start = p;
            if (p < s.size() && s[p] == '-') ++p;
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
            if (p == start) throw std::runtime_error("safetensors: JSON expected integer");
            return std::stoll(s.substr(start, p - start));
        }
        void skip_value() {
            ws();
            if (p >= s.size()) throw std::runtime_error("safetensors: unexpected EOF");
            if (s[p] == '"') {
                (void) parse_string();
            } else if (s[p] == '{') {
                ++p;
                ws();
                if (p < s.size() && s[p] == '}') { ++p; return; }
                for (;;) {
                    (void) parse_string();
                    expect(':');
                    skip_value();
                    ws();
                    if (p < s.size() && s[p] == ',') { ++p; continue; }
                    expect('}');
                    return;
                }
            } else if (s[p] == '[') {
                ++p;
                ws();
                if (p < s.size() && s[p] == ']') { ++p; return; }
                for (;;) {
                    skip_value();
                    ws();
                    if (p < s.size() && s[p] == ',') { ++p; continue; }
                    expect(']');
                    return;
                }
            } else {
                while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
                       !std::isspace(static_cast<unsigned char>(s[p]))) ++p;
            }
        }
    };

    void parse_header(const std::string& hdr) {
        Parser P{hdr, 0};
        P.expect('{');
        P.ws();
        if (P.p < hdr.size() && hdr[P.p] == '}') return;
        for (;;) {
            const std::string key = P.parse_string();
            P.expect(':');
            if (key == "__metadata__") {
                P.expect('{');
                P.ws();
                if (P.p < hdr.size() && hdr[P.p] == '}') {
                    ++P.p;
                } else {
                    for (;;) {
                        const std::string mk = P.parse_string();
                        P.expect(':');
                        meta_[mk] = P.parse_string();
                        P.ws();
                        if (P.p < hdr.size() && hdr[P.p] == ',') { ++P.p; continue; }
                        P.expect('}');
                        break;
                    }
                }
            } else {
                Entry e;
                P.expect('{');
                P.ws();
                if (P.p < hdr.size() && hdr[P.p] == '}') {
                    ++P.p;
                } else {
                    for (;;) {
                        const std::string fk = P.parse_string();
                        P.expect(':');
                        if (fk == "dtype") {
                            e.dtype = P.parse_string();
                        } else if (fk == "shape") {
                            P.expect('[');
                            P.ws();
                            if (P.p < hdr.size() && hdr[P.p] == ']') {
                                ++P.p;
                            } else {
                                for (;;) {
                                    e.shape.push_back(P.parse_int());
                                    P.ws();
                                    if (P.p < hdr.size() && hdr[P.p] == ',') { ++P.p; continue; }
                                    P.expect(']');
                                    break;
                                }
                            }
                        } else if (fk == "data_offsets") {
                            P.expect('[');
                            e.begin = static_cast<uint64_t>(P.parse_int());
                            P.expect(',');
                            e.end = static_cast<uint64_t>(P.parse_int());
                            P.expect(']');
                        } else {
                            P.skip_value();
                        }
                        P.ws();
                        if (P.p < hdr.size() && hdr[P.p] == ',') { ++P.p; continue; }
                        P.expect('}');
                        break;
                    }
                }
                tensors_[key] = std::move(e);
            }
            P.ws();
            if (P.p < hdr.size() && hdr[P.p] == ',') { ++P.p; continue; }
            P.expect('}');
            break;
        }
    }

    std::string path_;
    uint64_t data_offset_ = 0;
    std::map<std::string, std::string> meta_;
    std::map<std::string, Entry> tensors_;
};

}  // namespace strata::poly
