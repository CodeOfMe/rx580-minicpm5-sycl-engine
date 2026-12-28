// m5_gguf.cpp - minimal self-contained GGUF v3 reader (mmap) + MiniCPM5 model loader with
// geometry/layout validation. No engine dependencies: the module must compile for CPU,
// CUDA and SYCL targets alike, and the oracle has to run before any of that exists.
#include "m5_cpu.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace m5 {

namespace {

struct MetaVal {
    int kind = 0;  // 0=num(u), 1=str, 2=bool, 3=array-skipped
    uint64_t u = 0;
    double f = 0;
    bool b = false;
    std::string key;  // the metadata key this value was harvested for
    std::string s;    // the string value (kind == 1)
};

struct Reader {
    const uint8_t * p = nullptr;
    const uint8_t * end = nullptr;  // non-owning: one past the mapped file
    std::string err;
    bool ok(const char * what) {
        if (!err.empty()) return false;
        err = what;
        return false;
    }
    uint64_t u8v() { uint8_t v = *p++; return v; }
    uint32_t u32() { uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
    uint64_t u64() { uint64_t v; memcpy(&v, p, 8); p += 8; return v; }
    std::string str() {
        uint64_t n = u64();
        if (!end || n > (uint64_t)(end - p)) { err = "string length overflow"; return {}; }
        std::string s((const char *) p, (size_t) n);
        p += n;
        return s;
    }
    // skip one value of type vt; harvest the keys asked for into `want`
    void value(uint32_t vt, const std::string & key, std::vector<MetaVal> & harvested,
               const std::vector<std::string> & want_keys);
};

static const size_t NUMSZ[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

void Reader::value(uint32_t vt, const std::string & key, std::vector<MetaVal> & harvested,
                   const std::vector<std::string> & want_keys) {
    MetaVal mv;
    if (vt == 8) {
        mv.kind = 1; mv.s = str();
    } else if (vt == 9) {
        uint32_t et = u32();
        uint64_t n = u64();
        if (et == 8) { for (uint64_t i = 0; i < n; ++i) str(); }
        else p += NUMSZ[et] * n;
        mv.kind = 3;
    } else if (vt == 7) {
        mv.kind = 2; mv.b = u8v() != 0;
    } else if (vt == 6) {
        float f; memcpy(&f, p, 4); p += 4; mv.kind = 0; mv.f = f; mv.u = 0x8000000000000000ull; // mark float
    } else if (vt == 12) {
        double d; memcpy(&d, p, 8); p += 8; mv.kind = 0; mv.f = d;
    } else if (vt == 10 || vt == 11) {
        mv.kind = 0; mv.u = u64();
    } else if (vt == 4 || vt == 5) {
        mv.kind = 0; mv.u = u32();
    } else if (vt == 2 || vt == 3) {
        uint16_t v; memcpy(&v, p, 2); p += 2; mv.kind = 0; mv.u = v;
    } else if (vt == 0 || vt == 1) {
        mv.kind = 0; mv.u = u8v();
    } else {
        err = "unknown meta value type " + std::to_string(vt);
        return;
    }
    for (const std::string & w : want_keys)
        if (key == w) { harvested.push_back(mv); harvested.back().key = key; break; }
}

}  // namespace

bool m5_load(const std::string & path, Model & m, std::string & err) {
    m = Model();
    m.path = path;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return false; }
    struct stat sb;
    if (::fstat(fd, &sb) != 0) { err = "fstat failed"; ::close(fd); return false; }
    void * base = ::mmap(nullptr, (size_t) sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { err = "mmap failed"; ::close(fd); return false; }
    m.map.base = base;             // the model owns the mapping from here on
    m.map.len = (size_t) sb.st_size;
    m.map.fd = fd;
    fd = -1;

    const uint8_t * p = (const uint8_t *) base;
    if (sb.st_size < 24 || memcmp(p, "GGUF", 4) != 0) { err = "not a GGUF file"; return false; }
    p += 4;
    uint32_t version = *(const uint32_t *) p; p += 4;
    if (version != 3) { err = "GGUF version " + std::to_string(version) + ", need 3"; return false; }
    uint64_t n_tensors = *(const uint64_t *) p; p += 8;
    uint64_t n_kv = *(const uint64_t *) p; p += 8;

    // metadata keys the geometry is validated against (mirrors the engine's arch guard)
    static const char * const WANT[] = {
        "general.architecture",
        "general.alignment",
        "minicpm5_moe.block_count", "minicpm5_moe.embedding_length",
        "minicpm5_moe.attention.head_count", "minicpm5_moe.attention.head_count_kv",
        "minicpm5_moe.attention.key_length", "minicpm5_moe.attention.value_length",
        "minicpm5_moe.attention.layer_norm_rms_epsilon",
        "minicpm5_moe.rope.freq_base", "minicpm5_moe.rope.dimension_count",
        "minicpm5_moe.expert_count", "minicpm5_moe.expert_used_count",
        "minicpm5_moe.expert_feed_forward_length", "minicpm5_moe.expert_shared_count",
        "minicpm5_moe.leading_dense_block_count", "minicpm5_moe.expert_weights_norm",
        "minicpm5_moe.expert_weights_scale", "minicpm5_moe.expert_gating_func",
        "tokenizer.ggml.tokens",
    };
    std::vector<std::string> want(WANT, WANT + (sizeof WANT / sizeof WANT[0]));
    std::vector<MetaVal> got;
    uint64_t n_vocab = 0;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint64_t n = *(const uint64_t *) p; p += 8;
        key.assign((const char *) p, (size_t) n); p += n;
        uint32_t vt = *(const uint32_t *) p; p += 4;
        if (key == "tokenizer.ggml.tokens" && vt == 9) {
            // array of strings: harvest the count (the vocab size), skip the elements
            uint32_t et = *(const uint32_t *) p; p += 4;
            n_vocab = *(const uint64_t *) p; p += 8;
            (void) et;
            for (uint64_t j = 0; j < n_vocab; ++j) {
                uint64_t sn = *(const uint64_t *) p; p += 8 + sn;
            }
            continue;
        }
        Reader r; r.p = p; r.end = (const uint8_t *) base + (size_t) sb.st_size;
        r.value(vt, key, got, want);
        p = r.p;
        if (!r.err.empty()) { err = r.err; return false; }
    }

    auto find_meta = [&](const char * key) -> const MetaVal * {
        for (const MetaVal & v : got) if (v.key == key) return &v;
        return nullptr;
    };
    auto num = [&](const char * key, int64_t & dst) -> bool {
        const MetaVal * v = find_meta(key);
        if (!v || v->kind != 0) { err = std::string("missing or non-numeric key ") + key; return false; }
        dst = (int64_t) v->u;
        return true;
    };
    auto numf = [&](const char * key, float & dst) -> bool {
        const MetaVal * v = find_meta(key);
        if (!v || v->kind != 0) { err = std::string("missing or non-numeric key ") + key; return false; }
        dst = (float) v->f;
        return true;
    };
    auto numi = [&](const char * key, int64_t & dst) -> bool {
        const MetaVal * v = find_meta(key);
        if (!v || v->kind != 0) { err = std::string("missing or non-numeric key ") + key; return false; }
        dst = (int64_t) v->u;
        return true;
    };

    // architecture
    {
        const MetaVal * v = find_meta("general.architecture");
        if (!v || v->kind != 1 || v->s != "minicpm5_moe") {
            err = "general.architecture is not minicpm5_moe";
            return false;
        }
    }
    Geometry & g = m.geo;
    if (!numi("minicpm5_moe.block_count", g.n_layers)) return false;
    if (!numi("minicpm5_moe.embedding_length", g.n_embd)) return false;
    if (!numi("minicpm5_moe.attention.head_count", g.n_head)) return false;
    if (!numi("minicpm5_moe.attention.head_count_kv", g.n_head_kv)) return false;
    int64_t kl = 0, vl = 0;
    if (!numi("minicpm5_moe.attention.key_length", kl)) return false;
    if (!numi("minicpm5_moe.attention.value_length", vl)) return false;
    if (kl != vl) { err = "key_length != value_length"; return false; }
    g.head_dim = kl;
    if (!numf("minicpm5_moe.attention.layer_norm_rms_epsilon", g.rms_eps)) return false;
    if (!numf("minicpm5_moe.rope.freq_base", g.rope_base)) return false;
    if (!numi("minicpm5_moe.rope.dimension_count", g.rope_dim)) return false;
    if (!numi("minicpm5_moe.expert_count", g.n_expert)) return false;
    if (!numi("minicpm5_moe.expert_used_count", g.top_k)) return false;
    if (!numi("minicpm5_moe.expert_feed_forward_length", g.n_ff_exp)) return false;
    if (!numi("minicpm5_moe.expert_shared_count", g.n_expert_shared)) return false;
    if (!numi("minicpm5_moe.leading_dense_block_count", g.n_dense_lead)) return false;
    {
        const MetaVal * v = find_meta("minicpm5_moe.expert_weights_norm");
        if (!v || v->kind != 2) { err = "missing expert_weights_norm"; return false; }
        g.exp_weights_norm = v->b;
    }
    if (!numf("minicpm5_moe.expert_weights_scale", g.exp_weights_scale)) return false;
    if (!numi("minicpm5_moe.expert_gating_func", g.gating_func)) return false;
    if (n_vocab == 0) { err = "tokenizer.ggml.tokens count missing"; return false; }
    g.n_vocab = (int64_t) n_vocab;

    // sanity gates (same spirit as the engine's geometry checks)
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 ||
        g.n_expert <= 0 || g.top_k <= 0 || g.top_k > g.n_expert || g.n_ff_exp <= 0 ||
        g.n_head % g.n_head_kv != 0 || g.rope_dim != g.head_dim || g.gating_func != 2) {
        err = "geometry key out of range for this core (rope_dim must equal head_dim, gating must be sigmoid)";
        return false;
    }

    // tensor directory. The stored offsets are relative to the data section, which starts
    // right after the directory rounded up to `general.alignment` (32 when absent, as in
    // this file) and holds the tensors back to back, each padded to that alignment - the
    // same layout gguf.cpp validates. A offset that is not contiguous means a bad parse.
    uint64_t align = 32;
    if (const MetaVal * al = find_meta("general.alignment")) {
        if (al->kind != 0) { err = "general.alignment is not an integer"; return false; }
        align = (uint32_t) al->u;
    }
    if (align == 0 || (align & (align - 1)) != 0) { err = "general.alignment is not a power of two"; return false; }
    m.tensors.resize((size_t) n_tensors);
    uint64_t expected = 0;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor & t = m.tensors[(size_t) i];
        uint64_t n = *(const uint64_t *) p; p += 8;
        if (n > (1u << 20)) { err = "tensor name overflow"; return false; }
        t.name.assign((const char *) p, (size_t) n); p += n;
        uint32_t ndim = *(const uint32_t *) p; p += 4;
        if (ndim > 3) { err = t.name + ": ndim " + std::to_string(ndim) + " > 3"; return false; }
        t.ndim = (int) ndim;
        for (uint32_t d = 0; d < ndim; ++d) { t.shape[d] = (int64_t) *(const uint64_t *) p; p += 8; }
        uint32_t vt = *(const uint32_t *) p; p += 4;
        t.rel_off = *(const uint64_t *) p; p += 8;
        if (vt == 0) t.type = QT::F32;
        else if (vt == 12) t.type = QT::Q4_K;
        else if (vt == 14) t.type = QT::Q6_K;
        else { err = t.name + ": unsupported tensor type " + std::to_string(vt); return false; }
        // block sizes: Q4_K 144 B / 256 weights, Q6_K 210 B / 256 weights, F32 4 B
        int64_t nweights = 1;
        for (uint32_t d = 0; d < ndim; ++d) nweights *= t.shape[d];
        size_t bs = t.type == QT::F32 ? 4u : (t.type == QT::Q4_K ? 144u : 210u);
        int64_t per = t.type == QT::F32 ? 1 : 256;
        if (nweights % per != 0) { err = t.name + ": weight count not a multiple of the block"; return false; }
        t.bytes = (size_t)(nweights / per) * bs;
        if (t.rel_off != expected) {
            err = t.name + ": data offset " + std::to_string(t.rel_off) +
                  " is not contiguous (expected " + std::to_string(expected) + ")";
            return false;
        }
        expected += (t.bytes + align - 1) / align * align;   // gguf.cpp: size += PAD(nbytes)
    }
    const uint64_t dir_end = (uint64_t)(p - (const uint8_t *) base);
    const uint64_t data_start = (dir_end + align - 1) / align * align;
    for (Tensor & t : m.tensors) {
        if (data_start + t.rel_off + t.bytes > (uint64_t) sb.st_size) {
            err = t.name + ": tensor runs past EOF";
            return false;
        }
        t.data = (const uint8_t *) base + data_start + t.rel_off;
    }

    // layout table: check every tensor the model needs, by name and shape
    auto find = [&](const std::string & name) -> const Tensor * {
        for (const Tensor & t : m.tensors) if (t.name == name) return &t;
        return nullptr;
    };
    auto want_tensor = [&](const std::string & name, std::initializer_list<int64_t> shape,
                           const Tensor ** dst) -> bool {
        const Tensor * t = find(name);
        if (!t) { err = "missing tensor " + name; return false; }
        size_t k = 0;
        for (int64_t s : shape) {
            if (k >= (size_t) t->ndim || t->shape[k] != s) {
                err = name + ": shape mismatch at dim " + std::to_string(k);
                return false;
            }
            ++k;
        }
        if (k != (size_t) t->ndim) { err = name + ": rank mismatch"; return false; }
        *dst = t;
        return true;
    };
    // the norm/router tensors are F32 in every minicpm5 file; refuse anything else loudly
    auto want_f32 = [&](const std::string & name, std::initializer_list<int64_t> shape,
                        const Tensor ** dst) -> bool {
        if (!want_tensor(name, shape, dst)) return false;
        if ((*dst)->type != QT::F32) { err = name + ": expected F32, got another type"; return false; }
        return true;
    };
    const int64_t N = g.n_embd, H = g.n_head, KVH = g.n_head_kv, D = g.head_dim;
    const int64_t FF = g.n_ff_exp, NE = g.n_expert;
    if (!want_tensor("token_embd.weight", {N, g.n_vocab}, &m.token_embd)) return false;
    if (!want_f32("output_norm.weight", {N}, &m.output_norm)) return false;
    if (!want_tensor("output.weight", {N, g.n_vocab}, &m.output)) return false;

    auto resize_roles = [&](size_t n) {
        m.attn_norm.resize(n); m.attn_q.resize(n); m.attn_k.resize(n); m.attn_v.resize(n);
        m.attn_gate.resize(n); m.attn_output.resize(n); m.ffn_norm.resize(n);
        m.ffn_gate_inp.resize(n); m.exp_probs_b.resize(n);
        m.ffn_gate_exps.resize(n); m.ffn_up_exps.resize(n); m.ffn_down_exps.resize(n);
        m.ffn_gate_shexp.resize(n); m.ffn_up_shexp.resize(n); m.ffn_down_shexp.resize(n);
        m.ffn_gate.resize(n); m.ffn_up.resize(n); m.ffn_down.resize(n);
    };
    resize_roles((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        auto W = [&](const char * suf) { return pre + suf; };
        const Tensor ** an = &m.attn_norm[(size_t) l];
        if (!want_f32(W("attn_norm.weight"), {N}, an)) return false;
        if (!want_tensor(W("attn_q.weight"), {N, H * D}, &m.attn_q[(size_t) l])) return false;
        if (!want_tensor(W("attn_k.weight"), {N, KVH * D}, &m.attn_k[(size_t) l])) return false;
        if (!want_tensor(W("attn_v.weight"), {N, KVH * D}, &m.attn_v[(size_t) l])) return false;
        if (!want_tensor(W("attn_gate.weight"), {N, H * D}, &m.attn_gate[(size_t) l])) return false;
        if (!want_tensor(W("attn_output.weight"), {H * D, N}, &m.attn_output[(size_t) l])) return false;
        if (!want_f32(W("ffn_norm.weight"), {N}, &m.ffn_norm[(size_t) l])) return false;
        if (l < g.n_dense_lead) {
            if (!want_tensor(W("ffn_gate.weight"), {N, 8192}, &m.ffn_gate[(size_t) l])) return false;
            if (!want_tensor(W("ffn_up.weight"), {N, 8192}, &m.ffn_up[(size_t) l])) return false;
            if (!want_tensor(W("ffn_down.weight"), {8192, N}, &m.ffn_down[(size_t) l])) return false;
        } else {
            if (!want_f32(W("ffn_gate_inp.weight"), {N, NE}, &m.ffn_gate_inp[(size_t) l])) return false;
            if (!want_f32(W("exp_probs_b.bias"), {NE}, &m.exp_probs_b[(size_t) l])) return false;
            if (!want_tensor(W("ffn_gate_exps.weight"), {N, FF, NE}, &m.ffn_gate_exps[(size_t) l])) return false;
            if (!want_tensor(W("ffn_up_exps.weight"), {N, FF, NE}, &m.ffn_up_exps[(size_t) l])) return false;
            if (!want_tensor(W("ffn_down_exps.weight"), {FF, N, NE}, &m.ffn_down_exps[(size_t) l])) return false;
            if (g.n_expert_shared > 0) {
                const int64_t FS = FF * g.n_expert_shared;
                if (!want_tensor(W("ffn_gate_shexp.weight"), {N, FS}, &m.ffn_gate_shexp[(size_t) l])) return false;
                if (!want_tensor(W("ffn_up_shexp.weight"), {N, FS}, &m.ffn_up_shexp[(size_t) l])) return false;
                if (!want_tensor(W("ffn_down_shexp.weight"), {FS, N}, &m.ffn_down_shexp[(size_t) l])) return false;
            }
        }
    }
    return true;
}

}  // namespace m5
