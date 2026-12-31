// Zero-dependency OpenVINO IR v11 XML + BIN + NGRAPH_LITE serializer
// for Intel NPU 4 Phase 0 benchmarking.
//
// Wire format verified against OpenVINO model_serializer.cpp
// (VCLSerializerWithWeightsCopy) and intel-level-zero-npu 1.39.1:
//   [cver.major(u16), cver.minor(u16), numInputData=2(u32),
//    xmlSize(u64), xmlBytes, binSize(u64), binBytes]
#pragma once

#include "ze_graph_ext_min.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace npu_ir {

enum class Prec {
    FP16,
    W8,
    W4,
    W8A8,
};

inline const char *prec_name(Prec p) {
    switch (p) {
        case Prec::FP16: return "FP16";
        case Prec::W8:   return "W8";
        case Prec::W4:   return "W4";
        case Prec::W8A8: return "W8A8";
    }
    return "?";
}

inline bool parse_prec(const char *s, Prec &out) {
    if (!strcmp(s, "fp16") || !strcmp(s, "FP16")) { out = Prec::FP16; return true; }
    if (!strcmp(s, "w8")   || !strcmp(s, "W8"))   { out = Prec::W8;   return true; }
    if (!strcmp(s, "w4")   || !strcmp(s, "W4"))   { out = Prec::W4;   return true; }
    if (!strcmp(s, "w8a8") || !strcmp(s, "W8A8")) { out = Prec::W8A8; return true; }
    return false;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(1 - exp + 13);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t h = (mant + 0x1000u) >> 13;
    if (h >= 0x400u) {
        h = 0;
        exp++;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

struct Rng {
    uint32_t s = 0x12345678u;
    explicit Rng(uint32_t seed = 0x12345678u) : s(seed) {}
    float uniform(float lo, float hi) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    int8_t i8_sym() {
        s = s * 1664525u + 1013904223u;
        return static_cast<int8_t>(static_cast<int>((s >> 16) % 255u) - 127);
    }
    int i4_sym() {
        s = s * 1664525u + 1013904223u;
        return static_cast<int>((s >> 16) & 15u) - 8;
    }
};

struct Port {
    int layer_id;
    int port_id;
};

struct IRBuilder {
    std::string name;
    int next_id = 0;
    std::ostringstream layers;
    std::ostringstream edges;
    std::vector<uint8_t> weights;

    explicit IRBuilder(std::string n) : name(std::move(n)) {}

    static std::string dims_xml(const std::vector<int64_t> &shape) {
        std::ostringstream s;
        for (int64_t d : shape) s << "<dim>" << d << "</dim>";
        return s.str();
    }

    static std::string shape_attr(const std::vector<int64_t> &shape) {
        std::ostringstream s;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) s << ",";
            s << shape[i];
        }
        return s.str();
    }

    void add_edge(Port from, Port to) {
        edges << "<edge from-layer=\"" << from.layer_id << "\" from-port=\"" << from.port_id
              << "\" to-layer=\"" << to.layer_id << "\" to-port=\"" << to.port_id << "\"/>\n";
    }

    Port add_param(const std::string &pname, const std::string &et, const std::vector<int64_t> &shape) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << pname << "\" type=\"Parameter\" version=\"opset1\">\n"
               << "<data shape=\"" << shape_attr(shape) << "\" element_type=\"" << et << "\"/>\n"
               << "<output><port id=\"0\" precision=\"" << et << "\" names=\"" << pname << "\">"
               << dims_xml(shape) << "</port></output>\n</layer>\n";
        return {id, 0};
    }

    Port add_const(const std::string &cname, const std::string &et, const std::vector<int64_t> &shape,
                   const void *data, size_t nbytes) {
        const size_t offset = weights.size();
        const auto *bp = static_cast<const uint8_t *>(data);
        weights.insert(weights.end(), bp, bp + nbytes);
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << cname << "\" type=\"Const\" version=\"opset1\">\n"
               << "<data element_type=\"" << et << "\" shape=\"" << shape_attr(shape)
               << "\" offset=\"" << offset << "\" size=\"" << nbytes << "\"/>\n"
               << "<output><port id=\"0\" precision=\"" << et << "\">"
               << dims_xml(shape) << "</port></output>\n</layer>\n";
        return {id, 0};
    }

    Port add_const_f16(const std::string &cname, const std::vector<int64_t> &shape,
                       const std::vector<uint16_t> &vals) {
        return add_const(cname, "f16", shape, vals.data(), vals.size() * 2);
    }

    Port add_const_f16_from_f32(const std::string &cname, const std::vector<int64_t> &shape,
                                const std::vector<float> &vals) {
        std::vector<uint16_t> h(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) h[i] = f32_to_f16(vals[i]);
        return add_const_f16(cname, shape, h);
    }

    Port add_const_i64(const std::string &cname, const std::vector<int64_t> &shape,
                       const std::vector<int64_t> &vals) {
        return add_const(cname, "i64", shape, vals.data(), vals.size() * 8);
    }

    Port add_unary(const std::string &type, const std::string &ver, const std::string &uname,
                   Port in, const std::string &et, const std::vector<int64_t> &shape,
                   const std::string &data_attrs = "") {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << uname << "\" type=\"" << type
               << "\" version=\"" << ver << "\">\n";
        if (!data_attrs.empty()) layers << "<data " << data_attrs << "/>\n";
        layers << "<input><port id=\"0\" precision=\"" << et << "\">" << dims_xml(shape) << "</port></input>\n"
               << "<output><port id=\"1\" precision=\"" << et << "\">" << dims_xml(shape) << "</port></output>\n</layer>\n";
        add_edge(in, {id, 0});
        return {id, 1};
    }

    Port add_convert(const std::string &uname, Port in, const std::string &in_et,
                     const std::string &out_et, const std::vector<int64_t> &shape) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << uname << "\" type=\"Convert\" version=\"opset1\">\n"
               << "<data destination_type=\"" << out_et << "\"/>\n"
               << "<input><port id=\"0\" precision=\"" << in_et << "\">" << dims_xml(shape) << "</port></input>\n"
               << "<output><port id=\"1\" precision=\"" << out_et << "\">" << dims_xml(shape) << "</port></output>\n</layer>\n";
        add_edge(in, {id, 0});
        return {id, 1};
    }

    Port add_binary(const std::string &type, const std::string &bname,
                    Port a, const std::vector<int64_t> &a_shape,
                    Port b, const std::vector<int64_t> &b_shape,
                    const std::string &et, const std::vector<int64_t> &out_shape,
                    const std::string &data_attrs = "auto_broadcast=\"numpy\"") {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << bname << "\" type=\"" << type << "\" version=\"opset1\">\n"
               << "<data " << data_attrs << "/>\n"
               << "<input>"
               << "<port id=\"0\" precision=\"" << et << "\">" << dims_xml(a_shape) << "</port>"
               << "<port id=\"1\" precision=\"" << et << "\">" << dims_xml(b_shape) << "</port>"
               << "</input>\n"
               << "<output><port id=\"2\" precision=\"" << et << "\">" << dims_xml(out_shape) << "</port></output>\n</layer>\n";
        add_edge(a, {id, 0});
        add_edge(b, {id, 1});
        return {id, 2};
    }

    Port add_matmul(const std::string &mname,
                    Port a, const std::vector<int64_t> &a_shape,
                    Port b, const std::vector<int64_t> &b_shape,
                    const std::string &et, const std::vector<int64_t> &out_shape,
                    bool transpose_a = false, bool transpose_b = false) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << mname << "\" type=\"MatMul\" version=\"opset1\">\n"
               << "<data transpose_a=\"" << (transpose_a ? "true" : "false")
               << "\" transpose_b=\"" << (transpose_b ? "true" : "false") << "\"/>\n"
               << "<input>"
               << "<port id=\"0\" precision=\"" << et << "\">" << dims_xml(a_shape) << "</port>"
               << "<port id=\"1\" precision=\"" << et << "\">" << dims_xml(b_shape) << "</port>"
               << "</input>\n"
               << "<output><port id=\"2\" precision=\"" << et << "\">" << dims_xml(out_shape) << "</port></output>\n</layer>\n";
        add_edge(a, {id, 0});
        add_edge(b, {id, 1});
        return {id, 2};
    }

    Port add_softmax(const std::string &sname, Port in, const std::string &et,
                     const std::vector<int64_t> &shape, int axis) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << sname << "\" type=\"Softmax\" version=\"opset8\">\n"
               << "<data axis=\"" << axis << "\"/>\n"
               << "<input><port id=\"0\" precision=\"" << et << "\">" << dims_xml(shape) << "</port></input>\n"
               << "<output><port id=\"1\" precision=\"" << et << "\">" << dims_xml(shape) << "</port></output>\n</layer>\n";
        add_edge(in, {id, 0});
        return {id, 1};
    }

    Port add_mvn(const std::string &mname, Port in, Port axes_c, const std::string &et,
                 const std::vector<int64_t> &shape, size_t axes_len, float eps = 1e-5f) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << mname << "\" type=\"MVN\" version=\"opset6\">\n"
               << "<data eps=\"" << eps << "\" eps_mode=\"inside_sqrt\" normalize_variance=\"true\"/>\n"
               << "<input>"
               << "<port id=\"0\" precision=\"" << et << "\">" << dims_xml(shape) << "</port>"
               << "<port id=\"1\" precision=\"i64\"><dim>" << axes_len << "</dim></port>"
               << "</input>\n"
               << "<output><port id=\"2\" precision=\"" << et << "\">" << dims_xml(shape) << "</port></output>\n</layer>\n";
        add_edge(in, {id, 0});
        add_edge(axes_c, {id, 1});
        return {id, 2};
    }

    Port add_reshape(const std::string &rname, Port in, const std::vector<int64_t> &in_shape,
                     const std::vector<int64_t> &out_shape, const std::string &et) {
        Port pat = add_const_i64(rname + "_pat", {static_cast<int64_t>(out_shape.size())}, out_shape);
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << rname << "\" type=\"Reshape\" version=\"opset1\">\n"
               << "<data special_zero=\"false\"/>\n"
               << "<input>"
               << "<port id=\"0\" precision=\"" << et << "\">" << dims_xml(in_shape) << "</port>"
               << "<port id=\"1\" precision=\"i64\"><dim>" << out_shape.size() << "</dim></port>"
               << "</input>\n"
               << "<output><port id=\"2\" precision=\"" << et << "\">" << dims_xml(out_shape) << "</port></output>\n</layer>\n";
        add_edge(in, {id, 0});
        add_edge(pat, {id, 1});
        return {id, 2};
    }

    Port add_transpose(const std::string &tname, Port in, const std::vector<int64_t> &in_shape,
                       const std::vector<int64_t> &perm, const std::vector<int64_t> &out_shape,
                       const std::string &et) {
        Port ord = add_const_i64(tname + "_ord", {static_cast<int64_t>(perm.size())}, perm);
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << tname << "\" type=\"Transpose\" version=\"opset1\">\n"
               << "<input>"
               << "<port id=\"0\" precision=\"" << et << "\">" << dims_xml(in_shape) << "</port>"
               << "<port id=\"1\" precision=\"i64\"><dim>" << perm.size() << "</dim></port>"
               << "</input>\n"
               << "<output><port id=\"2\" precision=\"" << et << "\">" << dims_xml(out_shape) << "</port></output>\n</layer>\n";
        add_edge(in, {id, 0});
        add_edge(ord, {id, 1});
        return {id, 2};
    }

    Port add_fake_quantize(const std::string &fname, Port in, const std::vector<int64_t> &in_shape,
                           Port in_lo, const std::vector<int64_t> &lo_shape,
                           Port in_hi, const std::vector<int64_t> &hi_shape,
                           Port out_lo, Port out_hi,
                           const std::string &et, int levels = 256) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << fname << "\" type=\"FakeQuantize\" version=\"opset1\">\n"
               << "<data levels=\"" << levels << "\" auto_broadcast=\"numpy\"/>\n"
               << "<input>"
               << "<port id=\"0\" precision=\"" << et << "\">" << dims_xml(in_shape) << "</port>"
               << "<port id=\"1\" precision=\"" << et << "\">" << dims_xml(lo_shape) << "</port>"
               << "<port id=\"2\" precision=\"" << et << "\">" << dims_xml(hi_shape) << "</port>"
               << "<port id=\"3\" precision=\"" << et << "\">" << dims_xml(lo_shape) << "</port>"
               << "<port id=\"4\" precision=\"" << et << "\">" << dims_xml(hi_shape) << "</port>"
               << "</input>\n"
               << "<output><port id=\"5\" precision=\"" << et << "\">" << dims_xml(in_shape) << "</port></output>\n</layer>\n";
        add_edge(in, {id, 0});
        add_edge(in_lo, {id, 1});
        add_edge(in_hi, {id, 2});
        add_edge(out_lo, {id, 3});
        add_edge(out_hi, {id, 4});
        return {id, 5};
    }

    Port add_sdpa(const std::string &sname, Port q, Port k, Port v,
                  const std::vector<int64_t> &qkv_shape, const std::string &et) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << sname << "\" type=\"ScaledDotProductAttention\" version=\"opset13\">\n"
               << "<data causal=\"false\"/>\n"
               << "<input>"
               << "<port id=\"0\" precision=\"" << et << "\">" << dims_xml(qkv_shape) << "</port>"
               << "<port id=\"1\" precision=\"" << et << "\">" << dims_xml(qkv_shape) << "</port>"
               << "<port id=\"2\" precision=\"" << et << "\">" << dims_xml(qkv_shape) << "</port>"
               << "</input>\n"
               << "<output><port id=\"3\" precision=\"" << et << "\">" << dims_xml(qkv_shape) << "</port></output>\n</layer>\n";
        add_edge(q, {id, 0});
        add_edge(k, {id, 1});
        add_edge(v, {id, 2});
        return {id, 3};
    }

    // Adds a constant weight matrix [N, K] (row-major) in the requested precision and returns
    // the MatMul result X [M, K] @ W^T [K, N] -> [M, N].
    // If out_w_f32 is non-null, writes the effective FP32 weights for small-shape reference checking.
    Port add_linear(const std::string &lname, Port x, int64_t M, int64_t K, int64_t N,
                    Prec prec, Rng &rng, float w_range = 0.08f,
                    std::vector<float> *out_w_f32 = nullptr) {
        const size_t elems = static_cast<size_t>(N) * static_cast<size_t>(K);
        if (prec == Prec::FP16) {
            std::vector<uint16_t> wh(elems);
            if (out_w_f32) out_w_f32->resize(elems);
            for (size_t i = 0; i < elems; ++i) {
                const uint16_t h = f32_to_f16(rng.uniform(-w_range, w_range));
                wh[i] = h;
                if (out_w_f32) (*out_w_f32)[i] = f16_to_f32(h);
            }
            Port cw = add_const_f16(lname + "_w", {N, K}, wh);
            return add_matmul(lname + "_mm", x, {M, K}, cw, {N, K}, "f16", {M, N}, false, true);
        }
        if (prec == Prec::W8) {
            std::vector<int8_t> wi(elems);
            std::vector<uint16_t> sh(static_cast<size_t>(N));
            if (out_w_f32) out_w_f32->resize(elems);
            for (int64_t n = 0; n < N; ++n) {
                const uint16_t sc_h = f32_to_f16((w_range / 127.0f) * (0.7f + 0.6f * rng.uniform(0.0f, 1.0f)));
                const float sc_f = f16_to_f32(sc_h);
                sh[static_cast<size_t>(n)] = sc_h;
                for (int64_t k = 0; k < K; ++k) {
                    const int8_t q = rng.i8_sym();
                    const size_t idx = static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k);
                    wi[idx] = q;
                    if (out_w_f32) (*out_w_f32)[idx] = static_cast<float>(q) * sc_f;
                }
            }
            Port cw = add_const(lname + "_wi8", "i8", {N, K}, wi.data(), wi.size());
            Port cf = add_convert(lname + "_wf16", cw, "i8", "f16", {N, K});
            Port cs = add_const_f16(lname + "_sc", {N, 1}, sh);
            Port ws = add_binary("Multiply", lname + "_ws", cf, {N, K}, cs, {N, 1}, "f16", {N, K});
            return add_matmul(lname + "_mm", x, {M, K}, ws, {N, K}, "f16", {M, N}, false, true);
        }
        if (prec == Prec::W4) {
            std::vector<uint8_t> wi4(elems / 2, 0);
            std::vector<uint16_t> sh(static_cast<size_t>(N));
            if (out_w_f32) out_w_f32->resize(elems);
            for (int64_t n = 0; n < N; ++n) {
                const uint16_t sc_h = f32_to_f16((w_range / 8.0f) * (0.7f + 0.6f * rng.uniform(0.0f, 1.0f)));
                const float sc_f = f16_to_f32(sc_h);
                sh[static_cast<size_t>(n)] = sc_h;
                for (int64_t k = 0; k < K; ++k) {
                    const int q = rng.i4_sym(); // [-8, 7]
                    const size_t idx = static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k);
                    const uint8_t nib = static_cast<uint8_t>(q & 0xF);
                    if ((idx & 1) == 0) wi4[idx >> 1] = nib;
                    else wi4[idx >> 1] |= static_cast<uint8_t>(nib << 4);
                    if (out_w_f32) (*out_w_f32)[idx] = static_cast<float>(q) * sc_f;
                }
            }
            Port cw = add_const(lname + "_wi4", "i4", {N, K}, wi4.data(), wi4.size());
            Port cf = add_convert(lname + "_wf16", cw, "i4", "f16", {N, K});
            Port cs = add_const_f16(lname + "_sc", {N, 1}, sh);
            Port ws = add_binary("Multiply", lname + "_ws", cf, {N, K}, cs, {N, 1}, "f16", {N, K});
            return add_matmul(lname + "_mm", x, {M, K}, ws, {N, K}, "f16", {M, N}, false, true);
        }
        // Prec::W8A8 (FakeQuantize 256 levels on activation and weight)
        std::vector<uint16_t> wh(elems);
        if (out_w_f32) out_w_f32->resize(elems);
        for (size_t i = 0; i < elems; ++i) {
            const uint16_t h = f32_to_f16(rng.uniform(-w_range, w_range));
            wh[i] = h;
            if (out_w_f32) (*out_w_f32)[i] = f16_to_f32(h);
        }
        Port xlo = add_const_f16_from_f32(lname + "_xlo", {1, 1}, {-1.0f});
        Port xhi = add_const_f16_from_f32(lname + "_xhi", {1, 1}, {1.0f});
        Port fqx = add_fake_quantize(lname + "_fqx", x, {M, K}, xlo, {1, 1}, xhi, {1, 1}, xlo, xhi, "f16", 256);

        Port cw = add_const_f16(lname + "_w", {N, K}, wh);
        Port wlo = add_const_f16_from_f32(lname + "_wlo", {1, 1}, {-w_range});
        Port whi = add_const_f16_from_f32(lname + "_whi", {1, 1}, {w_range});
        Port fqw = add_fake_quantize(lname + "_fqw", cw, {N, K}, wlo, {1, 1}, whi, {1, 1}, wlo, whi, "f16", 256);
        return add_matmul(lname + "_mm", fqx, {M, K}, fqw, {N, K}, "f16", {M, N}, false, true);
    }

    void add_result(const std::string &rname, Port in, const std::string &et,
                    const std::vector<int64_t> &shape) {
        const int id = next_id++;
        layers << "<layer id=\"" << id << "\" name=\"" << rname << "\" type=\"Result\" version=\"opset1\">\n"
               << "<input><port id=\"0\" precision=\"" << et << "\">" << dims_xml(shape) << "</port></input>\n</layer>\n";
        add_edge(in, {id, 0});
    }

    std::string build_xml() const {
        std::ostringstream x;
        x << "<?xml version=\"1.0\"?>\n"
          << "<net name=\"" << name << "\" version=\"11\">\n"
          << "<layers>\n" << layers.str() << "</layers>\n"
          << "<edges>\n" << edges.str() << "</edges>\n"
          << "<rt_info>\n"
          << "<is_new_api value=\"true\"/>\n"
          << "<use_indices_for_io_metadata value=\"true\"/>\n"
          << "<version value=\"11\"/>\n"
          << "</rt_info>\n"
          << "</net>\n";
        return x.str();
    }

    std::vector<uint8_t> pack_ngraph_lite(ze_graph_compiler_version_info_t ver) const {
        const std::string xml = build_xml();
        const uint32_t num_inputs = 2;
        const uint64_t xml_sz = xml.size();
        const uint64_t bin_sz = weights.size();
        std::vector<uint8_t> buf(sizeof(ver) + sizeof(num_inputs) + sizeof(xml_sz) + xml_sz + sizeof(bin_sz) + bin_sz);
        size_t off = 0;
        std::memcpy(buf.data() + off, &ver, sizeof(ver)); off += sizeof(ver);
        std::memcpy(buf.data() + off, &num_inputs, sizeof(num_inputs)); off += sizeof(num_inputs);
        std::memcpy(buf.data() + off, &xml_sz, sizeof(xml_sz)); off += sizeof(xml_sz);
        std::memcpy(buf.data() + off, xml.data(), xml_sz); off += xml_sz;
        std::memcpy(buf.data() + off, &bin_sz, sizeof(bin_sz)); off += sizeof(bin_sz);
        if (bin_sz) std::memcpy(buf.data() + off, weights.data(), bin_sz);
        return buf;
    }
};

// ---------------- High-level Graph Builders ----------------

inline IRBuilder build_scale_add(int64_t rows, int64_t cols) {
    IRBuilder ir("scale_add");
    Port px = ir.add_param("x", "f16", {rows, cols});
    Port c2 = ir.add_const_f16_from_f32("c2", {1, 1}, {2.0f});
    Port c1 = ir.add_const_f16_from_f32("c1", {1, 1}, {1.0f});
    Port mul = ir.add_binary("Multiply", "mul", px, {rows, cols}, c2, {1, 1}, "f16", {rows, cols});
    Port add = ir.add_binary("Add", "add", mul, {rows, cols}, c1, {1, 1}, "f16", {rows, cols});
    ir.add_result("y", add, "f16", {rows, cols});
    return ir;
}

inline IRBuilder build_matmul(int64_t M, int64_t K, int64_t N, Prec prec,
                              uint32_t seed = 101u, std::vector<float> *out_w = nullptr) {
    Rng rng(seed);
    IRBuilder ir("matmul_" + std::string(prec_name(prec)));
    Port px = ir.add_param("x", "f16", {M, K});
    const float wr = (prec == Prec::W8A8) ? 0.5f : 0.08f;
    Port y = ir.add_linear("lin", px, M, K, N, prec, rng, wr, out_w);
    ir.add_result("y", y, "f16", {M, N});
    return ir;
}

inline IRBuilder build_swiglu_mlp(int64_t M, int64_t H, int64_t I, Prec prec,
                                  uint32_t seed = 202u,
                                  std::vector<float> *out_wg = nullptr,
                                  std::vector<float> *out_wu = nullptr,
                                  std::vector<float> *out_wd = nullptr) {
    Rng rng(seed);
    IRBuilder ir("swiglu_" + std::string(prec_name(prec)));
    Port px = ir.add_param("x", "f16", {M, H});
    const float wr = (prec == Prec::W8A8) ? 0.2f : 0.08f;
    Port mg = ir.add_linear("gate", px, M, H, I, prec, rng, wr, out_wg);
    Port sg = ir.add_unary("Swish", "opset4", "silu", mg, "f16", {M, I});
    Port mu = ir.add_linear("up", px, M, H, I, prec, rng, wr, out_wu);
    Port prod = ir.add_binary("Multiply", "prod", sg, {M, I}, mu, {M, I}, "f16", {M, I});
    Port md = ir.add_linear("down", prod, M, I, H, prec, rng, wr, out_wd);
    ir.add_result("y", md, "f16", {M, H});
    return ir;
}

// Builds a static ViT/SigLIP transformer block stack: [1, S, D] -> [1, S, D].
// Uses MVN v6 LayerNorm, QKV MatMul, ScaledDotProductAttention (opset13) or explicit
// QK^T/scale/Softmax/PV, output projection, residual, LN2, GELU(ERF) MLP, residual.
inline IRBuilder build_vit_stack(int n_layers, int64_t S, int64_t D, int64_t H, int64_t HD, int64_t MLP,
                                 Prec prec, bool use_sdpa = true, uint32_t seed = 303u) {
    Rng rng(seed);
    IRBuilder ir("vit_stack_" + std::to_string(n_layers) + "l_" + std::string(prec_name(prec)));
    Port cur = ir.add_param("x", "f16", {1, S, D});
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
    const float wr = 0.04f;

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "l" + std::to_string(l) + "_";
        Port axes1 = ir.add_const_i64(p + "ln1_ax", {1}, {-1});
        Port ln1 = ir.add_mvn(p + "ln1", cur, axes1, "f16", {1, S, D}, 1, 1e-5f);
        std::vector<float> g1(static_cast<size_t>(D), 1.0f), b1(static_cast<size_t>(D), 0.0f);
        ln1 = ir.add_binary("Multiply", p + "ln1_m", ln1, {1, S, D},
                            ir.add_const_f16_from_f32(p + "ln1_g", {1, 1, D}, g1), {1, 1, D}, "f16", {1, S, D});
        ln1 = ir.add_binary("Add", p + "ln1_a", ln1, {1, S, D},
                            ir.add_const_f16_from_f32(p + "ln1_b", {1, 1, D}, b1), {1, 1, D}, "f16", {1, S, D});
        Port n1_2d = ir.add_reshape(p + "n1_2d", ln1, {1, S, D}, {S, D}, "f16");

        Port q2 = ir.add_linear(p + "q", n1_2d, S, D, D, prec, rng, wr);
        Port k2 = ir.add_linear(p + "k", n1_2d, S, D, D, prec, rng, wr);
        Port v2 = ir.add_linear(p + "v", n1_2d, S, D, D, prec, rng, wr);

        Port q4 = ir.add_transpose(p + "qt", ir.add_reshape(p + "qr", q2, {S, D}, {1, S, H, HD}, "f16"),
                                   {1, S, H, HD}, {0, 2, 1, 3}, {1, H, S, HD}, "f16");
        Port k4 = ir.add_transpose(p + "kt", ir.add_reshape(p + "kr", k2, {S, D}, {1, S, H, HD}, "f16"),
                                   {1, S, H, HD}, {0, 2, 1, 3}, {1, H, S, HD}, "f16");
        Port v4 = ir.add_transpose(p + "vt", ir.add_reshape(p + "vr", v2, {S, D}, {1, S, H, HD}, "f16"),
                                   {1, S, H, HD}, {0, 2, 1, 3}, {1, H, S, HD}, "f16");

        Port ao4;
        if (use_sdpa) {
            ao4 = ir.add_sdpa(p + "sdpa", q4, k4, v4, {1, H, S, HD}, "f16");
        } else {
            Port sc = ir.add_matmul(p + "qk", q4, {1, H, S, HD}, k4, {1, H, S, HD},
                                    "f16", {1, H, S, S}, false, true);
            Port cs = ir.add_const_f16_from_f32(p + "sc", {1, 1, 1, 1}, {inv_sqrt_hd});
            sc = ir.add_binary("Multiply", p + "qks", sc, {1, H, S, S}, cs, {1, 1, 1, 1},
                               "f16", {1, H, S, S});
            Port pr = ir.add_softmax(p + "sm", sc, "f16", {1, H, S, S}, -1);
            ao4 = ir.add_matmul(p + "pv", pr, {1, H, S, S}, v4, {1, H, S, HD},
                                "f16", {1, H, S, HD}, false, false);
        }
        Port ao3 = ir.add_reshape(p + "ao3",
                                  ir.add_transpose(p + "aot", ao4, {1, H, S, HD}, {0, 2, 1, 3},
                                                   {1, S, H, HD}, "f16"),
                                  {1, S, H, HD}, {S, D}, "f16");
        Port po = ir.add_reshape(p + "po", ir.add_linear(p + "proj", ao3, S, D, D, prec, rng, wr),
                                 {S, D}, {1, S, D}, "f16");
        Port r1 = ir.add_binary("Add", p + "res1", cur, {1, S, D}, po, {1, S, D}, "f16", {1, S, D});

        Port axes2 = ir.add_const_i64(p + "ln2_ax", {1}, {-1});
        Port ln2 = ir.add_mvn(p + "ln2", r1, axes2, "f16", {1, S, D}, 1, 1e-5f);
        std::vector<float> g2(static_cast<size_t>(D), 1.0f), b2(static_cast<size_t>(D), 0.0f);
        ln2 = ir.add_binary("Multiply", p + "ln2_m", ln2, {1, S, D},
                            ir.add_const_f16_from_f32(p + "ln2_g", {1, 1, D}, g2), {1, 1, D}, "f16", {1, S, D});
        ln2 = ir.add_binary("Add", p + "ln2_a", ln2, {1, S, D},
                            ir.add_const_f16_from_f32(p + "ln2_b", {1, 1, D}, b2), {1, 1, D}, "f16", {1, S, D});
        Port n2_2d = ir.add_reshape(p + "n2_2d", ln2, {1, S, D}, {S, D}, "f16");

        Port h1 = ir.add_linear(p + "fc1", n2_2d, S, D, MLP, prec, rng, wr);
        h1 = ir.add_unary("Gelu", "opset7", p + "gelu", h1, "f16", {S, MLP},
                          "approximation_mode=\"ERF\"");
        Port h2 = ir.add_reshape(p + "h2", ir.add_linear(p + "fc2", h1, S, MLP, D, prec, rng, wr),
                                 {S, D}, {1, S, D}, "f16");
        cur = ir.add_binary("Add", p + "res2", r1, {1, S, D}, h2, {1, S, D}, "f16", {1, S, D});
    }
    ir.add_result("y", cur, "f16", {1, S, D});
    return ir;
}

// ---------------- CPU FP32 reference helpers ----------------

inline std::vector<float> ref_matmul(const std::vector<float> &X, const std::vector<float> &W,
                                     int M, int K, int N) {
    std::vector<float> Y(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            const float *xr = &X[static_cast<size_t>(m) * static_cast<size_t>(K)];
            const float *wr = &W[static_cast<size_t>(n) * static_cast<size_t>(K)];
            for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
            Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
        }
    }
    return Y;
}

inline std::vector<float> ref_swiglu(const std::vector<float> &X,
                                     const std::vector<float> &Wg,
                                     const std::vector<float> &Wu,
                                     const std::vector<float> &Wd,
                                     int M, int H, int I) {
    auto G = ref_matmul(X, Wg, M, H, I);
    auto U = ref_matmul(X, Wu, M, H, I);
    std::vector<float> A(G.size());
    for (size_t i = 0; i < G.size(); ++i) A[i] = (G[i] / (1.0f + std::exp(-G[i]))) * U[i];
    return ref_matmul(A, Wd, M, I, H);
}

struct ErrStats {
    float max_abs = 0.0f;
    float rmse = 0.0f;
    float rel_l2 = 0.0f;
};

inline ErrStats compare_f16(const uint16_t *got, const std::vector<float> &ref) {
    float max_a = 0.0f;
    double sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = f16_to_f32(got[i]);
        const float r = ref[i];
        const float d = std::fabs(g - r);
        if (d > max_a) max_a = d;
        sq += static_cast<double>(d) * static_cast<double>(d);
        ref_sq += static_cast<double>(r) * static_cast<double>(r);
    }
    const float rmse = static_cast<float>(std::sqrt(sq / static_cast<double>(ref.size())));
    const float rel = (ref_sq > 0.0) ? static_cast<float>(std::sqrt(sq / ref_sq)) : 0.0f;
    return {max_a, rmse, rel};
}

inline double matmul_flops(int64_t M, int64_t K, int64_t N) {
    return 2.0 * static_cast<double>(M) * static_cast<double>(K) * static_cast<double>(N);
}

inline double swiglu_flops(int64_t M, int64_t H, int64_t I) {
    return 3.0 * matmul_flops(M, H, I);
}

inline double vit_layer_flops(int64_t S, int64_t D, int64_t MLP) {
    // Q, K, V, Proj (4 * 2*S*D*D) + QK^T & PV (2 * 2*S*S*D) + FC1 & FC2 (2 * 2*S*D*MLP)
    const double qkv_o = 4.0 * matmul_flops(S, D, D);
    const double attn = 2.0 * 2.0 * static_cast<double>(S) * static_cast<double>(S) * static_cast<double>(D);
    const double mlp = 2.0 * matmul_flops(S, D, MLP);
    return qkv_o + attn + mlp;
}

} // namespace npu_ir
