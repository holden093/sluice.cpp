// Compares two ref_dump outputs (a test against its reference, or the reference against itself with other kernels: the noise gauge) the way
// tests/compare_logits.py does, but fast enough for the long prompts, per layer, per token and per position.
//
// Usage: ref_compare A B n_vocab n_embd n_routed [options]
//   A is the test (sluice, or the noise run), B the reference. Both are ref_dump prefixes: <prefix>.logits, .layers (+ .layers.idx), .experts.
//   --streams S     residual streams of a token (default 1; Qwen4: 4). A layer record is rows of n_embd floats; S rows are one token, so a token's
//                   vector has S * n_embd values and the cosines below are taken over all of it.
//   --noise N       a third dump, the same reference with other kernels (GGML_CPU_TILED_MM=0 or another ubatch); may be given several times (the worst of them
//                   counts: the largest deviation, the smallest share). Turns the report into a verdict:
//   --factor F      (default 2) a deviation of A against B may be F times the deviation of N against B ...
//   --floor X       (default 1e-6) ... plus this much (the noise is zero for identical dumps)
//   --cut L         the per-layer limits apply to the layers 0..L only (default: every layer)
//   --margin M      (default 0.05) routing and top-token shares may fall M below the noise's
//   --median-only  with --layers-only: judge only the median per-token deviation of each layer (no p1, no routing share): the median is not moved by the few tokens whose routing or
//                   selection flips at a near tie, so a small error in a layer that is the same for every token (Q4T: a 1% attention scale) shows in it (docs/dev/testing.md, Qwen4 tiny)
//   --layers-only   judge the layers (per-layer deviation and routing share, layers 0..cut) only: the logits files are not read and the output checks are left out (a test run whose
//                   later layers are not finished, Q4.4: the n-gram layer is a stub)
//
// Report (always): the legacy lines (routing match as exact sets, min layer cosine over rows of n_embd, min logit cosine, top token match, max |logit diff|),
// the layer table by row, then
//   per layer, over the tokens of that layer: minimum, 1st percentile (the sorted value at index floor(0.01 * (n - 1)): the minimum for fewer than 101 tokens)
//     and median of the per-token cosine, and the deviation d = 1 - cosine at those points;
//   per position: logit cosine, KL(softmax(B) || softmax(A)) in nats, top token equal; median and maximum over the positions;
//   routing: the groups (a token at a layer) where A and B choose the same experts, differ by one expert, by more; per layer the share with at most one.
// Verdict (with --noise): for each layer <= cut: median d and p1 d of A <= F * those of N + X, and the share of the layer's routing groups with at most one
//   differing expert >= N's - M; for the positions: median and max KL and (1 - logit cosine)
//   <= F * N's + X, top-token share >= N's - M; routing: share of groups with at most one differing expert >= N's - M. Prints PASS or FAIL, exit status 1 on FAIL.
// --allow "CHECK=FACTOR" gives the one named check (as printed) its own F, below 8 (rule 5(b)); --supported "CHECK=RATIO" passes the one named deviation check up to RATIO times its limit (1 < RATIO
//   < 8). --exempt LAYER:TOKEN:REF:TEST[:LAST] leaves that token out of A's cosines in layers LAYER to LAST (default LAYER) when A and B differ at LAYER by exactly the expert REF -> TEST (a
//   recorded router near tie and its downstream). All are printed; a bad value or a name no check has is exit status 2.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// A dump file as a read-only mapping, not a copy: the layer dumps of a long prompt are 10 to 26 GB each, and the page cache can drop what has been read.
template <class T> struct mapped {
    const T *p = nullptr;
    size_t n = 0;
    const T *data() const { return p; }
    size_t size() const { return n; }
    const T &operator[](size_t i) const { return p[i]; }
};

template <class T> static mapped<T> load(const std::string &path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { perror(path.c_str()); exit(1); }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror(path.c_str()); exit(1); }
    mapped<T> m;
    m.n = (size_t)st.st_size / sizeof(T);
    if (m.n) {
        void *base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { perror(path.c_str()); exit(1); }
        m.p = (const T *)base;
    }
    close(fd);
    return m;
}

static double cosine(const float *a, const float *b, size_t n, double *rel) {
    double dot = 0, na = 0, nb = 0, dd = 0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
        const double d = (double)a[i] - b[i];
        dd += d * d;
    }
    if (rel) *rel = nb > 0 ? std::sqrt(dd / nb) : 0.0;
    if (na == 0 && nb == 0) return 1.0; // two zero vectors are the same
    return na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : 0.0;
}

struct rec { int layer; size_t rows; size_t tokens; };

// The records of a dump: layer number, rows of n_embd floats and tokens (rows / streams).
static std::vector<rec> records(const std::string &prefix, size_t ne, size_t streams, size_t total_floats) {
    std::vector<rec> recs;
    std::ifstream in(prefix + ".layers.idx");
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream is(line);
        std::string name;
        long long n0 = 0, n1 = 1, n2 = 1, n3 = 1;
        is >> name >> n0 >> n1 >> n2 >> n3;
        if (!n0 || (size_t)n0 % ne) continue;
        const size_t rows = (size_t)(n0 / (long long)ne * n1 * n2 * n3);
        const size_t dash = name.rfind('-');
        const int layer = dash == std::string::npos ? -1 : atoi(name.c_str() + dash + 1);
        recs.push_back({layer, rows, rows / streams});
    }
    if (recs.empty()) recs.push_back({0, total_floats / ne, total_floats / ne / streams});
    return recs;
}

static double pct(const std::vector<double> &sorted, double q) { return sorted[(size_t)(q * (double)(sorted.size() - 1))]; }

struct layer_stats { double mn = 0, p1 = 0, med = 0; size_t tokens = 0, argmin = 0, below = 0; }; // argmin: the token of the minimum; below: tokens with cosine < 0.9
struct metrics {
    std::map<int, layer_stats> layers;
    double kl_med = 0, kl_max = 0, dl_med = 0, dl_max = 0, top = 0, route_le1 = 0, route_exact = 0;
    size_t positions = 0, groups = 0;
    std::map<int, double> route_layer;
};

// The tokens of each layer in the order of the dump, so two dumps made with other ubatch sizes line up token by token.
template <class T> static std::map<int, std::vector<const T *>> by_layer(const std::vector<rec> &recs, const mapped<T> &data, size_t per_token) {
    std::map<int, std::vector<const T *>> m;
    size_t off = 0;
    for (const auto &r : recs) {
        for (size_t t = 0; t < r.tokens; t++) m[r.layer].push_back(&data[off + t * per_token]);
        off += r.tokens * per_token;
    }
    if (off != data.size()) { printf("FAIL: the records cover %zu values, the file has %zu\n", off, data.size()); exit(1); }
    return m;
}

static bool layers_only = false, median_only = false;

// Q4.12k-b2: one record left out of the per-layer cosines of the tested dump (never of the noise): token `token` (the reference's index) of layer `layer`, and only when the two dumps differ there
// by exactly the recorded expert swap (the reference routes `ref` where the tested dump routes `test`).
struct exemption { int layer; size_t token; int32_t ref, test; int last; }; // layers layer..last; the swap is checked at `layer`
static std::vector<exemption> exemptions;

// true when ex applies: e = the tested dump's experts of the token, r = the reference's.
static bool swapped(const exemption &ex, const int32_t *e, const int32_t *r, size_t nr) {
    size_t test_only = 0, ref_only = 0;
    bool has_test = false, has_ref = false;
    for (size_t i = 0; i < nr; i++) {
        bool in_r = false, in_e = false;
        for (size_t j = 0; j < nr; j++) { in_r |= e[i] == r[j]; in_e |= r[i] == e[j]; }
        if (!in_r) { test_only++; has_test |= e[i] == ex.test; }
        if (!in_e) { ref_only++; has_ref |= r[i] == ex.ref; }
    }
    return test_only == 1 && ref_only == 1 && has_test && has_ref;
}

static metrics measure(const std::string &a, const std::string &b, size_t nv, size_t ne, size_t nr, size_t streams, bool quiet) {
    metrics m;
    const size_t tl = ne * streams;
    const auto la = load<float>(a + ".layers"), lb = load<float>(b + ".layers");
    const auto ra = records(a, ne, streams, la.size()), rb = records(b, ne, streams, lb.size());
    const auto ta = by_layer(ra, la, tl), tb = by_layer(rb, lb, tl);
    if (ta.size() != tb.size()) { printf("FAIL: %zu layers against %zu\n", ta.size(), tb.size()); exit(1); }

    double min_row = 2;
    std::map<int, std::vector<double>> row_cos, row_rel, tok_cos;
    for (const auto &kv : ta) {
        const auto it = tb.find(kv.first);
        if (it == tb.end()) { printf("FAIL: layer %d is missing\n", kv.first); exit(1); }
        // Equal counts line up from the start. Dumps made with other ubatch sizes keep different numbers of rows of the last layer (the graph crops the rows
        // that produce no output), so the tokens are lined up from the end: the last prompt token and the generated ones.
        const size_t n = std::min(kv.second.size(), it->second.size());
        const size_t oa = kv.second.size() - n, ob = it->second.size() - n;
        for (size_t k = 0; k < n; k++) {
            bool left_out = false;
            for (const exemption &ex : exemptions) {
                if (quiet || kv.first < ex.layer || kv.first > ex.last || ex.token != ob + k) continue;
                const auto ea = load<int32_t>(a + ".experts"), eb = load<int32_t>(b + ".experts");
                const auto xa = by_layer(ra, ea, nr), xb = by_layer(rb, eb, nr);
                const auto &ta_e = xa.at(ex.layer), &tb_e = xb.at(ex.layer); // the swap is where the token's path left the reference's
                const size_t ne_l = std::min(ta_e.size(), tb_e.size()), at = ex.token - (tb_e.size() - ne_l);
                const double c = cosine(kv.second[oa + k], it->second[ob + k], tl, nullptr);
                left_out = ex.token >= tb_e.size() - ne_l && at < ne_l && swapped(ex, ta_e[ta_e.size() - ne_l + at], tb_e[tb_e.size() - ne_l + at], nr);
                if (left_out) printf("exempted: layer %d token %zu (1-cos %.4e; at layer %d the reference's expert %d is %d here)\n", kv.first, ex.token, 1 - c, ex.layer, ex.ref, ex.test);
                else printf("exemption not applied: layer %d token %zu: layer %d does not differ by expert %d -> %d\n", kv.first, ex.token, ex.layer, ex.ref, ex.test);
            }
            if (!left_out) tok_cos[kv.first].push_back(cosine(kv.second[oa + k], it->second[ob + k], tl, nullptr));
            for (size_t s = 0; s < streams; s++) {
                double rel;
                const double c = cosine(kv.second[oa + k] + s * ne, it->second[ob + k] + s * ne, ne, &rel);
                row_cos[kv.first].push_back(c);
                row_rel[kv.first].push_back(rel);
                min_row = std::min(min_row, c);
            }
        }
    }
    for (auto &kv : tok_cos) {
        auto v = kv.second;
        size_t arg = 0, below = 0;
        for (size_t k = 0; k < v.size(); k++) {
            if (v[k] < v[arg]) arg = k;
            below += v[k] < 0.9;
        }
        std::sort(v.begin(), v.end());
        m.layers[kv.first] = {v[0], pct(v, 0.01), v[v.size() / 2], v.size(), arg, below};
    }

    // logits per position
    if (layers_only) m.top = 1;
    const auto ga = layers_only ? mapped<float>() : load<float>(a + ".logits"), gb = layers_only ? mapped<float>() : load<float>(b + ".logits");
    if (ga.size() != gb.size()) { printf("FAIL: logits length %zu differs from %zu\n", ga.size(), gb.size()); exit(1); }
    const size_t steps = layers_only ? 0 : ga.size() / nv;
    std::vector<double> kl, dl;
    size_t top_same = 0;
    double logit_cos = 1.0, maxabs = 0;
    for (size_t s = 0; s < steps; s++) {
        const float *x = &ga[s * nv], *y = &gb[s * nv];
        const double c = cosine(x, y, nv, nullptr);
        logit_cos = std::min(logit_cos, c);
        dl.push_back(1.0 - c);
        size_t tx = 0, ty = 0;
        for (size_t i = 0; i < nv; i++) {
            maxabs = std::max(maxabs, (double)std::fabs(x[i] - y[i]));
            if (x[i] > x[tx]) tx = i;
            if (y[i] > y[ty]) ty = i;
        }
        top_same += tx == ty;
        // KL(softmax(y) || softmax(x)): the reference y is the distribution that x approximates
        const double mx = x[tx], my = y[ty];
        double zx = 0, zy = 0;
        for (size_t i = 0; i < nv; i++) { zx += std::exp((double)x[i] - mx); zy += std::exp((double)y[i] - my); }
        const double lzx = std::log(zx) + mx, lzy = std::log(zy) + my;
        double k = 0;
        for (size_t i = 0; i < nv; i++) {
            const double lp = (double)y[i] - lzy, lq = (double)x[i] - lzx;
            k += std::exp(lp) * (lp - lq);
        }
        kl.push_back(std::max(k, 0.0));
    }
    if (!layers_only) {
        std::sort(kl.begin(), kl.end());
        std::sort(dl.begin(), dl.end());
        m.positions = steps;
        m.kl_med = kl[kl.size() / 2];
        m.kl_max = kl.back();
        m.dl_med = dl[dl.size() / 2];
        m.dl_max = dl.back();
        m.top = (double)top_same / (double)steps;
    }

    // routing: the groups of a layer are its tokens, in the order of the dump
    const auto ea = load<int32_t>(a + ".experts"), eb = load<int32_t>(b + ".experts");
    size_t exact = 0, le1 = 0, groups = 0;
    std::vector<size_t> by_diff(nr + 1, 0);
    std::map<int, std::pair<size_t, size_t>> per_layer; // layer -> (groups, with at most one differing)
    {
        const auto xa = by_layer(ra, ea, nr), xb = by_layer(rb, eb, nr);
        for (const auto &kv : xa) {
            const auto it = xb.find(kv.first);
            if (it == xb.end()) { printf("FAIL: layer %d routes nothing in the second dump\n", kv.first); exit(1); }
            const size_t n = std::min(kv.second.size(), it->second.size());
            const size_t oa = kv.second.size() - n, ob = it->second.size() - n; // from the end, as the layer records above
            for (size_t k = 0; k < n; k++) {
                size_t common = 0;
                for (size_t i = 0; i < nr; i++)
                    for (size_t j = 0; j < nr; j++) common += kv.second[oa + k][i] == it->second[ob + k][j];
                const size_t diff = nr - std::min(common, nr);
                by_diff[diff]++;
                exact += diff == 0;
                le1 += diff <= 1;
                groups++;
                per_layer[kv.first].first++;
                per_layer[kv.first].second += diff <= 1;
            }
        }
    }
    m.groups = groups;
    m.route_exact = (double)exact / (double)groups;
    m.route_le1 = (double)le1 / (double)groups;
    for (auto &kv : per_layer) m.route_layer[kv.first] = (double)kv.second.second / (double)kv.second.first;

    if (!quiet) {
        printf("routing match   %.4f (%zu of %zu groups, exact sets)\n", m.route_exact, exact, groups);
        printf("min layer cos   %.6f (rows of n_embd)\n", min_row);
        printf("min logit cos   %.6f\n", logit_cos);
        printf("top token match %.4f (%zu steps)\n", m.top, steps);
        printf("max |logit diff| %.5f\n", maxabs);
        printf("routing groups by differing experts:");
        for (size_t d = 0; d <= nr; d++) printf(" %zu:%zu", d, by_diff[d]);
        printf("\nrouting at most one differing %.4f; by layer:", m.route_le1);
        for (auto &kv : m.route_layer) printf(" L%d %.3f", kv.first, kv.second);
        printf("\nlayer table by row (layer, rows, min / p1 / median row cosine, median / max relative row difference):\n");
        for (auto &kv : row_cos) {
            auto c = kv.second, r = row_rel[kv.first];
            std::sort(c.begin(), c.end());
            std::sort(r.begin(), r.end());
            printf("  L%-3d %6zu %.6f %.6f %.6f %.3e %.3e\n", kv.first, c.size(), c[0], pct(c, 0.01), c[c.size() / 2], r[r.size() / 2], r.back());
        }
        printf("per-token layer table (layer, tokens, cosine min / p1 / median, deviation 1-cos at p1 / median, token of the minimum, tokens below 0.9):\n");
        for (auto &kv : m.layers)
            printf("  L%-3d %5zu %.6f %.6f %.6f %.3e %.3e %zu %zu\n", kv.first, kv.second.tokens, kv.second.mn, kv.second.p1, kv.second.med, 1 - kv.second.p1, 1 - kv.second.med, kv.second.argmin, kv.second.below);
        printf("per position: KL median %.3e max %.3e; 1-logit cosine median %.3e max %.3e; top equal %.4f of %zu\n", m.kl_med, m.kl_max, m.dl_med, m.dl_max, m.top, steps);
    }
    return m;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: ref_compare A B n_vocab n_embd n_routed [--streams S] [--noise N] [--factor F] [--floor X] [--cut L] [--margin M] [--layers-only [--median-only]] [--exempt LAYER:TOKEN:REF_EXPERT:TEST_EXPERT[:LAST_LAYER]]... [--allow \"CHECK=FACTOR\"]... [--supported \"CHECK=RATIO\"]...\n"); return 2; }
    const std::string A = argv[1], B = argv[2];
    const size_t nv = (size_t)atol(argv[3]), ne = (size_t)atol(argv[4]), nr = (size_t)atol(argv[5]);
    size_t streams = 1;
    std::vector<std::string> noises;
    double factor = 2, floor_ = 1e-6, margin = 0.05;
    long cut = 1 << 30;
    std::map<std::string, double> allowed; // check name -> its own factor (rule 5(b): below 8)
    std::map<std::string, double> supported; // check name -> its bounded floor, in times the limit
    for (int i = 6; i < argc; i++) {
        auto val = [&]() { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", argv[i]); exit(2); } return argv[++i]; };
        if (!strcmp(argv[i], "--streams")) streams = (size_t)atol(val());
        else if (!strcmp(argv[i], "--noise")) noises.push_back(val());
        else if (!strcmp(argv[i], "--factor")) factor = atof(val());
        else if (!strcmp(argv[i], "--floor")) floor_ = atof(val());
        else if (!strcmp(argv[i], "--cut")) cut = atol(val());
        else if (!strcmp(argv[i], "--margin")) margin = atof(val());
        else if (!strcmp(argv[i], "--layers-only")) layers_only = true;
        else if (!strcmp(argv[i], "--median-only")) median_only = true;
        else if (!strcmp(argv[i], "--exempt")) {
            const char *v = val();
            exemption ex;
            const int got = sscanf(v, "%d:%zu:%d:%d:%d", &ex.layer, &ex.token, &ex.ref, &ex.test, &ex.last);
            if (got == 4) ex.last = ex.layer;
            if (got < 4 || ex.last < ex.layer) { fprintf(stderr, "--exempt needs LAYER:TOKEN:REF_EXPERT:TEST_EXPERT[:LAST_LAYER], got %s\n", v); return 2; }
            exemptions.push_back(ex);
        }
        else if (!strcmp(argv[i], "--allow")) {
            const std::string v = val();
            const size_t eq = v.rfind('=');
            const double f = eq == std::string::npos ? 0 : atof(v.c_str() + eq + 1);
            if (!(f > 0 && f < 8)) { fprintf(stderr, "--allow needs CHECK=FACTOR with a factor below 8 (rule 5(b)), got %s\n", v.c_str()); return 2; }
            allowed[v.substr(0, eq)] = f;
        }
        else if (!strcmp(argv[i], "--supported")) {
            const std::string v = val();
            const size_t eq = v.rfind('=');
            const double r = eq == std::string::npos ? 0 : atof(v.c_str() + eq + 1);
            if (!(r > 1 && r < 8) || v.substr(0, eq).find("share") != std::string::npos) { fprintf(stderr, "--supported needs CHECK=RATIO with 1 < RATIO < 8 on a deviation check, got %s\n", v.c_str()); return 2; }
            supported[v.substr(0, eq)] = r;
        }
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (!streams) streams = 1;

    const metrics t = measure(A, B, nv, ne, nr, streams, false);
    if (noises.empty()) return 0;

    printf("--- verdict against %zu noise dump(s), the worst counts (factor %g, floor %g, cut layer %ld, margin %g)\n", noises.size(), factor, floor_, cut, margin);
    metrics n = measure(noises[0], B, nv, ne, nr, streams, true);
    for (size_t k = 1; k < noises.size(); k++) {
        const metrics o = measure(noises[k], B, nv, ne, nr, streams, true);
        for (auto &kv : n.layers) {
            const auto it = o.layers.find(kv.first);
            if (it == o.layers.end()) continue;
            kv.second.med = std::min(kv.second.med, it->second.med);
            kv.second.p1 = std::min(kv.second.p1, it->second.p1);
        }
        n.kl_med = std::max(n.kl_med, o.kl_med); n.kl_max = std::max(n.kl_max, o.kl_max);
        n.dl_med = std::max(n.dl_med, o.dl_med); n.dl_max = std::max(n.dl_max, o.dl_max);
        n.top = std::min(n.top, o.top); n.route_le1 = std::min(n.route_le1, o.route_le1);
        for (auto &kv : n.route_layer) { const auto it = o.route_layer.find(kv.first); if (it != o.route_layer.end()) kv.second = std::min(kv.second, it->second); }
    }
    int fails = 0;
    std::set<std::string> used;
    auto check = [&](const char *what, double test, double limit, bool ok) {
        const auto a = allowed.find(what);
        if (a != allowed.end()) printf("  (allowed factor %g for %s)\n", a->second, what);
        const auto sp = supported.find(what);
        if (sp != supported.end()) {
            used.insert(what);
            if (!ok && test <= sp->second * limit) {
                printf("  (SUPPORTED floor, at most %g times the limit, for %s: %.4e / %.4e = %.2f)\n", sp->second, what, test, limit, test / limit);
                ok = true;
            }
        }
        printf("  %-34s %.4e  limit %.4e  %s\n", what, test, limit, ok ? "ok" : "FAIL");
        fails += !ok;
    };
    auto f_of = [&](const char *what) { // the factor of one check
        const auto a = allowed.find(what);
        if (a == allowed.end()) return factor;
        used.insert(what);
        return a->second;
    };
    for (const auto &kv : t.layers) {
        if (kv.first > cut) continue;
        const auto it = n.layers.find(kv.first);
        if (it == n.layers.end()) continue;
        char w[64];
        snprintf(w, sizeof w, "layer %d median deviation", kv.first);
        const double lm = f_of(w) * (1 - it->second.med) + floor_;
        check(w, 1 - kv.second.med, lm, 1 - kv.second.med <= lm);
        if (median_only) continue;
        snprintf(w, sizeof w, "layer %d p1 deviation", kv.first);
        const double lp = f_of(w) * (1 - it->second.p1) + floor_;
        check(w, 1 - kv.second.p1, lp, 1 - kv.second.p1 <= lp);
    }
    for (const auto &kv : t.route_layer) {
        if (kv.first > cut || median_only) continue;
        const auto it = n.route_layer.find(kv.first);
        if (it == n.route_layer.end()) continue;
        char w[64];
        snprintf(w, sizeof w, "layer %d routing share <= 1 differing", kv.first);
        check(w, kv.second, it->second - margin, kv.second >= it->second - margin);
    }
    if (!layers_only) {
    { const double l = f_of("KL median") * n.kl_med + floor_; check("KL median", t.kl_med, l, t.kl_med <= l); }
    { const double l = f_of("KL max") * n.kl_max + floor_; check("KL max", t.kl_max, l, t.kl_max <= l); }
    { const double l = f_of("1-logit cosine median") * n.dl_med + floor_; check("1-logit cosine median", t.dl_med, l, t.dl_med <= l); }
    { const double l = f_of("1-logit cosine max") * n.dl_max + floor_; check("1-logit cosine max", t.dl_max, l, t.dl_max <= l); }
    check("top token share (floor)", t.top, n.top - margin, t.top >= n.top - margin);
    check("routing share with <= 1 differing", t.route_le1, n.route_le1 - margin, t.route_le1 >= n.route_le1 - margin);
    }
    for (const auto &a : allowed)
        if (!used.count(a.first)) { fprintf(stderr, "--allow names no check of this run: %s\n", a.first.c_str()); return 2; }
    for (const auto &a : supported)
        if (!used.count(a.first)) { fprintf(stderr, "--supported names no check of this run: %s\n", a.first.c_str()); return 2; }
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
