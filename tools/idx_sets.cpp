// Block-set agreement of the qwen4exp indexer (Q4.6). The reference's dumps (ref_dump_q4 with REF_DUMP_NAMES=indexer_score) hold, for every ubatch and indexed layer, the score
// array [n_pool][tokens] its top_k works on; the picked blocks of a token are what std::partial_sort of that row takes (the reference's own rule, taken here from the standard
// library itself). sluice's picks come from SLUICE_TEST_DUMP_IDX (int32 layer, position, count, blocks per sparse token).
//
// Usage: idx_sets REF_PREFIX n_top block REF2_PREFIX|sluice:FILE [...]   (the first is the reference of the comparison)
//   REF_PREFIX is a ref_dump prefix (<prefix>.tensors and .tensors.idx); n_top the blocks picked (512); block the cells of a block (4).
// For each other source it prints, over the (layer, position) pairs where the selection is sparse: the number compared, the share of pairs with the same set, the mean and
// the minimum overlap (picked blocks in common / n_top), and the same per layer. Exit status 0.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

typedef std::map<std::pair<int, int>, std::vector<int>> sets_t; // (layer, position) -> picked blocks, ascending

static std::vector<char> slurp(const std::string &p) {
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { perror(p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> v((size_t)n);
    if (fread(v.data(), 1, v.size(), f) != v.size()) { perror("read"); exit(1); }
    fclose(f);
    return v;
}

// The reference's sets: the records of indexer_score-L in order; the tokens of a ubatch follow the previous ones; the rows are [n_pool] for each token.
static sets_t ref_sets(const std::string &prefix, int n_top, int block) {
    sets_t out;
    std::ifstream in(prefix + ".tensors.idx");
    const std::vector<char> data = slurp(prefix + ".tensors");
    std::string line;
    std::map<int, int> next_pos; // per layer: position of the next ubatch's first token
    while (std::getline(in, line)) {
        std::istringstream is(line);
        std::string name;
        long long n0, n1, n2, n3, bytes, off;
        is >> name >> n0 >> n1 >> n2 >> n3 >> bytes >> off;
        if (name.rfind("indexer_score-", 0) != 0) continue;
        const int layer = atoi(name.c_str() + 14);
        const int n_pool = (int)n0, n_tok = (int)n1;
        int &pos0 = next_pos[layer];
        for (int t = 0; t < n_tok; t++) {
            const int pos = pos0 + t;
            if ((pos + 1) / block <= n_top) continue; // dense: every block
            const float *row = (const float *)(data.data() + off) + (size_t)t * n_pool;
            std::vector<int> idx(n_pool);
            for (int j = 0; j < n_pool; j++) idx[j] = j;
            const int k = std::min(n_pool, n_top);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return row[a] > row[b]; });
            std::vector<int> picks;
            for (int j = 0; j < k; j++) if (row[idx[j]] > -INFINITY) picks.push_back(idx[j]);
            std::sort(picks.begin(), picks.end());
            out[{layer, pos}] = picks;
        }
        pos0 += n_tok;
    }
    return out;
}

static sets_t sluice_sets(const std::string &path) {
    sets_t out;
    const std::vector<char> d = slurp(path);
    const int *p = (const int *)d.data(), *e = p + d.size() / sizeof(int);
    while (p + 3 <= e) {
        const int layer = p[0], pos = p[1], n = p[2];
        p += 3;
        if (p + n > e) break;
        out[{layer, pos}] = std::vector<int>(p, p + n);
        p += n;
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: idx_sets REF_PREFIX n_top block (REF2_PREFIX | sluice:FILE)...\n"); return 2; }
    const int n_top = atoi(argv[2]), block = atoi(argv[3]);
    const sets_t ref = ref_sets(argv[1], n_top, block);
    printf("reference %s: %zu sparse (layer, position) pairs\n", argv[1], ref.size());
    for (int a = 4; a < argc; a++) {
        const std::string src = argv[a];
        const sets_t other = src.rfind("sluice:", 0) == 0 ? sluice_sets(src.substr(7)) : ref_sets(src, n_top, block);
        size_t n = 0, same = 0, missing = 0;
        double sum = 0, mn = 1;
        std::map<int, std::pair<size_t, double>> per_layer;
        for (const auto &kv : ref) {
            const auto it = other.find(kv.first);
            if (it == other.end()) { missing++; continue; }
            std::vector<int> common;
            std::set_intersection(kv.second.begin(), kv.second.end(), it->second.begin(), it->second.end(), std::back_inserter(common));
            const double ov = (double)common.size() / (double)std::max<size_t>(1, kv.second.size());
            n++;
            same += kv.second == it->second;
            sum += ov;
            mn = std::min(mn, ov);
            per_layer[kv.first.first].first++;
            per_layer[kv.first.first].second += ov;
        }
        printf("%s: compared %zu pairs (%zu missing), same set %.4f, mean overlap %.5f, minimum overlap %.4f\n", src.c_str(), n, missing, n ? (double)same / (double)n : 0, n ? sum / (double)n : 0, mn);
        printf("  mean overlap by layer:");
        for (const auto &kv : per_layer) printf(" L%d %.5f", kv.first, kv.second.second / (double)kv.second.first);
        printf("\n");
    }
    return 0;
}
