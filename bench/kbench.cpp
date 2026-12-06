// Standalone timing of eu::umap, no Python: kbench <dir> [threads] [reps] [epochs] [seed] (epochs: the library's
// default when left out, 0 = the initialization alone), <dir> written by
// bench/dump_raw.py. Prints a checksum of the layout (equal checksums = identical layouts); ECA_UMAP_VERBOSE=1 also
// prints the phase times; KBENCH_PIN=0 leaves the threads unpinned. Build and use: docs/experiments.md, "How we
// measure".
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "eca_umap.hpp"

template <class T>
std::vector<T> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const size_t s = f.tellg();
    f.seekg(0);
    std::vector<T> v(s / sizeof(T));
    f.read((char*)v.data(), s);
    return v;
}

int main(int argc, char** argv) {
    const std::string d = argv[1];
    const int threads = argc > 2 ? std::atoi(argv[2]) : 1, reps = argc > 3 ? std::atoi(argv[3]) : 1;
    const int epochs = argc > 4 ? std::atoi(argv[4]) : -1, seed = argc > 5 ? std::atoi(argv[5]) : 0;
    long long n, m;
    double a, b;
    FILE* f = std::fopen((d + "/meta.txt").c_str(), "r");
    if (!f || std::fscanf(f, "%lld %lld %lf %lf", &n, &m, &a, &b) != 4) return 2;
    std::fclose(f);
    const auto ptr = load<long long>(d + "/ptr.bin");
    const auto idx = load<int>(d + "/idx.bin");
    const auto w = load<float>(d + "/w.bin");
    const auto anchor = load<float>(d + "/anchor.bin");
    const auto sample = load<long long>(d + "/sample.bin");
    eu::UmapParams p;
    p.a = a; p.b = b; p.threads = threads; p.n_epochs = epochs; p.seed = (unsigned)seed;
    const char* pin = std::getenv("KBENCH_PIN");
    p.pin = !(pin && pin[0] == '0');
    std::vector<float> out(2 * n);
    for (int r = 0; r < reps; ++r)
        eu::umap(n, (const eu::i64*)ptr.data(), idx.data(), w.data(), anchor.data(),
                 m ? (const eu::i64*)sample.data() : nullptr, m, p, out.data());
    double s = 0;
    for (float v : out) s += v;
    std::printf("checksum %.6f\n", s);
}
