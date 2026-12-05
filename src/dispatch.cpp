// Picks the epoch kernel built for this CPU: Zen 4/5, Skylake-SP and Zen 2 have their own builds, other CPUs the
// generic AVX-512 or AVX2 build, or the baseline x86-64 one. ECA_UMAP_ARCH=<name> forces one (tests, benchmarks).
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "eca_umap.hpp"

namespace eu {
#define EU_DECLARE(ns) namespace ns { void epoch(const EpochArgs&); }
EU_DECLARE(k_sse2)
EU_DECLARE(k_avx2)
EU_DECLARE(k_znver2)
EU_DECLARE(k_avx512)
EU_DECLARE(k_skx)
EU_DECLARE(k_znver4)

namespace {
struct Variant {
    const char* name;
    EpochFn fn;
};
const Variant VARIANTS[] = {{"sse2", k_sse2::epoch},     {"avx2", k_avx2::epoch}, {"znver2", k_znver2::epoch},
                            {"avx512", k_avx512::epoch}, {"skx", k_skx::epoch},   {"znver4", k_znver4::epoch}};

const Variant* runnable(const char* name) {
    __builtin_cpu_init();
    for (const auto& v : VARIANTS) {
        if (std::strcmp(v.name, name) != 0) continue;
        bool ok = true;
        if (!std::strcmp(name, "avx2") || !std::strcmp(name, "znver2")) ok = __builtin_cpu_supports("x86-64-v3");
        if (!std::strcmp(name, "avx512") || !std::strcmp(name, "skx")) ok = __builtin_cpu_supports("x86-64-v4");
        if (!std::strcmp(name, "znver4"))
            ok = __builtin_cpu_supports("x86-64-v4") && __builtin_cpu_supports("avx512bf16");
        return ok ? &v : nullptr;
    }
    return nullptr;
}

const Variant* choose() {
    if (const char* env = std::getenv("ECA_UMAP_ARCH"); env && *env) {
        const Variant* v = runnable(env);
        if (!v) throw std::runtime_error(std::string("ECA_UMAP_ARCH=") + env + ": unknown or not supported by this CPU");
        return v;
    }
    __builtin_cpu_init();
    const char* name = "sse2";
    if (__builtin_cpu_is("znver4") || __builtin_cpu_is("znver5")) name = "znver4";
    else if (__builtin_cpu_is("skylake-avx512")) name = "skx";
    else if (__builtin_cpu_supports("x86-64-v4")) name = "avx512";
    else if (__builtin_cpu_is("znver2")) name = "znver2";
    else if (__builtin_cpu_supports("x86-64-v3")) name = "avx2";
    const Variant* v = runnable(name);
    // a family known by its model whose wide units are switched off (a VM, a kernel option): the generic builds
    if (!v) v = runnable(__builtin_cpu_supports("x86-64-v4") ? "avx512" : "avx2");
    return v ? v : &VARIANTS[0];
}

const Variant* chosen() {
    static const Variant* v = choose();
    return v;
}
}  // namespace

EpochFn epoch_kernel() { return chosen()->fn; }
const char* epoch_kernel_name() { return chosen()->name; }

}  // namespace eu
