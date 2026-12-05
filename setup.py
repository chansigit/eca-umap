# The C++ core is built once for the baseline x86-64; the epoch kernel (src/kernel.cpp) once per CPU family,
# each object with its own -march, all linked into eca_umap._core. src/dispatch.cpp picks a kernel at run time.
import os
import platform
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# The kernels are x86-64 code (-march per CPU family, intrinsics) and the threads use Linux's CPU sets.
if not sys.platform.startswith("linux") or platform.machine().lower() not in ("x86_64", "amd64"):
    raise RuntimeError(f"eca-umap builds on x86-64 Linux only, not {sys.platform} {platform.machine()}")

COMMON = ["-O3", "-std=c++17", "-fopenmp", "-fno-math-errno", "-fno-trapping-math", "-fvisibility=hidden"]
COMMON.append("-g1" if os.environ.get("ECA_UMAP_LINES") else "-g0")  # line tables for perf annotate
# No -ffast-math anywhere. The baseline part keeps float operations in program order (no FMA contraction), so the
# coarse graphs match umap-learn's bit for bit.
BASE = COMMON + ["-march=x86-64", "-mtune=generic", "-ffp-contract=off"]
KERNELS = {
    "sse2": ["-march=x86-64", "-mtune=generic"],
    "avx2": ["-march=x86-64-v3", "-mtune=generic"],
    "znver2": ["-march=znver2"],
    "avx512": ["-march=x86-64-v4", "-mtune=generic"],
    "skx": ["-march=skylake-avx512"],
    "znver4": ["-march=znver4"],
}


class BuildExt(build_ext):
    def build_extension(self, ext):
        tmp = os.path.join(self.build_temp, "kernels")
        os.makedirs(tmp, exist_ok=True)
        kernel = os.path.abspath("src/kernel.cpp")
        objects = []
        for name, flags in KERNELS.items():
            src = os.path.join(tmp, f"kernel_{name}.cpp")
            with open(src, "w") as f:
                f.write(f'#define EU_NS k_{name}\n#include "{kernel}"\n')
            objects += self.compiler.compile(
                [src], output_dir=tmp, include_dirs=["src"],
                extra_postargs=COMMON + flags + ["-ffp-contract=fast", "-fno-loop-unroll-and-jam"])
        ext.extra_objects = objects
        super().build_extension(ext)


ext = Extension(
    "eca_umap._core",
    sources=["eca_umap/_core.pyx", "src/graph.cpp", "src/init.cpp", "src/layout.cpp", "src/api.cpp",
             "src/dispatch.cpp"],
    include_dirs=["src"],
    depends=["src/eca_umap.hpp", "src/kernel.cpp"],
    language="c++",
    extra_compile_args=BASE,
    extra_link_args=["-fopenmp"],
)

setup(ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}), cmdclass={"build_ext": BuildExt})
