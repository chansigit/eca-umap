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
    "znver4": ["-march=znver4"],
}


# ECA_UMAP_CUDA=<CUDA toolkit>: build the GPU layout too (nvcc); without it src/cuda/stub.cpp says it is missing.
# ECA_UMAP_CUDA_OBJ=<object>: src/cuda/all.cu compiled, used when the file exists, else compiled there (needs
# ECA_UMAP_CUDA). CUDA 12.8's headers do not compile against glibc 2.41's math declarations, so builds on newer
# systems take an object compiled on an older glibc; tools/build-wheels.sh compiles it once for all its wheels.
CUDA = os.environ.get("ECA_UMAP_CUDA", "")
CUDA_OBJ = os.environ.get("ECA_UMAP_CUDA_OBJ", "")
CUDA_ARCHS = os.environ.get("ECA_UMAP_CUDA_ARCHS", "70,75,80,86,89,90").split(",")


class BuildExt(build_ext):
    def run(self):
        super().run()
        if self.inplace:  # setuptools builds into build_lib and copies back only the extension modules
            self.copy_file(os.path.join(self.build_lib, "eca_umap", "libeca_umap.so"), "eca_umap")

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
        if CUDA_OBJ and os.path.exists(CUDA_OBJ):
            objects.append(CUDA_OBJ)
        elif CUDA:
            # the GPU layout (src/cuda/) for every GPU generation from Volta on, PTX for later ones; the CUDA runtime
            # linked statically, so the module needs only the driver, and only when a GPU is used
            obj = CUDA_OBJ or os.path.join(tmp, "cuda_layout.o")
            gencode = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in CUDA_ARCHS]
            gencode.append(f"-gencode=arch=compute_{CUDA_ARCHS[-1]},code=compute_{CUDA_ARCHS[-1]}")
            self.spawn([os.path.join(CUDA, "bin", "nvcc"), "-O3", "-std=c++17", "-Xcompiler", "-fPIC,-fvisibility=hidden",
                        "-Isrc", *gencode, "-c", "src/cuda/all.cu", "-o", obj])
            objects.append(obj)
        ext.extra_objects = objects
        super().build_extension(ext)
        # libeca_umap.so (eca_umap/eca_umap.h, src/capi.cpp): the C interface, from the same objects as the module
        cpp = [s for s in ext.sources if s.startswith("src/")]
        own = self.compiler.object_filenames(cpp, output_dir=self.build_temp)
        version = self.distribution.get_version()
        own += self.compiler.compile(["src/capi.cpp"], output_dir=self.build_temp, include_dirs=["src"],
                                     macros=[("ECA_UMAP_VERSION", f'"{version}"')], extra_postargs=BASE)
        self.compiler.link_shared_object(
            own + objects, "libeca_umap.so", output_dir=os.path.dirname(self.get_ext_fullpath(ext.name)),
            extra_postargs=ext.extra_link_args + ["-Wl,-soname,libeca_umap.so"], target_lang="c++")


ext = Extension(
    "eca_umap._core",
    sources=["eca_umap/_core.pyx", "src/graph.cpp", "src/init.cpp", "src/layout.cpp", "src/api.cpp",
             "src/dispatch.cpp", "src/prep.cpp"] + ([] if CUDA else ["src/cuda/stub.cpp"]),
    include_dirs=["src"],
    depends=["src/eca_umap.hpp", "eca_umap/eca_umap.h", "src/capi.cpp", "src/kernel.cpp", "src/cuda/layout.cu", "src/cuda/graph.cu", "src/cuda/common.cuh", "src/cuda/all.cu"],
    language="c++",
    extra_compile_args=BASE,
    extra_link_args=["-fopenmp"] + ([f"-L{CUDA}/lib64", "-lcudart_static", "-ldl", "-lrt", "-lpthread"] if CUDA else []),
)

setup(ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}), cmdclass={"build_ext": BuildExt})
