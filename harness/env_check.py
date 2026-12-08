"""Environment check: versions, device info, correctness smoke tests, measured peaks.

Run:  .venv/bin/python harness/env_check.py [--no-peaks]
Writes harness/peaks.py with measured + spec peaks (unless --no-peaks or a check failed).
"""
import argparse
import datetime
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")  # only build for sm_89
# venv's bin (ninja) isn't on PATH unless the venv is activated; cpp_extension needs it.
os.environ["PATH"] = str(pathlib.Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]

FAILED = []


def check(name, fn):
    try:
        detail = fn()
        print(f"✅ {name}" + (f"  — {detail}" if detail else ""))
        return True
    except Exception as e:  # noqa: BLE001 — we want to report anything
        FAILED.append(name)
        print(f"❌ {name}\n   {type(e).__name__}: {e}")
        return False


# ---------------------------------------------------------------- 1. versions
def versions():
    import torch

    print(f"python               {sys.version.split()[0]}")
    print(f"torch                {torch.__version__}")
    print(f"torch.version.cuda   {torch.version.cuda}")
    print(f"cuda available       {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False (driver mismatch? reboot after driver upgrade)")
    p = torch.cuda.get_device_properties(0)
    print(f"device               {torch.cuda.get_device_name(0)}")
    print(f"capability           {torch.cuda.get_device_capability(0)}")
    print(f"total memory         {p.total_memory / 2**30:.2f} GiB")
    print(f"SM count             {p.multi_processor_count}")
    print(f"L2 cache             {getattr(p, 'L2_cache_size', 0) / 2**20:.0f} MiB")
    if torch.cuda.get_device_capability(0) != (8, 9):
        raise RuntimeError("expected compute capability (8, 9)")


def nvcc():
    out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1]


def triton_import():
    import triton

    return f"triton {triton.__version__}"


# ------------------------------------------------- 2. matmul correctness smoke
def matmul_smoke():
    import torch

    torch.manual_seed(0)
    M, K, N = 513, 1031, 257  # odd sizes on purpose
    a, b = torch.randn(M, K), torch.randn(K, N)
    ref = a @ b  # CPU fp32; entries ~ N(0, K) so |x| ~ 32
    # FP32: GPU vs CPU differ only in summation order (TF32 is off by default for matmul).
    # Tolerance: rtol=1e-4, atol=1e-3.
    out32 = (a.cuda() @ b.cuda()).cpu()
    torch.testing.assert_close(out32, ref, rtol=1e-4, atol=1e-3)
    # FP16: compare against CPU fp32 matmul of the *same* fp16-rounded inputs, so the only error is
    # fp16 output rounding (eps=2^-10 relative, ~0.03 abs at |x|~32) + accumulation order.
    # Tolerance: rtol=1e-2, atol=5e-2.
    a16, b16 = a.half(), b.half()
    out16 = (a16.cuda() @ b16.cuda()).float().cpu()
    ref16 = a16.float() @ b16.float()
    torch.testing.assert_close(out16, ref16, rtol=1e-2, atol=5e-2)
    e32 = (out32 - ref).abs().max().item()
    e16 = (out16 - ref16).abs().max().item()
    return f"max abs err fp32={e32:.2e}, fp16={e16:.2e}"


# ------------------------------------------- 3. trivial CUDA extension (setup)
CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); \
  TORCH_CHECK(e_ == cudaSuccess, "CUDA error: ", cudaGetErrorString(e_)); } while (0)

__global__ void scale2_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 2.0f * x[i];
}

torch::Tensor scale2(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat32 && x.is_contiguous());
    auto y = torch::empty_like(x);
    int n = x.numel(), threads = 256, blocks = (n + threads - 1) / threads;
    scale2_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    CUDA_CHECK(cudaGetLastError());
    return y;
}
"""


def cuda_extension():
    import torch
    from torch.utils.cpp_extension import load_inline

    build = ROOT / "build" / "env_check_ext"
    build.mkdir(parents=True, exist_ok=True)
    mod = load_inline(
        name="env_check_ext",
        cpp_sources="torch::Tensor scale2(torch::Tensor x);",
        cuda_sources=CUDA_SRC,
        functions=["scale2"],
        build_directory=str(build),
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )
    x = torch.randn(1000003, device="cuda")  # not a multiple of 256
    torch.testing.assert_close(mod.scale2(x), 2 * x, rtol=0, atol=0)
    torch.cuda.synchronize()
    return "load_inline built and ran scale2 (n=1000003)"


# ---------------------------------------------- 4. trivial Triton kernel (setup)
def triton_vector_add():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

    n = 98_437  # not a multiple of BLOCK
    x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    torch.testing.assert_close(out, x + y, rtol=0, atol=0)
    return f"vector add ok (n={n})"


# ------------------------------------------------------------- 5. peaks
# Spec numbers for RTX 4070 (dense, boost clock). Bandwidth and FP32 are from NVIDIA's spec sheet;
# tensor-core numbers are derived by scaling the Ada whitepaper's RTX 4090 figures by tensor-core
# count and boost clock (184 vs 512 TCs, 2.475 vs 2.52 GHz). Treat them as approximate.
SPEC = {
    "bandwidth_gbs": 504.2,
    "fp32_tflops": 29.1,              # non-tensor FP32 (SIMT)
    "fp16_fp32acc_tflops": 58.3,      # what torch.matmul(fp16) uses (cuBLAS accumulates in FP32)
    "fp16_fp16acc_tflops": 116.6,     # GeForce cards: 2x rate with FP16 accumulate
    "bf16_fp32acc_tflops": 58.3,
}


def measure_peaks():
    import torch
    from triton.testing import do_bench

    res = {}
    # Bandwidth: 1 GiB fp32 copy; bytes moved = read + write.
    n = 2**28
    x, y = torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    ms = do_bench(lambda: y.copy_(x), warmup=100, rep=1000, return_mode="median")
    res["bandwidth_gbs"] = 2 * x.nbytes / (ms * 1e-3) / 1e9
    del x, y
    print(f"   copy 1 GiB: {ms:.3f} ms → {res['bandwidth_gbs']:.1f} GB/s ({100 * res['bandwidth_gbs'] / SPEC['bandwidth_gbs']:.0f}% of spec)")

    N = 8192
    flops = 2 * N**3
    for key, dt in [("fp32_tflops", torch.float32), ("fp16_fp32acc_tflops", torch.float16), ("bf16_fp32acc_tflops", torch.bfloat16)]:
        a, b = torch.randn(N, N, device="cuda", dtype=dt), torch.randn(N, N, device="cuda", dtype=dt)
        ms = do_bench(lambda: torch.matmul(a, b), warmup=200, rep=2000, return_mode="median")
        res[key] = flops / (ms * 1e-3) / 1e12
        print(f"   matmul {N}³ {str(dt):15s}: {ms:7.2f} ms → {res[key]:6.1f} TFLOP/s ({100 * res[key] / SPEC[key]:.0f}% of spec)")
        del a, b
    torch.cuda.empty_cache()
    return res


def write_peaks(measured):
    import torch
    import triton

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    lines = [
        '"""Peak numbers for this GPU. GENERATED by harness/env_check.py — rerun it rather than editing."""',
        f"# measured {stamp} on {torch.cuda.get_device_name(0)}, torch {torch.__version__} (CUDA {torch.version.cuda}), triton {triton.__version__}",
        "# MEASURED: bandwidth = device-to-device copy (read+write bytes); matmul = torch.matmul 8192^3, median via do_bench.",
        "# SPEC: see comments in env_check.py; tensor-core spec numbers are derived, approximate.",
        "",
        "MEASURED = {",
        *[f"    {k!r}: {v:.1f}," for k, v in measured.items()],
        "}",
        "",
        "SPEC = {",
        *[f"    {k!r}: {v}," for k, v in SPEC.items()],
        "}",
        "",
        "",
        "def pct(value, key, which=MEASURED):",
        '    """Percent of peak, e.g. pct(gbs, "bandwidth_gbs")."""',
        "    return 100.0 * value / which[key]",
        "",
    ]
    (ROOT / "harness" / "peaks.py").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-peaks", action="store_true")
    args = ap.parse_args()

    print("== versions / device ==")
    if not check("torch + CUDA device", versions):
        print("\nStopping: no usable GPU.")
        sys.exit(1)
    check("nvcc", nvcc)
    check("import triton", triton_import)
    print("\n== correctness smoke tests ==")
    check("matmul fp32/fp16 GPU vs CPU", matmul_smoke)
    check("CUDA extension via load_inline", cuda_extension)
    check("Triton @jit vector add", triton_vector_add)

    if FAILED:
        print(f"\n❌ {len(FAILED)} check(s) failed: {FAILED}. Not measuring peaks.")
        sys.exit(1)
    if not args.no_peaks:
        print("\n== measured peaks ==")
        measured = measure_peaks()
        write_peaks(measured)
        print("   wrote harness/peaks.py")
    print("\n✅ environment OK")


if __name__ == "__main__":
    main()
